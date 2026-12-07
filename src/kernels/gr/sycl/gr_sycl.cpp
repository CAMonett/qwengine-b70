// SYCL implementation of gated-residual (hyper-connection) stream RMSNorm, inject GEMV,
// and gr_norm_down (delegating down-projection to SG16 linear_fp8 SiluQuarter).

#include "kernels/gr/gr.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/sycl_codecs.hpp"
#include "kernels/linear/linear.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using dims::kGrLowRank;
using dims::kHidden;
using dims::kRmsEps;
using dims::kStreamHidden;
using dims::kStreams;
using namespace sycl_util;

inline constexpr int kVector    = 8;
inline constexpr int kThreads   = kHidden / kVector;  // 256
inline constexpr int kSubGroups = kThreads / 16;      // 16
static_assert(kThreads * kVector == kHidden);
static_assert(kSubGroups * 16 == kThreads);

bool aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

template <typename LocalAcc>
inline sycl::float4 block_sum4(sycl::float4 v, sycl::nd_item<1> item, LocalAcc& scratch) {
    auto sg = item.get_sub_group();
    v.x() = sg16_sum(sg, v.x());
    v.y() = sg16_sum(sg, v.y());
    v.z() = sg16_sum(sg, v.z());
    v.w() = sg16_sum(sg, v.w());
    if (sg.get_local_linear_id() == 0) {
        scratch[sg.get_group_linear_id()] = v;
    }
    sycl::group_barrier(item.get_group());
    sycl::float4 total(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int w = 0; w < kSubGroups; ++w) {
        total += scratch[w];
    }
    sycl::group_barrier(item.get_group());
    return total;
}

// Fast branchless BF16x2 (packed in uint32_t) -> 2 FP32 values.
inline void bf16x2_u32_to_f32(std::uint32_t u, float& f0, float& f1) noexcept {
    f0 = sycl::bit_cast<float>(u << 16);
    f1 = sycl::bit_cast<float>(u & 0xFFFF0000u);
}

inline float acc16_fp8_f32_exact(sycl::uint4 cw, const float* x, float acc) noexcept {
    const std::uint32_t wwords[4] = {cw.x(), cw.y(), cw.z(), cw.w()};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::uint32_t w4 = wwords[g];
        const sycl::half2 h0   = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 & 0xFFFFu));
        const sycl::half2 h1   = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 >> 16));
        acc = sycl::fma(static_cast<float>(h0.x()), x[g * 4 + 0], acc);
        acc = sycl::fma(static_cast<float>(h0.y()), x[g * 4 + 1], acc);
        acc = sycl::fma(static_cast<float>(h1.x()), x[g * 4 + 2], acc);
        acc = sycl::fma(static_cast<float>(h1.y()), x[g * 4 + 3], acc);
    }
    return acc;
}

// Single-launch stream-outer fused gr_norm + FP8 down projection (SiluQuarter) for T <= 4.
// Replaces 3 separate kernel launches (gr_norm + Split-K partial + Split-K reduce) with 1 launch.
// - Down WGs (0..kDownWgs-1): compute RMSNorm per stream in registers (only 8 floats live per
//   stream, zero Xn SLM) and dot against RowsPerWg rows of down_codes.
// - Helper WGs (kDownWgs..): write global Xn and (when Inject=true) split the 4 rows of `inject`
//   across 4 WGs (1 stream of Xn + 1 inject row = 20 KB each, eliminating single-WG straggler).
template <int RowsPerWg, bool Inject>
void launch_gr_norm_down_fused(sycl::queue& q, const float* X, std::int32_t tokens,
                               const float* hc_norm, const __nv_bfloat16* inject,
                               const std::uint8_t* down_codes, const __nv_bfloat16* down_scales,
                               __nv_bfloat16* Xn, float* inj, __nv_bfloat16* r) {
    static_assert(kGrLowRank % RowsPerWg == 0);
    constexpr int kDownWgs   = kGrLowRank / RowsPerWg;
    constexpr int kHelperWgs = Inject ? kStreams : 1;
    constexpr int kTotalWgs  = kDownWgs + kHelperWgs;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem_rms(kSubGroups * kStreams, cgh);
        sycl::local_accessor<float, 1> smem_out(kSubGroups * RowsPerWg, cgh);

        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(kTotalWgs),
                                             static_cast<std::size_t>(tokens) * kThreads),
                              sycl::range<2>(1, kThreads)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg    = static_cast<int>(item.get_group(0));
                const int token = static_cast<int>(item.get_group(1));
                const int tid   = static_cast<int>(item.get_local_id(1));
                const int d0    = tid * kVector;
                auto sg         = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane  = static_cast<int>(sg.get_local_linear_id());

                const float* xt = X + static_cast<std::int64_t>(token) * kStreamHidden;

                // Pass 1: per-stream RMSNorm inverse std (only 4 floats live across streams).
                float ss[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const auto a = *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0);
                    const auto b =
                        *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0 + 4);
                    float acc = a.x() * a.x();
                    acc       = sycl::fma(a.y(), a.y(), acc);
                    acc       = sycl::fma(a.z(), a.z(), acc);
                    acc       = sycl::fma(a.w(), a.w(), acc);
                    acc       = sycl::fma(b.x(), b.x(), acc);
                    acc       = sycl::fma(b.y(), b.y(), acc);
                    acc       = sycl::fma(b.z(), b.z(), acc);
                    acc       = sycl::fma(b.w(), b.w(), acc);
                    ss[s]     = sg16_sum(sg, acc);
                }
                if (lane == 0) {
                    smem_rms[sg_id * 4 + 0] = ss[0];
                    smem_rms[sg_id * 4 + 1] = ss[1];
                    smem_rms[sg_id * 4 + 2] = ss[2];
                    smem_rms[sg_id * 4 + 3] = ss[3];
                }
                sycl::group_barrier(item.get_group());

                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
#pragma unroll
                for (int w = 0; w < kSubGroups; ++w) {
                    sum0 += smem_rms[w * 4 + 0];
                    sum1 += smem_rms[w * 4 + 1];
                    sum2 += smem_rms[w * 4 + 2];
                    sum3 += smem_rms[w * 4 + 3];
                }
                const float rs[kStreams] = {
                    sycl::rsqrt(sum0 / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sum1 / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sum2 / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sum3 / static_cast<float>(kHidden) + kRmsEps),
                };

                if (wg >= kDownWgs) {
                    __nv_bfloat16* xnt = Xn + static_cast<std::int64_t>(token) * kStreamHidden;
                    if constexpr (!Inject) {
                        // Single helper WG writes all 4 streams of Xn.
#pragma unroll
                        for (int s = 0; s < kStreams; ++s) {
                            const auto a =
                                *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0);
                            const auto b =
                                *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0 + 4);
                            const auto ha =
                                *reinterpret_cast<const sycl::float4*>(hc_norm + s * kHidden + d0);
                            const auto hb = *reinterpret_cast<const sycl::float4*>(
                                hc_norm + s * kHidden + d0 + 4);
                            alignas(16) __nv_bfloat16 out[kVector] = {
                                __float2bfloat16_rn(a.x() * rs[s] * ha.x()),
                                __float2bfloat16_rn(a.y() * rs[s] * ha.y()),
                                __float2bfloat16_rn(a.z() * rs[s] * ha.z()),
                                __float2bfloat16_rn(a.w() * rs[s] * ha.w()),
                                __float2bfloat16_rn(b.x() * rs[s] * hb.x()),
                                __float2bfloat16_rn(b.y() * rs[s] * hb.y()),
                                __float2bfloat16_rn(b.z() * rs[s] * hb.z()),
                                __float2bfloat16_rn(b.w() * rs[s] * hb.w()),
                            };
                            *reinterpret_cast<sycl::uint4*>(xnt + s * kHidden + d0) =
                                *reinterpret_cast<const sycl::uint4*>(out);
                        }
                    } else {
                        // Helper WG `rr` (0..3) writes stream `rr` of Xn and computes inject row `rr`.
                        const int rr = wg - kDownWgs;
                        float dot    = 0.0f;
#pragma unroll
                        for (int s = 0; s < kStreams; ++s) {
                            const auto a =
                                *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0);
                            const auto b =
                                *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0 + 4);
                            const auto ha =
                                *reinterpret_cast<const sycl::float4*>(hc_norm + s * kHidden + d0);
                            const auto hb = *reinterpret_cast<const sycl::float4*>(
                                hc_norm + s * kHidden + d0 + 4);
                            alignas(16) __nv_bfloat16 out[kVector] = {
                                __float2bfloat16_rn(a.x() * rs[s] * ha.x()),
                                __float2bfloat16_rn(a.y() * rs[s] * ha.y()),
                                __float2bfloat16_rn(a.z() * rs[s] * ha.z()),
                                __float2bfloat16_rn(a.w() * rs[s] * ha.w()),
                                __float2bfloat16_rn(b.x() * rs[s] * hb.x()),
                                __float2bfloat16_rn(b.y() * rs[s] * hb.y()),
                                __float2bfloat16_rn(b.z() * rs[s] * hb.z()),
                                __float2bfloat16_rn(b.w() * rs[s] * hb.w()),
                            };
                            if (s == rr) {
                                *reinterpret_cast<sycl::uint4*>(xnt + s * kHidden + d0) =
                                    *reinterpret_cast<const sycl::uint4*>(out);
                            }
                            const auto wv = *reinterpret_cast<const sycl::uint4*>(
                                inject + static_cast<std::int64_t>(rr) * kStreamHidden +
                                s * kHidden + d0);
                            float w0, w1, w2, w3, w4, w5, w6, w7;
                            bf16x2_u32_to_f32(wv.x(), w0, w1);
                            bf16x2_u32_to_f32(wv.y(), w2, w3);
                            bf16x2_u32_to_f32(wv.z(), w4, w5);
                            bf16x2_u32_to_f32(wv.w(), w6, w7);
                            dot = sycl::fma(w0, static_cast<float>(out[0]), dot);
                            dot = sycl::fma(w1, static_cast<float>(out[1]), dot);
                            dot = sycl::fma(w2, static_cast<float>(out[2]), dot);
                            dot = sycl::fma(w3, static_cast<float>(out[3]), dot);
                            dot = sycl::fma(w4, static_cast<float>(out[4]), dot);
                            dot = sycl::fma(w5, static_cast<float>(out[5]), dot);
                            dot = sycl::fma(w6, static_cast<float>(out[6]), dot);
                            dot = sycl::fma(w7, static_cast<float>(out[7]), dot);
                        }
                        const float sg_dot = sg16_sum(sg, dot);
                        if (lane == 0) smem_out[sg_id] = sg_dot;
                        sycl::group_barrier(item.get_group());
                        if (tid == 0) {
                            float total = 0.0f;
#pragma unroll
                            for (int w = 0; w < kSubGroups; ++w) total += smem_out[w];
                            inj[static_cast<std::int64_t>(token) * kStreams + rr] =
                                2.0f * sigmoid_f(total * 0.25f);
                        }
                    }
                    return;
                }

                // Pass 2 (Down WGs): exact ks16_r1 K-partitioning (sg_id = ks in 0..15, uint4 16B
                // FP8 loads at c = half*4096 + sg_id*256 + lane*16). Matches unfused linear_fp8
                // ks16_r1 FP32 accumulation and reduction order bit-for-bit!
                const int row0 = wg * RowsPerWg;
                float acc[RowsPerWg];
#pragma unroll
                for (int rr = 0; rr < RowsPerWg; ++rr) acc[rr] = 0.0f;

                const int d16 = (sg_id & 7) * 256 + lane * 16;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int s   = half * 2 + (sg_id >> 3);
                    const int off = s * kHidden + d16;
                    const auto a  = *reinterpret_cast<const sycl::float4*>(xt + off + 0);
                    const auto b  = *reinterpret_cast<const sycl::float4*>(xt + off + 4);
                    const auto c  = *reinterpret_cast<const sycl::float4*>(xt + off + 8);
                    const auto d  = *reinterpret_cast<const sycl::float4*>(xt + off + 12);
                    const auto ha = *reinterpret_cast<const sycl::float4*>(hc_norm + off + 0);
                    const auto hb = *reinterpret_cast<const sycl::float4*>(hc_norm + off + 4);
                    const auto hc = *reinterpret_cast<const sycl::float4*>(hc_norm + off + 8);
                    const auto hd = *reinterpret_cast<const sycl::float4*>(hc_norm + off + 12);
                    const float rss = rs[s];
                    const float xf[16] = {
                        static_cast<float>(__float2bfloat16_rn(a.x() * rss * ha.x())),
                        static_cast<float>(__float2bfloat16_rn(a.y() * rss * ha.y())),
                        static_cast<float>(__float2bfloat16_rn(a.z() * rss * ha.z())),
                        static_cast<float>(__float2bfloat16_rn(a.w() * rss * ha.w())),
                        static_cast<float>(__float2bfloat16_rn(b.x() * rss * hb.x())),
                        static_cast<float>(__float2bfloat16_rn(b.y() * rss * hb.y())),
                        static_cast<float>(__float2bfloat16_rn(b.z() * rss * hb.z())),
                        static_cast<float>(__float2bfloat16_rn(b.w() * rss * hb.w())),
                        static_cast<float>(__float2bfloat16_rn(c.x() * rss * hc.x())),
                        static_cast<float>(__float2bfloat16_rn(c.y() * rss * hc.y())),
                        static_cast<float>(__float2bfloat16_rn(c.z() * rss * hc.z())),
                        static_cast<float>(__float2bfloat16_rn(c.w() * rss * hc.w())),
                        static_cast<float>(__float2bfloat16_rn(d.x() * rss * hd.x())),
                        static_cast<float>(__float2bfloat16_rn(d.y() * rss * hd.y())),
                        static_cast<float>(__float2bfloat16_rn(d.z() * rss * hd.z())),
                        static_cast<float>(__float2bfloat16_rn(d.w() * rss * hd.w())),
                    };
#pragma unroll
                    for (int rr = 0; rr < RowsPerWg; ++rr) {
                        const std::uint8_t* wrow =
                            down_codes + static_cast<std::size_t>(row0 + rr) * kStreamHidden;
                        const auto cw = *reinterpret_cast<const sycl::uint4*>(wrow + off);
                        acc[rr]       = acc16_fp8_f32_exact(cw, xf, acc[rr]);
                    }
                }

#pragma unroll
                for (int rr = 0; rr < RowsPerWg; ++rr) {
                    const float sg_a = sg16_sum(sg, acc[rr]);
                    if (lane == 0) smem_out[rr * kSubGroups + sg_id] = sg_a;
                }
                sycl::group_barrier(item.get_group());

                if (tid < RowsPerWg) {
                    float total = 0.0f;
#pragma unroll
                    for (int w = 0; w < kSubGroups; ++w) {
                        total += smem_out[tid * kSubGroups + w];
                    }
                    const int row  = row0 + tid;
                    const float sc = __bfloat162float(down_scales[row]);
                    const float val = total * sc;
                    r[static_cast<std::size_t>(token) * dims::kGrLowRankPadded + row] =
                        __float2bfloat16_rn(silu_f(val * 0.25f));
                }
            });
    });
}

template <bool Inject>
void launch_gr_norm(sycl::queue& q, const float* X, std::int32_t tokens, const float* hc_norm,
                    const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<sycl::float4, 1> scratch(kSubGroups, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(tokens) * kThreads, kThreads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int token = static_cast<int>(item.get_group_linear_id());
                const int d0 = static_cast<int>(item.get_local_linear_id()) * kVector;
                const float* xt = X + static_cast<std::int64_t>(token) * kStreamHidden;

                float v[kStreams][kVector];
                float ss[kStreams];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const auto a = *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0);
                    const auto b = *reinterpret_cast<const sycl::float4*>(xt + s * kHidden + d0 + 4);
                    v[s][0] = a.x();
                    v[s][1] = a.y();
                    v[s][2] = a.z();
                    v[s][3] = a.w();
                    v[s][4] = b.x();
                    v[s][5] = b.y();
                    v[s][6] = b.z();
                    v[s][7] = b.w();
                    float acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < kVector; ++i) {
                        acc = sycl::fma(v[s][i], v[s][i], acc);
                    }
                    ss[s] = acc;
                }
                const sycl::float4 sums =
                    block_sum4(sycl::float4(ss[0], ss[1], ss[2], ss[3]), item, scratch);
                const float rs[kStreams] = {
                    sycl::rsqrt(sums.x() / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sums.y() / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sums.z() / static_cast<float>(kHidden) + kRmsEps),
                    sycl::rsqrt(sums.w() / static_cast<float>(kHidden) + kRmsEps),
                };

                __nv_bfloat16* xnt = Xn + static_cast<std::int64_t>(token) * kStreamHidden;
                float rounded[kStreams][kVector];
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    const auto ha = *reinterpret_cast<const sycl::float4*>(hc_norm + s * kHidden + d0);
                    const auto hb = *reinterpret_cast<const sycl::float4*>(hc_norm + s * kHidden + d0 + 4);
                    const float h[kVector] = {ha.x(), ha.y(), ha.z(), ha.w(),
                                              hb.x(), hb.y(), hb.z(), hb.w()};
                    alignas(16) __nv_bfloat16 out[kVector];
#pragma unroll
                    for (int i = 0; i < kVector; ++i) {
                        const __nv_bfloat16 bval = __float2bfloat16_rn(v[s][i] * rs[s] * h[i]);
                        rounded[s][i] = static_cast<float>(bval);
                        out[i] = bval;
                    }
                    *reinterpret_cast<sycl::uint4*>(xnt + s * kHidden + d0) =
                        *reinterpret_cast<const sycl::uint4*>(out);
                }

                if constexpr (Inject) {
                    float dot[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int r = 0; r < kStreams; ++r) {
#pragma unroll
                        for (int s = 0; s < kStreams; ++s) {
                            const auto wv = *reinterpret_cast<const sycl::uint4*>(
                                inject + static_cast<std::int64_t>(r) * kStreamHidden +
                                s * kHidden + d0);
                            float w0, w1, w2, w3, w4, w5, w6, w7;
                            bf16x2_u32_to_f32(wv.x(), w0, w1);
                            bf16x2_u32_to_f32(wv.y(), w2, w3);
                            bf16x2_u32_to_f32(wv.z(), w4, w5);
                            bf16x2_u32_to_f32(wv.w(), w6, w7);
                            dot[r] = sycl::fma(w0, rounded[s][0], dot[r]);
                            dot[r] = sycl::fma(w1, rounded[s][1], dot[r]);
                            dot[r] = sycl::fma(w2, rounded[s][2], dot[r]);
                            dot[r] = sycl::fma(w3, rounded[s][3], dot[r]);
                            dot[r] = sycl::fma(w4, rounded[s][4], dot[r]);
                            dot[r] = sycl::fma(w5, rounded[s][5], dot[r]);
                            dot[r] = sycl::fma(w6, rounded[s][6], dot[r]);
                            dot[r] = sycl::fma(w7, rounded[s][7], dot[r]);
                        }
                    }
                    const sycl::float4 total =
                        block_sum4(sycl::float4(dot[0], dot[1], dot[2], dot[3]), item, scratch);
                    if (item.get_local_linear_id() == 0) {
                        *reinterpret_cast<sycl::float4*>(
                            inj + static_cast<std::int64_t>(token) * kStreams) =
                            sycl::float4(2.0f * sigmoid_f(total.x() * 0.25f),
                                         2.0f * sigmoid_f(total.y() * 0.25f),
                                         2.0f * sigmoid_f(total.z() * 0.25f),
                                         2.0f * sigmoid_f(total.w() * 0.25f));
                    }
                }
            });
    });
}

}  // namespace

void gr_norm(const float* X, std::int32_t tokens, const float* hc_norm,
             const __nv_bfloat16* inject, __nv_bfloat16* Xn, float* inj, cudaStream_t stream) {
    if (tokens <= 0) throw std::invalid_argument("gr_norm: tokens must be positive");
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr ||
        (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm: pointers must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    if (inject != nullptr) {
        launch_gr_norm<true>(q, X, tokens, hc_norm, inject, Xn, inj);
    } else {
        launch_gr_norm<false>(q, X, tokens, hc_norm, nullptr, Xn, nullptr);
    }
}

void gr_norm_down(const float* X, std::int32_t tokens, const float* hc_norm,
                  const __nv_bfloat16* inject, const std::uint8_t* down_codes,
                  const __nv_bfloat16* down_scales, __nv_bfloat16* Xn, float* inj,
                  __nv_bfloat16* r, cudaStream_t stream) {
    if (tokens <= 0 || tokens > kGrNormDownMaxTokens) {
        throw std::invalid_argument("gr_norm_down: tokens must be in [1, 16]");
    }
    if (X == nullptr || hc_norm == nullptr || Xn == nullptr || down_codes == nullptr ||
        down_scales == nullptr || r == nullptr || (inject != nullptr && inj == nullptr)) {
        throw std::invalid_argument("gr_norm_down: null pointer");
    }
    if (!aligned16(X) || !aligned16(hc_norm) || !aligned16(Xn) || !aligned16(down_codes) ||
        (inject != nullptr && (!aligned16(inject) || !aligned16(inj)))) {
        throw std::invalid_argument("gr_norm_down: pointers must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    if (tokens == 1) {
        if (inject != nullptr) {
            launch_gr_norm_down_fused<4, true>(q, X, tokens, hc_norm, inject, down_codes,
                                               down_scales, Xn, inj, r);
        } else {
            launch_gr_norm_down_fused<4, false>(q, X, tokens, hc_norm, nullptr, down_codes,
                                                down_scales, Xn, nullptr, r);
        }
        return;
    }
    if (tokens <= 3) {
        if (inject != nullptr) {
            launch_gr_norm_down_fused<8, true>(q, X, tokens, hc_norm, inject, down_codes,
                                               down_scales, Xn, inj, r);
        } else {
            launch_gr_norm_down_fused<8, false>(q, X, tokens, hc_norm, nullptr, down_codes,
                                                down_scales, Xn, nullptr, r);
        }
        return;
    }
    gr_norm(X, tokens, hc_norm, inject, Xn, inj, stream);
    const Fp8RowWeight down{down_codes, down_scales, kGrLowRank, kStreamHidden};
    linear_fp8(Xn, tokens, down, linear_silu_quarter(r), nullptr, 0, stream, Fp8LinearPath::A16);
}

}  // namespace qwengine::kernels
