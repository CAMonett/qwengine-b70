// SYCL implementation of GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
// - Unified SG16 BF16-activation W4A16 (E2M1 + block-16 UE4M3 scales) decode & prefill
// - Per-projection FP32 weight_scale_2 applied strictly on FP32 accumulators (never folded to FP16)
// - Separate gate_factor / up_factor per expert, SwiGLU, deterministic top-8 weighted combine,
//   TP1 (4-stream GR residual write) and TP2 (BF16/FP32 partial output) support.

#include "kernels/moe/moe.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;

constexpr int kH = dims::kHidden;            // 2048
constexpr int kI = dims::kExpertInter;       // 512
constexpr int kE = dims::kExperts;           // 256
constexpr int kTopK = dims::kTopK;           // 8
constexpr int kMaxM = dims::kMaxStepTokens;  // 16

static_assert(kH == 2048 && kI == 512 && kE == 256 && kTopK == 8 && kMaxM == 16);

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("moe: ") + what);
}

inline int sg16_min_i32(sycl::sub_group sg, int v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = sycl::min(v, sycl::permute_group_by_xor(sg, v, off));
    }
    return v;
}

// Fast 32-bit XOR-shuffle top-8 routing (zero uint64_t ops, bit-exact to original moe_route_decode).
inline void route_one_token_fast32(sycl::sub_group sg, int lane, const float* row, int t,
                                   std::int32_t* idx, float* wts) noexcept {
    float v[16];
    float vmax = -std::numeric_limits<float>::infinity();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = row[lane + i * 16];
        vmax = sycl::fmax(vmax, v[i]);
    }
    vmax = sg16_max(sg, vmax);

    float p[16];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        p[i] = sycl::exp(v[i] - vmax);
        psum += p[i];
    }
    psum = sg16_sum(sg, psum);
    const float inv_sum = 1.0f / psum;

    float my_val = -std::numeric_limits<float>::infinity();
    int my_id    = 999;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float prob = p[i] * inv_sum;
        p[i]             = prob;
        if (prob > my_val) {
            my_val = prob;
            my_id  = lane + i * 16;
        }
    }

    int sel_e[kTopK];
    float sel_w[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        const float win_val = sg16_max(sg, my_val);
        const int win_id    = sg16_min_i32(sg, (my_val == win_val) ? my_id : 999);
        sel_e[k]            = win_id;
        sel_w[k]            = win_val;
        if (my_id == win_id) {
            float nxt_val = -std::numeric_limits<float>::infinity();
            int nxt_id    = 999;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int eid = lane + i * 16;
                if (eid == win_id) {
                    p[i] = -std::numeric_limits<float>::infinity();
                } else if (p[i] > nxt_val) {
                    nxt_val = p[i];
                    nxt_id  = eid;
                }
            }
            my_val = nxt_val;
            my_id  = nxt_id;
        }
    }

    if (lane == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sel_w[k];
        const float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            idx[static_cast<std::size_t>(t) * kTopK + k] = sel_e[k];
            wts[static_cast<std::size_t>(t) * kTopK + k] = sel_w[k] * inv_w;
        }
    }
}

// Fast branchless BF16x2 (packed in uint32_t) -> 2 FP32 values.
inline void bf16x2_u32_to_f32(std::uint32_t u, float& f0, float& f1) noexcept {
    f0 = sycl::bit_cast<float>(u << 16);
    f1 = sycl::bit_cast<float>(u & 0xFFFF0000u);
}

// Fused BF16 router GEMV ([257, 2048]) + last-WG 32-bit parallel softmax/top-8 routing.
// Uses KSplit=8, RowsPerWg=4 (65 WGs x 512 threads = 32 SG16s/WG) for bit-exact FP32 reduction
// order vs linear_bf16 (ks8_r1). The last finishing WG auto-resets `done_counter` to 0 and routes
// all M <= 8 tokens in parallel across SG 0..M-1.
template <int TM>
void launch_moe_router_route_decode(sycl::queue& q, const __nv_bfloat16* x,
                                    const __nv_bfloat16* router_w, float* router_logits,
                                    std::int32_t* idx, float* wts, std::uint32_t* done_counter) {
    constexpr int kRld       = dims::kRouterRows;  // 257
    constexpr int kKSplit    = 8;
    constexpr int kRowsPerWg = 4;
    constexpr int kSgsPerWg  = kRowsPerWg * kKSplit;  // 32
    constexpr int kWgSize    = kSgsPerWg * 16;        // 512
    constexpr int kWgs       = (kRld + kRowsPerWg - 1) / kRowsPerWg;  // 65
    constexpr int kStepK     = kKSplit * 128;         // 1024

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(kRowsPerWg * kKSplit * TM, cgh);
        sycl::local_accessor<int, 1> is_last(1, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kWgs) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg             = it.get_sub_group();
                const int lane      = static_cast<int>(sg.get_local_linear_id());
                const int sg_id     = static_cast<int>(sg.get_group_linear_id());
                const int local_row = sg_id / kKSplit;
                const int ks        = sg_id - local_row * kKSplit;
                const int row =
                    static_cast<int>(it.get_group_linear_id()) * kRowsPerWg + local_row;

                float acc[TM];
#pragma unroll
                for (int t = 0; t < TM; ++t) acc[t] = 0.0f;

                if (row < kRld) {
                    const __nv_bfloat16* wr = router_w + static_cast<std::size_t>(row) * kH;
                    for (int c = ks * 128 + lane * 8; c < kH; c += kStepK) {
                        const auto wb = *reinterpret_cast<const sycl::uint4*>(wr + c);
                        float wf[8];
                        bf16x2_u32_to_f32(wb.x(), wf[0], wf[1]);
                        bf16x2_u32_to_f32(wb.y(), wf[2], wf[3]);
                        bf16x2_u32_to_f32(wb.z(), wf[4], wf[5]);
                        bf16x2_u32_to_f32(wb.w(), wf[6], wf[7]);
#pragma unroll
                        for (int t = 0; t < TM; ++t) {
                            const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                x + static_cast<std::size_t>(t) * kH + c);
                            float x0, x1, x2, x3, x4, x5, x6, x7;
                            bf16x2_u32_to_f32(xv.x(), x0, x1);
                            bf16x2_u32_to_f32(xv.y(), x2, x3);
                            bf16x2_u32_to_f32(xv.z(), x4, x5);
                            bf16x2_u32_to_f32(xv.w(), x6, x7);
                            acc[t] = sycl::fma(wf[0], x0, acc[t]);
                            acc[t] = sycl::fma(wf[1], x1, acc[t]);
                            acc[t] = sycl::fma(wf[2], x2, acc[t]);
                            acc[t] = sycl::fma(wf[3], x3, acc[t]);
                            acc[t] = sycl::fma(wf[4], x4, acc[t]);
                            acc[t] = sycl::fma(wf[5], x5, acc[t]);
                            acc[t] = sycl::fma(wf[6], x6, acc[t]);
                            acc[t] = sycl::fma(wf[7], x7, acc[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < TM; ++t) acc[t] = sg16_sum(sg, acc[t]);
                    if (lane == 0) {
                        const int base = (local_row * kKSplit + ks) * TM;
#pragma unroll
                        for (int t = 0; t < TM; ++t) smem[base + t] = acc[t];
                    }
                }
                sycl::group_barrier(it.get_group());
                if (row < kRld && ks == 0 && lane == 0) {
#pragma unroll
                    for (int t = 0; t < TM; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (int kp = 0; kp < kKSplit; ++kp) {
                            s += smem[(local_row * kKSplit + kp) * TM + t];
                        }
                        router_logits[static_cast<std::size_t>(t) * kRld + row] = s;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (it.get_local_linear_id() == 0) {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::atomic_ref<std::uint32_t, sycl::memory_order::acq_rel,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        ref(*done_counter);
                    const std::uint32_t prev = ref.fetch_add(1u);
                    const int last           = (prev == static_cast<std::uint32_t>(kWgs - 1)) ? 1 : 0;
                    if (last) ref.store(0u, sycl::memory_order::relaxed);
                    is_last[0] = last;
                }
                sycl::group_barrier(it.get_group());
                if (is_last[0]) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    if (sg_id < TM) {
                        route_one_token_fast32(
                            sg, lane, router_logits + static_cast<std::size_t>(sg_id) * kRld,
                            sg_id, idx, wts);
                    }
                }
            });
    });
}

// Wide (M = 9..16) fused BF16 router GEMV + last-WG 32-bit parallel softmax/top-8 routing.
// Processes tokens in two 8-token tiles (t0 = 0, 8) to keep GRF pressure identical to TM=8
// (zero register spills) while still routing all M <= 16 tokens in parallel across SG 0..M-1.
void launch_moe_router_route_decode_wide(sycl::queue& q, const __nv_bfloat16* x,
                                         const __nv_bfloat16* router_w, std::int32_t M,
                                         float* router_logits, std::int32_t* idx, float* wts,
                                         std::uint32_t* done_counter) {
    constexpr int kRld       = dims::kRouterRows;  // 257
    constexpr int kKSplit    = 8;
    constexpr int kRowsPerWg = 4;
    constexpr int kSgsPerWg  = kRowsPerWg * kKSplit;  // 32 (>= 16)
    constexpr int kWgSize    = kSgsPerWg * 16;        // 512
    constexpr int kWgs       = (kRld + kRowsPerWg - 1) / kRowsPerWg;  // 65
    constexpr int kStepK     = kKSplit * 128;         // 1024
    constexpr int kTileM     = 8;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(kRowsPerWg * kKSplit * kTileM, cgh);
        sycl::local_accessor<int, 1> is_last(1, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kWgs) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg             = it.get_sub_group();
                const int lane      = static_cast<int>(sg.get_local_linear_id());
                const int sg_id     = static_cast<int>(sg.get_group_linear_id());
                const int local_row = sg_id / kKSplit;
                const int ks        = sg_id - local_row * kKSplit;
                const int row =
                    static_cast<int>(it.get_group_linear_id()) * kRowsPerWg + local_row;

                for (int t0 = 0; t0 < M; t0 += kTileM) {
                    const int cnt = (M - t0 < kTileM) ? (M - t0) : kTileM;
                    float acc[kTileM];
#pragma unroll
                    for (int u = 0; u < kTileM; ++u) acc[u] = 0.0f;

                    if (row < kRld) {
                        const __nv_bfloat16* wr = router_w + static_cast<std::size_t>(row) * kH;
                        for (int c = ks * 128 + lane * 8; c < kH; c += kStepK) {
                            const auto wb = *reinterpret_cast<const sycl::uint4*>(wr + c);
                            float wf[8];
                            bf16x2_u32_to_f32(wb.x(), wf[0], wf[1]);
                            bf16x2_u32_to_f32(wb.y(), wf[2], wf[3]);
                            bf16x2_u32_to_f32(wb.z(), wf[4], wf[5]);
                            bf16x2_u32_to_f32(wb.w(), wf[6], wf[7]);
                            for (int u = 0; u < cnt; ++u) {
                                const auto xv = *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(t0 + u) * kH + c);
                                float x0, x1, x2, x3, x4, x5, x6, x7;
                                bf16x2_u32_to_f32(xv.x(), x0, x1);
                                bf16x2_u32_to_f32(xv.y(), x2, x3);
                                bf16x2_u32_to_f32(xv.z(), x4, x5);
                                bf16x2_u32_to_f32(xv.w(), x6, x7);
                                acc[u] = sycl::fma(wf[0], x0, acc[u]);
                                acc[u] = sycl::fma(wf[1], x1, acc[u]);
                                acc[u] = sycl::fma(wf[2], x2, acc[u]);
                                acc[u] = sycl::fma(wf[3], x3, acc[u]);
                                acc[u] = sycl::fma(wf[4], x4, acc[u]);
                                acc[u] = sycl::fma(wf[5], x5, acc[u]);
                                acc[u] = sycl::fma(wf[6], x6, acc[u]);
                                acc[u] = sycl::fma(wf[7], x7, acc[u]);
                            }
                        }
                        for (int u = 0; u < cnt; ++u) acc[u] = sg16_sum(sg, acc[u]);
                        if (lane == 0) {
                            const int base = (local_row * kKSplit + ks) * kTileM;
                            for (int u = 0; u < cnt; ++u) smem[base + u] = acc[u];
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if (row < kRld && ks == 0 && lane == 0) {
                        for (int u = 0; u < cnt; ++u) {
                            float s = 0.0f;
#pragma unroll
                            for (int kp = 0; kp < kKSplit; ++kp) {
                                s += smem[(local_row * kKSplit + kp) * kTileM + u];
                            }
                            router_logits[static_cast<std::size_t>(t0 + u) * kRld + row] = s;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (it.get_local_linear_id() == 0) {
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                    sycl::atomic_ref<std::uint32_t, sycl::memory_order::acq_rel,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        ref(*done_counter);
                    const std::uint32_t prev = ref.fetch_add(1u);
                    const int last           = (prev == static_cast<std::uint32_t>(kWgs - 1)) ? 1 : 0;
                    if (last) ref.store(0u, sycl::memory_order::relaxed);
                    is_last[0] = last;
                }
                sycl::group_barrier(it.get_group());
                if (is_last[0]) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    if (sg_id < M) {
                        route_one_token_fast32(
                            sg, lane, router_logits + static_cast<std::size_t>(sg_id) * kRld,
                            sg_id, idx, wts);
                    }
                }
            });
    });
}

// Compute the 64-bit slot bitmask matching expert `e` across `n_slots` (<= 64) using 1 SG16 bit_or reduce.
inline std::uint64_t sg16_expert_slot_mask(sycl::sub_group sg, int lane, int e,
                                           const std::int32_t* idx, int n_slots) noexcept {
    std::uint64_t m = 0ull;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int s = lane + k * 16;
        if (s < n_slots && idx[s] == e) {
            m |= (1ull << s);
        }
    }
    return sycl::reduce_over_group(sg, m, sycl::bit_or<std::uint64_t>{});
}

// Compute the 128-bit slot bitmask matching expert `e` across `n_slots` (<= 128) using 2 SG16 bit_or reduces.
inline void sg16_expert_slot_mask_128(sycl::sub_group sg, int lane, int e,
                                      const std::int32_t* idx, int n_slots,
                                      std::uint64_t& mask_lo, std::uint64_t& mask_hi) noexcept {
    std::uint64_t m_lo = 0ull;
    std::uint64_t m_hi = 0ull;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int s0 = lane + k * 16;
        if (s0 < n_slots && idx[s0] == e) {
            m_lo |= (1ull << s0);
        }
        const int s1 = 64 + s0;
        if (s1 < n_slots && idx[s1] == e) {
            m_hi |= (1ull << s0);
        }
    }
    mask_lo = sycl::reduce_over_group(sg, m_lo, sycl::bit_or<std::uint64_t>{});
    mask_hi = sycl::reduce_over_group(sg, m_hi, sycl::bit_or<std::uint64_t>{});
}

// Dot 8 NVFP4 weights (uint32_t = 4 bytes = 8 nibbles) with 8 BF16 activations (uint4),
// returning the unscaled sum (caller multiplies by block E4M3 scale once per 16 elements).
inline float dot8_e2m1_bf16(std::uint32_t w_u32, sycl::uint4 x_u4) noexcept {
    const std::uint32_t xw[4] = {x_u4.x(), x_u4.y(), x_u4.z(), x_u4.w()};
    float acc = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const sycl::half2 h2 = e2m1x2_to_half2((w_u32 >> (8 * b)) & 0xffu);
        float x0, x1;
        bf16x2_u32_to_f32(xw[b], x0, x1);
        acc = sycl::fma(static_cast<float>(h2.x()), x0, acc);
        acc = sycl::fma(static_cast<float>(h2.y()), x1, acc);
    }
    return acc;
}

// Single-token 32-element (2 NVFP4 blocks = 1 uint4 codes + 2 E4M3 scale bytes) fused dot product.
inline float dot32_nvfp4_bf16_1tok(sycl::uint4 wc, std::uint16_t sc2,
                                   const __nv_bfloat16* xp) noexcept {
    const sycl::half2 sh2 = e4m3x2_to_half2(sc2);
    const float sc0 = static_cast<float>(sh2.x());
    const float sc1 = static_cast<float>(sh2.y());
    const auto x0 = *reinterpret_cast<const sycl::uint4*>(xp + 0);
    const auto x1 = *reinterpret_cast<const sycl::uint4*>(xp + 8);
    const auto x2 = *reinterpret_cast<const sycl::uint4*>(xp + 16);
    const auto x3 = *reinterpret_cast<const sycl::uint4*>(xp + 24);
    const float b0 = dot8_e2m1_bf16(wc.x(), x0) + dot8_e2m1_bf16(wc.y(), x1);
    const float b1 = dot8_e2m1_bf16(wc.z(), x2) + dot8_e2m1_bf16(wc.w(), x3);
    return sycl::fma(b0, sc0, b1 * sc1);
}

// Single-token 32-element fused Gate + Up dot product sharing ONE load of x!
inline void dot32_nvfp4_gate_up_1tok(sycl::uint4 wg, std::uint16_t sg2, sycl::uint4 wu,
                                     std::uint16_t su2, const __nv_bfloat16* xp, float& acc_g,
                                     float& acc_u) noexcept {
    const sycl::half2 gh2 = e4m3x2_to_half2(sg2);
    const sycl::half2 uh2 = e4m3x2_to_half2(su2);
    const auto x0 = *reinterpret_cast<const sycl::uint4*>(xp + 0);
    const auto x1 = *reinterpret_cast<const sycl::uint4*>(xp + 8);
    const auto x2 = *reinterpret_cast<const sycl::uint4*>(xp + 16);
    const auto x3 = *reinterpret_cast<const sycl::uint4*>(xp + 24);
    const float g0 = dot8_e2m1_bf16(wg.x(), x0) + dot8_e2m1_bf16(wg.y(), x1);
    const float g1 = dot8_e2m1_bf16(wg.z(), x2) + dot8_e2m1_bf16(wg.w(), x3);
    const float u0 = dot8_e2m1_bf16(wu.x(), x0) + dot8_e2m1_bf16(wu.y(), x1);
    const float u1 = dot8_e2m1_bf16(wu.z(), x2) + dot8_e2m1_bf16(wu.w(), x3);
    acc_g = sycl::fma(g0, static_cast<float>(gh2.x()), sycl::fma(g1, static_cast<float>(gh2.y()), acc_g));
    acc_u = sycl::fma(u0, static_cast<float>(uh2.x()), sycl::fma(u1, static_cast<float>(uh2.y()), acc_u));
}

// Single-token 16-element (1 NVFP4 block = 1 uint2 codes + 1 E4M3 scale byte) dot product (TP2 K=256).
inline float dot16_nvfp4_bf16_1tok(sycl::uint2 wc, std::uint8_t sc_byte,
                                   const __nv_bfloat16* xp) noexcept {
    const float sc = static_cast<float>(e4m3x2_to_half2(static_cast<std::uint16_t>(sc_byte)).x());
    const auto x0 = *reinterpret_cast<const sycl::uint4*>(xp + 0);
    const auto x1 = *reinterpret_cast<const sycl::uint4*>(xp + 8);
    return (dot8_e2m1_bf16(wc.x(), x0) + dot8_e2m1_bf16(wc.y(), x1)) * sc;
}

// Scalar-register 2-token 32-element NVFP4 dot product (zero GRF array spills, exact 1-tok FMA order).
inline void dot32_nvfp4_bf16_2tok(sycl::uint4 wc, std::uint16_t sc2, const __nv_bfloat16* xp0,
                                  const __nv_bfloat16* xp1, float& a0, float& a1) noexcept {
    const sycl::half2 sh2 = e4m3x2_to_half2(sc2);
    const float s0 = static_cast<float>(sh2.x());
    const float s1 = static_cast<float>(sh2.y());
    const float b0_0 = dot8_e2m1_bf16(wc.x(), *reinterpret_cast<const sycl::uint4*>(xp0 + 0)) +
                       dot8_e2m1_bf16(wc.y(), *reinterpret_cast<const sycl::uint4*>(xp0 + 8));
    const float b0_1 = dot8_e2m1_bf16(wc.z(), *reinterpret_cast<const sycl::uint4*>(xp0 + 16)) +
                       dot8_e2m1_bf16(wc.w(), *reinterpret_cast<const sycl::uint4*>(xp0 + 24));
    const float b1_0 = dot8_e2m1_bf16(wc.x(), *reinterpret_cast<const sycl::uint4*>(xp1 + 0)) +
                       dot8_e2m1_bf16(wc.y(), *reinterpret_cast<const sycl::uint4*>(xp1 + 8));
    const float b1_1 = dot8_e2m1_bf16(wc.z(), *reinterpret_cast<const sycl::uint4*>(xp1 + 16)) +
                       dot8_e2m1_bf16(wc.w(), *reinterpret_cast<const sycl::uint4*>(xp1 + 24));
    a0 = sycl::fma(b0_0, s0, sycl::fma(b0_1, s1, a0));
    a1 = sycl::fma(b1_0, s0, sycl::fma(b1_1, s1, a1));
}

// Scalar-register 2-token 16-element NVFP4 dot product (TP2 K=256, zero GRF array spills).
inline void dot16_nvfp4_bf16_2tok(sycl::uint2 wc, std::uint8_t sc_byte, const __nv_bfloat16* xp0,
                                  const __nv_bfloat16* xp1, float& a0, float& a1) noexcept {
    const float sc = static_cast<float>(e4m3x2_to_half2(static_cast<std::uint16_t>(sc_byte)).x());
    const float b0 = dot8_e2m1_bf16(wc.x(), *reinterpret_cast<const sycl::uint4*>(xp0 + 0)) +
                     dot8_e2m1_bf16(wc.y(), *reinterpret_cast<const sycl::uint4*>(xp0 + 8));
    const float b1 = dot8_e2m1_bf16(wc.x(), *reinterpret_cast<const sycl::uint4*>(xp1 + 0)) +
                     dot8_e2m1_bf16(wc.y(), *reinterpret_cast<const sycl::uint4*>(xp1 + 8));
    a0 = sycl::fma(b0, sc, a0);
    a1 = sycl::fma(b1, sc, a1);
}

// Multi-token 32-element fused Gate + Up NVFP4 dot product sharing ONE load of x per token!
template <int MaxM>
inline void dot32_nvfp4_gate_up_mtok(sycl::uint4 wg, std::uint16_t sg2, sycl::uint4 wu,
                                     std::uint16_t su2, const __nv_bfloat16* x_base, std::int32_t K,
                                     int col0, const int (&toks)[MaxM], int n_match,
                                     float (&acc_g)[MaxM], float (&acc_u)[MaxM]) noexcept {
    const sycl::half2 gh2 = e4m3x2_to_half2(sg2);
    const sycl::half2 uh2 = e4m3x2_to_half2(su2);
    const float gs[2] = {static_cast<float>(gh2.x()), static_cast<float>(gh2.y())};
    const float us[2] = {static_cast<float>(uh2.x()), static_cast<float>(uh2.y())};
    const std::uint32_t gw[4] = {wg.x(), wg.y(), wg.z(), wg.w()};
    const std::uint32_t uw[4] = {wu.x(), wu.y(), wu.z(), wu.w()};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float sg_v = gs[p >> 1];
        const float su_v = us[p >> 1];
        const std::uint32_t gword = gw[p];
        const std::uint32_t uword = uw[p];
        float gf[8], uf[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const sycl::half2 gh = e2m1x2_to_half2((gword >> (8 * b)) & 0xffu);
            const sycl::half2 uh = e2m1x2_to_half2((uword >> (8 * b)) & 0xffu);
            gf[2 * b + 0] = static_cast<float>(gh.x()) * sg_v;
            gf[2 * b + 1] = static_cast<float>(gh.y()) * sg_v;
            uf[2 * b + 0] = static_cast<float>(uh.x()) * su_v;
            uf[2 * b + 1] = static_cast<float>(uh.y()) * su_v;
        }
        const int c = col0 + p * 8;
        for (int u = 0; u < n_match; ++u) {
            const auto xv = *reinterpret_cast<const sycl::uint4*>(
                x_base + static_cast<std::size_t>(toks[u]) * K + c);
            const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
            float ag = acc_g[u];
            float au = acc_u[u];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float x0, x1;
                bf16x2_u32_to_f32(xw[b], x0, x1);
                ag = sycl::fma(gf[2 * b + 0], x0, ag);
                ag = sycl::fma(gf[2 * b + 1], x1, ag);
                au = sycl::fma(uf[2 * b + 0], x0, au);
                au = sycl::fma(uf[2 * b + 1], x1, au);
            }
            acc_g[u] = ag;
            acc_u[u] = au;
        }
    }
}

// Multi-token 32-element NVFP4 dot product (reuses decoded weights across n_match tokens, low GRF).
template <int MaxM>
inline void dot32_nvfp4_bf16_mtok(sycl::uint4 wc, std::uint16_t sc2, const __nv_bfloat16* x_base,
                                  std::int32_t K, int col0, const int (&tok_or_slot)[MaxM],
                                  int n_match, float (&acc)[MaxM]) noexcept {
    const sycl::half2 sh2 = e4m3x2_to_half2(sc2);
    const float sc[2] = {static_cast<float>(sh2.x()), static_cast<float>(sh2.y())};
    const std::uint32_t ww[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float s = sc[p >> 1];
        const std::uint32_t w = ww[p];
        float wf[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const sycl::half2 h2 = e2m1x2_to_half2((w >> (8 * b)) & 0xffu);
            wf[2 * b + 0] = static_cast<float>(h2.x()) * s;
            wf[2 * b + 1] = static_cast<float>(h2.y()) * s;
        }
        const int c = col0 + p * 8;
        for (int u = 0; u < n_match; ++u) {
            const auto xv = *reinterpret_cast<const sycl::uint4*>(
                x_base + static_cast<std::size_t>(tok_or_slot[u]) * K + c);
            const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
            float a = acc[u];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float x0, x1;
                bf16x2_u32_to_f32(xw[b], x0, x1);
                a = sycl::fma(wf[2 * b + 0], x0, a);
                a = sycl::fma(wf[2 * b + 1], x1, a);
            }
            acc[u] = a;
        }
    }
}

// Multi-token 16-element NVFP4 dot product (for TP2 K=256 down projection).
template <int MaxM>
inline void dot16_nvfp4_bf16_mtok(sycl::uint2 wc, std::uint8_t sc_byte, const __nv_bfloat16* x_base,
                                  std::int32_t K, int col0, const int (&tok_or_slot)[MaxM],
                                  int n_match, float (&acc)[MaxM]) noexcept {
    const float s = static_cast<float>(e4m3x2_to_half2(static_cast<std::uint16_t>(sc_byte)).x());
    const std::uint32_t ww[2] = {wc.x(), wc.y()};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const std::uint32_t w = ww[p];
        float wf[8];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const sycl::half2 h2 = e2m1x2_to_half2((w >> (8 * b)) & 0xffu);
            wf[2 * b + 0] = static_cast<float>(h2.x()) * s;
            wf[2 * b + 1] = static_cast<float>(h2.y()) * s;
        }
        const int c = col0 + p * 8;
        for (int u = 0; u < n_match; ++u) {
            const auto xv = *reinterpret_cast<const sycl::uint4*>(
                x_base + static_cast<std::size_t>(tok_or_slot[u]) * K + c);
            const std::uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
            float a = acc[u];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float x0, x1;
                bf16x2_u32_to_f32(xw[b], x0, x1);
                a = sycl::fma(wf[2 * b + 0], x0, a);
                a = sycl::fma(wf[2 * b + 1], x1, a);
            }
            acc[u] = a;
        }
    }
}

int moe_tile_rows(int T) { return T <= 512 ? 32 : 128; }

int moe_max_tiles_for(int T, int tr) { return kE + (T * kTopK) / tr; }

int moe_tiles_capacity(int max_T) {
    return std::max(moe_max_tiles_for(std::min(max_T, 512), 32), moe_max_tiles_for(max_T, 128));
}

// Accumulate 4 FP8 weights (packed in uint32_t) against 4 BF16 activations (packed in uint2).
inline float fma_e4m3x4_bf16x4(std::uint32_t w4, sycl::uint2 x4, float acc) noexcept {
    const sycl::half2 h0 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 & 0xFFFFu));
    const sycl::half2 h1 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 >> 16));
    float x0, x1, x2, x3;
    bf16x2_u32_to_f32(x4.x(), x0, x1);
    bf16x2_u32_to_f32(x4.y(), x2, x3);
    acc = sycl::fma(static_cast<float>(h0.x()), x0, acc);
    acc = sycl::fma(static_cast<float>(h0.y()), x1, acc);
    acc = sycl::fma(static_cast<float>(h1.x()), x2, acc);
    acc = sycl::fma(static_cast<float>(h1.y()), x3, acc);
    return acc;
}

// Nested reverse-order FMA matching launch_swiglu_gemv (bit-exact SwiGLU parity).
inline float fma_e4m3x4_bf16x4_rev(std::uint32_t w4, sycl::uint2 x4, float acc) noexcept {
    const sycl::half2 h0 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 & 0xFFFFu));
    const sycl::half2 h1 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 >> 16));
    float x0, x1, x2, x3;
    bf16x2_u32_to_f32(x4.x(), x0, x1);
    bf16x2_u32_to_f32(x4.y(), x2, x3);
    return sycl::fma(
        static_cast<float>(h0.x()), x0,
        sycl::fma(static_cast<float>(h0.y()), x1,
                  sycl::fma(static_cast<float>(h1.x()), x2,
                            sycl::fma(static_cast<float>(h1.y()), x3, acc))));
}

// ------------------------------------------------------------------ decode kernels

template <int Inter, int MaxM, bool FuseShared = false>
void launch_moe_up_decode(sycl::queue& q, const __nv_bfloat16* x, std::int32_t M,
                          const std::int32_t* idx, const Nvfp4Experts& experts,
                          __nv_bfloat16* out, const std::uint8_t* sh_gu_codes = nullptr,
                          const __nv_bfloat16* sh_gu_scales = nullptr,
                          __nv_bfloat16* sh_out = nullptr) {
    constexpr int kK = kH;        // 2048
    constexpr int kR = 2 * Inter;
    constexpr int kCB = kK / 2;   // 1024
    constexpr int kSB = kK / 16;  // 128
    constexpr int kP32 = kK / 32; // 64 pairs of blocks (4 iters of 16 lanes = 2048!)

    const auto* w13 = experts.w13;
    const auto* w13_scale = experts.w13_scale;
    const auto* gfac_ptr = experts.w13_gate_factor;
    const auto* ufac_ptr = experts.w13_up_factor;

    if constexpr (MaxM == 1 && Inter == kI) {
        // TP1 M=1 fast path: 2 channels per SG16 (4 SG16s/WG = 8 channels/WG) shares one load of x
        // across 4 NVFP4 rows (4 KB weights/WG). When FuseShared=true, grp0 in {0, 1} runs FP8
        // shared_gate_up at 1 channel per SG16 (also 4 KB weights/WG, matching NVFP4 WG cost and
        // keeping the entire kernel in 128-GRF full-occupancy mode), and grp0==2..kTopK+1 runs
        // routed NVFP4 experts 0..7.
        constexpr int kChPerSg = 2;
        constexpr int kChPerWg = 8;
        constexpr int kWg = (kChPerWg / kChPerSg) * 16;  // 64 threads
        constexpr int n_i_blocks = Inter / kChPerWg;
        constexpr int n_dim0 = FuseShared ? (kTopK + 2) : kTopK;
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_dim0, static_cast<std::size_t>(n_i_blocks) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int grp0 = static_cast<int>(item.get_group(0));
                const int i_blk = static_cast<int>(item.get_group(1));
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int ch0 = i_blk * kChPerWg + sg_id * kChPerSg;

                if constexpr (FuseShared) {
                    if (grp0 < 2) {
                        const int ch = ch0 + grp0;
                        const std::uint8_t* wg = sh_gu_codes + static_cast<std::size_t>(ch) * kK;
                        const std::uint8_t* wu = sh_gu_codes + static_cast<std::size_t>(Inter + ch) * kK;
                        // Match launch_swiglu_gemv<true, 1, 2, 4> KSplit=2 reduction order bit-for-bit.
                        float age = 0.0f, aue = 0.0f, ago = 0.0f, auo = 0.0f;
                        for (int c = lane * 16; c < kK; c += 512) {
                            {
                                const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + c);
                                const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + c + 8);
                                const sycl::uint2 xp[4] = {
                                    sycl::uint2(x0.x(), x0.y()), sycl::uint2(x0.z(), x0.w()),
                                    sycl::uint2(x1.x(), x1.y()), sycl::uint2(x1.z(), x1.w())};
                                const auto gw = *reinterpret_cast<const sycl::uint4*>(wg + c);
                                const auto uw = *reinterpret_cast<const sycl::uint4*>(wu + c);
                                age = fma_e4m3x4_bf16x4_rev(gw.x(), xp[0], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.y(), xp[1], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.z(), xp[2], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.w(), xp[3], age);
                                aue = fma_e4m3x4_bf16x4_rev(uw.x(), xp[0], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.y(), xp[1], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.z(), xp[2], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.w(), xp[3], aue);
                            }
                            {
                                const int co = c + 256;
                                const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + co);
                                const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + co + 8);
                                const sycl::uint2 xp[4] = {
                                    sycl::uint2(x0.x(), x0.y()), sycl::uint2(x0.z(), x0.w()),
                                    sycl::uint2(x1.x(), x1.y()), sycl::uint2(x1.z(), x1.w())};
                                const auto gw = *reinterpret_cast<const sycl::uint4*>(wg + co);
                                const auto uw = *reinterpret_cast<const sycl::uint4*>(wu + co);
                                ago = fma_e4m3x4_bf16x4_rev(gw.x(), xp[0], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.y(), xp[1], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.z(), xp[2], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.w(), xp[3], ago);
                                auo = fma_e4m3x4_bf16x4_rev(uw.x(), xp[0], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.y(), xp[1], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.z(), xp[2], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.w(), xp[3], auo);
                            }
                        }
                        const float g = (sg16_sum(sg, age) + sg16_sum(sg, ago)) * __bfloat162float(sh_gu_scales[ch]);
                        const float u = (sg16_sum(sg, aue) + sg16_sum(sg, auo)) * __bfloat162float(sh_gu_scales[Inter + ch]);
                        if (lane == 0) {
                            sh_out[ch] = __float2bfloat16_rn(silu_f(g) * u);
                        }
                        return;
                    }
                }
                const int slot = FuseShared ? (grp0 - 2) : grp0;
                const int e = idx[slot];
                const float gfac = gfac_ptr[e];
                const float ufac = ufac_ptr[e];

                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                const std::size_t rg0 = static_cast<std::size_t>(e) * kR + 2 * ch0;
                const std::size_t rg1 = rg0 + 2;
#pragma unroll
                for (int p = lane; p < kP32; p += 16) {
                    const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + p * 32 + 0);
                    const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + p * 32 + 8);
                    const auto x2 = *reinterpret_cast<const sycl::uint4*>(x + p * 32 + 16);
                    const auto x3 = *reinterpret_cast<const sycl::uint4*>(x + p * 32 + 24);
                    {
                        const auto wcg = *reinterpret_cast<const sycl::uint4*>(w13 + rg0 * kCB + p * 16);
                        const auto wcu = *reinterpret_cast<const sycl::uint4*>(w13 + (rg0 + 1) * kCB + p * 16);
                        const auto scg = *reinterpret_cast<const std::uint16_t*>(w13_scale + rg0 * kSB + p * 2);
                        const auto scu = *reinterpret_cast<const std::uint16_t*>(w13_scale + (rg0 + 1) * kSB + p * 2);
                        const sycl::half2 gh2 = e4m3x2_to_half2(scg);
                        const sycl::half2 uh2 = e4m3x2_to_half2(scu);
                        const float g0 = dot8_e2m1_bf16(wcg.x(), x0) + dot8_e2m1_bf16(wcg.y(), x1);
                        const float g1 = dot8_e2m1_bf16(wcg.z(), x2) + dot8_e2m1_bf16(wcg.w(), x3);
                        const float u0 = dot8_e2m1_bf16(wcu.x(), x0) + dot8_e2m1_bf16(wcu.y(), x1);
                        const float u1 = dot8_e2m1_bf16(wcu.z(), x2) + dot8_e2m1_bf16(wcu.w(), x3);
                        ag0 = sycl::fma(g0, static_cast<float>(gh2.x()), sycl::fma(g1, static_cast<float>(gh2.y()), ag0));
                        au0 = sycl::fma(u0, static_cast<float>(uh2.x()), sycl::fma(u1, static_cast<float>(uh2.y()), au0));
                    }
                    {
                        const auto wcg = *reinterpret_cast<const sycl::uint4*>(w13 + rg1 * kCB + p * 16);
                        const auto wcu = *reinterpret_cast<const sycl::uint4*>(w13 + (rg1 + 1) * kCB + p * 16);
                        const auto scg = *reinterpret_cast<const std::uint16_t*>(w13_scale + rg1 * kSB + p * 2);
                        const auto scu = *reinterpret_cast<const std::uint16_t*>(w13_scale + (rg1 + 1) * kSB + p * 2);
                        const sycl::half2 gh2 = e4m3x2_to_half2(scg);
                        const sycl::half2 uh2 = e4m3x2_to_half2(scu);
                        const float g0 = dot8_e2m1_bf16(wcg.x(), x0) + dot8_e2m1_bf16(wcg.y(), x1);
                        const float g1 = dot8_e2m1_bf16(wcg.z(), x2) + dot8_e2m1_bf16(wcg.w(), x3);
                        const float u0 = dot8_e2m1_bf16(wcu.x(), x0) + dot8_e2m1_bf16(wcu.y(), x1);
                        const float u1 = dot8_e2m1_bf16(wcu.z(), x2) + dot8_e2m1_bf16(wcu.w(), x3);
                        ag1 = sycl::fma(g0, static_cast<float>(gh2.x()), sycl::fma(g1, static_cast<float>(gh2.y()), ag1));
                        au1 = sycl::fma(u0, static_cast<float>(uh2.x()), sycl::fma(u1, static_cast<float>(uh2.y()), au1));
                    }
                }
                const float g0 = sg16_sum(sg, ag0) * gfac;
                const float up0 = sg16_sum(sg, au0) * ufac;
                const float g1 = sg16_sum(sg, ag1) * gfac;
                const float up1 = sg16_sum(sg, au1) * ufac;
                if (lane == 0) {
                    const std::size_t base = static_cast<std::size_t>(slot) * Inter + ch0;
                    out[base + 0] = __float2bfloat16_rn(silu_f(g0) * up0);
                    out[base + 1] = __float2bfloat16_rn(silu_f(g1) * up1);
                }
            });
        return;
    }

    constexpr int kChPerWg = 4;   // 4 SG16 subgroups per WG -> 4 SwiGLU channels
    constexpr int kWg = kChPerWg * 16;  // 64 threads
    const int n_slots = M * kTopK;
    const int n_dim0 = FuseShared ? (n_slots + 1) : n_slots;
    const int n_i_blocks = Inter / kChPerWg;

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(n_dim0),
                                         static_cast<std::size_t>(n_i_blocks) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const int grp0 = static_cast<int>(item.get_group(0));
            const int i_blk = static_cast<int>(item.get_group(1));
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int ch = i_blk * kChPerWg + sg_id;

            if constexpr (FuseShared) {
                if (grp0 == 0) {
                    const std::uint8_t* wg_r = sh_gu_codes + static_cast<std::size_t>(ch) * kK;
                    const std::uint8_t* wu_r = sh_gu_codes + static_cast<std::size_t>(Inter + ch) * kK;
                    const float g_sc = __bfloat162float(sh_gu_scales[ch]);
                    const float u_sc = __bfloat162float(sh_gu_scales[Inter + ch]);
                    if constexpr (MaxM == 1) {
                        // Match launch_swiglu_gemv<true, 1, 2, 4> KSplit=2 reduction order bit-for-bit.
                        float age = 0.0f, aue = 0.0f, ago = 0.0f, auo = 0.0f;
                        for (int c = lane * 16; c < kK; c += 512) {
                            {
                                const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + c);
                                const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + c + 8);
                                const sycl::uint2 xp[4] = {
                                    sycl::uint2(x0.x(), x0.y()), sycl::uint2(x0.z(), x0.w()),
                                    sycl::uint2(x1.x(), x1.y()), sycl::uint2(x1.z(), x1.w())};
                                const auto gw = *reinterpret_cast<const sycl::uint4*>(wg_r + c);
                                const auto uw = *reinterpret_cast<const sycl::uint4*>(wu_r + c);
                                age = fma_e4m3x4_bf16x4_rev(gw.x(), xp[0], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.y(), xp[1], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.z(), xp[2], age);
                                age = fma_e4m3x4_bf16x4_rev(gw.w(), xp[3], age);
                                aue = fma_e4m3x4_bf16x4_rev(uw.x(), xp[0], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.y(), xp[1], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.z(), xp[2], aue);
                                aue = fma_e4m3x4_bf16x4_rev(uw.w(), xp[3], aue);
                            }
                            {
                                const int co = c + 256;
                                const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + co);
                                const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + co + 8);
                                const sycl::uint2 xp[4] = {
                                    sycl::uint2(x0.x(), x0.y()), sycl::uint2(x0.z(), x0.w()),
                                    sycl::uint2(x1.x(), x1.y()), sycl::uint2(x1.z(), x1.w())};
                                const auto gw = *reinterpret_cast<const sycl::uint4*>(wg_r + co);
                                const auto uw = *reinterpret_cast<const sycl::uint4*>(wu_r + co);
                                ago = fma_e4m3x4_bf16x4_rev(gw.x(), xp[0], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.y(), xp[1], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.z(), xp[2], ago);
                                ago = fma_e4m3x4_bf16x4_rev(gw.w(), xp[3], ago);
                                auo = fma_e4m3x4_bf16x4_rev(uw.x(), xp[0], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.y(), xp[1], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.z(), xp[2], auo);
                                auo = fma_e4m3x4_bf16x4_rev(uw.w(), xp[3], auo);
                            }
                        }
                        const float g = (sg16_sum(sg, age) + sg16_sum(sg, ago)) * g_sc;
                        const float u = (sg16_sum(sg, aue) + sg16_sum(sg, auo)) * u_sc;
                        if (lane == 0) sh_out[ch] = __float2bfloat16_rn(silu_f(g) * u);
                    } else if constexpr (MaxM <= 8) {
                        float ag[MaxM], au[MaxM];
#pragma unroll
                        for (int t = 0; t < MaxM; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
                        for (int c = lane * 16; c < kK; c += 256) {
                            const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_r + c);
                            const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_r + c);
                            const std::uint32_t gw[4] = {wcg.x(), wcg.y(), wcg.z(), wcg.w()};
                            const std::uint32_t uw[4] = {wcu.x(), wcu.y(), wcu.z(), wcu.w()};
#pragma unroll
                            for (int g = 0; g < 4; ++g) {
                                const sycl::half2 gh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] & 0xFFFFu));
                                const sycl::half2 gh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] >> 16));
                                const sycl::half2 uh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] & 0xFFFFu));
                                const sycl::half2 uh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] >> 16));
                                const float g0 = static_cast<float>(gh0.x()), g1 = static_cast<float>(gh0.y());
                                const float g2 = static_cast<float>(gh1.x()), g3 = static_cast<float>(gh1.y());
                                const float u0 = static_cast<float>(uh0.x()), u1 = static_cast<float>(uh0.y());
                                const float u2 = static_cast<float>(uh1.x()), u3 = static_cast<float>(uh1.y());
                                const int cg = c + g * 4;
                                for (int t = 0; t < M; ++t) {
                                    const auto xv = *reinterpret_cast<const sycl::uint2*>(
                                        x + static_cast<std::size_t>(t) * kK + cg);
                                    float x0, x1, x2, x3;
                                    bf16x2_u32_to_f32(xv.x(), x0, x1);
                                    bf16x2_u32_to_f32(xv.y(), x2, x3);
                                    ag[t] = sycl::fma(g0, x0, sycl::fma(g1, x1, sycl::fma(g2, x2, sycl::fma(g3, x3, ag[t]))));
                                    au[t] = sycl::fma(u0, x0, sycl::fma(u1, x1, sycl::fma(u2, x2, sycl::fma(u3, x3, au[t]))));
                                }
                            }
                        }
                        for (int t = 0; t < M; ++t) {
                            const float gv = sg16_sum(sg, ag[t]) * g_sc;
                            const float uv = sg16_sum(sg, au[t]) * u_sc;
                            if (lane == 0) {
                                sh_out[static_cast<std::size_t>(t) * Inter + ch] =
                                    __float2bfloat16_rn(silu_f(gv) * uv);
                            }
                        }
                    } else {
                        // Wide (M = 9..16) paired 8-token tile keeps GRF identical to MaxM=8 (0 spills).
                        constexpr int kTile = 8;
                        for (int t0 = 0; t0 < M; t0 += kTile) {
                            const int cnt = (M - t0 < kTile) ? (M - t0) : kTile;
                            float ag[kTile], au[kTile];
#pragma unroll
                            for (int u = 0; u < kTile; ++u) { ag[u] = 0.0f; au[u] = 0.0f; }
                            for (int c = lane * 16; c < kK; c += 256) {
                                const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_r + c);
                                const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_r + c);
                                const std::uint32_t gw[4] = {wcg.x(), wcg.y(), wcg.z(), wcg.w()};
                                const std::uint32_t uw[4] = {wcu.x(), wcu.y(), wcu.z(), wcu.w()};
#pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    const sycl::half2 gh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] & 0xFFFFu));
                                    const sycl::half2 gh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] >> 16));
                                    const sycl::half2 uh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] & 0xFFFFu));
                                    const sycl::half2 uh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] >> 16));
                                    const float g0 = static_cast<float>(gh0.x()), g1 = static_cast<float>(gh0.y());
                                    const float g2 = static_cast<float>(gh1.x()), g3 = static_cast<float>(gh1.y());
                                    const float u0 = static_cast<float>(uh0.x()), u1 = static_cast<float>(uh0.y());
                                    const float u2 = static_cast<float>(uh1.x()), u3 = static_cast<float>(uh1.y());
                                    const int cg = c + g * 4;
                                    for (int u = 0; u < cnt; ++u) {
                                        const auto xv = *reinterpret_cast<const sycl::uint2*>(
                                            x + static_cast<std::size_t>(t0 + u) * kK + cg);
                                        float x0, x1, x2, x3;
                                        bf16x2_u32_to_f32(xv.x(), x0, x1);
                                        bf16x2_u32_to_f32(xv.y(), x2, x3);
                                        ag[u] = sycl::fma(g0, x0, sycl::fma(g1, x1, sycl::fma(g2, x2, sycl::fma(g3, x3, ag[u]))));
                                        au[u] = sycl::fma(u0, x0, sycl::fma(u1, x1, sycl::fma(u2, x2, sycl::fma(u3, x3, au[u]))));
                                    }
                                }
                            }
                            for (int u = 0; u < cnt; ++u) {
                                const float gv = sg16_sum(sg, ag[u]) * g_sc;
                                const float uv = sg16_sum(sg, au[u]) * u_sc;
                                if (lane == 0) {
                                    sh_out[static_cast<std::size_t>(t0 + u) * Inter + ch] =
                                        __float2bfloat16_rn(silu_f(gv) * uv);
                                }
                            }
                        }
                    }
                    return;
                }
            }

            const int slot = FuseShared ? (grp0 - 1) : grp0;
            const int e = idx[slot];
            const std::size_t row_g = static_cast<std::size_t>(e) * kR + 2 * ch;
            const std::size_t row_u = row_g + 1;
            const std::uint8_t* wg_row = w13 + row_g * kCB;
            const std::uint8_t* sg_row = w13_scale + row_g * kSB;
            const std::uint8_t* wu_row = w13 + row_u * kCB;
            const std::uint8_t* su_row = w13_scale + row_u * kSB;

            if constexpr (MaxM == 1) {
                // Fast TP2 M=1 path: all 8 experts are distinct (top-8 of 256), zero dedup overhead.
                float ag = 0.0f;
                float au = 0.0f;
#pragma unroll
                for (int p = lane; p < kP32; p += 16) {
                    const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                    const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                    const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                    const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                    dot32_nvfp4_gate_up_1tok(wcg, scg, wcu, scu, x + p * 32, ag, au);
                }
                const float g = sg16_sum(sg, ag) * gfac_ptr[e];
                const float up = sg16_sum(sg, au) * ufac_ptr[e];
                if (lane == 0) {
                    out[static_cast<std::size_t>(slot) * Inter + ch] =
                        __float2bfloat16_rn(silu_f(g) * up);
                }
                return;
            }

            if constexpr (MaxM <= 8) {
                // Deduplicate via 1 SG16 bit_or reduction: only the lowest matching slot executes.
                const std::uint64_t mask = sg16_expert_slot_mask(sg, lane, e, idx, n_slots);
                if (static_cast<int>(sycl::ctz(mask)) != slot) return;

                int match_tok[MaxM];
                int match_slot[MaxM];
                int n_match = 0;
                std::uint64_t rem = mask;
                while (rem != 0ull) {
                    const int s = static_cast<int>(sycl::ctz(rem));
                    rem &= rem - 1ull;
                    if (n_match < MaxM) {
                        match_tok[n_match] = s / kTopK;
                        match_slot[n_match] = s;
                        ++n_match;
                    }
                }

                const float gfac = gfac_ptr[e];
                const float ufac = ufac_ptr[e];

                if (n_match == 1) {
                    const __nv_bfloat16* xrow = x + static_cast<std::size_t>(match_tok[0]) * kK;
                    float ag = 0.0f;
                    float au = 0.0f;
#pragma unroll
                    for (int p = lane; p < kP32; p += 16) {
                        const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                        const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                        const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                        const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                        dot32_nvfp4_gate_up_1tok(wcg, scg, wcu, scu, xrow + p * 32, ag, au);
                    }
                    const float g = sg16_sum(sg, ag) * gfac;
                    const float up = sg16_sum(sg, au) * ufac;
                    if (lane == 0) {
                        out[static_cast<std::size_t>(match_slot[0]) * Inter + ch] =
                            __float2bfloat16_rn(silu_f(g) * up);
                    }
                    return;
                }

                float acc_g[MaxM];
                float acc_u[MaxM];
#pragma unroll
                for (int u = 0; u < MaxM; ++u) {
                    acc_g[u] = 0.0f;
                    acc_u[u] = 0.0f;
                }

                for (int p = lane; p < kP32; p += 16) {
                    const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                    const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                    const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                    const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                    dot32_nvfp4_gate_up_mtok<MaxM>(wcg, scg, wcu, scu, x, kK, p * 32, match_tok,
                                                   n_match, acc_g, acc_u);
                }

                for (int u = 0; u < n_match; ++u) {
                    const float g = sg16_sum(sg, acc_g[u]) * gfac;
                    const float up = sg16_sum(sg, acc_u[u]) * ufac;
                    if (lane == 0) {
                        out[static_cast<std::size_t>(match_slot[u]) * Inter + ch] =
                            __float2bfloat16_rn(silu_f(g) * up);
                    }
                }
            } else {
                // Wide (M = 9..16) 128-bit slot dedup + paired 8-token chunked accumulation (0 spills).
                std::uint64_t mask_lo = 0ull, mask_hi = 0ull;
                sg16_expert_slot_mask_128(sg, lane, e, idx, n_slots, mask_lo, mask_hi);
                const int first_slot = (mask_lo != 0ull) ? static_cast<int>(sycl::ctz(mask_lo))
                                                         : (64 + static_cast<int>(sycl::ctz(mask_hi)));
                if (first_slot != slot) return;

                int match_tok[MaxM];
                int match_slot[MaxM];
                int n_match = 0;
                std::uint64_t rem = mask_lo;
                while (rem != 0ull) {
                    const int s = static_cast<int>(sycl::ctz(rem));
                    rem &= rem - 1ull;
                    if (n_match < MaxM) {
                        match_tok[n_match] = s / kTopK;
                        match_slot[n_match] = s;
                        ++n_match;
                    }
                }
                rem = mask_hi;
                while (rem != 0ull) {
                    const int s = 64 + static_cast<int>(sycl::ctz(rem));
                    rem &= rem - 1ull;
                    if (n_match < MaxM) {
                        match_tok[n_match] = s / kTopK;
                        match_slot[n_match] = s;
                        ++n_match;
                    }
                }

                const float gfac = gfac_ptr[e];
                const float ufac = ufac_ptr[e];

                if (n_match == 1) {
                    const __nv_bfloat16* xrow = x + static_cast<std::size_t>(match_tok[0]) * kK;
                    float ag = 0.0f;
                    float au = 0.0f;
#pragma unroll
                    for (int p = lane; p < kP32; p += 16) {
                        const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                        const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                        const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                        const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                        dot32_nvfp4_gate_up_1tok(wcg, scg, wcu, scu, xrow + p * 32, ag, au);
                    }
                    const float g = sg16_sum(sg, ag) * gfac;
                    const float up = sg16_sum(sg, au) * ufac;
                    if (lane == 0) {
                        out[static_cast<std::size_t>(match_slot[0]) * Inter + ch] =
                            __float2bfloat16_rn(silu_f(g) * up);
                    }
                    return;
                }

                constexpr int kChunk = 8;
                for (int u0 = 0; u0 < n_match; u0 += kChunk) {
                    const int cnt = (n_match - u0 < kChunk) ? (n_match - u0) : kChunk;
                    int c_tok[kChunk];
                    float acc_g[kChunk];
                    float acc_u[kChunk];
#pragma unroll
                    for (int u = 0; u < kChunk; ++u) {
                        c_tok[u] = (u < cnt) ? match_tok[u0 + u] : 0;
                        acc_g[u] = 0.0f;
                        acc_u[u] = 0.0f;
                    }
                    for (int p = lane; p < kP32; p += 16) {
                        const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                        const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                        const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                        const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                        dot32_nvfp4_gate_up_mtok<kChunk>(wcg, scg, wcu, scu, x, kK, p * 32, c_tok,
                                                         cnt, acc_g, acc_u);
                    }
                    for (int u = 0; u < cnt; ++u) {
                        const float g = sg16_sum(sg, acc_g[u]) * gfac;
                        const float up = sg16_sum(sg, acc_u[u]) * ufac;
                        if (lane == 0) {
                            out[static_cast<std::size_t>(match_slot[u0 + u]) * Inter + ch] =
                                __float2bfloat16_rn(silu_f(g) * up);
                        }
                    }
                }
            }
        });
}

template <int Inter, int MaxM, bool PartialOut, typename TPartial, bool FuseShared = false>
void launch_moe_down_decode(sycl::queue& q, const __nv_bfloat16* act, std::int32_t M,
                            const std::int32_t* idx, const float* wts,
                            const Nvfp4Experts& experts, const float* y_shared, const float* inj,
                            float* X, TPartial* y_partial,
                            const __nv_bfloat16* shared_h = nullptr,
                            const std::uint8_t* shared_dn_codes = nullptr,
                            const __nv_bfloat16* shared_dn_scales = nullptr,
                            const float* shared_gate_logit = nullptr,
                            std::int32_t gate_stride = 0) {
    constexpr int kK = Inter;   // 512 (TP1) or 256 (TP2)
    constexpr int kR = kH;      // 2048
    constexpr int kCB = kK / 2;
    constexpr int kSB = kK / 16;

    const auto* w2 = experts.w2;
    const auto* w2_scale = experts.w2_scale;
    const auto* w2_fac = experts.w2_factor;

    if constexpr (MaxM == 1) {
        // M=1 fast path: ZERO SLM, ZERO group barriers, 8 channels/WG (256 WGs x 128 threads),
        // batch-2 expert weight loads per SG16 for GDDR6 latency hiding, exact k=0..7 combine order.
        constexpr int kChPerWg = 8;
        constexpr int kWg      = kChPerWg * 16;  // 128 threads
        constexpr int kBatch   = 2;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kR / kChPerWg) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int ch = wg * kChPerWg + sg_id;

                int exps[kTopK];
                float ws_e[kTopK];
                float wfs[kTopK];
#pragma unroll
                for (int u = 0; u < kTopK; ++u) {
                    const int e = idx[u];
                    exps[u] = e;
                    ws_e[u] = wts[u];
                    wfs[u] = w2_fac[e];
                }

                float sum = 0.0f;
#pragma unroll
                for (int u0 = 0; u0 < kTopK; u0 += kBatch) {
                    if constexpr (kK == 512) {
                        sycl::uint4 wc[kBatch];
                        std::uint16_t sc2[kBatch];
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            const std::size_t row =
                                static_cast<std::size_t>(exps[u0 + b]) * kR + ch;
                            wc[b] = *reinterpret_cast<const sycl::uint4*>(w2 + row * kCB + lane * 16);
                            sc2[b] = *reinterpret_cast<const std::uint16_t*>(w2_scale + row * kSB +
                                                                             lane * 2);
                        }
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            const float acc = dot32_nvfp4_bf16_1tok(
                                wc[b], sc2[b], act + static_cast<std::size_t>(u0 + b) * kK + lane * 32);
                            const float val = sg16_sum(sg, acc) * wfs[u0 + b];
                            sum = sycl::fma(ws_e[u0 + b], val, sum);
                        }
                    } else {
                        sycl::uint2 wc[kBatch];
                        std::uint8_t scb[kBatch];
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            const std::size_t row =
                                static_cast<std::size_t>(exps[u0 + b]) * kR + ch;
                            wc[b] = *reinterpret_cast<const sycl::uint2*>(w2 + row * kCB + lane * 8);
                            scb[b] = w2_scale[row * kSB + lane];
                        }
#pragma unroll
                        for (int b = 0; b < kBatch; ++b) {
                            const float acc = dot16_nvfp4_bf16_1tok(
                                wc[b], scb[b], act + static_cast<std::size_t>(u0 + b) * kK + lane * 16);
                            const float val = sg16_sum(sg, acc) * wfs[u0 + b];
                            sum = sycl::fma(ws_e[u0 + b], val, sum);
                        }
                    }
                }

                if constexpr (FuseShared) {
                    const std::uint8_t* sr = shared_dn_codes + static_cast<std::size_t>(ch) * kK;
                    float ash = 0.0f;
                    for (int c = lane * 16; c < kK; c += 256) {
                        const auto w0 = *reinterpret_cast<const sycl::uint4*>(sr + c);
                        const auto x0 = *reinterpret_cast<const sycl::uint4*>(shared_h + c);
                        const auto x1 = *reinterpret_cast<const sycl::uint4*>(shared_h + c + 8);
                        ash = fma_e4m3x4_bf16x4(w0.x(), sycl::uint2(x0.x(), x0.y()), ash);
                        ash = fma_e4m3x4_bf16x4(w0.y(), sycl::uint2(x0.z(), x0.w()), ash);
                        ash = fma_e4m3x4_bf16x4(w0.z(), sycl::uint2(x1.x(), x1.y()), ash);
                        ash = fma_e4m3x4_bf16x4(w0.w(), sycl::uint2(x1.z(), x1.w()), ash);
                    }
                    const float ash_sum = sg16_sum(sg, ash);
                    if (lane == 0) {
#pragma clang fp contract(off)
                        const float sv = ash_sum * __bfloat162float(shared_dn_scales[ch]);
                        const float ysh = sigmoid_f(shared_gate_logit[0]) * sv;
                        sum = sum + ysh;
                    }
                }

                if (lane == 0) {
                    if constexpr (!FuseShared) {
                        if (y_shared != nullptr) sum += y_shared[ch];
                    }
                    if constexpr (PartialOut) {
                        if constexpr (std::is_same_v<TPartial, float>) {
                            y_partial[ch] = sum;
                        } else {
                            y_partial[ch] = __float2bfloat16_rn(sum);
                        }
                    } else {
                        float* xbase = X + ch;
                        xbase[0 * kH] = sycl::fma(inj[0], sum, xbase[0 * kH]);
                        xbase[1 * kH] = sycl::fma(inj[1], sum, xbase[1 * kH]);
                        xbase[2 * kH] = sycl::fma(inj[2], sum, xbase[2 * kH]);
                        xbase[3 * kH] = sycl::fma(inj[3], sum, xbase[3 * kH]);
                    }
                }
            });
        return;
    }

    // M = 2..16 fast path: 16 channels/WG (128 WGs x 256 threads = 16 SG16s/WG, ExpPar=1).
    // - O(1) parallel 64-thread (MaxM<=8) or 128-thread (MaxM=16) dedup via SLM + popcount
    // - Zero-spill 1-slot / 2-slot / 3+-slot NVFP4 dot products (exact 1-tok FMA order)
    // - Subgroup-private ybuf slice -> no final workgroup barrier before combine (SG16 covers M<=16!)
    constexpr int kChPerWg = 16;
    constexpr int kWg      = kChPerWg * 16;  // 256 threads
    constexpr int kYStride = MaxM * kTopK + (FuseShared ? MaxM : 0);
    const int n_slots = M * kTopK;

    if constexpr (MaxM > 8) {
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int, 1> s_idx(MaxM * kTopK, cgh);
            sycl::local_accessor<int, 1> uexp(MaxM * kTopK, cgh);
            sycl::local_accessor<std::uint64_t, 1> umask_lo(MaxM * kTopK, cgh);
            sycl::local_accessor<std::uint64_t, 1> umask_hi(MaxM * kTopK, cgh);
            sycl::local_accessor<int, 1> nuniq(1, cgh);
            sycl::local_accessor<std::uint64_t, 1> first_bits_lo(4, cgh);
            sycl::local_accessor<std::uint64_t, 1> first_bits_hi(4, cgh);
            sycl::local_accessor<float, 1> ybuf(kChPerWg * kYStride, cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(kR / kChPerWg) * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int wg = static_cast<int>(item.get_group_linear_id());
                    const int tid = static_cast<int>(item.get_local_linear_id());
                    auto sg = item.get_sub_group();
                    const int sg_id = static_cast<int>(sg.get_group_linear_id());
                    const int lane = static_cast<int>(sg.get_local_linear_id());

                    // O(1) parallel dedup across first 128 threads (8 SG16s).
                    if (tid < n_slots) s_idx[tid] = idx[tid];
                    if (tid < 4) {
                        first_bits_lo[tid] = 0ull;
                        first_bits_hi[tid] = 0ull;
                    }
                    sycl::group_barrier(item.get_group());

                    std::uint64_t my_lo = 0ull;
                    std::uint64_t my_hi = 0ull;
                    bool is_first = false;
                    int my_e = -1;
                    if (tid < n_slots) {
                        my_e = s_idx[tid];
                        for (int j = 0; j < n_slots; ++j) {
                            if (s_idx[j] == my_e) {
                                if (j < 64) {
                                    my_lo |= (1ull << j);
                                } else {
                                    my_hi |= (1ull << (j - 64));
                                }
                            }
                        }
                        const int first_slot = (my_lo != 0ull)
                                                   ? static_cast<int>(sycl::ctz(my_lo))
                                                   : (64 + static_cast<int>(sycl::ctz(my_hi)));
                        is_first = (first_slot == tid);
                    }
                    if (sg_id < 4) {
                        const std::uint64_t b = is_first ? (1ull << tid) : 0ull;
                        const std::uint64_t sg_m =
                            sycl::reduce_over_group(sg, b, sycl::bit_or<std::uint64_t>{});
                        if (lane == 0) first_bits_lo[sg_id] = sg_m;
                    } else if (sg_id < 8) {
                        const std::uint64_t b = is_first ? (1ull << (tid - 64)) : 0ull;
                        const std::uint64_t sg_m =
                            sycl::reduce_over_group(sg, b, sycl::bit_or<std::uint64_t>{});
                        if (lane == 0) first_bits_hi[sg_id - 4] = sg_m;
                    }
                    sycl::group_barrier(item.get_group());

                    const std::uint64_t all_lo =
                        first_bits_lo[0] | first_bits_lo[1] | first_bits_lo[2] | first_bits_lo[3];
                    const std::uint64_t all_hi =
                        first_bits_hi[0] | first_bits_hi[1] | first_bits_hi[2] | first_bits_hi[3];
                    if (is_first) {
                        int u = 0;
                        if (tid < 64) {
                            const std::uint64_t below = (tid == 0) ? 0ull : ((1ull << tid) - 1ull);
                            u = static_cast<int>(sycl::popcount(all_lo & below));
                        } else {
                            const int b = tid - 64;
                            const std::uint64_t below = (b == 0) ? 0ull : ((1ull << b) - 1ull);
                            u = static_cast<int>(sycl::popcount(all_lo)) +
                                static_cast<int>(sycl::popcount(all_hi & below));
                        }
                        uexp[u] = my_e;
                        umask_lo[u] = my_lo;
                        umask_hi[u] = my_hi;
                    }
                    if (tid == 0) {
                        nuniq[0] = static_cast<int>(sycl::popcount(all_lo)) +
                                   static_cast<int>(sycl::popcount(all_hi));
                    }
                    sycl::group_barrier(item.get_group());

                    const int U = nuniq[0];
                    const int ch = wg * kChPerWg + sg_id;
                    const int ybase = sg_id * kYStride;

                    for (int u = 0; u < U; ++u) {
                        const int e = uexp[u];
                        std::uint64_t rem_lo = umask_lo[u];
                        std::uint64_t rem_hi = umask_hi[u];
                        const std::size_t row = static_cast<std::size_t>(e) * kR + ch;
                        const std::uint8_t* wr = w2 + row * kCB;
                        const std::uint8_t* sr = w2_scale + row * kSB;
                        const float wf = w2_fac[e];

                        auto pop_slot = [&]() noexcept -> int {
                            if (rem_lo != 0ull) {
                                const int s = static_cast<int>(sycl::ctz(rem_lo));
                                rem_lo &= rem_lo - 1ull;
                                return s;
                            }
                            const int s = 64 + static_cast<int>(sycl::ctz(rem_hi));
                            rem_hi &= rem_hi - 1ull;
                            return s;
                        };

                        const int s0 = pop_slot();
                        if ((rem_lo | rem_hi) == 0ull) {
                            float acc;
                            if constexpr (kK == 512) {
                                const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + lane * 16);
                                const std::uint16_t sc2 =
                                    *reinterpret_cast<const std::uint16_t*>(sr + lane * 2);
                                acc = dot32_nvfp4_bf16_1tok(
                                    wc, sc2, act + static_cast<std::size_t>(s0) * kK + lane * 32);
                            } else {
                                const auto wc = *reinterpret_cast<const sycl::uint2*>(wr + lane * 8);
                                acc = dot16_nvfp4_bf16_1tok(
                                    wc, sr[lane], act + static_cast<std::size_t>(s0) * kK + lane * 16);
                            }
                            const float val = sg16_sum(sg, acc) * wf;
                            if (lane == 0) ybuf[ybase + s0] = val;
                            continue;
                        }

                        const int s1 = pop_slot();
                        if constexpr (kK == 512) {
                            const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + lane * 16);
                            const std::uint16_t sc2 =
                                *reinterpret_cast<const std::uint16_t*>(sr + lane * 2);
                            float a0 = 0.0f, a1 = 0.0f;
                            dot32_nvfp4_bf16_2tok(wc, sc2,
                                                  act + static_cast<std::size_t>(s0) * kK + lane * 32,
                                                  act + static_cast<std::size_t>(s1) * kK + lane * 32,
                                                  a0, a1);
                            const float v0 = sg16_sum(sg, a0) * wf;
                            const float v1 = sg16_sum(sg, a1) * wf;
                            if (lane == 0) {
                                ybuf[ybase + s0] = v0;
                                ybuf[ybase + s1] = v1;
                            }
                            while ((rem_lo | rem_hi) != 0ull) {
                                const int sx = pop_slot();
                                const float ax = dot32_nvfp4_bf16_1tok(
                                    wc, sc2, act + static_cast<std::size_t>(sx) * kK + lane * 32);
                                const float vx = sg16_sum(sg, ax) * wf;
                                if (lane == 0) ybuf[ybase + sx] = vx;
                            }
                        } else {
                            const auto wc = *reinterpret_cast<const sycl::uint2*>(wr + lane * 8);
                            const std::uint8_t scb = sr[lane];
                            float a0 = 0.0f, a1 = 0.0f;
                            dot16_nvfp4_bf16_2tok(wc, scb,
                                                  act + static_cast<std::size_t>(s0) * kK + lane * 16,
                                                  act + static_cast<std::size_t>(s1) * kK + lane * 16,
                                                  a0, a1);
                            const float v0 = sg16_sum(sg, a0) * wf;
                            const float v1 = sg16_sum(sg, a1) * wf;
                            if (lane == 0) {
                                ybuf[ybase + s0] = v0;
                                ybuf[ybase + s1] = v1;
                            }
                            while ((rem_lo | rem_hi) != 0ull) {
                                const int sx = pop_slot();
                                const float ax = dot16_nvfp4_bf16_1tok(
                                    wc, scb, act + static_cast<std::size_t>(sx) * kK + lane * 16);
                                const float vx = sg16_sum(sg, ax) * wf;
                                if (lane == 0) ybuf[ybase + sx] = vx;
                            }
                        }
                    }

                    if constexpr (FuseShared) {
                        const std::uint8_t* sr = shared_dn_codes + static_cast<std::size_t>(ch) * kK;
                        const float rscale = __bfloat162float(shared_dn_scales[ch]);
                        if constexpr (kK == 256) {
                            const auto wc = *reinterpret_cast<const sycl::uint4*>(sr + lane * 16);
                            const std::uint32_t ww[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
                            for (int t = 0; t < M; ++t) {
                                const auto x0 = *reinterpret_cast<const sycl::uint4*>(
                                    shared_h + static_cast<std::size_t>(t) * kK + lane * 16);
                                const auto x1 = *reinterpret_cast<const sycl::uint4*>(
                                    shared_h + static_cast<std::size_t>(t) * kK + lane * 16 + 8);
                                float a = 0.0f;
                                a = fma_e4m3x4_bf16x4(ww[0], sycl::uint2(x0.x(), x0.y()), a);
                                a = fma_e4m3x4_bf16x4(ww[1], sycl::uint2(x0.z(), x0.w()), a);
                                a = fma_e4m3x4_bf16x4(ww[2], sycl::uint2(x1.x(), x1.y()), a);
                                a = fma_e4m3x4_bf16x4(ww[3], sycl::uint2(x1.z(), x1.w()), a);
                                const float v = sg16_sum(sg, a) * rscale;
                                if (lane == 0) {
                                    ybuf[ybase + MaxM * kTopK + t] =
                                        sigmoid_f(shared_gate_logit[static_cast<std::size_t>(t) * gate_stride]) * v;
                                }
                            }
                        } else {
                            const auto wc0 = *reinterpret_cast<const sycl::uint4*>(sr + lane * 16);
                            const auto wc1 = *reinterpret_cast<const sycl::uint4*>(sr + 256 + lane * 16);
                            for (int t = 0; t < M; ++t) {
                                const __nv_bfloat16* xt = shared_h + static_cast<std::size_t>(t) * kK;
                                float a = 0.0f;
                                const auto x00 = *reinterpret_cast<const sycl::uint4*>(xt + lane * 16);
                                const auto x01 = *reinterpret_cast<const sycl::uint4*>(xt + lane * 16 + 8);
                                a = fma_e4m3x4_bf16x4(wc0.x(), sycl::uint2(x00.x(), x00.y()), a);
                                a = fma_e4m3x4_bf16x4(wc0.y(), sycl::uint2(x00.z(), x00.w()), a);
                                a = fma_e4m3x4_bf16x4(wc0.z(), sycl::uint2(x01.x(), x01.y()), a);
                                a = fma_e4m3x4_bf16x4(wc0.w(), sycl::uint2(x01.z(), x01.w()), a);
                                const auto x10 = *reinterpret_cast<const sycl::uint4*>(xt + 256 + lane * 16);
                                const auto x11 = *reinterpret_cast<const sycl::uint4*>(xt + 256 + lane * 16 + 8);
                                a = fma_e4m3x4_bf16x4(wc1.x(), sycl::uint2(x10.x(), x10.y()), a);
                                a = fma_e4m3x4_bf16x4(wc1.y(), sycl::uint2(x10.z(), x10.w()), a);
                                a = fma_e4m3x4_bf16x4(wc1.z(), sycl::uint2(x11.x(), x11.y()), a);
                                a = fma_e4m3x4_bf16x4(wc1.w(), sycl::uint2(x11.z(), x11.w()), a);
                                const float v = sg16_sum(sg, a) * rscale;
                                if (lane == 0) {
                                    ybuf[ybase + MaxM * kTopK + t] =
                                        sigmoid_f(shared_gate_logit[static_cast<std::size_t>(t) * gate_stride]) * v;
                                }
                            }
                        }
                    }

                    // Subgroup-private combine: SG16 has 16 lanes, so lane t covers all M <= 16!
                    sycl::group_barrier(sg);
                    if (lane < M) {
                        const int t = lane;
                        float sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < kTopK; ++k) {
                            const int sl = t * kTopK + k;
                            sum = sycl::fma(wts[sl], ybuf[ybase + sl], sum);
                        }
                        if constexpr (FuseShared) {
                            sum += ybuf[ybase + MaxM * kTopK + t];
                        } else if (y_shared != nullptr) {
                            sum += y_shared[static_cast<std::size_t>(t) * kH + ch];
                        }
                        if constexpr (PartialOut) {
                            if constexpr (std::is_same_v<TPartial, float>) {
                                y_partial[static_cast<std::size_t>(t) * kH + ch] = sum;
                            } else {
                                y_partial[static_cast<std::size_t>(t) * kH + ch] =
                                    __float2bfloat16_rn(sum);
                            }
                        } else {
                            const float* injp = inj + static_cast<std::size_t>(t) * 4;
                            float* xbase =
                                X + static_cast<std::size_t>(t) * dims::kStreamHidden + ch;
                            xbase[0 * kH] = sycl::fma(injp[0], sum, xbase[0 * kH]);
                            xbase[1 * kH] = sycl::fma(injp[1], sum, xbase[1 * kH]);
                            xbase[2 * kH] = sycl::fma(injp[2], sum, xbase[2 * kH]);
                            xbase[3 * kH] = sycl::fma(injp[3], sum, xbase[3 * kH]);
                        }
                    }
                });
        });
        return;
    }

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> s_idx(MaxM * kTopK, cgh);
        sycl::local_accessor<int, 1> uexp(MaxM * kTopK, cgh);
        sycl::local_accessor<std::uint64_t, 1> umask(MaxM * kTopK, cgh);
        sycl::local_accessor<int, 1> nuniq(1, cgh);
        sycl::local_accessor<std::uint64_t, 1> first_bits(4, cgh);
        sycl::local_accessor<float, 1> ybuf(kChPerWg * kYStride, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kR / kChPerWg) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                // O(1) parallel dedup across first 64 threads (4 SG16s).
                if (tid < n_slots) s_idx[tid] = idx[tid];
                if (tid < 4) first_bits[tid] = 0ull;
                sycl::group_barrier(item.get_group());

                std::uint64_t my_mask = 0ull;
                bool is_first = false;
                int my_e = -1;
                if (tid < n_slots) {
                    my_e = s_idx[tid];
                    for (int j = 0; j < n_slots; ++j) {
                        if (s_idx[j] == my_e) my_mask |= (1ull << j);
                    }
                    is_first = (static_cast<int>(sycl::ctz(my_mask)) == tid);
                }
                if (sg_id < 4) {
                    const std::uint64_t b = is_first ? (1ull << tid) : 0ull;
                    const std::uint64_t sg_m =
                        sycl::reduce_over_group(sg, b, sycl::bit_or<std::uint64_t>{});
                    if (lane == 0) first_bits[sg_id] = sg_m;
                }
                sycl::group_barrier(item.get_group());

                const std::uint64_t all_first =
                    first_bits[0] | first_bits[1] | first_bits[2] | first_bits[3];
                if (is_first) {
                    const std::uint64_t below = (tid == 0) ? 0ull : ((1ull << tid) - 1ull);
                    const int u = static_cast<int>(sycl::popcount(all_first & below));
                    uexp[u] = my_e;
                    umask[u] = my_mask;
                }
                if (tid == 0) nuniq[0] = static_cast<int>(sycl::popcount(all_first));
                sycl::group_barrier(item.get_group());

                const int U = nuniq[0];
                const int ch = wg * kChPerWg + sg_id;
                const int ybase = sg_id * kYStride;

                for (int u = 0; u < U; ++u) {
                    const int e = uexp[u];
                    std::uint64_t rem = umask[u];
                    const std::size_t row = static_cast<std::size_t>(e) * kR + ch;
                    const std::uint8_t* wr = w2 + row * kCB;
                    const std::uint8_t* sr = w2_scale + row * kSB;
                    const float wf = w2_fac[e];

                    const int s0 = static_cast<int>(sycl::ctz(rem));
                    rem &= rem - 1ull;
                    if (rem == 0ull) {
                        float acc;
                        if constexpr (kK == 512) {
                            const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + lane * 16);
                            const std::uint16_t sc2 =
                                *reinterpret_cast<const std::uint16_t*>(sr + lane * 2);
                            acc = dot32_nvfp4_bf16_1tok(
                                wc, sc2, act + static_cast<std::size_t>(s0) * kK + lane * 32);
                        } else {
                            const auto wc = *reinterpret_cast<const sycl::uint2*>(wr + lane * 8);
                            acc = dot16_nvfp4_bf16_1tok(
                                wc, sr[lane], act + static_cast<std::size_t>(s0) * kK + lane * 16);
                        }
                        const float val = sg16_sum(sg, acc) * wf;
                        if (lane == 0) ybuf[ybase + s0] = val;
                        continue;
                    }

                    const int s1 = static_cast<int>(sycl::ctz(rem));
                    rem &= rem - 1ull;
                    if constexpr (kK == 512) {
                        const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + lane * 16);
                        const std::uint16_t sc2 =
                            *reinterpret_cast<const std::uint16_t*>(sr + lane * 2);
                        float a0 = 0.0f, a1 = 0.0f;
                        dot32_nvfp4_bf16_2tok(wc, sc2,
                                              act + static_cast<std::size_t>(s0) * kK + lane * 32,
                                              act + static_cast<std::size_t>(s1) * kK + lane * 32,
                                              a0, a1);
                        const float v0 = sg16_sum(sg, a0) * wf;
                        const float v1 = sg16_sum(sg, a1) * wf;
                        if (lane == 0) {
                            ybuf[ybase + s0] = v0;
                            ybuf[ybase + s1] = v1;
                        }
                        while (rem != 0ull) {
                            const int sx = static_cast<int>(sycl::ctz(rem));
                            rem &= rem - 1ull;
                            const float ax = dot32_nvfp4_bf16_1tok(
                                wc, sc2, act + static_cast<std::size_t>(sx) * kK + lane * 32);
                            const float vx = sg16_sum(sg, ax) * wf;
                            if (lane == 0) ybuf[ybase + sx] = vx;
                        }
                    } else {
                        const auto wc = *reinterpret_cast<const sycl::uint2*>(wr + lane * 8);
                        const std::uint8_t scb = sr[lane];
                        float a0 = 0.0f, a1 = 0.0f;
                        dot16_nvfp4_bf16_2tok(wc, scb,
                                              act + static_cast<std::size_t>(s0) * kK + lane * 16,
                                              act + static_cast<std::size_t>(s1) * kK + lane * 16,
                                              a0, a1);
                        const float v0 = sg16_sum(sg, a0) * wf;
                        const float v1 = sg16_sum(sg, a1) * wf;
                        if (lane == 0) {
                            ybuf[ybase + s0] = v0;
                            ybuf[ybase + s1] = v1;
                        }
                        while (rem != 0ull) {
                            const int sx = static_cast<int>(sycl::ctz(rem));
                            rem &= rem - 1ull;
                            const float ax = dot16_nvfp4_bf16_1tok(
                                wc, scb, act + static_cast<std::size_t>(sx) * kK + lane * 16);
                            const float vx = sg16_sum(sg, ax) * wf;
                            if (lane == 0) ybuf[ybase + sx] = vx;
                        }
                    }
                }

                if constexpr (FuseShared) {
                    const std::uint8_t* sr = shared_dn_codes + static_cast<std::size_t>(ch) * kK;
                    const float rscale = __bfloat162float(shared_dn_scales[ch]);
                    if constexpr (kK == 256) {
                        const auto wc = *reinterpret_cast<const sycl::uint4*>(sr + lane * 16);
                        const std::uint32_t ww[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
                        for (int t = 0; t < M; ++t) {
                            const auto x0 = *reinterpret_cast<const sycl::uint4*>(
                                shared_h + static_cast<std::size_t>(t) * kK + lane * 16);
                            const auto x1 = *reinterpret_cast<const sycl::uint4*>(
                                shared_h + static_cast<std::size_t>(t) * kK + lane * 16 + 8);
                            float a = 0.0f;
                            a = fma_e4m3x4_bf16x4(ww[0], sycl::uint2(x0.x(), x0.y()), a);
                            a = fma_e4m3x4_bf16x4(ww[1], sycl::uint2(x0.z(), x0.w()), a);
                            a = fma_e4m3x4_bf16x4(ww[2], sycl::uint2(x1.x(), x1.y()), a);
                            a = fma_e4m3x4_bf16x4(ww[3], sycl::uint2(x1.z(), x1.w()), a);
                            const float v = sg16_sum(sg, a) * rscale;
                            if (lane == 0) {
                                ybuf[ybase + MaxM * kTopK + t] =
                                    sigmoid_f(shared_gate_logit[static_cast<std::size_t>(t) * gate_stride]) * v;
                            }
                        }
                    } else {
                        const auto wc0 = *reinterpret_cast<const sycl::uint4*>(sr + lane * 16);
                        const auto wc1 = *reinterpret_cast<const sycl::uint4*>(sr + 256 + lane * 16);
                        for (int t = 0; t < M; ++t) {
                            const __nv_bfloat16* xt = shared_h + static_cast<std::size_t>(t) * kK;
                            float a = 0.0f;
                            const auto x00 = *reinterpret_cast<const sycl::uint4*>(xt + lane * 16);
                            const auto x01 = *reinterpret_cast<const sycl::uint4*>(xt + lane * 16 + 8);
                            a = fma_e4m3x4_bf16x4(wc0.x(), sycl::uint2(x00.x(), x00.y()), a);
                            a = fma_e4m3x4_bf16x4(wc0.y(), sycl::uint2(x00.z(), x00.w()), a);
                            a = fma_e4m3x4_bf16x4(wc0.z(), sycl::uint2(x01.x(), x01.y()), a);
                            a = fma_e4m3x4_bf16x4(wc0.w(), sycl::uint2(x01.z(), x01.w()), a);
                            const auto x10 = *reinterpret_cast<const sycl::uint4*>(xt + 256 + lane * 16);
                            const auto x11 = *reinterpret_cast<const sycl::uint4*>(xt + 256 + lane * 16 + 8);
                            a = fma_e4m3x4_bf16x4(wc1.x(), sycl::uint2(x10.x(), x10.y()), a);
                            a = fma_e4m3x4_bf16x4(wc1.y(), sycl::uint2(x10.z(), x10.w()), a);
                            a = fma_e4m3x4_bf16x4(wc1.z(), sycl::uint2(x11.x(), x11.y()), a);
                            a = fma_e4m3x4_bf16x4(wc1.w(), sycl::uint2(x11.z(), x11.w()), a);
                            const float v = sg16_sum(sg, a) * rscale;
                            if (lane == 0) {
                                ybuf[ybase + MaxM * kTopK + t] =
                                    sigmoid_f(shared_gate_logit[static_cast<std::size_t>(t) * gate_stride]) * v;
                            }
                        }
                    }
                }

                // Subgroup-private combine (no cross-SG barrier needed!): lane t handles token t.
                sycl::group_barrier(sg);
                if (lane < M) {
                    const int t = lane;
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < kTopK; ++k) {
                        const int sl = t * kTopK + k;
                        sum = sycl::fma(wts[sl], ybuf[ybase + sl], sum);
                    }
                    if constexpr (FuseShared) {
                        sum += ybuf[ybase + MaxM * kTopK + t];
                    } else if (y_shared != nullptr) {
                        sum += y_shared[static_cast<std::size_t>(t) * kH + ch];
                    }
                    if constexpr (PartialOut) {
                        if constexpr (std::is_same_v<TPartial, float>) {
                            y_partial[static_cast<std::size_t>(t) * kH + ch] = sum;
                        } else {
                            y_partial[static_cast<std::size_t>(t) * kH + ch] =
                                __float2bfloat16_rn(sum);
                        }
                    } else {
                        const float* injp = inj + static_cast<std::size_t>(t) * 4;
                        float* xbase =
                            X + static_cast<std::size_t>(t) * dims::kStreamHidden + ch;
                        xbase[0 * kH] = sycl::fma(injp[0], sum, xbase[0 * kH]);
                        xbase[1 * kH] = sycl::fma(injp[1], sum, xbase[1 * kH]);
                        xbase[2 * kH] = sycl::fma(injp[2], sum, xbase[2 * kH]);
                        xbase[3 * kH] = sycl::fma(injp[3], sum, xbase[3 * kH]);
                    }
                }
            });
    });
}

// ------------------------------------------------------------------ prefill kernels

template <int Inter>
void launch_prefill_up(sycl::queue& q, const __nv_bfloat16* x, const Nvfp4Experts& experts,
                       const MoePrefillWorkspace& ws, int max_tiles) {
    constexpr int kK = kH;
    constexpr int kR = 2 * Inter;
    constexpr int kCB = kK / 2;
    constexpr int kSB = kK / 16;
    constexpr int kChPerWg = 4;
    constexpr int kWg = kChPerWg * 16;  // 64
    constexpr int kMB = 8;

    const int n_i_blocks = Inter / kChPerWg;
    const auto* w13 = experts.w13;
    const auto* w13_scale = experts.w13_scale;
    const auto* gfac_ptr = experts.w13_gate_factor;
    const auto* ufac_ptr = experts.w13_up_factor;

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(max_tiles),
                                         static_cast<std::size_t>(n_i_blocks) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tile_idx = static_cast<int>(item.get_group(0));
            if (tile_idx >= *ws.tiles_n) return;
            const int i_blk = static_cast<int>(item.get_group(1));
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int4 tile = ws.tiles[tile_idx];
            const int e = tile.x;
            const int pb = tile.y;
            const int n = tile.z;
            const int ch = i_blk * kChPerWg + sg_id;

            const std::size_t row_g = static_cast<std::size_t>(e) * kR + 2 * ch;
            const std::size_t row_u = row_g + 1;
            const std::uint8_t* wg_row = w13 + row_g * kCB;
            const std::uint8_t* sg_row = w13_scale + row_g * kSB;
            const std::uint8_t* wu_row = w13 + row_u * kCB;
            const std::uint8_t* su_row = w13_scale + row_u * kSB;
            const float gfac = gfac_ptr[e];
            const float ufac = ufac_ptr[e];

            for (int m0 = 0; m0 < n; m0 += kMB) {
                const int cnt = (n - m0 < kMB) ? (n - m0) : kMB;
                int toks[kMB];
                for (int u = 0; u < cnt; ++u) toks[u] = ws.pair_token[pb + m0 + u];

                float acc_g[kMB];
                float acc_u[kMB];
#pragma unroll
                for (int u = 0; u < kMB; ++u) {
                    acc_g[u] = 0.0f;
                    acc_u[u] = 0.0f;
                }

                for (int p = lane; p < kK / 32; p += 16) {
                    const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + p * 16);
                    const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + p * 16);
                    const std::uint16_t scg = *reinterpret_cast<const std::uint16_t*>(sg_row + p * 2);
                    const std::uint16_t scu = *reinterpret_cast<const std::uint16_t*>(su_row + p * 2);
                    dot32_nvfp4_gate_up_mtok<kMB>(wcg, scg, wcu, scu, x, kK, p * 32, toks, cnt,
                                                  acc_g, acc_u);
                }

                for (int u = 0; u < cnt; ++u) {
                    const float g = sg16_sum(sg, acc_g[u]) * gfac;
                    const float up = sg16_sum(sg, acc_u[u]) * ufac;
                    if (lane == 0) {
                        ws.act[static_cast<std::size_t>(pb + m0 + u) * Inter + ch] =
                            __float2bfloat16_rn(silu_f(g) * up);
                    }
                }
            }
        });
}

template <int Inter>
void launch_prefill_down(sycl::queue& q, const Nvfp4Experts& experts,
                         const MoePrefillWorkspace& ws, int max_tiles) {
    constexpr int kK = Inter;
    constexpr int kR = kH;
    constexpr int kCB = kK / 2;
    constexpr int kSB = kK / 16;
    constexpr int kChPerWg = 8;
    constexpr int kWg = kChPerWg * 16;  // 128
    constexpr int kMB = 8;

    const int n_ch_blocks = kR / kChPerWg;
    const auto* w2 = experts.w2;
    const auto* w2_scale = experts.w2_scale;
    const auto* w2_fac = experts.w2_factor;

    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(max_tiles),
                                         static_cast<std::size_t>(n_ch_blocks) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tile_idx = static_cast<int>(item.get_group(0));
            if (tile_idx >= *ws.tiles_n) return;
            const int ch_blk = static_cast<int>(item.get_group(1));
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int4 tile = ws.tiles[tile_idx];
            const int e = tile.x;
            const int pb = tile.y;
            const int n = tile.z;
            const int ch = ch_blk * kChPerWg + sg_id;

            const std::size_t row = static_cast<std::size_t>(e) * kR + ch;
            const std::uint8_t* wr = w2 + row * kCB;
            const std::uint8_t* sr = w2_scale + row * kSB;
            const float wf = w2_fac[e];

            for (int m0 = 0; m0 < n; m0 += kMB) {
                const int cnt = (n - m0 < kMB) ? (n - m0) : kMB;
                float acc[kMB];
#pragma unroll
                for (int u = 0; u < kMB; ++u) acc[u] = 0.0f;

                int pslots[kMB];
#pragma unroll
                for (int u = 0; u < kMB; ++u) pslots[u] = pb + m0 + u;
                if constexpr (kK == 512) {
                    const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + lane * 16);
                    const std::uint16_t sc2 =
                        *reinterpret_cast<const std::uint16_t*>(sr + lane * 2);
                    dot32_nvfp4_bf16_mtok<kMB>(wc, sc2, ws.act, kK, lane * 32, pslots, cnt, acc);
                } else {
                    const auto wc = *reinterpret_cast<const sycl::uint2*>(wr + lane * 8);
                    dot16_nvfp4_bf16_mtok<kMB>(wc, sr[lane], ws.act, kK, lane * 16, pslots, cnt,
                                               acc);
                }

                for (int u = 0; u < cnt; ++u) {
                    const float val = sg16_sum(sg, acc[u]) * wf;
                    if (lane == 0) {
                        const int dst_pair = ws.pair_dst[pb + m0 + u];
                        ws.down[static_cast<std::size_t>(dst_pair) * kH + ch] =
                            __float2bfloat16_rn(val);
                    }
                }
            }
        });
}

}  // namespace

// ------------------------------------------------------------------ public decode API

std::size_t moe_decode_workspace_bytes() {
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * kMaxM * kTopK);
    off = align_up<256>(off + sizeof(float) * kMaxM * kTopK);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * kMaxM * kTopK * kI);
    off = align_up<256>(off + sizeof(std::uint32_t));
    return off;
}

MoeDecodeWorkspace make_moe_decode_workspace(void* base) {
    auto* p = static_cast<std::uint8_t*>(base);
    MoeDecodeWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kMaxM * kTopK);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * kMaxM * kTopK);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * kMaxM * kTopK * kI);
    ws.route_done = reinterpret_cast<std::uint32_t*>(p + off);
    return ws;
}

void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxM, "moe_route_decode: M must be in 1..16");
    require(router_logits && idx && wts, "moe_route_decode: null pointer");
    require(router_ld >= kE, "moe_route_decode: router_ld < 256");

    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(M) * 16, static_cast<std::size_t>(M) * 16),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const int t = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const float* row = router_logits + static_cast<std::int64_t>(t) * router_ld;
            route_one_token_fast32(sg, lane, row, t, idx, wts);
        });
}

void moe_router_route_decode(const __nv_bfloat16* x, const __nv_bfloat16* router_w, std::int32_t M,
                             float* router_logits, std::int32_t* idx, float* wts,
                             std::uint32_t* done_counter, cudaStream_t stream) {
    require(M >= 1 && M <= kMaxM, "moe_router_route_decode: M must be in 1..16");
    require(x && router_w && router_logits && idx && wts && done_counter,
            "moe_router_route_decode: null pointer");
    auto& q = sycl_rt::queue(stream);
    switch (M) {
    case 1: launch_moe_router_route_decode<1>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 2: launch_moe_router_route_decode<2>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 3: launch_moe_router_route_decode<3>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 4: launch_moe_router_route_decode<4>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 5: launch_moe_router_route_decode<5>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 6: launch_moe_router_route_decode<6>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 7: launch_moe_router_route_decode<7>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    case 8: launch_moe_router_route_decode<8>(q, x, router_w, router_logits, idx, wts, done_counter); return;
    default:
        launch_moe_router_route_decode_wide(q, x, router_w, M, router_logits, idx, wts, done_counter);
        return;
    }
}

void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   std::int32_t tp) {
    (void)pdl;
    require(M >= 1 && M <= kMaxM, "moe_up_decode: M must be in 1..16");
    require(tp == 1 || tp == 2, "moe_up_decode: tp must be 1 or 2");
    require(x && idx && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && act,
            "moe_up_decode: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        if (M == 1) {
            launch_moe_up_decode<kI, 1>(q, x, M, idx, experts, act);
        } else if (M <= 8) {
            launch_moe_up_decode<kI, 8>(q, x, M, idx, experts, act);
        } else {
            launch_moe_up_decode<kI, kMaxM>(q, x, M, idx, experts, act);
        }
    } else {
        if (M == 1) {
            launch_moe_up_decode<kI / 2, 1>(q, x, M, idx, experts, act);
        } else if (M <= 8) {
            launch_moe_up_decode<kI / 2, 8>(q, x, M, idx, experts, act);
        } else {
            launch_moe_up_decode<kI / 2, kMaxM>(q, x, M, idx, experts, act);
        }
    }
}

void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             std::int32_t tp) {
    (void)pdl;
    require(M >= 1 && M <= kMaxM, "moe_down_combine_decode: M must be in 1..16");
    require(tp == 1 || tp == 2, "moe_down_combine_decode: tp must be 1 or 2");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && inj && X,
            "moe_down_combine_decode: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        if (M == 1) {
            launch_moe_down_decode<kI, 1, false, float>(q, act, M, idx, wts, experts, y_shared,
                                                        inj, X, nullptr);
        } else if (M <= 8) {
            launch_moe_down_decode<kI, 8, false, float>(q, act, M, idx, wts, experts, y_shared,
                                                        inj, X, nullptr);
        } else {
            launch_moe_down_decode<kI, kMaxM, false, float>(q, act, M, idx, wts, experts, y_shared,
                                                            inj, X, nullptr);
        }
    } else {
        if (M == 1) {
            launch_moe_down_decode<kI / 2, 1, false, float>(q, act, M, idx, wts, experts, y_shared,
                                                            inj, X, nullptr);
        } else if (M <= 8) {
            launch_moe_down_decode<kI / 2, 8, false, float>(q, act, M, idx, wts, experts, y_shared,
                                                            inj, X, nullptr);
        } else {
            launch_moe_down_decode<kI / 2, kMaxM, false, float>(q, act, M, idx, wts, experts,
                                                                y_shared, inj, X, nullptr);
        }
    }
}

void moe_down_partial_decode_bf16(const __nv_bfloat16* act, std::int32_t M,
                                  const std::int32_t* idx, const float* wts,
                                  const Nvfp4Experts& experts, const float* y_shared,
                                  __nv_bfloat16* y_out, bool pdl, cudaStream_t stream,
                                  std::int32_t tp) {
    (void)pdl;
    require(M >= 1 && M <= kMaxM, "moe_down_partial_decode_bf16: M must be in 1..16");
    require(tp == 2, "moe_down_partial_decode_bf16: tp must be 2");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && y_out,
            "moe_down_partial_decode_bf16: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (M == 1) {
        launch_moe_down_decode<kI / 2, 1, true, __nv_bfloat16>(q, act, M, idx, wts, experts,
                                                               y_shared, nullptr, nullptr, y_out);
    } else if (M <= 8) {
        launch_moe_down_decode<kI / 2, 8, true, __nv_bfloat16>(q, act, M, idx, wts, experts,
                                                               y_shared, nullptr, nullptr, y_out);
    } else {
        launch_moe_down_decode<kI / 2, kMaxM, true, __nv_bfloat16>(
            q, act, M, idx, wts, experts, y_shared, nullptr, nullptr, y_out);
    }
}

void moe_down_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M,
                                 const std::int32_t* idx, const float* wts,
                                 const Nvfp4Experts& experts, const float* y_shared, float* y_out,
                                 bool pdl, cudaStream_t stream, std::int32_t tp) {
    (void)pdl;
    require(M >= 1 && M <= kMaxM, "moe_down_partial_decode_f32: M must be in 1..16");
    require(tp == 2, "moe_down_partial_decode_f32: tp must be 2");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor && y_out,
            "moe_down_partial_decode_f32: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (M == 1) {
        launch_moe_down_decode<kI / 2, 1, true, float>(q, act, M, idx, wts, experts, y_shared,
                                                       nullptr, nullptr, y_out);
    } else if (M <= 8) {
        launch_moe_down_decode<kI / 2, 8, true, float>(q, act, M, idx, wts, experts, y_shared,
                                                       nullptr, nullptr, y_out);
    } else {
        launch_moe_down_decode<kI / 2, kMaxM, true, float>(q, act, M, idx, wts, experts, y_shared,
                                                           nullptr, nullptr, y_out);
    }
}

void moe_up_shared_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                          const Nvfp4Experts& experts, const std::uint8_t* shared_gu_codes,
                          const __nv_bfloat16* shared_gu_scales, __nv_bfloat16* act,
                          __nv_bfloat16* shared_h, cudaStream_t stream, std::int32_t tp) {
    require(M >= 1 && M <= kMaxM, "moe_up_shared_decode: M must be in 1..16");
    require(tp == 1 || tp == 2, "moe_up_shared_decode: tp must be 1 or 2");
    require(x && idx && experts.w13 && experts.w13_scale && experts.w13_gate_factor &&
                experts.w13_up_factor && shared_gu_codes && shared_gu_scales && act && shared_h,
            "moe_up_shared_decode: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        if (M == 1) {
            launch_moe_up_decode<kI, 1, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                              shared_gu_scales, shared_h);
        } else if (M <= 8) {
            launch_moe_up_decode<kI, 8, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                              shared_gu_scales, shared_h);
        } else {
            launch_moe_up_decode<kI, kMaxM, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                                  shared_gu_scales, shared_h);
        }
    } else {
        if (M == 1) {
            launch_moe_up_decode<kI / 2, 1, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                                  shared_gu_scales, shared_h);
        } else if (M <= 8) {
            launch_moe_up_decode<kI / 2, 8, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                                  shared_gu_scales, shared_h);
        } else {
            launch_moe_up_decode<kI / 2, kMaxM, true>(q, x, M, idx, experts, act, shared_gu_codes,
                                                      shared_gu_scales, shared_h);
        }
    }
}

void moe_down_shared_combine_decode(const __nv_bfloat16* act, std::int32_t M,
                                    const std::int32_t* idx, const float* wts,
                                    const Nvfp4Experts& experts, const __nv_bfloat16* shared_h,
                                    const std::uint8_t* shared_dn_codes,
                                    const __nv_bfloat16* shared_dn_scales,
                                    const float* shared_gate_logit, std::int32_t gate_stride,
                                    const float* inj, float* X, cudaStream_t stream,
                                    std::int32_t tp) {
    require(M >= 1 && M <= kMaxM, "moe_down_shared_combine_decode: M must be in 1..16");
    require(tp == 1 || tp == 2, "moe_down_shared_combine_decode: tp must be 1 or 2");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor &&
                shared_h && shared_dn_codes && shared_dn_scales && shared_gate_logit && inj && X,
            "moe_down_shared_combine_decode: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        if (M == 1) {
            launch_moe_down_decode<kI, 1, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        } else if (M <= 8) {
            launch_moe_down_decode<kI, 8, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        } else {
            launch_moe_down_decode<kI, kMaxM, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        }
    } else {
        if (M == 1) {
            launch_moe_down_decode<kI / 2, 1, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        } else if (M <= 8) {
            launch_moe_down_decode<kI / 2, 8, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        } else {
            launch_moe_down_decode<kI / 2, kMaxM, false, float, true>(
                q, act, M, idx, wts, experts, nullptr, inj, X, nullptr, shared_h, shared_dn_codes,
                shared_dn_scales, shared_gate_logit, gate_stride);
        }
    }
}

void moe_down_shared_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M,
                                        const std::int32_t* idx, const float* wts,
                                        const Nvfp4Experts& experts, const __nv_bfloat16* shared_h,
                                        const std::uint8_t* shared_dn_codes,
                                        const __nv_bfloat16* shared_dn_scales,
                                        const float* shared_gate_logit, std::int32_t gate_stride,
                                        float* y_out, cudaStream_t stream, std::int32_t tp) {
    require(M >= 1 && M <= kMaxM, "moe_down_shared_partial_decode_f32: M must be in 1..16");
    require(tp == 2, "moe_down_shared_partial_decode_f32: tp must be 2");
    require(act && idx && wts && experts.w2 && experts.w2_scale && experts.w2_factor &&
                shared_h && shared_dn_codes && shared_dn_scales && shared_gate_logit && y_out,
            "moe_down_shared_partial_decode_f32: null pointer");
    auto& q = sycl_rt::queue(stream);
    if (M == 1) {
        launch_moe_down_decode<kI / 2, 1, true, float, true>(
            q, act, M, idx, wts, experts, nullptr, nullptr, nullptr, y_out, shared_h,
            shared_dn_codes, shared_dn_scales, shared_gate_logit, gate_stride);
    } else if (M <= 8) {
        launch_moe_down_decode<kI / 2, 8, true, float, true>(
            q, act, M, idx, wts, experts, nullptr, nullptr, nullptr, y_out, shared_h,
            shared_dn_codes, shared_dn_scales, shared_gate_logit, gate_stride);
    } else {
        launch_moe_down_decode<kI / 2, kMaxM, true, float, true>(
            q, act, M, idx, wts, experts, nullptr, nullptr, nullptr, y_out, shared_h,
            shared_dn_codes, shared_dn_scales, shared_gate_logit, gate_stride);
    }
}

// ------------------------------------------------------------------ public prefill API

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens) {
    if (max_tokens <= 0) return 0;
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    std::size_t off = 0;
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);             // idx
    off = align_up<256>(off + sizeof(float) * pairs);                    // wts
    off = align_up<256>(off + sizeof(std::int32_t) * kE);                // counts
    off = align_up<256>(off + sizeof(std::int32_t));                     // tiles_n
    off = align_up<256>(off + sizeof(int4) * tiles);                     // tiles
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);             // pair_token
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);             // pair_dst
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kI);       // act
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kH);       // down
    return off;
}

MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens) {
    auto* p = static_cast<std::uint8_t*>(base);
    const std::size_t pairs = static_cast<std::size_t>(max_tokens) * kTopK;
    const std::size_t tiles = static_cast<std::size_t>(moe_tiles_capacity(max_tokens));
    MoePrefillWorkspace ws{};
    std::size_t off = 0;
    ws.idx = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.wts = reinterpret_cast<float*>(p + off);
    off = align_up<256>(off + sizeof(float) * pairs);
    ws.counts = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * kE);
    ws.tiles_n = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t));
    ws.tiles = reinterpret_cast<int4*>(p + off);
    off = align_up<256>(off + sizeof(int4) * tiles);
    ws.pair_token = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.pair_dst = reinterpret_cast<std::int32_t*>(p + off);
    off = align_up<256>(off + sizeof(std::int32_t) * pairs);
    ws.act = reinterpret_cast<__nv_bfloat16*>(p + off);
    off = align_up<256>(off + sizeof(__nv_bfloat16) * pairs * kI);
    ws.down = reinterpret_cast<__nv_bfloat16*>(p + off);
    return ws;
}

void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 std::int32_t tp, float* y_partial_out) {
    if (T <= 0) return;
    if (tp != 1 && tp != 2) throw std::invalid_argument("moe_prefill: tp must be 1 or 2");
    auto& q = sycl_rt::queue(stream);

    q.memset(ws.counts, 0, sizeof(std::int32_t) * kE);

    // Stage 1: per-token softmax + top-8 + counts histogram.
    constexpr int kRouteWg = 256;  // 16 SG16 subgroups = 16 tokens per WG
    const std::size_t route_groups = static_cast<std::size_t>(div_up(T, 16));
    q.parallel_for(
        sycl::nd_range<1>(route_groups * kRouteWg, kRouteWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const int t = static_cast<int>(item.get_group_linear_id()) * 16 +
                          static_cast<int>(sg.get_group_linear_id());
            if (t >= T) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const float* row = router_logits + static_cast<std::int64_t>(t) * router_ld;

            route_one_token_fast32(sg, lane, row, t, ws.idx, ws.wts);
            if (lane < kTopK) {
                const std::int32_t e = ws.idx[static_cast<std::size_t>(t) * kTopK + lane];
                sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    cref(ws.counts[e]);
                cref.fetch_add(1);
            }
        });

    // Stage 2: prefix-sum experts into tiles and scatter pair_token / pair_dst.
    const int tm = moe_tile_rows(T);
    const int max_tiles = moe_max_tiles_for(T, tm);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<int, 1> offs(kE, cgh);
        sycl::local_accessor<int, 1> tile0(kE + 1, cgh);
        sycl::local_accessor<int, 1> cursor(kE, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = static_cast<int>(item.get_local_linear_id());
                if (tid == 0) {
                    int o = 0;
                    int tl = 0;
                    for (int e = 0; e < kE; ++e) {
                        const int c = ws.counts[e];
                        offs[e] = o;
                        tile0[e] = tl;
                        o += c;
                        tl += (c + tm - 1) / tm;
                    }
                    tile0[kE] = tl;
                    *ws.tiles_n = tl;
                }
                cursor[tid] = 0;
                sycl::group_barrier(item.get_group());

                const int c = ws.counts[tid];
                for (int i = 0; i * tm < c; ++i) {
                    const int cnt = (c - i * tm < tm) ? (c - i * tm) : tm;
                    ws.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * tm, cnt, 0);
                }

                for (int p = tid; p < T * kTopK; p += 256) {
                    const int e = ws.idx[p];
                    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        cur_ref(cursor[e]);
                    const int pos = offs[e] + cur_ref.fetch_add(1);
                    ws.pair_token[pos] = p / kTopK;
                    ws.pair_dst[pos] = p;
                }
            });
    });

    // Stage 3: grouped NVFP4 Up + Down.
    if (tp == 1) {
        launch_prefill_up<kI>(q, x, experts, ws, max_tiles);
        launch_prefill_down<kI>(q, experts, ws, max_tiles);
    } else {
        launch_prefill_up<kI / 2>(q, x, experts, ws, max_tiles);
        launch_prefill_down<kI / 2>(q, experts, ws, max_tiles);
    }

    // Stage 4: weighted combine + y_shared + 4-stream GR write (or y_partial_out).
    constexpr int kCombWg = kH / 4;  // 512 threads, each owns 4 channels
    const bool partial = (y_partial_out != nullptr);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(T) * kCombWg, kCombWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int t = static_cast<int>(item.get_group_linear_id());
            const int c = static_cast<int>(item.get_local_linear_id());
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const __nv_bfloat16* dp =
                    ws.down + (static_cast<std::size_t>(t) * kTopK + k) * kH + 4 * c;
                const float wk = ws.wts[static_cast<std::size_t>(t) * kTopK + k];
                acc[0] = sycl::fma(static_cast<float>(dp[0]), wk, acc[0]);
                acc[1] = sycl::fma(static_cast<float>(dp[1]), wk, acc[1]);
                acc[2] = sycl::fma(static_cast<float>(dp[2]), wk, acc[2]);
                acc[3] = sycl::fma(static_cast<float>(dp[3]), wk, acc[3]);
            }
            if (y_shared != nullptr) {
                const auto ys = *reinterpret_cast<const sycl::float4*>(
                    y_shared + static_cast<std::size_t>(t) * kH + 4 * c);
                acc[0] += ys.x();
                acc[1] += ys.y();
                acc[2] += ys.z();
                acc[3] += ys.w();
            }
            if (partial) {
                *reinterpret_cast<sycl::float4*>(
                    y_partial_out + static_cast<std::size_t>(t) * kH + 4 * c) =
                    sycl::float4(acc[0], acc[1], acc[2], acc[3]);
            } else {
                const auto g = *reinterpret_cast<const sycl::float4*>(
                    inj + static_cast<std::size_t>(t) * 4);
                const float gs[4] = {g.x(), g.y(), g.z(), g.w()};
#pragma unroll
                for (int s = 0; s < dims::kStreams; ++s) {
                    auto* dst = reinterpret_cast<sycl::float4*>(
                        X + (static_cast<std::size_t>(t) * dims::kStreams + s) * kH + 4 * c);
                    sycl::float4 xv = *dst;
                    xv.x() = sycl::fma(gs[s], acc[0], xv.x());
                    xv.y() = sycl::fma(gs[s], acc[1], xv.y());
                    xv.z() = sycl::fma(gs[s], acc[2], xv.z());
                    xv.w() = sycl::fma(gs[s], acc[3], xv.w());
                    *dst = xv;
                }
            }
        });
}

}  // namespace qwengine::kernels
