// SYCL implementation of PLE kernels for Qwen4-35B-A3B:
// FP8 E4M3 n-gram row dequantization, gated value / dilated conv mixer, and speculative fold.

#include "kernels/ple/ple.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using dims::kHidden;
using dims::kPleConvDilation;
using dims::kPleConvState;
using dims::kPleConvTaps;
using dims::kRmsEps;
using dims::kStreamHidden;
using dims::kStreams;
using namespace sycl_util;

inline constexpr int kTokenRawBytes  = dims::kPleHeads * dims::kPleRowBytes;  // 2048
inline constexpr int kDequantThreads = kHidden / 8;                           // 256
inline constexpr int kMixThreads     = 256;
inline constexpr int kMixPerThread   = kHidden / kMixThreads;                 // 8
inline constexpr int kMixSubGroups   = kMixThreads / 16;                      // 16
inline constexpr int kConvThreads    = 256;
inline constexpr int kChunksPerToken = kStreamHidden / 8;                     // 1024
inline constexpr int kFoldThreads    = 128;

static_assert(kTokenRawBytes == kHidden);
static_assert(kMixPerThread * kMixThreads == kHidden);

inline float round_bf16(float x) {
    return static_cast<float>(__float2bfloat16_rn(x));
}

template <typename LocalAcc>
inline float ple_block_sum(float v, sycl::nd_item<1> item, LocalAcc& red) {
    auto sg = item.get_sub_group();
    v = sg16_sum(sg, v);
    if (sg.get_local_linear_id() == 0) {
        red[sg.get_group_linear_id()] = v;
    }
    sycl::group_barrier(item.get_group());
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kMixSubGroups; ++w) {
        s += red[w];
    }
    sycl::group_barrier(item.get_group());
    return s;
}

constexpr std::int64_t kPleSlotElems =
    static_cast<std::int64_t>(kPleConvState) * kStreamHidden;

template <bool DeviceCount>
void launch_ple_fold(sycl::queue& q, __nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
                     const std::int32_t* n_commit, std::int32_t n_scalar, std::int32_t max_commit,
                     const std::int32_t* single_slot = nullptr) {
    const std::size_t groups = static_cast<std::size_t>(div_up(kChunksPerToken, kFoldThreads));
    q.parallel_for(
        sycl::nd_range<1>(groups * kFoldThreads, kFoldThreads),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int chunk = static_cast<int>(item.get_global_linear_id());
            if (chunk >= kChunksPerToken) return;
            int n = DeviceCount ? *n_commit : n_scalar;
            n = n < 0 ? 0 : (n > max_commit ? max_commit : n);
            if (n == 0) return;
            const std::int64_t slot_off =
                single_slot ? static_cast<std::int64_t>(*single_slot) * kPleSlotElems : 0;
            __nv_bfloat16* state_row = conv_state + slot_off;
            const int ch0 = chunk * 8;
#pragma unroll
            for (int i = 0; i < kPleConvState; ++i) {
                const int j = n + i;
                const __nv_bfloat16* src =
                    (j < kPleConvState)
                        ? (state_row + static_cast<std::int64_t>(j) * kStreamHidden + ch0)
                        : (c_record + static_cast<std::int64_t>(j - kPleConvState) * kStreamHidden +
                           ch0);
                auto* dst = state_row + static_cast<std::int64_t>(i) * kStreamHidden + ch0;
                const auto v = *reinterpret_cast<const sycl::uint4*>(src);
                *reinterpret_cast<sycl::uint4*>(dst) = v;
            }
        });
}

void launch_ple_gate(sycl::queue& q, const float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* c_record, float* gate_sig,
                     std::int32_t T) {
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(kMixSubGroups, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T) * kStreams * kMixThreads, kMixThreads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int s = wg % kStreams;
                const int t = wg / kStreams;
                const int tid = static_cast<int>(item.get_local_linear_id());

                const std::int64_t group = static_cast<std::int64_t>(t) * kStreamHidden + s * kHidden;
                const float* nk = w.norm_key + s * kHidden;
                const float* nq = w.norm_query + s * kHidden;
                const float* nc = w.norm_conv + s * kHidden;

                float kv[kMixPerThread];
                float xv[kMixPerThread];
                float sk = 0.0f;
                float sx = 0.0f;
#pragma unroll
                for (int i = 0; i < kMixPerThread; ++i) {
                    const int d = tid + i * kMixThreads;
                    kv[i] = static_cast<float>(K[group + d]);
                    xv[i] = X[group + d];
                    sk = sycl::fma(kv[i], kv[i], sk);
                    sx = sycl::fma(xv[i], xv[i], sx);
                }
                sk = ple_block_sum(sk, item, red);
                sx = ple_block_sum(sx, item, red);
                const float rk = 1.0f / sycl::sqrt(sk / static_cast<float>(kHidden) + kRmsEps);
                const float rx = 1.0f / sycl::sqrt(sx / static_cast<float>(kHidden) + kRmsEps);

                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kMixPerThread; ++i) {
                    const int d = tid + i * kMixThreads;
                    const float kn = round_bf16(kv[i] * rk * nk[d]);
                    const float qn = round_bf16(xv[i] * rx * nq[d]);
                    dot = sycl::fma(kn, qn, dot);
                }
                dot = ple_block_sum(dot, item, red);

                float g = dot / 45.254833995939045f;  // sqrt(2048)
                g = (g == 0.0f) ? 0.0f : sycl::copysign(sycl::sqrt(sycl::fmax(sycl::fabs(g), 1e-6f)), g);
                const float sig = 1.0f / (1.0f + sycl::exp(-g));

                const __nv_bfloat16* v = V + static_cast<std::int64_t>(t) * kHidden;
                float gv[kMixPerThread];
                float sg = 0.0f;
#pragma unroll
                for (int i = 0; i < kMixPerThread; ++i) {
                    const int d = tid + i * kMixThreads;
                    gv[i] = round_bf16(sig * static_cast<float>(v[d]));
                    sg = sycl::fma(gv[i], gv[i], sg);
                }
                sg = ple_block_sum(sg, item, red);
                const float rc = 1.0f / sycl::sqrt(sg / static_cast<float>(kHidden) + kRmsEps);

#pragma unroll
                for (int i = 0; i < kMixPerThread; ++i) {
                    const int d = tid + i * kMixThreads;
                    c_record[group + d] = __float2bfloat16_rn(gv[i] * rc * nc[d]);
                }
                if (tid == 0) {
                    gate_sig[t * kStreams + s] = sig;
                }
            });
    });
}

}  // namespace

void ple_dequant(const std::uint8_t* rows, std::int32_t T, float weight_scale, __nv_bfloat16* E,
                 cudaStream_t stream) {
    if (T == 0) return;
    if (reinterpret_cast<std::uintptr_t>(rows) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(E) % 16 != 0) {
        throw std::invalid_argument("ple_dequant: rows and E must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(T) * kDequantThreads, kDequantThreads),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int t = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            const auto* src =
                reinterpret_cast<const sycl::uint2*>(rows + static_cast<std::int64_t>(t) * kTokenRawBytes +
                                                     tid * 8);
            const sycl::uint2 raw = *src;
            const std::uint32_t words[2] = {raw.x(), raw.y()};
            alignas(16) __nv_bfloat16 out[8];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const sycl::half2 a = e4m3x2_to_half2(static_cast<std::uint16_t>(words[i] & 0xffffu));
                const sycl::half2 b = e4m3x2_to_half2(static_cast<std::uint16_t>(words[i] >> 16));
                out[4 * i + 0] = __float2bfloat16_rn(static_cast<float>(a.x()) * weight_scale);
                out[4 * i + 1] = __float2bfloat16_rn(static_cast<float>(a.y()) * weight_scale);
                out[4 * i + 2] = __float2bfloat16_rn(static_cast<float>(b.x()) * weight_scale);
                out[4 * i + 3] = __float2bfloat16_rn(static_cast<float>(b.y()) * weight_scale);
            }
            *reinterpret_cast<sycl::uint4*>(E + static_cast<std::int64_t>(t) * kHidden + tid * 8) =
                *reinterpret_cast<const sycl::uint4*>(out);
        });
}

std::size_t ple_mix_workspace_bytes(std::int32_t T) {
    return align_up<256>(static_cast<std::size_t>(T) * kStreams * sizeof(float));
}

void ple_mix(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V, const PleMixWeights& w,
             __nv_bfloat16* conv_state, __nv_bfloat16* c_record, std::int32_t T,
             bool commit_state, void* workspace, std::size_t workspace_bytes,
             cudaStream_t stream, const std::int32_t* single_slot) {
    if (T == 0) return;
    if (T < 0 || T > 65535) {
        throw std::invalid_argument("ple_mix: T must be in [0, 65535]");
    }
    if (!commit_state && T > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix: record-only (decode/verify) mode needs T <= kMaxStepTokens");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(T)) {
        throw std::invalid_argument("ple_mix: workspace too small");
    }

    auto& q = sycl_rt::queue(stream);
    auto* gate_sig = static_cast<float*>(workspace);

    // Phase 1: per-(stream, token) gate, GV, and normalized c_record.
    launch_ple_gate(q, X, K, V, w, c_record, gate_sig, T);

    // Phase 2: dilated depthwise conv over c_record / conv_state, added to X.
    const std::int64_t items = static_cast<std::int64_t>(T) * kChunksPerToken;
    const std::size_t conv_groups = static_cast<std::size_t>(div_up<std::int64_t>(items, kConvThreads));
    const float* conv_weight = w.conv_weight;
    q.parallel_for(
        sycl::nd_range<1>(conv_groups * kConvThreads, kConvThreads),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t idx = static_cast<std::int64_t>(item.get_global_linear_id());
            if (idx >= items) return;
            const int t = static_cast<int>(idx / kChunksPerToken);
            const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(t) * kChunksPerToken);
            const int ch0 = chunk * 8;
            const int s = ch0 / kHidden;
            const int d0 = ch0 - s * kHidden;

            const std::int64_t slot_off =
                single_slot ? static_cast<std::int64_t>(*single_slot) * kPleSlotElems : 0;
            const __nv_bfloat16* state_row = conv_state + slot_off;

            const float sig = gate_sig[t * kStreams + s];
            const __nv_bfloat16* v_ptr = V + static_cast<std::int64_t>(t) * kHidden + d0;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = static_cast<float>(v_ptr[e]);
            }

            float taps[kPleConvTaps][8];
#pragma unroll
            for (int j = 0; j < kPleConvTaps; ++j) {
                const int p = t - kPleConvState + j * kPleConvDilation;
                const __nv_bfloat16* src =
                    (p >= 0) ? (c_record + static_cast<std::int64_t>(p) * kStreamHidden + ch0)
                             : (state_row + static_cast<std::int64_t>(kPleConvState + p) * kStreamHidden +
                                ch0);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    taps[j][e] = static_cast<float>(src[e]);
                }
            }

            float* x = X + static_cast<std::int64_t>(t) * kStreamHidden + ch0;
            const auto* wv = reinterpret_cast<const sycl::float4*>(conv_weight) + ch0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const sycl::float4 wt = wv[e];
                float acc = 0.0f;
                acc = sycl::fma(wt.x(), taps[0][e], acc);
                acc = sycl::fma(wt.y(), taps[1][e], acc);
                acc = sycl::fma(wt.z(), taps[2][e], acc);
                acc = sycl::fma(wt.w(), taps[3][e], acc);
                const float gv = round_bf16(sig * v[e]);
                const float act = acc / (1.0f + sycl::exp(-acc));
                x[e] += gv + act;
            }
        });

    if (commit_state) {
        launch_ple_fold<false>(q, conv_state, c_record, nullptr, T, T, single_slot);
    }
}

void ple_mix_batched(float* X, const __nv_bfloat16* K, const __nv_bfloat16* V,
                     const PleMixWeights& w, __nv_bfloat16* conv_states,
                     const std::int32_t* slot_ids, __nv_bfloat16* c_record, std::int32_t B,
                     void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (B == 0) return;
    if (B < 0 || B > dims::kMaxStepTokens) {
        throw std::invalid_argument("ple_mix_batched: B must be in [0, kMaxStepTokens]");
    }
    if (!slot_ids) {
        throw std::invalid_argument("ple_mix_batched: slot_ids must be non-null");
    }
    if (workspace_bytes < ple_mix_workspace_bytes(B)) {
        throw std::invalid_argument("ple_mix_batched: workspace too small");
    }

    auto& q = sycl_rt::queue(stream);
    auto* gate_sig = static_cast<float*>(workspace);

    // Phase 1: per-(stream, slot-token) gate, GV, and normalized c_record.
    launch_ple_gate(q, X, K, V, w, c_record, gate_sig, B);

    // Phase 2: fused per-slot conv + in-place 9-step conv state shift.
    const std::int64_t items = static_cast<std::int64_t>(B) * kChunksPerToken;
    const std::size_t conv_groups = static_cast<std::size_t>(div_up<std::int64_t>(items, kConvThreads));
    const float* conv_weight = w.conv_weight;
    q.parallel_for(
        sycl::nd_range<1>(conv_groups * kConvThreads, kConvThreads),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t idx = static_cast<std::int64_t>(item.get_global_linear_id());
            if (idx >= items) return;
            const int b = static_cast<int>(idx / kChunksPerToken);
            const int chunk = static_cast<int>(idx - static_cast<std::int64_t>(b) * kChunksPerToken);
            const int ch0 = chunk * 8;
            const int s = ch0 / kHidden;
            const int d0 = ch0 - s * kHidden;

            const std::int32_t slot = slot_ids[b];
            __nv_bfloat16* state_row =
                conv_states + static_cast<std::int64_t>(slot) * kPleSlotElems;
            const __nv_bfloat16* c_cur =
                c_record + static_cast<std::int64_t>(b) * kStreamHidden + ch0;

            const float sig = gate_sig[b * kStreams + s];
            const __nv_bfloat16* v_ptr = V + static_cast<std::int64_t>(b) * kHidden + d0;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = static_cast<float>(v_ptr[e]);
            }

            float taps[kPleConvTaps][8];
#pragma unroll
            for (int j = 0; j < kPleConvTaps - 1; ++j) {
                const __nv_bfloat16* src =
                    state_row + static_cast<std::int64_t>(j * kPleConvDilation) * kStreamHidden + ch0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    taps[j][e] = static_cast<float>(src[e]);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                taps[kPleConvTaps - 1][e] = static_cast<float>(c_cur[e]);
            }

            float* x = X + static_cast<std::int64_t>(b) * kStreamHidden + ch0;
            const auto* wv = reinterpret_cast<const sycl::float4*>(conv_weight) + ch0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const sycl::float4 wt = wv[e];
                float acc = 0.0f;
                acc = sycl::fma(wt.x(), taps[0][e], acc);
                acc = sycl::fma(wt.y(), taps[1][e], acc);
                acc = sycl::fma(wt.z(), taps[2][e], acc);
                acc = sycl::fma(wt.w(), taps[3][e], acc);
                const float gv = round_bf16(sig * v[e]);
                const float act = acc / (1.0f + sycl::exp(-acc));
                x[e] += gv + act;
            }

            // Shift conv_state[slot] left by 1 and append c_cur (8 BF16 = 16 B).
            const auto new_vec = *reinterpret_cast<const sycl::uint4*>(c_cur);
#pragma unroll
            for (int i = 0; i < kPleConvState - 1; ++i) {
                const auto* src = state_row + static_cast<std::int64_t>(i + 1) * kStreamHidden + ch0;
                auto* dst = state_row + static_cast<std::int64_t>(i) * kStreamHidden + ch0;
                *reinterpret_cast<sycl::uint4*>(dst) = *reinterpret_cast<const sycl::uint4*>(src);
            }
            *reinterpret_cast<sycl::uint4*>(
                state_row + static_cast<std::int64_t>(kPleConvState - 1) * kStreamHidden + ch0) =
                new_vec;
        });
}

void ple_fold(__nv_bfloat16* conv_state, const __nv_bfloat16* c_record,
              const std::int32_t* n_commit, std::int32_t max_commit, cudaStream_t stream,
              const std::int32_t* single_slot) {
    auto& q = sycl_rt::queue(stream);
    launch_ple_fold<true>(q, conv_state, c_record, n_commit, 0, max_commit, single_slot);
}

}  // namespace qwengine::kernels
