// SYCL implementation of the Qwen4-35B-A3B Vision Transformer (ViT) encoder.
// Exact match to transformers Qwen4MoeVisionModel:
//   - PatchEmbed Conv3d (1152 x 1536 BF16 GEMM + bias) + bilinear (align_corners=true) 48x48 pos_embed
//   - 27 blocks: LayerNorm(1152, eps=1e-6) + QKV + axial 2D RoPE (head_dim=72, theta=10000) +
//     bidirectional varlen multi-head attention + proj + LayerNorm + GELU(tanh) MLP
//   - 2x2 Spatial Merger: LayerNorm(1152) -> reshape(4608) -> FC1 + exact GELU -> FC2(2048)

#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/sycl_codecs.hpp"

#include <oneapi/mkl/blas.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;
namespace vd = vision_dims;

constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

void mkl_bf16_gemm(sycl::queue& q, const __nv_bfloat16* x, const __nv_bfloat16* w,
                   __nv_bfloat16* out, std::int32_t m, std::int32_t n, std::int32_t k) {
    oneapi::mkl::blas::row_major::gemm(
        q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
        static_cast<std::int64_t>(m), static_cast<std::int64_t>(n), static_cast<std::int64_t>(k),
        1.0f, reinterpret_cast<const oneapi::mkl::bfloat16*>(x), static_cast<std::int64_t>(k),
        reinterpret_cast<const oneapi::mkl::bfloat16*>(w), static_cast<std::int64_t>(k), 0.0f,
        reinterpret_cast<oneapi::mkl::bfloat16*>(out), static_cast<std::int64_t>(n));
}

// Compute host-side bilinear interpolation indices/weights (4 taps/patch), 2D (h, w) coords,
// and cu_seqlens matching transformers.vision_utils exactly.
struct VisionPrecomputedHost {
    std::vector<std::int32_t> interp_idx;   // [N * 4]
    std::vector<float> interp_wts;          // [N * 4]
    std::vector<std::int32_t> pos_hw;       // [N * 2]
    std::vector<std::int32_t> cu_seqlens;   // [num_frames + 1]
};

VisionPrecomputedHost build_vision_metadata(const std::vector<VisionGridThw>& grids,
                                            std::int32_t total_patches) {
    VisionPrecomputedHost m;
    m.interp_idx.resize(std::size_t(total_patches) * 4);
    m.interp_wts.resize(std::size_t(total_patches) * 4);
    m.pos_hw.resize(std::size_t(total_patches) * 2);
    m.cu_seqlens.push_back(0);

    constexpr int kSide  = vd::kPosGridSide;   // 48
    constexpr int kMerge = vd::kSpatialMerge;  // 2
    std::int32_t cursor  = 0;

    for (const auto& g : grids) {
        if (g.t <= 0 || g.h <= 0 || g.w <= 0 || (g.h % kMerge) != 0 || (g.w % kMerge) != 0) {
            throw std::invalid_argument("vision_encode: invalid grid_thw");
        }
        const std::int32_t frame_patches = g.h * g.w;
        const std::int32_t blocks_w      = g.w / kMerge;
        const float denom_h              = static_cast<float>(std::max(g.h - 1, 1));
        const float denom_w              = static_cast<float>(std::max(g.w - 1, 1));

        for (std::int32_t ft = 0; ft < g.t; ++ft) {
            m.cu_seqlens.push_back(m.cu_seqlens.back() + frame_patches);
            for (std::int32_t within = 0; within < frame_patches; ++within) {
                const std::int32_t in_col    = within % kMerge;
                const std::int32_t in_row    = (within / kMerge) % kMerge;
                const std::int32_t block_col = (within / (kMerge * kMerge)) % blocks_w;
                const std::int32_t block_row = within / (kMerge * kMerge * blocks_w);
                const std::int32_t row       = block_row * kMerge + in_row;
                const std::int32_t col       = block_col * kMerge + in_col;

                m.pos_hw[std::size_t(cursor) * 2 + 0] = row;
                m.pos_hw[std::size_t(cursor) * 2 + 1] = col;

                const float src_h = static_cast<float>(row) * static_cast<float>(kSide - 1) / denom_h;
                const float src_w = static_cast<float>(col) * static_cast<float>(kSide - 1) / denom_w;
                const int h0      = static_cast<int>(std::floor(src_h));
                const int w0      = static_cast<int>(std::floor(src_w));
                const float dh    = src_h - static_cast<float>(h0);
                const float dw    = src_w - static_cast<float>(w0);
                const int ht0     = std::clamp(h0, 0, kSide - 1);
                const int ht1     = std::clamp(h0 + 1, 0, kSide - 1);
                const int wt0     = std::clamp(w0, 0, kSide - 1);
                const int wt1     = std::clamp(w0 + 1, 0, kSide - 1);
                const float wh0   = std::max(0.0f, 1.0f - dh);
                const float wh1   = std::max(0.0f, dh);
                const float ww0   = std::max(0.0f, 1.0f - dw);
                const float ww1   = std::max(0.0f, dw);

                const std::size_t base = std::size_t(cursor) * 4;
                m.interp_idx[base + 0] = ht0 * kSide + wt0;
                m.interp_idx[base + 1] = ht0 * kSide + wt1;
                m.interp_idx[base + 2] = ht1 * kSide + wt0;
                m.interp_idx[base + 3] = ht1 * kSide + wt1;
                m.interp_wts[base + 0] = wh0 * ww0;
                m.interp_wts[base + 1] = wh0 * ww1;
                m.interp_wts[base + 2] = wh1 * ww0;
                m.interp_wts[base + 3] = wh1 * ww1;
                ++cursor;
            }
        }
    }
    if (cursor != total_patches) {
        throw std::invalid_argument("vision_encode: grid_thw patch count mismatch");
    }
    return m;
}

void launch_patch_bias_pos_add(sycl::queue& q, __nv_bfloat16* hidden, const __nv_bfloat16* bias,
                               const __nv_bfloat16* pos_embed, const std::int32_t* interp_idx,
                               const float* interp_wts, std::int32_t tokens) {
    constexpr int kHidden = vd::kHidden;  // 1152
    constexpr int kWg     = 256;
    const std::size_t total = static_cast<std::size_t>(tokens) * kHidden;
    const std::size_t groups = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const std::int32_t t = static_cast<std::int32_t>(idx / kHidden);
            const std::int32_t d = static_cast<std::int32_t>(idx - std::size_t(t) * kHidden);

            const float h_val =
                static_cast<float>(__float2bfloat16_rn(static_cast<float>(hidden[idx]) +
                                                       static_cast<float>(bias[d])));
            const std::int32_t i0 = interp_idx[std::size_t(t) * 4 + 0];
            const std::int32_t i1 = interp_idx[std::size_t(t) * 4 + 1];
            const std::int32_t i2 = interp_idx[std::size_t(t) * 4 + 2];
            const std::int32_t i3 = interp_idx[std::size_t(t) * 4 + 3];
            const float w0 = interp_wts[std::size_t(t) * 4 + 0];
            const float w1 = interp_wts[std::size_t(t) * 4 + 1];
            const float w2 = interp_wts[std::size_t(t) * 4 + 2];
            const float w3 = interp_wts[std::size_t(t) * 4 + 3];

            float pe = w0 * static_cast<float>(pos_embed[std::size_t(i0) * kHidden + d]);
            pe = sycl::fma(w1, static_cast<float>(pos_embed[std::size_t(i1) * kHidden + d]), pe);
            pe = sycl::fma(w2, static_cast<float>(pos_embed[std::size_t(i2) * kHidden + d]), pe);
            pe = sycl::fma(w3, static_cast<float>(pos_embed[std::size_t(i3) * kHidden + d]), pe);
            const float pe_bf16 = static_cast<float>(__float2bfloat16_rn(pe));
            hidden[idx] = __float2bfloat16_rn(h_val + pe_bf16);
        });
}

void launch_bias_add_residual(sycl::queue& q, __nv_bfloat16* x, const __nv_bfloat16* y,
                              const __nv_bfloat16* bias, std::int32_t rows, std::int32_t cols) {
    constexpr int kWg        = 256;
    const std::size_t total  = static_cast<std::size_t>(rows) * std::size_t(cols);
    const std::size_t groups = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const std::int32_t c = static_cast<std::int32_t>(idx % std::size_t(cols));
            const float yb =
                static_cast<float>(__float2bfloat16_rn(static_cast<float>(y[idx]) +
                                                       static_cast<float>(bias[c])));
            x[idx] = __float2bfloat16_rn(static_cast<float>(x[idx]) + yb);
        });
}

void launch_bias_inplace(sycl::queue& q, __nv_bfloat16* x, const __nv_bfloat16* bias,
                         std::int32_t rows, std::int32_t cols) {
    constexpr int kWg        = 256;
    const std::size_t total  = static_cast<std::size_t>(rows) * std::size_t(cols);
    const std::size_t groups = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const std::int32_t c = static_cast<std::int32_t>(idx % std::size_t(cols));
            x[idx] = __float2bfloat16_rn(static_cast<float>(x[idx]) + static_cast<float>(bias[c]));
        });
}

template <bool TanhApprox>
void launch_bias_gelu(sycl::queue& q, __nv_bfloat16* x, const __nv_bfloat16* bias,
                      std::int32_t rows, std::int32_t cols) {
    constexpr int kWg        = 256;
    const std::size_t total  = static_cast<std::size_t>(rows) * std::size_t(cols);
    const std::size_t groups = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const std::int32_t c = static_cast<std::int32_t>(idx % std::size_t(cols));
            const float v =
                static_cast<float>(__float2bfloat16_rn(static_cast<float>(x[idx]) +
                                                       static_cast<float>(bias[c])));
            float g;
            if constexpr (TanhApprox) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
                g = 0.5f * v * (1.0f + sycl::tanh(inner));
            } else {
                constexpr float kInvSqrt2 = 0.7071067811865475f;
                g = 0.5f * v * (1.0f + sycl::erf(v * kInvSqrt2));
            }
            x[idx] = __float2bfloat16_rn(g);
        });
}

}  // namespace

void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                      __nv_bfloat16* y, std::int32_t rows, std::int32_t cols, float eps,
                      cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    auto& q = sycl_rt::queue(stream);
    constexpr int kWg = 256;
    constexpr int kSgs = kWg / 16;  // 16
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_mean(kSgs, cgh);
        sycl::local_accessor<float, 1> s_var(kSgs, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t row = static_cast<std::int32_t>(item.get_group_linear_id());
                const int tid          = static_cast<int>(item.get_local_linear_id());
                auto sg                = item.get_sub_group();
                const int sg_id        = static_cast<int>(sg.get_group_linear_id());
                const int lane         = static_cast<int>(sg.get_local_linear_id());
                const __nv_bfloat16* xr = x + std::size_t(row) * std::size_t(cols);
                __nv_bfloat16* yr       = y + std::size_t(row) * std::size_t(cols);

                float lsum = 0.0f;
                for (std::int32_t c = tid; c < cols; c += kWg) {
                    lsum += static_cast<float>(xr[c]);
                }
                lsum = sg16_sum(sg, lsum);
                if (lane == 0) s_mean[sg_id] = lsum;
                sycl::group_barrier(item.get_group());
                float total_sum = 0.0f;
                for (int s = 0; s < kSgs; ++s) total_sum += s_mean[s];
                const float mean = total_sum / static_cast<float>(cols);

                float lv = 0.0f;
                for (std::int32_t c = tid; c < cols; c += kWg) {
                    const float d = static_cast<float>(xr[c]) - mean;
                    lv = sycl::fma(d, d, lv);
                }
                lv = sg16_sum(sg, lv);
                if (lane == 0) s_var[sg_id] = lv;
                sycl::group_barrier(item.get_group());
                float total_var = 0.0f;
                for (int s = 0; s < kSgs; ++s) total_var += s_var[s];
                const float inv = sycl::rsqrt(total_var / static_cast<float>(cols) + eps);

                for (std::int32_t c = tid; c < cols; c += kWg) {
                    const float n = (static_cast<float>(xr[c]) - mean) * inv;
                    const float v = sycl::fma(n, static_cast<float>(w[c]), static_cast<float>(b[c]));
                    yr[c] = __float2bfloat16_rn(v);
                }
            });
    });
}

void vision_qkv_bias_rope(const __nv_bfloat16* qkv_in, const __nv_bfloat16* bias,
                          const std::int32_t* pos_hw, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                          __nv_bfloat16* v_out, std::int32_t tokens, cudaStream_t stream) {
    if (tokens <= 0) return;
    auto& q = sycl_rt::queue(stream);
    constexpr int kHeads      = vd::kNumHeads;    // 16
    constexpr int kHeadDim    = vd::kHeadDim;     // 72
    constexpr int kHalfDim    = kHeadDim / 2;     // 36
    constexpr int kAxisFreqs  = kHalfDim / 2;     // 18
    constexpr int kHidden     = vd::kHidden;      // 1152
    constexpr int kQkvDim     = 3 * kHidden;      // 3456
    constexpr int kWg         = 256;

    // 1 thread per (token, head, half_dim_idx) -> tokens * 16 * 36 threads.
    const std::size_t total  = static_cast<std::size_t>(tokens) * kHeads * kHalfDim;
    const std::size_t groups = (total + kWg - 1) / kWg;
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = item.get_global_linear_id();
            if (idx >= total) return;
            const int i          = static_cast<int>(idx % kHalfDim);
            const std::size_t th = idx / kHalfDim;
            const int h          = static_cast<int>(th % kHeads);
            const std::int32_t t = static_cast<std::int32_t>(th / kHeads);

            const int pos_h = pos_hw[std::size_t(t) * 2 + 0];
            const int pos_w = pos_hw[std::size_t(t) * 2 + 1];
            const int f_idx = (i < kAxisFreqs) ? i : (i - kAxisFreqs);
            const float pos = static_cast<float>((i < kAxisFreqs) ? pos_h : pos_w);
            const float inv_freq =
                1.0f / sycl::pow(vd::kVisionRopeTheta,
                                 static_cast<float>(2 * f_idx) / static_cast<float>(kHalfDim));
            const float angle = pos * inv_freq;
            const float c     = sycl::cos(angle);
            const float s     = sycl::sin(angle);

            const std::size_t row_base = std::size_t(t) * kQkvDim;
            const int hd0              = h * kHeadDim + i;
            const int hd1              = hd0 + kHalfDim;

            // Q: [0..1151], K: [1152..2303], V: [2304..3455]
            const float q0 = static_cast<float>(__float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + hd0]) + static_cast<float>(bias[hd0])));
            const float q1 = static_cast<float>(__float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + hd1]) + static_cast<float>(bias[hd1])));

            const int k_off0 = kHidden + hd0;
            const int k_off1 = kHidden + hd1;
            const float k0   = static_cast<float>(__float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + k_off0]) + static_cast<float>(bias[k_off0])));
            const float k1   = static_cast<float>(__float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + k_off1]) + static_cast<float>(bias[k_off1])));

            const int v_off0 = 2 * kHidden + hd0;
            const int v_off1 = 2 * kHidden + hd1;
            const __nv_bfloat16 v0 = __float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + v_off0]) + static_cast<float>(bias[v_off0]));
            const __nv_bfloat16 v1 = __float2bfloat16_rn(
                static_cast<float>(qkv_in[row_base + v_off1]) + static_cast<float>(bias[v_off1]));

            // Store head-major [head, token, head_dim] for coalesced attention reads.
            const std::size_t dst_base = (std::size_t(h) * std::size_t(tokens) + std::size_t(t)) * kHeadDim;
            q_out[dst_base + i]            = __float2bfloat16_rn(sycl::fma(q0, c, -(q1 * s)));
            q_out[dst_base + i + kHalfDim] = __float2bfloat16_rn(sycl::fma(q1, c, q0 * s));
            k_out[dst_base + i]            = __float2bfloat16_rn(sycl::fma(k0, c, -(k1 * s)));
            k_out[dst_base + i + kHalfDim] = __float2bfloat16_rn(sycl::fma(k1, c, k0 * s));
            v_out[dst_base + i]            = v0;
            v_out[dst_base + i + kHalfDim] = v1;
        });
}

void vision_attention_varlen(const __nv_bfloat16* q_in, const __nv_bfloat16* k_in,
                             const __nv_bfloat16* v_in, const std::int32_t* cu_seqlens,
                             std::int32_t num_seqs, __nv_bfloat16* out, std::int32_t total_tokens,
                             cudaStream_t stream) {
    if (total_tokens <= 0 || num_seqs <= 0) return;
    auto& q = sycl_rt::queue(stream);
    constexpr int kHeads     = vd::kNumHeads;  // 16
    constexpr int kHeadDim   = vd::kHeadDim;   // 72
    constexpr int kHidden    = vd::kHidden;    // 1152
    constexpr int kSgPerWg   = 8;              // 8 query tokens per WG
    constexpr int kWg        = kSgPerWg * 16;  // 128 threads
    constexpr int kKeyTile   = 32;             // 32 keys staged in SLM per K-tile
    constexpr float kScale   = 0.11785113019775793f;  // 1 / sqrt(72)

    // Launch one WG per (head, ceil(total_tokens / kSgPerWg)) — find each token's seq span via cu_seqlens.
    const std::int32_t q_tiles = (total_tokens + kSgPerWg - 1) / kSgPerWg;
    const std::size_t n_wgs    = static_cast<std::size_t>(kHeads) * std::size_t(q_tiles);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_k(kKeyTile * kHeadDim, cgh);
        sycl::local_accessor<float, 1> s_v(kKeyTile * kHeadDim, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(n_wgs * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t wg_id = static_cast<std::int32_t>(item.get_group_linear_id());
                const int h              = wg_id / q_tiles;
                const std::int32_t qt    = wg_id - h * q_tiles;
                auto sg                  = item.get_sub_group();
                const int sg_id          = static_cast<int>(sg.get_group_linear_id());
                const int lane           = static_cast<int>(sg.get_local_linear_id());
                const int tid            = static_cast<int>(item.get_local_linear_id());

                const std::int32_t q_tok = qt * kSgPerWg + sg_id;
                const bool valid_q       = q_tok < total_tokens;

                // Determine owning sequence [seq_start, seq_end) for this WG's query tokens.
                // Because multiple sequences can fall in one 8-token tile, compute per-SG [s0, s1)
                // and tile K/V over the union [wg_s0, wg_s1) (usually identical to [s0, s1)).
                std::int32_t my_s0 = 0;
                std::int32_t my_s1 = 0;
                if (valid_q) {
                    int lo = 0, hi = num_seqs - 1;
                    while (lo <= hi) {
                        const int mid = (lo + hi) >> 1;
                        if (q_tok < cu_seqlens[mid]) {
                            hi = mid - 1;
                        } else if (q_tok >= cu_seqlens[mid + 1]) {
                            lo = mid + 1;
                        } else {
                            my_s0 = cu_seqlens[mid];
                            my_s1 = cu_seqlens[mid + 1];
                            break;
                        }
                    }
                }
                const std::int32_t wg_first = qt * kSgPerWg;
                const std::int32_t wg_last  = sycl::min(wg_first + kSgPerWg - 1, total_tokens - 1);
                std::int32_t wg_s0 = 0, wg_s1 = total_tokens;
                {
                    int lo = 0, hi = num_seqs - 1;
                    while (lo <= hi) {
                        const int mid = (lo + hi) >> 1;
                        if (wg_first < cu_seqlens[mid]) hi = mid - 1;
                        else if (wg_first >= cu_seqlens[mid + 1]) lo = mid + 1;
                        else { wg_s0 = cu_seqlens[mid]; break; }
                    }
                    lo = 0; hi = num_seqs - 1;
                    while (lo <= hi) {
                        const int mid = (lo + hi) >> 1;
                        if (wg_last < cu_seqlens[mid]) hi = mid - 1;
                        else if (wg_last >= cu_seqlens[mid + 1]) lo = mid + 1;
                        else { wg_s1 = cu_seqlens[mid + 1]; break; }
                    }
                }

                const std::size_t head_base = std::size_t(h) * std::size_t(total_tokens) * kHeadDim;
                // Lane l owns dims d = l + 16*r for r = 0..4 (l < 8 uses r=0..4; l >= 8 uses r=0..3).
                float qreg[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (valid_q) {
                    const __nv_bfloat16* qp = q_in + head_base + std::size_t(q_tok) * kHeadDim;
#pragma unroll
                    for (int r = 0; r < 5; ++r) {
                        const int d = lane + 16 * r;
                        if (d < kHeadDim) qreg[r] = static_cast<float>(qp[d]) * kScale;
                    }
                }

                float m_i    = -1.0e30f;
                float l_i    = 0.0f;
                float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

                for (std::int32_t k0 = wg_s0; k0 < wg_s1; k0 += kKeyTile) {
                    const int n_tile = static_cast<int>(sycl::min(wg_s1 - k0, kKeyTile));
                    const int elems  = n_tile * kHeadDim;
                    const __nv_bfloat16* kp = k_in + head_base + std::size_t(k0) * kHeadDim;
                    const __nv_bfloat16* vp = v_in + head_base + std::size_t(k0) * kHeadDim;
                    for (int idx = tid; idx < elems; idx += kWg) {
                        s_k[idx] = static_cast<float>(kp[idx]);
                        s_v[idx] = static_cast<float>(vp[idx]);
                    }
                    sycl::group_barrier(item.get_group());

                    if (valid_q) {
                        for (int j = 0; j < n_tile; ++j) {
                            const std::int32_t k_tok = k0 + j;
                            if (k_tok < my_s0 || k_tok >= my_s1) continue;
                            const int off = j * kHeadDim;
                            float dot     = 0.0f;
#pragma unroll
                            for (int r = 0; r < 5; ++r) {
                                const int d = lane + 16 * r;
                                if (d < kHeadDim) dot = sycl::fma(qreg[r], s_k[off + d], dot);
                            }
                            const float score = sg16_sum(sg, dot);
                            const float m_new = sycl::fmax(m_i, score);
                            const float alpha = sycl::exp(m_i - m_new);
                            const float p     = sycl::exp(score - m_new);
                            l_i               = sycl::fma(l_i, alpha, p);
#pragma unroll
                            for (int r = 0; r < 5; ++r) {
                                const int d = lane + 16 * r;
                                if (d < kHeadDim) acc[r] = sycl::fma(acc[r], alpha, p * s_v[off + d]);
                            }
                            m_i = m_new;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (valid_q) {
                    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                    __nv_bfloat16* dp = out + std::size_t(q_tok) * kHidden + h * kHeadDim;
#pragma unroll
                    for (int r = 0; r < 5; ++r) {
                        const int d = lane + 16 * r;
                        if (d < kHeadDim) dp[d] = __float2bfloat16_rn(acc[r] * inv_l);
                    }
                }
            });
    });
}

std::size_t vision_encode_workspace_bytes(std::int32_t total_patches) {
    if (total_patches <= 0) return 0;
    const std::size_t n      = static_cast<std::size_t>(total_patches);
    const std::size_t n_mrg  = n / vd::kMergeUnit;
    const std::size_t b_hid  = align256(n * vd::kHidden * sizeof(__nv_bfloat16));
    const std::size_t b_norm = align256(n * vd::kHidden * sizeof(__nv_bfloat16));
    const std::size_t b_qkv  = align256(n * 3 * vd::kHidden * sizeof(__nv_bfloat16));
    const std::size_t b_q    = align256(n * vd::kHidden * sizeof(__nv_bfloat16));
    const std::size_t b_k    = align256(n * vd::kHidden * sizeof(__nv_bfloat16));
    const std::size_t b_v    = align256(n * vd::kHidden * sizeof(__nv_bfloat16));
    // Reuse large temp buffer for MLP [N, 4304] and Merger FC1 [N/4, 4608]
    const std::size_t b_mlp  = align256(
        std::max(n * vd::kIntermediate, n_mrg * vd::kMergerHidden) * sizeof(__nv_bfloat16));
    const std::size_t b_meta =
        align256(n * 4 * sizeof(std::int32_t)) +
        align256(n * 4 * sizeof(float)) +
        align256(n * 2 * sizeof(std::int32_t)) +
        align256((n + 2) * sizeof(std::int32_t));
    return b_hid + b_norm + b_qkv + b_q + b_k + b_v + b_mlp + b_meta;
}

void vision_encode(const VisionTowerWeights& w, const __nv_bfloat16* patches_dev,
                   const std::vector<VisionGridThw>& grids, __nv_bfloat16* out_dev,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    std::int32_t total_patches = 0;
    for (const auto& g : grids) total_patches += g.t * g.h * g.w;
    if (total_patches <= 0) return;

    const std::size_t need = vision_encode_workspace_bytes(total_patches);
    if (workspace_bytes < need || !workspace) {
        throw std::invalid_argument("vision_encode: insufficient workspace");
    }

    const VisionPrecomputedHost meta = build_vision_metadata(grids, total_patches);
    const std::size_t n     = static_cast<std::size_t>(total_patches);
    const std::size_t n_mrg = n / vd::kMergeUnit;

    auto* base  = static_cast<std::uint8_t*>(workspace);
    std::size_t off = 0;
    auto alloc = [&](std::size_t bytes) -> void* {
        void* p = base + off;
        off += align256(bytes);
        return p;
    };

    auto* d_hidden     = static_cast<__nv_bfloat16*>(alloc(n * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_norm       = static_cast<__nv_bfloat16*>(alloc(n * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_qkv        = static_cast<__nv_bfloat16*>(alloc(n * 3 * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_q          = static_cast<__nv_bfloat16*>(alloc(n * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_k          = static_cast<__nv_bfloat16*>(alloc(n * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_v          = static_cast<__nv_bfloat16*>(alloc(n * vd::kHidden * sizeof(__nv_bfloat16)));
    auto* d_mlp        = static_cast<__nv_bfloat16*>(
        alloc(std::max(n * vd::kIntermediate, n_mrg * vd::kMergerHidden) * sizeof(__nv_bfloat16)));
    auto* d_interp_idx = static_cast<std::int32_t*>(alloc(n * 4 * sizeof(std::int32_t)));
    auto* d_interp_wts = static_cast<float*>(alloc(n * 4 * sizeof(float)));
    auto* d_pos_hw     = static_cast<std::int32_t*>(alloc(n * 2 * sizeof(std::int32_t)));
    auto* d_cu_seqlens = static_cast<std::int32_t*>(alloc(meta.cu_seqlens.size() * sizeof(std::int32_t)));

    auto& q = sycl_rt::queue(stream);
    q.memcpy(d_interp_idx, meta.interp_idx.data(), meta.interp_idx.size() * sizeof(std::int32_t));
    q.memcpy(d_interp_wts, meta.interp_wts.data(), meta.interp_wts.size() * sizeof(float));
    q.memcpy(d_pos_hw, meta.pos_hw.data(), meta.pos_hw.size() * sizeof(std::int32_t));
    q.memcpy(d_cu_seqlens, meta.cu_seqlens.data(), meta.cu_seqlens.size() * sizeof(std::int32_t));
    q.wait();  // ensure stack-owned `meta` buffers are copied before returning

    // 1. Patch embedding [N, 1536] @ [1152, 1536]^T + bias + bilinear 48x48 pos_embed
    mkl_bf16_gemm(q, patches_dev, w.patch_embed_w, d_hidden, total_patches, vd::kHidden, vd::kPatchDim);
    launch_patch_bias_pos_add(q, d_hidden, w.patch_embed_b, w.pos_embed, d_interp_idx, d_interp_wts,
                              total_patches);

    // 2. 27 ViT transformer blocks
    const std::int32_t num_seqs = static_cast<std::int32_t>(meta.cu_seqlens.size()) - 1;
    for (int l = 0; l < vd::kDepth; ++l) {
        const auto& blk = w.blocks[std::size_t(l)];
        vision_layernorm(d_hidden, blk.norm1_w, blk.norm1_b, d_norm, total_patches, vd::kHidden,
                         vd::kLayerNormEps, stream);
        mkl_bf16_gemm(q, d_norm, blk.qkv_w, d_qkv, total_patches, 3 * vd::kHidden, vd::kHidden);
        vision_qkv_bias_rope(d_qkv, blk.qkv_b, d_pos_hw, d_q, d_k, d_v, total_patches, stream);
        vision_attention_varlen(d_q, d_k, d_v, d_cu_seqlens, num_seqs, d_norm, total_patches, stream);
        mkl_bf16_gemm(q, d_norm, blk.proj_w, d_q, total_patches, vd::kHidden, vd::kHidden);
        launch_bias_add_residual(q, d_hidden, d_q, blk.proj_b, total_patches, vd::kHidden);

        vision_layernorm(d_hidden, blk.norm2_w, blk.norm2_b, d_norm, total_patches, vd::kHidden,
                         vd::kLayerNormEps, stream);
        mkl_bf16_gemm(q, d_norm, blk.fc1_w, d_mlp, total_patches, vd::kIntermediate, vd::kHidden);
        launch_bias_gelu</*TanhApprox=*/true>(q, d_mlp, blk.fc1_b, total_patches, vd::kIntermediate);
        mkl_bf16_gemm(q, d_mlp, blk.fc2_w, d_q, total_patches, vd::kHidden, vd::kIntermediate);
        launch_bias_add_residual(q, d_hidden, d_q, blk.fc2_b, total_patches, vd::kHidden);
    }

    // 3. Spatial 2x2 merger: LayerNorm(1152) -> view(N/4, 4608) -> FC1 + exact GELU -> FC2(2048)
    vision_layernorm(d_hidden, w.merger_norm_w, w.merger_norm_b, d_norm, total_patches, vd::kHidden,
                     vd::kLayerNormEps, stream);
    const std::int32_t merged_tokens = static_cast<std::int32_t>(n_mrg);
    mkl_bf16_gemm(q, d_norm, w.merger_fc1_w, d_mlp, merged_tokens, vd::kMergerHidden, vd::kMergerHidden);
    launch_bias_gelu</*TanhApprox=*/false>(q, d_mlp, w.merger_fc1_b, merged_tokens, vd::kMergerHidden);
    mkl_bf16_gemm(q, d_mlp, w.merger_fc2_w, out_dev, merged_tokens, vd::kOutHidden, vd::kMergerHidden);
    launch_bias_inplace(q, out_dev, w.merger_fc2_b, merged_tokens, vd::kOutHidden);
}

}  // namespace qwengine::kernels
