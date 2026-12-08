// SYCL implementation of Gated DeltaNet (GDN) kernels for Qwen4-35B-A3B (TP in {1, 2}):
// - causal conv1d width-4 + SiLU (decode, record, prefill)
// - gating (g, beta) and gated RMS output norm
// - unified SG16 bit-exact recurrence shared by decode (T=1), verify record (T<=16), fold,
//   and prefill tail
// - FP32 chunked WY prefill (chunk 64) sized to <= 53 KB SLM for PVC & BMG compatibility.

#include "kernels/gdn/gdn.h"
#include "kernels/gdn/layout.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;

constexpr int kStateDim = gdn_dims::kHeadDim;  // 128
constexpr int kGroup = gdn_dims::kValueHeads / gdn_dims::kQkHeads;  // 2
constexpr int kMaxWidth = gdn_dims::kMaxRecordWidth;  // 16
constexpr int kBT = gdn_dims::kChunk;  // 64
constexpr int kVTile = 16;

// Unified SG16 recurrence tile: 8 subgroups of 16 lanes = 128 threads; each SG owns 2 dv rows,
// each lane owns 8 key columns (16 * 8 = 128). Same 16-row block & 8 state tiles as CUDA.
constexpr int kSgSize = 16;
constexpr int kDvPerSg = 2;
constexpr int kNumSg = 8;
constexpr int kBlockDv = kNumSg * kDvPerSg;      // 16
constexpr int kQkPerLane = kStateDim / kSgSize;  // 8
constexpr int kStateTiles = kStateDim / kBlockDv;  // 8
constexpr float kQkL2NormEps = 1.0e-6f;
constexpr float kOutputScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr std::size_t kAlign = 256;

static_assert(kBlockDv == 16 && kQkPerLane == 8 && kStateTiles == 8 && kGroup == 2);

void require(bool condition, const char* op, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(op) + ": " + message);
}

bool aligned(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_pool_conv(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                       const char* op) {
    require(pool.tp == 1 || pool.tp == 2, op, "tp must be 1 or 2");
    require(aligned(pool.conv, 4) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "invalid control pointer");
}

void require_pool_rec(const GdnStatePool& pool, std::int32_t layer, const GdnStepControl* control,
                      const char* op) {
    require(pool.tp == 1 || pool.tp == 2, op, "tp must be 1 or 2");
    require(aligned(pool.recurrent, 16) && pool.slots > 0, op, "invalid state pool");
    require(layer >= 0 && layer < gdn_dims::kLayers, op, "layer out of range");
    require(aligned(control, 16), op, "control must be a 16-byte aligned device pointer");
}

void require_records(const GdnRecords& records, std::int32_t tp, const char* op) {
    require(records.tp == tp, op, "records tp mismatch");
    require(aligned(records.conv, 16) && aligned(records.key, 16) && aligned(records.value, 16) &&
                aligned(records.gate, 16),
            op, "invalid record storage");
}

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : sycl::log1p(sycl::exp(x));
}

inline float conv4_silu(const sycl::float4& w, __nv_bfloat16 x0, __nv_bfloat16 x1,
                        __nv_bfloat16 x2, __nv_bfloat16 x3) {
    float acc = w.x() * static_cast<float>(x0);
    acc = sycl::fma(w.y(), static_cast<float>(x1), acc);
    acc = sycl::fma(w.z(), static_cast<float>(x2), acc);
    acc = sycl::fma(w.w(), static_cast<float>(x3), acc);
    return silu_f(acc);
}

template <int TP>
inline std::int64_t conv_layer_offset(std::int32_t slot, std::int32_t layer) {
    using D = gdn_dims::Sharded<TP>;
    return (static_cast<std::int64_t>(slot) * D::kLayers + layer) *
           static_cast<std::int64_t>(D::kConvLayerElems);
}

template <int TP>
inline std::int64_t state_layer_offset(std::int32_t slot, std::int32_t layer) {
    using D = gdn_dims::Sharded<TP>;
    return (static_cast<std::int64_t>(slot) * D::kLayers + layer) *
           static_cast<std::int64_t>(D::kRecurrentLayerElems);
}

inline std::int64_t record_column(std::int32_t layer, std::int32_t token) {
    return static_cast<std::int64_t>(layer) * kMaxWidth + token;
}

// ------------------------------------------------------------------ SG16 recurrence helpers

inline void load_raw_qk8(const __nv_bfloat16* base, int dqk_base, float (&val)[8]) {
    alignas(16) __nv_bfloat16 b[8];
    *reinterpret_cast<sycl::uint4*>(b) =
        *reinterpret_cast<const sycl::uint4*>(base + dqk_base);
#pragma unroll
    for (int i = 0; i < 8; ++i) val[i] = static_cast<float>(b[i]);
}

inline float head_l2_scale_sg16(sycl::sub_group sg, const float (&val)[8]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum = sycl::fma(val[i], val[i], sum);
    sum = sg16_sum(sg, sum);
    return sycl::rsqrt(sum + kQkL2NormEps);
}

inline void load_state_2x8(const float* head_base, int dv_base, int dqk_base,
                           float (&state)[2][8]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float* p = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        const auto a = *reinterpret_cast<const sycl::float4*>(p);
        const auto b = *reinterpret_cast<const sycl::float4*>(p + 4);
        state[r][0] = a.x();
        state[r][1] = a.y();
        state[r][2] = a.z();
        state[r][3] = a.w();
        state[r][4] = b.x();
        state[r][5] = b.y();
        state[r][6] = b.z();
        state[r][7] = b.w();
    }
}

inline void store_state_2x8(float* head_base, int dv_base, int dqk_base,
                            const float (&state)[2][8]) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float* p = head_base + static_cast<std::int64_t>(dv_base + r) * kStateDim + dqk_base;
        *reinterpret_cast<sycl::float4*>(p) =
            sycl::float4(state[r][0], state[r][1], state[r][2], state[r][3]);
        *reinterpret_cast<sycl::float4*>(p + 4) =
            sycl::float4(state[r][4], state[r][5], state[r][6], state[r][7]);
    }
}

inline float gdn_delta(float beta, float value, float alpha, float projection) {
    return beta * sycl::fma(-alpha, projection, value);
}

inline float gdn_update(float alpha, float state, float delta, float key) {
    return sycl::fma(delta, key, alpha * state);
}

inline void step_state_2x8(sycl::sub_group sg, float (&state)[2][8], const float (&key)[8],
                           float alpha, float beta, float v0, float v1) {
    float p0 = 0.0f;
    float p1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        p0 = sycl::fma(state[0][c], key[c], p0);
        p1 = sycl::fma(state[1][c], key[c], p1);
    }
    const float proj0 = sg16_sum(sg, p0);
    const float proj1 = sg16_sum(sg, p1);
    const float d0 = gdn_delta(beta, v0, alpha, proj0);
    const float d1 = gdn_delta(beta, v1, alpha, proj1);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        state[0][c] = gdn_update(alpha, state[0][c], d0, key[c]);
        state[1][c] = gdn_update(alpha, state[1][c], d1, key[c]);
    }
}

inline void query_state_2x8(sycl::sub_group sg, const float (&state)[2][8],
                            const float (&query)[8], float& out0, float& out1) {
    float a0 = 0.0f;
    float a1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        a0 = sycl::fma(state[0][c], query[c], a0);
        a1 = sycl::fma(state[1][c], query[c], a1);
    }
    out0 = sg16_sum(sg, a0) * kOutputScale;
    out1 = sg16_sum(sg, a1) * kOutputScale;
}

// ------------------------------------------------------------------ conv launchers

template <int TP>
void launch_conv_decode(sycl::queue& q, const __nv_bfloat16* qkvz, const float* conv_w,
                        const GdnStatePool& pool, std::int32_t layer,
                        const GdnStepControl* control, __nv_bfloat16* conv_out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr int kWg = 64;
    __nv_bfloat16* conv_states = pool.conv;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kConvC), kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t c = static_cast<std::int64_t>(item.get_global_linear_id());
            const auto w = *reinterpret_cast<const sycl::float4*>(conv_w + c * 4);
            __nv_bfloat16* hist = conv_states + conv_layer_offset<TP>(control->source_slot, layer);
            const __nv_bfloat16 s0 = hist[c];
            const __nv_bfloat16 s1 = hist[kConvC + c];
            const __nv_bfloat16 s2 = hist[2 * kConvC + c];
            const __nv_bfloat16 x0 = qkvz[c];
            conv_out[c] = __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x0));
            hist[c] = s1;
            hist[kConvC + c] = s2;
            hist[2 * kConvC + c] = x0;
        });
}

template <int TP>
void launch_conv_decode_batched(sycl::queue& q, const __nv_bfloat16* qkvz, const float* conv_w,
                                const GdnStatePool& pool, std::int32_t layer,
                                const std::int32_t* slot_ids, std::int32_t tokens,
                                __nv_bfloat16* conv_out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd = D::kQkvzLd;
    constexpr int kWg = 64;
    __nv_bfloat16* conv_states = pool.conv;
    q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(tokens),
                                         static_cast<std::size_t>(kConvC)),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t tok = static_cast<std::int64_t>(item.get_group(0));
            const std::int64_t c = static_cast<std::int64_t>(item.get_global_id(1));
            const std::int32_t sl = slot_ids[tok];
            const auto w = *reinterpret_cast<const sycl::float4*>(conv_w + c * 4);
            __nv_bfloat16* hist = conv_states + conv_layer_offset<TP>(sl, layer);
            const __nv_bfloat16 s0 = hist[c];
            const __nv_bfloat16 s1 = hist[kConvC + c];
            const __nv_bfloat16 s2 = hist[2 * kConvC + c];
            const __nv_bfloat16 x0 = qkvz[tok * kXLd + c];
            conv_out[tok * kConvC + c] = __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x0));
            hist[c] = s1;
            hist[kConvC + c] = s2;
            hist[2 * kConvC + c] = x0;
        });
}

template <int TP>
void launch_conv_record(sycl::queue& q, const __nv_bfloat16* qkvz, const float* conv_w,
                        const GdnStatePool& pool, std::int32_t layer,
                        const GdnStepControl* control, const GdnRecords& records,
                        std::int32_t tokens, __nv_bfloat16* conv_out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd = D::kQkvzLd;
    constexpr int kWg = 64;
    const __nv_bfloat16* conv_states = pool.conv;
    __nv_bfloat16* conv_rec = records.conv;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kConvC), kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t c = static_cast<std::int64_t>(item.get_global_linear_id());
            const auto w = *reinterpret_cast<const sycl::float4*>(conv_w + c * 4);
            const __nv_bfloat16* init =
                conv_states + conv_layer_offset<TP>(control->source_slot, layer);
            __nv_bfloat16 s0 = init[c];
            __nv_bfloat16 s1 = init[kConvC + c];
            __nv_bfloat16 s2 = init[2 * kConvC + c];
            __nv_bfloat16* rec_base =
                conv_rec + static_cast<std::int64_t>(layer) * kMaxWidth * kConvC + c;
            for (std::int32_t t = 0; t < tokens; ++t) {
                const __nv_bfloat16 x3 = qkvz[static_cast<std::int64_t>(t) * kXLd + c];
                conv_out[static_cast<std::int64_t>(t) * kConvC + c] =
                    __float2bfloat16_rn(conv4_silu(w, s0, s1, s2, x3));
                rec_base[static_cast<std::int64_t>(t) * kConvC] = x3;
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
        });
}

template <int TP>
void launch_conv_prefill(sycl::queue& q, const __nv_bfloat16* qkvz, const float* conv_w,
                         const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                         __nv_bfloat16* conv_out, std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kXLd = D::kQkvzLd;
    constexpr int kWg = 256;

    const std::int64_t total = static_cast<std::int64_t>(tokens) * kConvC;
    const std::size_t groups = static_cast<std::size_t>(div_up<std::int64_t>(total, kWg));
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t idx = static_cast<std::int64_t>(item.get_global_linear_id());
            if (idx >= total) return;
            const std::int32_t t = static_cast<std::int32_t>(idx / kConvC);
            const std::int64_t c = idx - static_cast<std::int64_t>(t) * kConvC;
            const auto tap = [&](std::int32_t pos) {
                return (pos < 0) ? state_in[static_cast<std::int64_t>(pos + 3) * kConvC + c]
                                 : qkvz[static_cast<std::int64_t>(pos) * kXLd + c];
            };
            const auto w = *reinterpret_cast<const sycl::float4*>(conv_w + c * 4);
            conv_out[idx] =
                __float2bfloat16_rn(conv4_silu(w, tap(t - 3), tap(t - 2), tap(t - 1), tap(t)));
        });

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kConvC), kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t c = static_cast<std::int64_t>(item.get_global_linear_id());
            const __nv_bfloat16 old[3] = {state_in[c], state_in[kConvC + c],
                                          state_in[2 * kConvC + c]};
#pragma unroll
            for (std::int32_t s = 0; s < 3; ++s) {
                const std::int32_t pos = tokens - 3 + s;
                state_out[s * kConvC + c] =
                    (pos < 0) ? old[pos + 3] : qkvz[static_cast<std::int64_t>(pos) * kXLd + c];
            }
        });
}

// ------------------------------------------------------------------ gating & out_norm launchers

template <int TP>
void launch_gating(sycl::queue& q, const float* ab, const float* A_log, const float* dt_bias,
                   float* g, float* beta, std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kV = D::kValueHeads;
    constexpr int kAbLd = D::kAbLd;
    constexpr int kWg = 256;
    const std::int64_t n = static_cast<std::int64_t>(tokens) * kV;
    const std::size_t groups = static_cast<std::size_t>(div_up<std::int64_t>(n, kWg));
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t i = static_cast<std::int64_t>(item.get_global_linear_id());
            if (i >= n) return;
            const std::int64_t t = i / kV;
            const int h = static_cast<int>(i - t * kV);
            const float* ab_row = ab + t * kAbLd;
            g[i] = -sycl::exp(A_log[h]) * softplus_f(ab_row[h] + dt_bias[h]);
            beta[i] = sigmoid_f(ab_row[kV + h]);
        });
}

template <int TP>
void launch_out_norm(sycl::queue& q, const __nv_bfloat16* core, const __nv_bfloat16* z,
                     std::int32_t z_ld, const float* w, __nv_bfloat16* out, std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    require(z_ld >= D::kValueDim && z_ld % 4 == 0, "gdn_out_norm", "invalid z row stride");
    const std::int64_t rows = static_cast<std::int64_t>(tokens) * D::kValueHeads;
    const std::int64_t z_ld64 = static_cast<std::int64_t>(z_ld);

    // 1 SG16 per (token, value head); each lane handles 8 consecutive dims (16 * 8 = 128).
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    const std::size_t groups = static_cast<std::size_t>(div_up<std::int64_t>(rows, kSgPerWg));
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const std::int64_t row =
                static_cast<std::int64_t>(item.get_group_linear_id()) * kSgPerWg +
                static_cast<std::int64_t>(sg.get_group_linear_id());
            if (row >= rows) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const std::int64_t t = row / D::kValueHeads;
            const std::int64_t h = row - t * D::kValueHeads;
            const int d = lane * 8;
            const std::int64_t core_off = t * D::kValueDim + h * kStateDim + d;
            const std::int64_t z_off = t * z_ld64 + h * kStateDim + d;

            float cv[8];
            float zv[8];
            load_raw_qk8(core + core_off, 0, cv);
            load_raw_qk8(z + z_off, 0, zv);

            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = sycl::fma(cv[i], cv[i], sum);
            sum = sg16_sum(sg, sum);
            const float inv = sycl::rsqrt(sum * (1.0f / static_cast<float>(kStateDim)) + 1.0e-6f);

            const auto w0 = *reinterpret_cast<const sycl::float4*>(w + d);
            const auto w1 = *reinterpret_cast<const sycl::float4*>(w + d + 4);
            const float wv[8] = {w0.x(), w0.y(), w0.z(), w0.w(), w1.x(), w1.y(), w1.z(), w1.w()};

            alignas(16) __nv_bfloat16 o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float n = static_cast<float>(__float2bfloat16_rn(cv[i] * inv));
                o[i] = __float2bfloat16_rn(n * wv[i] * sigmoid_f(zv[i]));
            }
            *reinterpret_cast<sycl::uint4*>(out + core_off) =
                *reinterpret_cast<const sycl::uint4*>(o);
        });
}

// ------------------------------------------------------------------ fused gating+rec+out_norm
// 1 WG of 64 SG16s (1024 threads) per value head: each SG owns 2 dv rows, each lane owns 8 key
// columns (matching step_state_2x8 / query_state_2x8 bit-for-bit).
// - Eliminates gdn_gating and gdn_out_norm launches (60 launches/step across 30 GDN layers).
// - Eliminates intermediate g, beta, and core global memory traffic (SLM handoff to out_norm).
// - Computes q/k L2 norms once per head in parallel across SGs instead of redundantly per tile.
// - Verify path uses 2 total barriers (zero barriers inside the token loop) with vectorized
//   key/value record persistence and parallel multi-token out_norm.

template <int TP>
void launch_rec_norm_decode(sycl::queue& q, const __nv_bfloat16* conv_out, const float* ab,
                            const float* A_log, const float* dt_bias, const __nv_bfloat16* z,
                            const float* norm_w, const GdnStatePool& pool, std::int32_t layer,
                            const GdnStepControl* control, __nv_bfloat16* out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr int kSgs = kStateDim / kDvPerSg;  // 64
    constexpr int kWg = kSgs * kSgSize;         // 1024
    const __nv_bfloat16* q_ptr = conv_out;
    const __nv_bfloat16* k_ptr = conv_out + D::kKeyDim;
    const __nv_bfloat16* v_ptr = conv_out + 2 * D::kKeyDim;
    float* recurrent = pool.recurrent;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_q(kStateDim, cgh);
        sycl::local_accessor<float, 1> s_k(kStateDim, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> s_core(kStateDim, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kVHeads) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int vh = static_cast<int>(item.get_group_linear_id());
                const int qh = vh / kGroup;
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int dv_base = sg_id * kDvPerSg;
                const int dqk_base = lane * kQkPerLane;

                if (sg_id == 0) {
                    float raw_k[8];
                    load_raw_qk8(k_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base,
                                 raw_k);
                    const float kf = head_l2_scale_sg16(sg, raw_k);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_k[dqk_base + c] = raw_k[c] * kf;
                } else if (sg_id == 1) {
                    float raw_q[8];
                    load_raw_qk8(q_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base,
                                 raw_q);
                    const float qf = head_l2_scale_sg16(sg, raw_q);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_q[dqk_base + c] = raw_q[c] * qf;
                }

                const float g_val = -sycl::exp(A_log[vh]) * softplus_f(ab[vh] + dt_bias[vh]);
                const float alpha = sycl::exp(g_val);
                const float bv = sigmoid_f(ab[kVHeads + vh]);

                const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;
                float* state_ptr =
                    recurrent + state_layer_offset<TP>(control->source_slot, layer) + head_off;
                float state[2][8];
                load_state_2x8(state_ptr, dv_base, dqk_base, state);

                sycl::group_barrier(item.get_group());

                float key[8], query[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    key[c] = s_k[dqk_base + c];
                    query[c] = s_q[dqk_base + c];
                }
                const __nv_bfloat16* vh_ptr = v_ptr + static_cast<std::int64_t>(vh) * kStateDim;
                const float v0 = static_cast<float>(vh_ptr[dv_base]);
                const float v1 = static_cast<float>(vh_ptr[dv_base + 1]);

                step_state_2x8(sg, state, key, alpha, bv, v0, v1);

                float o0, o1;
                query_state_2x8(sg, state, query, o0, o1);
                if (lane == 0) {
                    s_core[dv_base] = __float2bfloat16_rn(o0);
                    s_core[dv_base + 1] = __float2bfloat16_rn(o1);
                }
                store_state_2x8(state_ptr, dv_base, dqk_base, state);

                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    const int d = lane * 8;
                    float cv[8], zv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) cv[i] = static_cast<float>(s_core[d + i]);
                    load_raw_qk8(z + static_cast<std::int64_t>(vh) * kStateDim + d, 0, zv);

                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum = sycl::fma(cv[i], cv[i], sum);
                    sum = sg16_sum(sg, sum);
                    const float inv =
                        sycl::rsqrt(sum * (1.0f / static_cast<float>(kStateDim)) + 1.0e-6f);

                    const auto w0 = *reinterpret_cast<const sycl::float4*>(norm_w + d);
                    const auto w1 = *reinterpret_cast<const sycl::float4*>(norm_w + d + 4);
                    const float wv[8] = {w0.x(), w0.y(), w0.z(), w0.w(),
                                         w1.x(), w1.y(), w1.z(), w1.w()};

                    alignas(16) __nv_bfloat16 o[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float n = static_cast<float>(__float2bfloat16_rn(cv[i] * inv));
                        o[i] = __float2bfloat16_rn(n * wv[i] * sigmoid_f(zv[i]));
                    }
                    *reinterpret_cast<sycl::uint4*>(
                        out + static_cast<std::int64_t>(vh) * kStateDim + d) =
                        *reinterpret_cast<const sycl::uint4*>(o);
                }
            });
    });
}

template <int TP>
void launch_rec_norm_decode_batched(sycl::queue& q, const __nv_bfloat16* conv_out, const float* ab,
                                    const float* A_log, const float* dt_bias,
                                    const __nv_bfloat16* z, std::int32_t z_ld, const float* norm_w,
                                    const GdnStatePool& pool, std::int32_t layer,
                                    const std::int32_t* slot_ids, std::int32_t tokens,
                                    __nv_bfloat16* out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kAbLd = D::kAbLd;
    constexpr std::int64_t kValDim = D::kValueDim;
    constexpr int kSgs = kStateDim / kDvPerSg;  // 64
    constexpr int kWg = kSgs * kSgSize;         // 1024
    const std::int64_t z_ld64 = static_cast<std::int64_t>(z_ld);
    float* recurrent = pool.recurrent;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_q(kStateDim, cgh);
        sycl::local_accessor<float, 1> s_k(kStateDim, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> s_core(kStateDim, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(tokens * kVHeads) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int tok = wg / kVHeads;
                const int vh = wg - tok * kVHeads;
                const int qh = vh / kGroup;
                const std::int32_t sl = slot_ids[tok];
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int dv_base = sg_id * kDvPerSg;
                const int dqk_base = lane * kQkPerLane;

                const __nv_bfloat16* q_ptr = conv_out + static_cast<std::int64_t>(tok) * kConvC;
                const __nv_bfloat16* k_ptr = q_ptr + D::kKeyDim;
                const __nv_bfloat16* v_ptr = q_ptr + 2 * D::kKeyDim;
                const float* ab_row = ab + static_cast<std::int64_t>(tok) * kAbLd;

                if (sg_id == 0) {
                    float raw_k[8];
                    load_raw_qk8(k_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base,
                                 raw_k);
                    const float kf = head_l2_scale_sg16(sg, raw_k);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_k[dqk_base + c] = raw_k[c] * kf;
                } else if (sg_id == 1) {
                    float raw_q[8];
                    load_raw_qk8(q_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base,
                                 raw_q);
                    const float qf = head_l2_scale_sg16(sg, raw_q);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_q[dqk_base + c] = raw_q[c] * qf;
                }

                const float g_val =
                    -sycl::exp(A_log[vh]) * softplus_f(ab_row[vh] + dt_bias[vh]);
                const float alpha = sycl::exp(g_val);
                const float bv = sigmoid_f(ab_row[kVHeads + vh]);

                const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;
                float* state_ptr = recurrent + state_layer_offset<TP>(sl, layer) + head_off;
                float state[2][8];
                load_state_2x8(state_ptr, dv_base, dqk_base, state);

                sycl::group_barrier(item.get_group());

                float key[8], query[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    key[c] = s_k[dqk_base + c];
                    query[c] = s_q[dqk_base + c];
                }
                const __nv_bfloat16* vh_ptr = v_ptr + static_cast<std::int64_t>(vh) * kStateDim;
                const float v0 = static_cast<float>(vh_ptr[dv_base]);
                const float v1 = static_cast<float>(vh_ptr[dv_base + 1]);

                step_state_2x8(sg, state, key, alpha, bv, v0, v1);

                float o0, o1;
                query_state_2x8(sg, state, query, o0, o1);
                if (lane == 0) {
                    s_core[dv_base] = __float2bfloat16_rn(o0);
                    s_core[dv_base + 1] = __float2bfloat16_rn(o1);
                }
                store_state_2x8(state_ptr, dv_base, dqk_base, state);

                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    const int d = lane * 8;
                    float cv[8], zv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) cv[i] = static_cast<float>(s_core[d + i]);
                    load_raw_qk8(z + static_cast<std::int64_t>(tok) * z_ld64 +
                                     static_cast<std::int64_t>(vh) * kStateDim + d,
                                 0, zv);

                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum = sycl::fma(cv[i], cv[i], sum);
                    sum = sg16_sum(sg, sum);
                    const float inv =
                        sycl::rsqrt(sum * (1.0f / static_cast<float>(kStateDim)) + 1.0e-6f);

                    const auto w0 = *reinterpret_cast<const sycl::float4*>(norm_w + d);
                    const auto w1 = *reinterpret_cast<const sycl::float4*>(norm_w + d + 4);
                    const float wv[8] = {w0.x(), w0.y(), w0.z(), w0.w(),
                                         w1.x(), w1.y(), w1.z(), w1.w()};

                    alignas(16) __nv_bfloat16 o[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float n = static_cast<float>(__float2bfloat16_rn(cv[i] * inv));
                        o[i] = __float2bfloat16_rn(n * wv[i] * sigmoid_f(zv[i]));
                    }
                    *reinterpret_cast<sycl::uint4*>(
                        out + static_cast<std::int64_t>(tok) * kValDim +
                        static_cast<std::int64_t>(vh) * kStateDim + d) =
                        *reinterpret_cast<const sycl::uint4*>(o);
                }
            });
    });
}

template <int TP>
void launch_rec_norm_record(sycl::queue& q, const __nv_bfloat16* conv_out, const float* ab,
                            const float* A_log, const float* dt_bias, const __nv_bfloat16* z,
                            std::int32_t z_ld, const float* norm_w, const GdnStatePool& pool,
                            std::int32_t layer, const GdnStepControl* control,
                            const GdnRecords& records, std::int32_t tokens, __nv_bfloat16* out) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr std::int64_t kQkvLd = D::kConvChannels;
    constexpr int kSgs = kStateDim / kDvPerSg;  // 64 (>= 2 * kMaxWidth = 32)
    constexpr int kWg = kSgs * kSgSize;         // 1024
    const std::int64_t z_ld64 = static_cast<std::int64_t>(z_ld);
    const __nv_bfloat16* q_ptr = conv_out;
    const __nv_bfloat16* k_ptr = conv_out + D::kKeyDim;
    const __nv_bfloat16* v_ptr = conv_out + 2 * D::kKeyDim;
    const float* recurrent = pool.recurrent;
    __nv_bfloat16* key_rec = records.key;
    __nv_bfloat16* val_rec = records.value;
    auto* gate_rec = reinterpret_cast<uint2*>(records.gate);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> s_q(kMaxWidth * kStateDim, cgh);
        sycl::local_accessor<float, 1> s_k(kMaxWidth * kStateDim, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> s_core(kMaxWidth * kStateDim, cgh);
        sycl::local_accessor<float, 1> s_alpha(kMaxWidth, cgh);
        sycl::local_accessor<float, 1> s_beta(kMaxWidth, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kVHeads) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int vh = static_cast<int>(item.get_group_linear_id());
                const int qh = vh / kGroup;
                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int dv_base = sg_id * kDvPerSg;
                const int dqk_base = lane * kQkPerLane;

                // Phase 1: Parallel q/k L2-norm, vectorized key/value record copy, and gating.
                if (sg_id < tokens) {
                    const int t = sg_id;
                    const __nv_bfloat16* ks = k_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                              static_cast<std::int64_t>(qh) * kStateDim;
                    const auto kvec = *reinterpret_cast<const sycl::uint4*>(ks + dqk_base);
                    if ((vh & 1) == 0) {
                        __nv_bfloat16* kd = key_rec + record_column(layer, t) * D::kKeyDim +
                                            static_cast<std::int64_t>(qh) * kStateDim;
                        *reinterpret_cast<sycl::uint4*>(kd + dqk_base) = kvec;
                    }
                    alignas(16) __nv_bfloat16 kb[8];
                    *reinterpret_cast<sycl::uint4*>(kb) = kvec;
                    float raw_k[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) raw_k[c] = static_cast<float>(kb[c]);
                    const float kf = head_l2_scale_sg16(sg, raw_k);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_k[t * kStateDim + dqk_base + c] = raw_k[c] * kf;

                    const __nv_bfloat16* vs = v_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                              static_cast<std::int64_t>(vh) * kStateDim;
                    __nv_bfloat16* vd = val_rec + record_column(layer, t) * D::kValueDim +
                                        static_cast<std::int64_t>(vh) * kStateDim;
                    *reinterpret_cast<sycl::uint4*>(vd + dqk_base) =
                        *reinterpret_cast<const sycl::uint4*>(vs + dqk_base);
                } else if (sg_id < 2 * tokens) {
                    const int t = sg_id - tokens;
                    float raw_q[8];
                    load_raw_qk8(q_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                     static_cast<std::int64_t>(qh) * kStateDim,
                                 dqk_base, raw_q);
                    const float qf = head_l2_scale_sg16(sg, raw_q);
#pragma unroll
                    for (int c = 0; c < 8; ++c) s_q[t * kStateDim + dqk_base + c] = raw_q[c] * qf;
                }
                if (tid < tokens) {
                    const int t = tid;
                    const float* ab_row = ab + static_cast<std::int64_t>(t) * D::kAbLd;
                    const float g_val =
                        -sycl::exp(A_log[vh]) * softplus_f(ab_row[vh] + dt_bias[vh]);
                    const float bv = sigmoid_f(ab_row[kVHeads + vh]);
                    s_alpha[t] = sycl::exp(g_val);
                    s_beta[t] = bv;
                    gate_rec[record_column(layer, t) * kVHeads + vh] =
                        make_uint2(sycl::bit_cast<unsigned int>(g_val),
                                   sycl::bit_cast<unsigned int>(bv));
                }

                const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;
                const float* state_read =
                    recurrent + state_layer_offset<TP>(control->source_slot, layer) + head_off;
                float state[2][8];
                load_state_2x8(state_read, dv_base, dqk_base, state);

                sycl::group_barrier(item.get_group());

                // Phase 2: Barrier-free register recurrence over tokens 0..tokens-1.
                for (int t = 0; t < tokens; ++t) {
                    float key[8], query[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        key[c] = s_k[t * kStateDim + dqk_base + c];
                        query[c] = s_q[t * kStateDim + dqk_base + c];
                    }
                    const float alpha = s_alpha[t];
                    const float bv = s_beta[t];
                    const __nv_bfloat16* vp = v_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                              static_cast<std::int64_t>(vh) * kStateDim;
                    const float v0 = static_cast<float>(vp[dv_base]);
                    const float v1 = static_cast<float>(vp[dv_base + 1]);

                    step_state_2x8(sg, state, key, alpha, bv, v0, v1);

                    float o0, o1;
                    query_state_2x8(sg, state, query, o0, o1);
                    if (lane == 0) {
                        s_core[t * kStateDim + dv_base] = __float2bfloat16_rn(o0);
                        s_core[t * kStateDim + dv_base + 1] = __float2bfloat16_rn(o1);
                    }
                }

                sycl::group_barrier(item.get_group());

                // Phase 3: Parallel gated output RMSNorm across tokens SGs.
                if (sg_id < tokens) {
                    const int t = sg_id;
                    const int d = lane * 8;
                    float cv[8], zv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        cv[i] = static_cast<float>(s_core[t * kStateDim + d + i]);
                    load_raw_qk8(z + static_cast<std::int64_t>(t) * z_ld64 +
                                     static_cast<std::int64_t>(vh) * kStateDim + d,
                                 0, zv);

                    float sum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sum = sycl::fma(cv[i], cv[i], sum);
                    sum = sg16_sum(sg, sum);
                    const float inv =
                        sycl::rsqrt(sum * (1.0f / static_cast<float>(kStateDim)) + 1.0e-6f);

                    const auto w0 = *reinterpret_cast<const sycl::float4*>(norm_w + d);
                    const auto w1 = *reinterpret_cast<const sycl::float4*>(norm_w + d + 4);
                    const float wv[8] = {w0.x(), w0.y(), w0.z(), w0.w(),
                                         w1.x(), w1.y(), w1.z(), w1.w()};

                    alignas(16) __nv_bfloat16 o[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float n = static_cast<float>(__float2bfloat16_rn(cv[i] * inv));
                        o[i] = __float2bfloat16_rn(n * wv[i] * sigmoid_f(zv[i]));
                    }
                    *reinterpret_cast<sycl::uint4*>(
                        out + static_cast<std::int64_t>(t) * D::kValueDim +
                        static_cast<std::int64_t>(vh) * kStateDim + d) =
                        *reinterpret_cast<const sycl::uint4*>(o);
                }
            });
    });
}

// ------------------------------------------------------------------ staged decode / record / fold

template <int TP>
void launch_rec_decode(sycl::queue& q, const __nv_bfloat16* conv_out, const float* g,
                       const float* beta, const GdnStatePool& pool, std::int32_t layer,
                       const GdnStepControl* control, __nv_bfloat16* core) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr int kWg = kNumSg * kSgSize;  // 128
    const __nv_bfloat16* q_ptr = conv_out;
    const __nv_bfloat16* k_ptr = conv_out + D::kKeyDim;
    const __nv_bfloat16* v_ptr = conv_out + 2 * D::kKeyDim;
    float* recurrent = pool.recurrent;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kVHeads * kStateTiles) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tile = static_cast<int>(item.get_group_linear_id());
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int vh = tile % kVHeads;
            const int st = tile / kVHeads;
            const int qh = vh / kGroup;
            const int dv_base = st * kBlockDv + sg_id * kDvPerSg;
            const int dqk_base = lane * kQkPerLane;
            const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

            float* state_ptr =
                recurrent + state_layer_offset<TP>(control->source_slot, layer) + head_off;
            float state[2][8];
            load_state_2x8(state_ptr, dv_base, dqk_base, state);

            float raw_k[8], raw_q[8];
            load_raw_qk8(k_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base, raw_k);
            const float kf = head_l2_scale_sg16(sg, raw_k);
            load_raw_qk8(q_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base, raw_q);
            const float qf = head_l2_scale_sg16(sg, raw_q);

            float key[8], query[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                key[c] = raw_k[c] * kf;
                query[c] = raw_q[c] * qf;
            }
            const float alpha = sycl::exp(g[vh]);
            const float bv = beta[vh];
            const __nv_bfloat16* vh_ptr = v_ptr + static_cast<std::int64_t>(vh) * kStateDim;
            const float v0 = static_cast<float>(vh_ptr[dv_base]);
            const float v1 = static_cast<float>(vh_ptr[dv_base + 1]);

            step_state_2x8(sg, state, key, alpha, bv, v0, v1);

            float o0, o1;
            query_state_2x8(sg, state, query, o0, o1);
            if (lane == 0) {
                __nv_bfloat16* dst = core + static_cast<std::int64_t>(vh) * kStateDim + dv_base;
                dst[0] = __float2bfloat16_rn(o0);
                dst[1] = __float2bfloat16_rn(o1);
            }
            store_state_2x8(state_ptr, dv_base, dqk_base, state);
        });
}

template <int TP>
void launch_rec_decode_batched(sycl::queue& q, const __nv_bfloat16* conv_out, const float* g,
                               const float* beta, const GdnStatePool& pool, std::int32_t layer,
                               const std::int32_t* slot_ids, std::int32_t tokens,
                               __nv_bfloat16* core) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr std::int64_t kConvC = D::kConvChannels;
    constexpr std::int64_t kValDim = D::kValueDim;
    constexpr int kWg = kNumSg * kSgSize;  // 128
    constexpr int kTilesPerTok = kVHeads * kStateTiles;
    float* recurrent = pool.recurrent;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(tokens * kTilesPerTok) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int wg = static_cast<int>(item.get_group_linear_id());
            const int tok = wg / kTilesPerTok;
            const int tile = wg - tok * kTilesPerTok;
            const std::int32_t sl = slot_ids[tok];
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int vh = tile % kVHeads;
            const int st = tile / kVHeads;
            const int qh = vh / kGroup;
            const int dv_base = st * kBlockDv + sg_id * kDvPerSg;
            const int dqk_base = lane * kQkPerLane;
            const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

            const __nv_bfloat16* q_ptr = conv_out + static_cast<std::int64_t>(tok) * kConvC;
            const __nv_bfloat16* k_ptr = q_ptr + D::kKeyDim;
            const __nv_bfloat16* v_ptr = q_ptr + 2 * D::kKeyDim;

            float* state_ptr = recurrent + state_layer_offset<TP>(sl, layer) + head_off;
            float state[2][8];
            load_state_2x8(state_ptr, dv_base, dqk_base, state);

            float raw_k[8], raw_q[8];
            load_raw_qk8(k_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base, raw_k);
            const float kf = head_l2_scale_sg16(sg, raw_k);
            load_raw_qk8(q_ptr + static_cast<std::int64_t>(qh) * kStateDim, dqk_base, raw_q);
            const float qf = head_l2_scale_sg16(sg, raw_q);

            float key[8], query[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                key[c] = raw_k[c] * kf;
                query[c] = raw_q[c] * qf;
            }
            const float alpha = sycl::exp(g[tok * kVHeads + vh]);
            const float bv = beta[tok * kVHeads + vh];
            const __nv_bfloat16* vh_ptr = v_ptr + static_cast<std::int64_t>(vh) * kStateDim;
            const float v0 = static_cast<float>(vh_ptr[dv_base]);
            const float v1 = static_cast<float>(vh_ptr[dv_base + 1]);

            step_state_2x8(sg, state, key, alpha, bv, v0, v1);

            float o0, o1;
            query_state_2x8(sg, state, query, o0, o1);
            if (lane == 0) {
                __nv_bfloat16* dst = core + static_cast<std::int64_t>(tok) * kValDim +
                                     static_cast<std::int64_t>(vh) * kStateDim + dv_base;
                dst[0] = __float2bfloat16_rn(o0);
                dst[1] = __float2bfloat16_rn(o1);
            }
            store_state_2x8(state_ptr, dv_base, dqk_base, state);
        });
}

template <int TP>
void launch_rec_record(sycl::queue& q, const __nv_bfloat16* conv_out, const float* g,
                       const float* beta, const GdnStatePool& pool, std::int32_t layer,
                       const GdnStepControl* control, const GdnRecords& records,
                       std::int32_t tokens, __nv_bfloat16* core) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr std::int64_t kQkvLd = D::kConvChannels;
    constexpr int kWg = kNumSg * kSgSize;  // 128
    const __nv_bfloat16* q_ptr = conv_out;
    const __nv_bfloat16* k_ptr = conv_out + D::kKeyDim;
    const __nv_bfloat16* v_ptr = conv_out + 2 * D::kKeyDim;
    const float* recurrent = pool.recurrent;
    __nv_bfloat16* key_rec = records.key;
    __nv_bfloat16* val_rec = records.value;
    auto* gate_rec = reinterpret_cast<uint2*>(records.gate);

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kVHeads * kStateTiles) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tile = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int vh = tile % kVHeads;
            const int st = tile / kVHeads;
            const int qh = vh / kGroup;
            const int tile_dv = st * kBlockDv;
            const int dv_base = tile_dv + sg_id * kDvPerSg;
            const int dqk_base = lane * kQkPerLane;
            const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

            const float* state_read =
                recurrent + state_layer_offset<TP>(control->source_slot, layer) + head_off;
            float state[2][8];
            load_state_2x8(state_read, dv_base, dqk_base, state);

            // Persist records for fold (exact same layout as CUDA staged_record_fast).
            if (st == 0 && (vh & 1) == 0) {
                for (int t = 0; t < tokens; ++t) {
                    const __nv_bfloat16* ks =
                        k_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                        static_cast<std::int64_t>(qh) * kStateDim;
                    __nv_bfloat16* kd =
                        key_rec + record_column(layer, t) * D::kKeyDim +
                        static_cast<std::int64_t>(qh) * kStateDim;
                    kd[tid] = ks[tid];
                }
            }
            for (int t = 0; t < tokens; ++t) {
                if (tid < kBlockDv) {
                    const __nv_bfloat16* vs =
                        v_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                        static_cast<std::int64_t>(vh) * kStateDim + tile_dv;
                    __nv_bfloat16* vd =
                        val_rec + record_column(layer, t) * D::kValueDim +
                        static_cast<std::int64_t>(vh) * kStateDim + tile_dv;
                    vd[tid] = vs[tid];
                }
            }
            if (st == 0 && tid < tokens) {
                const std::int64_t off = static_cast<std::int64_t>(tid) * kVHeads + vh;
                gate_rec[record_column(layer, tid) * kVHeads + vh] =
                    make_uint2(sycl::bit_cast<unsigned int>(g[off]),
                               sycl::bit_cast<unsigned int>(beta[off]));
            }

            // Replay tokens sequentially in registers (bit-identical to sequential Decode).
            for (int t = 0; t < tokens; ++t) {
                float raw_k[8], raw_q[8];
                load_raw_qk8(k_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                 static_cast<std::int64_t>(qh) * kStateDim,
                             dqk_base, raw_k);
                const float kf = head_l2_scale_sg16(sg, raw_k);
                load_raw_qk8(q_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                 static_cast<std::int64_t>(qh) * kStateDim,
                             dqk_base, raw_q);
                const float qf = head_l2_scale_sg16(sg, raw_q);

                float key[8], query[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    key[c] = raw_k[c] * kf;
                    query[c] = raw_q[c] * qf;
                }
                const std::int64_t goff = static_cast<std::int64_t>(t) * kVHeads + vh;
                const float alpha = sycl::exp(g[goff]);
                const float bv = beta[goff];
                const __nv_bfloat16* vp = v_ptr + static_cast<std::int64_t>(t) * kQkvLd +
                                          static_cast<std::int64_t>(vh) * kStateDim;
                const float v0 = static_cast<float>(vp[dv_base]);
                const float v1 = static_cast<float>(vp[dv_base + 1]);

                step_state_2x8(sg, state, key, alpha, bv, v0, v1);

                float o0, o1;
                query_state_2x8(sg, state, query, o0, o1);
                if (lane == 0) {
                    __nv_bfloat16* dst = core + static_cast<std::int64_t>(t) * D::kValueDim +
                                         static_cast<std::int64_t>(vh) * kStateDim + dv_base;
                    dst[0] = __float2bfloat16_rn(o0);
                    dst[1] = __float2bfloat16_rn(o1);
                }
            }
        });
}

template <int TP>
void launch_rec_fold(sycl::queue& q, const GdnStatePool& pool, const GdnRecords& records,
                     const GdnStepControl* control, std::int32_t width, std::int32_t ctas) {
    using D = gdn_dims::Sharded<TP>;
    constexpr int kVHeads = D::kValueHeads;
    constexpr int kTiles = kVHeads * D::kLayers * kStateTiles;
    constexpr int kWg = kNumSg * kSgSize;  // 128
    constexpr std::int32_t kConvC = D::kConvChannels;
    const int n_wgs = (ctas > 0 && ctas < kTiles) ? ctas : kTiles;

    float* recurrent = pool.recurrent;
    __nv_bfloat16* conv_state = pool.conv;
    const __nv_bfloat16* key_rec = records.key;
    const __nv_bfloat16* val_rec = records.value;
    const auto* gate_rec = reinterpret_cast<const uint2*>(records.gate);
    const __nv_bfloat16* conv_rec = records.conv;

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(n_wgs) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int wg = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const GdnStepControl ctrl = *control;
            const std::int32_t valid =
                ctrl.commit < 0 ? 0 : (ctrl.commit > width ? width : ctrl.commit);
            if (valid <= 0 && ctrl.source_slot == ctrl.destination_slot) return;

            for (int tile = wg; tile < kTiles; tile += n_wgs) {
                const int vh = tile % kVHeads;
                const int z = tile / kVHeads;
                const int layer = z / kStateTiles;
                const int st = z % kStateTiles;
                const int qh = vh / kGroup;
                const int dv_base = st * kBlockDv + sg_id * kDvPerSg;
                const int dqk_base = lane * kQkPerLane;
                const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

                const float* state_read =
                    recurrent + state_layer_offset<TP>(ctrl.source_slot, layer) + head_off;
                float state[2][8];
                load_state_2x8(state_read, dv_base, dqk_base, state);

                const __nv_bfloat16* kbase =
                    key_rec + record_column(layer, 0) * D::kKeyDim +
                    static_cast<std::int64_t>(qh) * kStateDim;
                const __nv_bfloat16* vbase =
                    val_rec + record_column(layer, 0) * D::kValueDim +
                    static_cast<std::int64_t>(vh) * kStateDim;

                for (std::int32_t t = 0; t < valid; ++t) {
                    float raw_k[8];
                    load_raw_qk8(kbase + static_cast<std::int64_t>(t) * D::kKeyDim, dqk_base,
                                 raw_k);
                    const float kf = head_l2_scale_sg16(sg, raw_k);
                    float key[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) key[c] = raw_k[c] * kf;

                    const uint2 gate = gate_rec[record_column(layer, t) * kVHeads + vh];
                    const float alpha = sycl::exp(sycl::bit_cast<float>(gate.x));
                    const float bv = sycl::bit_cast<float>(gate.y);
                    const __nv_bfloat16* vp = vbase + static_cast<std::int64_t>(t) * D::kValueDim;
                    const float v0 = static_cast<float>(vp[dv_base]);
                    const float v1 = static_cast<float>(vp[dv_base + 1]);
                    step_state_2x8(sg, state, key, alpha, bv, v0, v1);
                }

                store_state_2x8(
                    recurrent + state_layer_offset<TP>(ctrl.destination_slot, layer) + head_off,
                    dv_base, dqk_base, state);

                // Fold conv history for this layer (tiles 0 .. kConvC/128 - 1 cover all conv channels).
                const std::int32_t tile_block = vh * kStateTiles + st;
                if (tile_block < kConvC / 128) {
                    const std::int32_t ch = tile_block * 128 + tid;
                    const __nv_bfloat16* src =
                        conv_state + conv_layer_offset<TP>(ctrl.source_slot, layer) + ch;
                    __nv_bfloat16* dst =
                        conv_state + conv_layer_offset<TP>(ctrl.destination_slot, layer) + ch;
                    const __nv_bfloat16* rec = conv_rec + record_column(layer, 0) * kConvC + ch;
                    const auto tap = [&](std::int32_t tok) {
                        return rec[static_cast<std::int64_t>(tok) * kConvC];
                    };
                    __nv_bfloat16 h0, h1, h2;
                    if (valid == 0) {
                        h0 = src[0];
                        h1 = src[kConvC];
                        h2 = src[2 * kConvC];
                    } else if (valid == 1) {
                        h0 = src[kConvC];
                        h1 = src[2 * kConvC];
                        h2 = tap(0);
                    } else if (valid == 2) {
                        h0 = src[2 * kConvC];
                        h1 = tap(0);
                        h2 = tap(1);
                    } else {
                        h0 = tap(valid - 3);
                        h1 = tap(valid - 2);
                        h2 = tap(valid - 1);
                    }
                    dst[0] = h0;
                    dst[kConvC] = h1;
                    dst[2 * kConvC] = h2;
                }
            }
        });
}

// ------------------------------------------------------------------ prefill WY chunked + tail

struct ChunkBuffers {
    float* qn;
    float* kn;
    float* U;
    float* W;
    float* aqk;
    float* eg;
    float* ekd;
    float* dlast;
};

struct PrefillLayout {
    gdn::LayoutRegion qn, kn, U, W, aqk, eg, ekd, dlast;
    std::size_t total = 0;
};

template <int TP>
PrefillLayout plan_prefill_tp(std::int32_t tokens) {
    using D = gdn_dims::Sharded<TP>;
    PrefillLayout layout{};
    const std::size_t full = static_cast<std::size_t>(tokens / D::kChunk * D::kChunk);
    if (full == 0) return layout;
    const std::size_t chunks = full / D::kChunk;
    gdn::LayoutBuilder b;
    layout.qn = b.add(full * D::kKeyDim * sizeof(float), kAlign, "GDN normalized q");
    layout.kn = b.add(full * D::kKeyDim * sizeof(float), kAlign, "GDN normalized k");
    layout.U = b.add(full * D::kValueDim * sizeof(float), kAlign, "GDN U");
    layout.W = b.add(full * D::kValueDim * sizeof(float), kAlign, "GDN W");
    layout.aqk = b.add(chunks * D::kValueHeads * kBT * kBT * sizeof(float), kAlign, "GDN Aqk");
    layout.eg = b.add(full * D::kValueHeads * sizeof(float), kAlign, "GDN e^G");
    layout.ekd = b.add(full * D::kValueHeads * sizeof(float), kAlign, "GDN key decay");
    layout.dlast = b.add(chunks * D::kValueHeads * sizeof(float), kAlign, "GDN chunk decay");
    layout.total = b.finish(kAlign, "GDN prefill workspace");
    return layout;
}

inline sycl::float4 ld4(const float* p) { return *reinterpret_cast<const sycl::float4*>(p); }
inline void st4(float* p, sycl::float4 v) { *reinterpret_cast<sycl::float4*>(p) = v; }
inline float dot4(sycl::float4 a, sycl::float4 b, float acc) {
    acc = sycl::fma(a.x(), b.x(), acc);
    acc = sycl::fma(a.y(), b.y(), acc);
    acc = sycl::fma(a.z(), b.z(), acc);
    return sycl::fma(a.w(), b.w(), acc);
}

template <int TP>
void launch_prefill_tp(sycl::queue& q, const __nv_bfloat16* conv_out, const float* g,
                       const float* beta, const float* state_in, float* state_out,
                       __nv_bfloat16* core, std::int32_t tokens, void* workspace,
                       std::size_t workspace_bytes) {
    using D = gdn_dims::Sharded<TP>;
    const PrefillLayout layout = plan_prefill_tp<TP>(tokens);
    const std::int32_t full = tokens / D::kChunk * D::kChunk;
    const std::int32_t tail = tokens - full;

    if (full > 0) {
        require(workspace_bytes >= layout.total, "gdn_prefill", "workspace too small");
        ChunkBuffers ws{};
        ws.qn = static_cast<float*>(layout.qn.bind(workspace, workspace_bytes));
        ws.kn = static_cast<float*>(layout.kn.bind(workspace, workspace_bytes));
        ws.U = static_cast<float*>(layout.U.bind(workspace, workspace_bytes));
        ws.W = static_cast<float*>(layout.W.bind(workspace, workspace_bytes));
        ws.aqk = static_cast<float*>(layout.aqk.bind(workspace, workspace_bytes));
        ws.eg = static_cast<float*>(layout.eg.bind(workspace, workspace_bytes));
        ws.ekd = static_cast<float*>(layout.ekd.bind(workspace, workspace_bytes));
        ws.dlast = static_cast<float*>(layout.dlast.bind(workspace, workspace_bytes));
        const int chunks = full / D::kChunk;

        // 1) L2-normalize q & k (1 SG16 per 128-wide head row).
        const std::int64_t head_rows = static_cast<std::int64_t>(full) * D::kQkHeads;
        constexpr int kNormSgPerWg = 16;
        constexpr int kNormWg = kNormSgPerWg * 16;  // 256
        const std::size_t norm_groups =
            static_cast<std::size_t>(div_up<std::int64_t>(2 * head_rows, kNormSgPerWg));
        q.parallel_for(
            sycl::nd_range<1>(norm_groups * kNormWg, kNormWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const std::int64_t row =
                    static_cast<std::int64_t>(item.get_group_linear_id()) * kNormSgPerWg +
                    static_cast<std::int64_t>(sg.get_group_linear_id());
                if (row >= 2 * head_rows) return;
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const bool is_key = row >= head_rows;
                const std::int64_t r = is_key ? (row - head_rows) : row;
                const std::int64_t t = r / D::kQkHeads;
                const std::int64_t h = r - t * D::kQkHeads;
                const int d = lane * 8;
                float vals[8];
                load_raw_qk8(conv_out + t * D::kConvChannels + (is_key ? D::kKeyDim : 0) +
                                 h * kStateDim,
                             d, vals);
                const float sc = head_l2_scale_sg16(sg, vals);
                float* dst = (is_key ? ws.kn : ws.qn) + r * kStateDim + d;
                st4(dst, sycl::float4(vals[0] * sc, vals[1] * sc, vals[2] * sc, vals[3] * sc));
                st4(dst + 4, sycl::float4(vals[4] * sc, vals[5] * sc, vals[6] * sc, vals[7] * sc));
            });

        // 2) Chunk prepare: decays, L, Aqk, and WY solve for U and W.
        // SLM = Ks[64*128] (32 KB) + L[64*64] (16 KB) + G/Bt/BtEg (768 B) = 48.75 KB (< 64 KB!).
        const __nv_bfloat16* v_ptr = conv_out + 2 * D::kKeyDim;
        constexpr int kWg = 256;
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> Ks(kBT * kStateDim, cgh);
            sycl::local_accessor<float, 1> L(kBT * kBT, cgh);
            sycl::local_accessor<float, 1> G(kBT, cgh);
            sycl::local_accessor<float, 1> Bt(kBT, cgh);
            sycl::local_accessor<float, 1> BtEg(kBT, cgh);

            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(D::kValueHeads),
                                                 static_cast<std::size_t>(chunks) * kWg),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int h = static_cast<int>(item.get_group(0));
                    const int chunk = static_cast<int>(item.get_group(1));
                    const int tid = static_cast<int>(item.get_local_id(1));
                    const int qh = h / kGroup;
                    const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;

                    for (int i = tid; i < kBT * (kStateDim / 4); i += kWg) {
                        const int r = i / (kStateDim / 4);
                        const int c4 = (i % (kStateDim / 4)) * 4;
                        const std::int64_t src = ((t0 + r) * D::kQkHeads + qh) * kStateDim + c4;
                        const sycl::float4 kv = ld4(ws.kn + src);
                        Ks[r * kStateDim + c4 + 0] = kv.x();
                        Ks[r * kStateDim + c4 + 1] = kv.y();
                        Ks[r * kStateDim + c4 + 2] = kv.z();
                        Ks[r * kStateDim + c4 + 3] = kv.w();
                    }
                    if (tid < kBT) {
                        Bt[tid] = beta[(t0 + tid) * D::kValueHeads + h];
                        G[tid] = g[(t0 + tid) * D::kValueHeads + h];
                    }
                    sycl::group_barrier(item.get_group());

                    if (tid == 0) {
                        float running = 0.0f;
                        for (int t = 0; t < kBT; ++t) {
                            running += G[t];
                            G[t] = running;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (tid < kBT) {
                        const float eg = sycl::exp(G[tid]);
                        BtEg[tid] = Bt[tid] * eg;
                        ws.eg[(t0 + tid) * D::kValueHeads + h] = eg;
                        ws.ekd[(t0 + tid) * D::kValueHeads + h] = sycl::exp(G[kBT - 1] - G[tid]);
                        if (tid == 0) ws.dlast[chunk * D::kValueHeads + h] = sycl::exp(G[kBT - 1]);
                    }

                    // 64x64 Gram matrices KK and QK (each thread computes 4x4 block).
                    {
                        const int ti = tid / 16;
                        const int tj = tid % 16;
                        float kk[4][4] = {};
                        float qk[4][4] = {};
                        for (int c = 0; c < kStateDim; c += 4) {
                            sycl::float4 ki[4], qi[4], kj[4];
#pragma unroll
                            for (int a = 0; a < 4; ++a) {
                                const int ri = ti + 16 * a;
                                const int rj = tj + 16 * a;
                                ki[a] = sycl::float4(Ks[ri * kStateDim + c + 0],
                                                     Ks[ri * kStateDim + c + 1],
                                                     Ks[ri * kStateDim + c + 2],
                                                     Ks[ri * kStateDim + c + 3]);
                                kj[a] = sycl::float4(Ks[rj * kStateDim + c + 0],
                                                     Ks[rj * kStateDim + c + 1],
                                                     Ks[rj * kStateDim + c + 2],
                                                     Ks[rj * kStateDim + c + 3]);
                                qi[a] = ld4(ws.qn + ((t0 + ri) * D::kQkHeads + qh) * kStateDim + c);
                            }
#pragma unroll
                            for (int a = 0; a < 4; ++a) {
#pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    kk[a][b] = dot4(ki[a], kj[b], kk[a][b]);
                                    qk[a][b] = dot4(qi[a], kj[b], qk[a][b]);
                                }
                            }
                        }
                        float* const aqk =
                            ws.aqk + (static_cast<std::int64_t>(chunk) * D::kValueHeads + h) *
                                         kBT * kBT;
#pragma unroll
                        for (int a = 0; a < 4; ++a) {
#pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const int i = ti + 16 * a;
                                const int j = tj + 16 * b;
                                const float decay = (i >= j) ? sycl::exp(G[i] - G[j]) : 0.0f;
                                L[i * kBT + j] = (i > j) ? (Bt[i] * kk[a][b] * decay) : 0.0f;
                                aqk[i * kBT + j] = (i >= j) ? (qk[a][b] * decay) : 0.0f;
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    // Lower-triangular WY solve: threads 0..127 solve U, threads 128..255 solve W.
                    const bool is_u = tid < kStateDim;
                    const int col = tid & (kStateDim - 1);
                    const __nv_bfloat16* vcol =
                        v_ptr + t0 * D::kConvChannels + static_cast<std::int64_t>(h) * kStateDim +
                        col;
                    float x[kBT];
                    for (int i = 0; i < kBT; ++i) {
                        float rhs =
                            is_u ? (Bt[i] * static_cast<float>(
                                                vcol[static_cast<std::int64_t>(i) * D::kConvChannels]))
                                 : (BtEg[i] * Ks[i * kStateDim + col]);
                        for (int j = 0; j < i; ++j) {
                            rhs = sycl::fma(-L[i * kBT + j], x[j], rhs);
                        }
                        x[i] = rhs;
                    }
                    float* const dst =
                        (is_u ? ws.U : ws.W) + (t0 * D::kValueHeads + h) * kStateDim + col;
                    for (int i = 0; i < kBT; ++i) {
                        dst[static_cast<std::int64_t>(i) * D::kValueDim] = x[i];
                    }
                });
        });

        // 3) Chunk scan across chunks per (value head, 16-row value tile).
        // SLM = S[16*128] (8 KB) + buf[64*128] (32 KB) + partial[16*128] (8 KB) + Vn[64*16] (4 KB)
        //       + eg/ekd (0.5 KB) = 52.5 KB (< 64 KB!).
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> S(kVTile * kStateDim, cgh);
            sycl::local_accessor<float, 1> buf(kBT * kStateDim, cgh);
            sycl::local_accessor<float, 1> partial(kVTile * kStateDim, cgh);
            sycl::local_accessor<float, 1> Vn(kBT * kVTile, cgh);
            sycl::local_accessor<float, 1> eg_s(kBT, cgh);
            sycl::local_accessor<float, 1> ekd_s(kBT, cgh);

            cgh.parallel_for(
                sycl::nd_range<2>(
                    sycl::range<2>(static_cast<std::size_t>(D::kValueHeads),
                                   static_cast<std::size_t>(kStateDim / kVTile) * kWg),
                    sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int h = static_cast<int>(item.get_group(0));
                    const int vtile = static_cast<int>(item.get_group(1));
                    const int tid = static_cast<int>(item.get_local_id(1));
                    const int qh = h / kGroup;
                    const int v0 = vtile * kVTile;
                    const std::int64_t state_base =
                        (static_cast<std::int64_t>(h) * kStateDim + v0) * kStateDim;

                    for (int i = tid; i < kVTile * kStateDim; i += kWg) {
                        S[i] = state_in[state_base + i];
                    }

                    const int t = tid / 4;
                    const int vg = tid % 4;

                    for (int chunk = 0; chunk < chunks; ++chunk) {
                        const std::int64_t t0 = static_cast<std::int64_t>(chunk) * kBT;
                        for (int i = tid; i < kBT * (kStateDim / 4); i += kWg) {
                            const int r = i / (kStateDim / 4);
                            const int c4 = (i % (kStateDim / 4)) * 4;
                            const sycl::float4 wv =
                                ld4(ws.W + ((t0 + r) * D::kValueHeads + h) * kStateDim + c4);
                            buf[r * kStateDim + c4 + 0] = wv.x();
                            buf[r * kStateDim + c4 + 1] = wv.y();
                            buf[r * kStateDim + c4 + 2] = wv.z();
                            buf[r * kStateDim + c4 + 3] = wv.w();
                        }
                        if (tid < kBT) {
                            eg_s[tid] = ws.eg[(t0 + tid) * D::kValueHeads + h];
                            ekd_s[tid] = ws.ekd[(t0 + tid) * D::kValueHeads + h];
                        }
                        float acc[4];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            acc[r] =
                                ws.U[((t0 + t) * D::kValueHeads + h) * kStateDim + v0 + vg + 4 * r];
                        }
                        sycl::group_barrier(item.get_group());

                        for (int c = 0; c < kStateDim; c += 4) {
                            const sycl::float4 w(buf[t * kStateDim + c + 0],
                                                 buf[t * kStateDim + c + 1],
                                                 buf[t * kStateDim + c + 2],
                                                 buf[t * kStateDim + c + 3]);
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int sr = (vg + 4 * r) * kStateDim + c;
                                acc[r] = sycl::fma(-w.x(), S[sr + 0], acc[r]);
                                acc[r] = sycl::fma(-w.y(), S[sr + 1], acc[r]);
                                acc[r] = sycl::fma(-w.z(), S[sr + 2], acc[r]);
                                acc[r] = sycl::fma(-w.w(), S[sr + 3], acc[r]);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < 4; ++r) Vn[t * kVTile + vg + 4 * r] = acc[r];
                        sycl::group_barrier(item.get_group());

                        // Load e^{G_t} * q_t into buf.
                        for (int i = tid; i < kBT * (kStateDim / 4); i += kWg) {
                            const int r = i / (kStateDim / 4);
                            const int c4 = (i % (kStateDim / 4)) * 4;
                            const sycl::float4 qv =
                                ld4(ws.qn + ((t0 + r) * D::kQkHeads + qh) * kStateDim + c4) *
                                eg_s[r];
                            buf[r * kStateDim + c4 + 0] = qv.x();
                            buf[r * kStateDim + c4 + 1] = qv.y();
                            buf[r * kStateDim + c4 + 2] = qv.z();
                            buf[r * kStateDim + c4 + 3] = qv.w();
                        }
                        sycl::group_barrier(item.get_group());

                        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int c = 0; c < kStateDim; c += 4) {
                            const sycl::float4 qv(buf[t * kStateDim + c + 0],
                                                  buf[t * kStateDim + c + 1],
                                                  buf[t * kStateDim + c + 2],
                                                  buf[t * kStateDim + c + 3]);
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int sr = (vg + 4 * r) * kStateDim + c;
                                const sycl::float4 sv(S[sr + 0], S[sr + 1], S[sr + 2], S[sr + 3]);
                                o[r] = dot4(qv, sv, o[r]);
                            }
                        }
                        const float* const aqk_row =
                            ws.aqk +
                            ((static_cast<std::int64_t>(chunk) * D::kValueHeads + h) * kBT + t) *
                                kBT;
                        for (int s = 0; s <= t; s += 4) {
                            const sycl::float4 a = ld4(aqk_row + s);
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int vr = vg + 4 * r;
                                o[r] = sycl::fma(a.x(), Vn[(s + 0) * kVTile + vr], o[r]);
                                o[r] = sycl::fma(a.y(), Vn[(s + 1) * kVTile + vr], o[r]);
                                o[r] = sycl::fma(a.z(), Vn[(s + 2) * kVTile + vr], o[r]);
                                o[r] = sycl::fma(a.w(), Vn[(s + 3) * kVTile + vr], o[r]);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            core[(t0 + t) * D::kValueDim +
                                 static_cast<std::int64_t>(h) * kStateDim + v0 + vg + 4 * r] =
                                __float2bfloat16_rn(o[r] * kOutputScale);
                        }
                        sycl::group_barrier(item.get_group());

                        // Load e^{G_63 - G_t} * k_t into buf and update state S.
                        for (int i = tid; i < kBT * (kStateDim / 4); i += kWg) {
                            const int r = i / (kStateDim / 4);
                            const int c4 = (i % (kStateDim / 4)) * 4;
                            const sycl::float4 kv =
                                ld4(ws.kn + ((t0 + r) * D::kQkHeads + qh) * kStateDim + c4) *
                                ekd_s[r];
                            buf[r * kStateDim + c4 + 0] = kv.x();
                            buf[r * kStateDim + c4 + 1] = kv.y();
                            buf[r * kStateDim + c4 + 2] = kv.z();
                            buf[r * kStateDim + c4 + 3] = kv.w();
                        }
                        const float dl = ws.dlast[chunk * D::kValueHeads + h];
                        sycl::group_barrier(item.get_group());

                        {
                            const int vq = tid / 64;
                            const int kq = (tid / 2) % 32;
                            const int half = tid % 2;
                            sycl::float4 st[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                if (half == 0) {
                                    const int sr = (4 * vq + r) * kStateDim + 4 * kq;
                                    st[r] = sycl::float4(S[sr + 0], S[sr + 1], S[sr + 2],
                                                         S[sr + 3]) *
                                            dl;
                                } else {
                                    st[r] = sycl::float4(0.0f);
                                }
                            }
                            for (int i = 0; i < kBT / 2; ++i) {
                                const int tt = half * (kBT / 2) + i;
                                const int kb = tt * kStateDim + 4 * kq;
                                const sycl::float4 kd(buf[kb + 0], buf[kb + 1], buf[kb + 2],
                                                      buf[kb + 3]);
                                const float vr[4] = {Vn[tt * kVTile + 4 * vq + 0],
                                                     Vn[tt * kVTile + 4 * vq + 1],
                                                     Vn[tt * kVTile + 4 * vq + 2],
                                                     Vn[tt * kVTile + 4 * vq + 3]};
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    st[r].x() = sycl::fma(kd.x(), vr[r], st[r].x());
                                    st[r].y() = sycl::fma(kd.y(), vr[r], st[r].y());
                                    st[r].z() = sycl::fma(kd.z(), vr[r], st[r].z());
                                    st[r].w() = sycl::fma(kd.w(), vr[r], st[r].w());
                                }
                            }
                            if (half == 1) {
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    const int pr = (4 * vq + r) * kStateDim + 4 * kq;
                                    partial[pr + 0] = st[r].x();
                                    partial[pr + 1] = st[r].y();
                                    partial[pr + 2] = st[r].z();
                                    partial[pr + 3] = st[r].w();
                                }
                            }
                            sycl::group_barrier(item.get_group());
                            if (half == 0) {
#pragma unroll
                                for (int r = 0; r < 4; ++r) {
                                    const int sr = (4 * vq + r) * kStateDim + 4 * kq;
                                    S[sr + 0] = st[r].x() + partial[sr + 0];
                                    S[sr + 1] = st[r].y() + partial[sr + 1];
                                    S[sr + 2] = st[r].z() + partial[sr + 2];
                                    S[sr + 3] = st[r].w() + partial[sr + 3];
                                }
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    for (int i = tid; i < kVTile * kStateDim; i += kWg) {
                        state_out[state_base + i] = S[i];
                    }
                });
        });
    }

    if (tail > 0) {
        const __nv_bfloat16* rows = conv_out + static_cast<std::int64_t>(full) * D::kConvChannels;
        const __nv_bfloat16* q_ptr = rows;
        const __nv_bfloat16* k_ptr = rows + D::kKeyDim;
        const __nv_bfloat16* v_ptr = rows + 2 * D::kKeyDim;
        const float* g_ptr = g + static_cast<std::int64_t>(full) * D::kValueHeads;
        const float* b_ptr = beta + static_cast<std::int64_t>(full) * D::kValueHeads;
        const float* s_in = (full > 0) ? state_out : state_in;
        __nv_bfloat16* out_ptr = core + static_cast<std::int64_t>(full) * D::kValueDim;
        constexpr int kVHeads = D::kValueHeads;
        constexpr std::int64_t kQkvLd = D::kConvChannels;
        constexpr int kWg = kNumSg * kSgSize;  // 128

        q.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kVHeads * kStateTiles) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tile = static_cast<int>(item.get_group_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const int vh = tile % kVHeads;
                const int st = tile / kVHeads;
                const int qh = vh / kGroup;
                const int dv_base = st * kBlockDv + sg_id * kDvPerSg;
                const int dqk_base = lane * kQkPerLane;
                const std::int64_t head_off = static_cast<std::int64_t>(vh) * kStateDim * kStateDim;

                float state[2][8];
                load_state_2x8(s_in + head_off, dv_base, dqk_base, state);

                for (std::int32_t tok = 0; tok < tail; ++tok) {
                    float raw_k[8], raw_q[8];
                    load_raw_qk8(k_ptr + static_cast<std::int64_t>(tok) * kQkvLd +
                                     static_cast<std::int64_t>(qh) * kStateDim,
                                 dqk_base, raw_k);
                    const float kf = head_l2_scale_sg16(sg, raw_k);
                    load_raw_qk8(q_ptr + static_cast<std::int64_t>(tok) * kQkvLd +
                                     static_cast<std::int64_t>(qh) * kStateDim,
                                 dqk_base, raw_q);
                    const float qf = head_l2_scale_sg16(sg, raw_q);

                    float key[8], query[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        key[c] = raw_k[c] * kf;
                        query[c] = raw_q[c] * qf;
                    }
                    const std::int64_t goff = static_cast<std::int64_t>(tok) * kVHeads + vh;
                    const float alpha = sycl::exp(g_ptr[goff]);
                    const float bv = b_ptr[goff];
                    const __nv_bfloat16* vp = v_ptr + static_cast<std::int64_t>(tok) * kQkvLd +
                                              static_cast<std::int64_t>(vh) * kStateDim;
                    const float v0 = static_cast<float>(vp[dv_base]);
                    const float v1 = static_cast<float>(vp[dv_base + 1]);

                    step_state_2x8(sg, state, key, alpha, bv, v0, v1);

                    float o0, o1;
                    query_state_2x8(sg, state, query, o0, o1);
                    if (lane == 0) {
                        __nv_bfloat16* dst =
                            out_ptr + static_cast<std::int64_t>(tok) * D::kValueDim +
                            static_cast<std::int64_t>(vh) * kStateDim + dv_base;
                        dst[0] = __float2bfloat16_rn(o0);
                        dst[1] = __float2bfloat16_rn(o1);
                    }
                }
                store_state_2x8(state_out + head_off, dv_base, dqk_base, state);
            });
    }
}

}  // namespace

// ------------------------------------------------------------------ public API

void gdn_conv_decode(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, __nv_bfloat16* conv_out,
                     cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode";
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), kOp,
            "invalid tensor pointer");
    require_pool_conv(pool, layer, control, kOp);
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_conv_decode<1>(q, qkvz, conv_w, pool, layer, control, conv_out);
    } else {
        launch_conv_decode<2>(q, qkvz, conv_w, pool, layer, control, conv_out);
    }
}

void gdn_conv_decode_batched(const __nv_bfloat16* qkvz, const float* conv_w,
                             const GdnStatePool& pool, std::int32_t layer,
                             const std::int32_t* slot_ids, std::int32_t tokens,
                             __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_decode_batched";
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    require(pool.tp == 1 || pool.tp == 2, kOp, "tp must be 1 or 2");
    require(layer >= 0 && layer < gdn_dims::kLayers && pool.slots >= 1, kOp, "invalid layer or slots");
    require(aligned(pool.conv, 4) && aligned(slot_ids, 4), kOp, "invalid pool or slot_ids");
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), kOp,
            "invalid tensor pointer");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_conv_decode_batched<1>(q, qkvz, conv_w, pool, layer, slot_ids, tokens, conv_out);
    } else {
        launch_conv_decode_batched<2>(q, qkvz, conv_w, pool, layer, slot_ids, tokens, conv_out);
    }
}

void gdn_conv_record(const __nv_bfloat16* qkvz, const float* conv_w, const GdnStatePool& pool,
                     std::int32_t layer, const GdnStepControl* control, const GdnRecords& records,
                     std::int32_t tokens, __nv_bfloat16* conv_out, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_conv_record";
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), kOp,
            "invalid tensor pointer");
    require_pool_conv(pool, layer, control, kOp);
    require(records.tp == pool.tp, kOp, "records tp mismatch");
    require(aligned(records.conv, 4), kOp, "invalid conv record");
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_conv_record<1>(q, qkvz, conv_w, pool, layer, control, records, tokens, conv_out);
    } else {
        launch_conv_record<2>(q, qkvz, conv_w, pool, layer, control, records, tokens, conv_out);
    }
}

void gdn_conv_prefill(const __nv_bfloat16* qkvz, const float* conv_w,
                      const __nv_bfloat16* state_in, __nv_bfloat16* state_out,
                      __nv_bfloat16* conv_out, std::int32_t tokens, cudaStream_t stream,
                      std::int32_t tp) {
    constexpr const char* kOp = "gdn_conv_prefill";
    require(tp == 1 || tp == 2, kOp, "tp must be 1 or 2");
    require(aligned(qkvz, 4) && aligned(conv_w, 16) && aligned(conv_out, 4), kOp,
            "invalid tensor pointer");
    require(aligned(state_in, 4) && aligned(state_out, 4), kOp, "invalid state pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        launch_conv_prefill<1>(q, qkvz, conv_w, state_in, state_out, conv_out, tokens);
    } else {
        launch_conv_prefill<2>(q, qkvz, conv_w, state_in, state_out, conv_out, tokens);
    }
}

void gdn_gating(const float* ab, const float* A_log, const float* dt_bias, float* g, float* beta,
                std::int32_t tokens, cudaStream_t stream, std::int32_t tp) {
    constexpr const char* kOp = "gdn_gating";
    require(tp == 1 || tp == 2, kOp, "tp must be 1 or 2");
    require(aligned(ab, 4) && aligned(A_log, 4) && aligned(dt_bias, 4) && aligned(g, 4) &&
                aligned(beta, 4),
            kOp, "invalid tensor pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        launch_gating<1>(q, ab, A_log, dt_bias, g, beta, tokens);
    } else {
        launch_gating<2>(q, ab, A_log, dt_bias, g, beta, tokens);
    }
}

void gdn_out_norm(const __nv_bfloat16* core, const __nv_bfloat16* z, std::int32_t z_ld,
                  const float* w, __nv_bfloat16* out, std::int32_t tokens, cudaStream_t stream,
                  std::int32_t tp) {
    constexpr const char* kOp = "gdn_out_norm";
    require(tp == 1 || tp == 2, kOp, "tp must be 1 or 2");
    require(aligned(core, 8) && aligned(z, 8) && aligned(w, 16) && aligned(out, 8), kOp,
            "invalid tensor pointer");
    require(tokens >= 1, kOp, "tokens must be positive");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        launch_out_norm<1>(q, core, z, z_ld, w, out, tokens);
    } else {
        launch_out_norm<2>(q, core, z, z_ld, w, out, tokens);
    }
}

void gdn_recurrent_decode(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, __nv_bfloat16* core,
                          cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_decode";
    require_pool_rec(pool, layer, control, kOp);
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), kOp,
            "invalid tensor pointer");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_decode<1>(q, conv_out, g, beta, pool, layer, control, core);
    } else {
        launch_rec_decode<2>(q, conv_out, g, beta, pool, layer, control, core);
    }
}

void gdn_recurrent_decode_batched(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                                  const GdnStatePool& pool, std::int32_t layer,
                                  const std::int32_t* slot_ids, std::int32_t tokens,
                                  __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_decode_batched";
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    require(pool.tp == 1 || pool.tp == 2, kOp, "tp must be 1 or 2");
    require(layer >= 0 && layer < gdn_dims::kLayers && pool.slots >= 1, kOp, "invalid layer or slots");
    require(aligned(pool.recurrent, 16) && aligned(slot_ids, 4), kOp, "invalid pool or slot_ids");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), kOp,
            "invalid tensor pointer");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_decode_batched<1>(q, conv_out, g, beta, pool, layer, slot_ids, tokens, core);
    } else {
        launch_rec_decode_batched<2>(q, conv_out, g, beta, pool, layer, slot_ids, tokens, core);
    }
}

void gdn_recurrent_record(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                          const GdnStatePool& pool, std::int32_t layer,
                          const GdnStepControl* control, const GdnRecords& records,
                          std::int32_t tokens, __nv_bfloat16* core, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_record";
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    require_pool_rec(pool, layer, control, kOp);
    require_records(records, pool.tp, kOp);
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(core, 2), kOp,
            "invalid tensor pointer");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_record<1>(q, conv_out, g, beta, pool, layer, control, records, tokens, core);
    } else {
        launch_rec_record<2>(q, conv_out, g, beta, pool, layer, control, records, tokens, core);
    }
}

void gdn_recurrent_norm_decode(const __nv_bfloat16* conv_out, const float* ab,
                               const float* A_log, const float* dt_bias,
                               const __nv_bfloat16* z, std::int32_t z_ld, const float* norm_w,
                               const GdnStatePool& pool, std::int32_t layer,
                               const GdnStepControl* control, __nv_bfloat16* out,
                               float* /*scratch_g*/, float* /*scratch_beta*/,
                               __nv_bfloat16* /*scratch_core*/, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_norm_decode";
    require_pool_rec(pool, layer, control, kOp);
    require(aligned(conv_out, 16) && aligned(ab, 4) && aligned(A_log, 4) && aligned(dt_bias, 4) &&
                aligned(z, 16) && aligned(norm_w, 16) && aligned(out, 16),
            kOp, "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim / pool.tp && z_ld % 8 == 0, kOp, "invalid z row stride");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_norm_decode<1>(q, conv_out, ab, A_log, dt_bias, z, norm_w, pool, layer, control,
                                  out);
    } else {
        launch_rec_norm_decode<2>(q, conv_out, ab, A_log, dt_bias, z, norm_w, pool, layer, control,
                                  out);
    }
}

void gdn_recurrent_norm_record(const __nv_bfloat16* conv_out, const float* ab,
                               const float* A_log, const float* dt_bias,
                               const __nv_bfloat16* z, std::int32_t z_ld, const float* norm_w,
                               const GdnStatePool& pool, std::int32_t layer,
                               const GdnStepControl* control, const GdnRecords& records,
                               std::int32_t tokens, __nv_bfloat16* out,
                               float* /*scratch_g*/, float* /*scratch_beta*/,
                               __nv_bfloat16* /*scratch_core*/, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_norm_record";
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    require_pool_rec(pool, layer, control, kOp);
    require_records(records, pool.tp, kOp);
    require(aligned(conv_out, 16) && aligned(ab, 4) && aligned(A_log, 4) && aligned(dt_bias, 4) &&
                aligned(z, 16) && aligned(norm_w, 16) && aligned(out, 16),
            kOp, "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim / pool.tp && z_ld % 8 == 0, kOp, "invalid z row stride");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_norm_record<1>(q, conv_out, ab, A_log, dt_bias, z, z_ld, norm_w, pool, layer,
                                  control, records, tokens, out);
    } else {
        launch_rec_norm_record<2>(q, conv_out, ab, A_log, dt_bias, z, z_ld, norm_w, pool, layer,
                                  control, records, tokens, out);
    }
}

void gdn_recurrent_norm_decode_batched(const __nv_bfloat16* conv_out, const float* ab,
                                       const float* A_log, const float* dt_bias,
                                       const __nv_bfloat16* z, std::int32_t z_ld,
                                       const float* norm_w, const GdnStatePool& pool,
                                       std::int32_t layer, const std::int32_t* slot_ids,
                                       std::int32_t tokens, __nv_bfloat16* out,
                                       float* /*scratch_g*/, float* /*scratch_beta*/,
                                       __nv_bfloat16* /*scratch_core*/, cudaStream_t stream) {
    constexpr const char* kOp = "gdn_recurrent_norm_decode_batched";
    require(tokens >= 1 && tokens <= kMaxWidth, kOp, "tokens must be 1..16");
    require(pool.tp == 1 || pool.tp == 2, kOp, "tp must be 1 or 2");
    require(layer >= 0 && layer < gdn_dims::kLayers && pool.slots >= 1, kOp, "invalid layer or slots");
    require(aligned(pool.recurrent, 16) && aligned(slot_ids, 4), kOp, "invalid pool or slot_ids");
    require(aligned(conv_out, 16) && aligned(ab, 4) && aligned(A_log, 4) && aligned(dt_bias, 4) &&
                aligned(z, 16) && aligned(norm_w, 16) && aligned(out, 16),
            kOp, "invalid tensor pointer");
    require(z_ld >= gdn_dims::kValueDim / pool.tp && z_ld % 8 == 0, kOp, "invalid z row stride");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_norm_decode_batched<1>(q, conv_out, ab, A_log, dt_bias, z, z_ld, norm_w, pool,
                                          layer, slot_ids, tokens, out);
    } else {
        launch_rec_norm_decode_batched<2>(q, conv_out, ab, A_log, dt_bias, z, z_ld, norm_w, pool,
                                          layer, slot_ids, tokens, out);
    }
}

void gdn_fold(const GdnStatePool& pool, const GdnRecords& records, const GdnStepControl* control,
              std::int32_t width, cudaStream_t stream, std::int32_t ctas) {
    constexpr const char* kOp = "gdn_fold";
    require_pool_rec(pool, 0, control, kOp);
    require(aligned(pool.conv, 16), kOp, "invalid conv state pool");
    require_records(records, pool.tp, kOp);
    require(width >= 1 && width <= kMaxWidth, kOp, "width must be 1..16");
    require(ctas >= 0, kOp, "ctas must be non-negative");
    auto& q = sycl_rt::queue(stream);
    if (pool.tp == 1) {
        launch_rec_fold<1>(q, pool, records, control, width, ctas);
    } else {
        launch_rec_fold<2>(q, pool, records, control, width, ctas);
    }
}

void gdn_swap_slots(GdnStepControl* control, cudaStream_t stream) {
    require(aligned(control, 16), "gdn_swap_slots", "invalid control pointer");
    auto& q = sycl_rt::queue(stream);
    q.single_task([=]() {
        const std::int32_t source = control->source_slot;
        control->source_slot = control->destination_slot;
        control->destination_slot = source;
    });
}

std::size_t gdn_prefill_workspace_bytes(std::int32_t tokens, std::int32_t tp) {
    require(tp == 1 || tp == 2, "gdn_prefill", "tp must be 1 or 2");
    require(tokens >= 1, "gdn_prefill", "tokens must be positive");
    return tp == 1 ? plan_prefill_tp<1>(tokens).total : plan_prefill_tp<2>(tokens).total;
}

void gdn_prefill(const __nv_bfloat16* conv_out, const float* g, const float* beta,
                 const float* state_in, float* state_out, __nv_bfloat16* core,
                 std::int32_t tokens, void* workspace, std::size_t workspace_bytes,
                 cudaStream_t stream, std::int32_t tp) {
    require(tp == 1 || tp == 2, "gdn_prefill", "tp must be 1 or 2");
    require(tokens >= 1, "gdn_prefill", "tokens must be positive");
    require(aligned(conv_out, 16) && aligned(g, 4) && aligned(beta, 4) && aligned(state_in, 16) &&
                aligned(state_out, 16) && aligned(core, 16),
            "gdn_prefill", "invalid tensor pointer");
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        launch_prefill_tp<1>(q, conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                             workspace_bytes);
    } else {
        launch_prefill_tp<2>(q, conv_out, g, beta, state_in, state_out, core, tokens, workspace,
                             workspace_bytes);
    }
}

}  // namespace qwengine::kernels
