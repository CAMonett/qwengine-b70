#pragma once

// GPU-resident NVFP4 Mixture-of-Experts kernels for Qwen4-35B-A3B:
//   256 routed experts, top-8 softmax-renormalized routing, hidden=2048, inter=512.
//
// Model semantics (per token t, MoE input x = mix bf16 [T][2048]):
//   p_e  = softmax(router_logits[t][0..255])          (FP32, stride 257: col 256 is shared gate)
//   top-8 over router_logits[t][0..255]               (ties -> lower expert id)
//   w_k  = p_{e_k} / sum_{j=0..7} p_{e_j}             (norm_topk_prob = true, FP32)
//   y[t] = sum_k w_k * down_{e_k}(silu(gate_{e_k} x) * (up_{e_k} x)) + y_shared[t]
//   X[t][s] += inj[t][s] * y[t]                       (4-stream GR residual write)
//
// NVFP4 expert weight storage (per layer, 100% GPU-resident):
//   w13           u8   [256][1024][1024]  interleaved: row 2i = gate i, row 2i+1 = up i (E2M1x2)
//   w13_scale     u8   [256][1024][128]   E4M3 block scales per 16 elements
//   w13_gate_fac  f32  [256]              gate_proj.weight_scale_2 per expert
//   w13_up_fac    f32  [256]              up_proj.weight_scale_2 per expert
//   w2            u8   [256][2048][256]   down_proj packed E2M1x2
//   w2_scale      u8   [256][2048][32]    E4M3 block scales per 16 elements
//   w2_fac        f32  [256]              down_proj.weight_scale_2 per expert

#include "core/model_dims.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::kernels {

struct Nvfp4Experts {
    const std::uint8_t* w13           = nullptr;  // [256][1024][1024]
    const std::uint8_t* w13_scale     = nullptr;  // [256][1024][128]
    const float* w13_gate_factor      = nullptr;  // [256]
    const float* w13_up_factor        = nullptr;  // [256]
    const std::uint8_t* w2            = nullptr;  // [256][2048][256]
    const std::uint8_t* w2_scale      = nullptr;  // [256][2048][32]
    const float* w2_factor            = nullptr;  // [256]
};

// ------------------------------------------------------------------------------------- decode
// Decode/verify (1 <= M <= 16, CUDA-graph capturable, deterministic, PDL-capable).

struct MoeDecodeWorkspace {
    std::int32_t* idx        = nullptr;  // [16][8]
    float* wts               = nullptr;  // [16][8]
    __nv_bfloat16* act       = nullptr;  // [16][8][512]
    std::uint32_t* route_done = nullptr; // [1] atomic counter (zeroed once, auto-reset by kernel)
};

std::size_t moe_decode_workspace_bytes();
MoeDecodeWorkspace make_moe_decode_workspace(void* base);  // 256-byte aligned

// Softmax + top-8 + renormalize over router_logits [M][router_ld] (router_ld = 257).
void moe_route_decode(const float* router_logits, std::int32_t router_ld, std::int32_t M,
                      std::int32_t* idx, float* wts, cudaStream_t stream);

#if defined(QWENGINE_SYCL)
// Fused BF16 router GEMV ([257, 2048]) + softmax top-8 routing for decode/verify (1 <= M <= 16).
// Writes full router_logits [M][257] (including shared expert gate logit at col 256), idx [M][8],
// and wts [M][8] in a single kernel launch. `done_counter` must start at 0 and is auto-reset to 0
// by the last finishing workgroup (SYCL-graph safe).
void moe_router_route_decode(const __nv_bfloat16* x, const __nv_bfloat16* router_w, std::int32_t M,
                             float* router_logits, std::int32_t* idx, float* wts,
                             std::uint32_t* done_counter, cudaStream_t stream);

// Fused routed NVFP4 gate/up+SwiGLU + FP8 shared_gate_up+SwiGLU in a single kernel launch.
// Eliminates the separate shared_gate_up launch and aux-stream fork/join barriers.
void moe_up_shared_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                          const Nvfp4Experts& experts, const std::uint8_t* shared_gu_codes,
                          const __nv_bfloat16* shared_gu_scales, __nv_bfloat16* act,
                          __nv_bfloat16* shared_h, cudaStream_t stream, std::int32_t tp = 1);

// Fused routed NVFP4 down + FP8 shared_down (SharedScale) + 4-stream GR write (TP1) or FP32
// partial output (TP2). Eliminates the separate shared_down launch and y_shared global round-trip.
void moe_down_shared_combine_decode(const __nv_bfloat16* act, std::int32_t M,
                                    const std::int32_t* idx, const float* wts,
                                    const Nvfp4Experts& experts, const __nv_bfloat16* shared_h,
                                    const std::uint8_t* shared_dn_codes,
                                    const __nv_bfloat16* shared_dn_scales,
                                    const float* shared_gate_logit, std::int32_t gate_stride,
                                    const float* inj, float* X, cudaStream_t stream,
                                    std::int32_t tp = 1);

void moe_down_shared_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M,
                                        const std::int32_t* idx, const float* wts,
                                        const Nvfp4Experts& experts, const __nv_bfloat16* shared_h,
                                        const std::uint8_t* shared_dn_codes,
                                        const __nv_bfloat16* shared_dn_scales,
                                        const float* shared_gate_logit, std::int32_t gate_stride,
                                        float* y_out, cudaStream_t stream, std::int32_t tp = 2);
#endif

// Routed expert gate/up + SwiGLU: x bf16 [M][2048] -> act bf16 [M][8][512 / tp].
void moe_up_decode(const __nv_bfloat16* x, std::int32_t M, const std::int32_t* idx,
                   const Nvfp4Experts& experts, __nv_bfloat16* act, bool pdl, cudaStream_t stream,
                   std::int32_t tp = 1);

// Routed expert down + weighted sum + y_shared + 4-stream GR write into X FP32 [M][4][2048].
void moe_down_combine_decode(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                             const float* wts, const Nvfp4Experts& experts, const float* y_shared,
                             const float* inj, float* X, bool pdl, cudaStream_t stream,
                             std::int32_t tp = 1);

// TP2 partial-output variant: computes routed down + y_shared into BF16 or FP32 [M][2048]
// (without writing X), ready for fused P2P all-reduce + GR residual write.
void moe_down_partial_decode_bf16(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                  const float* wts, const Nvfp4Experts& experts,
                                  const float* y_shared, __nv_bfloat16* y_out, bool pdl,
                                  cudaStream_t stream, std::int32_t tp = 2);
void moe_down_partial_decode_f32(const __nv_bfloat16* act, std::int32_t M, const std::int32_t* idx,
                                 const float* wts, const Nvfp4Experts& experts,
                                 const float* y_shared, float* y_out, bool pdl,
                                 cudaStream_t stream, std::int32_t tp = 2);

// ------------------------------------------------------------------------------------- prefill
// Prefill (eager, any T >= 1): expert-grouped BF16 tensor-core GEMMs over on-the-fly decoded NVFP4.

struct MoePrefillWorkspace {
    std::int32_t* idx        = nullptr;  // [T * 8]
    float* wts               = nullptr;  // [T * 8]
    std::int32_t* counts     = nullptr;  // [256]
    std::int32_t* tiles_n    = nullptr;  // [1]
    int4* tiles              = nullptr;  // [max_tiles]: {expert, pair_begin, count, 0}
    std::int32_t* pair_token = nullptr;  // [T * 8]
    std::int32_t* pair_dst   = nullptr;  // [T * 8]
    __nv_bfloat16* act       = nullptr;  // [T * 8][512]
    __nv_bfloat16* down      = nullptr;  // [T * 8][2048]
};

std::size_t moe_prefill_workspace_bytes(std::int32_t max_tokens);
MoePrefillWorkspace make_moe_prefill_workspace(void* base, std::int32_t max_tokens);

// When `y_partial_out != nullptr` (TP2 mode), writes the local rank's combined FP32 [T][2048]
// partial sum to `y_partial_out` instead of updating `X` (caller runs P2P all-reduce + GR write).
void moe_prefill(const __nv_bfloat16* x, const float* router_logits, std::int32_t router_ld,
                 std::int32_t T, const Nvfp4Experts& experts, const float* y_shared,
                 const float* inj, float* X, const MoePrefillWorkspace& ws, cudaStream_t stream,
                 std::int32_t tp = 1, float* y_partial_out = nullptr);

}  // namespace qwengine::kernels
