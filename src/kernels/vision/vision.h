#pragma once

// Qwen4-35B-A3B Vision Transformer (ViT) kernels:
//   depth=27, hidden=1152, num_heads=16 (head_dim=72), intermediate=4304,
//   patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
//   num_position_embeddings=2304 (48x48 learned grid, bilinear align_corners=true),
//   axial 2D RoPE (theta=10000, spatial_dim=36 -> 18 H + 18 W freqs),
//   2x2 spatial merger -> out_hidden=2048 BF16 embeddings for the LLM.
//
// Runs eagerly during multimodal prefill on Rank 0; zero overhead on text-only decode/verify.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwengine::kernels {

namespace vision_dims {
inline constexpr std::int32_t kDepth           = 27;
inline constexpr std::int32_t kHidden          = 1152;
inline constexpr std::int32_t kNumHeads        = 16;
inline constexpr std::int32_t kHeadDim         = 72;
inline constexpr std::int32_t kIntermediate    = 4304;
inline constexpr std::int32_t kInChannels      = 3;
inline constexpr std::int32_t kPatchSize       = 16;
inline constexpr std::int32_t kTemporalPatch   = 2;
inline constexpr std::int32_t kSpatialMerge    = 2;
inline constexpr std::int32_t kMergeUnit       = kSpatialMerge * kSpatialMerge;  // 4
inline constexpr std::int32_t kPatchDim        = kInChannels * kTemporalPatch * kPatchSize * kPatchSize;  // 1536
inline constexpr std::int32_t kNumPosEmbeds    = 2304;
inline constexpr std::int32_t kPosGridSide     = 48;
inline constexpr std::int32_t kMergerHidden    = kHidden * kMergeUnit;  // 4608
inline constexpr std::int32_t kOutHidden       = 2048;
inline constexpr float kLayerNormEps           = 1.0e-6f;
inline constexpr float kVisionRopeTheta        = 10000.0f;
}  // namespace vision_dims

struct VisionBlockWeights {
    const __nv_bfloat16* norm1_w = nullptr;  // [1152]
    const __nv_bfloat16* norm1_b = nullptr;  // [1152]
    const __nv_bfloat16* qkv_w   = nullptr;  // [3456, 1152]
    const __nv_bfloat16* qkv_b   = nullptr;  // [3456]
    const __nv_bfloat16* proj_w  = nullptr;  // [1152, 1152]
    const __nv_bfloat16* proj_b  = nullptr;  // [1152]
    const __nv_bfloat16* norm2_w = nullptr;  // [1152]
    const __nv_bfloat16* norm2_b = nullptr;  // [1152]
    const __nv_bfloat16* fc1_w   = nullptr;  // [4304, 1152]
    const __nv_bfloat16* fc1_b   = nullptr;  // [4304]
    const __nv_bfloat16* fc2_w   = nullptr;  // [1152, 4304]
    const __nv_bfloat16* fc2_b   = nullptr;  // [1152]
};

struct VisionTowerWeights {
    const __nv_bfloat16* patch_embed_w = nullptr;  // [1152, 1536]
    const __nv_bfloat16* patch_embed_b = nullptr;  // [1152]
    const __nv_bfloat16* pos_embed     = nullptr;  // [2304, 1152]
    std::array<VisionBlockWeights, vision_dims::kDepth> blocks{};
    const __nv_bfloat16* merger_norm_w = nullptr;  // [1152]
    const __nv_bfloat16* merger_norm_b = nullptr;  // [1152]
    const __nv_bfloat16* merger_fc1_w  = nullptr;  // [4608, 4608]
    const __nv_bfloat16* merger_fc1_b  = nullptr;  // [4608]
    const __nv_bfloat16* merger_fc2_w  = nullptr;  // [2048, 4608]
    const __nv_bfloat16* merger_fc2_b  = nullptr;  // [2048]
};

struct VisionGridThw {
    std::int32_t t = 1;
    std::int32_t h = 0;  // patches along height (divisible by kSpatialMerge)
    std::int32_t w = 0;  // patches along width  (divisible by kSpatialMerge)
};

// Scratch bytes required by vision_encode() for `total_patches` packed patches.
[[nodiscard]] std::size_t vision_encode_workspace_bytes(std::int32_t total_patches);

// End-to-end ViT forward pass:
//   patches_dev: BF16 [total_patches, 1536] in Qwen2VL spatial-merge-block patch order
//   grids:       host array of per-image (t, h, w) patch grids whose sum(t*h*w) == total_patches
//   out_dev:     BF16 [total_patches / 4, 2048] merged visual embeddings for the LLM
//   workspace:   device buffer of at least vision_encode_workspace_bytes(total_patches) bytes
void vision_encode(const VisionTowerWeights& w, const __nv_bfloat16* patches_dev,
                   const std::vector<VisionGridThw>& grids, __nv_bfloat16* out_dev,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

// Building blocks exposed for unit testing against CPU FP32 oracles.
void vision_layernorm(const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* b,
                      __nv_bfloat16* y, std::int32_t rows, std::int32_t cols, float eps,
                      cudaStream_t stream);

void vision_qkv_bias_rope(const __nv_bfloat16* qkv_in, const __nv_bfloat16* bias,
                          const std::int32_t* pos_hw, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                          __nv_bfloat16* v_out, std::int32_t tokens, cudaStream_t stream);

void vision_attention_varlen(const __nv_bfloat16* q, const __nv_bfloat16* k,
                             const __nv_bfloat16* v, const std::int32_t* cu_seqlens,
                             std::int32_t num_seqs, __nv_bfloat16* out, std::int32_t total_tokens,
                             cudaStream_t stream);

}  // namespace qwengine::kernels
