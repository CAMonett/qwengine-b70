#pragma once

// Device-resident BF16 weights for Qwen4-35B-A3B's 27-layer Vision Transformer (~852 MiB VRAM).
// Loaded once on Rank 0 when `model.visual.*` tensors are present in the checkpoint.

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>

namespace qwengine::model {

class VisionWeights {
public:
    // Loads all 333 BF16 `model.visual.*` tensors if present; returns an unloaded VisionWeights
    // (`loaded() == false`) when the checkpoint is text-only (no `model.visual.patch_embed.*`).
    static VisionWeights load(const std::filesystem::path& model_dir, cudaStream_t stream);
    static VisionWeights load(const SafetensorsModel& model, cudaStream_t stream);

    VisionWeights()                                    = default;
    VisionWeights(VisionWeights&&) noexcept            = default;
    VisionWeights& operator=(VisionWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return weights_.patch_embed_w != nullptr; }
    [[nodiscard]] const kernels::VisionTowerWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept { return buf_.bytes; }
    [[nodiscard]] std::uint64_t bytes_read() const noexcept { return bytes_read_; }

private:
    DeviceBuffer buf_;
    kernels::VisionTowerWeights weights_{};
    std::uint64_t bytes_read_ = 0;
};

}  // namespace qwengine::model
