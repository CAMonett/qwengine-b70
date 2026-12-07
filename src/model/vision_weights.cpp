#include "model/vision_weights.h"

#include "core/device.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwengine::model {
namespace {

namespace vd = kernels::vision_dims;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

struct TensorPlan {
    std::string name;
    std::uint64_t elems = 0;
    std::uint64_t off   = 0;
    const __nv_bfloat16** dst = nullptr;
};

}  // namespace

VisionWeights VisionWeights::load(const std::filesystem::path& model_dir, cudaStream_t stream) {
    SafetensorsModel model(model_dir);
    return load(model, stream);
}

VisionWeights VisionWeights::load(const SafetensorsModel& model, cudaStream_t stream) {
    VisionWeights vw;
    if (!model.contains("model.visual.patch_embed.proj.weight")) {
        return vw;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<TensorPlan> plan;
    plan.reserve(340);
    std::uint64_t cursor = 0;

    auto add = [&](std::string name, std::uint64_t elems, const __nv_bfloat16*& dst) {
        const std::uint64_t off = align_up(cursor);
        cursor                  = off + elems * sizeof(__nv_bfloat16);
        plan.push_back(TensorPlan{std::move(name), elems, off, &dst});
    };

    auto& W = vw.weights_;
    add("model.visual.patch_embed.proj.weight", std::uint64_t(vd::kHidden) * vd::kPatchDim, W.patch_embed_w);
    add("model.visual.patch_embed.proj.bias", vd::kHidden, W.patch_embed_b);
    add("model.visual.pos_embed.weight", std::uint64_t(vd::kNumPosEmbeds) * vd::kHidden, W.pos_embed);

    for (int l = 0; l < vd::kDepth; ++l) {
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        auto& b             = W.blocks[std::size_t(l)];
        add(p + "norm1.weight", vd::kHidden, b.norm1_w);
        add(p + "norm1.bias", vd::kHidden, b.norm1_b);
        add(p + "attn.qkv.weight", std::uint64_t(3 * vd::kHidden) * vd::kHidden, b.qkv_w);
        add(p + "attn.qkv.bias", 3 * vd::kHidden, b.qkv_b);
        add(p + "attn.proj.weight", std::uint64_t(vd::kHidden) * vd::kHidden, b.proj_w);
        add(p + "attn.proj.bias", vd::kHidden, b.proj_b);
        add(p + "norm2.weight", vd::kHidden, b.norm2_w);
        add(p + "norm2.bias", vd::kHidden, b.norm2_b);
        add(p + "mlp.linear_fc1.weight", std::uint64_t(vd::kIntermediate) * vd::kHidden, b.fc1_w);
        add(p + "mlp.linear_fc1.bias", vd::kIntermediate, b.fc1_b);
        add(p + "mlp.linear_fc2.weight", std::uint64_t(vd::kHidden) * vd::kIntermediate, b.fc2_w);
        add(p + "mlp.linear_fc2.bias", vd::kHidden, b.fc2_b);
    }

    add("model.visual.merger.norm.weight", vd::kHidden, W.merger_norm_w);
    add("model.visual.merger.norm.bias", vd::kHidden, W.merger_norm_b);
    add("model.visual.merger.linear_fc1.weight", std::uint64_t(vd::kMergerHidden) * vd::kMergerHidden, W.merger_fc1_w);
    add("model.visual.merger.linear_fc1.bias", vd::kMergerHidden, W.merger_fc1_b);
    add("model.visual.merger.linear_fc2.weight", std::uint64_t(vd::kOutHidden) * vd::kMergerHidden, W.merger_fc2_w);
    add("model.visual.merger.linear_fc2.bias", vd::kOutHidden, W.merger_fc2_b);

    vw.buf_       = DeviceBuffer(align_up(cursor));
    auto* d_base  = static_cast<std::uint8_t*>(vw.buf_.p);
    std::vector<std::uint8_t> tmp;
    std::uint64_t total_read = 0;

    for (const auto& item : plan) {
        const auto ref           = model.at(item.name);
        const std::uint64_t want = item.elems * sizeof(__nv_bfloat16);
        if (ref->dtype != "BF16" || ref->bytes != want) {
            throw std::runtime_error("vision_weights: unexpected dtype/size for " + item.name +
                                     " (got " + ref->dtype + ", " + std::to_string(ref->bytes) +
                                     " B; expected BF16, " + std::to_string(want) + " B)");
        }
        tmp.resize(static_cast<std::size_t>(want));
        ref.file->read(*ref.tensor, tmp.data());
        CUDA_CHECK(cudaMemcpyAsync(d_base + item.off, tmp.data(), static_cast<std::size_t>(want),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        *item.dst = reinterpret_cast<const __nv_bfloat16*>(d_base + item.off);
        total_read += want;
    }

    vw.bytes_read_ = total_read;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded Qwen4 vision tower ({} BF16 tensors, {:.1f} MiB VRAM) in {:.2f}s",
                 plan.size(), double(vw.buf_.bytes) / double(1ull << 20), dt);
    return vw;
}

}  // namespace qwengine::model
