#pragma once

// CPU image decoding (PNG/JPEG/BMP/GIF/TGA/PNM via vendored stb_image.h), base64/data-URL/file
// loading, and exact Qwen4-VL / Qwen2VL smart-resize + bicubic + spatial-merge-block patchify.

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qwengine::io {

struct ImagePreprocessOptions {
    std::int32_t patch_size          = 16;
    std::int32_t temporal_patch_size = 2;
    std::int32_t merge_size          = 2;
    std::int64_t min_pixels          = 65536;     // 256 x 256 (preprocessor_config.json shortest_edge)
    std::int64_t max_pixels          = 1048576;   // 1024 x 1024 -> 1024 merged LLM tokens max
};

struct PreprocessedImage {
    std::int32_t grid_t = 1;
    std::int32_t grid_h = 0;  // patches along height (divisible by merge_size)
    std::int32_t grid_w = 0;  // patches along width  (divisible by merge_size)
    // Packed BF16 patches [grid_t * grid_h * grid_w, 3 * 2 * 16 * 16 = 1536] in
    // Qwen2VL spatial-merge-block order: (bh, bw, mh, mw) x (c, t, ph, pw).
    std::vector<std::uint16_t> patches_bf16;
    std::uint64_t content_hash = 0;

    [[nodiscard]] std::int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
    [[nodiscard]] std::int32_t num_merged_tokens() const noexcept {
        return (grid_t * grid_h * grid_w) / 4;
    }
};

// Decode base64 payload (ignores ASCII whitespace; throws std::invalid_argument on malformed data).
[[nodiscard]] std::vector<std::uint8_t> decode_base64(std::string_view input);

// Resolve an OpenAI image_url string ("data:image/...;base64,...", "file://...", or local file path)
// into raw encoded image bytes (throws std::invalid_argument on unsupported schemes like http/https).
[[nodiscard]] std::vector<std::uint8_t> load_image_bytes(std::string_view url_or_path,
                                                         std::size_t max_bytes = 64ULL << 20);

// Decode raw encoded image bytes (PNG/JPEG/etc.) and run Qwen4 smart_resize + bicubic + normalize +
// spatial-merge-block patchify.
[[nodiscard]] PreprocessedImage preprocess_image_bytes(const std::uint8_t* data, std::size_t size,
                                                       const ImagePreprocessOptions& opt = {});

// Convenience: load from url/path and preprocess in one step.
[[nodiscard]] inline PreprocessedImage load_and_preprocess_image(
    std::string_view url_or_path, const ImagePreprocessOptions& opt = {}) {
    const auto bytes = load_image_bytes(url_or_path);
    return preprocess_image_bytes(bytes.data(), bytes.size(), opt);
}

// Convenience: preprocess directly from an RGB8 pixel buffer [height * width * 3] (for tests).
[[nodiscard]] PreprocessedImage preprocess_rgb8(const std::uint8_t* rgb, std::int32_t width,
                                                std::int32_t height,
                                                const ImagePreprocessOptions& opt = {});

}  // namespace qwengine::io
