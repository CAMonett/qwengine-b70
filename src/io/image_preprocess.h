#pragma once

// CPU image decoding (PNG/JPEG/BMP/GIF/TGA/PNM via vendored stb_image.h), base64/data-URL/file
// loading, and exact Qwen4-VL / Qwen2VL smart-resize + bicubic + spatial-merge-block patchify.

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwengine::io {

struct RgbFrame {
    std::int32_t width  = 0;
    std::int32_t height = 0;
    std::vector<std::uint8_t> rgb;  // tightly packed RGB24: height * width * 3
};

struct ImagePreprocessOptions {
    std::int32_t patch_size          = 16;
    std::int32_t temporal_patch_size = 2;
    std::int32_t merge_size          = 2;
    std::int64_t min_pixels          = 65536;     // 256 x 256 (preprocessor_config.json shortest_edge)
    std::int64_t max_pixels          = 1048576;   // 1024 x 1024 -> 1024 merged LLM tokens max
};

struct PreprocessedImage {
    bool is_video       = false;
    std::int32_t grid_t = 1;
    std::int32_t grid_h = 0;  // patches along height (divisible by merge_size)
    std::int32_t grid_w = 0;  // patches along width  (divisible by merge_size)
    // Packed BF16 patches [grid_t * grid_h * grid_w, 3 * 2 * 16 * 16 = 1536] in
    // Qwen2VL spatial-merge-block order: (tg, bh, bw, mh, mw) x (c, t, ph, pw).
    std::vector<std::uint16_t> patches_bf16;
    // Video only: midpoint timestamp (seconds) per temporal pair [grid_t].
    std::vector<double> frame_timestamps;
    std::uint64_t content_hash = 0;

    [[nodiscard]] std::int32_t num_patches() const noexcept { return grid_t * grid_h * grid_w; }
    [[nodiscard]] std::int32_t num_merged_tokens() const noexcept {
        return (grid_t * grid_h * grid_w) / 4;
    }
    [[nodiscard]] std::int32_t tokens_per_temporal_pair() const noexcept {
        return (grid_h * grid_w) / 4;
    }
};

// Decode base64 payload (ignores ASCII whitespace; throws std::invalid_argument on malformed data).
[[nodiscard]] std::vector<std::uint8_t> decode_base64(std::string_view input);

// Resolve a media URL string ("data:...;base64,...", "file://...", or local file path)
// into raw encoded bytes (rejects remote http/https URLs unless fetched by caller).
[[nodiscard]] std::vector<std::uint8_t> load_image_bytes(std::string_view url_or_path,
                                                         std::size_t max_bytes = 64ULL << 20);

// Decode raw encoded image bytes (PNG/JPEG/BMP/GIF/TGA/PNM) into tightly-packed RGB24.
[[nodiscard]] RgbFrame decode_image_to_rgb8(const std::uint8_t* data, std::size_t size);

// Qwen4 / Qwen2VL smart_resize: returns {h_bar, w_bar} multiples of `factor`.
[[nodiscard]] std::pair<std::int32_t, std::int32_t> smart_resize_dims(
    std::int32_t height, std::int32_t width, std::int32_t factor, std::int64_t min_pixels,
    std::int64_t max_pixels);

// Separable PIL-compatible antialiased bicubic resize returning RGB24 uint8.
[[nodiscard]] RgbFrame resize_rgb8_bicubic_u8(const RgbFrame& src, std::int32_t dst_w,
                                              std::int32_t dst_h);

// Deterministic 64-bit content hash over grid + timestamps + packed BF16 patches.
[[nodiscard]] std::uint64_t compute_media_content_hash(const PreprocessedImage& m) noexcept;

// Pack 1 or more already-resized RGB24 frames (uniform dimensions divisible by patch_size*merge_size)
// into Qwen2VL/Qwen4 BF16 spatial-merge-block patches. Odd frame counts are padded by repeating
// the last frame to match temporal_patch_size = 2.
[[nodiscard]] PreprocessedImage pack_rgb8_frames(std::span<const RgbFrame> frames,
                                                 const ImagePreprocessOptions& opt,
                                                 bool is_video,
                                                 std::vector<double> frame_timestamps = {});

// Decode raw encoded image bytes (PNG/JPEG/etc.) and run Qwen4 smart_resize + bicubic + normalize +
// spatial-merge-block patchify.
[[nodiscard]] PreprocessedImage preprocess_image_bytes(const std::uint8_t* data, std::size_t size,
                                                       const ImagePreprocessOptions& opt = {});

// Convenience: load from url/path and preprocess in one step.
[[nodiscard]] inline PreprocessedImage load_and_preprocess_image(
    std::string_view url_or_path, const ImagePreprocessOptions& opt = {},
    std::size_t max_bytes = 64ULL << 20) {
    const auto bytes = load_image_bytes(url_or_path, max_bytes);
    return preprocess_image_bytes(bytes.data(), bytes.size(), opt);
}

// Convenience: preprocess directly from an RGB8 pixel buffer [height * width * 3] (for tests).
[[nodiscard]] PreprocessedImage preprocess_rgb8(const std::uint8_t* rgb, std::int32_t width,
                                                std::int32_t height,
                                                const ImagePreprocessOptions& opt = {});

}  // namespace qwengine::io
