#pragma once

// Video decoding and frame sampling for Qwen4-35B-A3B multimodal inputs:
//   - Encoded video containers (.mp4/.webm/.mkv/.mov) via optional runtime ffprobe + ffmpeg
//     subprocesses (no shell invocation; bounded stdout & timeout).
//   - Direct video frame arrays (list of image URLs / data URIs / local files) decoded in-process
//     via stb_image (zero ffmpeg dependency).
//   - Qwen3-VL / Qwen4 linspace frame sampling (default 2 fps, even frame count for
//     temporal_patch_size = 2) and per-pair midpoint timestamps for `<t.t seconds>` tokens.

#include "io/image_preprocess.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qwengine::io {

struct VideoPreprocessOptions {
    double target_fps                = 2.0;
    std::int32_t min_frames          = 4;
    std::int32_t max_frames          = 64;
    std::int32_t patch_size          = 16;
    std::int32_t temporal_patch_size = 2;
    std::int32_t merge_size          = 2;
    std::int64_t frame_min_pixels    = 65536;
    std::int64_t frame_max_pixels    = 262144;
    std::size_t max_media_bytes      = 64ULL * 1024ULL * 1024ULL;
    int timeout_s                    = 30;
};

// Compute Qwen3-VL / Qwen4 linspace frame indices for a video with `total_frames` at `source_fps`.
[[nodiscard]] std::vector<std::int32_t> sample_video_frame_indices(
    std::int32_t total_frames, double source_fps, double target_fps, std::int32_t min_frames,
    std::int32_t max_frames);

// Compute per-temporal-pair midpoint timestamps (seconds) from sampled frame indices.
[[nodiscard]] std::vector<double> compute_video_pair_timestamps(
    std::span<const std::int32_t> indices, double source_fps);

// Decode an encoded video container (.mp4/.webm/.mkv/.mov) via ffprobe + ffmpeg subprocesses.
// Throws std::invalid_argument if ffprobe/ffmpeg are unavailable or the container is invalid.
[[nodiscard]] PreprocessedImage preprocess_video_container(
    std::span<const std::uint8_t> container_bytes, const VideoPreprocessOptions& opt = {},
    std::optional<double> requested_fps = std::nullopt);

// Load and decode a video URL/path ("data:video/...;base64,...", "file://...", or local path).
[[nodiscard]] PreprocessedImage load_and_preprocess_video(
    std::string_view url_or_path, const VideoPreprocessOptions& opt = {},
    std::optional<double> requested_fps = std::nullopt);

// Decode a frame-array video (list of image URLs / data URIs / local paths) in-process.
[[nodiscard]] PreprocessedImage preprocess_video_frame_urls(
    const std::vector<std::string>& frame_urls, const VideoPreprocessOptions& opt = {},
    std::optional<double> source_fps = std::nullopt);

// Preprocess directly from an array of RGB8 frames (for tests and programmatic callers).
[[nodiscard]] PreprocessedImage preprocess_video_rgb8_frames(
    std::span<const RgbFrame> raw_frames, const VideoPreprocessOptions& opt = {},
    std::optional<double> source_fps = std::nullopt);

}  // namespace qwengine::io
