#include "io/image_preprocess.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_SIMD
#include <stb/stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace qwengine::io {
namespace {

inline std::uint16_t f32_to_bf16_rn(float f) noexcept {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr std::int64_t kMaxRawDecodedPixels = 256LL * 1024LL * 1024LL;
constexpr std::int32_t kMaxImageDim         = 32768;

std::uint64_t fnv1a_64(const std::uint8_t* data, std::size_t size) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < size; ++i) {
        h ^= static_cast<std::uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// PIL bicubic filter kernel (Keys cubic with a = -0.5).
inline float cubic_weight(float x) noexcept {
    x = std::fabs(x);
    constexpr float a = -0.5f;
    if (x < 1.0f) {
        return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    }
    if (x < 2.0f) {
        return (((a * x - 5.0f * a) * x) + 8.0f * a) * x - 4.0f * a;
    }
    return 0.0f;
}

struct ResampleTaps {
    std::vector<std::int32_t> start;
    std::vector<std::int32_t> count;
    std::vector<float> weights;
    std::int32_t max_k = 0;
};

// Separable PIL-compatible antialiased bicubic resampling table for one 1D axis.
ResampleTaps build_bicubic_taps(std::int32_t src_len, std::int32_t dst_len) {
    ResampleTaps t;
    t.start.resize(std::size_t(dst_len));
    t.count.resize(std::size_t(dst_len));

    const float scale   = static_cast<float>(src_len) / static_cast<float>(dst_len);
    const float fscale  = std::max(scale, 1.0f);
    const float support = 2.0f * fscale;
    const int ksize     = static_cast<int>(std::ceil(support)) * 2 + 2;
    t.max_k             = ksize;
    t.weights.assign(std::size_t(dst_len) * std::size_t(ksize), 0.0f);

    for (std::int32_t i = 0; i < dst_len; ++i) {
        const float center = (static_cast<float>(i) + 0.5f) * scale;
        int xmin           = static_cast<int>(std::floor(center - support));
        int xmax           = static_cast<int>(std::ceil(center + support));
        if (xmin < 0) xmin = 0;
        if (xmax > src_len) xmax = src_len;
        const int cnt = std::max(0, xmax - xmin);
        t.start[std::size_t(i)] = xmin;
        t.count[std::size_t(i)] = cnt;

        float wsum = 0.0f;
        float* row = t.weights.data() + std::size_t(i) * std::size_t(ksize);
        for (int k = 0; k < cnt; ++k) {
            const float x = (static_cast<float>(xmin + k) + 0.5f - center) / fscale;
            const float w = cubic_weight(x);
            row[k]        = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            const float inv = 1.0f / wsum;
            for (int k = 0; k < cnt; ++k) row[k] *= inv;
        }
    }
    return t;
}

std::vector<float> resize_rgb8_bicubic(const std::uint8_t* src, std::int32_t sw, std::int32_t sh,
                                       std::int32_t dw, std::int32_t dh) {
    if (sw == dw && sh == dh) {
        std::vector<float> out(std::size_t(dh) * std::size_t(dw) * 3);
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(src[i]);
        return out;
    }
    const ResampleTaps tx = build_bicubic_taps(sw, dw);
    const ResampleTaps ty = build_bicubic_taps(sh, dh);

    // Horizontal pass: [sh, dw, 3]
    std::vector<float> horiz(std::size_t(sh) * std::size_t(dw) * 3, 0.0f);
    for (std::int32_t y = 0; y < sh; ++y) {
        const std::uint8_t* srow = src + std::size_t(y) * std::size_t(sw) * 3;
        float* hrow              = horiz.data() + std::size_t(y) * std::size_t(dw) * 3;
        for (std::int32_t x = 0; x < dw; ++x) {
            const int x0     = tx.start[std::size_t(x)];
            const int cnt    = tx.count[std::size_t(x)];
            const float* wts = tx.weights.data() + std::size_t(x) * std::size_t(tx.max_k);
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int k = 0; k < cnt; ++k) {
                const float w          = wts[k];
                const std::uint8_t* px = srow + std::size_t(x0 + k) * 3;
                c0 += w * static_cast<float>(px[0]);
                c1 += w * static_cast<float>(px[1]);
                c2 += w * static_cast<float>(px[2]);
            }
            hrow[std::size_t(x) * 3 + 0] = c0;
            hrow[std::size_t(x) * 3 + 1] = c1;
            hrow[std::size_t(x) * 3 + 2] = c2;
        }
    }

    // Vertical pass: [dh, dw, 3]
    std::vector<float> out(std::size_t(dh) * std::size_t(dw) * 3, 0.0f);
    for (std::int32_t y = 0; y < dh; ++y) {
        const int y0     = ty.start[std::size_t(y)];
        const int cnt    = ty.count[std::size_t(y)];
        const float* wts = ty.weights.data() + std::size_t(y) * std::size_t(ty.max_k);
        float* drow      = out.data() + std::size_t(y) * std::size_t(dw) * 3;
        for (int k = 0; k < cnt; ++k) {
            const float w     = wts[k];
            const float* hrow = horiz.data() + std::size_t(y0 + k) * std::size_t(dw) * 3;
            const std::size_t n = std::size_t(dw) * 3;
            for (std::size_t i = 0; i < n; ++i) drow[i] += w * hrow[i];
        }
        const std::size_t n = std::size_t(dw) * 3;
        for (std::size_t i = 0; i < n; ++i) {
            drow[i] = std::clamp(drow[i], 0.0f, 255.0f);
        }
    }
    return out;
}

std::pair<std::int32_t, std::int32_t> smart_resize(std::int32_t height, std::int32_t width,
                                                   std::int32_t factor, std::int64_t min_pixels,
                                                   std::int64_t max_pixels) {
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("smart_resize: image dimensions must be positive");
    }
    const double aspect = static_cast<double>(std::max(height, width)) /
                          static_cast<double>(std::min(height, width));
    if (aspect > 200.0) {
        throw std::invalid_argument("smart_resize: extreme aspect ratio (>200) is not supported");
    }
    auto h_bar = std::max<std::int64_t>(
        factor, static_cast<std::int64_t>(std::llround(double(height) / double(factor))) * factor);
    auto w_bar = std::max<std::int64_t>(
        factor, static_cast<std::int64_t>(std::llround(double(width) / double(factor))) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((double(height) * double(width)) / double(max_pixels));
        h_bar = std::max<std::int64_t>(
            factor, static_cast<std::int64_t>(std::floor(double(height) / beta / double(factor))) *
                        factor);
        w_bar = std::max<std::int64_t>(
            factor, static_cast<std::int64_t>(std::floor(double(width) / beta / double(factor))) *
                        factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (double(height) * double(width)));
        h_bar = static_cast<std::int64_t>(std::ceil(double(height) * beta / double(factor))) *
                factor;
        w_bar = static_cast<std::int64_t>(std::ceil(double(width) * beta / double(factor))) *
                factor;
    }
    return {static_cast<std::int32_t>(h_bar), static_cast<std::int32_t>(w_bar)};
}

inline std::uint8_t clamp_u8(float v) noexcept {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<std::uint8_t>(std::lrintf(v));
}

}  // namespace

std::pair<std::int32_t, std::int32_t> smart_resize_dims(std::int32_t height, std::int32_t width,
                                                        std::int32_t factor,
                                                        std::int64_t min_pixels,
                                                        std::int64_t max_pixels) {
    return smart_resize(height, width, factor, min_pixels, max_pixels);
}

RgbFrame decode_image_to_rgb8(const std::uint8_t* data, std::size_t size) {
    if (!data || size == 0) {
        throw std::invalid_argument("decode_image_to_rgb8: empty image data");
    }
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp)) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image header parse failed: ") +
                                    (reason ? reason : "unsupported format"));
    }
    if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
        static_cast<std::int64_t>(w) * static_cast<std::int64_t>(h) > kMaxRawDecodedPixels) {
        throw std::invalid_argument("image dimensions out of bounds");
    }
    unsigned char* raw = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 3);
    if (!raw) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image decode failed: ") +
                                    (reason ? reason : "unknown error"));
    }
    RgbFrame frame;
    frame.width  = w;
    frame.height = h;
    const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u;
    frame.rgb.assign(raw, raw + n);
    stbi_image_free(raw);
    return frame;
}

RgbFrame resize_rgb8_bicubic_u8(const RgbFrame& src, std::int32_t dst_w, std::int32_t dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src;
    if (src.width <= 0 || src.height <= 0 || dst_w <= 0 || dst_h <= 0) {
        throw std::invalid_argument("resize_rgb8_bicubic_u8: invalid dimensions");
    }
    const std::vector<float> resized =
        resize_rgb8_bicubic(src.rgb.data(), src.width, src.height, dst_w, dst_h);
    RgbFrame out;
    out.width  = dst_w;
    out.height = dst_h;
    out.rgb.resize(resized.size());
    for (std::size_t i = 0; i < resized.size(); ++i) {
        out.rgb[i] = clamp_u8(resized[i]);
    }
    return out;
}

std::uint64_t compute_media_content_hash(const PreprocessedImage& m) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    auto mix        = [&](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001b3ULL;
    };
    mix(m.is_video ? 1ULL : 0ULL);
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_t)));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_h)));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(m.grid_w)));
    for (double ts : m.frame_timestamps) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &ts, sizeof(bits));
        mix(bits);
    }
    const std::size_t n = m.patches_bf16.size();
    std::size_t i       = 0;
    for (; i + 4 <= n; i += 4) {
        std::uint64_t w = 0;
        std::memcpy(&w, m.patches_bf16.data() + i, sizeof(w));
        mix(w);
    }
    for (; i < n; ++i) mix(m.patches_bf16[i]);
    return splitmix64(h);
}

PreprocessedImage pack_rgb8_frames(std::span<const RgbFrame> frames,
                                   const ImagePreprocessOptions& opt, bool is_video,
                                   std::vector<double> frame_timestamps) {
    if (frames.empty()) {
        throw std::invalid_argument("pack_rgb8_frames: empty frame list");
    }
    const std::int32_t H = frames[0].height;
    const std::int32_t W = frames[0].width;
    const std::int32_t p = opt.patch_size;
    const std::int32_t tp = opt.temporal_patch_size;
    const std::int32_t m = opt.merge_size;
    if (H <= 0 || W <= 0 || H % (p * m) != 0 || W % (p * m) != 0) {
        throw std::invalid_argument(
            "pack_rgb8_frames: frame dimensions must be positive multiples of patch_size * merge_size");
    }
    const std::size_t expected_bytes =
        static_cast<std::size_t>(H) * static_cast<std::size_t>(W) * 3u;
    for (const auto& f : frames) {
        if (f.height != H || f.width != W || f.rgb.size() != expected_bytes) {
            throw std::invalid_argument("pack_rgb8_frames: inconsistent frame dimensions");
        }
    }

    const std::size_t raw_f = frames.size();
    const std::size_t pad_f =
        ((raw_f + static_cast<std::size_t>(tp) - 1u) / static_cast<std::size_t>(tp)) *
        static_cast<std::size_t>(tp);
    const std::int32_t grid_t   = static_cast<std::int32_t>(pad_f / static_cast<std::size_t>(tp));
    const std::int32_t grid_h   = H / p;
    const std::int32_t grid_w   = W / p;
    const std::int32_t blocks_h = grid_h / m;
    const std::int32_t blocks_w = grid_w / m;
    const std::int32_t patch_dim = 3 * tp * p * p;  // 1536

    PreprocessedImage out;
    out.is_video         = is_video;
    out.grid_t           = grid_t;
    out.grid_h           = grid_h;
    out.grid_w           = grid_w;
    out.frame_timestamps = std::move(frame_timestamps);
    out.patches_bf16.resize(static_cast<std::size_t>(grid_t) * static_cast<std::size_t>(grid_h) *
                            static_cast<std::size_t>(grid_w) * static_cast<std::size_t>(patch_dim));

    std::uint16_t lut[256];
    constexpr float kScale = 2.0f / 255.0f;
    for (int v = 0; v < 256; ++v) {
        lut[v] = f32_to_bf16_rn(static_cast<float>(v) * kScale - 1.0f);
    }

    std::size_t patch_idx = 0;
    for (std::int32_t tg = 0; tg < grid_t; ++tg) {
        const std::uint8_t* f_ptrs[2];
        for (std::int32_t dt = 0; dt < tp; ++dt) {
            const std::size_t fi = std::min<std::size_t>(
                static_cast<std::size_t>(tg * tp + dt), raw_f - 1u);
            f_ptrs[dt] = frames[fi].rgb.data();
        }
        for (std::int32_t bh = 0; bh < blocks_h; ++bh) {
            for (std::int32_t bw = 0; bw < blocks_w; ++bw) {
                for (std::int32_t mh = 0; mh < m; ++mh) {
                    const std::int32_t y0 = (bh * m + mh) * p;
                    for (std::int32_t mw = 0; mw < m; ++mw) {
                        const std::int32_t x0 = (bw * m + mw) * p;
                        std::uint16_t* dst =
                            out.patches_bf16.data() + patch_idx * static_cast<std::size_t>(patch_dim);
                        ++patch_idx;
                        for (std::int32_t c = 0; c < 3; ++c) {
                            for (std::int32_t dt = 0; dt < tp; ++dt) {
                                const std::uint8_t* fbase = f_ptrs[dt];
                                std::uint16_t* d =
                                    dst + static_cast<std::size_t>((c * tp + dt) * p * p);
                                for (std::int32_t ph = 0; ph < p; ++ph) {
                                    const std::uint8_t* row =
                                        fbase +
                                        (static_cast<std::size_t>(y0 + ph) *
                                             static_cast<std::size_t>(W) +
                                         static_cast<std::size_t>(x0)) *
                                            3u +
                                        static_cast<std::size_t>(c);
                                    for (std::int32_t pw = 0; pw < p; ++pw) {
                                        d[ph * p + pw] = lut[row[static_cast<std::size_t>(pw) * 3u]];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out.content_hash = compute_media_content_hash(out);
    return out;
}

std::vector<std::uint8_t> decode_base64(std::string_view input) {
    static constexpr std::int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };

    std::vector<std::uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    std::uint32_t buf = 0;
    int bits          = 0;
    for (unsigned char ch : input) {
        if (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t') continue;
        const std::int8_t v = kDec[ch];
        if (v == -2) break;  // '=' padding
        if (v < 0) throw std::invalid_argument("image: invalid base64 character");
        buf = (buf << 6) | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    return out;
}

std::vector<std::uint8_t> load_image_bytes(std::string_view url_or_path, std::size_t max_bytes) {
    if (url_or_path.starts_with("data:")) {
        const std::size_t comma = url_or_path.find(',');
        if (comma == std::string_view::npos) {
            throw std::invalid_argument("image: malformed data URL (missing ',')");
        }
        const std::string_view header = url_or_path.substr(0, comma);
        if (header.find(";base64") == std::string_view::npos) {
            throw std::invalid_argument("image: only base64-encoded data URLs are supported");
        }
        auto bytes = decode_base64(url_or_path.substr(comma + 1));
        if (bytes.empty() || bytes.size() > max_bytes) {
            throw std::invalid_argument("image: decoded base64 image is empty or exceeds limit");
        }
        return bytes;
    }
    if (url_or_path.starts_with("http://") || url_or_path.starts_with("https://")) {
        throw std::invalid_argument(
            "media: remote HTTP(S) URLs are not fetched by qwengine; pass a base64 data URL "
            "or local file path");
    }
    std::string path_str;
    if (url_or_path.starts_with("file://")) {
        path_str = std::string(url_or_path.substr(7));
    } else {
        path_str = std::string(url_or_path);
    }
    std::ifstream file(std::filesystem::path(path_str), std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::invalid_argument("image: cannot open file: " + path_str);
    }
    const auto sz = file.tellg();
    if (sz <= 0 || static_cast<std::size_t>(sz) > max_bytes) {
        throw std::invalid_argument("image: file is empty or exceeds limit: " + path_str);
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        throw std::invalid_argument("image: failed to read file: " + path_str);
    }
    return bytes;
}

PreprocessedImage preprocess_rgb8(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                  const ImagePreprocessOptions& opt) {
    if (!rgb || width <= 0 || height <= 0) {
        throw std::invalid_argument("preprocess_rgb8: invalid image buffer");
    }
    const std::int32_t factor = opt.patch_size * opt.merge_size;  // 32
    const auto [rh, rw]       = smart_resize(height, width, factor, opt.min_pixels, opt.max_pixels);
    const std::vector<float> resized = resize_rgb8_bicubic(rgb, width, height, rw, rh);

    const std::int32_t grid_h   = rh / opt.patch_size;
    const std::int32_t grid_w   = rw / opt.patch_size;
    const std::int32_t blocks_h = grid_h / opt.merge_size;
    const std::int32_t blocks_w = grid_w / opt.merge_size;
    const std::int32_t p        = opt.patch_size;
    const std::int32_t tp       = opt.temporal_patch_size;
    const std::int32_t patch_dim = 3 * tp * p * p;  // 1536

    PreprocessedImage out;
    out.grid_t       = 1;
    out.grid_h       = grid_h;
    out.grid_w       = grid_w;
    out.content_hash = fnv1a_64(rgb, std::size_t(width) * std::size_t(height) * 3);
    out.patches_bf16.resize(std::size_t(grid_h * grid_w) * std::size_t(patch_dim));

    // Exact Qwen2VLImageProcessor.patchify layout:
    //   patch index: (bh, bw, mh, mw)
    //   within patch: (c, t, ph, pw) with normalize (px / 255.0 - 0.5) / 0.5 = px * (2/255) - 1
    constexpr float kScale = 2.0f / 255.0f;
    std::size_t patch_idx  = 0;
    for (std::int32_t bh = 0; bh < blocks_h; ++bh) {
        for (std::int32_t bw = 0; bw < blocks_w; ++bw) {
            for (std::int32_t mh = 0; mh < opt.merge_size; ++mh) {
                for (std::int32_t mw = 0; mw < opt.merge_size; ++mw) {
                    std::uint16_t* dst = out.patches_bf16.data() + patch_idx * std::size_t(patch_dim);
                    const std::int32_t y0 = (bh * opt.merge_size + mh) * p;
                    const std::int32_t x0 = (bw * opt.merge_size + mw) * p;
                    for (std::int32_t c = 0; c < 3; ++c) {
                        for (std::int32_t ph = 0; ph < p; ++ph) {
                            const float* srow = resized.data() + std::size_t(y0 + ph) * std::size_t(rw) * 3;
                            for (std::int32_t pw = 0; pw < p; ++pw) {
                                const float norm_v = srow[std::size_t(x0 + pw) * 3 + c] * kScale - 1.0f;
                                const std::uint16_t bf = f32_to_bf16_rn(norm_v);
                                for (std::int32_t t = 0; t < tp; ++t) {
                                    const std::size_t col =
                                        ((std::size_t(c) * std::size_t(tp) + std::size_t(t)) *
                                             std::size_t(p) +
                                         std::size_t(ph)) *
                                            std::size_t(p) +
                                        std::size_t(pw);
                                    dst[col] = bf;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return out;
}

PreprocessedImage preprocess_image_bytes(const std::uint8_t* data, std::size_t size,
                                         const ImagePreprocessOptions& opt) {
    if (!data || size == 0) {
        throw std::invalid_argument("preprocess_image_bytes: empty image data");
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* rgb = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 3);
    if (!rgb) {
        const char* reason = stbi_failure_reason();
        throw std::invalid_argument(std::string("image decode failed: ") +
                                    (reason ? reason : "unknown error"));
    }
    try {
        PreprocessedImage res = preprocess_rgb8(rgb, w, h, opt);
        res.content_hash      = fnv1a_64(data, size);
        stbi_image_free(rgb);
        return res;
    } catch (...) {
        stbi_image_free(rgb);
        throw;
    }
}

}  // namespace qwengine::io
