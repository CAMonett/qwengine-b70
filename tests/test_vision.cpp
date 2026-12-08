// Unit tests for Qwen4-35B-A3B Vision Tower (Images + Video):
//   1. Image preprocessing (smart_resize, bicubic, spatial-merge-block patchify, base64)
//   2. Vision LayerNorm, axial 2D RoPE + QKV split, varlen bidirectional attention
//   3. Visual embedding scatter into 4 residual streams
//   4. QSA interleaved [11, 11, 10] 3D M-RoPE + indexer block-start M-RoPE ring + decode delta
//   5. OpenAI Chat Completions `image_url`, `video_url`, `video` parsing & lowering
//   6. Video frame sampling, per-pair midpoint timestamps & multi-frame BF16 patchify oracle
//   7. Video container (.mp4 via ffmpeg) & in-process frame-array decoding + remote URL rejection
//   8. Temporal 3D M-RoPE (grid_t=3 video) + CLI video flags + decode page salt

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "io/image_preprocess.h"
#include "io/video_preprocess.h"
#include "kernels/head/head.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"
#include "kernels/vision/vision.h"
#include "serve/cli_common.h"
#include "serve/openai_chat.h"
#include "serve/translate.h"
#include "text/chat_template.h"
#include "text/frontend.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
namespace vk = qwengine::kernels::vision_dims;

void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

std::uint16_t f32_to_bf16_u16(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    std::uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

float bf16_to_f32(__nv_bfloat16 b) { return static_cast<float>(b); }

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    check(got.size() == ref.size(), "rel_l2 size mismatch");
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

// ------------------------------------------------------------------ 1. Image preprocessing

void test_image_preprocess() {
    std::cout << "[test_vision] 1. image_preprocess..." << std::flush;

    // 64x64 synthetic image with min_pixels=4096 (exact multiple of 32, no resize distortion)
    const int W = 64, H = 64;
    std::vector<std::uint8_t> rgb(std::size_t(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const std::size_t idx = (std::size_t(y) * W + x) * 3;
            rgb[idx + 0] = static_cast<std::uint8_t>((x * 4) & 255);
            rgb[idx + 1] = static_cast<std::uint8_t>((y * 4) & 255);
            rgb[idx + 2] = static_cast<std::uint8_t>(((x + y) * 2) & 255);
        }
    }
    io::ImagePreprocessOptions opt;
    opt.min_pixels = 4096;
    opt.max_pixels = 65536;
    const io::PreprocessedImage img = io::preprocess_rgb8(rgb.data(), W, H, opt);
    check(img.grid_t == 1 && img.grid_h == 4 && img.grid_w == 4, "64x64 grid is (1,4,4)");
    check(img.num_patches() == 16 && img.num_merged_tokens() == 4, "64x64 patch/token counts");
    check(img.patches_bf16.size() == 16u * 1536u, "patches_bf16 size");

    // Verify smart_resize upscales 64x64 under default min_pixels (65536 = 256x256)
    const io::PreprocessedImage img_up = io::preprocess_rgb8(rgb.data(), W, H);
    check(img_up.grid_h == 16 && img_up.grid_w == 16, "default min_pixels upscales 64x64 -> 256x256");

    // Verify spatial-merge-block patch order: patch index 5 = (bh=0, bw=1, mh=0, mw=1)
    // i.e., py = (0*2 + 0)*16 = 0, px = (1*2 + 1)*16 = 48.
    const int patch_idx = ((0 * 2 + 1) * 2 + 0) * 2 + 1;  // 5
    const std::uint16_t* p5 = img.patches_bf16.data() + std::size_t(patch_idx) * 1536;
    for (int c = 0; c < 3; ++c) {
        const float expected = (float(rgb[(0 * W + 48) * 3 + c]) / 255.0f - 0.5f) / 0.5f;
        const std::uint16_t exp_bf16 = f32_to_bf16_u16(expected);
        // Temporal frames t=0 and t=1 are identical duplicates.
        check(p5[(c * 2 + 0) * 256 + 0] == exp_bf16, "patch5 t=0 top-left value");
        check(p5[(c * 2 + 1) * 256 + 0] == exp_bf16, "patch5 t=1 duplicate value");
    }

    // Content hash sensitivity
    rgb[10] ^= 1u;
    const io::PreprocessedImage img2 = io::preprocess_rgb8(rgb.data(), W, H, opt);
    check(img.content_hash != img2.content_hash, "content_hash detects 1-bit pixel change");

    // Base64 decode check ("Hello, B70!" -> "SGVsbG8sIEI3MCE=")
    const auto dec = io::decode_base64("SGVsbG8sIEI3MCE=");
    check(std::string(dec.begin(), dec.end()) == "Hello, B70!", "base64 decode exact");

    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 2. Vision LayerNorm + RoPE + Varlen Attention

void test_vision_kernels(cudaStream_t stream) {
    std::cout << "[test_vision] 2. vision_layernorm + qkv_bias_rope + attention_varlen..."
              << std::flush;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 2a. LayerNorm [16, 1152]
    {
        const int rows = 16, cols = vk::kHidden;
        std::vector<__nv_bfloat16> h_x(rows * cols), h_w(cols), h_b(cols);
        for (auto& v : h_x) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_w) v = __float2bfloat16_rn(1.0f + 0.1f * dist(rng));
        for (auto& v : h_b) v = __float2bfloat16_rn(0.1f * dist(rng));

        std::vector<float> ref(rows * cols);
        for (int r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (int c = 0; c < cols; ++c) mean += bf16_to_f32(h_x[r * cols + c]);
            mean /= cols;
            double var = 0.0;
            for (int c = 0; c < cols; ++c) {
                const double d = bf16_to_f32(h_x[r * cols + c]) - mean;
                var += d * d;
            }
            var /= cols;
            const double inv = 1.0 / std::sqrt(var + double(vk::kLayerNormEps));
            for (int c = 0; c < cols; ++c) {
                const double norm = (bf16_to_f32(h_x[r * cols + c]) - mean) * inv;
                ref[r * cols + c] =
                    float(norm * bf16_to_f32(h_w[c]) + bf16_to_f32(h_b[c]));
            }
        }

        DeviceBuffer d_x(rows * cols * 2), d_w(cols * 2), d_b(cols * 2), d_y(rows * cols * 2);
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), rows * cols * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), cols * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.p, h_b.data(), cols * 2, cudaMemcpyHostToDevice));
        kernels::vision_layernorm(static_cast<const __nv_bfloat16*>(d_x.p),
                                  static_cast<const __nv_bfloat16*>(d_w.p),
                                  static_cast<const __nv_bfloat16*>(d_b.p),
                                  static_cast<__nv_bfloat16*>(d_y.p), rows, cols,
                                  vk::kLayerNormEps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_y(rows * cols);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.p, rows * cols * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got(rows * cols);
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(h_y[i]);
        const double err = rel_l2(got, ref);
        check(err < 1e-2, ("vision_layernorm rel_l2=" + std::to_string(err)).c_str());
    }

    // 2b. QKV bias + axial 2D RoPE + varlen bidirectional attention over 2 images (16 + 12 = 28 tokens)
    {
        const int T = 28;
        const int H = vk::kNumHeads;   // 16
        const int D = vk::kHeadDim;    // 72
        const int C = vk::kHidden;     // 1152
        const std::vector<std::int32_t> cu = {0, 16, 28};

        std::vector<std::int32_t> pos_hw(T * 2);
        for (int t = 0; t < 16; ++t) {
            pos_hw[t * 2 + 0] = t / 4;
            pos_hw[t * 2 + 1] = t % 4;
        }
        for (int t = 0; t < 12; ++t) {
            pos_hw[(16 + t) * 2 + 0] = t / 6;
            pos_hw[(16 + t) * 2 + 1] = t % 6;
        }

        std::vector<__nv_bfloat16> h_qkv(T * 3 * C), h_bias(3 * C);
        for (auto& v : h_qkv) v = __float2bfloat16_rn(0.5f * dist(rng));
        for (auto& v : h_bias) v = __float2bfloat16_rn(0.1f * dist(rng));

        // CPU FP32 oracle for qkv_bias_rope
        std::vector<float> ref_q(T * H * D), ref_k(T * H * D), ref_v(T * H * D);
        const int half_d = D / 2;   // 36
        const int quarter_d = D / 4; // 18
        for (int t = 0; t < T; ++t) {
            const float ph = float(pos_hw[t * 2 + 0]);
            const float pw = float(pos_hw[t * 2 + 1]);
            for (int h = 0; h < H; ++h) {
                for (int d = 0; d < D; ++d) {
                    const float qv = bf16_to_f32(h_qkv[t * 3 * C + 0 * C + h * D + d]) +
                                     bf16_to_f32(h_bias[0 * C + h * D + d]);
                    const float kv = bf16_to_f32(h_qkv[t * 3 * C + 1 * C + h * D + d]) +
                                     bf16_to_f32(h_bias[1 * C + h * D + d]);
                    const float vv = bf16_to_f32(h_qkv[t * 3 * C + 2 * C + h * D + d]) +
                                     bf16_to_f32(h_bias[2 * C + h * D + d]);
                    ref_q[(t * H + h) * D + d] = qv;
                    ref_k[(t * H + h) * D + d] = kv;
                    ref_v[(t * H + h) * D + d] = vv;
                }
                for (int i = 0; i < half_d; ++i) {
                    const int f = (i < quarter_d) ? i : (i - quarter_d);
                    const float inv_f = std::pow(vk::kVisionRopeTheta, -float(2 * f) / float(half_d));
                    const float angle = ((i < quarter_d) ? ph : pw) * inv_f;
                    const float c = std::cos(angle), s = std::sin(angle);
                    const std::size_t base = std::size_t(t * H + h) * D;
                    const float q0 = ref_q[base + i], q1 = ref_q[base + i + half_d];
                    ref_q[base + i] = q0 * c - q1 * s;
                    ref_q[base + i + half_d] = q0 * s + q1 * c;
                    const float k0 = ref_k[base + i], k1 = ref_k[base + i + half_d];
                    ref_k[base + i] = k0 * c - k1 * s;
                    ref_k[base + i + half_d] = k0 * s + k1 * c;
                }
            }
        }

        // CPU FP32 oracle for bidirectional varlen attention
        std::vector<float> ref_out(T * H * D, 0.0f);
        const float scale = 1.0f / std::sqrt(float(D));
        for (int s = 0; s < 2; ++s) {
            const int b0 = cu[s], b1 = cu[s + 1];
            for (int t = b0; t < b1; ++t) {
                for (int h = 0; h < H; ++h) {
                    std::vector<float> sc(b1 - b0);
                    float m = -1e30f;
                    for (int k = b0; k < b1; ++k) {
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) {
                            dot += ref_q[(t * H + h) * D + d] * ref_k[(k * H + h) * D + d];
                        }
                        sc[k - b0] = dot * scale;
                        m = std::max(m, sc[k - b0]);
                    }
                    float l = 0.0f;
                    for (float& v : sc) {
                        v = std::exp(v - m);
                        l += v;
                    }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int k = b0; k < b1; ++k) {
                            acc += (sc[k - b0] / l) * ref_v[(k * H + h) * D + d];
                        }
                        ref_out[(t * H + h) * D + d] = acc;
                    }
                }
            }
        }

        DeviceBuffer d_qkv(T * 3 * C * 2), d_bias(3 * C * 2), d_pos(T * 2 * 4), d_cu(3 * 4);
        DeviceBuffer d_q(T * C * 2), d_k(T * C * 2), d_v(T * C * 2), d_out(T * C * 2);
        CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), T * 3 * C * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias.p, h_bias.data(), 3 * C * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, pos_hw.data(), T * 2 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cu.p, cu.data(), 3 * 4, cudaMemcpyHostToDevice));

        kernels::vision_qkv_bias_rope(
            static_cast<const __nv_bfloat16*>(d_qkv.p),
            static_cast<const __nv_bfloat16*>(d_bias.p), static_cast<const std::int32_t*>(d_pos.p),
            static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p),
            static_cast<__nv_bfloat16*>(d_v.p), T, stream);
        kernels::vision_attention_varlen(
            static_cast<const __nv_bfloat16*>(d_q.p), static_cast<const __nv_bfloat16*>(d_k.p),
            static_cast<const __nv_bfloat16*>(d_v.p), static_cast<const std::int32_t*>(d_cu.p), 2,
            static_cast<__nv_bfloat16*>(d_out.p), T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_out(T * C);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.p, T * C * 2, cudaMemcpyDeviceToHost));
        std::vector<float> got(T * C);
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(h_out[i]);
        const double err = rel_l2(got, ref_out);
        check(err < 1.5e-2, ("vision_attention_varlen rel_l2=" + std::to_string(err)).c_str());
    }

    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 3. Visual embed scatter

void test_embed_scatter(cudaStream_t stream) {
    std::cout << "[test_vision] 3. embed_scatter_visual..." << std::flush;
    const int T = 8;
    const int H = dims::kHidden;
    const int S = dims::kStreams;
    std::vector<float> h_X(T * S * H, 1.25f);
    const std::vector<std::int32_t> idx = {2, 3, 6};
    std::vector<__nv_bfloat16> h_vis(idx.size() * H);
    for (std::size_t v = 0; v < idx.size(); ++v) {
        for (int d = 0; d < H; ++d) {
            h_vis[v * H + d] = __float2bfloat16_rn(float(v + 1) * 10.0f + float(d) * 0.01f);
        }
    }

    DeviceBuffer d_X(h_X.size() * sizeof(float));
    DeviceBuffer d_vis(h_vis.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_idx(idx.size() * sizeof(std::int32_t));
    CUDA_CHECK(cudaMemcpy(d_X.p, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vis.p, h_vis.data(), h_vis.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(d_idx.p, idx.data(), idx.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    kernels::embed_scatter_visual(static_cast<const __nv_bfloat16*>(d_vis.p),
                                  static_cast<const std::int32_t*>(d_idx.p),
                                  static_cast<std::int32_t>(idx.size()),
                                  static_cast<float*>(d_X.p), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got(h_X.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d_X.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int t = 0; t < T; ++t) {
        auto it = std::find(idx.begin(), idx.end(), t);
        for (int s = 0; s < S; ++s) {
            for (int d = 0; d < H; ++d) {
                const float val = got[(t * S + s) * H + d];
                if (it != idx.end()) {
                    const std::size_t v = std::size_t(it - idx.begin());
                    check(val == bf16_to_f32(h_vis[v * H + d]), "scattered visual value exact");
                } else {
                    check(val == 1.25f, "non-visual token untouched");
                }
            }
        }
    }
    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 4. QSA 3D M-RoPE & Indexer ring

void cpu_norm_mrope(const float* in, const float* w, int dim, std::int32_t pt, std::int32_t ph,
                    std::int32_t pw, float* out) {
    double sum = 0.0;
    for (int d = 0; d < dim; ++d) sum += double(in[d]) * double(in[d]);
    const float inv = 1.0f / std::sqrt(float(sum / dim) + 1e-6f);
    for (int d = 0; d < dim; ++d) {
        out[d] = bf16_to_f32(__float2bfloat16_rn(in[d] * inv * w[d]));
    }
    for (int i = 0; i < 32; ++i) {
        const int rem = i % 3;
        const std::int32_t pos = (rem == 1) ? ph : ((rem == 2 && i < 30) ? pw : pt);
        float inv_f = 0.0f;
        std::memcpy(&inv_f, &kernels::kQsaRopeInvFreqBits[i], sizeof(inv_f));
        const float angle = float(pos) * inv_f;
        const float s = std::sin(angle), c = std::cos(angle);
        const float a = out[i], b = out[i + 32];
        out[i] = bf16_to_f32(__float2bfloat16_rn(a * c - b * s));
        out[i + 32] = bf16_to_f32(__float2bfloat16_rn(a * s + b * c));
    }
}

void test_qsa_mrope(cudaStream_t stream) {
    std::cout << "[test_vision] 4. qsa_qk_norm_rope + indexer_prepare 3D M-RoPE..." << std::flush;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Batch 1 (prefill): 6 tokens at cache positions 0..5 with 3D M-RoPE coords.
    // Tokens 0..3 -> block 0 (starts at pos 0); tokens 4,5 go into raw-key & mrope ring.
    // Batch 2 (decode): 2 tokens at cache positions 6..7 with mrope_positions=nullptr, delta=-3
    // -> queries use 1D pos {3, 4}, and block 1 (positions 4..7) uses token 4's 3D M-RoPE from ring!
    const int T1 = 6, T2 = 2;
    const std::vector<std::int32_t> pos1 = {0, 1, 2, 3, 4, 5};
    const std::vector<std::int32_t> mpos1 = {
        1, 2, 3,   // tok 0 (block 0 start)
        1, 2, 4,   // tok 1
        1, 3, 3,   // tok 2
        1, 3, 4,   // tok 3
        5, 7, 9,   // tok 4 (block 1 start -> saved to mrope_ring[4]!)
        6, 6, 6,   // tok 5
    };
    const std::vector<std::int32_t> pos2 = {6, 7};
    const std::int32_t delta = -3;

    // Test qsa_qk_norm_rope on Batch 1 (3D) and Batch 2 (1D + delta)
    {
        std::vector<__nv_bfloat16> h_qkv1(T1 * 9216), h_qkv2(T2 * 9216);
        std::vector<float> h_qn(256), h_kn(256);
        for (auto& v : h_qkv1) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_qkv2) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_qn) v = 1.0f + 0.1f * dist(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * dist(rng);

        DeviceBuffer d_qkv1(T1 * 9216 * 2), d_qkv2(T2 * 9216 * 2);
        DeviceBuffer d_qn(256 * 4), d_kn(256 * 4);
        DeviceBuffer d_pos1(T1 * 4), d_mpos1(T1 * 3 * 4), d_pos2(T2 * 4), d_delta(4);
        DeviceBuffer d_q1(T1 * 16 * 256 * 2), d_k1(T1 * 2 * 256 * 2);
        DeviceBuffer d_q2(T2 * 16 * 256 * 2), d_k2(T2 * 2 * 256 * 2);

        CUDA_CHECK(cudaMemcpy(d_qkv1.p, h_qkv1.data(), T1 * 9216 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkv2.p, h_qkv2.data(), T2 * 9216 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn.p, h_qn.data(), 256 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn.p, h_kn.data(), 256 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos1.p, pos1.data(), T1 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mpos1.p, mpos1.data(), T1 * 3 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos2.p, pos2.data(), T2 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_delta.p, &delta, 4, cudaMemcpyHostToDevice));

        kernels::qsa_qk_norm_rope(
            static_cast<const __nv_bfloat16*>(d_qkv1.p), static_cast<const float*>(d_qn.p),
            static_cast<const float*>(d_kn.p), static_cast<const std::int32_t*>(d_pos1.p), T1,
            static_cast<__nv_bfloat16*>(d_q1.p), static_cast<__nv_bfloat16*>(d_k1.p), stream, 1,
            static_cast<const std::int32_t*>(d_mpos1.p), nullptr);
        kernels::qsa_qk_norm_rope(
            static_cast<const __nv_bfloat16*>(d_qkv2.p), static_cast<const float*>(d_qn.p),
            static_cast<const float*>(d_kn.p), static_cast<const std::int32_t*>(d_pos2.p), T2,
            static_cast<__nv_bfloat16*>(d_q2.p), static_cast<__nv_bfloat16*>(d_k2.p), stream, 1,
            nullptr, static_cast<const std::int32_t*>(d_delta.p));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_q1(T1 * 16 * 256), got_q2(T2 * 16 * 256);
        CUDA_CHECK(cudaMemcpy(got_q1.data(), d_q1.p, got_q1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_q2.data(), d_q2.p, got_q2.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> ref1(T1 * 16 * 256), g1(T1 * 16 * 256);
        for (int t = 0; t < T1; ++t) {
            for (int h = 0; h < 16; ++h) {
                float in[256];
                for (int d = 0; d < 256; ++d) in[d] = bf16_to_f32(h_qkv1[t * 9216 + h * 512 + d]);
                cpu_norm_mrope(in, h_qn.data(), 256, mpos1[t * 3 + 0], mpos1[t * 3 + 1],
                               mpos1[t * 3 + 2], ref1.data() + (t * 16 + h) * 256);
            }
        }
        for (std::size_t i = 0; i < g1.size(); ++i) g1[i] = bf16_to_f32(got_q1[i]);
        const double e1 = rel_l2(g1, ref1);
        check(e1 < 1e-2, ("qsa 3D M-RoPE rel_l2=" + std::to_string(e1)).c_str());

        std::vector<float> ref2(T2 * 16 * 256), g2(T2 * 16 * 256);
        for (int t = 0; t < T2; ++t) {
            const std::int32_t rp = pos2[t] + delta;
            for (int h = 0; h < 16; ++h) {
                float in[256];
                for (int d = 0; d < 256; ++d) in[d] = bf16_to_f32(h_qkv2[t * 9216 + h * 512 + d]);
                cpu_norm_mrope(in, h_qn.data(), 256, rp, rp, rp, ref2.data() + (t * 16 + h) * 256);
            }
        }
        for (std::size_t i = 0; i < g2.size(); ++i) g2[i] = bf16_to_f32(got_q2[i]);
        const double e2 = rel_l2(g2, ref2);
        check(e2 < 1e-2, ("qsa delta M-RoPE rel_l2=" + std::to_string(e2)).c_str());
    }

    // Test indexer_prepare across Batch 1 -> Batch 2 (verifies mrope_ring carries block 1's 3D start!)
    {
        std::vector<__nv_bfloat16> h_idx1(T1 * 640), h_idx2(T2 * 640);
        std::vector<float> h_qn(128), h_kn(128);
        for (auto& v : h_idx1) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_idx2) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_qn) v = 1.0f + 0.1f * dist(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * dist(rng);

        DeviceBuffer d_idx1(T1 * 640 * 2), d_idx2(T2 * 640 * 2);
        DeviceBuffer d_qn(128 * 4), d_kn(128 * 4);
        DeviceBuffer d_pos1(T1 * 4), d_mpos1(T1 * 3 * 4), d_pos2(T2 * 4), d_delta(4);
        DeviceBuffer d_ring(16 * 128 * 2), d_bkeys(4 * 128 * 2), d_mring(16 * 3 * 4);
        DeviceBuffer d_qidx1(T1 * 4 * 128 * 2), d_qidx2(T2 * 4 * 128 * 2);
        d_ring.fill(0);
        d_bkeys.fill(0);
        d_mring.fill(0);

        CUDA_CHECK(cudaMemcpy(d_idx1.p, h_idx1.data(), T1 * 640 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_idx2.p, h_idx2.data(), T2 * 640 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn.p, h_qn.data(), 128 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn.p, h_kn.data(), 128 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos1.p, pos1.data(), T1 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mpos1.p, mpos1.data(), T1 * 3 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos2.p, pos2.data(), T2 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_delta.p, &delta, 4, cudaMemcpyHostToDevice));

        kernels::indexer_prepare(
            static_cast<const __nv_bfloat16*>(d_idx1.p), static_cast<const std::int32_t*>(d_pos1.p),
            T1, static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
            static_cast<__nv_bfloat16*>(d_ring.p), static_cast<__nv_bfloat16*>(d_bkeys.p),
            static_cast<__nv_bfloat16*>(d_qidx1.p), stream, kernels::PageTableView{},
            static_cast<const std::int32_t*>(d_mpos1.p), nullptr,
            static_cast<std::int32_t*>(d_mring.p));
        kernels::indexer_prepare(
            static_cast<const __nv_bfloat16*>(d_idx2.p), static_cast<const std::int32_t*>(d_pos2.p),
            T2, static_cast<const float*>(d_qn.p), static_cast<const float*>(d_kn.p),
            static_cast<__nv_bfloat16*>(d_ring.p), static_cast<__nv_bfloat16*>(d_bkeys.p),
            static_cast<__nv_bfloat16*>(d_qidx2.p), stream, kernels::PageTableView{}, nullptr,
            static_cast<const std::int32_t*>(d_delta.p), static_cast<std::int32_t*>(d_mring.p));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_bk(2 * 128);
        CUDA_CHECK(cudaMemcpy(got_bk.data(), d_bkeys.p, got_bk.size() * 2, cudaMemcpyDeviceToHost));

        // Oracle for block 1 (mean of raw keys at pos 4, 5 from batch 1 + pos 6, 7 from batch 2,
        // rotated with token 4's 3D M-RoPE (5, 7, 9)!)
        float mean1[128] = {};
        for (int d = 0; d < 128; ++d) {
            const float s = bf16_to_f32(h_idx1[4 * 640 + 512 + d]) +
                            bf16_to_f32(h_idx1[5 * 640 + 512 + d]) +
                            bf16_to_f32(h_idx2[0 * 640 + 512 + d]) +
                            bf16_to_f32(h_idx2[1 * 640 + 512 + d]);
            mean1[d] = bf16_to_f32(__float2bfloat16_rn(s * 0.25f));
        }
        std::vector<float> ref_bk1(128), got_bk1(128);
        cpu_norm_mrope(mean1, h_kn.data(), 128, 5, 7, 9, ref_bk1.data());
        for (int d = 0; d < 128; ++d) got_bk1[d] = bf16_to_f32(got_bk[128 + d]);
        const double e_bk1 = rel_l2(got_bk1, ref_bk1);
        check(e_bk1 < 1e-2, ("indexer block 1 mrope_ring rel_l2=" + std::to_string(e_bk1)).c_str());
    }

    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 5. OpenAI image_url parsing

void test_openai_image_url() {
    std::cout << "[test_vision] 5. OpenAI image_url parse & translate..." << std::flush;
    const serve::RequestJson body = serve::RequestJson::parse(R"({
        "model": "qwen4-35b-a3b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Before "},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
                    {"type": "text", "text": " After"}
                ]
            }
        ]
    })");
    const auto req = serve::parse_chat_completion_request(body, serve::RequestLimits{});
    const auto sem = serve::resolve_prompt_semantics(req.generation, serve::ServeOptions{});
    const auto prompt = serve::to_prompt_input(req.generation, sem);
    check(prompt.messages.size() == 1, "one user message");
    check(prompt.messages[0].parts.size() == 3, "3 interleaved parts preserved");
    check(prompt.messages[0].parts[0].kind == ChatContentPart::Kind::Text &&
              prompt.messages[0].parts[0].text == "Before ",
          "part 0 text");
    check(prompt.messages[0].parts[1].kind == ChatContentPart::Kind::Image &&
              prompt.messages[0].parts[1].image_url == "data:image/png;base64,AAAA",
          "part 1 image_url");
    check(prompt.messages[0].parts[2].kind == ChatContentPart::Kind::Text &&
              prompt.messages[0].parts[2].text == " After",
          "part 2 text");

    // 5b. OpenAI video_url + video (frame array + fps) parsing & translation
    {
        const serve::RequestJson vbody = serve::RequestJson::parse(R"({
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": "file:///tmp/sample.mp4", "fps": 4.0}},
                        {"type": "video", "video": ["data:image/png;base64,AA==", "data:image/png;base64,BB=="], "fps": 2.5},
                        {"type": "text", "text": "Describe what changed."}
                    ]
                }
            ]
        })");
        const auto vreq = serve::parse_chat_completion_request(vbody, serve::RequestLimits{});
        const auto vsem = serve::resolve_prompt_semantics(vreq.generation, serve::ServeOptions{});
        const auto vprompt = serve::to_prompt_input(vreq.generation, vsem);
        check(vprompt.messages.size() == 1 && vprompt.messages[0].parts.size() == 3,
              "3 video+text parts preserved");
        const auto& p0 = vprompt.messages[0].parts[0];
        const auto& p1 = vprompt.messages[0].parts[1];
        const auto& p2 = vprompt.messages[0].parts[2];
        check(p0.kind == ChatContentPart::Kind::Video &&
                  p0.video_url == "file:///tmp/sample.mp4" && p0.video_fps == 4.0,
              "part 0 video_url + fps");
        check(p1.kind == ChatContentPart::Kind::Video && p1.video_frames.size() == 2 &&
                  p1.video_fps == 2.5,
              "part 1 video frame array + fps");
        check(p2.kind == ChatContentPart::Kind::Text && p2.text == "Describe what changed.",
              "part 2 text");
    }

    // Audio still rejected cleanly
    bool rejected = false;
    try {
        const auto bad = serve::RequestJson::parse(R"({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "x"}}]}]
        })");
        (void)serve::parse_chat_completion_request(bad, serve::RequestLimits{});
    } catch (const serve::ApiException& e) {
        rejected = (e.error().code == "modality_not_supported");
    }
    check(rejected, "input_audio rejected with modality_not_supported");

    // Video on system message rejected cleanly
    bool sys_rejected = false;
    try {
        const auto bad = serve::RequestJson::parse(R"({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "system", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]
        })");
        (void)serve::parse_chat_completion_request(bad, serve::RequestLimits{});
    } catch (const serve::ApiException&) {
        sys_rejected = true;
    }
    check(sys_rejected, "video_url on system message rejected");
    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 6. Video sampling & patchify

void test_video_sampling_and_patchify() {
    std::cout << "[test_vision] 6. video frame sampling, timestamps & multi-frame patchify..."
              << std::flush;

    // 6a. Exact Qwen3-VL / Qwen4 linspace sampling: 30 frames @ 10 fps (3.0 s) at target 2.0 fps
    // -> nframes = round(3.0 * 2.0) = 6 (even) -> indices floor(29 * i / 5) = {0, 5, 11, 17, 23, 29}.
    const auto idx = io::sample_video_frame_indices(30, 10.0, 2.0, 4, 64);
    const std::vector<std::int32_t> expected_idx = {0, 5, 11, 17, 23, 29};
    check(idx == expected_idx, "linspace 30 frames @ 10fps -> 6 indices");

    // Pair midpoints: (0+5)/20=0.25, (11+17)/20=1.40, (23+29)/20=2.60
    const auto ts = io::compute_video_pair_timestamps(idx, 10.0);
    check(ts.size() == 3, "3 temporal pairs");
    check(std::fabs(ts[0] - 0.25) < 1e-9 && std::fabs(ts[1] - 1.40) < 1e-9 &&
              std::fabs(ts[2] - 2.60) < 1e-9,
          "midpoint timestamps exact");

    // 6b. Multi-frame RGB8 video patchify oracle:
    //   - Direct pack_rgb8_frames on 5 frames (odd -> padded to 6 -> grid_t = 3, frame 4 repeated)
    //   - preprocess_video_rgb8_frames on 6 frames -> grid_t = 3 + 1-bit content_hash sensitivity
    const std::array<std::array<std::uint8_t, 3>, 5> colors = {{
        {255, 0, 0},     // frame 0: red
        {0, 255, 0},     // frame 1: green
        {0, 0, 255},     // frame 2: blue
        {255, 255, 0},   // frame 3: yellow
        {128, 64, 192},  // frame 4: purple (repeated as frame 5 when odd!)
    }};
    std::vector<io::RgbFrame> frames(5);
    for (std::size_t f = 0; f < 5; ++f) {
        frames[f].width  = 64;
        frames[f].height = 64;
        frames[f].rgb.resize(64u * 64u * 3u);
        for (std::size_t p = 0; p < 64u * 64u; ++p) {
            frames[f].rgb[p * 3 + 0] = colors[f][0];
            frames[f].rgb[p * 3 + 1] = colors[f][1];
            frames[f].rgb[p * 3 + 2] = colors[f][2];
        }
    }
    io::ImagePreprocessOptions iopt;
    iopt.min_pixels = 4096;
    iopt.max_pixels = 4096;
    const std::vector<std::int32_t> idx5 = {0, 1, 2, 3, 4};
    const auto ts5 = io::compute_video_pair_timestamps(idx5, 2.0);
    const io::PreprocessedImage vid = io::pack_rgb8_frames(frames, iopt, /*is_video=*/true, ts5);
    check(vid.is_video, "vid.is_video");
    check(vid.grid_t == 3 && vid.grid_h == 4 && vid.grid_w == 4, "5-frame padded 64x64 grid is (3,4,4)");
    check(vid.num_patches() == 48 && vid.num_merged_tokens() == 12 &&
              vid.tokens_per_temporal_pair() == 4,
          "video patch & merged token counts");
    check(vid.frame_timestamps.size() == 3, "3 video timestamps");
    check(std::fabs(vid.frame_timestamps[0] - 0.25) < 1e-9 &&
              std::fabs(vid.frame_timestamps[1] - 1.25) < 1e-9 &&
              std::fabs(vid.frame_timestamps[2] - 2.00) < 1e-9,
          "5-frame padded timestamps at 2.0 fps");

    // Verify exact BF16 values for all 3 temporal pairs (tg=0: frames 0,1; tg=1: 2,3; tg=2: 4,4)
    for (int tg = 0; tg < 3; ++tg) {
        const std::size_t f0 = std::min<std::size_t>(std::size_t(tg * 2), 4u);
        const std::size_t f1 = std::min<std::size_t>(std::size_t(tg * 2 + 1), 4u);
        const std::uint16_t* patch =
            vid.patches_bf16.data() + static_cast<std::size_t>(tg * 16) * 1536u;
        for (int c = 0; c < 3; ++c) {
            const std::uint16_t exp0 = f32_to_bf16_u16((float(colors[f0][c]) / 255.0f - 0.5f) / 0.5f);
            const std::uint16_t exp1 = f32_to_bf16_u16((float(colors[f1][c]) / 255.0f - 0.5f) / 0.5f);
            check(patch[(c * 2 + 0) * 256 + 0] == exp0, "video patch dt=0 exact BF16");
            check(patch[(c * 2 + 1) * 256 + 0] == exp1, "video patch dt=1 exact BF16");
        }
    }

    // 6-frame video via preprocess_video_rgb8_frames -> grid_t=3 & 1-bit content_hash sensitivity
    frames.push_back(frames.back());
    io::VideoPreprocessOptions vopt;
    vopt.frame_min_pixels = 4096;
    vopt.frame_max_pixels = 4096;
    vopt.min_frames       = 4;
    vopt.max_frames       = 16;
    const io::PreprocessedImage vid6a = io::preprocess_video_rgb8_frames(frames, vopt, 2.0);
    check(vid6a.is_video && vid6a.grid_t == 3 && vid6a.grid_h == 4 && vid6a.grid_w == 4,
          "6-frame preprocess_video_rgb8_frames grid is (3,4,4)");
    frames[2].rgb[0] ^= 1u;
    const io::PreprocessedImage vid6b = io::preprocess_video_rgb8_frames(frames, vopt, 2.0);
    check(vid6a.content_hash != vid6b.content_hash, "video content_hash detects 1-bit change");

    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 7. Container (.mp4) + frame URLs

std::string make_ppm_data_uri(std::uint8_t r, std::uint8_t g, std::uint8_t b, int w, int h) {
    // Uncompressed binary P6 PPM (natively decoded in-process by stb_image, zero ffmpeg needed!)
    const std::string header = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<std::uint8_t> raw(header.begin(), header.end());
    raw.reserve(raw.size() + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3u);
    for (int i = 0; i < w * h; ++i) {
        raw.push_back(r);
        raw.push_back(g);
        raw.push_back(b);
    }
    static constexpr char kB64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    b64.reserve(((raw.size() + 2) / 3) * 4);
    for (std::size_t i = 0; i < raw.size(); i += 3) {
        const std::uint32_t v0 = raw[i];
        const std::uint32_t v1 = (i + 1 < raw.size()) ? raw[i + 1] : 0u;
        const std::uint32_t v2 = (i + 2 < raw.size()) ? raw[i + 2] : 0u;
        const std::uint32_t tri = (v0 << 16) | (v1 << 8) | v2;
        b64.push_back(kB64[(tri >> 18) & 63]);
        b64.push_back(kB64[(tri >> 12) & 63]);
        b64.push_back((i + 1 < raw.size()) ? kB64[(tri >> 6) & 63] : '=');
        b64.push_back((i + 2 < raw.size()) ? kB64[tri & 63] : '=');
    }
    return "data:image/x-portable-pixmap;base64," + b64;
}

void test_video_container_and_frame_urls() {
    std::cout << "[test_vision] 7. video frame-array URLs, .mp4 container & remote URL guard..."
              << std::flush;

    // 7a. Remote http(s):// URLs must be rejected (no unguarded remote fetching)
    bool remote_rejected = false;
    try {
        (void)io::load_and_preprocess_video("https://example.com/clip.mp4");
    } catch (const std::exception& e) {
        remote_rejected = std::string(e.what()).find("not fetched") != std::string::npos ||
                          std::string(e.what()).find("HTTP(S)") != std::string::npos;
    }
    check(remote_rejected, "remote https:// video URL rejected cleanly");

    // 7b. In-process frame-array decoding (zero ffmpeg dependency) via data: URIs
    {
        const std::vector<std::string> urls = {
            make_ppm_data_uri(240, 16, 16, 64, 64),
            make_ppm_data_uri(16, 240, 16, 64, 64),
            make_ppm_data_uri(16, 16, 240, 64, 64),
            make_ppm_data_uri(240, 240, 16, 64, 64),
        };
        io::VideoPreprocessOptions vopt;
        vopt.frame_min_pixels = 4096;
        vopt.frame_max_pixels = 4096;
        vopt.min_frames       = 4;
        vopt.max_frames       = 16;
        const io::PreprocessedImage vid = io::preprocess_video_frame_urls(urls, vopt, 2.0);
        check(vid.is_video && vid.grid_t == 2 && vid.grid_h == 4 && vid.grid_w == 4,
              "frame-array 4x(64x64) -> grid (2,4,4)");
        check(vid.frame_timestamps.size() == 2 &&
                  std::fabs(vid.frame_timestamps[0] - 0.25) < 1e-9 &&
                  std::fabs(vid.frame_timestamps[1] - 1.25) < 1e-9,
              "frame-array timestamps");
    }

    // 7c. Programmatic synthetic .mp4 container in /tmp (cleaned up unconditionally)
    if (::access("/usr/bin/ffmpeg", X_OK) == 0 && ::access("/usr/bin/ffprobe", X_OK) == 0) {
        char tmpl[] = "/tmp/qwengine-test-vid-XXXXXX";
        const int fd = ::mkstemp(tmpl);
        check(fd >= 0, "mkstemp for synthetic mp4");
        ::close(fd);
        const std::string mp4_path = std::string(tmpl) + ".mp4";
        ::unlink(tmpl);
        struct UnlinkGuard {
            std::string p;
            ~UnlinkGuard() {
                if (!p.empty()) ::unlink(p.c_str());
            }
        } guard{mp4_path};

        // Generate 2-second 10fps 64x64 synthetic clip (1s solid red -> 1s solid blue) via fork+execvp
        const pid_t pid = ::fork();
        check(pid >= 0, "fork for synthetic ffmpeg clip");
        if (pid == 0) {
            const char* const argv[] = {
                "ffmpeg", "-y", "-nostdin", "-v", "error",
                "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1:r=10",
                "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1:r=10",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "0",
                mp4_path.c_str(), nullptr};
            ::execvp(argv[0], const_cast<char* const*>(argv));
            ::_exit(127);
        }
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "ffmpeg synthesized test mp4");

        io::VideoPreprocessOptions vopt;
        vopt.target_fps       = 2.0;
        vopt.min_frames       = 4;
        vopt.max_frames       = 16;
        vopt.frame_min_pixels = 4096;
        vopt.frame_max_pixels = 4096;
        const io::PreprocessedImage vid = io::load_and_preprocess_video(mp4_path, vopt);
        check(vid.is_video && vid.grid_t == 2 && vid.grid_h == 4 && vid.grid_w == 4,
              "mp4 2s@10fps -> 4 frames -> grid (2,4,4)");
        check(vid.frame_timestamps.size() == 2, "mp4 has 2 pair timestamps");
        check(vid.frame_timestamps[0] < vid.frame_timestamps[1], "mp4 timestamps strictly increase");

        // Pair 0 is red-dominant (R > 0.5, B < -0.5); pair 1 is blue-dominant (B > 0.5, R < -0.5)
        auto bf16_val = [](std::uint16_t u) {
            __nv_bfloat16 b;
            std::memcpy(&b, &u, sizeof(b));
            return static_cast<float>(b);
        };
        const std::uint16_t* pair0 = vid.patches_bf16.data();
        const std::uint16_t* pair1 = vid.patches_bf16.data() + 16u * 1536u;
        check(bf16_val(pair0[(0 * 2 + 0) * 256]) > 0.5f &&
                  bf16_val(pair0[(2 * 2 + 0) * 256]) < -0.5f,
              "mp4 pair 0 decoded red frame");
        check(bf16_val(pair1[(2 * 2 + 1) * 256]) > 0.5f &&
                  bf16_val(pair1[(0 * 2 + 1) * 256]) < -0.5f,
              "mp4 pair 1 decoded blue frame");
    }

    std::cout << " PASS\n";
}

// ------------------------------------------------------------------ 8. Temporal M-RoPE + CLI + salt

void test_video_temporal_mrope_and_cli(cudaStream_t stream) {
    std::cout << "[test_vision] 8. temporal 3D M-RoPE (grid_t=3), chat template, CLI & page salt..."
              << std::flush;

    // 8a. Chat template renders {"type":"video"} for ChatContentPart::Kind::Video
    {
        auto tpl = text::CompiledChatTemplate::resolve(
            "{% for m in messages %}{% for p in m.content %}[{{ p.type }}]{% endfor %}{% endfor %}");
        ChatMessage msg;
        msg.role = ChatRole::User;
        msg.parts.push_back({.kind = ChatContentPart::Kind::Video, .video_url = "clip.mp4"});
        msg.parts.push_back({.kind = ChatContentPart::Kind::Text, .text = "What happens?"});
        const auto rendered = tpl.render({msg});
        check(rendered.text == "[video][text]", "chat template emits video part type");
    }

    // 8b. Video CLI flags in serve::parse_engine_flag / validate_engine_options
    {
        EngineOptions opts;
        const char* argv[] = {
            "--model-dir", "/tmp/fake",
            "--vision-min-pixels", "32768",
            "--vision-max-pixels", "524288",
            "--vision-video-min-pixels", "16384",
            "--vision-video-max-pixels", "131072",
            "--vision-video-fps", "3.5",
            "--vision-max-frames", "32",
            "--vision-max-media-bytes", "33554432",
        };
        int i = 0;
        while (i < 16) {
            std::string_view arg = argv[i++];
            auto val = [&](const char*) { return argv[i++]; };
            check(serve::parse_engine_flag(arg, val, opts), "parse video engine flag");
        }
        serve::validate_engine_options(opts);
        check(opts.vision_media.min_pixels == 32768 && opts.vision_media.max_pixels == 524288 &&
                  opts.vision_media.video_min_pixels == 16384 &&
                  opts.vision_media.video_max_pixels == 131072 &&
                  std::fabs(opts.vision_media.video_fps - 3.5) < 1e-5 &&
                  opts.vision_media.max_frames == 32 &&
                  opts.vision_media.max_media_bytes == 33554432ULL,
              "parsed VisionMediaOptions exact");
    }

    // 8c. Decode page salt sensitivity to mrope_pos_delta
    check(text::compute_decode_page_salt(3, 0, 64) == 0ULL, "zero delta => zero decode salt");
    const std::uint64_t s1 = text::compute_decode_page_salt(3, -12, 64);
    const std::uint64_t s2 = text::compute_decode_page_salt(3, -13, 64);
    check(s1 != 0ULL && s2 != 0ULL && s1 != s2, "distinct mrope deltas produce distinct decode salts");

    // 8d. Temporal axis of [11, 11, 10] 3D M-RoPE on a 3-temporal-pair video (same spatial (h,w),
    // strictly increasing temporal coord t in {10, 20, 30}) verified against CPU FP32 oracle.
    {
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        const int T = 12;  // 3 temporal pairs x 2x2 merged grid
        std::vector<std::int32_t> pos(T), mpos(T * 3);
        const int t_coords[3] = {10, 20, 30};
        for (int f = 0; f < 3; ++f) {
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 2; ++c) {
                    const int idx = f * 4 + r * 2 + c;
                    pos[idx]          = idx;
                    mpos[idx * 3 + 0] = t_coords[f];
                    mpos[idx * 3 + 1] = t_coords[f] + r;
                    mpos[idx * 3 + 2] = t_coords[f] + c;
                }
            }
        }
        std::vector<__nv_bfloat16> h_qkv(T * 9216);
        std::vector<float> h_qn(256), h_kn(256);
        for (auto& v : h_qkv) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : h_qn) v = 1.0f + 0.1f * dist(rng);
        for (auto& v : h_kn) v = 1.0f + 0.1f * dist(rng);

        DeviceBuffer d_qkv(T * 9216 * 2), d_qn(256 * 4), d_kn(256 * 4);
        DeviceBuffer d_pos(T * 4), d_mpos(T * 3 * 4);
        DeviceBuffer d_q(T * 16 * 256 * 2), d_k(T * 2 * 256 * 2);
        CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), T * 9216 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn.p, h_qn.data(), 256 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn.p, h_kn.data(), 256 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos.p, pos.data(), T * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mpos.p, mpos.data(), T * 3 * 4, cudaMemcpyHostToDevice));

        kernels::qsa_qk_norm_rope(
            static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_qn.p),
            static_cast<const float*>(d_kn.p), static_cast<const std::int32_t*>(d_pos.p), T,
            static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p), stream, 1,
            static_cast<const std::int32_t*>(d_mpos.p), nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_q(T * 16 * 256);
        CUDA_CHECK(cudaMemcpy(got_q.data(), d_q.p, got_q.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ref(T * 16 * 256), got(T * 16 * 256);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 16; ++h) {
                float in[256];
                for (int d = 0; d < 256; ++d) in[d] = bf16_to_f32(h_qkv[t * 9216 + h * 512 + d]);
                cpu_norm_mrope(in, h_qn.data(), 256, mpos[t * 3 + 0], mpos[t * 3 + 1],
                               mpos[t * 3 + 2], ref.data() + (t * 16 + h) * 256);
            }
        }
        for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got_q[i]);
        const double err = rel_l2(got, ref);
        check(err < 1e-2, ("video temporal 3D M-RoPE rel_l2=" + std::to_string(err)).c_str());
    }

    std::cout << " PASS\n";
}

}  // namespace

int main() {
    try {
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        test_image_preprocess();
        test_vision_kernels(stream);
        test_embed_scatter(stream);
        test_qsa_mrope(stream);
        test_openai_image_url();
        test_video_sampling_and_patchify();
        test_video_container_and_frame_urls();
        test_video_temporal_mrope_and_cli(stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        std::cout << "[test_vision] ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[test_vision] ERROR: " << e.what() << "\n";
        return 1;
    }
}
