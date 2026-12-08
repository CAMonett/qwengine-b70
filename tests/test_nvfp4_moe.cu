// GPU kernel tests for NVFP4 MoE (decode/verify + prefill + separate gate/up factors) and
// startup FP8-row / NVFP4 expert quantization against FP64 CPU reference oracles.
#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

constexpr int kH    = dims::kHidden;       // 2048
constexpr int kI    = dims::kExpertInter;  // 512
constexpr int kE    = dims::kExperts;      // 256
constexpr int kTopK = dims::kTopK;         // 8
constexpr int kRld  = dims::kRouterRows;   // 257

double e2m1_decode(uint8_t nibble) {
    static constexpr double kLut[16] = {
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[nibble & 0xF];
}

double e4m3_decode(uint8_t byte) {
    __nv_fp8_e4m3 v;
    v.__x = byte;
    return double(float(v));
}

double bf16_to_f64(__nv_bfloat16 x) { return double(__bfloat162float(x)); }

double silu(double x) { return x / (1.0 + std::exp(-x)); }

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_nvfp4_moe_decode_and_prefill() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Keep E4M3 scales well-behaved positive finite values (exponent 4..9, mantissa 0..7).
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // Populate a subset of experts densely (all 256 allocated, router picks among 0..31 so CPU
    // oracle only needs to inspect active experts, keeping the test sub-second).
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0);
    std::vector<uint8_t> h_w13_s(w13_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    std::vector<uint8_t> h_w2(w2_bytes, 0);
    std::vector<uint8_t> h_w2_s(w2_scale_bytes, 0);

    constexpr int kActiveExperts = 24;
    for (int e = 0; e < kActiveExperts; ++e) {
        // Deliberately distinct gate vs up weight_scale_2 to verify row-parity factor selection!
        h_gfac[e] = 0.015f + 0.002f * float(e % 7);
        h_ufac[e] = 0.031f + 0.003f * float((e + 3) % 5);
        h_dfac[e] = 0.020f + 0.001f * float(e % 9);

        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 2); ++i) {
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(2 * kI) * (kH / 16); ++i) {
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 2); ++i) {
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        }
        for (std::size_t i = 0; i < std::size_t(kH) * (kI / 16); ++i) {
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        }
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 35;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_inj(kMaxT * 4 * sizeof(float));
    DeviceBuffer d_X_dec(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_X_pre(kMaxT * 4 * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    auto run_case = [&](int T, bool check_decode) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        std::vector<float> h_inj(std::size_t(T) * 4);
        std::vector<float> h_X0(std::size_t(T) * 4 * kH);

        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) {
                h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            }
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;
        for (auto& v : h_inj) v = 0.5f + 0.5f * fdist(rng);
        for (auto& v : h_X0) v = fdist(rng) * 0.2f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_X_pre.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p),
                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_pre.p), pre_ws, nullptr);

        std::vector<float> h_X_pre(h_X0.size());
        CUDA_CHECK(cudaMemcpy(h_X_pre.data(), d_X_pre.p, h_X_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_X_dec;
        if (check_decode) {
            CUDA_CHECK(cudaMemcpy(d_X_dec.p, h_X0.data(), h_X0.size() * sizeof(float), cudaMemcpyHostToDevice));
            moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false, nullptr);
            moe_down_combine_decode(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<const float*>(d_inj.p), static_cast<float*>(d_X_dec.p),
                                    false, nullptr);
            h_X_dec.resize(h_X0.size());
            CUDA_CHECK(cudaMemcpy(h_X_dec.data(), d_X_dec.p, h_X_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU FP64 oracle for tokens 0, lo/hi boundary (7, 8), and T-1.
        std::vector<int> check_tokens = {0};
        if (T > 8) {
            check_tokens.push_back(7);
            check_tokens.push_back(8);
        }
        if (T > 1 && T - 1 != 8) check_tokens.push_back(T - 1);
        double max_rel_pre = 0.0, max_rel_dec = 0.0, max_rel_diff = 0.0;
        for (int t : check_tokens) {
            const float* rrow = h_router.data() + std::size_t(t) * kRld;
            float rmax = rrow[0];
            for (int e = 1; e < kE; ++e) rmax = std::max(rmax, rrow[e]);
            std::vector<double> probs(kE);
            double sum_exp = 0.0;
            for (int e = 0; e < kE; ++e) {
                probs[e] = std::exp(double(rrow[e] - rmax));
                sum_exp += probs[e];
            }
            for (int e = 0; e < kE; ++e) probs[e] /= sum_exp;
            std::vector<int> order(kE);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + kTopK, order.end(), [&](int a, int b) {
                if (rrow[a] != rrow[b]) return rrow[a] > rrow[b];
                return a < b;
            });
            double wsum = 0.0;
            for (int k = 0; k < kTopK; ++k) wsum += probs[order[k]];

            std::vector<double> y_acc(kH, 0.0);
            for (int h = 0; h < kH; ++h) y_acc[h] = double(h_yshared[std::size_t(t) * kH + h]);

            for (int k = 0; k < kTopK; ++k) {
                const int e = order[k];
                const double wk = probs[e] / wsum;
                const uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI) * (kH / 2);
                const uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI) * (kH / 16);
                std::vector<double> act(kI);
                for (int i = 0; i < kI; ++i) {
                    double acc_g = 0.0, acc_u = 0.0;
                    const uint8_t* rg = w13_e + std::size_t(2 * i) * (kH / 2);
                    const uint8_t* sg = s13_e + std::size_t(2 * i) * (kH / 16);
                    const uint8_t* ru = w13_e + std::size_t(2 * i + 1) * (kH / 2);
                    const uint8_t* su = s13_e + std::size_t(2 * i + 1) * (kH / 16);
                    for (int blk = 0; blk < kH / 16; ++blk) {
                        const double sc_g = e4m3_decode(sg[blk]) * double(h_gfac[e]);
                        const double sc_u = e4m3_decode(su[blk]) * double(h_ufac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t bg = rg[blk * 8 + j];
                            const uint8_t bu = ru[blk * 8 + j];
                            const double x0 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j]);
                            const double x1 = bf16_to_f64(h_x[std::size_t(t) * kH + blk * 16 + 2 * j + 1]);
                            acc_g += (e2m1_decode(bg & 0xF) * x0 + e2m1_decode(bg >> 4) * x1) * sc_g;
                            acc_u += (e2m1_decode(bu & 0xF) * x0 + e2m1_decode(bu >> 4) * x1) * sc_u;
                        }
                    }
                    // Act is rounded to BF16 between up and down projections.
                    act[i] = bf16_to_f64(__float2bfloat16(float(silu(acc_g) * acc_u)));
                }
                const uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI / 2);
                const uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI / 16);
                for (int h = 0; h < kH; ++h) {
                    double acc = 0.0;
                    const uint8_t* r2 = w2_e + std::size_t(h) * (kI / 2);
                    const uint8_t* s2 = s2_e + std::size_t(h) * (kI / 16);
                    for (int blk = 0; blk < kI / 16; ++blk) {
                        const double sc = e4m3_decode(s2[blk]) * double(h_dfac[e]);
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t b = r2[blk * 8 + j];
                            acc += (e2m1_decode(b & 0xF) * act[blk * 16 + 2 * j] +
                                    e2m1_decode(b >> 4) * act[blk * 16 + 2 * j + 1]) * sc;
                        }
                    }
                    y_acc[h] += wk * acc;
                }
            }

            double err_pre_sq = 0.0, err_dec_sq = 0.0, diff_sq = 0.0, ref_sq = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double inj_s = double(h_inj[std::size_t(t) * 4 + s]);
                for (int h = 0; h < kH; ++h) {
                    const std::size_t idx = (std::size_t(t) * 4 + s) * kH + h;
                    const double ref = double(h_X0[idx]) + inj_s * y_acc[h];
                    const double vp  = double(h_X_pre[idx]);
                    err_pre_sq += (vp - ref) * (vp - ref);
                    ref_sq     += ref * ref;
                    if (check_decode) {
                        const double vd = double(h_X_dec[idx]);
                        err_dec_sq += (vd - ref) * (vd - ref);
                        diff_sq    += (vd - vp) * (vd - vp);
                    }
                }
            }
            max_rel_pre = std::max(max_rel_pre, std::sqrt(err_pre_sq / ref_sq));
            if (check_decode) {
                max_rel_dec  = std::max(max_rel_dec, std::sqrt(err_dec_sq / ref_sq));
                max_rel_diff = std::max(max_rel_diff, std::sqrt(diff_sq / ref_sq));
            }
        }
        std::cout << "  MoE T=" << T << " prefill_rel_rmse=" << max_rel_pre;
        if (check_decode) {
            std::cout << " decode_rel_rmse=" << max_rel_dec << " dec_vs_pre=" << max_rel_diff;
        }
        std::cout << "\n";
        require(max_rel_pre < 1.5e-2, "NVFP4 MoE prefill relative RMSE too large");
        if (check_decode) {
            require(max_rel_dec < 5e-3, "NVFP4 MoE decode relative RMSE too large");
            require(max_rel_diff < 1.5e-2, "NVFP4 MoE decode vs prefill mismatch");
        }
    };

    run_case(1, true);
    run_case(4, true);
    run_case(8, true);
    run_case(9, true);
    run_case(12, true);
    run_case(15, true);
    run_case(16, true);
    run_case(35, false);
}

void test_quantizers() {
    std::mt19937 rng(123);
    std::normal_distribution<float> ndist(0.0f, 0.03f);

    // 1. FP8 row quantizer round-trip.
    constexpr int N = 256, K = 2048;
    std::vector<__nv_bfloat16> h_src(N * K);
    for (auto& v : h_src) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_src(h_src.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_codes(N * K);
    DeviceBuffer d_scales(N * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_src.p, h_src.data(), d_src.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_fp8_row(static_cast<const __nv_bfloat16*>(d_src.p), N, K,
                             static_cast<uint8_t*>(d_codes.p),
                             static_cast<__nv_bfloat16*>(d_scales.p), nullptr);
    std::vector<uint8_t> h_codes(N * K);
    std::vector<__nv_bfloat16> h_scales(N);
    CUDA_CHECK(cudaMemcpy(h_codes.data(), d_codes.p, h_codes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales.p, N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    double err_sq = 0.0, ref_sq = 0.0;
    for (int n = 0; n < N; ++n) {
        const double sc = bf16_to_f64(h_scales[n]);
        for (int k = 0; k < K; ++k) {
            const double ref = bf16_to_f64(h_src[n * K + k]);
            const double got = e4m3_decode(h_codes[n * K + k]) * sc;
            err_sq += (got - ref) * (got - ref);
            ref_sq += ref * ref;
        }
    }
    const double fp8_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_fp8_row rel_rmse=" << fp8_rel << "\n";
    require(fp8_rel < 0.04, "FP8 row quantization error too large");

    // 2. NVFP4 expert quantizer (interleaved gate_up) round-trip.
    constexpr int E = 4, EN = 2 * kI, EK = kH;
    std::vector<__nv_bfloat16> h_esrc(std::size_t(E) * EN * EK);
    for (auto& v : h_esrc) v = __float2bfloat16(ndist(rng));
    DeviceBuffer d_esrc(h_esrc.size() * sizeof(__nv_bfloat16));
    DeviceBuffer d_ecodes(std::size_t(E) * EN * (EK / 2));
    DeviceBuffer d_escales(std::size_t(E) * EN * (EK / 16));
    DeviceBuffer d_efac(std::size_t(E) * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_esrc.p, h_esrc.data(), d_esrc.bytes, cudaMemcpyHostToDevice));
    quantize_bf16_to_nvfp4_experts(static_cast<const __nv_bfloat16*>(d_esrc.p), E, EN, EK, true,
                                   static_cast<uint8_t*>(d_ecodes.p),
                                   static_cast<uint8_t*>(d_escales.p),
                                   static_cast<float*>(d_efac.p), nullptr);
    std::vector<uint8_t> h_ecodes(d_ecodes.bytes);
    std::vector<uint8_t> h_escales(d_escales.bytes);
    std::vector<float> h_efac(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_efac.data(), d_efac.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        const double fac = double(h_efac[e]);
        for (int row = 0; row < EN; ++row) {
            const int src_row = (row & 1) ? (kI + (row >> 1)) : (row >> 1);
            for (int blk = 0; blk < EK / 16; ++blk) {
                const double sc = e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (EK / 16) + blk]) * fac;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b = h_ecodes[(std::size_t(e) * EN + row) * (EK / 2) + blk * 8 + j];
                    const double r0 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j]);
                    const double r1 = bf16_to_f64(h_esrc[(std::size_t(e) * EN + src_row) * EK + blk * 16 + 2 * j + 1]);
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_bf16_to_nvfp4_experts rel_rmse=" << fp4_rel << "\n";
    require(fp4_rel < 0.16, "NVFP4 expert quantization error too large");

    // 3. FP8 block-128 expert quantizer (separate gate + up interleaved into w13) round-trip.
    constexpr int GN = kI, GK = kH;
    const int sr = GN / 128, sc_cols = GK / 128;
    std::vector<uint8_t> h_g8(std::size_t(E) * GN * GK), h_u8(std::size_t(E) * GN * GK);
    std::vector<float> h_gs(std::size_t(E) * sr * sc_cols), h_us(std::size_t(E) * sr * sc_cols);
    std::uniform_real_distribution<float> scdist(0.002f, 0.02f);
    for (auto& s : h_gs) s = scdist(rng);
    for (auto& s : h_us) s = scdist(rng);
    for (std::size_t i = 0; i < h_g8.size(); ++i) {
        h_g8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
        h_u8[i] = __nv_fp8_e4m3(ndist(rng) * 80.0f).__x;
    }
    DeviceBuffer d_g8(h_g8.size()), d_u8(h_u8.size());
    DeviceBuffer d_gs(h_gs.size() * sizeof(float)), d_us(h_us.size() * sizeof(float));
    DeviceBuffer d_gfac2(E * sizeof(float)), d_ufac2(E * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_g8.p, h_g8.data(), h_g8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u8.p, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us.p, h_us.data(), d_us.bytes, cudaMemcpyHostToDevice));
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_g8.p),
                                           static_cast<const float*>(d_gs.p), E, GN, GK, 2, 0,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_gfac2.p), nullptr);
    quantize_fp8_block128_to_nvfp4_experts(static_cast<const uint8_t*>(d_u8.p),
                                           static_cast<const float*>(d_us.p), E, GN, GK, 2, 1,
                                           static_cast<uint8_t*>(d_ecodes.p),
                                           static_cast<uint8_t*>(d_escales.p),
                                           static_cast<float*>(d_ufac2.p), nullptr);
    std::vector<float> h_gf2(E), h_uf2(E);
    CUDA_CHECK(cudaMemcpy(h_ecodes.data(), d_ecodes.p, h_ecodes.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_escales.data(), d_escales.p, h_escales.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_gf2.data(), d_gfac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_uf2.data(), d_ufac2.p, E * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    err_sq = 0.0;
    ref_sq = 0.0;
    for (int e = 0; e < E; ++e) {
        for (int row = 0; row < EN; ++row) {
            const bool is_up  = (row & 1) != 0;
            const int src_row = row >> 1;
            const double fac  = double(is_up ? h_uf2[e] : h_gf2[e]);
            const auto& src8  = is_up ? h_u8 : h_g8;
            const auto& srcs  = is_up ? h_us : h_gs;
            for (int blk = 0; blk < GK / 16; ++blk) {
                const double sc =
                    e4m3_decode(h_escales[(std::size_t(e) * EN + row) * (GK / 16) + blk]) * fac;
                const double bs =
                    double(srcs[(std::size_t(e) * sr + (src_row >> 7)) * sc_cols + (blk >> 3)]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t b =
                        h_ecodes[(std::size_t(e) * EN + row) * (GK / 2) + blk * 8 + j];
                    const std::size_t off =
                        (std::size_t(e) * GN + src_row) * GK + blk * 16 + 2 * j;
                    const double r0 = e4m3_decode(src8[off]) * bs;
                    const double r1 = e4m3_decode(src8[off + 1]) * bs;
                    const double g0 = e2m1_decode(b & 0xF) * sc;
                    const double g1 = e2m1_decode(b >> 4) * sc;
                    err_sq += (g0 - r0) * (g0 - r0) + (g1 - r1) * (g1 - r1);
                    ref_sq += r0 * r0 + r1 * r1;
                }
            }
        }
    }
    const double fp8_fp4_rel = std::sqrt(err_sq / ref_sq);
    std::cout << "  quantize_fp8_block128_to_nvfp4_experts rel_rmse=" << fp8_fp4_rel << "\n";
    require(fp8_fp4_rel < 0.16, "FP8->NVFP4 expert quantization error too large");
}

#if defined(QWENGINE_SYCL)
void test_moe_router_route_fused() {
    constexpr int kH = dims::kHidden;
    constexpr int kRld = dims::kRouterRows;
    constexpr int kTopK = dims::kTopK;
    std::mt19937 rng(321);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<__nv_bfloat16> h_w(std::size_t(kRld) * kH);
    for (auto& v : h_w) v = __float2bfloat16(dist(rng));
    DeviceBuffer d_w(h_w.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_w.p, h_w.data(), d_w.bytes, cudaMemcpyHostToDevice));

    DeviceBuffer d_ws(moe_decode_workspace_bytes());
    d_ws.fill(0);
    MoeDecodeWorkspace ws = make_moe_decode_workspace(d_ws.p);
    DeviceBuffer d_ref_idx(16 * kTopK * sizeof(int32_t));
    DeviceBuffer d_ref_wts(16 * kTopK * sizeof(float));
    DeviceBuffer d_ref_log(16 * kRld * sizeof(float));
    DeviceBuffer d_got_log(16 * kRld * sizeof(float));

    for (int M : {1, 4, 8, 9, 12, 15, 16}) {
        std::vector<__nv_bfloat16> h_x(std::size_t(M) * kH);
        for (auto& v : h_x) v = __float2bfloat16(dist(rng));
        DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));

        Bf16Weight rw{static_cast<const __nv_bfloat16*>(d_w.p), kRld, kH};
        linear_bf16(static_cast<const __nv_bfloat16*>(d_x.p), M, rw,
                    linear_store_f32(static_cast<float*>(d_ref_log.p)), nullptr, nullptr, 0, nullptr);
        moe_route_decode(static_cast<const float*>(d_ref_log.p), kRld, M,
                         static_cast<int32_t*>(d_ref_idx.p), static_cast<float*>(d_ref_wts.p), nullptr);

        // Run twice back-to-back to verify atomic counter auto-reset.
        for (int rep = 0; rep < 2; ++rep) {
            moe_router_route_decode(static_cast<const __nv_bfloat16*>(d_x.p),
                                    static_cast<const __nv_bfloat16*>(d_w.p), M,
                                    static_cast<float*>(d_got_log.p), ws.idx, ws.wts, ws.route_done,
                                    nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int32_t> r_idx(M * kTopK), g_idx(M * kTopK);
        std::vector<float> r_wts(M * kTopK), g_wts(M * kTopK);
        std::vector<float> r_log(M * kRld), g_log(M * kRld);
        CUDA_CHECK(cudaMemcpy(r_idx.data(), d_ref_idx.p, r_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_idx.data(), ws.idx, g_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_wts.data(), d_ref_wts.p, r_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_wts.data(), ws.wts, g_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r_log.data(), d_ref_log.p, r_log.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_log.data(), d_got_log.p, g_log.size() * sizeof(float), cudaMemcpyDeviceToHost));

        require(r_idx == g_idx, "moe_router_route_decode top-8 idx mismatch");
        float max_werr = 0.0f, max_lerr = 0.0f;
        for (std::size_t i = 0; i < r_wts.size(); ++i)
            max_werr = std::max(max_werr, std::fabs(r_wts[i] - g_wts[i]));
        for (std::size_t i = 0; i < r_log.size(); ++i)
            max_lerr = std::max(max_lerr, std::fabs(r_log[i] - g_log[i]));
        std::cout << "  moe_router_route_decode M=" << M << " max_lerr=" << max_lerr
                  << " max_werr=" << max_werr << "\n";
        require(max_lerr < 1e-4f && max_werr < 1e-5f, "moe_router_route_decode numeric mismatch");
    }
}

void test_moe_shared_fused() {
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
    auto rand_e4m3_scale = [&]() -> uint8_t {
        return static_cast<uint8_t>((exp_dist(rng) << 3) | man_dist(rng));
    };
    auto rand_e4m3_weight = [&]() -> uint8_t {
        return __nv_fp8_e4m3(fdist(rng) * 4.0f).__x;
    };

    for (int tp : {1, 2}) {
        const int inter = kI / tp;
        constexpr int kTestE = 16;

        // NVFP4 routed expert weights (for first kTestE experts).
        std::vector<uint8_t> h_w13(std::size_t(kTestE) * 2 * inter * (kH / 2));
        std::vector<uint8_t> h_w13_s(std::size_t(kTestE) * 2 * inter * (kH / 16));
        std::vector<float> h_w13_gf(kTestE), h_w13_uf(kTestE);
        std::vector<uint8_t> h_w2(std::size_t(kTestE) * kH * (inter / 2));
        std::vector<uint8_t> h_w2_s(std::size_t(kTestE) * kH * (inter / 16));
        std::vector<float> h_w2_f(kTestE);

        for (auto& b : h_w13) b = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
        for (auto& b : h_w13_s) b = rand_e4m3_scale();
        for (auto& f : h_w13_gf) f = 0.002f + 0.003f * (fdist(rng) + 1.0f);
        for (auto& f : h_w13_uf) f = 0.002f + 0.003f * (fdist(rng) + 1.0f);
        for (auto& b : h_w2) b = static_cast<uint8_t>(nib_dist(rng) | (nib_dist(rng) << 4));
        for (auto& b : h_w2_s) b = rand_e4m3_scale();
        for (auto& f : h_w2_f) f = 0.002f + 0.003f * (fdist(rng) + 1.0f);

        DeviceBuffer d_w13(h_w13.size()), d_w13_s(h_w13_s.size());
        DeviceBuffer d_w13_gf(h_w13_gf.size() * sizeof(float));
        DeviceBuffer d_w13_uf(h_w13_uf.size() * sizeof(float));
        DeviceBuffer d_w2(h_w2.size()), d_w2_s(h_w2_s.size());
        DeviceBuffer d_w2_f(h_w2_f.size() * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), d_w13.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), d_w13_s.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w13_gf.p, h_w13_gf.data(), d_w13_gf.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w13_uf.p, h_w13_uf.data(), d_w13_uf.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), d_w2.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), d_w2_s.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w2_f.p, h_w2_f.data(), d_w2_f.bytes, cudaMemcpyHostToDevice));

        Nvfp4Experts exp{};
        exp.w13 = static_cast<const uint8_t*>(d_w13.p);
        exp.w13_scale = static_cast<const uint8_t*>(d_w13_s.p);
        exp.w13_gate_factor = static_cast<const float*>(d_w13_gf.p);
        exp.w13_up_factor = static_cast<const float*>(d_w13_uf.p);
        exp.w2 = static_cast<const uint8_t*>(d_w2.p);
        exp.w2_scale = static_cast<const uint8_t*>(d_w2_s.p);
        exp.w2_factor = static_cast<const float*>(d_w2_f.p);

        // Shared FP8 weights: shared_gate_up [2*inter, kH], shared_down [kH, inter].
        std::vector<uint8_t> h_sgu_c(std::size_t(2 * inter) * kH);
        std::vector<__nv_bfloat16> h_sgu_s(2 * inter);
        std::vector<uint8_t> h_sdn_c(std::size_t(kH) * inter);
        std::vector<__nv_bfloat16> h_sdn_s(kH);
        for (auto& b : h_sgu_c) b = rand_e4m3_weight();
        for (auto& s : h_sgu_s) s = __float2bfloat16(sdist(rng));
        for (auto& b : h_sdn_c) b = rand_e4m3_weight();
        for (auto& s : h_sdn_s) s = __float2bfloat16(sdist(rng));

        DeviceBuffer d_sgu_c(h_sgu_c.size()), d_sgu_s(h_sgu_s.size() * sizeof(__nv_bfloat16));
        DeviceBuffer d_sdn_c(h_sdn_c.size()), d_sdn_s(h_sdn_s.size() * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(d_sgu_c.p, h_sgu_c.data(), d_sgu_c.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sgu_s.p, h_sgu_s.data(), d_sgu_s.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sdn_c.p, h_sdn_c.data(), d_sdn_c.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sdn_s.p, h_sdn_s.data(), d_sdn_s.bytes, cudaMemcpyHostToDevice));

        Fp8RowWeight w_sgu{static_cast<const uint8_t*>(d_sgu_c.p),
                           static_cast<const __nv_bfloat16*>(d_sgu_s.p), 2 * inter, kH};
        Fp8RowWeight w_sdn{static_cast<const uint8_t*>(d_sdn_c.p),
                           static_cast<const __nv_bfloat16*>(d_sdn_s.p), kH, inter};

        for (int M : {1, 4, 8, 9, 12, 16}) {
            std::vector<__nv_bfloat16> h_x(std::size_t(M) * kH);
            std::vector<int32_t> h_idx(std::size_t(M) * kTopK);
            std::vector<float> h_wts(std::size_t(M) * kTopK);
            std::vector<float> h_router(std::size_t(M) * kRld, 0.0f);
            std::vector<float> h_inj(std::size_t(M) * 4);
            std::vector<float> h_X0(std::size_t(M) * 4 * kH);
            for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
            for (int t = 0; t < M; ++t) {
                float wsum = 0.0f;
                for (int k = 0; k < kTopK; ++k) {
                    h_idx[t * kTopK + k] = (t * 3 + k * 2) % kTestE;
                    h_wts[t * kTopK + k] = 0.05f + 0.1f * (k + 1);
                    wsum += h_wts[t * kTopK + k];
                }
                for (int k = 0; k < kTopK; ++k) h_wts[t * kTopK + k] /= wsum;
                h_router[t * kRld + kE] = fdist(rng);
            }
            for (auto& v : h_inj) v = 0.5f + 0.25f * fdist(rng);
            for (auto& v : h_X0) v = fdist(rng);

            DeviceBuffer d_x(h_x.size() * sizeof(__nv_bfloat16));
            DeviceBuffer d_idx(h_idx.size() * sizeof(int32_t));
            DeviceBuffer d_wts(h_wts.size() * sizeof(float));
            DeviceBuffer d_router(h_router.size() * sizeof(float));
            DeviceBuffer d_inj(h_inj.size() * sizeof(float));
            CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx.data(), d_idx.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wts.p, h_wts.data(), d_wts.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), d_router.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_inj.p, h_inj.data(), d_inj.bytes, cudaMemcpyHostToDevice));

            DeviceBuffer d_act_ref(std::size_t(M) * kTopK * inter * sizeof(__nv_bfloat16));
            DeviceBuffer d_act_got(std::size_t(M) * kTopK * inter * sizeof(__nv_bfloat16));
            DeviceBuffer d_sh_ref(std::size_t(M) * inter * sizeof(__nv_bfloat16));
            DeviceBuffer d_sh_got(std::size_t(M) * inter * sizeof(__nv_bfloat16));
            DeviceBuffer d_ysh(std::size_t(M) * kH * sizeof(float));

            // Reference unfused path.
            linear_fp8(static_cast<const __nv_bfloat16*>(d_x.p), M, w_sgu,
                       linear_swiglu(static_cast<__nv_bfloat16*>(d_sh_ref.p)),
                       nullptr, 0, nullptr);
            linear_fp8(static_cast<const __nv_bfloat16*>(d_sh_ref.p), M, w_sdn,
                       linear_shared_scale(static_cast<float*>(d_ysh.p),
                                           static_cast<const float*>(d_router.p) + kE, kRld),
                       nullptr, 0, nullptr);
            moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), M,
                          static_cast<const int32_t*>(d_idx.p), exp,
                          static_cast<__nv_bfloat16*>(d_act_ref.p), false, nullptr, tp);

            // Fused up path.
            moe_up_shared_decode(static_cast<const __nv_bfloat16*>(d_x.p), M,
                                 static_cast<const int32_t*>(d_idx.p), exp, w_sgu.codes,
                                 w_sgu.scales, static_cast<__nv_bfloat16*>(d_act_got.p),
                                 static_cast<__nv_bfloat16*>(d_sh_got.p), nullptr, tp);
            CUDA_CHECK(cudaDeviceSynchronize());
            {
                std::vector<uint16_t> sh_r(std::size_t(M) * inter), sh_g(std::size_t(M) * inter);
                CUDA_CHECK(cudaMemcpy(sh_r.data(), d_sh_ref.p, d_sh_ref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sh_g.data(), d_sh_got.p, d_sh_got.bytes, cudaMemcpyDeviceToHost));
                int sh_diff = 0;
                for (std::size_t i = 0; i < sh_r.size(); ++i) if (sh_r[i] != sh_g[i]) ++sh_diff;
                if (M == 1) {
                    std::cout << "  moe_up_shared tp=" << tp << " M=1 sh_bit_diffs=" << sh_diff << "\n";
                }
            }

            if (tp == 1) {
                DeviceBuffer d_X_ref(h_X0.size() * sizeof(float));
                DeviceBuffer d_X_got(h_X0.size() * sizeof(float));
                CUDA_CHECK(cudaMemcpy(d_X_ref.p, h_X0.data(), d_X_ref.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_X_got.p, h_X0.data(), d_X_got.bytes, cudaMemcpyHostToDevice));

                moe_down_combine_decode(static_cast<const __nv_bfloat16*>(d_act_ref.p), M,
                                        static_cast<const int32_t*>(d_idx.p),
                                        static_cast<const float*>(d_wts.p), exp,
                                        static_cast<const float*>(d_ysh.p),
                                        static_cast<const float*>(d_inj.p),
                                        static_cast<float*>(d_X_ref.p), false, nullptr, 1);
                moe_down_shared_combine_decode(static_cast<const __nv_bfloat16*>(d_act_got.p), M,
                                               static_cast<const int32_t*>(d_idx.p),
                                               static_cast<const float*>(d_wts.p), exp,
                                               static_cast<const __nv_bfloat16*>(d_sh_got.p),
                                               w_sdn.codes, w_sdn.scales,
                                               static_cast<const float*>(d_router.p) + kE, kRld,
                                               static_cast<const float*>(d_inj.p),
                                               static_cast<float*>(d_X_got.p), nullptr, 1);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_ref(h_X0.size()), h_got(h_X0.size());
                CUDA_CHECK(cudaMemcpy(h_ref.data(), d_X_ref.p, d_X_ref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_X_got.p, d_X_got.bytes, cudaMemcpyDeviceToHost));
                double err_sq = 0.0, ref_sq = 0.0;
                for (std::size_t i = 0; i < h_ref.size(); ++i) {
                    const double d = double(h_got[i]) - double(h_ref[i]);
                    err_sq += d * d;
                    ref_sq += double(h_ref[i]) * double(h_ref[i]);
                }
                const double rel = std::sqrt(err_sq / ref_sq);
                std::cout << "  moe_shared_fused tp=1 M=" << M << " rel_rmse=" << rel << "\n";
                require(rel < 2e-3, "moe_shared_fused tp=1 mismatch vs unfused");
            } else {
                DeviceBuffer d_y_ref(std::size_t(M) * kH * sizeof(float));
                DeviceBuffer d_y_got(std::size_t(M) * kH * sizeof(float));

                moe_down_partial_decode_f32(static_cast<const __nv_bfloat16*>(d_act_ref.p), M,
                                            static_cast<const int32_t*>(d_idx.p),
                                            static_cast<const float*>(d_wts.p), exp,
                                            static_cast<const float*>(d_ysh.p),
                                            static_cast<float*>(d_y_ref.p), false, nullptr, 2);
                moe_down_shared_partial_decode_f32(
                    static_cast<const __nv_bfloat16*>(d_act_got.p), M,
                    static_cast<const int32_t*>(d_idx.p), static_cast<const float*>(d_wts.p), exp,
                    static_cast<const __nv_bfloat16*>(d_sh_got.p), w_sdn.codes, w_sdn.scales,
                    static_cast<const float*>(d_router.p) + kE, kRld,
                    static_cast<float*>(d_y_got.p), nullptr, 2);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_ref(std::size_t(M) * kH), h_got(std::size_t(M) * kH);
                CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref.p, d_y_ref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_got.data(), d_y_got.p, d_y_got.bytes, cudaMemcpyDeviceToHost));
                double err_sq = 0.0, ref_sq = 0.0;
                for (std::size_t i = 0; i < h_ref.size(); ++i) {
                    const double d = double(h_got[i]) - double(h_ref[i]);
                    err_sq += d * d;
                    ref_sq += double(h_ref[i]) * double(h_ref[i]);
                }
                const double rel = std::sqrt(err_sq / ref_sq);
                std::cout << "  moe_shared_fused tp=2 M=" << M << " rel_rmse=" << rel << "\n";
                require(rel < 2e-3, "moe_shared_fused tp=2 mismatch vs unfused");
            }
        }
    }
}
#endif

}  // namespace

void test_nvfp4_moe_tp2_wide() {
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_int_distribution<int> exp_dist(4, 9);
    std::uniform_int_distribution<int> man_dist(0, 7);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    constexpr int kI2 = kI / 2;  // 256 (TP=2 shard)
    constexpr int kActiveExperts = 20;
    const std::size_t w13_bytes       = std::size_t(kE) * (2 * kI2) * (kH / 2);
    const std::size_t w13_scale_bytes = std::size_t(kE) * (2 * kI2) * (kH / 16);
    const std::size_t w2_bytes        = std::size_t(kE) * kH * (kI2 / 2);
    const std::size_t w2_scale_bytes  = std::size_t(kE) * kH * (kI2 / 16);

    std::vector<uint8_t> h_w13(w13_bytes, 0), h_w13_s(w13_scale_bytes, 0);
    std::vector<uint8_t> h_w2(w2_bytes, 0), h_w2_s(w2_scale_bytes, 0);
    std::vector<float> h_gfac(kE, 1.0f), h_ufac(kE, 1.0f), h_dfac(kE, 1.0f);
    for (int e = 0; e < kActiveExperts; ++e) {
        h_gfac[e] = 0.015f + 0.002f * float(e % 5);
        h_ufac[e] = 0.025f + 0.003f * float((e + 1) % 5);
        h_dfac[e] = 0.018f + 0.002f * float(e % 7);
        uint8_t* w13_e = h_w13.data() + std::size_t(e) * (2 * kI2) * (kH / 2);
        uint8_t* s13_e = h_w13_s.data() + std::size_t(e) * (2 * kI2) * (kH / 16);
        for (std::size_t i = 0; i < std::size_t(2 * kI2) * (kH / 2); ++i)
            w13_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        for (std::size_t i = 0; i < std::size_t(2 * kI2) * (kH / 16); ++i)
            s13_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
        uint8_t* w2_e = h_w2.data() + std::size_t(e) * kH * (kI2 / 2);
        uint8_t* s2_e = h_w2_s.data() + std::size_t(e) * kH * (kI2 / 16);
        for (std::size_t i = 0; i < std::size_t(kH) * (kI2 / 2); ++i)
            w2_e[i] = uint8_t((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
        for (std::size_t i = 0; i < std::size_t(kH) * (kI2 / 16); ++i)
            s2_e[i] = uint8_t((exp_dist(rng) << 3) | man_dist(rng));
    }

    DeviceBuffer d_w13(w13_bytes), d_w13_s(w13_scale_bytes);
    DeviceBuffer d_gfac(kE * sizeof(float)), d_ufac(kE * sizeof(float)), d_dfac(kE * sizeof(float));
    DeviceBuffer d_w2(w2_bytes), d_w2_s(w2_scale_bytes);
    CUDA_CHECK(cudaMemcpy(d_w13.p, h_w13.data(), w13_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w13_s.p, h_w13_s.data(), w13_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gfac.p, h_gfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ufac.p, h_ufac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2.p, h_w2.data(), w2_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2_s.p, h_w2_s.data(), w2_scale_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dfac.p, h_dfac.data(), kE * sizeof(float), cudaMemcpyHostToDevice));

    Nvfp4Experts exp{};
    exp.w13             = static_cast<const uint8_t*>(d_w13.p);
    exp.w13_scale       = static_cast<const uint8_t*>(d_w13_s.p);
    exp.w13_gate_factor = static_cast<const float*>(d_gfac.p);
    exp.w13_up_factor   = static_cast<const float*>(d_ufac.p);
    exp.w2              = static_cast<const uint8_t*>(d_w2.p);
    exp.w2_scale        = static_cast<const uint8_t*>(d_w2_s.p);
    exp.w2_factor       = static_cast<const float*>(d_dfac.p);

    constexpr int kMaxT = 16;
    DeviceBuffer d_x(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_router(kMaxT * kRld * sizeof(float));
    DeviceBuffer d_yshared(kMaxT * kH * sizeof(float));
    DeviceBuffer d_yf32(kMaxT * kH * sizeof(float));
    DeviceBuffer d_ybf16(kMaxT * kH * sizeof(__nv_bfloat16));
    DeviceBuffer d_yprefill(kMaxT * kH * sizeof(float));
    DeviceBuffer d_dec_ws(moe_decode_workspace_bytes());
    DeviceBuffer d_pre_ws(moe_prefill_workspace_bytes(kMaxT));
    MoeDecodeWorkspace dec_ws  = make_moe_decode_workspace(d_dec_ws.p);
    MoePrefillWorkspace pre_ws = make_moe_prefill_workspace(d_pre_ws.p, kMaxT);

    for (int T : {9, 15, 16}) {
        std::vector<__nv_bfloat16> h_x(std::size_t(T) * kH);
        std::vector<float> h_router(std::size_t(T) * kRld, -50.0f);
        std::vector<float> h_yshared(std::size_t(T) * kH);
        for (auto& v : h_x) v = __float2bfloat16(fdist(rng) * 0.5f);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < kActiveExperts; ++e) h_router[std::size_t(t) * kRld + e] = fdist(rng) * 2.0f;
            h_router[std::size_t(t) * kRld + kE] = 0.25f;
        }
        for (auto& v : h_yshared) v = fdist(rng) * 0.1f;

        CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_router.p, h_router.data(), h_router.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_yshared.p, h_yshared.data(), h_yshared.size() * sizeof(float), cudaMemcpyHostToDevice));

        moe_prefill(static_cast<const __nv_bfloat16*>(d_x.p), static_cast<const float*>(d_router.p),
                    kRld, T, exp, static_cast<const float*>(d_yshared.p), nullptr, nullptr, pre_ws,
                    nullptr, /*tp=*/2, static_cast<float*>(d_yprefill.p));
        moe_route_decode(static_cast<const float*>(d_router.p), kRld, T, dec_ws.idx, dec_ws.wts, nullptr);
        moe_up_decode(static_cast<const __nv_bfloat16*>(d_x.p), T, dec_ws.idx, exp, dec_ws.act, false,
                      nullptr, /*tp=*/2);
        moe_down_partial_decode_f32(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                    static_cast<const float*>(d_yshared.p),
                                    static_cast<float*>(d_yf32.p), false, nullptr, /*tp=*/2);
        moe_down_partial_decode_bf16(dec_ws.act, T, dec_ws.idx, dec_ws.wts, exp,
                                     static_cast<const float*>(d_yshared.p),
                                     static_cast<__nv_bfloat16*>(d_ybf16.p), false, nullptr, /*tp=*/2);
        std::vector<float> h_ref(std::size_t(T) * kH), h_f32(std::size_t(T) * kH);
        std::vector<__nv_bfloat16> h_bf16(std::size_t(T) * kH);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_yprefill.p, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_f32.data(), d_yf32.p, h_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_bf16.data(), d_ybf16.p, h_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());

        double err_f32 = 0.0, err_bf16 = 0.0, ref_sq = 0.0;
        for (std::size_t i = 0; i < h_ref.size(); ++i) {
            const double r = double(h_ref[i]);
            const double a = double(h_f32[i]);
            const double b = bf16_to_f64(h_bf16[i]);
            err_f32  += (a - r) * (a - r);
            err_bf16 += (b - r) * (b - r);
            ref_sq   += r * r;
        }
        const double rel_f32  = std::sqrt(err_f32 / ref_sq);
        const double rel_bf16 = std::sqrt(err_bf16 / ref_sq);
        std::cout << "  MoE TP=2 T=" << T << " f32_vs_pre=" << rel_f32
                  << " bf16_vs_pre=" << rel_bf16 << "\n";
        require(rel_f32 < 1.5e-2, "NVFP4 MoE TP=2 f32 partial mismatch");
        require(rel_bf16 < 2.0e-2, "NVFP4 MoE TP=2 bf16 partial mismatch");
    }
}

int main() {
    std::cout << "[test_nvfp4_moe]\n";
    test_nvfp4_moe_decode_and_prefill();
    test_nvfp4_moe_tp2_wide();
#if defined(QWENGINE_SYCL)
    test_moe_router_route_fused();
    test_moe_shared_fused();
#endif
    test_quantizers();
    std::cout << "PASS\n";
    return 0;
}
