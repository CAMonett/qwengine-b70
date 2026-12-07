// SYCL implementation of dense BF16 & FP8-row linear projections (all 7 fused epilogues)
// plus startup weight quantization utilities.
// - T <= 16 (decode/verify): SG16 BF16 / weight-only FP8-E4M3 GEMV with fused epilogue
// - T > 16 (prefill): oneMKL BF16xBF16->FP32 XMX GEMM (+ chunked FP8->BF16 dequant for FP8)
//   plus fused epilogue kernel.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/sycl_codecs.hpp"
#include "kernels/linear/linear.h"
#include "kernels/linear/linear_params.h"

#include <oneapi/mkl/blas.hpp>
#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace qwengine::kernels {

struct CublasLtContext::Impl {
    int placeholder = 0;
};

CublasLtContext::CublasLtContext() : impl_(new Impl) {}
CublasLtContext::~CublasLtContext() { delete impl_; }

namespace {

using namespace sycl_util;

constexpr std::size_t kMklScratchPad = 0;
constexpr std::size_t align256(std::size_t v) { return (v + 255) & ~std::size_t{255}; }

bool aligned(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

struct ShapeEntry {
    std::int32_t n;
    std::int32_t k;
    LinearEpilogue epilogue;
};

constexpr auto S = LinearEpilogue::StoreBf16;
constexpr auto F = LinearEpilogue::StoreF32;

// Exact closed FP8 registry matching linear_fp8.cpp (23 shapes).
constexpr std::array<ShapeEntry, 23> kFp8Shapes{{
    {12288, 2048, S},
    {9216, 2048, S},
    {2048, 4096, LinearEpilogue::GrWrite},
    {1024, 2048, LinearEpilogue::SwiGlu},
    {2048, 512, LinearEpilogue::SharedScale},
    {256, 8192, LinearEpilogue::SiluQuarter},
    {8192, 256, LinearEpilogue::GrMix},
    {8192, 2048, S},
    {2048, 2048, S},
    {248320, 2048, F},
    {32768, 2048, F},
    {49152, 2048, F},
    {512, 2048, S},
    {2560, 2048, S},
    {12288, 2048, LinearEpilogue::SwiGlu},
    {2048, 6144, S},
    {2048, 10240, S},
    {6144, 2048, S},
    {4608, 2048, S},
    {2048, 2048, F},
    {512, 2048, LinearEpilogue::SwiGlu},
    {2048, 256, LinearEpilogue::SharedScale},
    {124160, 2048, F},
}};

// Exact closed BF16 registry matching linear_bf16.cu (27 shapes).
constexpr std::array<ShapeEntry, 27> kBf16Shapes{{
    {12288, 2048, S},
    {9216, 2048, S},
    {2048, 4096, LinearEpilogue::GrWrite},
    {1024, 2048, LinearEpilogue::SwiGlu},
    {2048, 512, LinearEpilogue::SharedScale},
    {256, 8192, LinearEpilogue::SiluQuarter},
    {8192, 256, LinearEpilogue::GrMix},
    {8192, 2048, S},
    {2048, 2048, S},
    {248320, 2048, F},
    {257, 2048, F},
    {64, 2048, F},
    {640, 2048, S},
    {256, 2048, F},
    {512, 2048, S},
    {2560, 2048, S},
    {12288, 2048, LinearEpilogue::SwiGlu},
    {2048, 6144, S},
    {2048, 10240, S},
    {6144, 2048, S},
    {4608, 2048, S},
    {2048, 2048, F},
    {512, 2048, LinearEpilogue::SwiGlu},
    {2048, 256, LinearEpilogue::SharedScale},
    {124160, 2048, F},
    {32, 2048, F},
    {32768, 2048, F},
}};

const ShapeEntry* find_fp8(std::int32_t n, std::int32_t k, LinearEpilogue ep) {
    for (const auto& e : kFp8Shapes) {
        if (e.n == n && e.k == k && e.epilogue == ep) { return &e; }
    }
    return nullptr;
}

const ShapeEntry* find_fp8_nk(std::int32_t n, std::int32_t k) {
    for (const auto& e : kFp8Shapes) {
        if (e.n == n && e.k == k) { return &e; }
    }
    return nullptr;
}

const ShapeEntry* find_bf16(std::int32_t n, std::int32_t k, LinearEpilogue ep) {
    for (const auto& e : kBf16Shapes) {
        if (e.n == n && e.k == k && e.epilogue == ep) { return &e; }
    }
    return nullptr;
}

// Per-device reusable scratch buffer for chunked FP8->BF16 prefill dequant + intermediate FP32 acc.
struct DeviceFp8Scratch {
    __nv_bfloat16* w_bf16 = nullptr;
    std::size_t w_cap     = 0;
    float* acc_f32        = nullptr;
    std::size_t acc_cap   = 0;
};

DeviceFp8Scratch& get_fp8_scratch(int dev, std::size_t need_w_elems, std::size_t need_acc_elems) {
    static std::mutex mu;
    static std::unordered_map<int, DeviceFp8Scratch> pool;
    std::lock_guard<std::mutex> lk(mu);
    auto& sc = pool[dev];
    if (need_w_elems > sc.w_cap) {
        if (sc.w_bf16) { sycl::free(sc.w_bf16, sycl_rt::context()); }
        sc.w_bf16 = sycl::malloc_device<__nv_bfloat16>(need_w_elems, sycl_rt::device(dev),
                                                       sycl_rt::context());
        if (!sc.w_bf16) { throw std::bad_alloc(); }
        sc.w_cap = need_w_elems;
    }
    if (need_acc_elems > sc.acc_cap) {
        if (sc.acc_f32) { sycl::free(sc.acc_f32, sycl_rt::context()); }
        sc.acc_f32 = sycl::malloc_device<float>(need_acc_elems, sycl_rt::device(dev),
                                                sycl_rt::context());
        if (!sc.acc_f32) { throw std::bad_alloc(); }
        sc.acc_cap = need_acc_elems;
    }
    return sc;
}

// Apply any of the 7 linear epilogues to an FP32 [T][n_tile] tile starting at column offset `col0`.
void launch_epilogue_tile(sycl::queue& q, const float* acc, std::int32_t T, std::int32_t n_full,
                          std::int32_t col0, std::int32_t n_tile, const LinearEpilogueParams& ep) {
    const auto kind = ep.kind;
    if (kind == LinearEpilogue::StoreBf16) {
        auto* out = static_cast<__nv_bfloat16*>(ep.out);
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(n_tile);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(n_tile));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * n_tile);
            out[static_cast<std::size_t>(t) * n_full + (col0 + j)] = __float2bfloat16_rn(acc[idx]);
        });
        return;
    }
    if (kind == LinearEpilogue::StoreF32) {
        auto* out = static_cast<float*>(ep.out);
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(n_tile);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(n_tile));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * n_tile);
            out[static_cast<std::size_t>(t) * n_full + (col0 + j)] = acc[idx];
        });
        return;
    }
    if (kind == LinearEpilogue::GrWrite) {
        auto* X          = static_cast<float*>(ep.out);
        const float* inj = ep.inj;
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(n_tile);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(n_tile));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * n_tile);
            const std::int32_t d = col0 + j;
            const float v        = acc[idx];
            const std::size_t x0 = static_cast<std::size_t>(t) * 4 * static_cast<std::size_t>(n_full) + d;
            const float* inj_t   = inj + static_cast<std::size_t>(t) * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                X[x0 + static_cast<std::size_t>(s) * n_full] += inj_t[s] * v;
            }
        });
        return;
    }
    if (kind == LinearEpilogue::SwiGlu) {
        // Requires full [T][n_full] in acc (col0 == 0, n_tile == n_full).
        auto* out              = static_cast<__nv_bfloat16*>(ep.out);
        const std::int32_t half = n_full / 2;
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(half);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(half));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * half);
            const float g        = acc[static_cast<std::size_t>(t) * n_full + j];
            const float u        = acc[static_cast<std::size_t>(t) * n_full + (j + half)];
            out[idx]             = __float2bfloat16_rn(silu_f(g) * u);
        });
        return;
    }
    if (kind == LinearEpilogue::SharedScale) {
        auto* out              = static_cast<float*>(ep.out);
        const float* gl        = ep.gate_logit;
        const std::int32_t gs  = ep.gate_stride;
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(n_tile);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(n_tile));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * n_tile);
            const float gate     = sigmoid_f(gl[static_cast<std::size_t>(t) * gs]);
            out[static_cast<std::size_t>(t) * n_full + (col0 + j)] = gate * acc[idx];
        });
        return;
    }
    if (kind == LinearEpilogue::SiluQuarter) {
        auto* out              = static_cast<__nv_bfloat16*>(ep.out);
        const std::int32_t ld  = dims::kGrLowRankPadded;
        const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(n_tile);
        const std::size_t wg    = 256;
        const std::size_t glob  = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t = static_cast<std::int32_t>(idx / static_cast<std::size_t>(n_tile));
            const std::int32_t j = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * n_tile);
            out[static_cast<std::size_t>(t) * ld + (col0 + j)] = __float2bfloat16_rn(silu_f(acc[idx] * 0.25f));
        });
        return;
    }
    if (kind == LinearEpilogue::GrMix) {
        // col0 and n_tile must be multiples of 4.
        auto* out                    = static_cast<__nv_bfloat16*>(ep.out);
        const __nv_bfloat16* xn      = ep.xn;
        const std::int32_t d_full    = n_full / 4;
        const std::int32_t d_tile    = n_tile / 4;
        const std::int32_t d0        = col0 / 4;
        const std::size_t total      = static_cast<std::size_t>(T) * static_cast<std::size_t>(d_tile);
        const std::size_t wg         = 256;
        const std::size_t glob       = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(glob, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t t  = static_cast<std::int32_t>(idx / static_cast<std::size_t>(d_tile));
            const std::int32_t dj = static_cast<std::int32_t>(idx - static_cast<std::size_t>(t) * d_tile);
            const std::int32_t d  = d0 + dj;
            const float* a        = acc + static_cast<std::size_t>(t) * n_tile + dj * 4;
            const __nv_bfloat16* xt = xn + static_cast<std::size_t>(t) * n_full;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                sum += sigmoid_f(a[s]) * __bfloat162float(xt[static_cast<std::size_t>(s) * d_full + d]);
            }
            out[static_cast<std::size_t>(t) * d_full + d] = __float2bfloat16_rn(0.25f * sum);
        });
        return;
    }
}

// OneMKL BF16xBF16 -> FP32 (or BF16) row-major GEMM: C[T][n] = X[T][k] * W[n][k]^T.
void onemkl_bf16_gemm_f32(sycl::queue& q, const __nv_bfloat16* x, const __nv_bfloat16* w,
                          float* out, std::int32_t T, std::int32_t n, std::int32_t k) {
    oneapi::mkl::blas::row_major::gemm(
        q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
        static_cast<std::int64_t>(T), static_cast<std::int64_t>(n), static_cast<std::int64_t>(k),
        1.0f, reinterpret_cast<const oneapi::mkl::bfloat16*>(x), static_cast<std::int64_t>(k),
        reinterpret_cast<const oneapi::mkl::bfloat16*>(w), static_cast<std::int64_t>(k), 0.0f, out,
        static_cast<std::int64_t>(n));
}

void onemkl_bf16_gemm_bf16(sycl::queue& q, const __nv_bfloat16* x, const __nv_bfloat16* w,
                           __nv_bfloat16* out, std::int32_t T, std::int32_t n, std::int32_t k) {
    oneapi::mkl::blas::row_major::gemm(
        q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
        static_cast<std::int64_t>(T), static_cast<std::int64_t>(n), static_cast<std::int64_t>(k),
        1.0f, reinterpret_cast<const oneapi::mkl::bfloat16*>(x), static_cast<std::int64_t>(k),
        reinterpret_cast<const oneapi::mkl::bfloat16*>(w), static_cast<std::int64_t>(k), 0.0f,
        reinterpret_cast<oneapi::mkl::bfloat16*>(out), static_cast<std::int64_t>(n));
}

// Fast branchless BF16x2 (packed in uint32_t) -> 2 FP32 values.
inline void bf16x2_u32_to_f32(std::uint32_t u, float& f0, float& f1) noexcept {
    f0 = sycl::bit_cast<float>(u << 16);
    f1 = sycl::bit_cast<float>(u & 0xFFFF0000u);
}

// Exact branchless E4M3FN x2 -> packed BF16x2 (uint32_t).
// Every finite E4M3FN value has <= 3 mantissa bits, so its FP32 bits [15:0] are strictly 0:
// shifting out the low 16 bits yields the 100% bit-exact BF16 encoding with zero rounding.
inline std::uint32_t e4m3x2_to_bf16x2_u32(std::uint16_t storage) noexcept {
    const sycl::half2 h2 = e4m3x2_to_half2(storage);
    const std::uint32_t b0 = sycl::bit_cast<std::uint32_t>(static_cast<float>(h2.x()));
    const std::uint32_t b1 = sycl::bit_cast<std::uint32_t>(static_cast<float>(h2.y()));
    return (b0 >> 16) | (b1 & 0xFFFF0000u);
}

namespace xm = sycl::ext::oneapi::experimental::matrix;

// Portable SG16 Intel XMX DPAS (8x16x16 BF16->FP32) kernel for T in [4, 16], row-wise epilogues.
// Tile: N_tile=16, K_tile=128 (8 SG16s = 8 K-splits of 16), MBlocks=1 (T<=8) or 2 (9..16).
// 10.2 KiB SLM (MBlocks=1), 128B coalesced row loads, 0 spills on both BMG and PVC.
template <bool IsFp8, int MBlocks>
void launch_xmx_rowwise_n16_k128(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T,
                                 std::int32_t n, std::int32_t k, const __nv_bfloat16* w_bf16,
                                 const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                                 const LinearEpilogueParams& ep) {
    constexpr int kWgSize   = 128;  // 8 SG16s
    constexpr int kNTile    = 16;
    constexpr int kKTile    = 128;
    constexpr int kMPad     = MBlocks * 8;
    constexpr int kSBBlock  = 264;  // 8*32 = 256 bf16 + 8 bf16 pad (16B aligned, bank-conflict-free)
    const std::size_t wgs   = static_cast<std::size_t>(n / kNTile);
    const auto kind         = ep.kind;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<__nv_bfloat16, 1> sA(kMPad * kKTile, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> sB(8 * kSBBlock, cgh);
        sycl::local_accessor<float, 1> sC(8 * kMPad * kNTile, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(wgs * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg           = it.get_sub_group();
                const int tid     = static_cast<int>(it.get_local_linear_id());
                const int sgi     = tid >> 4;   // 0..7 = K-block index
                const std::int32_t col0 =
                    static_cast<std::int32_t>(it.get_group_linear_id()) * kNTile;

                const int b_nloc  = tid >> 3;   // 0..15 (output row within N_tile)
                const int b_sgk   = tid & 7;    // 0..7 (16-elem K-slice within K_tile=128)
                const int a_rloc  = tid >> 4;   // 0..7 (token within 8-row block)
                const int a_c8    = tid & 15;   // 0..15 (8-BF16 chunk along K_tile=128)

                __nv_bfloat16* sA_ptr = &sA[0];
                __nv_bfloat16* sB_ptr = &sB[0];
                float* sC_ptr         = &sC[0];
                auto sA_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sA_ptr);
                auto sB_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sB_ptr);
                auto sC_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sC_ptr);

                xm::joint_matrix<sycl::sub_group, __nv_bfloat16, xm::use::a, 8, 16,
                                 xm::layout::row_major>
                    ma;
                xm::joint_matrix<sycl::sub_group, __nv_bfloat16, xm::use::b, 16, 16,
                                 xm::layout::ext_intel_packed>
                    mb;
                xm::joint_matrix<sycl::sub_group, float, xm::use::accumulator, 8, 16> mc[MBlocks];
#pragma unroll
                for (int m = 0; m < MBlocks; ++m) { xm::joint_matrix_fill(sg, mc[m], 0.0f); }

                const std::size_t w_row_off =
                    static_cast<std::size_t>(col0 + b_nloc) * static_cast<std::size_t>(k);

                for (std::int32_t k0 = 0; k0 < k; k0 += kKTile) {
                    // 1. Cooperatively load A[0..MPad-1][k0..k0+127] into sA (1 uint4/thread/MBlock).
#pragma unroll
                    for (int m = 0; m < MBlocks; ++m) {
                        const std::int32_t tok = m * 8 + a_rloc;
                        sycl::uint4 av(0u, 0u, 0u, 0u);
                        if (tok < T) {
                            av = *reinterpret_cast<const sycl::uint4*>(
                                x + static_cast<std::size_t>(tok) * k + k0 + a_c8 * 8);
                        }
                        *reinterpret_cast<sycl::uint4*>(sA_ptr + (m * 8 + a_rloc) * kKTile +
                                                        a_c8 * 8) = av;
                    }

                    // 2. Cooperatively load & VNNI-pack B[col0..col0+15][k0..k0+127] into sB.
                    __nv_bfloat16* sb_dst = sB_ptr + b_sgk * kSBBlock + b_nloc * 2;
                    if constexpr (IsFp8) {
                        const auto wc = *reinterpret_cast<const sycl::uint4*>(
                            w_codes + w_row_off + k0 + b_sgk * 16);
                        const std::uint32_t ww[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            *reinterpret_cast<std::uint32_t*>(sb_dst + (2 * g + 0) * 32) =
                                e4m3x2_to_bf16x2_u32(static_cast<std::uint16_t>(ww[g] & 0xFFFFu));
                            *reinterpret_cast<std::uint32_t*>(sb_dst + (2 * g + 1) * 32) =
                                e4m3x2_to_bf16x2_u32(static_cast<std::uint16_t>(ww[g] >> 16));
                        }
                    } else {
                        const auto w0 = *reinterpret_cast<const sycl::uint4*>(
                            w_bf16 + w_row_off + k0 + b_sgk * 16);
                        const auto w1 = *reinterpret_cast<const sycl::uint4*>(
                            w_bf16 + w_row_off + k0 + b_sgk * 16 + 8);
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 0 * 32) = w0.x();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 1 * 32) = w0.y();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 2 * 32) = w0.z();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 3 * 32) = w0.w();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 4 * 32) = w1.x();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 5 * 32) = w1.y();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 6 * 32) = w1.z();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 7 * 32) = w1.w();
                    }

                    sycl::group_barrier(it.get_group());

                    // 3. XMX DPAS: each SG sgi computes its 16-wide K-slice across MBlocks.
                    xm::joint_matrix_load(sg, mb, sB_mp + sgi * kSBBlock, 32);
#pragma unroll
                    for (int m = 0; m < MBlocks; ++m) {
                        xm::joint_matrix_load(sg, ma, sA_mp + (m * 8) * kKTile + sgi * 16, kKTile);
                        xm::joint_matrix_mad(sg, mc[m], ma, mb, mc[m]);
                    }

                    sycl::group_barrier(it.get_group());
                }

                // Store per-K-split accumulators into sC and reduce across the 8 K-splits.
#pragma unroll
                for (int m = 0; m < MBlocks; ++m) {
                    xm::joint_matrix_store(
                        sg, mc[m], sC_mp + sgi * (kMPad * kNTile) + (m * 8) * kNTile,
                        static_cast<std::size_t>(kNTile), xm::layout::row_major);
                }
                sycl::group_barrier(it.get_group());

                const int n_loc         = tid & 15;
                const int t_in_m        = tid >> 4;  // 0..7
                const std::int32_t row  = col0 + n_loc;
                const float rscale      = IsFp8 ? __bfloat162float(w_scales[row]) : 1.0f;

#pragma unroll
                for (int m = 0; m < MBlocks; ++m) {
                    const std::int32_t t = m * 8 + t_in_m;
                    if (t >= T) { continue; }
                    float sum = 0.0f;
                    const int cell = (m * 8 + t_in_m) * kNTile + n_loc;
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        sum += sC_ptr[ks * (kMPad * kNTile) + cell];
                    }
                    const float val = sum * rscale;
                    if (kind == LinearEpilogue::StoreBf16) {
                        static_cast<__nv_bfloat16*>(ep.out)[static_cast<std::size_t>(t) * n + row] =
                            __float2bfloat16_rn(val);
                    } else if (kind == LinearEpilogue::StoreF32) {
                        static_cast<float*>(ep.out)[static_cast<std::size_t>(t) * n + row] = val;
                    } else if (kind == LinearEpilogue::GrWrite) {
                        auto* X          = static_cast<float*>(ep.out);
                        const float* it_ = ep.inj + static_cast<std::size_t>(t) * 4;
                        const std::size_t x0 =
                            static_cast<std::size_t>(t) * 4 * static_cast<std::size_t>(n) + row;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            X[x0 + static_cast<std::size_t>(s) * n] =
                                sycl::fma(it_[s], val, X[x0 + static_cast<std::size_t>(s) * n]);
                        }
                    } else if (kind == LinearEpilogue::SharedScale) {
                        const float gate =
                            sigmoid_f(ep.gate_logit[static_cast<std::size_t>(t) * ep.gate_stride]);
                        static_cast<float*>(ep.out)[static_cast<std::size_t>(t) * n + row] =
                            gate * val;
                    } else if (kind == LinearEpilogue::SiluQuarter) {
                        static_cast<__nv_bfloat16*>(
                            ep.out)[static_cast<std::size_t>(t) * dims::kGrLowRankPadded + row] =
                            __float2bfloat16_rn(silu_f(val * 0.25f));
                    } else if (kind == LinearEpilogue::GrMix) {
                        // 16 consecutive N columns = 4 output d-channels x 4 streams (s = lane & 3).
                        // Reduce the 4 streams inside the same SG16 with 2 XOR shuffles (zero barrier).
                        const std::int32_t d_full = n >> 2;
                        const std::int32_t d      = row >> 2;
                        const int s               = n_loc & 3;
                        const float xv            = __bfloat162float(
                            ep.xn[static_cast<std::size_t>(t) * n +
                                  static_cast<std::size_t>(s) * d_full + d]);
                        float contrib = sigmoid_f(val) * xv;
                        contrib += sycl::permute_group_by_xor(sg, contrib, 1);
                        contrib += sycl::permute_group_by_xor(sg, contrib, 2);
                        if (s == 0) {
                            static_cast<__nv_bfloat16*>(
                                ep.out)[static_cast<std::size_t>(t) * d_full + d] =
                                __float2bfloat16_rn(0.25f * contrib);
                        }
                    }
                }
            });
    });
}

// Portable SG16 Intel XMX DPAS (8x16x16 BF16->FP32) kernel for T in [4, 16], SwiGLU epilogue.
// Tile: 16 gate + 16 up rows, K_tile=64 (8 SG16s = 2 branches [gate,up] x 4 K-splits of 16).
template <bool IsFp8, int MBlocks>
void launch_xmx_swiglu_n16_k64(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T,
                               std::int32_t n, std::int32_t k, const __nv_bfloat16* w_bf16,
                               const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                               const LinearEpilogueParams& ep) {
    constexpr int kWgSize  = 128;  // 8 SG16s: sgi=0..3 gate K-splits, sgi=4..7 up K-splits
    constexpr int kNTile   = 16;
    constexpr int kKTile   = 64;
    constexpr int kMPad    = MBlocks * 8;
    constexpr int kSBBlock = 264;
    const std::int32_t half = n / 2;
    const std::size_t wgs   = static_cast<std::size_t>(half / kNTile);
    auto* out               = static_cast<__nv_bfloat16*>(ep.out);

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<__nv_bfloat16, 1> sA(kMPad * kKTile, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> sB(8 * kSBBlock, cgh);
        sycl::local_accessor<float, 1> sC(8 * kMPad * kNTile, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(wgs * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg           = it.get_sub_group();
                const int tid     = static_cast<int>(it.get_local_linear_id());
                const int sgi     = tid >> 4;     // 0..7
                const int branch  = sgi >> 2;     // 0=gate, 1=up
                const int sg_k    = sgi & 3;      // 0..3 (16-elem K-slice within K_tile=64)
                const std::int32_t col0 =
                    static_cast<std::int32_t>(it.get_group_linear_id()) * kNTile;

                // B loading: 128 threads = 32 rows (16 gate + 16 up) x 4 K-slices of 16.
                const int b_row_idx = tid >> 2;   // 0..31
                const int b_br      = b_row_idx >> 4;  // 0=gate, 1=up
                const int b_nloc    = b_row_idx & 15;  // 0..15
                const int b_sgk     = tid & 3;         // 0..3
                const std::int32_t b_global_row = col0 + b_nloc + b_br * half;

                __nv_bfloat16* sA_ptr = &sA[0];
                __nv_bfloat16* sB_ptr = &sB[0];
                float* sC_ptr         = &sC[0];
                auto sA_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sA_ptr);
                auto sB_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sB_ptr);
                auto sC_mp = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                      sycl::access::decorated::no>(sC_ptr);

                xm::joint_matrix<sycl::sub_group, __nv_bfloat16, xm::use::a, 8, 16,
                                 xm::layout::row_major>
                    ma;
                xm::joint_matrix<sycl::sub_group, __nv_bfloat16, xm::use::b, 16, 16,
                                 xm::layout::ext_intel_packed>
                    mb;
                xm::joint_matrix<sycl::sub_group, float, xm::use::accumulator, 8, 16> mc[MBlocks];
#pragma unroll
                for (int m = 0; m < MBlocks; ++m) { xm::joint_matrix_fill(sg, mc[m], 0.0f); }

                const std::size_t w_row_off =
                    static_cast<std::size_t>(b_global_row) * static_cast<std::size_t>(k);

                for (std::int32_t k0 = 0; k0 < k; k0 += kKTile) {
                    // 1. Load A[0..MPad-1][k0..k0+63]: 64 threads load 8*64 = 512 bf16 (1 uint4 each).
#pragma unroll
                    for (int m = 0; m < MBlocks; ++m) {
                        if (tid < 64) {
                            const int a_rloc = tid >> 3;  // 0..7
                            const int a_c8   = tid & 7;   // 0..7
                            const std::int32_t tok = m * 8 + a_rloc;
                            sycl::uint4 av(0u, 0u, 0u, 0u);
                            if (tok < T) {
                                av = *reinterpret_cast<const sycl::uint4*>(
                                    x + static_cast<std::size_t>(tok) * k + k0 + a_c8 * 8);
                            }
                            *reinterpret_cast<sycl::uint4*>(sA_ptr + (m * 8 + a_rloc) * kKTile +
                                                            a_c8 * 8) = av;
                        }
                    }

                    // 2. Load & VNNI-pack B[gate/up][col0..col0+15][k0..k0+63].
                    __nv_bfloat16* sb_dst = sB_ptr + (b_br * 4 + b_sgk) * kSBBlock + b_nloc * 2;
                    if constexpr (IsFp8) {
                        const auto wc = *reinterpret_cast<const sycl::uint4*>(
                            w_codes + w_row_off + k0 + b_sgk * 16);
                        const std::uint32_t ww[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            *reinterpret_cast<std::uint32_t*>(sb_dst + (2 * g + 0) * 32) =
                                e4m3x2_to_bf16x2_u32(static_cast<std::uint16_t>(ww[g] & 0xFFFFu));
                            *reinterpret_cast<std::uint32_t*>(sb_dst + (2 * g + 1) * 32) =
                                e4m3x2_to_bf16x2_u32(static_cast<std::uint16_t>(ww[g] >> 16));
                        }
                    } else {
                        const auto w0 = *reinterpret_cast<const sycl::uint4*>(
                            w_bf16 + w_row_off + k0 + b_sgk * 16);
                        const auto w1 = *reinterpret_cast<const sycl::uint4*>(
                            w_bf16 + w_row_off + k0 + b_sgk * 16 + 8);
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 0 * 32) = w0.x();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 1 * 32) = w0.y();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 2 * 32) = w0.z();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 3 * 32) = w0.w();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 4 * 32) = w1.x();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 5 * 32) = w1.y();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 6 * 32) = w1.z();
                        *reinterpret_cast<std::uint32_t*>(sb_dst + 7 * 32) = w1.w();
                    }

                    sycl::group_barrier(it.get_group());

                    xm::joint_matrix_load(sg, mb, sB_mp + (branch * 4 + sg_k) * kSBBlock, 32);
#pragma unroll
                    for (int m = 0; m < MBlocks; ++m) {
                        xm::joint_matrix_load(sg, ma, sA_mp + (m * 8) * kKTile + sg_k * 16, kKTile);
                        xm::joint_matrix_mad(sg, mc[m], ma, mb, mc[m]);
                    }

                    sycl::group_barrier(it.get_group());
                }

#pragma unroll
                for (int m = 0; m < MBlocks; ++m) {
                    xm::joint_matrix_store(
                        sg, mc[m], sC_mp + sgi * (kMPad * kNTile) + (m * 8) * kNTile,
                        static_cast<std::size_t>(kNTile), xm::layout::row_major);
                }
                sycl::group_barrier(it.get_group());

                const int n_loc      = tid & 15;
                const int t_in_m     = tid >> 4;
                const std::int32_t j = col0 + n_loc;
                const float g_sc     = IsFp8 ? __bfloat162float(w_scales[j]) : 1.0f;
                const float u_sc     = IsFp8 ? __bfloat162float(w_scales[j + half]) : 1.0f;

#pragma unroll
                for (int m = 0; m < MBlocks; ++m) {
                    const std::int32_t t = m * 8 + t_in_m;
                    if (t >= T) { continue; }
                    const int cell = (m * 8 + t_in_m) * kNTile + n_loc;
                    float gsum = 0.0f, usum = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        gsum += sC_ptr[ks * (kMPad * kNTile) + cell];
                        usum += sC_ptr[(4 + ks) * (kMPad * kNTile) + cell];
                    }
                    out[static_cast<std::size_t>(t) * half + j] =
                        __float2bfloat16_rn(silu_f(gsum * g_sc) * (usum * u_sc));
                }
            });
    });
}

// Accumulate 4 FP8 weights (packed in uint32_t) against 4 BF16 activations (packed in uint2).
inline float fma_e4m3x4_bf16x4(std::uint32_t w4, sycl::uint2 x4, float acc) noexcept {
    const sycl::half2 h0 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 & 0xFFFFu));
    const sycl::half2 h1 = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 >> 16));
    float x0, x1, x2, x3;
    bf16x2_u32_to_f32(x4.x(), x0, x1);
    bf16x2_u32_to_f32(x4.y(), x2, x3);
    acc = sycl::fma(static_cast<float>(h0.x()), x0, acc);
    acc = sycl::fma(static_cast<float>(h0.y()), x1, acc);
    acc = sycl::fma(static_cast<float>(h1.x()), x2, acc);
    acc = sycl::fma(static_cast<float>(h1.y()), x3, acc);
    return acc;
}

// Accumulate 16 FP8 weights (uint4) against 16 BF16 activations (two uint4 loads) for T_STEP tokens.
template <int TM>
inline void acc_fp8x16_toks(sycl::uint4 wc, const __nv_bfloat16* x_base, std::int32_t k,
                            std::int32_t c, std::int32_t T, float (&acc)[TM]) noexcept {
    const std::uint32_t wwords[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
    // Decode 4 weights at a time to keep register pressure tiny even for TM=8/16.
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const std::uint32_t w4 = wwords[g];
        const sycl::half2 h0   = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 & 0xFFFFu));
        const sycl::half2 h1   = e4m3x2_to_half2(static_cast<std::uint16_t>(w4 >> 16));
        const float wf0 = static_cast<float>(h0.x());
        const float wf1 = static_cast<float>(h0.y());
        const float wf2 = static_cast<float>(h1.x());
        const float wf3 = static_cast<float>(h1.y());
        const std::int32_t cg = c + g * 4;
        if constexpr (TM <= 8) {
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const auto xv =
                    *reinterpret_cast<const sycl::uint2*>(x_base + static_cast<std::size_t>(t) * k + cg);
                float x0, x1, x2, x3;
                bf16x2_u32_to_f32(xv.x(), x0, x1);
                bf16x2_u32_to_f32(xv.y(), x2, x3);
                acc[t] = sycl::fma(wf0, x0, acc[t]);
                acc[t] = sycl::fma(wf1, x1, acc[t]);
                acc[t] = sycl::fma(wf2, x2, acc[t]);
                acc[t] = sycl::fma(wf3, x3, acc[t]);
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const auto xv =
                    *reinterpret_cast<const sycl::uint2*>(x_base + static_cast<std::size_t>(t) * k + cg);
                float x0, x1, x2, x3;
                bf16x2_u32_to_f32(xv.x(), x0, x1);
                bf16x2_u32_to_f32(xv.y(), x2, x3);
                acc[t] = sycl::fma(wf0, x0, acc[t]);
                acc[t] = sycl::fma(wf1, x1, acc[t]);
                acc[t] = sycl::fma(wf2, x2, acc[t]);
                acc[t] = sycl::fma(wf3, x3, acc[t]);
            }
        }
    }
}

// Accumulate 8 BF16 weights (uint4) against 8 BF16 activations (uint4) for T tokens.
template <int TM>
inline void acc_bf16x8_toks(sycl::uint4 wb, const __nv_bfloat16* x_base, std::int32_t k,
                            std::int32_t c, std::int32_t T, float (&acc)[TM]) noexcept {
    float wf[8];
    bf16x2_u32_to_f32(wb.x(), wf[0], wf[1]);
    bf16x2_u32_to_f32(wb.y(), wf[2], wf[3]);
    bf16x2_u32_to_f32(wb.z(), wf[4], wf[5]);
    bf16x2_u32_to_f32(wb.w(), wf[6], wf[7]);
    if constexpr (TM <= 8) {
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            const auto xv =
                *reinterpret_cast<const sycl::uint4*>(x_base + static_cast<std::size_t>(t) * k + c);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            bf16x2_u32_to_f32(xv.x(), x0, x1);
            bf16x2_u32_to_f32(xv.y(), x2, x3);
            bf16x2_u32_to_f32(xv.z(), x4, x5);
            bf16x2_u32_to_f32(xv.w(), x6, x7);
            acc[t] = sycl::fma(wf[0], x0, acc[t]);
            acc[t] = sycl::fma(wf[1], x1, acc[t]);
            acc[t] = sycl::fma(wf[2], x2, acc[t]);
            acc[t] = sycl::fma(wf[3], x3, acc[t]);
            acc[t] = sycl::fma(wf[4], x4, acc[t]);
            acc[t] = sycl::fma(wf[5], x5, acc[t]);
            acc[t] = sycl::fma(wf[6], x6, acc[t]);
            acc[t] = sycl::fma(wf[7], x7, acc[t]);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            const auto xv =
                *reinterpret_cast<const sycl::uint4*>(x_base + static_cast<std::size_t>(t) * k + c);
            float x0, x1, x2, x3, x4, x5, x6, x7;
            bf16x2_u32_to_f32(xv.x(), x0, x1);
            bf16x2_u32_to_f32(xv.y(), x2, x3);
            bf16x2_u32_to_f32(xv.z(), x4, x5);
            bf16x2_u32_to_f32(xv.w(), x6, x7);
            acc[t] = sycl::fma(wf[0], x0, acc[t]);
            acc[t] = sycl::fma(wf[1], x1, acc[t]);
            acc[t] = sycl::fma(wf[2], x2, acc[t]);
            acc[t] = sycl::fma(wf[3], x3, acc[t]);
            acc[t] = sycl::fma(wf[4], x4, acc[t]);
            acc[t] = sycl::fma(wf[5], x5, acc[t]);
            acc[t] = sycl::fma(wf[6], x6, acc[t]);
            acc[t] = sycl::fma(wf[7], x7, acc[t]);
        }
    }
}

template <int TM>
inline void write_rowwise_epilogue(const LinearEpilogueParams& ep, std::int32_t n, std::int32_t row,
                                   std::int32_t T, const float (&acc)[TM]) noexcept {
    const auto kind = ep.kind;
    const int lim   = (TM <= 8) ? TM : T;
    if (kind == LinearEpilogue::StoreBf16) {
        auto* out = static_cast<__nv_bfloat16*>(ep.out);
        for (int t = 0; t < lim; ++t) {
            out[static_cast<std::size_t>(t) * n + row] = __float2bfloat16_rn(acc[t]);
        }
    } else if (kind == LinearEpilogue::StoreF32) {
        auto* out = static_cast<float*>(ep.out);
        for (int t = 0; t < lim; ++t) { out[static_cast<std::size_t>(t) * n + row] = acc[t]; }
    } else if (kind == LinearEpilogue::GrWrite) {
        auto* X          = static_cast<float*>(ep.out);
        const float* inj = ep.inj;
        for (int t = 0; t < lim; ++t) {
            const std::size_t x0 = static_cast<std::size_t>(t) * 4 * static_cast<std::size_t>(n) + row;
            const float* inj_t   = inj + static_cast<std::size_t>(t) * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                X[x0 + static_cast<std::size_t>(s) * n] =
                    sycl::fma(inj_t[s], acc[t], X[x0 + static_cast<std::size_t>(s) * n]);
            }
        }
    } else if (kind == LinearEpilogue::SharedScale) {
        auto* out = static_cast<float*>(ep.out);
        for (int t = 0; t < lim; ++t) {
            const float gate = sigmoid_f(ep.gate_logit[static_cast<std::size_t>(t) * ep.gate_stride]);
            out[static_cast<std::size_t>(t) * n + row] = gate * acc[t];
        }
    } else if (kind == LinearEpilogue::SiluQuarter) {
        auto* out = static_cast<__nv_bfloat16*>(ep.out);
        for (int t = 0; t < lim; ++t) {
            out[static_cast<std::size_t>(t) * dims::kGrLowRankPadded + row] =
                __float2bfloat16_rn(silu_f(acc[t] * 0.25f));
        }
    }
}

// Vectorized SG16 row-wise Split-K GEMV: KSplit SG16s cooperate on each output row via SLM.
// Saturates all CUs/Xe-cores on small-N shapes (gr_down N=256, router N=257, gdn_ab N=32/64, etc.).
template <bool IsFp8, int TM, int KSplit, int RowsPerWg>
void launch_rowwise_ksplit(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T, std::int32_t n,
                           std::int32_t k, const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                           const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    constexpr int kSgsPerWg = RowsPerWg * KSplit;
    constexpr int kWgSize   = kSgsPerWg * kSgSize;
    constexpr int kElemsPerLane = IsFp8 ? 16 : 8;
    constexpr int kElemsPerSg   = kSgSize * kElemsPerLane; // 256 (FP8) or 128 (BF16)
    constexpr int kStepK        = KSplit * kElemsPerSg;
    const std::size_t wgs       = static_cast<std::size_t>(div_up_i(n, RowsPerWg));
    const int lim               = (TM <= 8) ? TM : T;

    if constexpr (KSplit == 1) {
        q.parallel_for(
            sycl::nd_range<1>(wgs * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg                = it.get_sub_group();
                const int lane         = static_cast<int>(sg.get_local_linear_id());
                const std::int32_t row =
                    static_cast<std::int32_t>(it.get_group_linear_id()) * RowsPerWg +
                    static_cast<std::int32_t>(sg.get_group_linear_id());
                if (row >= n) { return; }
                const float rscale     = IsFp8 ? __bfloat162float(w_scales[row]) : 1.0f;
                const std::size_t woff = static_cast<std::size_t>(row) * static_cast<std::size_t>(k);

                float acc[TM];
#pragma unroll
                for (int t = 0; t < TM; ++t) { acc[t] = 0.0f; }

                if constexpr (IsFp8) {
                    const std::uint8_t* wr = w_codes + woff;
                    for (std::int32_t c = lane * 16; c < k; c += kElemsPerSg) {
                        const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + c);
                        acc_fp8x16_toks<TM>(wc, x, k, c, T, acc);
                    }
                } else {
                    const __nv_bfloat16* wr = w_bf16 + woff;
                    for (std::int32_t c = lane * 8; c < k; c += kElemsPerSg) {
                        const auto wb = *reinterpret_cast<const sycl::uint4*>(wr + c);
                        acc_bf16x8_toks<TM>(wb, x, k, c, T, acc);
                    }
                }

                for (int t = 0; t < lim; ++t) { acc[t] = sg16_sum(sg, acc[t]) * rscale; }
                if (lane == 0) { write_rowwise_epilogue<TM>(ep, n, row, T, acc); }
            });
        return;
    }

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(RowsPerWg * KSplit * TM, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(wgs * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg               = it.get_sub_group();
                const int lane        = static_cast<int>(sg.get_local_linear_id());
                const int sg_id       = static_cast<int>(sg.get_group_linear_id());
                const int local_row   = sg_id / KSplit;
                const int ks          = sg_id - local_row * KSplit;
                const std::int32_t row =
                    static_cast<std::int32_t>(it.get_group_linear_id()) * RowsPerWg + local_row;

                float acc[TM];
#pragma unroll
                for (int t = 0; t < TM; ++t) { acc[t] = 0.0f; }

                if (row < n) {
                    const std::size_t woff =
                        static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
                    if constexpr (IsFp8) {
                        const std::uint8_t* wr = w_codes + woff;
                        for (std::int32_t c = ks * kElemsPerSg + lane * 16; c < k; c += kStepK) {
                            const auto wc = *reinterpret_cast<const sycl::uint4*>(wr + c);
                            acc_fp8x16_toks<TM>(wc, x, k, c, T, acc);
                        }
                    } else {
                        const __nv_bfloat16* wr = w_bf16 + woff;
                        for (std::int32_t c = ks * kElemsPerSg + lane * 8; c < k; c += kStepK) {
                            const auto wb = *reinterpret_cast<const sycl::uint4*>(wr + c);
                            acc_bf16x8_toks<TM>(wb, x, k, c, T, acc);
                        }
                    }
                    for (int t = 0; t < lim; ++t) { acc[t] = sg16_sum(sg, acc[t]); }
                    if (lane == 0) {
                        const int base = (local_row * KSplit + ks) * TM;
                        for (int t = 0; t < lim; ++t) { smem[base + t] = acc[t]; }
                    }
                }
                sycl::group_barrier(it.get_group());

                if (row < n && ks == 0 && lane == 0) {
                    const float rscale = IsFp8 ? __bfloat162float(w_scales[row]) : 1.0f;
                    float tot[TM];
                    for (int t = 0; t < lim; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (int kpart = 0; kpart < KSplit; ++kpart) {
                            s += smem[(local_row * KSplit + kpart) * TM + t];
                        }
                        tot[t] = s * rscale;
                    }
                    write_rowwise_epilogue<TM>(ep, n, row, T, tot);
                }
            });
    });
}

// T=1 multi-row SG16 GEMV: 2 output rows per SG16 sharing one activation load (large N >= 6144).
template <bool IsFp8>
void launch_rowwise_t1_2rows(sycl::queue& q, const __nv_bfloat16* x, std::int32_t n, std::int32_t k,
                             const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                             const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    constexpr int kSgsPerWg = 8;
    constexpr int kWgSize   = kSgsPerWg * kSgSize;
    constexpr int kRowsPerWg = kSgsPerWg * 2;
    const std::size_t wgs   = static_cast<std::size_t>(div_up_i(n, kRowsPerWg));

    q.parallel_for(
        sycl::nd_range<1>(wgs * kWgSize, kWgSize),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg                = it.get_sub_group();
            const int lane         = static_cast<int>(sg.get_local_linear_id());
            const std::int32_t r0  =
                static_cast<std::int32_t>(it.get_group_linear_id()) * kRowsPerWg +
                static_cast<std::int32_t>(sg.get_group_linear_id()) * 2;
            if (r0 >= n) { return; }
            const bool has_r1 = (r0 + 1 < n);
            const std::int32_t r1 = has_r1 ? (r0 + 1) : r0;

            float a0 = 0.0f, a1 = 0.0f;
            if constexpr (IsFp8) {
                const std::uint8_t* wr0 = w_codes + static_cast<std::size_t>(r0) * k;
                const std::uint8_t* wr1 = w_codes + static_cast<std::size_t>(r1) * k;
                for (std::int32_t c = lane * 16; c < k; c += 256) {
                    const auto x0 = *reinterpret_cast<const sycl::uint4*>(x + c);
                    const auto x1 = *reinterpret_cast<const sycl::uint4*>(x + c + 8);
                    const auto w0 = *reinterpret_cast<const sycl::uint4*>(wr0 + c);
                    const auto w1 = *reinterpret_cast<const sycl::uint4*>(wr1 + c);
                    a0 = fma_e4m3x4_bf16x4(w0.x(), sycl::uint2(x0.x(), x0.y()), a0);
                    a0 = fma_e4m3x4_bf16x4(w0.y(), sycl::uint2(x0.z(), x0.w()), a0);
                    a0 = fma_e4m3x4_bf16x4(w0.z(), sycl::uint2(x1.x(), x1.y()), a0);
                    a0 = fma_e4m3x4_bf16x4(w0.w(), sycl::uint2(x1.z(), x1.w()), a0);
                    a1 = fma_e4m3x4_bf16x4(w1.x(), sycl::uint2(x0.x(), x0.y()), a1);
                    a1 = fma_e4m3x4_bf16x4(w1.y(), sycl::uint2(x0.z(), x0.w()), a1);
                    a1 = fma_e4m3x4_bf16x4(w1.z(), sycl::uint2(x1.x(), x1.y()), a1);
                    a1 = fma_e4m3x4_bf16x4(w1.w(), sycl::uint2(x1.z(), x1.w()), a1);
                }
            } else {
                const __nv_bfloat16* wr0 = w_bf16 + static_cast<std::size_t>(r0) * k;
                const __nv_bfloat16* wr1 = w_bf16 + static_cast<std::size_t>(r1) * k;
                for (std::int32_t c = lane * 8; c < k; c += 128) {
                    const auto xv  = *reinterpret_cast<const sycl::uint4*>(x + c);
                    const auto w0v = *reinterpret_cast<const sycl::uint4*>(wr0 + c);
                    const auto w1v = *reinterpret_cast<const sycl::uint4*>(wr1 + c);
                    float xf[8];
                    bf16x2_u32_to_f32(xv.x(), xf[0], xf[1]);
                    bf16x2_u32_to_f32(xv.y(), xf[2], xf[3]);
                    bf16x2_u32_to_f32(xv.z(), xf[4], xf[5]);
                    bf16x2_u32_to_f32(xv.w(), xf[6], xf[7]);
                    float w0f[8], w1f[8];
                    bf16x2_u32_to_f32(w0v.x(), w0f[0], w0f[1]);
                    bf16x2_u32_to_f32(w0v.y(), w0f[2], w0f[3]);
                    bf16x2_u32_to_f32(w0v.z(), w0f[4], w0f[5]);
                    bf16x2_u32_to_f32(w0v.w(), w0f[6], w0f[7]);
                    bf16x2_u32_to_f32(w1v.x(), w1f[0], w1f[1]);
                    bf16x2_u32_to_f32(w1v.y(), w1f[2], w1f[3]);
                    bf16x2_u32_to_f32(w1v.z(), w1f[4], w1f[5]);
                    bf16x2_u32_to_f32(w1v.w(), w1f[6], w1f[7]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        a0 = sycl::fma(w0f[i], xf[i], a0);
                        a1 = sycl::fma(w1f[i], xf[i], a1);
                    }
                }
            }

            const float s0 = IsFp8 ? __bfloat162float(w_scales[r0]) : 1.0f;
            const float s1 = IsFp8 ? __bfloat162float(w_scales[r1]) : 1.0f;
            float v0[1] = {sg16_sum(sg, a0) * s0};
            float v1[1] = {sg16_sum(sg, a1) * s1};
            if (lane == 0) {
                write_rowwise_epilogue<1>(ep, n, r0, 1, v0);
                if (has_r1) { write_rowwise_epilogue<1>(ep, n, r1, 1, v1); }
            }
        });
}

// Fused SwiGLU GEMV: shares activation x across gate (j) and up (j+half) in one K-loop + optional KSplit.
template <bool IsFp8, int TM, int KSplit, int ChPerWg>
void launch_swiglu_gemv(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T, std::int32_t n,
                        std::int32_t k, const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                        const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    constexpr int kSgsPerWg     = ChPerWg * KSplit;
    constexpr int kWgSize       = kSgsPerWg * kSgSize;
    constexpr int kElemsPerLane = IsFp8 ? 16 : 8;
    constexpr int kElemsPerSg   = kSgSize * kElemsPerLane;
    constexpr int kStepK        = KSplit * kElemsPerSg;
    const std::int32_t half     = n / 2;
    const std::size_t wgs       = static_cast<std::size_t>(div_up_i(half, ChPerWg));
    auto* out                   = static_cast<__nv_bfloat16*>(ep.out);
    const int lim               = (TM <= 8) ? TM : T;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(KSplit > 1 ? (ChPerWg * KSplit * 2 * TM) : 1, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(wgs * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg             = it.get_sub_group();
                const int lane      = static_cast<int>(sg.get_local_linear_id());
                const int sg_id     = static_cast<int>(sg.get_group_linear_id());
                const int local_ch  = sg_id / KSplit;
                const int ks        = sg_id - local_ch * KSplit;
                const std::int32_t j =
                    static_cast<std::int32_t>(it.get_group_linear_id()) * ChPerWg + local_ch;

                float ag[TM], au[TM];
#pragma unroll
                for (int t = 0; t < TM; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

                if (j < half) {
                    const std::size_t og = static_cast<std::size_t>(j) * k;
                    const std::size_t ou = static_cast<std::size_t>(j + half) * k;
                    if constexpr (IsFp8) {
                        const std::uint8_t* wg_row = w_codes + og;
                        const std::uint8_t* wu_row = w_codes + ou;
                        for (std::int32_t c = ks * kElemsPerSg + lane * 16; c < k; c += kStepK) {
                            const auto wcg = *reinterpret_cast<const sycl::uint4*>(wg_row + c);
                            const auto wcu = *reinterpret_cast<const sycl::uint4*>(wu_row + c);
                            const std::uint32_t gw[4] = {wcg.x(), wcg.y(), wcg.z(), wcg.w()};
                            const std::uint32_t uw[4] = {wcu.x(), wcu.y(), wcu.z(), wcu.w()};
#pragma unroll
                            for (int g = 0; g < 4; ++g) {
                                const sycl::half2 gh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] & 0xFFFFu));
                                const sycl::half2 gh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(gw[g] >> 16));
                                const sycl::half2 uh0 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] & 0xFFFFu));
                                const sycl::half2 uh1 = e4m3x2_to_half2(static_cast<std::uint16_t>(uw[g] >> 16));
                                const float g0 = static_cast<float>(gh0.x()), g1 = static_cast<float>(gh0.y());
                                const float g2 = static_cast<float>(gh1.x()), g3 = static_cast<float>(gh1.y());
                                const float u0 = static_cast<float>(uh0.x()), u1 = static_cast<float>(uh0.y());
                                const float u2 = static_cast<float>(uh1.x()), u3 = static_cast<float>(uh1.y());
                                const std::int32_t cg = c + g * 4;
                                for (int t = 0; t < lim; ++t) {
                                    const auto xv = *reinterpret_cast<const sycl::uint2*>(
                                        x + static_cast<std::size_t>(t) * k + cg);
                                    float x0, x1, x2, x3;
                                    bf16x2_u32_to_f32(xv.x(), x0, x1);
                                    bf16x2_u32_to_f32(xv.y(), x2, x3);
                                    ag[t] = sycl::fma(g0, x0, sycl::fma(g1, x1, sycl::fma(g2, x2, sycl::fma(g3, x3, ag[t]))));
                                    au[t] = sycl::fma(u0, x0, sycl::fma(u1, x1, sycl::fma(u2, x2, sycl::fma(u3, x3, au[t]))));
                                }
                            }
                        }
                    } else {
                        const __nv_bfloat16* wg_row = w_bf16 + og;
                        const __nv_bfloat16* wu_row = w_bf16 + ou;
                        for (std::int32_t c = ks * kElemsPerSg + lane * 8; c < k; c += kStepK) {
                            const auto wbg = *reinterpret_cast<const sycl::uint4*>(wg_row + c);
                            const auto wbu = *reinterpret_cast<const sycl::uint4*>(wu_row + c);
                            acc_bf16x8_toks<TM>(wbg, x, k, c, T, ag);
                            acc_bf16x8_toks<TM>(wbu, x, k, c, T, au);
                        }
                    }
                    for (int t = 0; t < lim; ++t) {
                        ag[t] = sg16_sum(sg, ag[t]);
                        au[t] = sg16_sum(sg, au[t]);
                    }
                    if constexpr (KSplit == 1) {
                        if (lane == 0) {
                            const float sg_sc = IsFp8 ? __bfloat162float(w_scales[j]) : 1.0f;
                            const float su_sc = IsFp8 ? __bfloat162float(w_scales[j + half]) : 1.0f;
                            for (int t = 0; t < lim; ++t) {
                                out[static_cast<std::size_t>(t) * half + j] =
                                    __float2bfloat16_rn(silu_f(ag[t] * sg_sc) * (au[t] * su_sc));
                            }
                        }
                        return;
                    } else if (lane == 0) {
                        const int base = (local_ch * KSplit + ks) * 2 * TM;
                        for (int t = 0; t < lim; ++t) {
                            smem[base + t]      = ag[t];
                            smem[base + TM + t] = au[t];
                        }
                    }
                }
                if constexpr (KSplit > 1) {
                    sycl::group_barrier(it.get_group());
                    if (j < half && ks == 0 && lane == 0) {
                        const float sg_sc = IsFp8 ? __bfloat162float(w_scales[j]) : 1.0f;
                        const float su_sc = IsFp8 ? __bfloat162float(w_scales[j + half]) : 1.0f;
                        for (int t = 0; t < lim; ++t) {
                            float gsum = 0.0f, usum = 0.0f;
#pragma unroll
                            for (int kpart = 0; kpart < KSplit; ++kpart) {
                                const int base = (local_ch * KSplit + kpart) * 2 * TM;
                                gsum += smem[base + t];
                                usum += smem[base + TM + t];
                            }
                            out[static_cast<std::size_t>(t) * half + j] =
                                __float2bfloat16_rn(silu_f(gsum * sg_sc) * (usum * su_sc));
                        }
                    }
                }
            });
    });
}

// Fused GrMix GEMV (N=8192, K=256 -> d_full=2048): loads x ONCE and dots all 4 stream rows.
template <bool IsFp8, int TM>
void launch_grmix_gemv(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T, std::int32_t n,
                       std::int32_t k, const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                       const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    constexpr int kSgsPerWg = 8;
    constexpr int kWgSize   = kSgsPerWg * kSgSize;
    const std::int32_t d_full = n / 4;
    const std::size_t wgs     = static_cast<std::size_t>(div_up_i(d_full, kSgsPerWg));
    auto* out                 = static_cast<__nv_bfloat16*>(ep.out);
    const __nv_bfloat16* xn   = ep.xn;
    const int lim             = (TM <= 8) ? TM : T;

    q.parallel_for(
        sycl::nd_range<1>(wgs * kWgSize, kWgSize),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg              = it.get_sub_group();
            const int lane       = static_cast<int>(sg.get_local_linear_id());
            const std::int32_t d =
                static_cast<std::int32_t>(it.get_group_linear_id()) * kSgsPerWg +
                static_cast<std::int32_t>(sg.get_group_linear_id());
            if (d >= d_full) { return; }

            float acc[4][TM];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
#pragma unroll
                for (int t = 0; t < TM; ++t) { acc[s][t] = 0.0f; }
            }

            if constexpr (IsFp8) {
                const std::uint8_t* wr0 = w_codes + static_cast<std::size_t>(d * 4 + 0) * k;
                const std::uint8_t* wr1 = w_codes + static_cast<std::size_t>(d * 4 + 1) * k;
                const std::uint8_t* wr2 = w_codes + static_cast<std::size_t>(d * 4 + 2) * k;
                const std::uint8_t* wr3 = w_codes + static_cast<std::size_t>(d * 4 + 3) * k;
                for (std::int32_t c = lane * 16; c < k; c += 256) {
                    const auto w0 = *reinterpret_cast<const sycl::uint4*>(wr0 + c);
                    const auto w1 = *reinterpret_cast<const sycl::uint4*>(wr1 + c);
                    const auto w2 = *reinterpret_cast<const sycl::uint4*>(wr2 + c);
                    const auto w3 = *reinterpret_cast<const sycl::uint4*>(wr3 + c);
                    for (int t = 0; t < lim; ++t) {
                        const auto x0 = *reinterpret_cast<const sycl::uint4*>(
                            x + static_cast<std::size_t>(t) * k + c);
                        const auto x1 = *reinterpret_cast<const sycl::uint4*>(
                            x + static_cast<std::size_t>(t) * k + c + 8);
                        const sycl::uint2 xp[4] = {
                            sycl::uint2(x0.x(), x0.y()), sycl::uint2(x0.z(), x0.w()),
                            sycl::uint2(x1.x(), x1.y()), sycl::uint2(x1.z(), x1.w())};
                        acc[0][t] = fma_e4m3x4_bf16x4(w0.x(), xp[0], acc[0][t]);
                        acc[0][t] = fma_e4m3x4_bf16x4(w0.y(), xp[1], acc[0][t]);
                        acc[0][t] = fma_e4m3x4_bf16x4(w0.z(), xp[2], acc[0][t]);
                        acc[0][t] = fma_e4m3x4_bf16x4(w0.w(), xp[3], acc[0][t]);
                        acc[1][t] = fma_e4m3x4_bf16x4(w1.x(), xp[0], acc[1][t]);
                        acc[1][t] = fma_e4m3x4_bf16x4(w1.y(), xp[1], acc[1][t]);
                        acc[1][t] = fma_e4m3x4_bf16x4(w1.z(), xp[2], acc[1][t]);
                        acc[1][t] = fma_e4m3x4_bf16x4(w1.w(), xp[3], acc[1][t]);
                        acc[2][t] = fma_e4m3x4_bf16x4(w2.x(), xp[0], acc[2][t]);
                        acc[2][t] = fma_e4m3x4_bf16x4(w2.y(), xp[1], acc[2][t]);
                        acc[2][t] = fma_e4m3x4_bf16x4(w2.z(), xp[2], acc[2][t]);
                        acc[2][t] = fma_e4m3x4_bf16x4(w2.w(), xp[3], acc[2][t]);
                        acc[3][t] = fma_e4m3x4_bf16x4(w3.x(), xp[0], acc[3][t]);
                        acc[3][t] = fma_e4m3x4_bf16x4(w3.y(), xp[1], acc[3][t]);
                        acc[3][t] = fma_e4m3x4_bf16x4(w3.z(), xp[2], acc[3][t]);
                        acc[3][t] = fma_e4m3x4_bf16x4(w3.w(), xp[3], acc[3][t]);
                    }
                }
            } else {
                for (int s = 0; s < 4; ++s) {
                    const __nv_bfloat16* wr = w_bf16 + static_cast<std::size_t>(d * 4 + s) * k;
                    for (std::int32_t c = lane * 8; c < k; c += 128) {
                        const auto wb = *reinterpret_cast<const sycl::uint4*>(wr + c);
                        acc_bf16x8_toks<TM>(wb, x, k, c, T, acc[s]);
                    }
                }
            }

            float sum[TM];
#pragma unroll
            for (int t = 0; t < TM; ++t) { sum[t] = 0.0f; }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float rscale = IsFp8 ? __bfloat162float(w_scales[d * 4 + s]) : 1.0f;
                for (int t = 0; t < lim; ++t) {
                    const float a = sg16_sum(sg, acc[s][t]) * rscale;
                    if (lane == 0) {
                        const float xv = __bfloat162float(
                            xn[static_cast<std::size_t>(t) * n + static_cast<std::size_t>(s) * d_full + d]);
                        sum[t] = sycl::fma(sigmoid_f(a), xv, sum[t]);
                    }
                }
            }
            if (lane == 0) {
                for (int t = 0; t < lim; ++t) {
                    out[static_cast<std::size_t>(t) * d_full + d] = __float2bfloat16_rn(0.25f * sum[t]);
                }
            }
        });
}

// Dispatch vectorized Split-K SG16 GEMV specialized on compile-time TM in {1,2,3,4,5,6,7,8,16}.
// Split-K / RowsPerWg thresholds tuned from T=1..16 per-shape sweep on Intel Arc Pro B70.
template <bool IsFp8, int TM>
void dispatch_sg16_gemv_tm(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T, std::int32_t n,
                           std::int32_t k, const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                           const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    const auto kind = ep.kind;
    if (kind == LinearEpilogue::SwiGlu) {
        const std::int32_t half = n / 2;
        if (half <= 256 && k >= 1024) {
            if constexpr (TM <= 6) {
                launch_swiglu_gemv<IsFp8, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else if constexpr (TM <= 8) {
                launch_swiglu_gemv<IsFp8, TM, 4, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_swiglu_gemv<IsFp8, TM, 8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
        } else if (half <= 512 && k >= 1024) {
            if constexpr (TM <= 8) {
                launch_swiglu_gemv<IsFp8, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_swiglu_gemv<IsFp8, TM, 4, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
        } else if (TM >= 4 && k >= 1024) {
            launch_swiglu_gemv<IsFp8, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        } else {
            launch_swiglu_gemv<IsFp8, TM, 1, 8>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        }
        return;
    }
    if (kind == LinearEpilogue::GrMix) {
        launch_grmix_gemv<IsFp8, TM>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        return;
    }

    // At T=1, 2-rows/SG16 beats Split-K for all FP8 shapes with N>=2048 and K>=256.
    if constexpr (TM == 1) {
        if constexpr (IsFp8) {
            if (n >= 2048 && (n % 2) == 0 && k >= 256) {
                launch_rowwise_t1_2rows<true>(q, x, n, k, w_bf16, w_codes, w_scales, ep);
                return;
            }
        } else if (n >= 6144 && (n % 2) == 0 && k >= 512) {
            launch_rowwise_t1_2rows<false>(q, x, n, k, w_bf16, w_codes, w_scales, ep);
            return;
        }
    }

    // Row-wise epilogues: per-shape Split-K chosen from T=1..16 sweep data.
    if constexpr (!IsFp8) {
        if (n <= 128 && k >= 2048) {
            launch_rowwise_ksplit<false, TM, 16, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            return;
        }
    } else {
        // FP8 small-N, large-K (e.g. gr_down 256x8192): KSplit=16 wins T<=6, KSplit=4 wins T=7..8.
        if (n <= 512 && k >= 4096) {
            if constexpr (TM <= 6) {
                launch_rowwise_ksplit<true, TM, 16, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else if constexpr (TM <= 8) {
                launch_rowwise_ksplit<true, TM, 4, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_rowwise_ksplit<true, TM, 8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
            return;
        }
    }
    if (n <= 512 && k >= 2048) {
        launch_rowwise_ksplit<IsFp8, TM, 8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        return;
    }
    if (n <= 1024 && k >= 1024) {
        if constexpr (!IsFp8) {
            launch_rowwise_ksplit<false, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        } else {
            launch_rowwise_ksplit<true, TM, 4, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        }
        return;
    }
    if (n == 2048 && k >= 4096) {
        // gdn_out/qsa_o TP1 (2048x4096): ks1_r8 beats ks2_r4 across T=2..5.
        launch_rowwise_ksplit<IsFp8, TM, 1, 8>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        return;
    }
    if (n == 2048 && k >= 2048) {
        // gdn_out/qsa_o TP2 (2048x2048): ks1_r8 wins T=2, ks2_r4 wins T=3..5.
        if constexpr (TM <= 2) {
            launch_rowwise_ksplit<IsFp8, TM, 1, 8>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        } else {
            launch_rowwise_ksplit<IsFp8, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        }
        return;
    }
    if (n >= 4096 && n <= 9216 && k == 2048 && TM >= 3) {
        // qsa_qkv (4608/9216) & gdn_qkvz_tp2 (6144): ks2_r4 beats ks1_r8 for T=3..6.
        launch_rowwise_ksplit<IsFp8, TM, 2, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
        return;
    }
    launch_rowwise_ksplit<IsFp8, TM, 1, 8>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
}

// Per-shape XMX DPAS minimum token count derived from T=1..16 sweep + cold-GDDR6 profile validation.
inline std::int32_t xmx_rowwise_min_tokens(bool is_fp8, std::int32_t n, std::int32_t k) noexcept {
    if ((n % 16) != 0 || (k % 128) != 0) { return 999; }
    if (!is_fp8) {
        if (n >= 640 && n < 2048) { return 12; }  // qsa_idx_qk (640x2048 BF16)
        if (n < 2048) { return 999; }
    }
    if (n < 2048) { return 999; }               // gr_down (256x8192), gdn_ab: Split-K always faster
    if (n == 2048 && k == 4096) { return 6; }   // gdn_out/qsa_o TP1: ks1_r8 beats XMX at T=4..5 (-59 us)
    if (n == 9216 && k == 2048) { return 6; }   // qsa_qkv TP1: ks2_r4 beats XMX at T=4..5
    return 4;                                   // lm_head, gdn_qkvz, TP2 out/qkv, shared_dn: XMX at T>=4
}

// Fast vectorized Split-K SG16 GEMV / XMX DPAS for T <= 16 (handles both BF16 and FP8-row weights, all 7 epilogues).
template <bool IsFp8>
void launch_sg16_gemv(sycl::queue& q, const __nv_bfloat16* x, std::int32_t T, std::int32_t n,
                      std::int32_t k, const __nv_bfloat16* w_bf16, const std::uint8_t* w_codes,
                      const __nv_bfloat16* w_scales, const LinearEpilogueParams& ep) {
    if (ep.kind == LinearEpilogue::SwiGlu) {
        const std::int32_t half = n / 2;
        // SwiGLU XMX wins at T>=8 for large half (e.g. dflash_mlp_up half=6144); Split-K wins T<=7.
        if (T >= 8 && half >= 1024 && (half % 16) == 0 && (k % 64) == 0) {
            if (T <= 8) {
                launch_xmx_swiglu_n16_k64<IsFp8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_xmx_swiglu_n16_k64<IsFp8, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
            return;
        }
    } else if (ep.kind == LinearEpilogue::GrMix) {
        if (T >= 3 && (n % 16) == 0 && (k % 128) == 0) {
            if (T <= 8) {
                launch_xmx_rowwise_n16_k128<IsFp8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_xmx_rowwise_n16_k128<IsFp8, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
            return;
        }
    } else {
        if (T >= xmx_rowwise_min_tokens(IsFp8, n, k)) {
            if (T <= 8) {
                launch_xmx_rowwise_n16_k128<IsFp8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            } else {
                launch_xmx_rowwise_n16_k128<IsFp8, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep);
            }
            return;
        }
    }
    switch (T) {
    case 1: dispatch_sg16_gemv_tm<IsFp8, 1>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 2: dispatch_sg16_gemv_tm<IsFp8, 2>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 3: dispatch_sg16_gemv_tm<IsFp8, 3>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 4: dispatch_sg16_gemv_tm<IsFp8, 4>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 5: dispatch_sg16_gemv_tm<IsFp8, 5>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 6: dispatch_sg16_gemv_tm<IsFp8, 6>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 7: dispatch_sg16_gemv_tm<IsFp8, 7>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    case 8: dispatch_sg16_gemv_tm<IsFp8, 8>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    default: dispatch_sg16_gemv_tm<IsFp8, 16>(q, x, T, n, k, w_bf16, w_codes, w_scales, ep); return;
    }
}

void dequant_fp8_rows_to_bf16(sycl::queue& q, const std::uint8_t* codes,
                              const __nv_bfloat16* scales, __nv_bfloat16* dst,
                              std::int32_t row0, std::int32_t n_tile, std::int32_t k) {
    // Vectorized 16-FP8 -> 16-BF16 per thread (k is always a multiple of 256).
    const std::int32_t k16  = k / 16;
    const std::size_t total = static_cast<std::size_t>(n_tile) * static_cast<std::size_t>(k16);
    const std::size_t wg    = 256;
    const std::size_t glob  = ((total + wg - 1) / wg) * wg;
    q.parallel_for(
        sycl::nd_range<1>(glob, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const std::size_t idx = it.get_global_linear_id();
            if (idx >= total) { return; }
            const std::int32_t r   = static_cast<std::int32_t>(idx / static_cast<std::size_t>(k16));
            const std::int32_t c16 = static_cast<std::int32_t>(idx - static_cast<std::size_t>(r) * k16);
            const std::int32_t gr  = row0 + r;
            const float sc         = __bfloat162float(scales[gr]);
            const auto wc = *reinterpret_cast<const sycl::uint4*>(
                codes + static_cast<std::size_t>(gr) * k + c16 * 16);
            const std::uint32_t wwords[4] = {wc.x(), wc.y(), wc.z(), wc.w()};
            alignas(16) __nv_bfloat16 out_buf[16];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const sycl::half2 h0 = e4m3x2_to_half2(static_cast<std::uint16_t>(wwords[g] & 0xFFFFu));
                const sycl::half2 h1 = e4m3x2_to_half2(static_cast<std::uint16_t>(wwords[g] >> 16));
                out_buf[g * 4 + 0]   = __float2bfloat16_rn(static_cast<float>(h0.x()) * sc);
                out_buf[g * 4 + 1]   = __float2bfloat16_rn(static_cast<float>(h0.y()) * sc);
                out_buf[g * 4 + 2]   = __float2bfloat16_rn(static_cast<float>(h1.x()) * sc);
                out_buf[g * 4 + 3]   = __float2bfloat16_rn(static_cast<float>(h1.y()) * sc);
            }
            __nv_bfloat16* out_ptr = dst + static_cast<std::size_t>(r) * k + c16 * 16;
            *reinterpret_cast<sycl::uint4*>(out_ptr) = *reinterpret_cast<const sycl::uint4*>(out_buf);
            *reinterpret_cast<sycl::uint4*>(out_ptr + 8) =
                *reinterpret_cast<const sycl::uint4*>(out_buf + 8);
        });
}

} // namespace

const char* linear_epilogue_name(LinearEpilogue epilogue) {
    switch (epilogue) {
    case LinearEpilogue::StoreBf16: return "StoreBf16";
    case LinearEpilogue::StoreF32: return "StoreF32";
    case LinearEpilogue::GrWrite: return "GrWrite";
    case LinearEpilogue::SwiGlu: return "SwiGlu";
    case LinearEpilogue::SharedScale: return "SharedScale";
    case LinearEpilogue::SiluQuarter: return "SiluQuarter";
    case LinearEpilogue::GrMix: return "GrMix";
    }
    return "?";
}

bool linear_fp8_registered(std::int32_t n, std::int32_t k, LinearEpilogue epilogue) {
    return find_fp8(n, k, epilogue) != nullptr;
}

std::int32_t linear_fp8_a8_min_tokens(std::int32_t n, std::int32_t k) {
    if (!find_fp8_nk(n, k)) {
        throw std::invalid_argument("linear_fp8: unregistered shape N=" + std::to_string(n) +
                                    " K=" + std::to_string(k));
    }
    return std::numeric_limits<std::int32_t>::max();
}

bool linear_fp8_has_a8(std::int32_t n, std::int32_t k) {
    if (!find_fp8_nk(n, k)) {
        throw std::invalid_argument("linear_fp8: unregistered shape N=" + std::to_string(n) +
                                    " K=" + std::to_string(k));
    }
    return false;
}

std::size_t linear_fp8_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t max_tokens) {
    if (max_tokens <= 0) { throw std::invalid_argument("linear_fp8_workspace_bytes: max_tokens <= 0"); }
    if (!find_fp8_nk(n, k)) {
        throw std::invalid_argument("linear_fp8: unregistered shape N=" + std::to_string(n) +
                                    " K=" + std::to_string(k));
    }
    return 0;
}

void linear_fp8(const __nv_bfloat16* x, std::int32_t tokens, const Fp8RowWeight& weight,
                const LinearEpilogueParams& epilogue, void*, std::size_t, cudaStream_t stream,
                Fp8LinearPath path) {
    const auto* shape = find_fp8(weight.n, weight.k, epilogue.kind);
    if (!shape) {
        const auto* any = find_fp8_nk(weight.n, weight.k);
        if (!any) {
            throw std::invalid_argument("linear_fp8: unregistered shape N=" +
                                        std::to_string(weight.n) + " K=" + std::to_string(weight.k));
        }
        throw std::invalid_argument(std::string("linear_fp8: N=") + std::to_string(weight.n) +
                                    " K=" + std::to_string(weight.k) + " is registered with " +
                                    linear_epilogue_name(any->epilogue) + ", not " +
                                    linear_epilogue_name(epilogue.kind));
    }
    if (tokens <= 0) { throw std::invalid_argument("linear_fp8: tokens must be positive"); }
    if (!x || !weight.codes || !weight.scales) {
        throw std::invalid_argument("linear_fp8: null input or weight");
    }
    if (!aligned(x, 16) || !aligned(weight.codes, 16) || !aligned(weight.scales, 4)) {
        throw std::invalid_argument("linear_fp8: misaligned input or weight");
    }
    if (path == Fp8LinearPath::A8) {
        throw std::invalid_argument("linear_fp8: A8 path not supported on SYCL (use Auto/A16)");
    }
    detail::require_epilogue_pointers(epilogue);

    auto& q = sycl_rt::queue(stream);
    if (tokens <= kLinearBf16GemvMaxTokens) {
        launch_sg16_gemv<true>(q, x, tokens, weight.n, weight.k, nullptr, weight.codes,
                               weight.scales, epilogue);
        return;
    }

    // Prefill (T > 16): chunked FP8->BF16 dequant + oneMKL BF16 XMX GEMM + fused epilogue.
    const int dev            = sycl_rt::stream_device(stream);
    const bool must_be_full  = (epilogue.kind == LinearEpilogue::SwiGlu);
    const std::int32_t tile_n = must_be_full ? weight.n : std::min<std::int32_t>(weight.n, 4096);
    auto& sc = get_fp8_scratch(dev, static_cast<std::size_t>(tile_n) * weight.k,
                               static_cast<std::size_t>(tokens) * tile_n);

    for (std::int32_t col0 = 0; col0 < weight.n; col0 += tile_n) {
        const std::int32_t nt = std::min<std::int32_t>(tile_n, weight.n - col0);
        dequant_fp8_rows_to_bf16(q, weight.codes, weight.scales, sc.w_bf16, col0, nt, weight.k);
        onemkl_bf16_gemm_f32(q, x, sc.w_bf16, sc.acc_f32, tokens, nt, weight.k);
        launch_epilogue_tile(q, sc.acc_f32, tokens, weight.n, col0, nt, epilogue);
    }
}

bool linear_bf16_registered(std::int32_t n, std::int32_t k, LinearEpilogue epilogue) {
    return find_bf16(n, k, epilogue) != nullptr;
}

std::size_t linear_bf16_workspace_bytes(std::int32_t n, std::int32_t k, LinearEpilogue epilogue,
                                        std::int32_t max_tokens) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("linear_bf16_workspace_bytes: max_tokens <= 0");
    }
    if (!find_bf16(n, k, epilogue)) {
        throw std::invalid_argument(std::string("linear_bf16: unregistered N=") +
                                    std::to_string(n) + " K=" + std::to_string(k) + " " +
                                    linear_epilogue_name(epilogue));
    }
    if (max_tokens <= kLinearBf16GemvMaxTokens) { return 0; }
    if (epilogue == LinearEpilogue::StoreBf16 || epilogue == LinearEpilogue::StoreF32) {
        return 256;
    }
    return align256(static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(n) *
                    sizeof(float));
}

void linear_bf16(const __nv_bfloat16* x, std::int32_t tokens, const Bf16Weight& weight,
                 const LinearEpilogueParams& epilogue, CublasLtContext*, void* workspace,
                 std::size_t workspace_bytes, cudaStream_t stream) {
    if (!find_bf16(weight.n, weight.k, epilogue.kind)) {
        throw std::invalid_argument(std::string("linear_bf16: unregistered N=") +
                                    std::to_string(weight.n) + " K=" + std::to_string(weight.k) +
                                    " " + linear_epilogue_name(epilogue.kind));
    }
    if (tokens <= 0) { throw std::invalid_argument("linear_bf16: tokens must be positive"); }
    if (!x || !weight.data) { throw std::invalid_argument("linear_bf16: null input or weight"); }
    if (!aligned(x, 16) || !aligned(weight.data, 16)) {
        throw std::invalid_argument("linear_bf16: misaligned input or weight");
    }
    detail::require_epilogue_pointers(epilogue);

    auto& q = sycl_rt::queue(stream);
    if (tokens <= kLinearBf16GemvMaxTokens) {
        launch_sg16_gemv<false>(q, x, tokens, weight.n, weight.k, weight.data, nullptr, nullptr,
                                epilogue);
        return;
    }

    if (epilogue.kind == LinearEpilogue::StoreBf16) {
        onemkl_bf16_gemm_bf16(q, x, weight.data, static_cast<__nv_bfloat16*>(epilogue.out), tokens,
                              weight.n, weight.k);
        return;
    }
    if (epilogue.kind == LinearEpilogue::StoreF32) {
        onemkl_bf16_gemm_f32(q, x, weight.data, static_cast<float*>(epilogue.out), tokens, weight.n,
                             weight.k);
        return;
    }
    const std::size_t need = linear_bf16_workspace_bytes(weight.n, weight.k, epilogue.kind, tokens);
    if (!workspace || workspace_bytes < need || !aligned(workspace, 256)) {
        throw std::invalid_argument("linear_bf16: workspace missing, too small or misaligned");
    }
    auto* acc = static_cast<float*>(workspace);
    onemkl_bf16_gemm_f32(q, x, weight.data, acc, tokens, weight.n, weight.k);
    launch_epilogue_tile(q, acc, tokens, weight.n, 0, weight.n, epilogue);
}

// ---------------------------------------------------------------- startup weight quantization

void quantize_bf16_to_fp8_row(const __nv_bfloat16* src, std::int32_t n, std::int32_t k,
                              std::uint8_t* codes, __nv_bfloat16* scales, cudaStream_t stream) {
    if (n <= 0 || k <= 0) { return; }
    constexpr float kFp8Max = 448.0f;
    constexpr int kSgsPerWg = 8;
    constexpr int kWgSize   = kSgsPerWg * kSgSize;
    const std::size_t wgs   = static_cast<std::size_t>(div_up_i(n, kSgsPerWg));
    auto& q                 = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(wgs * kWgSize, kWgSize),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg                = it.get_sub_group();
            const int lane         = static_cast<int>(sg.get_local_linear_id());
            const std::int32_t row =
                static_cast<std::int32_t>(it.get_group_linear_id()) * kSgsPerWg +
                static_cast<std::int32_t>(sg.get_group_linear_id());
            if (row >= n) { return; }
            const __nv_bfloat16* in = src + static_cast<std::size_t>(row) * k;
            float amax              = 0.0f;
            for (std::int32_t c = lane; c < k; c += kSgSize) {
                amax = sycl::fmax(amax, sycl::fabs(__bfloat162float(in[c])));
            }
            amax = sg16_max(sg, amax);
            const __nv_bfloat16 scale_bf16 = __float2bfloat16_rn(amax > 0.0f ? amax / kFp8Max : 1.0f);
            float scale_f                  = __bfloat162float(scale_bf16);
            if (scale_f == 0.0f) { scale_f = 1.0e-30f; }
            const float inv_scale = 1.0f / scale_f;
            if (lane == 0) {
                scales[row] = amax > 0.0f ? scale_bf16 : __float2bfloat16_rn(0.0f);
            }
            std::uint8_t* out = codes + static_cast<std::size_t>(row) * k;
            for (std::int32_t c = lane; c < k; c += kSgSize) {
                const __nv_fp8_e4m3 e(__bfloat162float(in[c]) * inv_scale);
                out[c] = e.__x;
            }
        });
}

void quantize_bf16_to_nvfp4_experts(const __nv_bfloat16* src, std::int32_t experts, std::int32_t n,
                                    std::int32_t k, bool interleave_gate_up, std::uint8_t* codes,
                                    std::uint8_t* scales, float* factors, cudaStream_t stream) {
    if (experts <= 0 || n <= 0 || k <= 0) { return; }
    constexpr float kFp8Max = 448.0f;
    constexpr float kFp4Max = 6.0f;
    constexpr int kWgSize   = 256;
    constexpr int kNumSgs   = kWgSize / kSgSize; // 16
    auto& q                 = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_max(kNumSgs, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(experts) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t e = static_cast<std::int32_t>(it.get_group_linear_id());
                const int tid        = static_cast<int>(it.get_local_linear_id());
                auto sg              = it.get_sub_group();
                const int sg_id      = static_cast<int>(sg.get_group_linear_id());
                const int lane       = static_cast<int>(sg.get_local_linear_id());
                const std::int64_t elems  = static_cast<std::int64_t>(n) * k;
                const __nv_bfloat16* base = src + static_cast<std::int64_t>(e) * elems;

                float lmax = 0.0f;
                for (std::int64_t i = tid; i < elems; i += kWgSize) {
                    lmax = sycl::fmax(lmax, sycl::fabs(__bfloat162float(base[i])));
                }
                lmax = sg16_max(sg, lmax);
                if (lane == 0) { s_max[sg_id] = lmax; }
                sycl::group_barrier(it.get_group());
                float amax = 0.0f;
                for (int s = 0; s < kNumSgs; ++s) { amax = sycl::fmax(amax, s_max[s]); }
                const float factor = amax > 0.0f ? (amax / (kFp4Max * kFp8Max)) : 1.0f;
                if (tid == 0) { factors[e] = factor; }

                const std::int32_t bpr          = k / 16;
                const std::int64_t total_blocks = static_cast<std::int64_t>(n) * bpr;
                const std::int32_t half_n       = n / 2;
                std::uint8_t* c_base            = codes + static_cast<std::int64_t>(e) * n * (k / 2);
                std::uint8_t* s_base            = scales + static_cast<std::int64_t>(e) * n * bpr;
                for (std::int64_t blk = tid; blk < total_blocks; blk += kWgSize) {
                    const std::int32_t src_row = static_cast<std::int32_t>(blk / bpr);
                    const std::int32_t b       = static_cast<std::int32_t>(blk - static_cast<std::int64_t>(src_row) * bpr);
                    const std::int32_t dst_row =
                        interleave_gate_up
                            ? (src_row < half_n ? 2 * src_row : 2 * (src_row - half_n) + 1)
                            : src_row;
                    const __nv_bfloat16* row_in = base + static_cast<std::int64_t>(src_row) * k + b * 16;
                    float vals[16];
                    float bmax = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        vals[i] = __bfloat162float(row_in[i]);
                        bmax    = sycl::fmax(bmax, sycl::fabs(vals[i]));
                    }
                    const float raw_s = (bmax > 0.0f && factor > 0.0f) ? (bmax / (kFp4Max * factor)) : 0.0f;
                    const __nv_fp8_e4m3 s_fp8(raw_s);
                    s_base[static_cast<std::int64_t>(dst_row) * bpr + b] = s_fp8.__x;
                    const float eff_s = static_cast<float>(s_fp8) * factor;
                    const float inv   = eff_s > 0.0f ? (1.0f / eff_s) : 0.0f;
                    std::uint8_t* c_dst = c_base + static_cast<std::int64_t>(dst_row) * (k / 2) + b * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        c_dst[i] = e2m1_quant_pair(vals[2 * i] * inv, vals[2 * i + 1] * inv);
                    }
                }
            });
    });
}

void quantize_fp8_block128_to_nvfp4_experts(const std::uint8_t* src_codes,
                                            const float* src_scale_inv, std::int32_t experts,
                                            std::int32_t n, std::int32_t k,
                                            std::int32_t dst_row_stride,
                                            std::int32_t dst_row_offset, std::uint8_t* codes,
                                            std::uint8_t* scales, float* factors,
                                            cudaStream_t stream) {
    if (experts <= 0 || n <= 0 || k <= 0) { return; }
    constexpr float kFp8Max = 448.0f;
    constexpr float kFp4Max = 6.0f;
    constexpr int kWgSize   = 256;
    constexpr int kNumSgs   = kWgSize / kSgSize;
    auto& q                 = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_max(kNumSgs, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(experts) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t e = static_cast<std::int32_t>(it.get_group_linear_id());
                const int tid        = static_cast<int>(it.get_local_linear_id());
                auto sg              = it.get_sub_group();
                const int sg_id      = static_cast<int>(sg.get_group_linear_id());
                const int lane       = static_cast<int>(sg.get_local_linear_id());

                const std::int32_t srows  = n / 128;
                const std::int32_t scols  = k / 128;
                const std::int64_t elems  = static_cast<std::int64_t>(n) * k;
                const std::uint8_t* c_in  = src_codes + static_cast<std::int64_t>(e) * elems;
                const float* s_in         = src_scale_inv + static_cast<std::int64_t>(e) * srows * scols;

                float lmax = 0.0f;
                for (std::int64_t i = tid; i < elems; i += kWgSize) {
                    const std::int32_t r = static_cast<std::int32_t>(i / k);
                    const std::int32_t c = static_cast<std::int32_t>(i - static_cast<std::int64_t>(r) * k);
                    const float val      = e4m3_to_float(c_in[i]) * s_in[(r / 128) * scols + (c / 128)];
                    lmax                 = sycl::fmax(lmax, sycl::fabs(val));
                }
                lmax = sg16_max(sg, lmax);
                if (lane == 0) { s_max[sg_id] = lmax; }
                sycl::group_barrier(it.get_group());
                float amax = 0.0f;
                for (int s = 0; s < kNumSgs; ++s) { amax = sycl::fmax(amax, s_max[s]); }
                const float factor = amax > 0.0f ? (amax / (kFp4Max * kFp8Max)) : 1.0f;
                if (tid == 0) { factors[e] = factor; }

                const std::int32_t bpr          = k / 16;
                const std::int32_t dst_n        = n * dst_row_stride;
                const std::int64_t total_blocks = static_cast<std::int64_t>(n) * bpr;
                std::uint8_t* c_base = codes + static_cast<std::int64_t>(e) * dst_n * (k / 2);
                std::uint8_t* s_base = scales + static_cast<std::int64_t>(e) * dst_n * bpr;
                for (std::int64_t blk = tid; blk < total_blocks; blk += kWgSize) {
                    const std::int32_t src_row = static_cast<std::int32_t>(blk / bpr);
                    const std::int32_t b       = static_cast<std::int32_t>(blk - static_cast<std::int64_t>(src_row) * bpr);
                    const std::int32_t dst_row = src_row * dst_row_stride + dst_row_offset;
                    const float blk_scale      = s_in[(src_row / 128) * scols + ((b * 16) / 128)];
                    const std::uint8_t* row_in = c_in + static_cast<std::int64_t>(src_row) * k + b * 16;
                    float vals[16];
                    float bmax = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        vals[i] = e4m3_to_float(row_in[i]) * blk_scale;
                        bmax    = sycl::fmax(bmax, sycl::fabs(vals[i]));
                    }
                    const float raw_s = (bmax > 0.0f && factor > 0.0f) ? (bmax / (kFp4Max * factor)) : 0.0f;
                    const __nv_fp8_e4m3 s_fp8(raw_s);
                    s_base[static_cast<std::int64_t>(dst_row) * bpr + b] = s_fp8.__x;
                    const float eff_s = static_cast<float>(s_fp8) * factor;
                    const float inv   = eff_s > 0.0f ? (1.0f / eff_s) : 0.0f;
                    std::uint8_t* c_dst = c_base + static_cast<std::int64_t>(dst_row) * (k / 2) + b * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        c_dst[i] = e2m1_quant_pair(vals[2 * i] * inv, vals[2 * i + 1] * inv);
                    }
                }
            });
    });
}

} // namespace qwengine::kernels
