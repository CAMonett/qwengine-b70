#pragma once

// Portable Intel SYCL/ESIMD exact branchless FP8 (E4M3FN) & NVFP4 (E2M1) codecs
// plus SG16 subgroup reduction utilities. Mirrors Ampere fp4_fp8_codec.cuh bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <sycl/sycl.hpp>

#include <bit>
#include <cmath>
#include <cstdint>

namespace qwengine::kernels::sycl_util {

inline constexpr int kSgSize = 16;

// Branchless exact finite E4M3FN x2 -> sycl::half2 (all 254 finite values incl. subnormals).
// Finite E4M3FN placed in FP16 gives exact_value * 2^-8; one native half2 * 256.0h restores exact FP16.
inline sycl::half2 e4m3x2_to_half2(std::uint16_t storage) noexcept {
    const std::uint32_t u   = static_cast<std::uint32_t>(storage);
    const std::uint32_t s   = ((u & 0x0080u) << 8) | ((u & 0x8000u) << 16);
    const std::uint32_t em  = ((u & 0x007Fu) << 7) | ((u & 0x7F00u) << 15);
    const std::uint32_t raw = s | em;
    constexpr std::uint32_t k256 = 0x5C005C00u;
    return std::bit_cast<sycl::half2>(raw) * std::bit_cast<sycl::half2>(k256);
}

inline sycl::half2 e4m3_splat_half2(std::uint8_t storage) noexcept {
    const std::uint16_t dup =
        static_cast<std::uint16_t>(storage) | (static_cast<std::uint16_t>(storage) << 8);
    return e4m3x2_to_half2(dup);
}

inline float e4m3_to_float(std::uint8_t storage) noexcept {
    return qwengine::fp8_detail::e4m3fn_to_float(storage);
}

// Branchless exact E2M1 x2 (lo nibble, hi nibble) -> sycl::half2.
// Placed at FP16 bits [11:9] gives exact_value * 2^-14; multiply by 2^14 = 16384.0h (0x7400).
inline sycl::half2 e2m1x2_to_half2(std::uint8_t byte_val) noexcept {
    const std::uint32_t u   = static_cast<std::uint32_t>(byte_val);
    const std::uint32_t s   = ((u & 0x08u) << 12) | ((u & 0x80u) << 24);
    const std::uint32_t em  = ((u & 0x07u) << 9) | ((u & 0x70u) << 21);
    const std::uint32_t raw = s | em;
    constexpr std::uint32_t k16k = 0x74007400u;
    return std::bit_cast<sycl::half2>(raw) * std::bit_cast<sycl::half2>(k16k);
}

// Exact E2M1 x2 * finite E4M3 block scale (splatted half2) -> BF16x2 (exact in FP16, then RN to BF16).
// Per NVFP4.md: NEVER fold FP32 weight_scale_2 into FP16 weights; multiply weight_scale_2 on FP32 output!
inline __nv_bfloat162 e2m1x2_scaled_to_bf16x2(std::uint8_t byte_val, sycl::half2 scale_h2) noexcept {
    const sycl::half2 prod = e2m1x2_to_half2(byte_val) * scale_h2;
    return __nv_bfloat162{__float2bfloat16_rn(static_cast<float>(prod.x())),
                          __float2bfloat16_rn(static_cast<float>(prod.y()))};
}

inline std::uint8_t e2m1_quant_nibble(float x) noexcept {
    const std::uint32_t sign = (std::bit_cast<std::uint32_t>(x) >> 28) & 0x8u;
    const float a            = sycl::fabs(x);
    std::uint32_t mag        = 0u;
    mag += (a > 0.25f);
    mag += (a >= 0.75f);
    mag += (a > 1.25f);
    mag += (a >= 1.75f);
    mag += (a > 2.5f);
    mag += (a >= 3.5f);
    mag += (a > 5.0f);
    return static_cast<std::uint8_t>(sign | mag);
}

inline std::uint8_t e2m1_quant_pair(float lo, float hi) noexcept {
    return static_cast<std::uint8_t>(e2m1_quant_nibble(lo) | (e2m1_quant_nibble(hi) << 4));
}

inline float sigmoid_f(float x) noexcept { return 1.0f / (1.0f + sycl::exp(-x)); }

inline float silu_f(float x) noexcept { return x * sigmoid_f(x); }

inline float sg16_sum(sycl::sub_group sg, float v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, off);
    }
    return v;
}

inline float sg16_max(sycl::sub_group sg, float v) noexcept {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, off));
    }
    return v;
}

inline int div_up_i(int a, int b) noexcept { return (a + b - 1) / b; }

} // namespace qwengine::kernels::sycl_util
