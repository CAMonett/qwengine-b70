#pragma once

#include <cuda_runtime.h>
#include <sycl/sycl.hpp>

#include <bit>
#include <cstdint>

using __half  = sycl::half;
using __half2 = sycl::half2;

static_assert(sizeof(__half) == 2, "__half must be 2 bytes");
static_assert(sizeof(__half2) == 4, "__half2 must be 4 bytes");

inline float __half2float(__half v) noexcept { return static_cast<float>(v); }

inline __half __float2half(float v) noexcept { return static_cast<__half>(v); }

inline std::uint16_t __half_as_ushort(__half v) noexcept { return std::bit_cast<std::uint16_t>(v); }

inline __half __ushort_as_half(std::uint16_t bits) noexcept { return std::bit_cast<__half>(bits); }

inline __half2 __hmul2(__half2 a, __half2 b) noexcept { return a * b; }

inline __half2 __hadd2(__half2 a, __half2 b) noexcept { return a + b; }

inline __half2 __halves2half2(__half a, __half b) noexcept { return __half2(a, b); }

inline float2 __half22float2(__half2 v) noexcept {
    return float2{static_cast<float>(v.x()), static_cast<float>(v.y())};
}

inline __half2 __float22half2_rn(float2 v) noexcept {
    return __half2(static_cast<__half>(v.x), static_cast<__half>(v.y));
}

inline unsigned int __float_as_uint(float f) noexcept { return std::bit_cast<unsigned int>(f); }

inline float __uint_as_float(unsigned int u) noexcept { return std::bit_cast<float>(u); }
