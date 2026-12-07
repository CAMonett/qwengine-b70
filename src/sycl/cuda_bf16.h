#pragma once

#include <sycl/sycl.hpp>

#include <bit>
#include <cstdint>

using __nv_bfloat16 = sycl::ext::oneapi::bfloat16;

struct alignas(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
};

static_assert(sizeof(__nv_bfloat16) == 2, "__nv_bfloat16 must be 2 bytes");
static_assert(sizeof(__nv_bfloat162) == 4, "__nv_bfloat162 must be 4 bytes");

inline float __bfloat162float(__nv_bfloat16 v) noexcept { return static_cast<float>(v); }

inline __nv_bfloat16 __float2bfloat16(float v) noexcept { return __nv_bfloat16(v); }

inline __nv_bfloat16 __float2bfloat16_rn(float v) noexcept { return __nv_bfloat16(v); }

inline std::uint16_t __bfloat16_as_ushort(__nv_bfloat16 v) noexcept {
    return std::bit_cast<std::uint16_t>(v);
}

inline __nv_bfloat16 __ushort_as_bfloat16(std::uint16_t bits) noexcept {
    return std::bit_cast<__nv_bfloat16>(bits);
}

inline __nv_bfloat162 __float2bfloat162_rn(float v) noexcept {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return __nv_bfloat162{b, b};
}

inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) noexcept {
    return __nv_bfloat162{__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
}
