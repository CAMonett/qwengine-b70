#pragma once

#include <sycl/sycl.hpp>

#include <bit>
#include <cmath>
#include <cstdint>

using __nv_fp8_storage_t = std::uint8_t;

namespace qwengine::fp8_detail {

// Exact IEEE finite E4M3FN (bias=7, 3 mantissa bits, no inf, 0x7F/0xFF=NaN) -> float.
inline float e4m3fn_to_float(std::uint8_t bits) noexcept {
    const std::uint32_t s = static_cast<std::uint32_t>(bits & 0x80u) << 24;
    const std::uint32_t e = static_cast<std::uint32_t>((bits >> 3) & 0x0Fu);
    const std::uint32_t m = static_cast<std::uint32_t>(bits & 0x07u);
    if (e == 0u) {
        if (m == 0u) { return std::bit_cast<float>(s); }
        // Subnormal: m * 2^-9
        const float mag = static_cast<float>(m) * (1.0f / 512.0f);
        return s ? -mag : mag;
    }
    if (e == 15u && m == 7u) {
        return std::bit_cast<float>(s | 0x7FC00000u); // quiet NaN
    }
    const std::uint32_t f_exp = (e + (127u - 7u)) << 23;
    const std::uint32_t f_man = m << 20;
    return std::bit_cast<float>(s | f_exp | f_man);
}

// Exact round-to-nearest-even saturated finite float -> E4M3FN (max finite = 448.0f).
inline std::uint8_t float_to_e4m3fn(float x) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
    const std::uint8_t sign  = static_cast<std::uint8_t>((bits >> 24) & 0x80u);
    const std::uint32_t absb = bits & 0x7FFFFFFFu;
    if (absb > 0x7F800000u) { return static_cast<std::uint8_t>(sign | 0x7Fu); } // NaN
    if (absb >= 0x43E00000u) { return static_cast<std::uint8_t>(sign | 0x7Eu); } // >= 448.0 -> sat 448
    if (absb < 0x3A800000u) { return sign; }                                     // < 2^-10 -> 0 (ties to even 0)
    const int f_exp = static_cast<int>((absb >> 23) & 0xFFu) - 127;
    const std::uint32_t f_sig = (absb & 0x7FFFFFu) | 0x800000u; // 1.23 fixed point
    if (f_exp < -6) {
        // Subnormal E4M3FN: value = m * 2^-9, so shift right by (-9 - f_exp + 23) = 14 - f_exp
        const int shift            = 14 - f_exp; // 21..24
        const std::uint32_t round_bit = 1u << (shift - 1);
        const std::uint32_t rem    = f_sig & ((1u << shift) - 1u);
        std::uint32_t q            = f_sig >> shift;
        if (rem > round_bit || (rem == round_bit && (q & 1u))) { ++q; }
        if (q >= 8u) { return static_cast<std::uint8_t>(sign | 0x08u); } // promoted to min normal
        return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(q));
    }
    // Normal E4M3FN: shift right by 20 bits (23 -> 3 mantissa bits)
    const std::uint32_t rem = f_sig & 0xFFFFFu;
    std::uint32_t q         = (f_sig & 0x7FFFFFu) >> 20;
    int e8                  = f_exp + 7;
    if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) {
        ++q;
        if (q == 8u) {
            q = 0u;
            ++e8;
        }
    }
    if (e8 > 15 || (e8 == 15 && q >= 7u)) { return static_cast<std::uint8_t>(sign | 0x7Eu); }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint8_t>(e8) << 3) |
                                     static_cast<std::uint8_t>(q));
}

} // namespace qwengine::fp8_detail

struct __nv_fp8_e4m3 {
    __nv_fp8_storage_t __x = 0;

    constexpr __nv_fp8_e4m3() noexcept = default;
    explicit __nv_fp8_e4m3(float v) noexcept : __x(qwengine::fp8_detail::float_to_e4m3fn(v)) {}
    explicit operator float() const noexcept { return qwengine::fp8_detail::e4m3fn_to_float(__x); }
};

static_assert(sizeof(__nv_fp8_e4m3) == 1, "__nv_fp8_e4m3 must be 1 byte");
