// SYCL implementation of QSA (sparse attention) kernels for Qwen4-35B-A3B (TP in {1, 2}):
// 1. qsa_qk_norm_rope & qsa_qk_norm_rope_kv_append
// 2. qsa_kv_append (paged KV cache: K8V4, K8V8, BF16 with exact SG16 Sylvester H256)
// 3. indexer_prepare (4-head query + block-4 mean key with raw-key ring)
// 4. indexer_score_topk (exact ReLU-dot block scoring + exact MSB radix top-512 ascending)
// 5. qsa_attention (fixed-split Split-K for T<=16 for bit-exact speculative verify, FP32 online
//    softmax, Hadamard inverse + gated BF16 output).

#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;

namespace qsa {
inline constexpr int kHeads     = 16;
inline constexpr int kKvHeads   = 2;
inline constexpr int kGroup     = kHeads / kKvHeads;  // 8
inline constexpr int kHeadDim   = 256;
inline constexpr int kQkvLd     = 9216;
inline constexpr int kKeyCol    = 8192;
inline constexpr int kValueCol  = 8704;
inline constexpr int kIdxHeads  = 4;
inline constexpr int kIdxDim    = 128;
inline constexpr int kIdxLd     = (kIdxHeads + 1) * kIdxDim;  // 640
inline constexpr int kBlock     = 4;
inline constexpr int kTopBlocks = 512;
inline constexpr int kRing      = 16;
inline constexpr float kEps     = 1e-6f;

template <int TP>
struct Geom {
    static constexpr int Heads    = kHeads / TP;
    static constexpr int KVHeads  = kKvHeads / TP;
    static constexpr int Group    = Heads / KVHeads;  // 8
    static constexpr int QkvLd    = kQkvLd / TP;
    static constexpr int KeyCol   = kKeyCol / TP;
    static constexpr int ValueCol = kValueCol / TP;
    static constexpr int OutLd    = Heads * kHeadDim;
};
}  // namespace qsa

constexpr int kPageSize  = kQsaKvPageTokens;  // 64
constexpr int kPageShift = 6;
constexpr int kPageMask  = kPageSize - 1;

constexpr float kFp8MaxFinite    = 448.0f;
constexpr float kFp8ScaleMin     = 0x1p-24f;
constexpr float kFp8ScaleMax     = 65504.0f;
constexpr float kNvfp4MaxFinite  = 6.0f;
constexpr float kNvfp4ScaleMin   = 0x1p-9f;
constexpr float kNvfp4ScaleMax   = 448.0f;
constexpr int kNvfp4Groups       = 16;
constexpr int kNvfp4CodeBytes    = 128;

constexpr int kSplitTokenLimit   = 16;
constexpr int kDecodeSplits      = 16;  // Fixed across all T in [1, 16] for bit-exact spec verify!
constexpr float kAttnScale       = 0.0625f;  // 1 / sqrt(256)
constexpr float kIdxScoreDivisor = 11.313708498984761f;  // sqrt(128)
constexpr int kQueryChunk        = 256;

void require_tp(int32_t tp) {
    if (tp != 1 && tp != 2) throw std::invalid_argument("qsa: tp must be 1 or 2");
}

std::size_t pages_for(std::int32_t capacity_tokens) {
    if (capacity_tokens < 0) throw std::invalid_argument("qsa kv: negative capacity");
    return static_cast<std::size_t>((capacity_tokens + kPageSize - 1) / kPageSize);
}

constexpr int score_ld(int max_blocks) { return (max_blocks + 3) & ~3; }

inline std::int64_t paged_offset(int leading_extent, int head_extent, int page, int kv_head,
                                 int page_off, int leading) {
    return static_cast<std::int64_t>(leading_extent) * kPageSize *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(head_extent) * page) +
           static_cast<std::int64_t>(leading_extent) * page_off + leading;
}

inline void rope_sincos(std::int32_t position, int freq_idx, float& s, float& c) {
    const float inv_f = sycl::bit_cast<float>(kQsaRopeInvFreqBits[freq_idx]);
    const float angle = static_cast<float>(position) * inv_f;
    s = sycl::sin(angle);
    c = sycl::cos(angle);
}

// Qwen4 interleaved 3D M-RoPE (mrope_section = [11, 11, 10] across 32 rotary pairs):
// freq_idx % 3 == 1 -> H (axis 1, 11 freqs: 1,4,...,31)
// freq_idx % 3 == 2 && freq_idx < 30 -> W (axis 2, 10 freqs: 2,5,...,29)
// otherwise -> T (axis 0, 11 freqs: 0,3,...,30)
inline void rope_sincos_3d(std::int32_t pos_t, std::int32_t pos_h, std::int32_t pos_w,
                           int freq_idx, float& s, float& c) {
    const int rem = freq_idx % 3;
    const std::int32_t pos = (rem == 1) ? pos_h : ((rem == 2 && freq_idx < 30) ? pos_w : pos_t);
    rope_sincos(pos, freq_idx, s, c);
}

inline void rope_rotate_pair(float first, float second, float c, float s, float& out_first,
                             float& out_second) {
    out_first = sycl::fma(first, c, -(second * s));
    out_second = sycl::fma(first, s, second * c);
}

// Exact normalized Sylvester Hadamard H256 in SG16.
// Lane l (0..15) holds elements d = l + 16*r for r = 0..15.
inline void hadamard_d256_sg16(sycl::sub_group sg, float (&v)[16], int lane) {
#pragma unroll
    for (int stride = 1; stride <= 8; stride <<= 1) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const float x = v[r];
            const float peer =
                sycl::permute_group_by_xor(sg, x, static_cast<unsigned int>(stride));
            v[r] = ((lane & stride) == 0) ? (x + peer) : (peer - x);
        }
    }
#pragma unroll
    for (int span = 1; span < 16; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 16; base += 2 * span) {
#pragma unroll
            for (int off = 0; off < span; ++off) {
                const float lo = v[base + off];
                const float hi = v[base + off + span];
                v[base + off] = lo + hi;
                v[base + off + span] = lo - hi;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) v[r] *= 0x1p-4f;
}

// Store one H256-rotated FP8 E4M3 row (1 SG16).
template <int KVHeads>
inline void append_fp8_row_sg16(sycl::sub_group sg, int lane, const __nv_bfloat16* row,
                                std::uint8_t* codes, __half* scales, int kv_head, int page,
                                int page_off) {
    float v[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) v[r] = static_cast<float>(row[lane + 16 * r]);
    hadamard_d256_sg16(sg, v, lane);

    float local_absmax = 0.0f;
#pragma unroll
    for (int r = 0; r < 16; ++r) local_absmax = sycl::fmax(local_absmax, sycl::fabs(v[r]));
    const float absmax = sg16_max(sg, local_absmax);

    __half hscale = static_cast<__half>(0.0f);
    float inv_scale = 0.0f;
    if (absmax > 0.0f) {
        const float bounded =
            sycl::fmin(kFp8ScaleMax, sycl::fmax(kFp8ScaleMin, absmax / kFp8MaxFinite));
        hscale = static_cast<__half>(bounded);
        inv_scale = 1.0f / static_cast<float>(hscale);
    }

    const std::int64_t code_base =
        paged_offset(qsa::kHeadDim, KVHeads, page, kv_head, page_off, 0);
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int d = lane + 16 * r;
        codes[code_base + d] =
            (inv_scale == 0.0f) ? 0u : __nv_fp8_e4m3(v[r] * inv_scale).__x;
    }
    if (lane == 0) {
        scales[paged_offset(1, KVHeads, page, kv_head, page_off, 0)] = hscale;
    }
}

inline std::uint32_t ordered_score_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

// ------------------------------------------------------------------ 1. QK Norm + RoPE

inline std::int32_t paged_kv_slot(PageTableView pt, int token) noexcept {
    return pt.slot_ids ? pt.slot_ids[token] : (pt.single_slot ? *pt.single_slot : 0);
}

inline const std::int32_t* paged_kv_slot_row(PageTableView pt, int token) noexcept {
    if (!pt.tables) return nullptr;
    const int slot = paged_kv_slot(pt, token);
    return pt.tables + static_cast<std::int64_t>(slot) * pt.stride;
}

inline std::int32_t paged_kv_resolve_row(const std::int32_t* pt_row,
                                         std::int32_t logical_page) noexcept {
    return pt_row ? pt_row[logical_page] : logical_page;
}

inline std::int32_t paged_kv_resolve(PageTableView pt, int token,
                                     std::int32_t logical_page) noexcept {
    return paged_kv_resolve_row(paged_kv_slot_row(pt, token), logical_page);
}

template <int TP>
void launch_qk_norm_rope(sycl::queue& q, const __nv_bfloat16* qkv, const float* q_norm,
                         const float* k_norm, const int32_t* positions, int32_t tokens,
                         __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         const int32_t* mrope_positions, const int32_t* mrope_delta,
                         PageTableView pt) {
    using G = qsa::Geom<TP>;
    constexpr int kRowsPerTok = G::Heads + G::KVHeads;
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    const int total_rows = tokens * kRowsPerTok;
    const std::size_t groups = static_cast<std::size_t>(div_up(total_rows, kSgPerWg));

    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                            static_cast<int>(sg.get_group_linear_id());
            if (row >= total_rows) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int token = row / kRowsPerTok;
            const int head = row - token * kRowsPerTok;
            const bool is_q = head < G::Heads;

            const std::int64_t in_off =
                static_cast<std::int64_t>(token) * G::QkvLd +
                (is_q ? head * 2 * qsa::kHeadDim : G::KeyCol + (head - G::Heads) * qsa::kHeadDim);
            const __nv_bfloat16* x_ptr = qkv + in_off;
            const float* w_ptr = is_q ? q_norm : k_norm;

            // Lane l owns dims l*2, l*2+1 in each 32-element block: r=0 -> [0..31], r=1 -> [32..63], ...
            float v[8][2];
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = r * 32 + lane * 2;
                v[r][0] = static_cast<float>(x_ptr[d]);
                v[r][1] = static_cast<float>(x_ptr[d + 1]);
                sum = sycl::fma(v[r][0], v[r][0], sum);
                sum = sycl::fma(v[r][1], v[r][1], sum);
            }
            sum = sg16_sum(sg, sum);
            const float inv = sycl::rsqrt(sum / static_cast<float>(qsa::kHeadDim) + qsa::kEps);

            __nv_bfloat16 out[8][2];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = r * 32 + lane * 2;
                out[r][0] = __float2bfloat16_rn(v[r][0] * inv * w_ptr[d]);
                out[r][1] = __float2bfloat16_rn(v[r][1] * inv * w_ptr[d + 1]);
            }

            // NeoX RoPE on dims [0, 64): r=0 is dims [0..31], r=1 is dims [32..63] — SAME lane!
            std::int32_t pos_t, pos_h, pos_w;
            if (mrope_positions != nullptr) {
                pos_t = mrope_positions[static_cast<std::int64_t>(token) * 3 + 0];
                pos_h = mrope_positions[static_cast<std::int64_t>(token) * 3 + 1];
                pos_w = mrope_positions[static_cast<std::int64_t>(token) * 3 + 2];
            } else {
                const int sl = paged_kv_slot(pt, token);
                const std::int32_t delta = (mrope_delta != nullptr) ? mrope_delta[sl] : 0;
                pos_t = pos_h = pos_w = positions[token] + delta;
            }
            float s0, c0, s1, c1;
            rope_sincos_3d(pos_t, pos_h, pos_w, lane * 2, s0, c0);
            rope_sincos_3d(pos_t, pos_h, pos_w, lane * 2 + 1, s1, c1);
            float r0a, r0b, r1a, r1b;
            rope_rotate_pair(static_cast<float>(out[0][0]), static_cast<float>(out[1][0]), c0, s0,
                             r0a, r0b);
            rope_rotate_pair(static_cast<float>(out[0][1]), static_cast<float>(out[1][1]), c1, s1,
                             r1a, r1b);
            out[0][0] = __float2bfloat16_rn(r0a);
            out[1][0] = __float2bfloat16_rn(r0b);
            out[0][1] = __float2bfloat16_rn(r1a);
            out[1][1] = __float2bfloat16_rn(r1b);

            __nv_bfloat16* dst =
                is_q ? (q_out + (static_cast<std::int64_t>(token) * G::Heads + head) * qsa::kHeadDim)
                     : (k_out + (static_cast<std::int64_t>(token) * G::KVHeads + head - G::Heads) *
                                    qsa::kHeadDim);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = r * 32 + lane * 2;
                dst[d] = out[r][0];
                dst[d + 1] = out[r][1];
            }
        });
}

// ------------------------------------------------------------------ 2. KV Append

template <int TP>
void launch_kv_append(sycl::queue& q, const QsaKvCache& cache, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int64_t v_ld, const int32_t* positions,
                      int32_t tokens, PageTableView pt) {
    using G = qsa::Geom<TP>;
    const int units = tokens * G::KVHeads;
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    const std::size_t groups = static_cast<std::size_t>(div_up(units, kSgPerWg));

    if (cache.format == QsaKvFormat::K8V4) {
        auto* ck = static_cast<std::uint8_t*>(cache.k);
        auto* cv = static_cast<std::uint8_t*>(cache.v);
        auto* sk = static_cast<__half*>(cache.k_scale);
        auto* sv = static_cast<std::uint8_t*>(cache.v_scale);
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> scratch(kSgPerWg * qsa::kHeadDim, cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(groups * kWg, kWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    auto sg = item.get_sub_group();
                    const int sg_id = static_cast<int>(sg.get_group_linear_id());
                    const int lane = static_cast<int>(sg.get_local_linear_id());
                    const int unit = static_cast<int>(item.get_group_linear_id()) * kSgPerWg + sg_id;
                    if (unit >= units) return;
                    const int kv_head = unit % G::KVHeads;
                    const int token = unit / G::KVHeads;
                    const int pos = positions[token];
                    const int page = paged_kv_resolve(pt, token, pos >> kPageShift);
                    const int poff = pos & kPageMask;

                    const __nv_bfloat16* k_row =
                        k + (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim;
                    const __nv_bfloat16* v_row =
                        v + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim;

                    append_fp8_row_sg16<G::KVHeads>(sg, lane, k_row, ck, sk, kv_head, page, poff);

                    float vv[16];
#pragma unroll
                    for (int r = 0; r < 16; ++r) vv[r] = static_cast<float>(v_row[lane + 16 * r]);
                    hadamard_d256_sg16(sg, vv, lane);
                    const int sbase = sg_id * qsa::kHeadDim;
#pragma unroll
                    for (int r = 0; r < 16; ++r) scratch[sbase + lane + 16 * r] = vv[r];
                    sycl::group_barrier(sg);

                    // Lane `lane` (0..15) quantizes contiguous group16 `lane`!
                    float gv[16];
                    float max_abs = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        gv[j] = scratch[sbase + lane * 16 + j];
                        max_abs = sycl::fmax(max_abs, sycl::fabs(gv[j]));
                    }
                    std::uint8_t sc_byte = 0u;
                    std::uint32_t c_lo = 0u;
                    std::uint32_t c_hi = 0u;
                    if (max_abs > 0.0f) {
                        const float bounded = sycl::fmin(
                            kNvfp4ScaleMax, sycl::fmax(kNvfp4ScaleMin, max_abs / kNvfp4MaxFinite));
                        sc_byte = __nv_fp8_e4m3(bounded).__x;
                        const float rep_sc =
                            static_cast<float>(e4m3x2_to_half2(static_cast<std::uint16_t>(sc_byte)).x());
                        const float inv_sc = 1.0f / rep_sc;
                        std::uint32_t b[8];
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            b[p] = e2m1_quant_pair(gv[2 * p] * inv_sc, gv[2 * p + 1] * inv_sc);
                        }
                        c_lo = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
                        c_hi = b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24);
                    }
                    const std::int64_t code_off = paged_offset(
                        kNvfp4CodeBytes, G::KVHeads, page, kv_head, poff, lane * 8);
                    *reinterpret_cast<sycl::uint2*>(cv + code_off) = sycl::uint2(c_lo, c_hi);
                    sv[paged_offset(kNvfp4Groups, G::KVHeads, page, kv_head, poff, lane)] = sc_byte;
                });
        });
    } else if (cache.format == QsaKvFormat::K8V8) {
        auto* ck = static_cast<std::uint8_t*>(cache.k);
        auto* cv = static_cast<std::uint8_t*>(cache.v);
        auto* sk = static_cast<__half*>(cache.k_scale);
        auto* sv = static_cast<__half*>(cache.v_scale);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int unit = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (unit >= units) return;
                const int kv_head = unit % G::KVHeads;
                const int token = unit / G::KVHeads;
                const int pos = positions[token];
                const int page = paged_kv_resolve(pt, token, pos >> kPageShift);
                const int poff = pos & kPageMask;

                const __nv_bfloat16* k_row =
                    k + (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim;
                const __nv_bfloat16* v_row =
                    v + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim;
                append_fp8_row_sg16<G::KVHeads>(sg, lane, k_row, ck, sk, kv_head, page, poff);
                append_fp8_row_sg16<G::KVHeads>(sg, lane, v_row, cv, sv, kv_head, page, poff);
            });
    } else {
        auto* ck = static_cast<__nv_bfloat16*>(cache.k);
        auto* cv = static_cast<__nv_bfloat16*>(cache.v);
        q.parallel_for(
            sycl::nd_range<1>(groups * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int unit = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (unit >= units) return;
                const int kv_head = unit % G::KVHeads;
                const int token = unit / G::KVHeads;
                const int pos = positions[token];
                const int page = paged_kv_resolve(pt, token, pos >> kPageShift);
                const std::int64_t dst = paged_offset(
                    qsa::kHeadDim, G::KVHeads, page, kv_head, pos & kPageMask,
                    lane * 16);
                const __nv_bfloat16* k_row =
                    k + (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * qsa::kHeadDim +
                    lane * 16;
                const __nv_bfloat16* v_row =
                    v + static_cast<std::int64_t>(token) * v_ld + kv_head * qsa::kHeadDim +
                    lane * 16;
                auto* dk = reinterpret_cast<sycl::uint4*>(ck + dst);
                auto* dv = reinterpret_cast<sycl::uint4*>(cv + dst);
                const auto* skp = reinterpret_cast<const sycl::uint4*>(k_row);
                const auto* svp = reinterpret_cast<const sycl::uint4*>(v_row);
                dk[0] = skp[0];
                dk[1] = skp[1];
                dv[0] = svp[0];
                dv[1] = svp[1];
            });
    }
}

// ------------------------------------------------------------------ 3. Indexer Prepare

inline void idx_norm_rope_sg16(sycl::sub_group sg, int lane, float (&x)[4][2], const float* weight,
                               std::int32_t pos_t, std::int32_t pos_h, std::int32_t pos_w,
                               __nv_bfloat16* dst) {
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        sum = sycl::fma(x[r][0], x[r][0], sum);
        sum = sycl::fma(x[r][1], x[r][1], sum);
    }
    sum = sg16_sum(sg, sum);
    const float inv = sycl::rsqrt(sum / static_cast<float>(qsa::kIdxDim) + qsa::kEps);

    __nv_bfloat16 out[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = r * 32 + lane * 2;
        out[r][0] = __float2bfloat16_rn(x[r][0] * inv * weight[d]);
        out[r][1] = __float2bfloat16_rn(x[r][1] * inv * weight[d + 1]);
    }
    float s0, c0, s1, c1;
    rope_sincos_3d(pos_t, pos_h, pos_w, lane * 2, s0, c0);
    rope_sincos_3d(pos_t, pos_h, pos_w, lane * 2 + 1, s1, c1);
    float r0a, r0b, r1a, r1b;
    rope_rotate_pair(static_cast<float>(out[0][0]), static_cast<float>(out[1][0]), c0, s0, r0a,
                     r0b);
    rope_rotate_pair(static_cast<float>(out[0][1]), static_cast<float>(out[1][1]), c1, s1, r1a,
                     r1b);
    out[0][0] = __float2bfloat16_rn(r0a);
    out[1][0] = __float2bfloat16_rn(r0b);
    out[0][1] = __float2bfloat16_rn(r1a);
    out[1][1] = __float2bfloat16_rn(r1b);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = r * 32 + lane * 2;
        dst[d] = out[r][0];
        dst[d + 1] = out[r][1];
    }
}

// ------------------------------------------------------------------ 5. Attention

struct KeyList {
    int keys;
    int selected_keys;
    int tail_start;
    bool dense;

    inline int position(const std::int32_t* sel, int i) const {
        if (dense) return i;
        if (i < selected_keys) return sel[i >> 2] * qsa::kBlock + (i & 3);
        return tail_start + (i - selected_keys);
    }
};

inline KeyList make_key_list(std::int32_t p, std::int32_t count) {
    const int nb = (p + 1) / qsa::kBlock;
    KeyList list{};
    list.dense = nb <= qsa::kTopBlocks;
    if (list.dense) {
        list.keys = p + 1;
        list.selected_keys = 0;
        list.tail_start = 0;
    } else {
        list.selected_keys = count * qsa::kBlock;
        list.tail_start = nb * qsa::kBlock;
        list.keys = list.selected_keys + (p + 1 - list.tail_start);
    }
    return list;
}

template <QsaKvFormat Format, int TP>
void launch_attention(sycl::queue& q, const QsaKvCache& cache, const __nv_bfloat16* q_in,
                      const __nv_bfloat16* qkv, const int32_t* positions, const int32_t* selected,
                      const int32_t* counts, int32_t tokens, int32_t splits, float* part_o,
                      float* part_ml, __nv_bfloat16* out, PageTableView pt) {
    using G = qsa::Geom<TP>;
    constexpr bool kRotated = (Format != QsaKvFormat::BF16);
    constexpr int kChunk = 8;  // 8 SG16 subgroups = 8 keys loaded cooperatively per step
    constexpr int kWg = kChunk * 16;  // 128 threads

    const void* k_plane = cache.k;
    const void* v_plane = cache.v;
    const void* ks_plane = cache.k_scale;
    const void* vs_plane = cache.v_scale;
    const std::size_t total_wgs = static_cast<std::size_t>(tokens) * G::KVHeads * splits;

    q.submit([&](sycl::handler& cgh) {
        // 8 * 256 * 2 * 4 = 16 KB SLM!
        sycl::local_accessor<float, 1> sK(kChunk * qsa::kHeadDim, cgh);
        sycl::local_accessor<float, 1> sV(kChunk * qsa::kHeadDim, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(total_wgs * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int split = wg % splits;
                const int rem = wg / splits;
                const int kv_head = rem % G::KVHeads;
                const int token = rem / G::KVHeads;

                auto sg = item.get_sub_group();
                const int g = static_cast<int>(sg.get_group_linear_id());  // 0..7 = query head within group
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int head = kv_head * G::Group + g;

                const std::int32_t pos_t = positions[token];
                const std::int32_t cnt_t = counts != nullptr ? counts[token] : 0;
                const KeyList list = make_key_list(pos_t, cnt_t);
                const std::int32_t* pt_row = paged_kv_slot_row(pt, token);
                const std::int32_t* sel_row =
                    selected != nullptr
                        ? (selected + static_cast<std::int64_t>(token) * qsa::kTopBlocks)
                        : nullptr;

                // Contiguous chunk-aligned split bounds over [0, list.keys).
                const int keys_per_split = div_up(list.keys, splits);
                const int k_begin = split * keys_per_split;
                const int k_end =
                    (k_begin + keys_per_split < list.keys) ? (k_begin + keys_per_split) : list.keys;

                const std::int64_t part_head_idx =
                    ((static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * splits + split) *
                        G::Group +
                    g;

                if (k_begin >= k_end) {
                    if (splits > 1) {
                        if (lane == 0) {
                            part_ml[part_head_idx * 2 + 0] =
                                -std::numeric_limits<float>::infinity();
                            part_ml[part_head_idx * 2 + 1] = 0.0f;
                        }
                        float* dst = part_o + part_head_idx * qsa::kHeadDim;
#pragma unroll
                        for (int r = 0; r < 16; ++r) dst[lane + 16 * r] = 0.0f;
                    }
                    return;
                }

                // Load Q[token, head] into registers (lane owns d = lane + 16*r) and apply H256 if rotated.
                const __nv_bfloat16* q_row =
                    q_in + (static_cast<std::int64_t>(token) * G::Heads + head) * qsa::kHeadDim;
                float qv[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) qv[r] = static_cast<float>(q_row[lane + 16 * r]);
                if constexpr (kRotated) hadamard_d256_sg16(sg, qv, lane);

                float ov[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) ov[r] = 0.0f;
                float m_cur = -std::numeric_limits<float>::infinity();
                float l_cur = 0.0f;

                for (int k0 = k_begin; k0 < k_end; k0 += kChunk) {
                    const int n_chunk = (k_end - k0 < kChunk) ? (k_end - k0) : kChunk;
                    // Subgroup `g` cooperatively loads & dequantizes key `g` into sK[g], sV[g].
                    if (g < n_chunk) {
                        const int p = list.position(sel_row, k0 + g);
                        const int page = paged_kv_resolve_row(pt_row, p >> kPageShift);
                        const int poff = p & kPageMask;
                        if constexpr (Format == QsaKvFormat::BF16) {
                            const auto* kp = static_cast<const __nv_bfloat16*>(k_plane);
                            const auto* vp = static_cast<const __nv_bfloat16*>(v_plane);
                            const std::int64_t base =
                                paged_offset(qsa::kHeadDim, G::KVHeads, page, kv_head, poff, 0);
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const int d = lane + 16 * r;
                                sK[g * qsa::kHeadDim + d] = static_cast<float>(kp[base + d]);
                                sV[g * qsa::kHeadDim + d] = static_cast<float>(vp[base + d]);
                            }
                        } else if constexpr (Format == QsaKvFormat::K8V8) {
                            const auto* kp = static_cast<const std::uint8_t*>(k_plane);
                            const auto* vp = static_cast<const std::uint8_t*>(v_plane);
                            const auto* ksp = static_cast<const __half*>(ks_plane);
                            const auto* vsp = static_cast<const __half*>(vs_plane);
                            const std::int64_t base =
                                paged_offset(qsa::kHeadDim, G::KVHeads, page, kv_head, poff, 0);
                            const std::int64_t sidx =
                                paged_offset(1, G::KVHeads, page, kv_head, poff, 0);
                            const float ksc = static_cast<float>(ksp[sidx]);
                            const float vsc = static_cast<float>(vsp[sidx]);
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const int d = lane + 16 * r;
                                sK[g * qsa::kHeadDim + d] =
                                    static_cast<float>(
                                        e4m3x2_to_half2(static_cast<std::uint16_t>(kp[base + d]))
                                            .x()) *
                                    ksc;
                                sV[g * qsa::kHeadDim + d] =
                                    static_cast<float>(
                                        e4m3x2_to_half2(static_cast<std::uint16_t>(vp[base + d]))
                                            .x()) *
                                    vsc;
                            }
                        } else {
                            // K8V4
                            const auto* kp = static_cast<const std::uint8_t*>(k_plane);
                            const auto* vp = static_cast<const std::uint8_t*>(v_plane);
                            const auto* ksp = static_cast<const __half*>(ks_plane);
                            const auto* vsp = static_cast<const std::uint8_t*>(vs_plane);
                            const std::int64_t kbase =
                                paged_offset(qsa::kHeadDim, G::KVHeads, page, kv_head, poff, 0);
                            const std::int64_t ksidx =
                                paged_offset(1, G::KVHeads, page, kv_head, poff, 0);
                            const float ksc = static_cast<float>(ksp[ksidx]);
#pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const int d = lane + 16 * r;
                                sK[g * qsa::kHeadDim + d] =
                                    static_cast<float>(
                                        e4m3x2_to_half2(static_cast<std::uint16_t>(kp[kbase + d]))
                                            .x()) *
                                    ksc;
                            }
                            // Lane `lane` (0..15) decodes group16 `lane` (8 bytes -> 16 elements).
                            const std::int64_t vbase = paged_offset(
                                kNvfp4CodeBytes, G::KVHeads, page, kv_head, poff, lane * 8);
                            const std::uint8_t vsc_byte = vsp[paged_offset(
                                kNvfp4Groups, G::KVHeads, page, kv_head, poff, lane)];
                            const float vsc = static_cast<float>(
                                e4m3x2_to_half2(static_cast<std::uint16_t>(vsc_byte)).x());
#pragma unroll
                            for (int b = 0; b < 8; ++b) {
                                const sycl::half2 h2 = e2m1x2_to_half2(vp[vbase + b]);
                                sV[g * qsa::kHeadDim + lane * 16 + 2 * b + 0] =
                                    static_cast<float>(h2.x()) * vsc;
                                sV[g * qsa::kHeadDim + lane * 16 + 2 * b + 1] =
                                    static_cast<float>(h2.y()) * vsc;
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    // Online softmax over the `n_chunk` keys in SLM.
                    float scores[kChunk];
                    float chunk_max = m_cur;
                    for (int j = 0; j < n_chunk; ++j) {
                        float dot = 0.0f;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            dot = sycl::fma(qv[r], sK[j * qsa::kHeadDim + lane + 16 * r], dot);
                        }
                        const float sc = sg16_sum(sg, dot) * kAttnScale;
                        scores[j] = sc;
                        chunk_max = sycl::fmax(chunk_max, sc);
                    }

                    const float alpha = (m_cur == -std::numeric_limits<float>::infinity())
                                            ? 0.0f
                                            : sycl::exp(m_cur - chunk_max);
                    l_cur *= alpha;
#pragma unroll
                    for (int r = 0; r < 16; ++r) ov[r] *= alpha;

                    for (int j = 0; j < n_chunk; ++j) {
                        const float p_w = sycl::exp(scores[j] - chunk_max);
                        l_cur += p_w;
#pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            ov[r] = sycl::fma(p_w, sV[j * qsa::kHeadDim + lane + 16 * r], ov[r]);
                        }
                    }
                    m_cur = chunk_max;
                    sycl::group_barrier(item.get_group());
                }

                if (splits > 1) {
                    float* dst = part_o + part_head_idx * qsa::kHeadDim;
#pragma unroll
                    for (int r = 0; r < 16; ++r) dst[lane + 16 * r] = ov[r];
                    if (lane == 0) {
                        part_ml[part_head_idx * 2 + 0] = m_cur;
                        part_ml[part_head_idx * 2 + 1] = l_cur;
                    }
                } else {
                    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
#pragma unroll
                    for (int r = 0; r < 16; ++r) ov[r] *= inv_l;
                    if constexpr (kRotated) hadamard_d256_sg16(sg, ov, lane);

                    const __nv_bfloat16* gate =
                        qkv + static_cast<std::int64_t>(token) * G::QkvLd +
                        head * 2 * qsa::kHeadDim + qsa::kHeadDim;
                    __nv_bfloat16* dst =
                        out + static_cast<std::int64_t>(token) * G::OutLd + head * qsa::kHeadDim;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int d = lane + 16 * r;
                        dst[d] = __float2bfloat16_rn(ov[r] * sigmoid_f(static_cast<float>(gate[d])));
                    }
                }
            });
    });

    if (splits > 1) {
        // Merge across splits: 1 SG16 per (token, head).
        constexpr int kSgPerWg = 8;
        constexpr int kMergeWg = kSgPerWg * 16;  // 128
        const int total_heads = tokens * G::Heads;
        const std::size_t groups = static_cast<std::size_t>(div_up(total_heads, kSgPerWg));
        q.parallel_for(
            sycl::nd_range<1>(groups * kMergeWg, kMergeWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = item.get_sub_group();
                const int unit = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                                 static_cast<int>(sg.get_group_linear_id());
                if (unit >= total_heads) return;
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int token = unit / G::Heads;
                const int head = unit - token * G::Heads;
                const int kv_head = head / G::Group;
                const int g = head % G::Group;

                const std::int64_t base_split =
                    (static_cast<std::int64_t>(token) * G::KVHeads + kv_head) * splits;
                constexpr std::int64_t kSplitStride = static_cast<std::int64_t>(G::Group);

                float global_m = -std::numeric_limits<float>::infinity();
                for (int s = 0; s < splits; ++s) {
                    const std::int64_t idx = (base_split + s) * kSplitStride + g;
                    const float ms = part_ml[idx * 2 + 0];
                    global_m = sycl::fmax(global_m, ms);
                }

                float total_l = 0.0f;
                float ov[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) ov[r] = 0.0f;

                for (int s = 0; s < splits; ++s) {
                    const std::int64_t idx = (base_split + s) * kSplitStride + g;
                    const float ls = part_ml[idx * 2 + 1];
                    if (ls <= 0.0f) continue;
                    const float ms = part_ml[idx * 2 + 0];
                    const float w = sycl::exp(ms - global_m);
                    total_l += w * ls;
                    const float* src = part_o + idx * qsa::kHeadDim;
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        ov[r] = sycl::fma(w, src[lane + 16 * r], ov[r]);
                    }
                }
                const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) ov[r] *= inv_l;
                if constexpr (kRotated) hadamard_d256_sg16(sg, ov, lane);

                const __nv_bfloat16* gate =
                    qkv + static_cast<std::int64_t>(token) * G::QkvLd + head * 2 * qsa::kHeadDim +
                    qsa::kHeadDim;
                __nv_bfloat16* dst =
                    out + static_cast<std::int64_t>(token) * G::OutLd + head * qsa::kHeadDim;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int d = lane + 16 * r;
                    dst[d] = __float2bfloat16_rn(ov[r] * sigmoid_f(static_cast<float>(gate[d])));
                }
            });
    }
}

template <int TP>
void dispatch_attention(sycl::queue& q, const QsaKvCache& cache, const __nv_bfloat16* q_in,
                        const __nv_bfloat16* qkv, const int32_t* positions,
                        const int32_t* selected, const int32_t* counts, int32_t tokens,
                        int32_t splits, float* part_o, float* part_ml, __nv_bfloat16* out,
                        PageTableView pt) {
    if (cache.format == QsaKvFormat::K8V4) {
        launch_attention<QsaKvFormat::K8V4, TP>(q, cache, q_in, qkv, positions, selected, counts,
                                                tokens, splits, part_o, part_ml, out, pt);
    } else if (cache.format == QsaKvFormat::K8V8) {
        launch_attention<QsaKvFormat::K8V8, TP>(q, cache, q_in, qkv, positions, selected, counts,
                                                tokens, splits, part_o, part_ml, out, pt);
    } else {
        launch_attention<QsaKvFormat::BF16, TP>(q, cache, q_in, qkv, positions, selected, counts,
                                                tokens, splits, part_o, part_ml, out, pt);
    }
}

static std::size_t split_workspace_bytes(int32_t tokens, int32_t splits, int32_t tp) {
    if (splits <= 1) return 0;
    const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / tp);
    const std::size_t units = static_cast<std::size_t>(tokens) * kv_heads * splits * qsa::kGroup;
    return units * (qsa::kHeadDim + 2) * sizeof(float);
}

}  // namespace

// ------------------------------------------------------------------ public API

void qsa_qk_norm_rope(const __nv_bfloat16* qkv, const float* q_norm, const float* k_norm,
                      const int32_t* positions, int32_t tokens, __nv_bfloat16* q_out,
                      __nv_bfloat16* k_out, cudaStream_t stream, int32_t tp,
                      const int32_t* mrope_positions, const int32_t* mrope_delta,
                      PageTableView pt) {
    require_tp(tp);
    if (tokens <= 0) return;
    auto& q = sycl_rt::queue(stream);
    if (tp == 1) {
        launch_qk_norm_rope<1>(q, qkv, q_norm, k_norm, positions, tokens, q_out, k_out,
                               mrope_positions, mrope_delta, pt);
    } else {
        launch_qk_norm_rope<2>(q, qkv, q_norm, k_norm, positions, tokens, q_out, k_out,
                               mrope_positions, mrope_delta, pt);
    }
}

size_t qsa_kv_bytes_per_token(QsaKvFormat format, int32_t tp) {
    require_tp(tp);
    const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / tp);
    switch (format) {
    case QsaKvFormat::K8V4: return kv_heads * 402u;
    case QsaKvFormat::K8V8: return kv_heads * 516u;
    case QsaKvFormat::BF16: return kv_heads * 2u * 256u * 2u;
    }
    throw std::invalid_argument("qsa kv: unknown format");
}

size_t qsa_kv_layer_bytes(QsaKvFormat format, int32_t capacity_tokens, int32_t tp) {
    return pages_for(capacity_tokens) * kPageSize * qsa_kv_bytes_per_token(format, tp);
}

std::array<QsaKvPlane, 4> qsa_kv_planes(QsaKvFormat format, int32_t capacity_tokens, int32_t tp) {
    require_tp(tp);
    const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / tp);
    const std::size_t heads_tokens = pages_for(capacity_tokens) * kPageSize * kv_heads;
    std::array<std::size_t, 4> unit{};
    if (format == QsaKvFormat::K8V4) {
        unit = {256, 2, 128, 16};
    } else if (format == QsaKvFormat::K8V8) {
        unit = {256, 2, 256, 2};
    } else {
        unit = {qsa::kHeadDim * 2, qsa::kHeadDim * 2, 0, 0};
    }
    std::array<QsaKvPlane, 4> planes{};
    std::size_t offset = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        planes[i] = {offset, heads_tokens * unit[i]};
        offset += planes[i].bytes;
    }
    return planes;
}

QsaKvCache qsa_kv_cache_view(QsaKvFormat format, void* base, int32_t capacity_tokens, int32_t tp) {
    const auto planes = qsa_kv_planes(format, capacity_tokens, tp);
    auto* bytes = static_cast<std::uint8_t*>(base);
    QsaKvCache cache;
    cache.format = format;
    cache.capacity_tokens = static_cast<int32_t>(pages_for(capacity_tokens) * kPageSize);
    cache.tp = tp;
    cache.k = bytes + planes[0].offset;
    if (format == QsaKvFormat::BF16) {
        cache.v = bytes + planes[1].offset;
        cache.k_scale = nullptr;
        cache.v_scale = nullptr;
    } else {
        cache.k_scale = bytes + planes[1].offset;
        cache.v = bytes + planes[2].offset;
        cache.v_scale = bytes + planes[3].offset;
    }
    return cache;
}

void qsa_kv_append(const QsaKvCache& cache, const __nv_bfloat16* k, const __nv_bfloat16* v,
                   int64_t v_ld, const int32_t* positions, int32_t tokens, cudaStream_t stream,
                   PageTableView pt) {
    require_tp(cache.tp);
    if (tokens <= 0) return;
    auto& q = sycl_rt::queue(stream);
    if (cache.tp == 1) {
        launch_kv_append<1>(q, cache, k, v, v_ld, positions, tokens, pt);
    } else {
        launch_kv_append<2>(q, cache, k, v, v_ld, positions, tokens, pt);
    }
}

void qsa_qk_norm_rope_kv_append(const QsaKvCache& cache, const __nv_bfloat16* qkv,
                                const float* q_norm, const float* k_norm, const int32_t* positions,
                                int32_t tokens, __nv_bfloat16* q_out, __nv_bfloat16* k_scratch,
                                cudaStream_t stream, PageTableView pt,
                                const int32_t* mrope_positions, const int32_t* mrope_delta) {
    require_tp(cache.tp);
    if (tokens <= 0) return;
    qsa_qk_norm_rope(qkv, q_norm, k_norm, positions, tokens, q_out, k_scratch, stream, cache.tp,
                     mrope_positions, mrope_delta, pt);
    const std::int64_t v_col = (cache.tp == 1) ? qsa::Geom<1>::ValueCol : qsa::Geom<2>::ValueCol;
    const std::int64_t qkv_ld = (cache.tp == 1) ? qsa::Geom<1>::QkvLd : qsa::Geom<2>::QkvLd;
    qsa_kv_append(cache, k_scratch, qkv + v_col, qkv_ld, positions, tokens, stream, pt);
}

size_t indexer_state_bytes(int32_t capacity_tokens) {
    const std::size_t blocks = static_cast<std::size_t>(capacity_tokens) / qsa::kBlock;
    return (qsa::kRing + blocks) * qsa::kIdxDim * sizeof(__nv_bfloat16);
}

void indexer_prepare(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                     const float* q_norm, const float* k_norm, __nv_bfloat16* ring,
                     __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, cudaStream_t stream,
                     PageTableView pt, const int32_t* mrope_positions, const int32_t* mrope_delta,
                     int32_t* mrope_ring) {
    if (tokens <= 0) return;
    auto& q = sycl_rt::queue(stream);

    // Kernel 1: prepare all query rows (4*T) and all completed block-key rows (reads ring before update).
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    const int max_rows = tokens * qsa::kIdxHeads + tokens / qsa::kBlock + 1;
    const std::size_t groups = static_cast<std::size_t>(div_up(max_rows, kSgPerWg));
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const int row = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                            static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int slot = paged_kv_slot(pt, 0);
            const __nv_bfloat16* slot_ring =
                ring + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;
            const std::int32_t* pt_row = paged_kv_slot_row(pt, 0);
            const std::int32_t* slot_mrope_ring =
                mrope_ring ? (mrope_ring + static_cast<std::int64_t>(slot) * qsa::kRing * 3)
                           : nullptr;
            const std::int32_t p0 = positions[0];
            const std::int32_t delta = (mrope_delta != nullptr) ? mrope_delta[slot] : 0;
            const int query_rows = tokens * qsa::kIdxHeads;
            const int block_begin = p0 / qsa::kBlock;
            const int block_end = (p0 + tokens) / qsa::kBlock;
            const int total_rows = query_rows + (block_end - block_begin);
            if (row >= total_rows) return;

            if (row < query_rows) {
                const int token = row / qsa::kIdxHeads;
                const int head = row % qsa::kIdxHeads;
                const __nv_bfloat16* src =
                    idx + static_cast<std::int64_t>(token) * qsa::kIdxLd + head * qsa::kIdxDim;
                float x[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int d = r * 32 + lane * 2;
                    x[r][0] = static_cast<float>(src[d]);
                    x[r][1] = static_cast<float>(src[d + 1]);
                }
                std::int32_t pt_pos, ph_pos, pw_pos;
                if (mrope_positions != nullptr) {
                    pt_pos = mrope_positions[static_cast<std::int64_t>(token) * 3 + 0];
                    ph_pos = mrope_positions[static_cast<std::int64_t>(token) * 3 + 1];
                    pw_pos = mrope_positions[static_cast<std::int64_t>(token) * 3 + 2];
                } else {
                    pt_pos = ph_pos = pw_pos = (p0 + token) + delta;
                }
                idx_norm_rope_sg16(sg, lane, x, q_norm, pt_pos, ph_pos, pw_pos,
                                   q_idx + static_cast<std::int64_t>(row) * qsa::kIdxDim);
                return;
            }

            const int block = block_begin + (row - query_rows);
            float sum[4][2] = {};
#pragma unroll
            for (int j = 0; j < qsa::kBlock; ++j) {
                const int pos = block * qsa::kBlock + j;
                const __nv_bfloat16* raw =
                    (pos >= p0) ? (idx + static_cast<std::int64_t>(pos - p0) * qsa::kIdxLd +
                                   qsa::kIdxHeads * qsa::kIdxDim)
                                : (slot_ring + (pos % qsa::kRing) * qsa::kIdxDim);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int d = r * 32 + lane * 2;
                    sum[r][0] += static_cast<float>(raw[d]);
                    sum[r][1] += static_cast<float>(raw[d + 1]);
                }
            }
            float x[4][2];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                x[r][0] = static_cast<float>(__float2bfloat16_rn(sum[r][0] * 0.25f));
                x[r][1] = static_cast<float>(__float2bfloat16_rn(sum[r][1] * 0.25f));
            }
            const int bpos = block * qsa::kBlock;
            std::int32_t bt, bh, bw;
            if (bpos >= p0) {
                if (mrope_positions != nullptr) {
                    const std::int64_t bi = static_cast<std::int64_t>(bpos - p0) * 3;
                    bt = mrope_positions[bi + 0];
                    bh = mrope_positions[bi + 1];
                    bw = mrope_positions[bi + 2];
                } else {
                    bt = bh = bw = bpos + delta;
                }
            } else if (slot_mrope_ring != nullptr) {
                const int mslot = (bpos % qsa::kRing) * 3;
                bt = slot_mrope_ring[mslot + 0];
                bh = slot_mrope_ring[mslot + 1];
                bw = slot_mrope_ring[mslot + 2];
            } else {
                bt = bh = bw = bpos + delta;
            }
            const int phys_block = (paged_kv_resolve_row(pt_row, block >> 4) << 4) | (block & 15);
            idx_norm_rope_sg16(sg, lane, x, k_norm, bt, bh, bw,
                               block_keys + static_cast<std::int64_t>(phys_block) * qsa::kIdxDim);
        });

    // Kernel 2: update raw-key ring (and optional M-RoPE position ring) with the batch's last min(T, 16) positions.
    q.parallel_for(
        sycl::nd_range<1>(256, 256),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int slot = paged_kv_slot(pt, 0);
            __nv_bfloat16* slot_ring =
                ring + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;
            std::int32_t* slot_mrope_ring =
                mrope_ring ? (mrope_ring + static_cast<std::int64_t>(slot) * qsa::kRing * 3)
                           : nullptr;
            const std::int32_t p0 = positions[0];
            const int first = (tokens > qsa::kRing) ? (tokens - qsa::kRing) : 0;
            const int count = tokens - first;
            const int units = count * 16;  // 16 x 16B chunks = 128 BF16 per row
            for (int u = tid; u < units; u += 256) {
                const int tok = first + u / 16;
                const int ch = u % 16;
                const auto val = *reinterpret_cast<const sycl::uint4*>(
                    idx + static_cast<std::int64_t>(tok) * qsa::kIdxLd +
                    qsa::kIdxHeads * qsa::kIdxDim + ch * 8);
                *reinterpret_cast<sycl::uint4*>(
                    slot_ring + ((p0 + tok) % qsa::kRing) * qsa::kIdxDim + ch * 8) = val;
            }
            if (slot_mrope_ring != nullptr && tid < count) {
                const int tok = first + tid;
                const int mslot = ((p0 + tok) % qsa::kRing) * 3;
                if (mrope_positions != nullptr) {
                    const std::int64_t ti = static_cast<std::int64_t>(tok) * 3;
                    slot_mrope_ring[mslot + 0] = mrope_positions[ti + 0];
                    slot_mrope_ring[mslot + 1] = mrope_positions[ti + 1];
                    slot_mrope_ring[mslot + 2] = mrope_positions[ti + 2];
                } else {
                    const std::int32_t delta = (mrope_delta != nullptr) ? mrope_delta[slot] : 0;
                    const std::int32_t rp = (p0 + tok) + delta;
                    slot_mrope_ring[mslot + 0] = rp;
                    slot_mrope_ring[mslot + 1] = rp;
                    slot_mrope_ring[mslot + 2] = rp;
                }
            }
        });
}

void indexer_prepare_batched(const __nv_bfloat16* idx, const int32_t* positions, int32_t tokens,
                             const float* q_norm, const float* k_norm, __nv_bfloat16* ring_base,
                             __nv_bfloat16* block_keys, __nv_bfloat16* q_idx, PageTableView pt,
                             cudaStream_t stream, const int32_t* mrope_delta,
                             int32_t* mrope_ring_base) {
    if (tokens <= 0) return;
    auto& q = sycl_rt::queue(stream);
    // 1 WG per token (5 SG16s = 80 threads): sg 0..3 = 4 query heads, sg 4 = completed block key.
    constexpr int kWg = 5 * 16;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(tokens) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int b = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            auto sg = item.get_sub_group();
            const int sg_id = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const int slot = paged_kv_slot(pt, b);
            const std::int32_t pos = positions[b];
            const std::int32_t delta = (mrope_delta != nullptr) ? mrope_delta[slot] : 0;
            __nv_bfloat16* slot_ring =
                ring_base + static_cast<std::int64_t>(slot) * qsa::kRing * qsa::kIdxDim;
            std::int32_t* slot_mrope_ring =
                mrope_ring_base
                    ? (mrope_ring_base + static_cast<std::int64_t>(slot) * qsa::kRing * 3)
                    : nullptr;

            if (sg_id < qsa::kIdxHeads) {
                const __nv_bfloat16* src =
                    idx + static_cast<std::int64_t>(b) * qsa::kIdxLd + sg_id * qsa::kIdxDim;
                float x[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int d = r * 32 + lane * 2;
                    x[r][0] = static_cast<float>(src[d]);
                    x[r][1] = static_cast<float>(src[d + 1]);
                }
                const std::int32_t rp = pos + delta;
                idx_norm_rope_sg16(
                    sg, lane, x, q_norm, rp, rp, rp,
                    q_idx + (static_cast<std::int64_t>(b) * qsa::kIdxHeads + sg_id) * qsa::kIdxDim);
            } else if ((pos & (qsa::kBlock - 1)) == (qsa::kBlock - 1)) {
                const int block = pos / qsa::kBlock;
                const int bpos = block * qsa::kBlock;
                float sum[4][2] = {};
#pragma unroll
                for (int j = 0; j < qsa::kBlock; ++j) {
                    const __nv_bfloat16* raw =
                        (j == qsa::kBlock - 1)
                            ? (idx + static_cast<std::int64_t>(b) * qsa::kIdxLd +
                               qsa::kIdxHeads * qsa::kIdxDim)
                            : (slot_ring + ((bpos + j) % qsa::kRing) * qsa::kIdxDim);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int d = r * 32 + lane * 2;
                        sum[r][0] += static_cast<float>(raw[d]);
                        sum[r][1] += static_cast<float>(raw[d + 1]);
                    }
                }
                float x[4][2];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    x[r][0] = static_cast<float>(__float2bfloat16_rn(sum[r][0] * 0.25f));
                    x[r][1] = static_cast<float>(__float2bfloat16_rn(sum[r][1] * 0.25f));
                }
                std::int32_t bt, bh, bw;
                if (slot_mrope_ring != nullptr) {
                    const int mslot = (bpos % qsa::kRing) * 3;
                    bt = slot_mrope_ring[mslot + 0];
                    bh = slot_mrope_ring[mslot + 1];
                    bw = slot_mrope_ring[mslot + 2];
                } else {
                    bt = bh = bw = bpos + delta;
                }
                const std::int32_t* pt_row = paged_kv_slot_row(pt, b);
                const int phys_block =
                    (paged_kv_resolve_row(pt_row, block >> 4) << 4) | (block & 15);
                idx_norm_rope_sg16(
                    sg, lane, x, k_norm, bt, bh, bw,
                    block_keys + static_cast<std::int64_t>(phys_block) * qsa::kIdxDim);
            }

            sycl::group_barrier(item.get_group());
            if (tid < 16) {
                const auto val = *reinterpret_cast<const sycl::uint4*>(
                    idx + static_cast<std::int64_t>(b) * qsa::kIdxLd +
                    qsa::kIdxHeads * qsa::kIdxDim + tid * 8);
                *reinterpret_cast<sycl::uint4*>(
                    slot_ring + (pos % qsa::kRing) * qsa::kIdxDim + tid * 8) = val;
            }
            if (tid == 0 && slot_mrope_ring != nullptr) {
                const int mslot = (pos % qsa::kRing) * 3;
                const std::int32_t rp = pos + delta;
                slot_mrope_ring[mslot + 0] = rp;
                slot_mrope_ring[mslot + 1] = rp;
                slot_mrope_ring[mslot + 2] = rp;
            }
        });
}

size_t indexer_score_workspace_bytes(int32_t tokens, int32_t max_blocks) {
    const std::size_t rows = static_cast<std::size_t>(std::min(tokens, kQueryChunk));
    return rows * static_cast<std::size_t>(score_ld(std::max(max_blocks, 0))) * sizeof(float);
}

void indexer_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* block_keys,
                        const int32_t* positions, int32_t tokens, int32_t max_blocks,
                        void* workspace, size_t workspace_bytes, int32_t* selected,
                        int32_t* counts, cudaStream_t stream, PageTableView pt) {
    if (tokens <= 0) return;
    if (max_blocks < 0) throw std::invalid_argument("indexer_score_topk: negative max_blocks");
    const bool need_scores = max_blocks > qsa::kTopBlocks;
    if (need_scores && workspace_bytes < indexer_score_workspace_bytes(tokens, max_blocks)) {
        throw std::invalid_argument("indexer_score_topk: workspace too small");
    }

    auto& q = sycl_rt::queue(stream);
    auto* scores = static_cast<float*>(workspace);
    const int ld = score_ld(max_blocks);

    for (int begin = 0; begin < tokens; begin += kQueryChunk) {
        const int chunk = std::min(kQueryChunk, tokens - begin);
        const __nv_bfloat16* q_chunk =
            q_idx + static_cast<std::int64_t>(begin) * qsa::kIdxHeads * qsa::kIdxDim;
        const int32_t* pos_chunk = positions + begin;
        int32_t* sel_chunk = selected + static_cast<std::int64_t>(begin) * qsa::kTopBlocks;
        int32_t* cnt_chunk = counts + begin;
        PageTableView chunk_pt = pt;
        if (chunk_pt.slot_ids) chunk_pt.slot_ids += begin;

        if (need_scores) {
            // 1 SG16 per (query, block), 8 SG16 per WG (128 threads).
            constexpr int kSgPerWg = 8;
            constexpr int kWg = kSgPerWg * 16;
            const int blk_groups = div_up(max_blocks, kSgPerWg);
            q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(chunk),
                                                 static_cast<std::size_t>(blk_groups) * kWg),
                                  sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int t = static_cast<int>(item.get_group(0));
                    const int nb = std::min(max_blocks, (pos_chunk[t] + 1) / qsa::kBlock);
                    if (nb <= qsa::kTopBlocks) return;
                    auto sg = item.get_sub_group();
                    const int b = static_cast<int>(item.get_group(1)) * kSgPerWg +
                                  static_cast<int>(sg.get_group_linear_id());
                    if (b >= nb) return;
                    const int lane = static_cast<int>(sg.get_local_linear_id());
                    const int d0 = lane * 8;

                    const std::int32_t* pt_row = paged_kv_slot_row(chunk_pt, t);
                    const int phys_b = (paged_kv_resolve_row(pt_row, b >> 4) << 4) | (b & 15);
                    const __nv_bfloat16* kb =
                        block_keys + static_cast<std::int64_t>(phys_b) * qsa::kIdxDim + d0;
                    float kv[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) kv[i] = static_cast<float>(kb[i]);

                    float total = 0.0f;
                    const __nv_bfloat16* qt =
                        q_chunk + static_cast<std::int64_t>(t) * qsa::kIdxHeads * qsa::kIdxDim;
#pragma unroll
                    for (int h = 0; h < qsa::kIdxHeads; ++h) {
                        const __nv_bfloat16* qh = qt + h * qsa::kIdxDim + d0;
                        float dot = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot = sycl::fma(static_cast<float>(qh[i]), kv[i], dot);
                        }
                        dot = sg16_sum(sg, dot);
                        total += sycl::fmax(dot, 0.0f);
                    }
                    if (lane == 0) {
                        scores[static_cast<std::int64_t>(t) * ld + b] = total / kIdxScoreDivisor;
                    }
                });
        }

        // Exact top-512 MSB-first radix select (ties -> lower block id), emitted strictly ascending.
        constexpr int kSelWg = 256;  // 16 SG16 subgroups
        constexpr int kSelSg = kSelWg / 16;
        q.submit([&](sycl::handler& cgh) {
            sycl::local_accessor<int, 1> hist(256, cgh);
            sycl::local_accessor<std::uint32_t, 1> state_u32(4, cgh);  // [prefix, mask, want, done]
            sycl::local_accessor<int, 1> sg_gt(kSelSg, cgh);
            sycl::local_accessor<int, 1> sg_eq(kSelSg, cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<std::size_t>(chunk) * kSelWg, kSelWg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const int t = static_cast<int>(item.get_group_linear_id());
                    const int tid = static_cast<int>(item.get_local_linear_id());
                    auto sg = item.get_sub_group();
                    const int sg_id = static_cast<int>(sg.get_group_linear_id());
                    const int lane = static_cast<int>(sg.get_local_linear_id());

                    const int nb = std::min(max_blocks, (pos_chunk[t] + 1) / qsa::kBlock);
                    int32_t* out = sel_chunk + static_cast<std::int64_t>(t) * qsa::kTopBlocks;
                    if (nb <= qsa::kTopBlocks) {
                        if (tid == 0) cnt_chunk[t] = nb;
                        for (int b = tid; b < nb; b += kSelWg) out[b] = b;
                        return;
                    }
                    if (tid == 0) {
                        cnt_chunk[t] = qsa::kTopBlocks;
                        state_u32[0] = 0u;                           // prefix
                        state_u32[1] = 0u;                           // mask
                        state_u32[2] = static_cast<std::uint32_t>(qsa::kTopBlocks);  // want
                        state_u32[3] = 0u;                           // done flag
                    }
                    sycl::group_barrier(item.get_group());

                    const float* srow = scores + static_cast<std::int64_t>(t) * ld;
                    const int seg_begin =
                        static_cast<int>((static_cast<std::int64_t>(nb) * sg_id) / kSelSg);
                    const int seg_end =
                        static_cast<int>((static_cast<std::int64_t>(nb) * (sg_id + 1)) / kSelSg);

                    // 4 MSB-first 8-bit radix passes.
                    for (int pass = 0; pass < 4; ++pass) {
                        if (state_u32[3] != 0u) break;
                        const std::uint32_t prefix = state_u32[0];
                        const std::uint32_t mask = state_u32[1];
                        const int shift = 24 - pass * 8;

                        hist[tid] = 0;
                        sycl::group_barrier(item.get_group());

                        for (int b = seg_begin + lane; b < seg_end; b += 16) {
                            const std::uint32_t k = ordered_score_bits(srow[b]);
                            if ((k & mask) == prefix) {
                                const int d = static_cast<int>((k >> shift) & 0xffu);
                                sycl::atomic_ref<int, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>
                                    href(hist[d]);
                                href.fetch_add(1);
                            }
                        }
                        sycl::group_barrier(item.get_group());

                        if (tid == 0) {
                            int want = static_cast<int>(state_u32[2]);
                            int chosen = 0;
                            int bucket = 0;
                            for (int d = 255; d >= 0; --d) {
                                const int c = hist[d];
                                if (c >= want) {
                                    chosen = d;
                                    bucket = c;
                                    break;
                                }
                                want -= c;
                            }
                            state_u32[0] = prefix | (static_cast<std::uint32_t>(chosen) << shift);
                            state_u32[1] = mask | (0xffu << shift);
                            state_u32[2] = static_cast<std::uint32_t>(want);
                            if (bucket == want) state_u32[3] = 1u;
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    const std::uint32_t prefix = state_u32[0];
                    const std::uint32_t mask = state_u32[1];
                    const int want = static_cast<int>(state_u32[2]);

                    // Count gt and eq per contiguous subgroup segment.
                    int my_gt = 0;
                    int my_eq = 0;
                    for (int b = seg_begin + lane; b < seg_end; b += 16) {
                        const std::uint32_t k = ordered_score_bits(srow[b]) & mask;
                        if (k > prefix) ++my_gt;
                        else if (k == prefix) ++my_eq;
                    }
                    const int tot_gt = sycl::reduce_over_group(sg, my_gt, sycl::plus<int>{});
                    const int tot_eq = sycl::reduce_over_group(sg, my_eq, sycl::plus<int>{});
                    if (lane == 0) {
                        sg_gt[sg_id] = tot_gt;
                        sg_eq[sg_id] = tot_eq;
                    }
                    sycl::group_barrier(item.get_group());

                    int slot = 0;
                    int eq_rank = 0;
                    for (int w = 0; w < sg_id; ++w) {
                        const int take_eq =
                            std::min(sg_eq[w], std::max(0, want - eq_rank));
                        slot += sg_gt[w] + take_eq;
                        eq_rank += sg_eq[w];
                    }

                    // Emit strictly ascending block IDs with lower-ID tie-break on == prefix.
                    for (int base = seg_begin; base < seg_end; base += 16) {
                        const int b = base + lane;
                        const bool valid = b < seg_end;
                        const std::uint32_t k = valid ? (ordered_score_bits(srow[b]) & mask) : 0u;
                        const bool is_eq = valid && (k == prefix);
                        const int eq_off =
                            sycl::exclusive_scan_over_group(sg, is_eq ? 1 : 0, sycl::plus<int>{});
                        const bool take =
                            valid && (k > prefix || (is_eq && (eq_rank + eq_off < want)));
                        const int take_off =
                            sycl::exclusive_scan_over_group(sg, take ? 1 : 0, sycl::plus<int>{});
                        if (take) out[slot + take_off] = b;
                        eq_rank += sycl::reduce_over_group(sg, is_eq ? 1 : 0, sycl::plus<int>{});
                        slot += sycl::reduce_over_group(sg, take ? 1 : 0, sycl::plus<int>{});
                    }
                });
        });
    }
}

int32_t qsa_attention_splits(int32_t tokens) {
    if (tokens > kSplitTokenLimit) return 1;
    return kDecodeSplits;
}

size_t qsa_attention_workspace_bytes(int32_t max_tokens, int32_t tp) {
    require_tp(tp);
    std::size_t bytes = 0;
    for (int32_t t = 1; t <= std::min(max_tokens, kSplitTokenLimit); ++t) {
        bytes = std::max(bytes, split_workspace_bytes(t, qsa_attention_splits(t), tp));
    }
    return bytes;
}

void qsa_attention(const QsaKvCache& cache, const __nv_bfloat16* q_in, const __nv_bfloat16* qkv,
                   const int32_t* positions, const int32_t* selected, const int32_t* counts,
                   int32_t tokens, void* workspace, size_t workspace_bytes, __nv_bfloat16* out,
                   cudaStream_t stream, PageTableView pt) {
    require_tp(cache.tp);
    if (tokens <= 0) return;
    const int32_t splits = qsa_attention_splits(tokens);
    float* part_o = nullptr;
    float* part_ml = nullptr;
    if (splits > 1) {
        if (workspace_bytes < split_workspace_bytes(tokens, splits, cache.tp)) {
            throw std::invalid_argument("qsa_attention: workspace too small");
        }
        const std::size_t kv_heads = static_cast<std::size_t>(qsa::kKvHeads / cache.tp);
        const std::size_t units =
            static_cast<std::size_t>(tokens) * kv_heads * splits * qsa::kGroup;
        part_o = static_cast<float*>(workspace);
        part_ml = part_o + units * qsa::kHeadDim;
    }
    auto& q = sycl_rt::queue(stream);
    if (cache.tp == 1) {
        dispatch_attention<1>(q, cache, q_in, qkv, positions, selected, counts, tokens, splits,
                              part_o, part_ml, out, pt);
    } else {
        dispatch_attention<2>(q, cache, q_in, qkv, positions, selected, counts, tokens, splits,
                              part_o, part_ml, out, pt);
    }
}

}  // namespace qwengine::kernels
