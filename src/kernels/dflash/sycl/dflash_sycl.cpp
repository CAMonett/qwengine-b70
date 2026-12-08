// SYCL implementation of DFlash2 speculative decoding kernels for Qwen4-35B-A3B:
// - Unified SG16 kernels (zero FP64 on device for full BMG + PVC portability)
// - Tap capture, plain BF16 RMSNorm, context KV ring write (NeoX RoPE theta=1e7),
//   fused block embed + LN0, dynamic grouped 2-tap conv prepare/finish+add+RMSNorm,
//   block QK norm + RoPE, Split-K SWA GQA attention, supplement FP8/BF16 scoring,
//   exact 2-stage SG16 bitonic top-16 extraction, and lazy sequential candidate selector.

#include "kernels/dflash/dflash.h"

#include "core/device.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;

// Pure-FP32 (hi + lo) representation of 1 / 1e7^(2*i/128) for i = 0..63.
// Avoids FP64 in device code so BMG (no native FP64) and PVC both execute cleanly with high accuracy.
inline constexpr double kDflashRopeInvFreqF64[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
};

struct RopeFreqPair {
    float hi[64];
    float lo[64];
};

constexpr RopeFreqPair make_rope_freq_pair() {
    RopeFreqPair p{};
    for (int i = 0; i < 64; ++i) {
        p.hi[i] = static_cast<float>(kDflashRopeInvFreqF64[i]);
        p.lo[i] = static_cast<float>(kDflashRopeInvFreqF64[i] - static_cast<double>(p.hi[i]));
    }
    return p;
}

inline constexpr RopeFreqPair kRopeFreq = make_rope_freq_pair();

inline void df_rope_sincos(std::int32_t pos, int pair, float& sine, float& cosine) {
    const float pf = static_cast<float>(pos);
    // Double-float angle with exact Cody-Waite 2*pi reduction in FP32.
    const float a_hi = pf * kRopeFreq.hi[pair];
    const float a_err = sycl::fma(pf, kRopeFreq.hi[pair], -a_hi);
    const float a_lo = sycl::fma(pf, kRopeFreq.lo[pair], a_err);
    constexpr float kInvTwoPi = 0.15915494309189534f;
    constexpr float kTwoPiHi  = 6.2831854820251465f;
    constexpr float kTwoPiLo  = -1.7484555314695172e-07f;
    const float k = sycl::rint((a_hi + a_lo) * kInvTwoPi);
    const float r = sycl::fma(-k, kTwoPiHi, a_hi) + sycl::fma(-k, kTwoPiLo, a_lo);
    sine = sycl::sin(r);
    cosine = sycl::cos(r);
}

template <typename LocalAcc>
inline float block_sum_256_sg16(sycl::nd_item<1> item, float v, LocalAcc& smem) {
    auto sg = item.get_sub_group();
    v = sg16_sum(sg, v);
    if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = v;
    sycl::group_barrier(item.get_group());
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += smem[w];
    sycl::group_barrier(item.get_group());
    return tot;
}

template <typename LocalAcc>
inline float block_sum_64_sg16(sycl::nd_item<2> item, float v, LocalAcc& smem) {
    auto sg = item.get_sub_group();
    v = sg16_sum(sg, v);
    if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = v;
    sycl::group_barrier(item.get_group());
    const float tot = smem[0] + smem[1] + smem[2] + smem[3];
    sycl::group_barrier(item.get_group());
    return tot;
}

inline std::uint32_t df_ordered_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline std::uint64_t df_order_key(float value, std::int32_t id) {
    if (id == INT_MAX) return 0ull;
    return (static_cast<std::uint64_t>(df_ordered_bits(value)) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

inline float df_key_score(std::uint64_t key) {
    const std::uint32_t ord = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits = (ord & 0x80000000u) != 0 ? (ord ^ 0x80000000u) : ~ord;
    return sycl::bit_cast<float>(bits);
}

inline std::int32_t df_key_id(std::uint64_t key) {
    if (key == 0ull) return INT_MAX;
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

inline std::uint64_t df_splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline float df_sampling_uniform(unsigned long long seed, int position, int purpose,
                                 unsigned int sub) {
    std::uint64_t key = static_cast<std::uint64_t>(seed);
    key = df_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = df_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

inline std::uint64_t df_sg16_bitonic_merge_desc(sycl::sub_group sg, std::uint64_t v, int lane) {
#pragma unroll
    for (int stride = 8; stride > 0; stride >>= 1) {
        const std::uint64_t o =
            sycl::permute_group_by_xor(sg, v, static_cast<unsigned int>(stride));
        const bool take_max = ((lane & stride) == 0);
        v = take_max ? (v > o ? v : o) : (v < o ? v : o);
    }
    return v;
}

inline std::uint64_t df_sg16_bitonic_sort(sycl::sub_group sg, std::uint64_t v, int lane,
                                          bool asc_out) {
#pragma unroll
    for (int size = 2; size <= 16; size <<= 1) {
        const bool dir_asc = (((lane & size) != 0) != asc_out);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const std::uint64_t o =
                sycl::permute_group_by_xor(sg, v, static_cast<unsigned int>(stride));
            const bool lo_lane = ((lane & stride) == 0);
            const bool take_max = (lo_lane != dir_asc);
            v = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

// Merge 16 incoming keys into sorted top16 held across the 16 lanes of SG16.
inline std::uint64_t df_sg16_merge_top16(sycl::sub_group sg, std::uint64_t top16,
                                         std::uint64_t cand, int lane) {
    const std::uint64_t thresh = sycl::select_from_group(sg, top16, 15u);
    if (!sycl::any_of_group(sg, cand > thresh)) return top16;
    const std::uint64_t cand_asc = df_sg16_bitonic_sort(sg, cand, lane, true);
    const std::uint64_t hi = (top16 > cand_asc) ? top16 : cand_asc;
    return df_sg16_bitonic_merge_desc(sg, hi, lane);
}

template <int MaxRows>
void launch_score_supplement_fp8(sycl::queue& q, const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, const std::uint8_t* lm_codes_hi,
                                 const __nv_bfloat16* lm_scales_hi, std::int32_t split_row) {
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    constexpr std::size_t kGroups = static_cast<std::size_t>(kDflashMaxSupplement / kSgPerWg);

    q.parallel_for(
        sycl::nd_range<1>(kGroups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int n_supp = std::min(*supp_count_dev, kDflashMaxSupplement);
            auto sg = item.get_sub_group();
            const int r = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                          static_cast<int>(sg.get_group_linear_id());
            if (r >= n_supp) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const std::int32_t tok = supp_ids[r];
            const bool use_hi = (lm_codes_hi != nullptr && tok >= split_row);
            const std::int32_t local_tok = use_hi ? (tok - split_row) : tok;
            const std::uint8_t* wrow = (use_hi ? lm_codes_hi : lm_codes) +
                                       static_cast<std::int64_t>(local_tok) * kDflashHidden;
            const float scale = static_cast<float>((use_hi ? lm_scales_hi : lm_scales)[local_tok]);

            float acc[MaxRows];
#pragma unroll
            for (int s = 0; s < MaxRows; ++s) acc[s] = 0.0f;

            // K = 2048 = 8 chunks * 16 lanes * 16 elements/lane.
            for (int c = 0; c < 8; ++c) {
                const int col = (c * 16 + lane) * 16;
                const auto wq = *reinterpret_cast<const sycl::uint4*>(wrow + col);
                const std::uint32_t words[4] = {wq.x(), wq.y(), wq.z(), wq.w()};
                float wf[16];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const sycl::half2 a =
                        e4m3x2_to_half2(static_cast<std::uint16_t>(words[i] & 0xffffu));
                    const sycl::half2 b = e4m3x2_to_half2(static_cast<std::uint16_t>(words[i] >> 16));
                    wf[4 * i + 0] = static_cast<float>(a.x());
                    wf[4 * i + 1] = static_cast<float>(a.y());
                    wf[4 * i + 2] = static_cast<float>(b.x());
                    wf[4 * i + 3] = static_cast<float>(b.y());
                }
                for (int s = 0; s < rows; ++s) {
                    const __nv_bfloat16* xp = x + static_cast<std::int64_t>(s) * kDflashHidden + col;
                    alignas(16) __nv_bfloat16 xb0[8];
                    alignas(16) __nv_bfloat16 xb1[8];
                    *reinterpret_cast<sycl::uint4*>(xb0) =
                        *reinterpret_cast<const sycl::uint4*>(xp);
                    *reinterpret_cast<sycl::uint4*>(xb1) =
                        *reinterpret_cast<const sycl::uint4*>(xp + 8);
                    float a = acc[s];
#pragma unroll
                    for (int j = 0; j < 8; ++j) a = sycl::fma(wf[j], static_cast<float>(xb0[j]), a);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        a = sycl::fma(wf[8 + j], static_cast<float>(xb1[j]), a);
                    }
                    acc[s] = a;
                }
            }
            for (int s = 0; s < rows; ++s) {
                const float tot = sg16_sum(sg, acc[s]);
                if (lane == 0) {
                    supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] =
                        tot * scale;
                }
            }
        });
}

}  // namespace

// ------------------------------------------------------------------ public API

void dflash_capture_tap(const __nv_bfloat16* mix, std::int32_t T, std::int32_t row_offset,
                        std::int32_t slot, __nv_bfloat16* feat_out, cudaStream_t stream) {
    const std::int32_t count = T - row_offset;
    if (count <= 0) return;
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(count) * 256, 256),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int out_t = static_cast<int>(item.get_group_linear_id());
            const int in_t = row_offset + out_t;
            const int tid = static_cast<int>(item.get_local_linear_id());
            const auto* src = reinterpret_cast<const sycl::uint4*>(
                mix + static_cast<std::int64_t>(in_t) * kDflashHidden);
            auto* dst = reinterpret_cast<sycl::uint4*>(
                feat_out + static_cast<std::int64_t>(out_t) * (kDflashNumTaps * kDflashHidden) +
                static_cast<std::int64_t>(slot) * kDflashHidden);
            dst[tid] = src[tid];
        });
}

void dflash_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int32_t T, float eps,
                         __nv_bfloat16* out, cudaStream_t stream) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T) * 256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int t = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                alignas(16) __nv_bfloat16 xb[8];
                alignas(16) __nv_bfloat16 wb[8];
                *reinterpret_cast<sycl::uint4*>(xb) = reinterpret_cast<const sycl::uint4*>(
                    x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
                *reinterpret_cast<sycl::uint4*>(wb) =
                    reinterpret_cast<const sycl::uint4*>(w)[tid];
                float vals[8];
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = static_cast<float>(xb[i]);
                    ss = sycl::fma(vals[i], vals[i], ss);
                }
                const float rstd =
                    sycl::rsqrt(block_sum_256_sg16(item, ss, smem) * (1.0f / float(kDflashHidden)) +
                                eps);
                alignas(16) __nv_bfloat16 ob[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ob[i] = __float2bfloat16_rn(vals[i] * rstd * static_cast<float>(wb[i]));
                }
                reinterpret_cast<sycl::uint4*>(
                    out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
                    *reinterpret_cast<const sycl::uint4*>(ob);
            });
    });
}

void dflash_context_kv_write(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                             const std::int32_t* pos0_dev, const std::int32_t* valid_count_dev,
                             std::int32_t T, std::int32_t pos0_host, std::int32_t ring_cap,
                             float eps, __nv_bfloat16* k_ring, __nv_bfloat16* v_ring,
                             cudaStream_t stream, const std::int32_t* single_slot,
                             std::size_t slot_stride_elems) {
    if (T <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write: ring_cap must be power of 2");
    }
    auto& q = sycl_rt::queue(stream);
    const std::int32_t ring_mask = ring_cap - 1;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(4, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(T),
                                             static_cast<std::size_t>(2 * kDflashKvHeads) * 64),
                              sycl::range<2>(1, 64)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int t = static_cast<int>(item.get_group(0));
                if (valid_count_dev && t >= *valid_count_dev) return;
                const int head = static_cast<int>(item.get_group(1));
                const int tid = static_cast<int>(item.get_local_id(1));  // 0..63

                const std::int64_t slot_off =
                    single_slot
                        ? static_cast<std::int64_t>(*single_slot) *
                              static_cast<std::int64_t>(slot_stride_elems)
                        : 0;
                const std::int32_t pos = (pos0_dev ? *pos0_dev : pos0_host) + t;
                const std::int32_t slot = pos & ring_mask;
                const __nv_bfloat16* row =
                    kv_raw + static_cast<std::int64_t>(t) * (2 * kDflashKvDim);

                if (head >= kDflashKvHeads) {
                    const int vh = head - kDflashKvHeads;
                    const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
                    __nv_bfloat16* dst = v_ring + slot_off +
                                         static_cast<std::int64_t>(slot) * kDflashKvDim +
                                         vh * kDflashHeadDim;
                    dst[tid] = src[tid];
                    dst[tid + 64] = src[tid + 64];
                    return;
                }

                const __nv_bfloat16* src = row + head * kDflashHeadDim;
                const float x0 = static_cast<float>(src[tid]);
                const float x1 = static_cast<float>(src[tid + 64]);
                const float total_ss = block_sum_64_sg16(item, x0 * x0 + x1 * x1, smem);
                const float rstd = sycl::rsqrt(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

                const float n0 = x0 * rstd * static_cast<float>(k_norm_w[tid]);
                const float n1 = x1 * rstd * static_cast<float>(k_norm_w[tid + 64]);
                float s, c;
                df_rope_sincos(pos, tid, s, c);

                __nv_bfloat16* dst = k_ring + slot_off +
                                     static_cast<std::int64_t>(slot) * kDflashKvDim +
                                     head * kDflashHeadDim;
                dst[tid] = __float2bfloat16_rn(n0 * c - n1 * s);
                dst[tid + 64] = __float2bfloat16_rn(n1 * c + n0 * s);
            });
    });
}

void dflash_context_kv_write_batched(const __nv_bfloat16* kv_raw, const __nv_bfloat16* k_norm_w,
                                     const std::int32_t* positions, const std::int32_t* slot_ids,
                                     std::int32_t B, std::int32_t ring_cap,
                                     std::size_t slot_stride_elems, float eps,
                                     __nv_bfloat16* k_ring_base, __nv_bfloat16* v_ring_base,
                                     cudaStream_t stream) {
    if (B <= 0) return;
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_context_kv_write_batched: ring_cap must be power of 2");
    }
    auto& q = sycl_rt::queue(stream);
    const std::int32_t ring_mask = ring_cap - 1;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(4, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(B),
                                             static_cast<std::size_t>(2 * kDflashKvHeads) * 64),
                              sycl::range<2>(1, 64)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int b = static_cast<int>(item.get_group(0));
                const int head = static_cast<int>(item.get_group(1));
                const int tid = static_cast<int>(item.get_local_id(1));  // 0..63

                const std::int64_t slot_off =
                    static_cast<std::int64_t>(slot_ids[b]) *
                    static_cast<std::int64_t>(slot_stride_elems);
                const std::int32_t pos = positions[b];
                const std::int32_t ring_pos = pos & ring_mask;
                const __nv_bfloat16* row =
                    kv_raw + static_cast<std::int64_t>(b) * (2 * kDflashKvDim);

                if (head >= kDflashKvHeads) {
                    const int vh = head - kDflashKvHeads;
                    const __nv_bfloat16* src = row + kDflashKvDim + vh * kDflashHeadDim;
                    __nv_bfloat16* dst = v_ring_base + slot_off +
                                         static_cast<std::int64_t>(ring_pos) * kDflashKvDim +
                                         vh * kDflashHeadDim;
                    dst[tid] = src[tid];
                    dst[tid + 64] = src[tid + 64];
                    return;
                }

                const __nv_bfloat16* src = row + head * kDflashHeadDim;
                const float x0 = static_cast<float>(src[tid]);
                const float x1 = static_cast<float>(src[tid + 64]);
                const float total_ss = block_sum_64_sg16(item, x0 * x0 + x1 * x1, smem);
                const float rstd = sycl::rsqrt(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

                const float n0 = x0 * rstd * static_cast<float>(k_norm_w[tid]);
                const float n1 = x1 * rstd * static_cast<float>(k_norm_w[tid + 64]);
                float s, c;
                df_rope_sincos(pos, tid, s, c);

                __nv_bfloat16* dst = k_ring_base + slot_off +
                                     static_cast<std::int64_t>(ring_pos) * kDflashKvDim +
                                     head * kDflashHeadDim;
                dst[tid] = __float2bfloat16_rn(n0 * c - n1 * s);
                dst[tid + 64] = __float2bfloat16_rn(n1 * c + n0 * s);
            });
    });
}

void dflash_embed_block(const __nv_bfloat16* embed_table, const std::int32_t* anchor_dev,
                        std::int32_t mask_token_id, const __nv_bfloat16* ln0_w, std::int32_t B,
                        float eps, __nv_bfloat16* x_out, __nv_bfloat16* norm0_out,
                        const std::int32_t* pos0_dev, const std::int32_t* add_count_dev,
                        std::int32_t* frontier_out, cudaStream_t stream) {
    auto& q = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(B) * 256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int t = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                if (t == 0 && tid == 0 && frontier_out != nullptr) {
                    const std::int32_t p0 = pos0_dev ? *pos0_dev : 0;
                    const std::int32_t add = add_count_dev ? *add_count_dev : 0;
                    *frontier_out = p0 + add;
                }
                const std::int32_t tok = (t == 0) ? *anchor_dev : mask_token_id;
                const auto xv = reinterpret_cast<const sycl::uint4*>(
                    embed_table + static_cast<std::int64_t>(tok) * kDflashHidden)[tid];
                reinterpret_cast<sycl::uint4*>(
                    x_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] = xv;

                alignas(16) __nv_bfloat16 xb[8];
                alignas(16) __nv_bfloat16 wb[8];
                *reinterpret_cast<sycl::uint4*>(xb) = xv;
                *reinterpret_cast<sycl::uint4*>(wb) =
                    reinterpret_cast<const sycl::uint4*>(ln0_w)[tid];
                float vals[8];
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    vals[i] = static_cast<float>(xb[i]);
                    ss = sycl::fma(vals[i], vals[i], ss);
                }
                const float rstd =
                    sycl::rsqrt(block_sum_256_sg16(item, ss, smem) * (1.0f / float(kDflashHidden)) +
                                eps);
                alignas(16) __nv_bfloat16 ob[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ob[i] = __float2bfloat16_rn(vals[i] * rstd * static_cast<float>(wb[i]));
                }
                reinterpret_cast<sycl::uint4*>(
                    norm0_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
                    *reinterpret_cast<const sycl::uint4*>(ob);
            });
    });
}

void dflash_conv_prepare(const __nv_bfloat16* x, const __nv_bfloat16* proj_out,
                         const __nv_bfloat16* base_kernel, std::int32_t B, __nv_bfloat16* y_out,
                         cudaStream_t stream) {
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(B) * 256, 256),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int t = static_cast<int>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int g = tid >> 1;

            const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
            const float d0 = static_cast<float>(proj_row[0 * kDflashConvGroups + g]);
            const float d1 = static_cast<float>(proj_row[1 * kDflashConvGroups + g]);

            alignas(16) __nv_bfloat16 b0[8], b1[8], x0[8], x1[8];
            *reinterpret_cast<sycl::uint4*>(b0) =
                reinterpret_cast<const sycl::uint4*>(base_kernel + 0 * kDflashHidden)[tid];
            *reinterpret_cast<sycl::uint4*>(b1) =
                reinterpret_cast<const sycl::uint4*>(base_kernel + 1 * kDflashHidden)[tid];
            *reinterpret_cast<sycl::uint4*>(x0) = reinterpret_cast<const sycl::uint4*>(
                x + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
            if (t >= 1) {
                *reinterpret_cast<sycl::uint4*>(x1) = reinterpret_cast<const sycl::uint4*>(
                    x + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
            }
            alignas(16) __nv_bfloat16 ob[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float acc = (static_cast<float>(b0[i]) + d0) * static_cast<float>(x0[i]);
                if (t >= 1) acc += (static_cast<float>(b1[i]) + d1) * static_cast<float>(x1[i]);
                ob[i] = __float2bfloat16_rn(acc);
            }
            reinterpret_cast<sycl::uint4*>(
                y_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
                *reinterpret_cast<const sycl::uint4*>(ob);
        });
}

void dflash_conv_finish_add_rmsnorm(const __nv_bfloat16* sub_out, const __nv_bfloat16* proj_out,
                                    const __nv_bfloat16* base_kernel,
                                    __nv_bfloat16* residual_inout, const __nv_bfloat16* norm_w,
                                    std::int32_t B, std::int32_t norm_start_row, float eps,
                                    __nv_bfloat16* norm_out, cudaStream_t stream) {
    auto& q = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(B) * 256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int t = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                const int g = tid >> 1;

                const __nv_bfloat16* proj_row = proj_out + static_cast<std::int64_t>(t) * 512;
                const float d0 = static_cast<float>(proj_row[2 * kDflashConvGroups + g]);
                const float d1 = static_cast<float>(proj_row[3 * kDflashConvGroups + g]);

                alignas(16) __nv_bfloat16 b0[8], b1[8], x0[8], x1[8], rb[8];
                *reinterpret_cast<sycl::uint4*>(b0) =
                    reinterpret_cast<const sycl::uint4*>(base_kernel + 2 * kDflashHidden)[tid];
                *reinterpret_cast<sycl::uint4*>(b1) =
                    reinterpret_cast<const sycl::uint4*>(base_kernel + 3 * kDflashHidden)[tid];
                *reinterpret_cast<sycl::uint4*>(x0) = reinterpret_cast<const sycl::uint4*>(
                    sub_out + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
                *reinterpret_cast<sycl::uint4*>(rb) = reinterpret_cast<const sycl::uint4*>(
                    residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid];
                if (t >= 1) {
                    *reinterpret_cast<sycl::uint4*>(x1) = reinterpret_cast<const sycl::uint4*>(
                        sub_out + static_cast<std::int64_t>(t - 1) * kDflashHidden)[tid];
                }

                float svals[8];
                float ss = 0.0f;
                alignas(16) __nv_bfloat16 rnewb[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float acc = (static_cast<float>(b0[i]) + d0) * static_cast<float>(x0[i]);
                    if (t >= 1) {
                        acc += (static_cast<float>(b1[i]) + d1) * static_cast<float>(x1[i]);
                    }
                    const float conv_bf16 = static_cast<float>(__float2bfloat16_rn(acc));
                    const __nv_bfloat16 sb =
                        __float2bfloat16_rn(conv_bf16 + static_cast<float>(rb[i]));
                    rnewb[i] = sb;
                    svals[i] = static_cast<float>(sb);
                    ss = sycl::fma(svals[i], svals[i], ss);
                }
                reinterpret_cast<sycl::uint4*>(
                    residual_inout + static_cast<std::int64_t>(t) * kDflashHidden)[tid] =
                    *reinterpret_cast<const sycl::uint4*>(rnewb);

                if (t < norm_start_row) return;
                const float rstd =
                    sycl::rsqrt(block_sum_256_sg16(item, ss, smem) * (1.0f / float(kDflashHidden)) +
                                eps);
                alignas(16) __nv_bfloat16 wb[8], nob[8];
                *reinterpret_cast<sycl::uint4*>(wb) =
                    reinterpret_cast<const sycl::uint4*>(norm_w)[tid];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    nob[i] = __float2bfloat16_rn(svals[i] * rstd * static_cast<float>(wb[i]));
                }
                reinterpret_cast<sycl::uint4*>(
                    norm_out + static_cast<std::int64_t>(t - norm_start_row) * kDflashHidden)[tid] =
                    *reinterpret_cast<const sycl::uint4*>(nob);
            });
    });
}

void dflash_qk_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, const std::int32_t* frontier_dev,
                         std::int32_t B, float eps, __nv_bfloat16* q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* v_out, cudaStream_t stream, std::int32_t hop_offset) {
    auto& q = sycl_rt::queue(stream);
    const std::size_t n_heads = static_cast<std::size_t>(kDflashQHeads + 2 * kDflashKvHeads);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(4, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(B), n_heads * 64),
                              sycl::range<2>(1, 64)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int t = static_cast<int>(item.get_group(0));
                const int head = static_cast<int>(item.get_group(1));
                const int tid = static_cast<int>(item.get_local_id(1));  // 0..63
                const __nv_bfloat16* row =
                    qkv + static_cast<std::int64_t>(t) * (kDflashHidden + 2 * kDflashKvDim);

                if (head >= kDflashQHeads + kDflashKvHeads) {
                    const int vh = head - (kDflashQHeads + kDflashKvHeads);
                    const __nv_bfloat16* src =
                        row + kDflashHidden + kDflashKvDim + vh * kDflashHeadDim;
                    __nv_bfloat16* dst = v_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                                         vh * kDflashHeadDim;
                    dst[tid] = src[tid];
                    dst[tid + 64] = src[tid + 64];
                    return;
                }

                const bool is_q = head < kDflashQHeads;
                const __nv_bfloat16* src =
                    is_q ? (row + head * kDflashHeadDim)
                         : (row + kDflashHidden + (head - kDflashQHeads) * kDflashHeadDim);
                const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

                const float x0 = static_cast<float>(src[tid]);
                const float x1 = static_cast<float>(src[tid + 64]);
                const float total_ss = block_sum_64_sg16(item, x0 * x0 + x1 * x1, smem);
                const float rstd = sycl::rsqrt(total_ss * (1.0f / float(kDflashHeadDim)) + eps);

                const float n0 = x0 * rstd * static_cast<float>(nw[tid]);
                const float n1 = x1 * rstd * static_cast<float>(nw[tid + 64]);
                float s, c;
                df_rope_sincos(*frontier_dev + hop_offset + t, tid, s, c);

                __nv_bfloat16* dst =
                    is_q ? (q_out + static_cast<std::int64_t>(t) * kDflashHidden +
                            head * kDflashHeadDim)
                         : (k_out + static_cast<std::int64_t>(t) * kDflashKvDim +
                            (head - kDflashQHeads) * kDflashHeadDim);
                dst[tid] = __float2bfloat16_rn(n0 * c - n1 * s);
                dst[tid + 64] = __float2bfloat16_rn(n1 * c + n0 * s);
            });
    });
}

void dflash_swa_attention(const __nv_bfloat16* q_in, const __nv_bfloat16* k_block,
                          const __nv_bfloat16* v_block, const __nv_bfloat16* k_ring,
                          const __nv_bfloat16* v_ring, const std::int32_t* frontier_dev,
                          std::int32_t B, std::int32_t sliding_window, std::int32_t ring_cap,
                          bool is_causal, __nv_bfloat16* attn_out, float* split_ws,
                          cudaStream_t stream, const std::int32_t* single_slot,
                          std::size_t slot_stride_elems, std::int32_t hop_offset) {
    if ((ring_cap & (ring_cap - 1)) != 0) {
        throw std::invalid_argument("dflash_swa_attention: ring_cap must be power of 2");
    }
    auto& q = sycl_rt::queue(stream);
    const std::int32_t ring_mask = ring_cap - 1;

    // Stage 1: Split-K over kDflashAttnSplits=32 splits, 2 KV heads, 4 Q-pairs (8 SG16/WG = 128 threads).
    constexpr int kTileKeys = 16;
    constexpr int kWg = 128;  // 8 SG16 subgroups = B=8 queries; lane owns 8 dims of D=128
    const std::size_t n_wgs = static_cast<std::size_t>(kDflashAttnSplits) * kDflashKvHeads * 4;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<__nv_bfloat16, 1> s_k(kTileKeys * kDflashHeadDim, cgh);
        sycl::local_accessor<__nv_bfloat16, 1> s_v(kTileKeys * kDflashHeadDim, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(n_wgs * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int wg = static_cast<int>(item.get_group_linear_id());
                const int split_id = wg % kDflashAttnSplits;
                const int rem = wg / kDflashAttnSplits;
                const int kv_h = rem % kDflashKvHeads;
                const int q_pair = rem / kDflashKvHeads;

                auto sg = item.get_sub_group();
                const int q_idx = static_cast<int>(sg.get_group_linear_id());  // 0..7
                const int lane = static_cast<int>(sg.get_local_linear_id());   // 0..15
                const int tid = static_cast<int>(item.get_local_linear_id());
                const int qh0 = kv_h * 8 + q_pair * 2;
                const int qh1 = qh0 + 1;

                const std::int64_t slot_off =
                    single_slot
                        ? static_cast<std::int64_t>(*single_slot) *
                              static_cast<std::int64_t>(slot_stride_elems)
                        : 0;
                const __nv_bfloat16* k_ring_s = k_ring + slot_off;
                const __nv_bfloat16* v_ring_s = v_ring + slot_off;

                const std::int32_t frontier = *frontier_dev;
                const std::int32_t lo_all = std::max(0, frontier + hop_offset - (sliding_window - 1));
                const std::int32_t hi_all = frontier + B - 1;
                const std::int32_t total_k = hi_all - lo_all + 1;
                const std::int32_t per = (total_k + kDflashAttnSplits - 1) / kDflashAttnSplits;
                const std::int32_t k_begin = lo_all + split_id * per;
                const std::int32_t k_end = std::min(hi_all + 1, k_begin + per);

                const bool active_q = (q_idx < B);
                float* out0 =
                    split_ws +
                    ((static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh0) * kDflashAttnSplits +
                     split_id) *
                        kDflashAttnSplitStride;
                float* out1 =
                    split_ws +
                    ((static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh1) * kDflashAttnSplits +
                     split_id) *
                        kDflashAttnSplitStride;

                if (k_begin >= k_end) {
                    if (active_q && lane == 0) {
                        out0[kDflashHeadDim] = -std::numeric_limits<float>::infinity();
                        out0[kDflashHeadDim + 1] = 0.0f;
                        out1[kDflashHeadDim] = -std::numeric_limits<float>::infinity();
                        out1[kDflashHeadDim + 1] = 0.0f;
                    }
                    return;
                }

                const std::int32_t p_q = frontier + hop_offset + q_idx;
                const std::int32_t my_lo = std::max(0, p_q - (sliding_window - 1));
                const std::int32_t my_hi = is_causal ? (frontier + q_idx) : (frontier + B - 1);

                constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
                float qr0[8] = {}, qr1[8] = {};
                if (active_q) {
                    const __nv_bfloat16* p0 =
                        q_in +
                        (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh0) * kDflashHeadDim +
                        lane * 8;
                    const __nv_bfloat16* p1 =
                        q_in +
                        (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh1) * kDflashHeadDim +
                        lane * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        qr0[i] = static_cast<float>(p0[i]) * kScale;
                        qr1[i] = static_cast<float>(p1[i]) * kScale;
                    }
                }

                float o0[8] = {}, o1[8] = {};
                float m0 = -std::numeric_limits<float>::infinity(), l0 = 0.0f;
                float m1 = -std::numeric_limits<float>::infinity(), l1 = 0.0f;

                for (std::int32_t p0 = k_begin; p0 < k_end; p0 += kTileKeys) {
                    const int count = std::min(kTileKeys, k_end - p0);
                    // 128 threads load up to 16 keys x 128 BF16 (2 iterations of 8 BF16 per thread).
                    for (int idx = tid; idx < count * 16; idx += kWg) {
                        const int tk = idx >> 4;
                        const int dim = (idx & 15) * 8;
                        const std::int32_t p = p0 + tk;
                        const __nv_bfloat16* kp;
                        const __nv_bfloat16* vp;
                        if (p < frontier) {
                            const std::int32_t slot = p & ring_mask;
                            kp = k_ring_s + static_cast<std::int64_t>(slot) * kDflashKvDim +
                                 kv_h * kDflashHeadDim + dim;
                            vp = v_ring_s + static_cast<std::int64_t>(slot) * kDflashKvDim +
                                 kv_h * kDflashHeadDim + dim;
                        } else {
                            const std::int32_t b = p - frontier;
                            kp = k_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                                 kv_h * kDflashHeadDim + dim;
                            vp = v_block + static_cast<std::int64_t>(b) * kDflashKvDim +
                                 kv_h * kDflashHeadDim + dim;
                        }
                        const int dst_off = tk * kDflashHeadDim + dim;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s_k[dst_off + i] = kp[i];
                            s_v[dst_off + i] = vp[i];
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (active_q) {
                        const int tk_begin = std::max(0, my_lo - p0);
                        const int tk_end = std::min(count, my_hi - p0 + 1);
                        for (int tk = tk_begin; tk < tk_end; ++tk) {
                            const int off = tk * kDflashHeadDim + lane * 8;
                            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float kf = static_cast<float>(s_k[off + i]);
                                d0 = sycl::fma(qr0[i], kf, d0);
                                d1 = sycl::fma(qr1[i], kf, d1);
                            }
                            d0 = sg16_sum(sg, d0);
                            d1 = sg16_sum(sg, d1);

                            const float m0_new = sycl::fmax(m0, d0);
                            const float a0 = (m0 == -std::numeric_limits<float>::infinity())
                                                 ? 0.0f
                                                 : sycl::exp(m0 - m0_new);
                            const float w0 = sycl::exp(d0 - m0_new);
                            l0 = sycl::fma(l0, a0, w0);
                            m0 = m0_new;

                            const float m1_new = sycl::fmax(m1, d1);
                            const float a1 = (m1 == -std::numeric_limits<float>::infinity())
                                                 ? 0.0f
                                                 : sycl::exp(m1 - m1_new);
                            const float w1 = sycl::exp(d1 - m1_new);
                            l1 = sycl::fma(l1, a1, w1);
                            m1 = m1_new;

#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const float vf = static_cast<float>(s_v[off + i]);
                                o0[i] = sycl::fma(o0[i], a0, w0 * vf);
                                o1[i] = sycl::fma(o1[i], a1, w1 * vf);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (active_q) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        out0[lane * 8 + i] = o0[i];
                        out1[lane * 8 + i] = o1[i];
                    }
                    if (lane == 0) {
                        out0[kDflashHeadDim] = m0;
                        out0[kDflashHeadDim + 1] = l0;
                        out1[kDflashHeadDim] = m1;
                        out1[kDflashHeadDim + 1] = l1;
                    }
                }
            });
    });

    // Stage 2: Merge 32 splits per (q_idx, qh) using 1 SG16 per head.
    constexpr int kMergeSgPerWg = 8;
    constexpr int kMergeWg = kMergeSgPerWg * 16;  // 128
    const int total_heads = B * kDflashQHeads;
    const std::size_t merge_groups = static_cast<std::size_t>(div_up(total_heads, kMergeSgPerWg));
    q.parallel_for(
        sycl::nd_range<1>(merge_groups * kMergeWg, kMergeWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = item.get_sub_group();
            const int unit = static_cast<int>(item.get_group_linear_id()) * kMergeSgPerWg +
                             static_cast<int>(sg.get_group_linear_id());
            if (unit >= total_heads) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int q_idx = unit / kDflashQHeads;
            const int qh = unit - q_idx * kDflashQHeads;

            const float* base =
                split_ws + (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) *
                               kDflashAttnSplits * kDflashAttnSplitStride;

            // Each lane handles 2 of the 32 splits for m/l reduction.
            const float* pA = base + lane * kDflashAttnSplitStride;
            const float* pB = base + (lane + 16) * kDflashAttnSplitStride;
            const float mA = pA[kDflashHeadDim];
            const float lA = pA[kDflashHeadDim + 1];
            const float mB = pB[kDflashHeadDim];
            const float lB = pB[kDflashHeadDim + 1];

            float local_m = -std::numeric_limits<float>::infinity();
            if (lA > 0.0f) local_m = sycl::fmax(local_m, mA);
            if (lB > 0.0f) local_m = sycl::fmax(local_m, mB);
            const float m_max = sg16_max(sg, local_m);

            const float wA = (lA > 0.0f) ? sycl::exp(mA - m_max) : 0.0f;
            const float wB = (lB > 0.0f) ? sycl::exp(mB - m_max) : 0.0f;
            const float l_tot = sg16_sum(sg, lA * wA + lB * wB);
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

            float acc[8] = {};
            for (int s = 0; s < kDflashAttnSplits; ++s) {
                const float w = (s < 16) ? sycl::select_from_group(sg, wA, static_cast<unsigned>(s))
                                         : sycl::select_from_group(sg, wB, static_cast<unsigned>(s - 16));
                if (w == 0.0f) continue;
                const float* src = base + s * kDflashAttnSplitStride + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = sycl::fma(src[i], w, acc[i]);
            }

            __nv_bfloat16* dst =
                attn_out +
                (static_cast<std::int64_t>(q_idx) * kDflashQHeads + qh) * kDflashHeadDim + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = __float2bfloat16_rn(acc[i] * inv_l);
        });
}

void dflash_score_supplement_fp8(const __nv_bfloat16* x, std::int32_t rows,
                                 const std::uint8_t* lm_codes, const __nv_bfloat16* lm_scales,
                                 const std::int32_t* supp_ids, const std::int32_t* supp_count_dev,
                                 float* supp_logits, cudaStream_t stream,
                                 const std::uint8_t* lm_codes_hi,
                                 const __nv_bfloat16* lm_scales_hi, std::int32_t split_row) {
    if (rows <= 0) return;
    auto& q = sycl_rt::queue(stream);
    if (rows <= 7) {
        launch_score_supplement_fp8<7>(q, x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev,
                                       supp_logits, lm_codes_hi, lm_scales_hi, split_row);
    } else {
        launch_score_supplement_fp8<8>(q, x, rows, lm_codes, lm_scales, supp_ids, supp_count_dev,
                                       supp_logits, lm_codes_hi, lm_scales_hi, split_row);
    }
}

void dflash_score_supplement_bf16(const __nv_bfloat16* x, std::int32_t rows,
                                  const __nv_bfloat16* lm_weight, const std::int32_t* supp_ids,
                                  const std::int32_t* supp_count_dev, float* supp_logits,
                                  cudaStream_t stream, const __nv_bfloat16* lm_weight_hi,
                                  std::int32_t split_row) {
    if (rows <= 0) return;
    auto& q = sycl_rt::queue(stream);
    constexpr int kSgPerWg = 8;
    constexpr int kWg = kSgPerWg * 16;  // 128
    constexpr std::size_t kGroups = static_cast<std::size_t>(kDflashMaxSupplement / kSgPerWg);
    q.parallel_for(
        sycl::nd_range<1>(kGroups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int n_supp = std::min(*supp_count_dev, kDflashMaxSupplement);
            auto sg = item.get_sub_group();
            const int r = static_cast<int>(item.get_group_linear_id()) * kSgPerWg +
                          static_cast<int>(sg.get_group_linear_id());
            if (r >= n_supp) return;
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const std::int32_t tok = supp_ids[r];
            const bool use_hi = (lm_weight_hi != nullptr && tok >= split_row);
            const std::int32_t local_tok = use_hi ? (tok - split_row) : tok;
            const __nv_bfloat16* wrow = (use_hi ? lm_weight_hi : lm_weight) +
                                        static_cast<std::int64_t>(local_tok) * kDflashHidden;

            for (int s = 0; s < rows; ++s) {
                const __nv_bfloat16* xrow = x + static_cast<std::int64_t>(s) * kDflashHidden;
                float acc = 0.0f;
                for (int col = lane * 8; col < kDflashHidden; col += 128) {
                    alignas(16) __nv_bfloat16 wb[8], xb[8];
                    *reinterpret_cast<sycl::uint4*>(wb) =
                        *reinterpret_cast<const sycl::uint4*>(wrow + col);
                    *reinterpret_cast<sycl::uint4*>(xb) =
                        *reinterpret_cast<const sycl::uint4*>(xrow + col);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc = sycl::fma(static_cast<float>(wb[j]), static_cast<float>(xb[j]), acc);
                    }
                }
                const float tot = sg16_sum(sg, acc);
                if (lane == 0) {
                    supp_logits[static_cast<std::int64_t>(s) * kDflashMaxSupplement + r] = tot;
                }
            }
        });
}

void dflash_topk16(const float* logits, std::int32_t rows, std::int32_t vocab,
                   const std::int32_t* id_map, unsigned long long* tile_ws, float* out_vals,
                   std::int32_t* out_ids, cudaStream_t stream, const float* supp_logits,
                   const std::int32_t* supp_ids, const std::int32_t* supp_count_dev) {
    auto& q = sycl_rt::queue(stream);
    constexpr int kWg = 256;
    constexpr int kSg = kWg / 16;  // 16

    // Stage 1: exact SG16 bitonic top-16 per (row, tile).
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * 16, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(rows),
                                             static_cast<std::size_t>(kDflashTopkTiles) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_group(0));
                const int tile = static_cast<int>(item.get_group(1));
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const float* row_ptr = logits + static_cast<std::int64_t>(row) * vocab;
                const int tile_len = (vocab + kDflashTopkTiles - 1) / kDflashTopkTiles;
                const int t_begin = tile * tile_len;
                const int t_end = std::min(vocab, t_begin + tile_len);

                std::uint64_t top16 = 0ull;
                for (int base = t_begin + sg_id * 16; base < t_end; base += kWg) {
                    const int v = base + lane;
                    const std::uint64_t key =
                        (v < t_end) ? df_order_key(row_ptr[v], v) : 0ull;
                    top16 = df_sg16_merge_top16(sg, top16, key, lane);
                }

                smem[sg_id * 16 + lane] = top16;
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    std::uint64_t merged = smem[lane];
                    for (int w = 1; w < kSg; ++w) {
                        merged = df_sg16_merge_top16(sg, merged, smem[w * 16 + lane], lane);
                    }
                    tile_ws[(static_cast<std::int64_t>(row) * kDflashTopkTiles + tile) *
                                kDflashSelectorTopK +
                            lane] = merged;
                }
            });
    });

    // Stage 2: merge 64 tiles per row + optional id_map remap + optional supplement merge.
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * 16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_group_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const unsigned long long* row_tiles =
                    tile_ws +
                    static_cast<std::int64_t>(row) * kDflashTopkTiles * kDflashSelectorTopK;

                std::uint64_t top16 = 0ull;
                for (int t = sg_id; t < kDflashTopkTiles; t += kSg) {
                    const std::uint64_t cand = row_tiles[t * kDflashSelectorTopK + lane];
                    top16 = df_sg16_merge_top16(sg, top16, cand, lane);
                }

                smem[sg_id * 16 + lane] = top16;
                sycl::group_barrier(item.get_group());

                std::uint64_t merged = 0ull;
                if (sg_id == 0) {
                    merged = smem[lane];
                    for (int w = 1; w < kSg; ++w) {
                        merged = df_sg16_merge_top16(sg, merged, smem[w * 16 + lane], lane);
                    }
                    if (id_map && merged != 0ull) {
                        const int local_id = df_key_id(merged);
                        const float sc = df_key_score(merged);
                        merged = df_order_key(sc, id_map[local_id]);
                    }
                    if (id_map) {
                        merged = df_sg16_bitonic_sort(sg, merged, lane, false);
                    }
                }

                if (supp_logits != nullptr && supp_ids != nullptr && supp_count_dev != nullptr) {
                    const int n_supp = std::min(*supp_count_dev, kDflashMaxSupplement);
                    if (n_supp > 0) {
                        const float* srow =
                            supp_logits + static_cast<std::int64_t>(row) * kDflashMaxSupplement;
                        std::uint64_t stop16 = 0ull;
                        for (int base = sg_id * 16; base < n_supp; base += kWg) {
                            const int j = base + lane;
                            const std::uint64_t key =
                                (j < n_supp) ? df_order_key(srow[j], supp_ids[j]) : 0ull;
                            stop16 = df_sg16_merge_top16(sg, stop16, key, lane);
                        }
                        sycl::group_barrier(item.get_group());
                        smem[sg_id * 16 + lane] = stop16;
                        sycl::group_barrier(item.get_group());
                        if (sg_id == 0) {
                            for (int w = 0; w < kSg; ++w) {
                                merged = df_sg16_merge_top16(sg, merged, smem[w * 16 + lane], lane);
                            }
                        }
                    }
                }

                if (sg_id == 0) {
                    out_vals[row * kDflashSelectorTopK + lane] = df_key_score(merged);
                    out_ids[row * kDflashSelectorTopK + lane] = df_key_id(merged);
                }
            });
    });
}

void dflash_select_candidates(const float* topk_vals, const std::int32_t* topk_ids,
                              const float* g_proj, const __nv_bfloat16* pred_cb,
                              const __nv_bfloat16* succ_cb, const std::int32_t* anchor_dev,
                              const std::int32_t* frontier_dev, const std::uint32_t* seq_dev,
                              const SamplingConfig* config, std::int32_t slots,
                              std::int32_t* drafts_out, DraftDistribution* dists_out,
                              cudaStream_t stream, std::int32_t hop_offset) {
    auto& q = sycl_rt::queue(stream);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem(16, cgh);
        sycl::local_accessor<float, 1> scores(kDflashSelectorTopK, cgh);
        sycl::local_accessor<std::int32_t, 1> s_pred(1, cgh);
        sycl::local_accessor<std::int32_t, 1> s_cids(kDflashSelectorTopK, cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int r = static_cast<int>(item.get_local_linear_id());
                const SamplingConfig cfg = *config;
                const bool greedy = !(cfg.temperature > 0.0f);
                const std::int32_t frontier = *frontier_dev;
                const std::uint32_t seq = seq_dev ? *seq_dev : 0u;

                if (r == 0) s_pred[0] = *anchor_dev;
                sycl::group_barrier(item.get_group());

                for (int i = 0; i < slots; ++i) {
                    const std::int32_t pred = s_pred[0];
                    if (r < kDflashSelectorTopK) {
                        s_cids[r] = topk_ids[i * kDflashSelectorTopK + r];
                    }
                    sycl::group_barrier(item.get_group());

                    const float p_g =
                        static_cast<float>(
                            pred_cb[static_cast<std::int64_t>(pred) * kDflashSelectorRank + r]) *
                        g_proj[i * kDflashSelectorRank + r];

                    for (int c = 0; c < kDflashSelectorTopK; ++c) {
                        const std::int32_t cid = s_cids[c];
                        const float prod =
                            p_g *
                            static_cast<float>(
                                succ_cb[static_cast<std::int64_t>(cid) * kDflashSelectorRank + r]);
                        const float dot = block_sum_256_sg16(item, prod, smem);
                        if (r == 0) {
                            scores[c] = topk_vals[i * kDflashSelectorTopK + c] + dot;
                        }
                        sycl::group_barrier(item.get_group());
                    }

                    if (r == 0) {
                        int best = 0;
                        if (greedy) {
                            float best_s = scores[0];
                            for (int c = 1; c < kDflashSelectorTopK; ++c) {
                                if (scores[c] > best_s) {
                                    best_s = scores[c];
                                    best = c;
                                }
                            }
                            if (dists_out) dists_out[i].n = 0;
                        } else {
                            float max_s = scores[0];
                            for (int c = 1; c < kDflashSelectorTopK; ++c) {
                                if (scores[c] > max_s) max_s = scores[c];
                            }
                            const float inv_t = 1.0f / cfg.temperature;
                            float probs[kDflashSelectorTopK];
                            float z = 0.0f;
                            for (int c = 0; c < kDflashSelectorTopK; ++c) {
                                probs[c] = sycl::exp((scores[c] - max_s) * inv_t);
                                z += probs[c];
                            }
                            const float inv_z = 1.0f / z;
                            for (int c = 0; c < kDflashSelectorTopK; ++c) probs[c] *= inv_z;

                            if (dists_out) {
                                dists_out[i].n = kDflashSelectorTopK;
                                for (int c = 0; c < kDflashSelectorTopK; ++c) {
                                    dists_out[i].ids[c] = s_cids[c];
                                    dists_out[i].probs[c] = probs[c];
                                }
                            }
                            const float u =
                                df_sampling_uniform(cfg.seed, frontier + hop_offset + 1 + i,
                                                    kSamplePurposeDraft, seq);
                            float cdf = 0.0f;
                            best = kDflashSelectorTopK - 1;
                            for (int c = 0; c < kDflashSelectorTopK; ++c) {
                                cdf += probs[c];
                                if (u < cdf) {
                                    best = c;
                                    break;
                                }
                            }
                        }
                        const std::int32_t chosen = s_cids[best];
                        drafts_out[i] = chosen;
                        s_pred[0] = chosen;
                    }
                    sycl::group_barrier(item.get_group());
                }
            });
    });
}

}  // namespace qwengine::kernels
