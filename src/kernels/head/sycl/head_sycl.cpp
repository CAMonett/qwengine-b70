// SYCL implementation of model head and token-selection kernels:
// - embed_gather (host-mapped BF16 table -> 4 FP32 streams + optional BF16 emb)
// - argmax (SG16 tiled reduction with exact value/lower-id tie-break)
// - zero-CUB SG16 bitonic top-20 sampler (sample, sample_drafts, increment_token_counts)
// - speculative verification/acceptance (speculative_prepare_verify_inputs, speculative_accept)
// - MTP round transition (mtp_prepare_next_round)

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"
#include "kernels/head/head.h"
#include "kernels/head/sampling_workspace.h"

#include <sycl/sycl.hpp>

#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

inline constexpr int kEmbedChunks = dims::kHidden / 8;  // 256 x 16-byte chunks per row
inline constexpr int kArgmaxBlock = 256;
inline constexpr int kArgmaxWideBlock = 128;
inline constexpr int kArgmaxWideColumns = 8;
inline constexpr int kArgmaxItemsPerThread = 8;

inline std::uint32_t ordered_score_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline std::uint64_t sampling_sort_key(float value, std::int32_t id) {
    if (id == INT_MAX) return 0ull;
    return (static_cast<std::uint64_t>(ordered_score_bits(value)) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

inline float sampling_key_float(std::uint64_t key) {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t bits =
        (ordered & 0x80000000u) != 0 ? (ordered ^ 0x80000000u) : ~ordered;
    return sycl::bit_cast<float>(bits);
}

inline std::int32_t sampling_key_index(std::uint64_t key) {
    if (key == 0ull) return INT_MAX;
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

inline std::uint64_t sampling_splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline float sampling_uniform(unsigned long long seed, int position, int purpose,
                              unsigned int sub) {
    std::uint64_t key = static_cast<std::uint64_t>(seed);
    key = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    key = sampling_splitmix64(
        key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    const unsigned int bits = static_cast<unsigned int>(key >> 40);  // 24 bits
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

inline int sampling_candidate_cap(const SamplingConfig& cfg, std::int32_t vocab) {
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) cap = cfg.top_k;
    if (vocab < cap) cap = vocab;
    return cap;
}

inline int sampling_partial_offset(const SamplingWorkspace& workspace, int col, int partial,
                                   int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

inline int sampling_dist_offset(int col, int j) { return col * kSamplerCandidateCap + j; }

inline float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                     const std::int32_t* overlay = nullptr, int overlay_len = 0) {
    float x = raw;
    if (c.presence_penalty == 0.0f && c.frequency_penalty == 0.0f) return x;
    int cnt = c.token_counts != nullptr ? c.token_counts[v] : 0;
    for (int j = 0; j < overlay_len; ++j) {
        if (overlay[j] == v) ++cnt;
    }
    if (cnt > 0) x -= c.presence_penalty;
    if (c.frequency_penalty != 0.0f) x -= c.frequency_penalty * static_cast<float>(cnt);
    return x;
}

// ------------------------------------------------------------------ exact SG16 bitonic top-20

inline std::uint64_t sg16_bitonic_merge_desc(sycl::sub_group sg, std::uint64_t v, int lane) {
#pragma unroll
    for (int stride = 8; stride > 0; stride >>= 1) {
        const std::uint64_t o = sycl::permute_group_by_xor(sg, v, static_cast<unsigned int>(stride));
        const bool take_max = ((lane & stride) == 0);
        v = take_max ? (v > o ? v : o) : (v < o ? v : o);
    }
    return v;
}

inline std::uint64_t sg16_bitonic_sort(sycl::sub_group sg, std::uint64_t v, int lane, bool asc_out) {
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

// Maintains exact sorted top-20 in (top_hi[0..15], top_lo[0..3]) across the 16 lanes of a subgroup.
// Invariant: top_hi[0..15] >= top_lo[0..3] (sorted desc), top_lo[4..15] == 0.
inline void sg16_merge_top20_from16(sycl::sub_group sg, std::uint64_t& top_hi,
                                    std::uint64_t& top_lo, std::uint64_t cand, int cap, int lane) {
    const std::uint64_t thresh =
        (cap <= 16) ? sycl::select_from_group(sg, top_hi, static_cast<unsigned int>(cap - 1))
                    : sycl::select_from_group(sg, top_lo, static_cast<unsigned int>(cap - 17));
    if (!sycl::any_of_group(sg, cand > thresh)) return;

    const std::uint64_t cand_asc = sg16_bitonic_sort(sg, cand, lane, true);
    const std::uint64_t hi = (top_hi > cand_asc) ? top_hi : cand_asc;
    const std::uint64_t lo = (top_hi < cand_asc) ? top_hi : cand_asc;
    top_hi = sg16_bitonic_merge_desc(sg, hi, lane);
    if (cap <= 16) return;

    const std::uint64_t rem = sg16_bitonic_merge_desc(sg, lo, lane);
    const std::uint64_t lo_shifted = sycl::shift_group_right(sg, top_lo, 4u);
    const std::uint64_t comb = (lane < 4) ? rem : ((lane < 8) ? lo_shifted : 0ull);
    const std::uint64_t sorted_lo = sg16_bitonic_sort(sg, comb, lane, false);
    top_lo = (lane < 4) ? sorted_lo : 0ull;
}

inline void sg16_merge_top20(sycl::sub_group sg, std::uint64_t& top_hi, std::uint64_t& top_lo,
                             std::uint64_t other_hi, std::uint64_t other_lo, int cap, int lane) {
    sg16_merge_top20_from16(sg, top_hi, top_lo, other_hi, cap, lane);
    if (cap > 16) {
        sg16_merge_top20_from16(sg, top_hi, top_lo, other_lo, cap, lane);
    }
}

template <typename LocalAcc>
inline std::uint64_t wg_max_u64(sycl::nd_item<1> item, std::uint64_t val, LocalAcc& scratch,
                                int n_sg) {
    auto sg = item.get_sub_group();
    val = sycl::reduce_over_group(sg, val, sycl::maximum<std::uint64_t>{});
    if (sg.get_local_linear_id() == 0) {
        scratch[sg.get_group_linear_id()] = val;
    }
    sycl::group_barrier(item.get_group());
    std::uint64_t best = 0ull;
    if (sg.get_group_linear_id() == 0) {
        const int lane = static_cast<int>(sg.get_local_linear_id());
        best = (lane < n_sg) ? scratch[lane] : 0ull;
        best = sycl::reduce_over_group(sg, best, sycl::maximum<std::uint64_t>{});
    }
    sycl::group_barrier(item.get_group());
    return best;
}

template <typename LocalAcc>
inline std::uint64_t wg2_max_u64(sycl::nd_item<2> item, std::uint64_t val, LocalAcc& scratch,
                                 int n_sg) {
    auto sg = item.get_sub_group();
    val = sycl::reduce_over_group(sg, val, sycl::maximum<std::uint64_t>{});
    if (sg.get_local_linear_id() == 0) {
        scratch[sg.get_group_linear_id()] = val;
    }
    sycl::group_barrier(item.get_group());
    std::uint64_t best = 0ull;
    if (sg.get_group_linear_id() == 0) {
        const int lane = static_cast<int>(sg.get_local_linear_id());
        best = (lane < n_sg) ? scratch[lane] : 0ull;
        best = sycl::reduce_over_group(sg, best, sycl::maximum<std::uint64_t>{});
    }
    sycl::group_barrier(item.get_group());
    return best;
}

inline void normalize_support_t0(const SamplingConfig& cfg, const float* cand_val, float* prob,
                                 int* n_support, int n) {
    const float inv_temp = 1.0f / cfg.temperature;
    const float m = cand_val[0] * inv_temp;
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float e = sycl::exp(cand_val[j] * inv_temp - m);
        prob[j] = e;
        sum += e;
    }
    const float e0 = prob[0];
    const float min_p_thresh = (cfg.min_p > 0.0f) ? cfg.min_p * e0 : -1.0f;
    const bool top_p_active = (cfg.top_p < 1.0f);
    const float top_p_target = cfg.top_p * sum;
    float cum = 0.0f;
    int support = 0;
    for (int j = 0; j < n; ++j) {
        if (min_p_thresh >= 0.0f && prob[j] < min_p_thresh) break;
        cum += prob[j];
        support = j + 1;
        if (top_p_active && cum >= top_p_target) break;
    }
    if (support < 1) support = 1;
    float ssum = 0.0f;
    for (int j = 0; j < support; ++j) ssum += prob[j];
    const float inv = 1.0f / ssum;
    for (int j = 0; j < support; ++j) prob[j] *= inv;
    *n_support = support;
}

inline int sampling_pick_from_support(const int* cand_idx, const float* prob, int n, int exclude,
                                      float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) continue;
        mass += prob[j];
    }
    if (mass <= 0.0f) return cand_idx[0];
    const float goal = u * mass;
    float acc = 0.0f;
    int picked = -1;
    for (int j = 0; j < n; ++j) {
        if (cand_idx[j] == exclude) continue;
        acc += prob[j];
        picked = cand_idx[j];
        if (goal < acc) return picked;
    }
    return picked;
}

inline int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                  const std::int32_t* q_idx, const float* q_prob, int q_n,
                                  float u) {
    float residual[kSamplerCandidateCap];
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        float q = 0.0f;
        for (int t = 0; t < q_n; ++t) {
            if (q_idx[t] == cand_idx[j]) {
                q = q_prob[t];
                break;
            }
        }
        residual[j] = (prob[j] > q) ? (prob[j] - q) : 0.0f;
        mass += residual[j];
    }
    if (mass <= 0.0f) return cand_idx[0];
    const float goal = u * mass;
    float acc = 0.0f;
    int picked = cand_idx[0];
    for (int j = 0; j < n; ++j) {
        if (!(residual[j] > 0.0f)) continue;
        acc += residual[j];
        picked = cand_idx[j];
        if (goal < acc) return picked;
    }
    return picked;
}

inline void atomic_inc_i32(std::int32_t* addr) {
    sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ref(*addr);
    ref.fetch_add(1);
}

inline void speculative_store_accept_result(const std::int32_t* drafts, std::int32_t k,
                                            std::int32_t accepted_count,
                                            std::int32_t terminal_token, std::int32_t* length,
                                            std::int32_t* anchor, std::int32_t* licensed_tokens,
                                            std::int32_t* licensed_count, std::int32_t* accepted,
                                            const SamplingConfig& config) {
    for (int i = 0; i <= k; ++i) licensed_tokens[i] = 0;
    for (int i = 0; i < accepted_count; ++i) licensed_tokens[i] = drafts[i];
    licensed_tokens[accepted_count] = terminal_token;

    const int produced = accepted_count + 1;
    *licensed_count = produced;
    *accepted = accepted_count;
    *anchor = terminal_token;
    *length += produced;
    if (config.token_counts != nullptr) {
        for (int i = 0; i < produced; ++i) {
            atomic_inc_i32(&config.token_counts[licensed_tokens[i]]);
        }
    }
}

struct DraftArgs {
    const std::int32_t* id_map = nullptr;
    const std::int32_t* overlay = nullptr;
    std::int32_t overlay_len = 0;
    std::int32_t position_offset = 0;
    const std::uint32_t* draw = nullptr;
    DraftDistribution* dist = nullptr;
    std::int32_t count_tokens = 1;
};

void check_route(std::int32_t token_domain, std::int32_t columns, const char* what) {
    if (token_domain > dims::kVocab || !sampler_route_ok(token_domain, columns)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and columns in "
                                    "[1, 16]");
    }
}

void check_drafts(std::int32_t token_domain, std::int32_t k, const char* what) {
    if (k < 1 || token_domain > dims::kVocab || !sampler_route_ok(token_domain, k + 1)) {
        throw std::invalid_argument(std::string(what) +
                                    ": token_domain must be in (256, 248320] and k in [1, 15]");
    }
}

void launch_sample(const float* logits, std::int32_t T, std::int32_t token_domain,
                   std::int32_t row_stride, const SamplingConfig* config,
                   const std::int32_t* slot_ids, const std::int32_t* positions,
                   std::int32_t purpose, std::int32_t* out, const DraftArgs& draft,
                   void* workspace, std::size_t workspace_bytes, cudaStream_t stream,
                   const char* what) {
    check_route(token_domain, T, what);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, T);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument(std::string(what) + ": workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch = layout.bind(workspace);
    auto& q = sycl_rt::queue(stream);

    constexpr int kWg = 256;
    constexpr int kSg = kWg / 16;  // 16

    // Phase 1: per-(col, tile) exact SG16 bitonic top-`cap` (or top-1 for greedy).
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * kSamplerCandidateCap, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(T),
                                             static_cast<std::size_t>(num_tiles) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col = static_cast<int>(item.get_group(0));
                const int tile = static_cast<int>(item.get_group(1));
                const int tid = static_cast<int>(item.get_local_id(1));
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const SamplingConfig cfg = slot_ids ? config[slot_ids[col]] : *config;
                const bool greedy = !(cfg.temperature > 0.0f);
                const bool penalties =
                    cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
                const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
                const std::int64_t base = static_cast<std::int64_t>(col) * row_stride;
                const int tile_len = (token_domain + num_tiles - 1) / num_tiles;
                const int t_begin = tile * tile_len;
                const int t_end = (t_begin + tile_len < token_domain) ? (t_begin + tile_len)
                                                                      : token_domain;

                if (greedy) {
                    std::uint64_t best = 0ull;
                    for (int v = t_begin + tid; v < t_end; v += kWg) {
                        const float raw = logits[base + v];
                        const float x =
                            penalties
                                ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v,
                                                          cfg, draft.overlay, draft.overlay_len)
                                : raw;
                        const std::uint64_t key = sampling_sort_key(x, v);
                        if (key > best) best = key;
                    }
                    best = wg2_max_u64(item, best, smem, kSg);
                    if (tid == 0) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, 0)] = best;
                    }
                    return;
                }

                std::uint64_t top_hi = 0ull;
                std::uint64_t top_lo = 0ull;
                for (int chunk = t_begin + sg_id * 16; chunk < t_end; chunk += kWg) {
                    const int v = chunk + lane;
                    std::uint64_t key = 0ull;
                    if (v < t_end) {
                        const float raw = logits[base + v];
                        const float x =
                            penalties
                                ? sampling_adjusted_logit(raw, draft.id_map ? draft.id_map[v] : v,
                                                          cfg, draft.overlay, draft.overlay_len)
                                : raw;
                        key = sampling_sort_key(x, v);
                    }
                    sg16_merge_top20_from16(sg, top_hi, top_lo, key, cap, lane);
                }

                smem[sg_id * kSamplerCandidateCap + lane] = top_hi;
                if (lane < 4) {
                    smem[sg_id * kSamplerCandidateCap + 16 + lane] = top_lo;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    std::uint64_t m_hi = smem[lane];
                    std::uint64_t m_lo = (lane < 4) ? smem[16 + lane] : 0ull;
                    for (int w = 1; w < kSg; ++w) {
                        const std::uint64_t c_hi = smem[w * kSamplerCandidateCap + lane];
                        const std::uint64_t c_lo =
                            (lane < 4) ? smem[w * kSamplerCandidateCap + 16 + lane] : 0ull;
                        sg16_merge_top20(sg, m_hi, m_lo, c_hi, c_lo, cap, lane);
                    }
                    if (lane < cap) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, lane)] =
                            m_hi;
                    }
                    if (lane < 4 && (16 + lane) < cap) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, 16 + lane)] =
                            m_lo;
                    }
                }
            });
    });

    // Phase 2: 1 WG per column merges `num_tiles` tile results, normalizes, and samples.
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * kSamplerCandidateCap, cgh);
        sycl::local_accessor<float, 1> cand_val(kSamplerCandidateCap, cgh);
        sycl::local_accessor<int, 1> cand_idx(kSamplerCandidateCap, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());

                const SamplingConfig cfg = slot_ids ? config[slot_ids[col]] : *config;
                const bool greedy = !(cfg.temperature > 0.0f);
                const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

                if (greedy) {
                    std::uint64_t best = 0ull;
                    for (int t = tid; t < num_tiles; t += kWg) {
                        const std::uint64_t key =
                            scratch.partial_keys[sampling_partial_offset(scratch, col, t, 0)];
                        if (key > best) best = key;
                    }
                    best = wg_max_u64(item, best, smem, kSg);
                    if (tid == 0) {
                        const int row = sampling_key_index(best);
                        const int picked = draft.id_map ? draft.id_map[row] : row;
                        out[col] = picked;
                        if (draft.count_tokens && cfg.token_counts != nullptr) {
                            atomic_inc_i32(&cfg.token_counts[picked]);
                        }
                        if (draft.dist != nullptr) draft.dist[col].n = 0;
                    }
                    return;
                }

                std::uint64_t top_hi = 0ull;
                std::uint64_t top_lo = 0ull;
                for (int t = sg_id; t < num_tiles; t += kSg) {
                    const std::uint64_t c_hi =
                        (lane < cap)
                            ? scratch.partial_keys[sampling_partial_offset(scratch, col, t, lane)]
                            : 0ull;
                    const std::uint64_t c_lo =
                        (lane < 4 && (16 + lane) < cap)
                            ? scratch.partial_keys[sampling_partial_offset(scratch, col, t, 16 + lane)]
                            : 0ull;
                    sg16_merge_top20(sg, top_hi, top_lo, c_hi, c_lo, cap, lane);
                }

                smem[sg_id * kSamplerCandidateCap + lane] = top_hi;
                if (lane < 4) {
                    smem[sg_id * kSamplerCandidateCap + 16 + lane] = top_lo;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    std::uint64_t m_hi = smem[lane];
                    std::uint64_t m_lo = (lane < 4) ? smem[16 + lane] : 0ull;
                    for (int w = 1; w < kSg; ++w) {
                        const std::uint64_t c_hi = smem[w * kSamplerCandidateCap + lane];
                        const std::uint64_t c_lo =
                            (lane < 4) ? smem[w * kSamplerCandidateCap + 16 + lane] : 0ull;
                        sg16_merge_top20(sg, m_hi, m_lo, c_hi, c_lo, cap, lane);
                    }
                    if (lane < cap) {
                        cand_val[lane] = sampling_key_float(m_hi);
                        cand_idx[lane] = sampling_key_index(m_hi);
                    }
                    if (lane < 4 && (16 + lane) < cap) {
                        cand_val[16 + lane] = sampling_key_float(m_lo);
                        cand_idx[16 + lane] = sampling_key_index(m_lo);
                    }
                }
                sycl::group_barrier(item.get_group());

                if (tid == 0) {
                    float cv[kSamplerCandidateCap];
                    int ci[kSamplerCandidateCap];
                    float prob[kSamplerCandidateCap];
                    for (int j = 0; j < cap; ++j) {
                        cv[j] = cand_val[j];
                        ci[j] = cand_idx[j];
                    }
                    int support = 0;
                    normalize_support_t0(cfg, cv, prob, &support, cap);
                    const float u =
                        sampling_uniform(cfg.seed, positions[col] + draft.position_offset, purpose,
                                         draft.draw != nullptr ? *draft.draw : 0u);
                    float acc = 0.0f;
                    int row = ci[support - 1];
                    for (int j = 0; j < support; ++j) {
                        acc += prob[j];
                        if (u < acc) {
                            row = ci[j];
                            break;
                        }
                    }
                    const int picked = draft.id_map ? draft.id_map[row] : row;
                    out[col] = picked;
                    if (draft.count_tokens && cfg.token_counts != nullptr) {
                        atomic_inc_i32(&cfg.token_counts[picked]);
                    }
                    if (draft.dist != nullptr) {
                        DraftDistribution& qd = draft.dist[col];
                        qd.n = support;
                        for (int j = 0; j < support; ++j) {
                            qd.ids[j] = draft.id_map ? draft.id_map[ci[j]] : ci[j];
                            qd.probs[j] = prob[j];
                        }
                    }
                }
            });
    });
}

}  // namespace

// ------------------------------------------------------------------ embed_gather

void embed_gather(const __nv_bfloat16* table, const std::int32_t* tokens, std::int32_t T,
                  float* X, __nv_bfloat16* emb, cudaStream_t stream) {
    if (T == 0) return;
    if (reinterpret_cast<std::uintptr_t>(table) % 16 != 0 ||
        (X != nullptr && reinterpret_cast<std::uintptr_t>(X) % 16 != 0) ||
        (emb != nullptr && reinterpret_cast<std::uintptr_t>(emb) % 16 != 0)) {
        throw std::invalid_argument("embed_gather: table, X and emb must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    const auto* table_u4 = reinterpret_cast<const sycl::uint4*>(table);
    auto* emb_u4 = reinterpret_cast<sycl::uint4*>(emb);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(T) * kEmbedChunks, kEmbedChunks),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int t = static_cast<int>(item.get_group_linear_id());
            const int chunk = static_cast<int>(item.get_local_linear_id());
            const std::int64_t row = tokens[t];
            const sycl::uint4 packed = table_u4[row * kEmbedChunks + chunk];
            if (emb_u4 != nullptr) {
                emb_u4[static_cast<std::int64_t>(t) * kEmbedChunks + chunk] = packed;
            }
            if (X == nullptr) return;
            alignas(16) __nv_bfloat16 vals[8];
            *reinterpret_cast<sycl::uint4*>(vals) = packed;
            const sycl::float4 lo(static_cast<float>(vals[0]), static_cast<float>(vals[1]),
                                  static_cast<float>(vals[2]), static_cast<float>(vals[3]));
            const sycl::float4 hi(static_cast<float>(vals[4]), static_cast<float>(vals[5]),
                                  static_cast<float>(vals[6]), static_cast<float>(vals[7]));
#pragma unroll
            for (int s = 0; s < dims::kStreams; ++s) {
                auto* dst = reinterpret_cast<sycl::float4*>(
                    X + (static_cast<std::int64_t>(t) * dims::kStreams + s) * dims::kHidden +
                    chunk * 8);
                dst[0] = lo;
                dst[1] = hi;
            }
        });
}

void embed_scatter_visual(const __nv_bfloat16* visual_embeds, const std::int32_t* token_indices,
                          std::int32_t num_visual, float* X, cudaStream_t stream) {
    if (num_visual <= 0) return;
    if (reinterpret_cast<std::uintptr_t>(visual_embeds) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(X) % 16 != 0) {
        throw std::invalid_argument(
            "embed_scatter_visual: visual_embeds and X must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    const auto* src_u4 = reinterpret_cast<const sycl::uint4*>(visual_embeds);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(num_visual) * kEmbedChunks, kEmbedChunks),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int v = static_cast<int>(item.get_group_linear_id());
            const int chunk = static_cast<int>(item.get_local_linear_id());
            const std::int64_t t = token_indices[v];
            const sycl::uint4 packed = src_u4[static_cast<std::int64_t>(v) * kEmbedChunks + chunk];
            alignas(16) __nv_bfloat16 vals[8];
            *reinterpret_cast<sycl::uint4*>(vals) = packed;
            const sycl::float4 lo(static_cast<float>(vals[0]), static_cast<float>(vals[1]),
                                  static_cast<float>(vals[2]), static_cast<float>(vals[3]));
            const sycl::float4 hi(static_cast<float>(vals[4]), static_cast<float>(vals[5]),
                                  static_cast<float>(vals[6]), static_cast<float>(vals[7]));
#pragma unroll
            for (int s = 0; s < dims::kStreams; ++s) {
                auto* dst = reinterpret_cast<sycl::float4*>(
                    X + (t * dims::kStreams + s) * dims::kHidden + chunk * 8);
                dst[0] = lo;
                dst[1] = hi;
            }
        });
}

// ------------------------------------------------------------------ argmax

void argmax(const float* logits, std::int32_t T, std::int32_t token_domain, std::int32_t* out,
            cudaStream_t stream) {
    if (T == 0) return;
    if (token_domain <= 0 || token_domain > dims::kVocab) {
        throw std::invalid_argument("argmax: token_domain must be in [1, 248320]");
    }
    auto& q = sycl_rt::queue(stream);
    q.memset(out, 0, static_cast<std::size_t>(T) * sizeof(std::int32_t));
    const int block = (T <= kArgmaxWideColumns) ? kArgmaxBlock : kArgmaxWideBlock;
    const int tiled_blocks = div_up(token_domain, block * kArgmaxItemsPerThread);
    const int n_sg = block / 16;
    constexpr std::int32_t kPhysicalRows = dims::kVocab;

    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> sg_best(static_cast<std::size_t>(n_sg), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(T),
                                             static_cast<std::size_t>(tiled_blocks) * block),
                              sycl::range<2>(1, static_cast<std::size_t>(block))),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::int32_t t = static_cast<std::int32_t>(item.get_group(0));
                const std::int32_t tile = static_cast<std::int32_t>(item.get_group(1));
                const std::int32_t tid = static_cast<std::int32_t>(item.get_local_id(1));
                const std::int64_t base = static_cast<std::int64_t>(t) * kPhysicalRows;
                const std::int32_t tile_start = tile * block * kArgmaxItemsPerThread;

                std::uint64_t best = 0ull;
#pragma unroll
                for (int it = 0; it < kArgmaxItemsPerThread; ++it) {
                    const std::int32_t v = tile_start + tid + it * block;
                    if (v < token_domain) {
                        const std::uint64_t key = sampling_sort_key(logits[base + v], v);
                        if (key > best) best = key;
                    }
                }
                best = wg2_max_u64(item, best, sg_best, n_sg);
                if (tid != 0 || best == 0ull) return;

                const std::int32_t best_index = sampling_key_index(best);
                sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    out_ref(out[t]);
                std::int32_t current = out_ref.load();
                while (true) {
                    const std::uint64_t cur_key =
                        sampling_sort_key(logits[base + current], current);
                    if (!(best > cur_key)) break;
                    if (out_ref.compare_exchange_strong(current, best_index)) break;
                }
            });
    });
}

// ------------------------------------------------------------------ sampling

std::size_t sampling_workspace_bytes(std::int32_t token_domain, std::int32_t max_columns) {
    check_route(token_domain, max_columns, "sampling_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_columns).bytes;
}

void sample(const float* logits, std::int32_t T, std::int32_t token_domain,
            const SamplingConfig* config, const std::int32_t* positions, std::int32_t purpose,
            std::int32_t* out, void* workspace, std::size_t workspace_bytes,
            cudaStream_t stream) {
    if (T == 0) return;
    launch_sample(logits, T, token_domain, dims::kVocab, config, nullptr, positions, purpose, out,
                  DraftArgs{}, workspace, workspace_bytes, stream, "sample");
}

void sample_batched(const float* logits, std::int32_t B, std::int32_t token_domain,
                    const SamplingConfig* configs, const std::int32_t* slot_ids,
                    const std::int32_t* positions, std::int32_t purpose, std::int32_t* out,
                    void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
    if (B == 0) return;
    if (!slot_ids) {
        throw std::invalid_argument("sample_batched: slot_ids must be non-null");
    }
    launch_sample(logits, B, token_domain, dims::kVocab, configs, slot_ids, positions, purpose, out,
                  DraftArgs{}, workspace, workspace_bytes, stream, "sample_batched");
}

void sample_drafts(const float* logits, std::int32_t rows, std::int32_t token_domain,
                   std::int32_t row_stride, const std::int32_t* id_map,
                   const SamplingConfig* config, const std::int32_t* positions,
                   std::int32_t position_offset, const std::uint32_t* draw,
                   const std::int32_t* overlay, std::int32_t overlay_len, std::int32_t* out,
                   DraftDistribution* dist, void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream) {
    if (rows == 0) return;
    if (row_stride < token_domain || overlay_len < 0 ||
        (overlay_len > 0 && overlay == nullptr)) {
        throw std::invalid_argument("sample_drafts: bad row stride or overlay");
    }
    DraftArgs draft;
    draft.id_map = id_map;
    draft.overlay = overlay;
    draft.overlay_len = overlay_len;
    draft.position_offset = position_offset;
    draft.draw = draw;
    draft.dist = dist;
    draft.count_tokens = 0;
    launch_sample(logits, rows, token_domain, row_stride, config, nullptr, positions,
                  kSamplePurposeDraft,
                  out, draft, workspace, workspace_bytes, stream, "sample_drafts");
}

void increment_token_counts(const std::int32_t* token_ids, std::int32_t count,
                            std::int32_t* token_counts, cudaStream_t stream) {
    if (count <= 0) return;
    auto& q = sycl_rt::queue(stream);
    constexpr int kWg = 256;
    const std::size_t groups = static_cast<std::size_t>(div_up(count, kWg));
    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int idx = static_cast<int>(item.get_global_linear_id());
            if (idx < count) {
                atomic_inc_i32(&token_counts[token_ids[idx]]);
            }
        });
}

// ------------------------------------------------------------------ speculative round

void speculative_prepare_verify_inputs(const std::int32_t* anchor, const std::int32_t* drafts,
                                       const std::int32_t* base_position,
                                       const std::int32_t* current_extent, std::int32_t k,
                                       std::int32_t* verify_ids, std::int32_t* positions,
                                       cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: k must be in [1, 31]");
    }
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int T = k + 1;
            int extent = *current_extent;
            extent = extent < 0 ? 0 : (extent > k ? k : extent);
            for (int j = tid; j < T; j += 32) {
                verify_ids[j] = (j == 0) ? *anchor : (j <= extent ? drafts[j - 1] : *anchor);
                if (positions != nullptr) {
                    positions[j] = *base_position + (j <= extent ? j : extent);
                }
            }
        });
}

std::size_t speculative_accept_workspace_bytes(std::int32_t token_domain,
                                               std::int32_t max_drafts) {
    check_drafts(token_domain, max_drafts, "speculative_accept_workspace_bytes");
    return make_sampling_workspace_layout(token_domain, max_drafts + 1).bytes;
}

void speculative_accept(const std::int32_t* target_tokens, const float* logits,
                        const std::int32_t* drafts, const std::int32_t* current_extent,
                        std::int32_t k, std::int32_t token_domain, const SamplingConfig* config,
                        std::int32_t* length, std::int32_t* anchor, std::int32_t* licensed_tokens,
                        std::int32_t* licensed_count, std::int32_t* accepted, void* workspace,
                        std::size_t workspace_bytes, cudaStream_t stream,
                        const DraftDistribution* draft_dist, const std::int32_t* draft_kind) {
    check_drafts(token_domain, k, "speculative_accept");
    const std::int32_t cols = k + 1;
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, cols);
    if (workspace_bytes < layout.bytes) {
        throw std::invalid_argument("speculative_accept: workspace too small");
    }
    const std::int32_t partial_blocks = sampler_partial_blocks(token_domain);
    const std::int32_t num_tiles = partial_blocks < 64 ? partial_blocks : 64;
    const SamplingWorkspace scratch = layout.bind(workspace);
    auto& q = sycl_rt::queue(stream);

    constexpr int kWg = 256;
    constexpr int kSg = kWg / 16;  // 16
    constexpr std::int32_t kPhysicalRows = dims::kVocab;

    // Stage 1: per-(col, tile) exact SG16 bitonic top-cap (skipped for raw-greedy).
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * kSamplerCandidateCap, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<std::size_t>(cols),
                                             static_cast<std::size_t>(num_tiles) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col = static_cast<int>(item.get_group(0));
                const int tile = static_cast<int>(item.get_group(1));
                int extent = *current_extent;
                extent = extent < 0 ? 0 : (extent > k ? k : extent);
                if (col > extent) return;

                const SamplingConfig cfg = *config;
                const bool greedy = !(cfg.temperature > 0.0f);
                const bool penalties =
                    cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
                if (greedy && !penalties) return;

                const int tid = static_cast<int>(item.get_local_id(1));
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
                const std::int64_t base = static_cast<std::int64_t>(col) * kPhysicalRows;
                const int tile_len = (token_domain + num_tiles - 1) / num_tiles;
                const int t_begin = tile * tile_len;
                const int t_end = (t_begin + tile_len < token_domain) ? (t_begin + tile_len)
                                                                      : token_domain;

                if (greedy) {
                    std::uint64_t best = 0ull;
                    for (int v = t_begin + tid; v < t_end; v += kWg) {
                        const float adjusted =
                            sampling_adjusted_logit(logits[base + v], v, cfg, drafts, col);
                        const std::uint64_t key = sampling_sort_key(adjusted, v);
                        if (key > best) best = key;
                    }
                    best = wg2_max_u64(item, best, smem, kSg);
                    if (tid == 0) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, 0)] = best;
                    }
                    return;
                }

                std::uint64_t top_hi = 0ull;
                std::uint64_t top_lo = 0ull;
                for (int chunk = t_begin + sg_id * 16; chunk < t_end; chunk += kWg) {
                    const int v = chunk + lane;
                    std::uint64_t key = 0ull;
                    if (v < t_end) {
                        const float raw = logits[base + v];
                        const float adjusted =
                            penalties ? sampling_adjusted_logit(raw, v, cfg, drafts, col) : raw;
                        key = sampling_sort_key(adjusted, v);
                    }
                    sg16_merge_top20_from16(sg, top_hi, top_lo, key, cap, lane);
                }

                smem[sg_id * kSamplerCandidateCap + lane] = top_hi;
                if (lane < 4) {
                    smem[sg_id * kSamplerCandidateCap + 16 + lane] = top_lo;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    std::uint64_t m_hi = smem[lane];
                    std::uint64_t m_lo = (lane < 4) ? smem[16 + lane] : 0ull;
                    for (int w = 1; w < kSg; ++w) {
                        const std::uint64_t c_hi = smem[w * kSamplerCandidateCap + lane];
                        const std::uint64_t c_lo =
                            (lane < 4) ? smem[w * kSamplerCandidateCap + 16 + lane] : 0ull;
                        sg16_merge_top20(sg, m_hi, m_lo, c_hi, c_lo, cap, lane);
                    }
                    if (lane < cap) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, lane)] =
                            m_hi;
                    }
                    if (lane < 4 && (16 + lane) < cap) {
                        scratch.partial_keys[sampling_partial_offset(scratch, col, tile, 16 + lane)] =
                            m_lo;
                    }
                }
            });
    });

    // Stage 2: 1 WG per column merges tiles and writes per-column support into workspace.
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> smem(kSg * kSamplerCandidateCap, cgh);
        sycl::local_accessor<float, 1> cand_val(kSamplerCandidateCap, cgh);
        sycl::local_accessor<int, 1> cand_idx(kSamplerCandidateCap, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(cols) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int col = static_cast<int>(item.get_group_linear_id());
                int extent = *current_extent;
                extent = extent < 0 ? 0 : (extent > k ? k : extent);
                if (col > extent) return;

                const SamplingConfig cfg = *config;
                const bool greedy = !(cfg.temperature > 0.0f);
                const bool penalties =
                    cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;
                if (greedy && !penalties) return;

                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int cap = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);

                if (greedy) {
                    std::uint64_t best = 0ull;
                    for (int t = tid; t < num_tiles; t += kWg) {
                        const std::uint64_t key =
                            scratch.partial_keys[sampling_partial_offset(scratch, col, t, 0)];
                        if (key > best) best = key;
                    }
                    best = wg_max_u64(item, best, smem, kSg);
                    if (tid == 0) {
                        scratch.dist_idx[sampling_dist_offset(col, 0)] = sampling_key_index(best);
                    }
                    return;
                }

                std::uint64_t top_hi = 0ull;
                std::uint64_t top_lo = 0ull;
                for (int t = sg_id; t < num_tiles; t += kSg) {
                    const std::uint64_t c_hi =
                        (lane < cap)
                            ? scratch.partial_keys[sampling_partial_offset(scratch, col, t, lane)]
                            : 0ull;
                    const std::uint64_t c_lo =
                        (lane < 4 && (16 + lane) < cap)
                            ? scratch.partial_keys[sampling_partial_offset(scratch, col, t, 16 + lane)]
                            : 0ull;
                    sg16_merge_top20(sg, top_hi, top_lo, c_hi, c_lo, cap, lane);
                }

                smem[sg_id * kSamplerCandidateCap + lane] = top_hi;
                if (lane < 4) {
                    smem[sg_id * kSamplerCandidateCap + 16 + lane] = top_lo;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    std::uint64_t m_hi = smem[lane];
                    std::uint64_t m_lo = (lane < 4) ? smem[16 + lane] : 0ull;
                    for (int w = 1; w < kSg; ++w) {
                        const std::uint64_t c_hi = smem[w * kSamplerCandidateCap + lane];
                        const std::uint64_t c_lo =
                            (lane < 4) ? smem[w * kSamplerCandidateCap + 16 + lane] : 0ull;
                        sg16_merge_top20(sg, m_hi, m_lo, c_hi, c_lo, cap, lane);
                    }
                    if (lane < cap) {
                        cand_val[lane] = sampling_key_float(m_hi);
                        cand_idx[lane] = sampling_key_index(m_hi);
                    }
                    if (lane < 4 && (16 + lane) < cap) {
                        cand_val[16 + lane] = sampling_key_float(m_lo);
                        cand_idx[16 + lane] = sampling_key_index(m_lo);
                    }
                }
                sycl::group_barrier(item.get_group());

                if (tid == 0) {
                    float cv[kSamplerCandidateCap];
                    float prob[kSamplerCandidateCap];
                    for (int j = 0; j < cap; ++j) cv[j] = cand_val[j];
                    int support = 0;
                    normalize_support_t0(cfg, cv, prob, &support, cap);
                    scratch.dist_support[col] = support;
                    for (int j = 0; j < support; ++j) {
                        const int off = sampling_dist_offset(col, j);
                        scratch.dist_idx[off] = cand_idx[j];
                        scratch.dist_prob[off] = prob[j];
                    }
                }
            });
    });

    // Stage 3: sequential acceptance & commit (single work-item, zero cross-WG atomics).
    q.parallel_for(
        sycl::nd_range<1>(16, 16),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            if (item.get_local_linear_id() != 0) return;
            int extent = *current_extent;
            extent = extent < 0 ? 0 : (extent > k ? k : extent);
            const SamplingConfig cfg = *config;
            const bool greedy = !(cfg.temperature > 0.0f);
            const bool penalties =
                cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f;

            if (greedy && !penalties) {
                int a = 0;
                while (a < extent && target_tokens[a] == drafts[a]) ++a;
                speculative_store_accept_result(drafts, k, a, target_tokens[a], length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                return;
            }
            if (greedy) {
                int a = 0;
                int tstar = 0;
                for (int i = 0; i <= extent; ++i) {
                    const int selected = scratch.dist_idx[sampling_dist_offset(i, 0)];
                    if (i < extent && selected == drafts[i]) {
                        a = i + 1;
                        continue;
                    }
                    tstar = selected;
                    break;
                }
                speculative_store_accept_result(drafts, k, a, tstar, length, anchor,
                                                licensed_tokens, licensed_count, accepted, cfg);
                return;
            }

            const int L = *length;
            const bool coupled =
                draft_dist != nullptr && draft_kind != nullptr && *draft_kind != 0;
            int a = 0;
            int tstar = 0;
            for (int i = 0; i <= extent; ++i) {
                const int n = scratch.dist_support[i];
                const int* dist_idx = scratch.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = scratch.dist_prob + sampling_dist_offset(i, 0);
                if (i < extent) {
                    const int d = drafts[i];
                    float pd = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    const DraftDistribution* qd_ptr = nullptr;
                    float qd = 1.0f;
                    if (coupled) {
                        const DraftDistribution& dd = draft_dist[i];
                        const int q_n = dd.n < kDraftSupport ? dd.n : kDraftSupport;
                        for (int j = 0; j < q_n; ++j) {
                            if (dd.ids[j] == d && dd.probs[j] > 0.0f) {
                                qd_ptr = &dd;
                                qd = dd.probs[j];
                                break;
                            }
                        }
                    }
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                    if (u * qd < pd) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar = (qd_ptr != nullptr)
                                ? sampling_pick_residual(
                                      dist_idx, dist_prob, n, qd_ptr->ids, qd_ptr->probs,
                                      qd_ptr->n < kDraftSupport ? qd_ptr->n : kDraftSupport, ur)
                                : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            speculative_store_accept_result(drafts, k, a, tstar, length, anchor, licensed_tokens,
                                            licensed_count, accepted, cfg);
        });
}

// ------------------------------------------------------------------ mtp_prepare_next_round

void mtp_prepare_next_round(const std::int32_t* verify_ids, std::int32_t k,
                            const std::int32_t* next_anchor, const std::int32_t* accepted,
                            const std::int32_t* updated_frontier,
                            const std::int32_t* remaining_budget,
                            const std::int32_t* licensed_count, std::int32_t max_context,
                            std::int32_t* alignment_ids, std::int32_t* next_extent,
                            std::int32_t* ar_positions, std::int32_t* ar_valid,
                            cudaStream_t stream) {
    if (k < 1 || k + 1 > 32) {
        throw std::invalid_argument("mtp_prepare_next_round: k must be in [1, 31]");
    }
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int T = k + 1;
            int a = *accepted;
            a = a < 0 ? 0 : (a > k ? k : a);
            for (int j = tid; j < T; j += 32) {
                alignment_ids[j] = (j < a) ? verify_ids[j + 1] : *next_anchor;
            }
            if (tid == 0) {
                const int remaining = *remaining_budget - *licensed_count;
                const int budget_extent = remaining > 1 ? remaining - 1 : 0;
                const int context_extent = max_context - *updated_frontier - 1;
                int next = budget_extent < context_extent ? budget_extent : context_extent;
                next = next < 0 ? 0 : (next > k ? k : next);
                *next_extent = next;
                const int steps = k > 1 ? k - 1 : 1;
                for (int s = 0; s < steps; ++s) {
                    ar_positions[s] = *updated_frontier + s;
                    ar_valid[s] = (s + 1 < next) ? 1 : 0;
                }
            }
        });
}

}  // namespace qwengine::kernels
