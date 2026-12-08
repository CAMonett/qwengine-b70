// SYCL implementation of model step glue kernels (decode/verify bookkeeping, fused raw-greedy
// argmax/accept, MTP selection, FP8 row gather, ablation, and log-softmax utilities).

#include "model/step_kernels.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

using namespace qwengine::kernels::sycl_util;

inline std::uint32_t ordered_score_bits(float value) {
    if (value == 0.0f) value = 0.0f;
    const std::uint32_t bits = sycl::bit_cast<std::uint32_t>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline std::uint64_t order_key(float value, std::int32_t id) {
    if (id == INT_MAX) return 0ull;
    return (static_cast<std::uint64_t>(ordered_score_bits(value)) << 32) |
           static_cast<std::uint32_t>(0xffffffffu - static_cast<std::uint32_t>(id));
}

inline std::int32_t key_id(std::uint64_t key) {
    if (key == 0ull) return INT_MAX;
    return static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(key));
}

inline void atomic_inc_i32(std::int32_t* addr) {
    sycl::atomic_ref<std::int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        ref(*addr);
    ref.fetch_add(1);
}

template <int WgSize, typename LocalAcc>
inline std::uint64_t wg_argmax_row_key(sycl::nd_item<1> item, const float* row, int32_t vocab,
                                       LocalAcc& sg_keys) {
    const int tid = static_cast<int>(item.get_local_linear_id());
    std::uint64_t best = 0ull;
    const int32_t vec_n = vocab >> 2;
    const auto* row4 = reinterpret_cast<const sycl::float4*>(row);
    for (int32_t i = tid; i < vec_n; i += WgSize) {
        const sycl::float4 v = row4[i];
        const int32_t base = i << 2;
        const std::uint64_t k0 = order_key(v.x(), base);
        const std::uint64_t k1 = order_key(v.y(), base + 1);
        const std::uint64_t k2 = order_key(v.z(), base + 2);
        const std::uint64_t k3 = order_key(v.w(), base + 3);
        if (k0 > best) best = k0;
        if (k1 > best) best = k1;
        if (k2 > best) best = k2;
        if (k3 > best) best = k3;
    }
    const int32_t tail = (vec_n << 2) + tid;
    if (tail < vocab) {
        const std::uint64_t kt = order_key(row[tail], tail);
        if (kt > best) best = kt;
    }

    auto sg = item.get_sub_group();
    best = sycl::reduce_over_group(sg, best, sycl::maximum<std::uint64_t>{});
    if (sg.get_local_linear_id() == 0) {
        sg_keys[sg.get_group_linear_id()] = best;
    }
    sycl::group_barrier(item.get_group());

    std::uint64_t win = 0ull;
    if (tid == 0) {
        constexpr int kNSg = WgSize / 16;
        for (int w = 0; w < kNSg; ++w) {
            if (sg_keys[w] > win) win = sg_keys[w];
        }
    }
    return win;
}

template <int TP>
void launch_select_mtp_qsa(sycl::queue& q, __nv_bfloat16* q_buf, __nv_bfloat16* qkv,
                           __nv_bfloat16* q_idx, float* inj, const float* x_mtp,
                           const StepOutDev* out, float* x_ar) {
    constexpr int kXVecs = dims::kStreamHidden / 4;
    constexpr int kQVecs = (dims::kQsaAttnOut / TP) / 8;
    constexpr int kQkvVecs = (dims::kQsaQProjRows / TP) / 8;
    constexpr int kQkvRowV = (dims::kQsaQkvRows / TP) / 8;
    constexpr int kIdxVecs = (dims::kIndexerHeads * dims::kIndexerHeadDim) / 8;
    constexpr int kTotal = kXVecs + kQVecs + kQkvVecs + kIdxVecs + 1;
    constexpr int kWg = 256;
    const std::size_t groups = static_cast<std::size_t>((kTotal + kWg - 1) / kWg);

    q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int32_t A = out->accepted;
            const int tid = static_cast<int>(item.get_global_linear_id());
            if (tid < kXVecs) {
                reinterpret_cast<sycl::float4*>(x_ar)[tid] =
                    reinterpret_cast<const sycl::float4*>(x_mtp)[std::size_t(A) * kXVecs + tid];
                return;
            }
            if (A == 0) return;
            int off = tid - kXVecs;
            if (off < kQVecs) {
                auto* v = reinterpret_cast<sycl::uint4*>(q_buf);
                v[off] = v[std::size_t(A) * kQVecs + off];
                return;
            }
            off -= kQVecs;
            if (off < kQkvVecs) {
                auto* v = reinterpret_cast<sycl::uint4*>(qkv);
                v[off] = v[std::size_t(A) * kQkvRowV + off];
                return;
            }
            off -= kQkvVecs;
            if (off < kIdxVecs) {
                auto* v = reinterpret_cast<sycl::uint4*>(q_idx);
                v[off] = v[std::size_t(A) * kIdxVecs + off];
                return;
            }
            if (off == kIdxVecs) {
                auto* v = reinterpret_cast<sycl::float4*>(inj);
                v[0] = v[A];
            }
        });
}

}  // namespace

void step_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t s) {
    if (bytes % 16 != 0) throw std::invalid_argument("step_copy: size must be a multiple of 16");
    auto& q = sycl_rt::queue(s);
    auto* d = static_cast<sycl::int4*>(dst);
    const auto* sp = static_cast<const sycl::int4*>(src);
    const int n = static_cast<int>(bytes / 16);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            for (int i = tid; i < n; i += 32) d[i] = sp[i];
        });
}

void step_prepare_single_slot(const StepInDev* in, kernels::GdnStepControl* gdn_control,
                              const kernels::SamplingConfig* configs_array,
                              kernels::SamplingConfig* active_config,
                              const StepDraftDists* slot_dists, StepDraftDists* active_dists,
                              cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    static_assert(sizeof(StepDraftDists::next) % 16 == 0, "StepDraftDists::next must be 16B aligned");
    constexpr int kNextVecs = static_cast<int>(sizeof(StepDraftDists::next) / 16);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int slot = in->slot;
            if (tid == 0) {
                gdn_control->source_slot = slot;
                gdn_control->destination_slot = slot;
                if (configs_array && active_config) {
                    *active_config = configs_array[slot];
                }
            }
            if (slot_dists && active_dists) {
                const auto* src = reinterpret_cast<const sycl::int4*>(slot_dists[slot].next);
                auto* dst = reinterpret_cast<sycl::int4*>(active_dists->next);
                for (int i = tid; i < kNextVecs; i += 32) dst[i] = src[i];
            }
        });
}

void step_save_slot_dists(const StepInDev* in, const StepDraftDists* active_dists,
                          StepDraftDists* slot_dists, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    constexpr int kNextVecs = static_cast<int>(sizeof(StepDraftDists::next) / 16);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int slot = in->slot;
            const auto* src = reinterpret_cast<const sycl::int4*>(active_dists->next);
            auto* dst = reinterpret_cast<sycl::int4*>(slot_dists[slot].next);
            for (int i = tid; i < kNextVecs; i += 32) dst[i] = src[i];
        });
}

void step_finish_single(const StepInDev* in, StepOutDev* out, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    q.single_task([=]() {
        out->licensed_count = 1;
        out->accepted = 0;
        out->anchor = out->licensed[0];
        out->length = in->length + 1;
    });
}

void step_logit_gaps(const float* logits, int32_t rows, StepOutDev* out, cudaStream_t s) {
    if (rows <= 0) return;
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 256;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> first(kWg, cgh);
        sycl::local_accessor<float, 1> second(kWg, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row_id = static_cast<int>(item.get_group_linear_id());
                const int lane = static_cast<int>(item.get_local_linear_id());
                const float* row = logits + std::size_t(row_id) * dims::kVocab;
                float a = -std::numeric_limits<float>::infinity();
                float b = -std::numeric_limits<float>::infinity();
                for (int i = lane; i < dims::kVocab; i += kWg) {
                    const float v = row[i];
                    if (v >= a) {
                        b = a;
                        a = v;
                    } else {
                        b = sycl::fmax(b, v);
                    }
                }
                first[lane] = a;
                second[lane] = b;
                sycl::group_barrier(item.get_group());
                for (int stride = kWg / 2; stride > 0; stride >>= 1) {
                    if (lane < stride) {
                        const float fa = first[lane];
                        const float fb = first[lane + stride];
                        second[lane] =
                            sycl::fmax(sycl::fmin(fa, fb),
                                       sycl::fmax(second[lane], second[lane + stride]));
                        first[lane] = sycl::fmax(fa, fb);
                    }
                    sycl::group_barrier(item.get_group());
                }
                if (lane == 0) out->target_gap[row_id] = first[0] - second[0];
            });
    });
}

void step_set_gdn_commit(const StepOutDev* out, kernels::GdnStepControl* control, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    q.single_task([=]() { control->commit = out->accepted + 1; });
}

void step_mtp_transition(const StepInDev* in, const StepOutDev* out, int32_t T,
                         StepScratch* scratch, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    q.parallel_for(
        sycl::nd_range<1>(32, 32),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int32_t A = out->accepted;
            const int j = static_cast<int>(item.get_local_linear_id());
            if (j < T) scratch->alignment_ids[j] = (j < A) ? in->tokens[j + 1] : out->anchor;
            if (j < 4) scratch->ar_positions[j] = in->positions[0] + A + 1 + j;
            if (j == 0) scratch->bridge_pos = in->positions[0] + A;
        });
}

void step_select_hidden(const float* src, const StepOutDev* out, float* dst, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    constexpr int kVecs = dims::kStreamHidden / 4;  // 2048
    constexpr int kWg = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(kVecs), kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int i = static_cast<int>(item.get_global_linear_id());
            const int32_t A = out->accepted;
            const auto* sv =
                reinterpret_cast<const sycl::float4*>(src + std::size_t(A) * dims::kStreamHidden);
            reinterpret_cast<sycl::float4*>(dst)[i] = sv[i];
        });
}

void step_select_mtp_qsa(__nv_bfloat16* q_buf, __nv_bfloat16* qkv, __nv_bfloat16* q_idx, float* inj,
                         const float* x_mtp, const StepOutDev* out, float* x_ar, cudaStream_t s,
                         int32_t tp) {
    auto& q = sycl_rt::queue(s);
    if (tp == 2) {
        launch_select_mtp_qsa<2>(q, q_buf, qkv, q_idx, inj, x_mtp, out, x_ar);
    } else {
        launch_select_mtp_qsa<1>(q, q_buf, qkv, q_idx, inj, x_mtp, out, x_ar);
    }
}

void step_ar_advance(const float* src, float* dst, StepOutDev* out, StepScratch* scratch,
                     int32_t slot, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    if (dst != nullptr && src != nullptr) {
        constexpr int kVecs = dims::kStreamHidden / 4;
        constexpr int kWg = 256;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kVecs), kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int i = static_cast<int>(item.get_global_linear_id());
                reinterpret_cast<sycl::float4*>(dst)[i] =
                    reinterpret_cast<const sycl::float4*>(src)[i];
                if (i == 0) {
                    const int32_t tok = scratch->mtp_token[0];
                    out->mtp_drafts[slot] = tok;
                    scratch->ar_token[slot] = tok;
                }
            });
    } else {
        q.single_task([=]() {
            const int32_t tok = scratch->mtp_token[0];
            out->mtp_drafts[slot] = tok;
            scratch->ar_token[slot] = tok;
        });
    }
}

void step_greedy_decode_1(const float* logits, int32_t vocab, const StepInDev* in, StepOutDev* out,
                          StepScratch* scratch, const kernels::SamplingConfig* config,
                          bool do_mtp_transition, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 512;
    const int do_mtp = do_mtp_transition ? 1 : 0;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> sg_keys(kWg / 16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::uint64_t win = wg_argmax_row_key<kWg>(item, logits, vocab, sg_keys);
                if (item.get_local_linear_id() != 0) return;
                const int32_t picked = key_id(win);
                out->licensed[0] = picked;
                out->licensed_count = 1;
                out->accepted = 0;
                out->anchor = picked;
                out->length = in->length + 1;
                if (config->token_counts != nullptr) atomic_inc_i32(&config->token_counts[picked]);
                if (do_mtp) {
                    const int32_t p0 = in->positions[0];
                    scratch->alignment_ids[0] = picked;
                    scratch->bridge_pos = p0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + 1 + j;
                }
            });
    });
}

void step_greedy_verify_accept(const float* logits, int32_t T, int32_t vocab, const StepInDev* in,
                               StepOutDev* out, StepScratch* scratch,
                               kernels::GdnStepControl* gdn_control,
                               const kernels::SamplingConfig* config, bool do_mtp_transition,
                               cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 512;

    // Stage 1: 1 WG per column computes exact argmax into out->target[col].
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> sg_keys(kWg / 16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int32_t col = static_cast<int32_t>(item.get_group_linear_id());
                const float* row = logits + std::size_t(col) * dims::kVocab;
                const std::uint64_t win = wg_argmax_row_key<kWg>(item, row, vocab, sg_keys);
                if (item.get_local_linear_id() == 0) {
                    out->target[col] = key_id(win);
                }
            });
    });

    // Stage 2: single work-item commits greedy acceptance & optional MTP transition.
    const int do_mtp = do_mtp_transition ? 1 : 0;
    q.single_task([=]() {
        const int32_t k = T - 1;
        int32_t extent = in->k;
        if (extent < 0) extent = 0;
        if (extent > k) extent = k;
        int32_t a = 0;
        while (a < extent && out->target[a] == in->drafts[a]) ++a;
        const int32_t terminal = out->target[a];
        for (int32_t i = 0; i <= k; ++i) out->licensed[i] = 0;
        for (int32_t i = 0; i < a; ++i) out->licensed[i] = in->drafts[i];
        out->licensed[a] = terminal;
        const int32_t produced = a + 1;
        out->licensed_count = produced;
        out->accepted = a;
        out->anchor = terminal;
        out->length = in->length + produced;
        if (config->token_counts != nullptr) {
            for (int32_t i = 0; i < produced; ++i) {
                atomic_inc_i32(&config->token_counts[out->licensed[i]]);
            }
        }
        gdn_control->commit = produced;
        if (do_mtp) {
            const int32_t p0 = in->positions[0];
            for (int32_t j = 0; j < T; ++j) {
                scratch->alignment_ids[j] = (j < a) ? in->tokens[j + 1] : terminal;
            }
            scratch->bridge_pos = p0 + a;
#pragma unroll
            for (int32_t j = 0; j < 4; ++j) scratch->ar_positions[j] = p0 + a + 1 + j;
        }
    });
}

void step_greedy_draft_advance(const float* logits, int32_t vocab, const int32_t* id_map,
                               const float* src_hidden, float* dst_hidden, StepOutDev* out,
                               StepScratch* scratch, kernels::DraftDistribution* dist,
                               int32_t slot, cudaStream_t s) {
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 512;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<std::uint64_t, 1> sg_keys(kWg / 16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tid = static_cast<int>(item.get_local_linear_id());
                if (src_hidden != nullptr && dst_hidden != nullptr) {
                    constexpr int kXVecs = dims::kStreamHidden / 4;
                    const auto* sv = reinterpret_cast<const sycl::float4*>(src_hidden);
                    auto* dv = reinterpret_cast<sycl::float4*>(dst_hidden);
                    for (int i = tid; i < kXVecs; i += kWg) dv[i] = sv[i];
                }
                const std::uint64_t win = wg_argmax_row_key<kWg>(item, logits, vocab, sg_keys);
                if (tid == 0) {
                    const int32_t row = key_id(win);
                    const int32_t picked = (id_map != nullptr) ? id_map[row] : row;
                    out->mtp_drafts[slot] = picked;
                    scratch->ar_token[slot] = picked;
                    if (dist != nullptr) dist->n = 0;
                }
            });
    });
}

void gather_fp8_rows(const uint8_t* src_codes, const __nv_bfloat16* src_scales,
                     const int32_t* vocab, int32_t rows, int32_t k, uint8_t* dst_codes,
                     __nv_bfloat16* dst_scales, cudaStream_t s, const uint8_t* src_codes_hi,
                     const __nv_bfloat16* src_scales_hi, int32_t split_row) {
    if (k % 16 != 0) throw std::invalid_argument("gather_fp8_rows: k must be a multiple of 16");
    if (rows <= 0) return;
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 128;
    const int vecs = k / 16;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int32_t row = static_cast<int32_t>(item.get_group_linear_id());
            const int tid = static_cast<int>(item.get_local_linear_id());
            const int32_t src = vocab[row];
            const bool use_hi = (src_codes_hi != nullptr && src >= split_row);
            const int32_t idx = use_hi ? (src - split_row) : src;
            const auto* sv = reinterpret_cast<const sycl::uint4*>(
                (use_hi ? src_codes_hi : src_codes) + std::size_t(idx) * k);
            auto* dv = reinterpret_cast<sycl::uint4*>(dst_codes + std::size_t(row) * k);
            for (int i = tid; i < vecs; i += kWg) dv[i] = sv[i];
            if (tid == 0) dst_scales[row] = (use_hi ? src_scales_hi : src_scales)[idx];
        });
}

void step_ablate_delta_add(float* X, const float* delta, const float* dir, const float* weight,
                           int32_t T, cudaStream_t s, const float* dir2, const float* weight2) {
    if (T <= 0) return;
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 256;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> smem1(16, cgh);
        sycl::local_accessor<float, 1> smem2(16, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T * dims::kStreams) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int idx = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const float w1 = *weight;
                const float w2 = (dir2 && weight2) ? *weight2 : 0.0f;
                const std::size_t base = std::size_t(idx) * dims::kHidden;
                float* xrow = X + base;
                const float* drow = delta + base;
                if (w1 == 0.0f && w2 == 0.0f) {
                    for (int d = tid; d < dims::kHidden; d += kWg) xrow[d] += drow[d];
                    return;
                }
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                for (int d = tid; d < dims::kHidden; d += kWg) {
                    const float v = drow[d];
                    if (w1 != 0.0f) acc1 = sycl::fma(dir[d], v, acc1);
                    if (w2 != 0.0f) acc2 = sycl::fma(dir2[d], v, acc2);
                }
                acc1 = sg16_sum(sg, acc1);
                acc2 = sg16_sum(sg, acc2);
                if (sg.get_local_linear_id() == 0) {
                    smem1[sg.get_group_linear_id()] = acc1;
                    smem2[sg.get_group_linear_id()] = acc2;
                }
                sycl::group_barrier(item.get_group());
                float t1 = 0.0f, t2 = 0.0f;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    t1 += smem1[w];
                    t2 += smem2[w];
                }
                const float s1 = w1 * t1;
                const float s2 = w2 * t2;
                for (int d = tid; d < dims::kHidden; d += kWg) {
                    float out = drow[d];
                    if (w1 != 0.0f) out -= s1 * dir[d];
                    if (w2 != 0.0f) out -= s2 * dir2[d];
                    xrow[d] += out;
                }
            });
    });
}

void step_log_softmax_topk(const float* logits, int32_t rows, int32_t vocab, int32_t K,
                           float* out_vals, int32_t* out_ids, cudaStream_t s) {
    if (rows <= 0 || K <= 0) return;
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 256;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sval(kWg, cgh);
        sycl::local_accessor<int32_t, 1> sidx(kWg, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                const float* x = logits + std::size_t(row) * vocab;

                float local_max = -std::numeric_limits<float>::infinity();
                for (int i = tid; i < vocab; i += kWg) local_max = sycl::fmax(local_max, x[i]);
                sval[tid] = local_max;
                sycl::group_barrier(item.get_group());
                for (int st = kWg / 2; st > 0; st >>= 1) {
                    if (tid < st) sval[tid] = sycl::fmax(sval[tid], sval[tid + st]);
                    sycl::group_barrier(item.get_group());
                }
                const float rmax = sval[0];

                float local_sum = 0.0f;
                for (int i = tid; i < vocab; i += kWg) local_sum += sycl::exp(x[i] - rmax);
                sval[tid] = local_sum;
                sycl::group_barrier(item.get_group());
                for (int st = kWg / 2; st > 0; st >>= 1) {
                    if (tid < st) sval[tid] += sval[tid + st];
                    sycl::group_barrier(item.get_group());
                }
                const float lse = rmax + sycl::log(sval[0]);

                float prev_val = std::numeric_limits<float>::infinity();
                int32_t prev_id = -1;
                for (int k = 0; k < K; ++k) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = vocab;
                    for (int i = tid; i < vocab; i += kWg) {
                        const float v = x[i];
                        if ((v < prev_val || (v == prev_val && i > prev_id)) &&
                            (v > bv || (v == bv && i < bi))) {
                            bv = v;
                            bi = i;
                        }
                    }
                    sval[tid] = bv;
                    sidx[tid] = bi;
                    sycl::group_barrier(item.get_group());
                    for (int st = kWg / 2; st > 0; st >>= 1) {
                        if (tid < st) {
                            const float ov = sval[tid + st];
                            const int32_t oi = sidx[tid + st];
                            if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                                sval[tid] = ov;
                                sidx[tid] = oi;
                            }
                        }
                        sycl::group_barrier(item.get_group());
                    }
                    prev_val = sval[0];
                    prev_id = sidx[0];
                    if (tid == 0) {
                        out_vals[std::size_t(row) * K + k] = prev_val - lse;
                        out_ids[std::size_t(row) * K + k] = prev_id;
                    }
                    sycl::group_barrier(item.get_group());
                }
            });
    });
}

void step_log_softmax_gather(const float* logits, int32_t rows, int32_t vocab,
                             const int32_t* ref_ids, int32_t K, float* out_logprobs,
                             int32_t* out_argmax, cudaStream_t s) {
    if (rows <= 0) return;
    auto& q = sycl_rt::queue(s);
    constexpr int kWg = 256;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> sval(kWg, cgh);
        sycl::local_accessor<int32_t, 1> sidx(kWg, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(rows) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                const float* x = logits + std::size_t(row) * vocab;

                float bv = -std::numeric_limits<float>::infinity();
                int32_t bi = vocab;
                for (int i = tid; i < vocab; i += kWg) {
                    const float v = x[i];
                    if (v > bv || (v == bv && i < bi)) {
                        bv = v;
                        bi = i;
                    }
                }
                sval[tid] = bv;
                sidx[tid] = bi;
                sycl::group_barrier(item.get_group());
                for (int st = kWg / 2; st > 0; st >>= 1) {
                    if (tid < st) {
                        const float ov = sval[tid + st];
                        const int32_t oi = sidx[tid + st];
                        if (ov > sval[tid] || (ov == sval[tid] && oi < sidx[tid])) {
                            sval[tid] = ov;
                            sidx[tid] = oi;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }
                const float rmax = sval[0];
                if (tid == 0 && out_argmax != nullptr) out_argmax[row] = sidx[0];

                float local_sum = 0.0f;
                for (int i = tid; i < vocab; i += kWg) local_sum += sycl::exp(x[i] - rmax);
                sval[tid] = local_sum;
                sycl::group_barrier(item.get_group());
                for (int st = kWg / 2; st > 0; st >>= 1) {
                    if (tid < st) sval[tid] += sval[tid + st];
                    sycl::group_barrier(item.get_group());
                }
                const float lse = rmax + sycl::log(sval[0]);
                const int32_t* ids = ref_ids + std::size_t(row) * K;
                float* dst = out_logprobs + std::size_t(row) * K;
                for (int k = tid; k < K; k += kWg) dst[k] = x[ids[k]] - lse;
            });
    });
}

}  // namespace qwengine::model
