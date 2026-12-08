// SYCL implementation of single-process 2-GPU P2P communicator for TP2.
// Uses system-scope posted-write release store to peer VRAM + local-VRAM acquire poll
// (NO remote PCIe peer atomic RMWs -> works over both W790-ACE PCIe P2P and PVC Xe Link!)
// with deterministic partial[0] + partial[1] summation order and full SYCL graph compatibility.

#include "kernels/comm/p2p_comm.h"

#include "core/device.h"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwengine::kernels {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

inline void st_relaxed_sys(std::uint32_t* p, std::uint32_t v) {
    sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        ref(*p);
    ref.store(v, sycl::memory_order::relaxed);
}

inline std::uint32_t ld_relaxed_sys(const std::uint32_t* p) {
    sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                     sycl::access::address_space::global_space>
        ref(*const_cast<std::uint32_t*>(p));
    return ref.load(sycl::memory_order::relaxed);
}

inline void st_release_sys(std::uint32_t* p, std::uint32_t v) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    st_relaxed_sys(p, v);
}

inline std::uint32_t ld_acquire_sys(const std::uint32_t* p) {
    const std::uint32_t v = ld_relaxed_sys(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

inline std::uint32_t p2p_wg_barrier(sycl::nd_item<1> item, std::uint32_t* local_flags,
                                    std::uint32_t* peer_flags, std::uint32_t* seq_counters) {
    const int cta = static_cast<int>(item.get_group_linear_id());
    std::uint32_t seq = seq_counters[cta] + 1u;
    if (item.get_local_linear_id() == 0) {
        seq_counters[cta] = seq;
        st_release_sys(peer_flags + cta, seq);
        while (ld_relaxed_sys(local_flags + cta) < seq) {
        }
    }
    sycl::group_barrier(item.get_group());
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return seq;
}

// Tuned on 2x Intel Arc Pro B70 (PCIe P2P) with kArWg=1024:
// Fewer CTAs minimize PCIe system-scope barrier flags while 1024 threads/WG saturate posted writes.
int choose_ar_ctas(std::int32_t T) {
    if (T <= 8) return 1;
    if (T <= 32) return 2;
    if (T <= 128) return 4;
    return 8;
}

constexpr int kArWg = 1024;

// PCIe Push-then-Signal AllReduce + 4-stream GR residual write:
// Each GPU pushes (PCIe posted-writes) its own partial slice into peer_recv[peer][slot][seq&1],
// runs a per-CTA posted-write release fence + barrier, and then reads BOTH local partial and
// local peer_recv[rank][slot][seq&1] from local GDDR6 (ZERO PCIe non-posted reads!).
// Fixed rank0 + rank1 summation order keeps both GPUs 100% bit-identical.
template <typename TPartial>
void launch_ar_gr_write(sycl::queue& q, int rank, const TPartial* local_src,
                        TPartial* peer_dst0, TPartial* peer_dst1,
                        const TPartial* local_recv0, const TPartial* local_recv1,
                        const float* inj, float* X, std::uint32_t* local_flags,
                        std::uint32_t* peer_flags, std::uint32_t* seq_counters, std::int32_t T) {
    const int ctas = choose_ar_ctas(T);
    constexpr int kWg = kArWg;
    const int stride = ctas * kWg;
    constexpr int H = dims::kHidden;  // 2048

    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(ctas) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int cta = static_cast<int>(item.get_group_linear_id());
            const int tid_glb = static_cast<int>(item.get_global_linear_id());
            const std::uint32_t seq = seq_counters[cta] + 1u;
            const std::uint32_t par = seq & 1u;
            const int n = T * H;

            // Phase 1: PCIe posted-write push of local partial slice into peer's local VRAM.
            // For FP32 decode/verify steps (T <= 16), each work-item owns at most 4 float4s
            // (T <= 8: 1 CTA = 1024 threads, n4 <= 4096; T = 9..16: 2 CTAs = 2048 threads,
            // n4 <= 8192). Cache local_src in registers during Phase 1 to eliminate the Phase 3
            // local GDDR6 re-read of local_src.
            sycl::float4 cached[4];
            const bool cache_local = std::is_same_v<TPartial, float> && (T <= 16);
            if constexpr (std::is_same_v<TPartial, float>) {
                const int n4 = n / 4;
                const auto* sv = reinterpret_cast<const sycl::float4*>(local_src);
                auto* dv = reinterpret_cast<sycl::float4*>(par ? peer_dst1 : peer_dst0);
                if (cache_local) {
                    int k = 0;
                    for (int idx = tid_glb; idx < n4; idx += stride, ++k) {
                        const sycl::float4 v = sv[idx];
                        cached[k] = v;
                        dv[idx] = v;
                    }
                } else {
                    for (int idx = tid_glb; idx < n4; idx += stride) {
                        dv[idx] = sv[idx];
                    }
                }
            } else {
                const int n8 = n / 8;
                const auto* sv = reinterpret_cast<const sycl::uint4*>(local_src);
                auto* dv = reinterpret_cast<sycl::uint4*>(par ? peer_dst1 : peer_dst0);
                for (int idx = tid_glb; idx < n8; idx += stride) {
                    dv[idx] = sv[idx];
                }
            }
            // Flush every subgroup's posted writes to PCIe before thread 0 signals peer_flags.
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(item.get_group());

            // Phase 2: Posted-write signal + relaxed local flag poll (single acquire after exit).
            if (item.get_local_linear_id() == 0) {
                seq_counters[cta] = seq;
                st_relaxed_sys(peer_flags + cta, seq);
                while (ld_relaxed_sys(local_flags + cta) < seq) {
                }
            }
            sycl::group_barrier(item.get_group());
            // Invalidate every subgroup's L1 before reading peer's freshly pushed local_recv.
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);

            // Phase 3: 100% local GDDR6 reads in exact rank0 + rank1 order + 4-stream GR write.
            const TPartial* local_recv = par ? local_recv1 : local_recv0;

            if constexpr (std::is_same_v<TPartial, float>) {
                const int n4 = n / 4;
                if (cache_local) {
                    const auto* rv = reinterpret_cast<const sycl::float4*>(local_recv);
                    int k = 0;
                    for (int idx = tid_glb; idx < n4; idx += stride, ++k) {
                        const int elem = idx * 4;
                        const int t = elem / H;
                        const int d = elem - t * H;
                        const sycl::float4 loc = cached[k];
                        const sycl::float4 rem = rv[idx];
                        const sycl::float4 y = (rank == 0) ? (loc + rem) : (rem + loc);
                        const float* it = inj + t * 4;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float w = it[s];
                            auto* dst = reinterpret_cast<sycl::float4*>(
                                X + (static_cast<std::size_t>(t) * 4 + s) * H + d);
                            *dst = *dst + y * w;
                        }
                    }
                } else {
                    const TPartial* p0 = (rank == 0) ? local_src : local_recv;
                    const TPartial* p1 = (rank == 0) ? local_recv : local_src;
                    const auto* p0v = reinterpret_cast<const sycl::float4*>(p0);
                    const auto* p1v = reinterpret_cast<const sycl::float4*>(p1);
                    for (int idx = tid_glb; idx < n4; idx += stride) {
                        const int elem = idx * 4;
                        const int t = elem / H;
                        const int d = elem - t * H;
                        const sycl::float4 y = p0v[idx] + p1v[idx];
                        const float* it = inj + t * 4;
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const float w = it[s];
                            auto* dst = reinterpret_cast<sycl::float4*>(
                                X + (static_cast<std::size_t>(t) * 4 + s) * H + d);
                            *dst = *dst + y * w;
                        }
                    }
                }
            } else {
                const TPartial* p0 = (rank == 0) ? local_src : local_recv;
                const TPartial* p1 = (rank == 0) ? local_recv : local_src;
                const int n8 = n / 8;
                const auto* p0v = reinterpret_cast<const sycl::uint4*>(p0);
                const auto* p1v = reinterpret_cast<const sycl::uint4*>(p1);
                for (int idx = tid_glb; idx < n8; idx += stride) {
                    const int elem = idx * 8;
                    const int t = elem / H;
                    const int d = elem - t * H;
                    alignas(16) __nv_bfloat16 a[8], b[8];
                    *reinterpret_cast<sycl::uint4*>(a) = p0v[idx];
                    *reinterpret_cast<sycl::uint4*>(b) = p1v[idx];
                    float yv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        yv[k] = static_cast<float>(a[k]) + static_cast<float>(b[k]);
                    }
                    const sycl::float4 y0(yv[0], yv[1], yv[2], yv[3]);
                    const sycl::float4 y1(yv[4], yv[5], yv[6], yv[7]);
                    const float* it = inj + t * 4;
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const float w = it[s];
                        auto* dst = reinterpret_cast<sycl::float4*>(
                            X + (static_cast<std::size_t>(t) * 4 + s) * H + d);
                        dst[0] = dst[0] + y0 * w;
                        dst[1] = dst[1] + y1 * w;
                    }
                }
            }
        });
}

}  // namespace

std::size_t P2pComm::estimate_per_gpu_bytes(std::int32_t max_tokens) noexcept {
    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(max_tokens) * dims::kHidden * sizeof(float));
    const std::size_t ctrl_bytes = align_up(sizeof(std::uint32_t) * kMaxCtas);
    // kSlots local partial buffers + 2*kSlots parity peer_recv buffers + ctrl flags/seqs.
    return (3 * kSlots) * partial_bytes + (2 * kSlots + 4) * ctrl_bytes;
}

P2pComm::P2pComm(std::array<int, 2> devices, std::int32_t max_tokens)
    : devices_(devices), max_tokens_(std::max<std::int32_t>(max_tokens, 16)) {
    if (devices_[0] == devices_[1]) {
        throw std::invalid_argument("P2pComm: TP2 requires two distinct GPU devices");
    }
    int prev_dev = 0;
    CUDA_CHECK(cudaGetDevice(&prev_dev));

    int can01 = 0, can10 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, devices_[0], devices_[1]));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, devices_[1], devices_[0]));
    if (!can01 || !can10) {
        throw std::runtime_error("P2pComm: GPU P2P access not supported between devices " +
                                 std::to_string(devices_[0]) + " and " +
                                 std::to_string(devices_[1]));
    }

    auto enable_peer = [](int src, int dst) {
        CUDA_CHECK(cudaSetDevice(src));
        const cudaError_t e = cudaDeviceEnablePeerAccess(dst, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            throw std::runtime_error(std::string("P2pComm: cudaDeviceEnablePeerAccess failed: ") +
                                     cudaGetErrorString(e));
        }
        if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    };
    enable_peer(devices_[0], devices_[1]);
    enable_peer(devices_[1], devices_[0]);

    const std::size_t partial_bytes =
        align_up(static_cast<std::size_t>(max_tokens_) * dims::kHidden * sizeof(float));
    const std::size_t ctrl_bytes = align_up(sizeof(std::uint32_t) * kMaxCtas);
    per_gpu_bytes_ = estimate_per_gpu_bytes(max_tokens_);

    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[r]));
        CUDA_CHECK(cudaMalloc(&base_[r], per_gpu_bytes_));
        CUDA_CHECK(cudaMemset(base_[r], 0, per_gpu_bytes_));
        auto* p = static_cast<unsigned char*>(base_[r]);
        for (int s = 0; s < kSlots; ++s) {
            partial_[r][s] = reinterpret_cast<float*>(p);
            p += partial_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            for (int par = 0; par < 2; ++par) {
                peer_recv_[r][s][par] = reinterpret_cast<float*>(p);
                p += partial_bytes;
            }
        }
        for (int s = 0; s < kSlots; ++s) {
            flags_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        for (int s = 0; s < kSlots; ++s) {
            seq_[r][s] = reinterpret_cast<std::uint32_t*>(p);
            p += ctrl_bytes;
        }
        logit_flag_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        logit_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ctrl_flag_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
        ctrl_seq_[r] = reinterpret_cast<std::uint32_t*>(p);
        p += ctrl_bytes;
    }

    CUDA_CHECK(cudaSetDevice(prev_dev));
}

P2pComm::~P2pComm() {
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    for (int r = 0; r < 2; ++r) {
        if (base_[r]) {
            cudaSetDevice(devices_[r]);
            cudaFree(base_[r]);
            base_[r] = nullptr;
        }
    }
    if (has_prev) cudaSetDevice(prev_dev);
}

void P2pComm::allreduce_gr_write_bf16(int rank, int slot, std::int32_t T, const float* inj,
                                      float* X, cudaStream_t stream) const {
    const int peer = 1 - rank;
    auto& q = sycl_rt::queue(stream);
    launch_ar_gr_write<__nv_bfloat16>(
        q, rank, partial_bf16(rank, slot),
        reinterpret_cast<__nv_bfloat16*>(peer_recv_[peer][slot][0]),
        reinterpret_cast<__nv_bfloat16*>(peer_recv_[peer][slot][1]),
        reinterpret_cast<const __nv_bfloat16*>(peer_recv_[rank][slot][0]),
        reinterpret_cast<const __nv_bfloat16*>(peer_recv_[rank][slot][1]), inj, X,
        flags_[rank][slot], flags_[peer][slot], seq_[rank][slot], T);
}

void P2pComm::allreduce_gr_write_f32(int rank, int slot, std::int32_t T, const float* inj,
                                     float* X, cudaStream_t stream) const {
    const int peer = 1 - rank;
    auto& q = sycl_rt::queue(stream);
    launch_ar_gr_write<float>(q, rank, partial_f32(rank, slot), peer_recv_[peer][slot][0],
                              peer_recv_[peer][slot][1], peer_recv_[rank][slot][0],
                              peer_recv_[rank][slot][1], inj, X, flags_[rank][slot],
                              flags_[peer][slot], seq_[rank][slot], T);
}

void P2pComm::allreduce_sum_f32(int rank, int slot, std::int32_t T, float* out,
                                cudaStream_t stream) const {
    const int ctas = choose_ar_ctas(T);
    const int peer = 1 - rank;
    constexpr int kWg = kArWg;
    const int stride = ctas * kWg;
    const int n4 = (T * dims::kHidden) / 4;

    const float* local_src = partial_f32(rank, slot);
    float* peer_dst0 = peer_recv_[peer][slot][0];
    float* peer_dst1 = peer_recv_[peer][slot][1];
    const float* local_recv0 = peer_recv_[rank][slot][0];
    const float* local_recv1 = peer_recv_[rank][slot][1];
    std::uint32_t* lf = flags_[rank][slot];
    std::uint32_t* pf = flags_[peer][slot];
    std::uint32_t* sc = seq_[rank][slot];
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(static_cast<std::size_t>(ctas) * kWg, kWg),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int cta = static_cast<int>(item.get_group_linear_id());
            const int tid_glb = static_cast<int>(item.get_global_linear_id());
            const std::uint32_t seq = sc[cta] + 1u;
            const std::uint32_t par = seq & 1u;
            const auto* sv = reinterpret_cast<const sycl::float4*>(local_src);
            auto* dv = reinterpret_cast<sycl::float4*>(par ? peer_dst1 : peer_dst0);
            for (int idx = tid_glb; idx < n4; idx += stride) {
                dv[idx] = sv[idx];
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(item.get_group());
            if (item.get_local_linear_id() == 0) {
                sc[cta] = seq;
                st_relaxed_sys(pf + cta, seq);
                while (ld_relaxed_sys(lf + cta) < seq) {
                }
            }
            sycl::group_barrier(item.get_group());
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            const float* local_recv = par ? local_recv1 : local_recv0;
            const auto* p0v = reinterpret_cast<const sycl::float4*>(rank == 0 ? local_src : local_recv);
            const auto* p1v = reinterpret_cast<const sycl::float4*>(rank == 0 ? local_recv : local_src);
            auto* ov = reinterpret_cast<sycl::float4*>(out);
            for (int idx = tid_glb; idx < n4; idx += stride) {
                ov[idx] = p0v[idx] + p1v[idx];
            }
        });
}

void P2pComm::gather_logits_hi_f32(int rank, std::int32_t rows, std::int32_t lo_vocab,
                                   std::int32_t hi_vocab, std::int32_t full_vocab,
                                   const float* local_src, float* rank0_full,
                                   cudaStream_t stream) const {
    constexpr int kCopyCtas = 4;
    constexpr int kWg = 512;
    constexpr int kStride = kCopyCtas * kWg;
    auto& q = sycl_rt::queue(stream);

    if (rank == 1) {
        std::uint32_t* r0_flag = logit_flag_[0];
        std::uint32_t* r1_seq = logit_seq_[1];
        const int hi4 = hi_vocab / 4;
        const int total4 = rows * hi4;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kCopyCtas) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int tid_glb = static_cast<int>(item.get_global_linear_id());
                for (int idx = tid_glb; idx < total4; idx += kStride) {
                    const int r = idx / hi4;
                    const int c4 = idx - r * hi4;
                    const auto* s = reinterpret_cast<const sycl::float4*>(
                        local_src + static_cast<std::size_t>(r) * hi_vocab + c4 * 4);
                    auto* d = reinterpret_cast<sycl::float4*>(
                        rank0_full + static_cast<std::size_t>(r) * full_vocab + lo_vocab + c4 * 4);
                    *d = *s;
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                sycl::group_barrier(item.get_group());
                if (item.get_local_linear_id() == 0) {
                    const int cta = static_cast<int>(item.get_group_linear_id());
                    const std::uint32_t seq = r1_seq[cta] + 1u;
                    r1_seq[cta] = seq;
                    st_relaxed_sys(r0_flag + cta, seq);
                }
            });
    } else {
        std::uint32_t* r0_flag = logit_flag_[0];
        std::uint32_t* r0_seq = logit_seq_[0];
        const int lo4 = lo_vocab / 4;
        const int total4 = rows * lo4;
        q.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(kCopyCtas) * kWg, kWg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                if (local_src != nullptr && rank0_full != nullptr && local_src != rank0_full) {
                    const int tid_glb = static_cast<int>(item.get_global_linear_id());
                    for (int idx = tid_glb; idx < total4; idx += kStride) {
                        const int r = idx / lo4;
                        const int c4 = idx - r * lo4;
                        const auto* s = reinterpret_cast<const sycl::float4*>(
                            local_src + static_cast<std::size_t>(r) * lo_vocab + c4 * 4);
                        auto* d = reinterpret_cast<sycl::float4*>(
                            rank0_full + static_cast<std::size_t>(r) * full_vocab + c4 * 4);
                        *d = *s;
                    }
                }
                if (item.get_local_linear_id() == 0) {
                    const int cta = static_cast<int>(item.get_group_linear_id());
                    const std::uint32_t seq = r0_seq[cta] + 1u;
                    r0_seq[cta] = seq;
                    while (ld_relaxed_sys(r0_flag + cta) < seq) {
                    }
                }
                sycl::group_barrier(item.get_group());
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            });
    }
}

void P2pComm::send_bytes_from_rank0(int rank, const void* src_rank0, void* dst_rank1,
                                    std::size_t bytes, cudaStream_t stream) const {
    if (bytes % 4 != 0) {
        throw std::invalid_argument("P2pComm::send_bytes_from_rank0: bytes must be a multiple of 4");
    }
    auto& q = sycl_rt::queue(stream);
    if (rank == 0) {
        const auto* src = static_cast<const std::uint32_t*>(src_rank0);
        auto* dst = static_cast<std::uint32_t*>(dst_rank1);
        const std::uint32_t words = static_cast<std::uint32_t>(bytes / 4);
        std::uint32_t* r1_flag = ctrl_flag_[1];
        std::uint32_t* r0_seq = ctrl_seq_[0];
        q.parallel_for(
            sycl::nd_range<1>(64, 64),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::uint32_t tid = static_cast<std::uint32_t>(item.get_local_linear_id());
                for (std::uint32_t i = tid; i < words; i += 64u) dst[i] = src[i];
                sycl::group_barrier(item.get_group());
                if (tid == 0u) {
                    const std::uint32_t seq = r0_seq[0] + 1u;
                    r0_seq[0] = seq;
                    st_release_sys(r1_flag, seq);
                }
            });
    } else {
        std::uint32_t* r1_flag = ctrl_flag_[1];
        std::uint32_t* r1_seq = ctrl_seq_[1];
        q.parallel_for(
            sycl::nd_range<1>(16, 16),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                if (item.get_local_linear_id() == 0) {
                    const std::uint32_t seq = r1_seq[0] + 1u;
                    r1_seq[0] = seq;
                    while (ld_acquire_sys(r1_flag) < seq) {
                    }
                }
            });
    }
}

void P2pComm::barrier(int rank, int slot, cudaStream_t stream) const {
    const int peer = 1 - rank;
    std::uint32_t* lf = flags_[rank][slot];
    std::uint32_t* pf = flags_[peer][slot];
    std::uint32_t* sc = seq_[rank][slot];
    auto& q = sycl_rt::queue(stream);
    q.parallel_for(
        sycl::nd_range<1>(16, 16),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            p2p_wg_barrier(item, lf, pf, sc);
        });
}

}  // namespace qwengine::kernels
