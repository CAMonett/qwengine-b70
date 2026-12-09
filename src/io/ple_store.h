#pragma once

// RAM/mmap-backed Per-Layer N-gram Embedding (PLE) row store for Qwen4-35B-A3B.
//
// In RadixArk/Qwen4-35B-A3B-NVFP4, the 160,003,584 x 128 FP8-E4M3 n-gram table is split across
// 128 contiguous shards (`shard_0` .. `shard_127`, each 1,250,028 rows x 128 B = 160 MB, total
// 20.48 GB) with a single FP32 `weight_scale`. Each shard's backing safetensors file is mmap'd
// read-only so the Linux page cache serves lookups directly from system RAM with zero offline
// conversion and zero extra copies.
//
// Hashing (Qwen4MoeTextNGramEmbedding): for token x_t with history
//   h1 = x_{t-1},  h2 = (x_{t-1} == eos) ? eos : x_{t-2}
// (positions before sequence start read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)

#include "core/model_dims.h"
#include "core/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include <sys/types.h>

namespace qwengine::io {

inline constexpr int kNgramHeads         = dims::kPleHeads;     // 16
inline constexpr int kNgramHeadsPerOrder = 8;
inline constexpr int kNgramRowBytes      = dims::kPleRowBytes;  // 128 B (FP8 E4M3)
inline constexpr int kNgramShards        = 128;

enum class PleResidency : std::uint8_t {
    Mmap,  // file-backed mmap (page cache), current default
    Anon,  // anonymous 2 MiB-aligned copy (THP), filled at startup
};

[[nodiscard]] const char* ple_residency_name(PleResidency r) noexcept;
// "mmap" | "anon"; nullopt otherwise.
[[nodiscard]] std::optional<PleResidency> parse_ple_residency(std::string_view s) noexcept;

namespace detail {

// pread(2)-compatible function; tests inject short reads and EINTR through it.
using PreadFn = ssize_t (*)(int fd, void* buf, std::size_t count, off_t offset);

// Copies bytes [offset, offset + bytes) of `fd` into `dst` in pieces of at most `chunk_bytes`.
// Loops on short reads and EINTR, throws std::runtime_error on read errors or a premature EOF
// (`what` names the source in messages). After each chunk is complete it calls
// posix_fadvise(POSIX_FADV_DONTNEED) on that source range so the data is not held twice.
void pread_fill(int fd, std::uint64_t offset, std::uint64_t bytes, std::uint8_t* dst,
                std::size_t chunk_bytes, PreadFn pread_fn = nullptr, const char* what = "");

// /proc/self/smaps totals over the VMAs that overlap [addr, addr + len).
struct SmapsCoverage {
    bool ok                    = false;
    std::uint64_t size         = 0;
    std::uint64_t rss          = 0;
    std::uint64_t anon_huge    = 0;  // AnonHugePages
    std::uint64_t locked       = 0;  // Locked
};
[[nodiscard]] SmapsCoverage smaps_coverage(const void* addr, std::size_t len);

}  // namespace detail

struct PleStoreOptions {
    PleResidency residency       = PleResidency::Mmap;
    std::size_t fill_chunk_bytes = std::size_t(64) << 20;  // Anon: pread chunk size
    bool try_mlock               = true;                   // Anon: best-effort mlock2(ONFAULT)
    detail::PreadFn pread_fn     = nullptr;                // Anon: test hook (nullptr = ::pread)
};

struct PleParams {
    std::int64_t multipliers[3]             = {};
    std::int64_t head_sizes[kNgramHeads]    = {};
    std::int64_t head_offsets[kNgramHeads]  = {};
    std::int32_t eos                        = dims::kEosToken;
    float weight_scale                      = 1.0f;
    std::uint64_t shard_rows                = 0;
    std::uint64_t total_rows                = 0;
};

struct NgramHistory {
    std::int32_t prev1 = dims::kEosToken;  // x_{t-1}
    std::int32_t prev2 = dims::kEosToken;  // x_{t-2}

    static NgramHistory start(std::int32_t eos = dims::kEosToken) { return NgramHistory{eos, eos}; }
    [[nodiscard]] NgramHistory advanced(const std::int32_t* tokens, int n,
                                        std::int32_t eos = dims::kEosToken) const;
};

// Computes global row ids out[T][16] for tokens[0..T) following `history`.
void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out);

class PleStore {
public:
    explicit PleStore(const SafetensorsModel& model, std::int32_t eos = dims::kEosToken,
                      const PleStoreOptions& options = {});
    ~PleStore();

    PleStore(const PleStore&)            = delete;
    PleStore& operator=(const PleStore&) = delete;

    [[nodiscard]] const PleParams& params() const noexcept { return params_; }
    [[nodiscard]] float weight_scale() const noexcept { return params_.weight_scale; }
    [[nodiscard]] std::uint64_t table_bytes() const noexcept {
        return params_.total_rows * kNgramRowBytes;
    }
    [[nodiscard]] std::uint64_t lookups() const noexcept { return lookups_; }
    [[nodiscard]] PleResidency residency() const noexcept { return residency_; }
    // Anon mode: base and length of the anonymous region (nullptr/0 in Mmap mode).
    [[nodiscard]] const std::uint8_t* anon_data() const noexcept { return anon_; }
    [[nodiscard]] std::size_t anon_bytes() const noexcept { return anon_len_; }
    [[nodiscard]] bool anon_mlocked() const noexcept { return anon_locked_; }
    [[nodiscard]] double fill_seconds() const noexcept { return fill_seconds_; }

    // Gathers raw FP8 E4M3 rows [T][16][128] into `staging` (T * 2048 bytes, 16-byte aligned).
    void gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                       std::uint8_t* staging);

private:
    struct MappedFile {
        void* addr         = nullptr;
        std::size_t length = 0;
    };

    PleParams params_{};
    std::vector<MappedFile> mappings_;
    std::vector<const std::uint8_t*> shard_base_;  // [128] pointers into mmap'd files or anon_
    PleResidency residency_  = PleResidency::Mmap;
    std::uint8_t* anon_      = nullptr;  // 2 MiB-aligned anonymous region (Anon mode)
    std::size_t anon_len_    = 0;        // mapped length (table bytes rounded up to 2 MiB)
    bool anon_locked_        = false;
    double fill_seconds_     = 0;

    void release() noexcept;
    std::uint64_t lookups_ = 0;
};

}  // namespace qwengine::io
