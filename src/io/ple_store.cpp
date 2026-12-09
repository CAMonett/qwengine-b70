#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace qwengine::io {

namespace {

constexpr std::size_t kHuge = std::size_t(2) << 20;

std::size_t round_up_huge(std::size_t n) { return (n + kHuge - 1) / kHuge * kHuge; }

// 2 MiB-aligned anonymous mapping: over-map by one huge page, then trim head and tail.
std::uint8_t* map_anon_aligned(std::size_t len) {
    const std::size_t span = len + kHuge;
    void* raw = ::mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                       -1, 0);
    if (raw == MAP_FAILED) {
        throw std::runtime_error("PleStore: anonymous mmap of " + std::to_string(span) +
                                 " bytes failed: " + std::strerror(errno));
    }
    const auto base    = reinterpret_cast<std::uintptr_t>(raw);
    const auto aligned = (base + kHuge - 1) & ~(std::uintptr_t(kHuge) - 1);
    const std::size_t head = aligned - base;
    const std::size_t tail = span - head - len;
    if (head) ::munmap(raw, head);
    if (tail) ::munmap(reinterpret_cast<void*>(aligned + len), tail);
    return reinterpret_cast<std::uint8_t*>(aligned);
}

}  // namespace

const char* ple_residency_name(PleResidency r) noexcept {
    return r == PleResidency::Anon ? "anon" : "mmap";
}

std::optional<PleResidency> parse_ple_residency(std::string_view s) noexcept {
    if (s == "mmap") return PleResidency::Mmap;
    if (s == "anon") return PleResidency::Anon;
    return std::nullopt;
}

namespace detail {

void pread_fill(int fd, std::uint64_t offset, std::uint64_t bytes, std::uint8_t* dst,
                std::size_t chunk_bytes, PreadFn pread_fn, const char* what) {
    if (chunk_bytes == 0) chunk_bytes = std::size_t(64) << 20;
    if (pread_fn == nullptr) pread_fn = &::pread;
    std::uint64_t done = 0;
    while (done < bytes) {
        const std::uint64_t chunk_off = offset + done;
        const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_bytes, bytes - done));
        std::size_t got_total = 0;
        while (got_total < chunk) {
            const ssize_t got = pread_fn(fd, dst + done + got_total, chunk - got_total,
                                         static_cast<off_t>(chunk_off + got_total));
            if (got < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("PleStore: pread failed for ") + what + " at " +
                                         std::to_string(chunk_off + got_total) + ": " +
                                         std::strerror(errno));
            }
            if (got == 0) {
                throw std::runtime_error(std::string("PleStore: unexpected end of file in ") + what +
                                         " at " + std::to_string(chunk_off + got_total));
            }
            got_total += static_cast<std::size_t>(got);
        }
        // Drop this source chunk from the page cache (best effort; pages mapped by another
        // process stay). The kernel rounds the range to whole pages.
        (void)::posix_fadvise(fd, static_cast<off_t>(chunk_off), static_cast<off_t>(chunk),
                              POSIX_FADV_DONTNEED);
        done += chunk;
    }
}

SmapsCoverage smaps_coverage(const void* addr, std::size_t len) {
    SmapsCoverage c;
    std::ifstream in("/proc/self/smaps");
    if (!in) return c;
    const auto lo = reinterpret_cast<std::uintptr_t>(addr);
    const auto hi = lo + len;
    bool inside   = false;
    std::string line;
    while (std::getline(in, line)) {
        unsigned long long a = 0, b = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx ", &a, &b) == 2 && line.find(':') > line.find(' ')) {
            inside = (a < hi && b > lo);
            continue;
        }
        if (!inside) continue;
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "Size: %llu kB", &kb) == 1) c.size += kb << 10;
        else if (std::sscanf(line.c_str(), "Rss: %llu kB", &kb) == 1) c.rss += kb << 10;
        else if (std::sscanf(line.c_str(), "AnonHugePages: %llu kB", &kb) == 1) c.anon_huge += kb << 10;
        else if (std::sscanf(line.c_str(), "Locked: %llu kB", &kb) == 1) c.locked += kb << 10;
    }
    c.ok = true;
    return c;
}

}  // namespace detail

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1 = history.prev1;
    std::int32_t prev2 = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0 = tokens[t];
        const std::int32_t h1 = prev1;
        const std::int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos,
                   const PleStoreOptions& options) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // Locate and validate every ngram_embedding.shard_0..127 tensor.
    std::vector<SafetensorsRef> refs(kNgramShards);
    for (int s = 0; s < kNgramShards; ++s) {
        const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                 std::to_string(s) + ".weight";
        const auto ref = model.at(name);
        if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
            ref->shape[1] != kNgramRowBytes) {
            throw std::runtime_error("PleStore: unexpected shard tensor " + name);
        }
        const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
        if (s == 0) {
            params_.shard_rows = rows;
        } else if (rows != params_.shard_rows) {
            throw std::runtime_error("PleStore: unequal shard row count in " + name);
        }
        refs[std::size_t(s)] = ref;
    }
    params_.total_rows = params_.shard_rows * kNgramShards;
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }

    const std::uint64_t shard_bytes = params_.shard_rows * kNgramRowBytes;
    shard_base_.resize(kNgramShards, nullptr);
    residency_ = options.residency;

    try {
        if (residency_ == PleResidency::Anon) {
            // One anonymous region holding shard s at s * shard_bytes, whatever file (and file
            // offset) the shard lives in. Never registered with the GPU: only the CPU gathers.
            const std::uint64_t table = shard_bytes * kNgramShards;
            anon_len_ = round_up_huge(static_cast<std::size_t>(table));
            anon_     = map_anon_aligned(anon_len_);
            if (::madvise(anon_, anon_len_, MADV_HUGEPAGE) != 0) {
                spdlog::warn("PleStore: madvise(MADV_HUGEPAGE) failed: {}", std::strerror(errno));
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < kNgramShards; ++s) {
                const auto& ref   = refs[std::size_t(s)];
                std::uint8_t* dst = anon_ + std::uint64_t(s) * shard_bytes;
                detail::pread_fill(ref.file->fd(), ref->offset, ref->bytes, dst,
                                   options.fill_chunk_bytes, options.pread_fn,
                                   ref.file->path().c_str());
                shard_base_[std::size_t(s)] = dst;
            }
            fill_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (options.try_mlock) {
                if (::mlock2(anon_, anon_len_, MLOCK_ONFAULT) == 0) {
                    anon_locked_ = true;
                } else {
                    spdlog::warn("PleStore: mlock2(MLOCK_ONFAULT) of {:.2f} GiB failed ({}); "
                                 "continuing unlocked (raise RLIMIT_MEMLOCK, or rely on "
                                 "MemorySwapMax=0 to keep the table out of swap)",
                                 double(anon_len_) / double(1ull << 30), std::strerror(errno));
                }
            }
            const auto cov = detail::smaps_coverage(anon_, anon_len_);
            const double huge_pct = cov.ok && anon_len_ ? 100.0 * double(cov.anon_huge) / double(anon_len_) : 0.0;
            spdlog::info("PleStore: anon residency {:.2f} GiB ({:.2f} GiB mapped) filled in {:.1f} s "
                         "({:.0f} MiB/s); AnonHugePages {:.2f} GiB ({:.1f}% of the mapping), Rss {:.2f} GiB, mlocked {}",
                         double(table) / double(1ull << 30), double(anon_len_) / double(1ull << 30),
                         fill_seconds_,
                         fill_seconds_ > 0 ? double(table) / double(1 << 20) / fill_seconds_ : 0.0,
                         double(cov.anon_huge) / double(1ull << 30), huge_pct,
                         double(cov.rss) / double(1ull << 30), anon_locked_ ? "yes" : "no");
            if (!cov.ok) {
                spdlog::warn("PleStore: could not read /proc/self/smaps for THP coverage");
            } else if (huge_pct < 90.0) {
                spdlog::warn("PleStore: only {:.1f}% of the anon PLE table is backed by transparent "
                             "huge pages (< 90%); check /sys/kernel/mm/transparent_hugepage and "
                             "memory fragmentation",
                             huge_pct);
            }
        } else {
            // mmap every unique safetensors shard file that holds ngram_embedding.shard_0..127.
            std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
            for (int s = 0; s < kNgramShards; ++s) {
                const auto& ref = refs[std::size_t(s)];
                auto it = file_map.find(ref.file);
                if (it == file_map.end()) {
                    const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                    void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                    if (addr == MAP_FAILED) {
                        throw std::runtime_error("PleStore: mmap failed for " +
                                                 ref.file->path().string());
                    }
                    ::madvise(addr, len, MADV_RANDOM);
                    mappings_.push_back(MappedFile{addr, len});
                    it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
                }
                shard_base_[std::size_t(s)] = it->second + ref->offset;
            }
        }
    } catch (...) {
        release();
        throw;
    }
}

void PleStore::release() noexcept {
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
    mappings_.clear();
    if (anon_) {
        if (anon_locked_) ::munlock(anon_, anon_len_);
        ::munmap(anon_, anon_len_);
    }
    anon_        = nullptr;
    anon_len_    = 0;
    anon_locked_ = false;
    std::fill(shard_base_.begin(), shard_base_.end(), nullptr);
}

PleStore::~PleStore() { release(); }

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            std::memcpy(staging + i * kNgramRowBytes,
                        shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes,
                        kNgramRowBytes);
        }
    }
    lookups_ += n;
}

}  // namespace qwengine::io
