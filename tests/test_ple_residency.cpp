// Host-only test for PleStore residency modes (no GPU, no real checkpoint).
//
// Builds a small synthetic 3-file safetensors checkpoint holding the Qwen4 PLE tensors
// (128 shards x 97 rows x 128 B, ~1.6 MB, deliberately odd-sized and not page-aligned), then checks
// that gather_tokens returns byte-identical rows in mmap mode, anon mode, and anon mode filled
// through a pread hook that returns short reads and EINTR, and that they match the bytes read
// straight from the files. Also checks that a premature EOF throws.
#include "core/safetensors.h"
#include "io/ple_store.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace qwengine;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
constexpr std::uint64_t kRows = 97;  // odd: shard = 12,416 B, not a page multiple

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> data;
};

void write_safetensors(const fs::path& path, const std::vector<TensorSpec>& tensors) {
    nlohmann::json h = nlohmann::json::object();
    std::uint64_t off = 0;
    for (const auto& t : tensors) {
        h[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {off, off + t.data.size()}}};
        off += t.data.size();
    }
    std::string header = h.dump();
    header.append(3, ' ');  // odd header length: tensor offsets are not 8- or 4096-aligned
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t len = header.size();
    for (int i = 0; i < 8; ++i) out.put(char((len >> (8 * i)) & 0xff));
    out.write(header.data(), std::streamsize(header.size()));
    for (const auto& t : tensors) out.write(reinterpret_cast<const char*>(t.data.data()), std::streamsize(t.data.size()));
}

template <class T>
std::vector<std::uint8_t> bytes_of(const std::vector<T>& v) {
    std::vector<std::uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// Short reads (at most 4,099 bytes per call) and an EINTR every third call.
int g_calls = 0;
ssize_t flaky_pread(int fd, void* buf, std::size_t count, off_t offset) {
    if (++g_calls % 3 == 0) {
        errno = EINTR;
        return -1;
    }
    return ::pread(fd, buf, count < 4099 ? count : 4099, offset);
}

// Returns EOF after the first call.
int g_eof_calls = 0;
ssize_t eof_pread(int fd, void* buf, std::size_t count, off_t offset) {
    if (g_eof_calls++ > 0) return 0;
    return ::pread(fd, buf, count < 100 ? count : 100, offset);
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("qwengine_ple_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);

    std::mt19937_64 rng(1234);
    // Head sizes/offsets that fit in 128 * 97 = 12,416 rows.
    std::vector<std::int64_t> sizes(16), offsets(16);
    std::int64_t acc = 0;
    for (int h = 0; h < 16; ++h) {
        sizes[std::size_t(h)]   = 400 + 20 * h;
        offsets[std::size_t(h)] = acc;
        acc += sizes[std::size_t(h)];
    }
    CHECK(acc <= std::int64_t(128 * kRows));
    const std::vector<std::int64_t> mult = {1000003, 7919, 104729};
    const std::vector<float> scale = {0.03125f};

    std::vector<std::vector<std::uint8_t>> shard_data(128);
    for (auto& d : shard_data) {
        d.resize(kRows * 128);
        for (auto& b : d) b = std::uint8_t(rng());
    }
    auto shard_spec = [&](int s) {
        return TensorSpec{std::string(kPrefix) + "ngram_embedding.shard_" + std::to_string(s) + ".weight",
                          "F8_E4M3", {kRows, 128}, shard_data[std::size_t(s)]};
    };
    auto filler = [&](const std::string& n, std::size_t len) {
        std::vector<std::uint8_t> d(len);
        for (auto& b : d) b = std::uint8_t(rng());
        return TensorSpec{n, "U8", {len}, d};
    };

    // File A: filler + shards 0..40. File B: params + odd filler + shards 41..99 (written in reverse
    // order so file order differs from shard order). File C: shards 100..127 + trailing filler.
    std::vector<TensorSpec> a{filler("pad.a", 1237)}, b, c;
    for (int s = 0; s <= 40; ++s) a.push_back(shard_spec(s));
    b.push_back({std::string(kPrefix) + "layer_multipliers", "I64", {3}, bytes_of(mult)});
    b.push_back({std::string(kPrefix) + "ngram_heads_vocab_sizes", "I64", {16}, bytes_of(sizes)});
    b.push_back({std::string(kPrefix) + "ngram_heads_offsets", "I64", {16}, bytes_of(offsets)});
    b.push_back({std::string(kPrefix) + "ngram_embedding.weight_scale", "F32", {}, bytes_of(scale)});
    b.push_back(filler("pad.b", 4093));
    for (int s = 99; s >= 41; --s) b.push_back(shard_spec(s));
    for (int s = 100; s <= 127; ++s) c.push_back(shard_spec(s));
    c.push_back(filler("pad.c", 777));
    write_safetensors(dir / "a.safetensors", a);
    write_safetensors(dir / "b.safetensors", b);
    write_safetensors(dir / "c.safetensors", c);
    nlohmann::json idx;
    for (const auto* v : {&a, &b, &c}) {
        const char* f = v == &a ? "a.safetensors" : v == &b ? "b.safetensors" : "c.safetensors";
        for (const auto& t : *v) idx["weight_map"][t.name] = f;
    }
    std::ofstream(dir / "model.safetensors.index.json") << idx.dump();

    {
        SafetensorsModel model(dir);
        io::PleStore mm(model, 248044);
        io::PleStoreOptions ao;
        ao.residency = io::PleResidency::Anon;
        io::PleStore an(model, 248044, ao);
        io::PleStoreOptions fo = ao;
        fo.fill_chunk_bytes    = 5003;  // odd chunk size, not a divisor of the shard size
        fo.pread_fn            = &flaky_pread;
        fo.try_mlock           = false;
        io::PleStore fl(model, 248044, fo);

        CHECK(mm.residency() == io::PleResidency::Mmap && mm.anon_data() == nullptr);
        CHECK(an.residency() == io::PleResidency::Anon && an.anon_data() != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(an.anon_data()) % (2u << 20) == 0);
        CHECK(an.anon_bytes() % (2u << 20) == 0 && an.anon_bytes() >= an.table_bytes());
        CHECK(an.table_bytes() == 128 * kRows * 128);
        CHECK(g_calls > 100);
        CHECK(mm.weight_scale() == scale[0] && an.weight_scale() == scale[0]);

        for (int T : {1, 2, 16, 17, 333}) {
            std::vector<std::int32_t> toks(static_cast<std::size_t>(T));
            for (auto& t : toks) t = std::int32_t(rng() % 248320);
            const auto hist = io::NgramHistory{std::int32_t(rng() % 248320), 248044};
            std::vector<std::uint8_t> o1(std::size_t(T) * 2048), o2(o1.size(), 1), o3(o1.size(), 2), ref(o1.size());
            mm.gather_tokens(toks.data(), T, hist, o1.data());
            an.gather_tokens(toks.data(), T, hist, o2.data());
            fl.gather_tokens(toks.data(), T, hist, o3.data());
            std::vector<std::uint64_t> ids(std::size_t(T) * 16);
            io::ngram_row_ids(mm.params(), toks.data(), T, hist, ids.data());
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto s = ids[i] / kRows, r = ids[i] % kRows;
                std::memcpy(ref.data() + i * 128, shard_data[s].data() + r * 128, 128);
            }
            CHECK(o1 == ref);
            CHECK(o2 == ref);
            CHECK(o3 == ref);
            std::printf("  T=%-4d mmap/anon/anon-short-read gather byte-identical: %s\n", T,
                        (o1 == ref && o2 == ref && o3 == ref) ? "yes" : "NO");
        }
        // Every row of every shard, through the anon store (covers all per-shard offsets).
        for (int s = 0; s < 128; ++s) {
            // A token whose bigram head-0 row lands in shard s is not easy to construct, so
            // compare the anon region directly instead.
            CHECK(std::memcmp(an.anon_data() + std::uint64_t(s) * kRows * 128, shard_data[std::size_t(s)].data(),
                              kRows * 128) == 0);
            CHECK(std::memcmp(fl.anon_data() + std::uint64_t(s) * kRows * 128, shard_data[std::size_t(s)].data(),
                              kRows * 128) == 0);
        }
        const auto cov = io::detail::smaps_coverage(an.anon_data(), an.anon_bytes());
        CHECK(cov.ok && cov.size >= an.anon_bytes());
        std::printf("  anon smaps: size %llu KiB, rss %llu KiB, AnonHugePages %llu KiB, mlocked %s, fill %.4f s\n",
                    (unsigned long long)(cov.size >> 10), (unsigned long long)(cov.rss >> 10),
                    (unsigned long long)(cov.anon_huge >> 10), an.anon_mlocked() ? "yes" : "no", an.fill_seconds());
    }

    {
        // Premature EOF must throw, not return garbage.
        const int fd = ::open((dir / "c.safetensors").c_str(), O_RDONLY);
        std::vector<std::uint8_t> buf(10000);
        bool threw = false;
        try {
            io::detail::pread_fill(fd, 8, buf.size(), buf.data(), 4096, &eof_pread, "c");
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "unexpected end of file") != nullptr;
        }
        CHECK(threw);
        // Reading past the real end of the file must also throw.
        threw = false;
        const auto sz = fs::file_size(dir / "c.safetensors");
        try {
            io::detail::pread_fill(fd, sz - 10, 100, buf.data(), 4096, nullptr, "c");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        ::close(fd);
        CHECK(io::parse_ple_residency("anon") == io::PleResidency::Anon);
        CHECK(io::parse_ple_residency("mmap") == io::PleResidency::Mmap);
        CHECK(!io::parse_ple_residency("mlock").has_value());
    }

    fs::remove_all(dir);
    if (g_failures) {
        std::fprintf(stderr, "[test_ple_residency] %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[test_ple_residency] OK\n");
    return 0;
}
