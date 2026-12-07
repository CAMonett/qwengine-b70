#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/host_memory.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace qwengine;
    const int n = sycl_rt::device_count();
    std::printf("[test_sycl_core] Level Zero GPUs: %d\n", n);
    assert(n >= 1);

    DeviceContext ctx0(0);
    std::printf("  gpu0: %s | total_vram=%.2f GiB | CUs=%d\n", ctx0.props.name,
                double(ctx0.total_vram()) / double(1ull << 30), ctx0.multiprocessor_count());
    assert(ctx0.total_vram() > 0);

    // DeviceBuffer H2D / D2H round-trip
    constexpr std::size_t kCount = 4096;
    std::vector<std::uint32_t> src(kCount), dst(kCount, 0);
    for (std::size_t i = 0; i < kCount; ++i) { src[i] = static_cast<std::uint32_t>(i * 2654435761u); }
    DeviceBuffer buf(kCount * sizeof(std::uint32_t));
    buf.copy_from_host(src.data(), src.size() * sizeof(std::uint32_t));
    buf.copy_to_host(dst.data(), dst.size() * sizeof(std::uint32_t));
    assert(src == dst);

    // DeviceArena scoped sub-allocation
    DeviceArena arena(1024 * 1024);
    {
        auto sc = arena.scope();
        auto t  = arena.alloc(DType::BF16, {16, 64});
        assert(t.data != nullptr && arena.used() >= 2048);
    }
    assert(arena.used() == 0);

    // PinnedHostBuffer + async copy + completion event
    PinnedHostBuffer pin(kCount * sizeof(std::uint32_t));
    std::memcpy(pin.data(), src.data(), pin.size());
    DeviceBuffer buf2(pin.size());
    CUDA_CHECK(cudaMemcpyAsync(buf2.p, pin.data(), pin.size(), cudaMemcpyHostToDevice, ctx0.stream));
    CudaCompletionEvent ev(ctx0);
    ev.record(ctx0.stream);
    ev.synchronize();
    assert(ev.ready());
    std::fill(dst.begin(), dst.end(), 0);
    buf2.copy_to_host(dst.data(), pin.size());
    assert(src == dst);

    // HostRegion (2 MiB aligned mmap + zexDriverImportExternalPointer)
    HostRegion hr(4 * 1024 * 1024);
    const bool reg_ok = hr.register_with_cuda();
    std::printf("  HostRegion register_with_cuda=%d (%.3f ms)\n", reg_ok ? 1 : 0,
                hr.register_seconds() * 1000.0);

    // DecodeGraphDefinition / Executable (eager replay)
    DecodeGraphDefinition def;
    int calls = 0;
    def.capture(ctx0.stream, [&]() {
        ++calls;
        CUDA_CHECK(cudaMemsetAsync(buf2.p, 0x5A, 256, ctx0.stream));
    });
    DecodeGraphExecutable exec;
    exec.instantiate(def);
    exec.upload(ctx0.stream);
    exec.launch(ctx0.stream);
    ctx0.synchronize();
    assert(calls >= 1);

    if (n >= 2) {
        bool atomics = false;
        const bool p2p = sycl_rt::can_access_peer(0, 1, &atomics);
        std::printf("  P2P 0<->1: access=%d atomics=%d\n", p2p ? 1 : 0, atomics ? 1 : 0);
        if (p2p) {
            assert(sycl_rt::enable_peer_access(0, 1));
            assert(sycl_rt::enable_peer_access(1, 0));
        }
    }

    std::printf("[test_sycl_core] ALL CHECKS PASSED\n");
    return 0;
}
