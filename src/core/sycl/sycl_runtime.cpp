#include "cuda_runtime.h"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct QwSyclStream {
    int device_index = 0;
    sycl::queue q;
    QwSyclStream(int dev, sycl::queue queue_in) : device_index(dev), q(std::move(queue_in)) {}
};

struct QwSyclEvent {
    bool recorded     = false;
    bool timing       = true;
    int device_index  = 0;
    sycl::event ev{};
    std::chrono::steady_clock::time_point host_ts{};
};

namespace {

using ze_driver_handle_t = void*;
using ze_result_t        = std::int32_t;
using PFN_zeDriverGetExtensionFunctionAddress =
    ze_result_t (*)(ze_driver_handle_t, const char*, void**);
using PFN_zexDriverImportExternalPointer =
    ze_result_t (*)(ze_driver_handle_t, void*, std::size_t);
using PFN_zexDriverReleaseImportedPointer =
    ze_result_t (*)(ze_driver_handle_t, void*);

struct RuntimeState {
    std::vector<sycl::device> devices;
    std::unique_ptr<sycl::context> ctx;
    std::vector<std::unique_ptr<sycl::queue>> default_queues;
    std::vector<bool> peer_enabled; // flat [n * n]
    std::mutex alloc_mu;
    std::unordered_map<void*, int> alloc_device; // -1 = host, >=0 = device idx

    // Optional Level Zero external host pointer import (for HostRegion mmap PLE)
    ze_driver_handle_t ze_driver                                 = nullptr;
    PFN_zexDriverImportExternalPointer p_import_ext_ptr          = nullptr;
    PFN_zexDriverReleaseImportedPointer p_release_ext_ptr        = nullptr;

    RuntimeState() {
        auto all_gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        for (const auto& d : all_gpus) {
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) {
                devices.push_back(d);
            }
        }
        if (devices.empty()) {
            // Fallback to any SYCL GPU if Level Zero is unavailable.
            devices = all_gpus;
        }
        if (!devices.empty()) {
            ctx = std::make_unique<sycl::context>(devices);
            default_queues.reserve(devices.size());
            for (const auto& d : devices) {
                default_queues.push_back(std::make_unique<sycl::queue>(
                    *ctx, d, sycl::property::queue::in_order{}));
            }
            peer_enabled.assign(devices.size() * devices.size(), false);
            init_ze_external_ptr_import();
        }
    }

    void init_ze_external_ptr_import() noexcept {
        if (devices.empty() ||
            devices[0].get_backend() != sycl::backend::ext_oneapi_level_zero) {
            return;
        }
        try {
            auto plat = devices[0].get_platform();
            ze_driver = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(plat);
            void* handle = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
            if (!handle) { handle = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL); }
            if (!handle || !ze_driver) { return; }
            auto get_ext = reinterpret_cast<PFN_zeDriverGetExtensionFunctionAddress>(
                dlsym(handle, "zeDriverGetExtensionFunctionAddress"));
            if (!get_ext) { return; }
            void* fn_imp = nullptr;
            void* fn_rel = nullptr;
            if (get_ext(ze_driver, "zexDriverImportExternalPointer", &fn_imp) == 0 &&
                get_ext(ze_driver, "zexDriverReleaseImportedPointer", &fn_rel) == 0) {
                p_import_ext_ptr  = reinterpret_cast<PFN_zexDriverImportExternalPointer>(fn_imp);
                p_release_ext_ptr = reinterpret_cast<PFN_zexDriverReleaseImportedPointer>(fn_rel);
            }
        } catch (...) {
            ze_driver         = nullptr;
            p_import_ext_ptr  = nullptr;
            p_release_ext_ptr = nullptr;
        }
    }
};

RuntimeState& state() {
    static RuntimeState s;
    return s;
}

thread_local int tl_device          = 0;
thread_local cudaError_t tl_last_err = cudaSuccess;

cudaError_t set_err(cudaError_t err) noexcept {
    tl_last_err = err;
    return err;
}

sycl::queue& resolve_queue(cudaStream_t stream) {
    if (stream != nullptr) { return stream->q; }
    auto& st = state();
    int dev  = tl_device;
    if (dev < 0 || dev >= static_cast<int>(st.default_queues.size())) { dev = 0; }
    return *st.default_queues[static_cast<std::size_t>(dev)];
}

} // namespace

namespace qwengine::sycl_rt {

int device_count() { return static_cast<int>(state().devices.size()); }

int current_device() { return tl_device; }

const sycl::device& device(int index) {
    auto& st = state();
    if (index < 0 || index >= static_cast<int>(st.devices.size())) {
        throw std::out_of_range("invalid SYCL device index");
    }
    return st.devices[static_cast<std::size_t>(index)];
}

const sycl::context& context() {
    auto& st = state();
    if (!st.ctx) { throw std::runtime_error("no SYCL GPU context available"); }
    return *st.ctx;
}

sycl::queue& queue(cudaStream_t stream) { return resolve_queue(stream); }

sycl::queue& default_queue(int device_index) {
    auto& st = state();
    if (device_index < 0) { device_index = tl_device; }
    if (device_index < 0 || device_index >= static_cast<int>(st.default_queues.size())) {
        throw std::out_of_range("invalid SYCL device index");
    }
    return *st.default_queues[static_cast<std::size_t>(device_index)];
}

int stream_device(cudaStream_t stream) {
    return stream != nullptr ? stream->device_index : tl_device;
}

bool can_access_peer(int dev0, int dev1, bool* atomics_supported) {
    auto& st = state();
    const int n = static_cast<int>(st.devices.size());
    if (dev0 < 0 || dev0 >= n || dev1 < 0 || dev1 >= n || dev0 == dev1) {
        if (atomics_supported) { *atomics_supported = false; }
        return false;
    }
    auto& d0       = st.devices[static_cast<std::size_t>(dev0)];
    auto& d1       = st.devices[static_cast<std::size_t>(dev1)];
    const bool acc = d0.ext_oneapi_can_access_peer(d1, sycl::ext::oneapi::peer_access::access_supported);
    if (atomics_supported) {
        *atomics_supported =
            acc && d0.ext_oneapi_can_access_peer(d1, sycl::ext::oneapi::peer_access::atomics_supported);
    }
    return acc;
}

bool enable_peer_access(int dev0, int dev1) {
    auto& st = state();
    const int n = static_cast<int>(st.devices.size());
    if (dev0 < 0 || dev0 >= n || dev1 < 0 || dev1 >= n || dev0 == dev1) { return false; }
    const std::size_t idx = static_cast<std::size_t>(dev0) * static_cast<std::size_t>(n) +
                            static_cast<std::size_t>(dev1);
    if (st.peer_enabled[idx]) { return true; }
    if (!can_access_peer(dev0, dev1)) { return false; }
    try {
        st.devices[static_cast<std::size_t>(dev0)].ext_oneapi_enable_peer_access(
            st.devices[static_cast<std::size_t>(dev1)]);
        st.peer_enabled[idx] = true;
        return true;
    } catch (...) {
        return false;
    }
}

bool is_pvc(int device_index) {
    auto& st = state();
    if (device_index < 0) { device_index = tl_device; }
    if (device_index < 0 || device_index >= static_cast<int>(st.devices.size())) { return false; }
    auto& d = st.devices[static_cast<std::size_t>(device_index)];
    try {
        return d.ext_oneapi_architecture_is(sycl::ext::oneapi::experimental::architecture::intel_gpu_pvc);
    } catch (...) {
        const std::string name = d.get_info<sycl::info::device::name>();
        return name.find("Max") != std::string::npos || name.find("Ponte Vecchio") != std::string::npos;
    }
}

bool sycl_graph_enabled() {
    const char* env = std::getenv("QW_SYCL_GRAPH");
#if defined(QWENGINE_TARGET_BMG)
    // On Arc Pro B70 (Level Zero V2), SYCL command graphs are validated and default ON
    // unless explicitly disabled via QW_SYCL_GRAPH=0.
    if (env == nullptr || env[0] == '\0') { return true; }
    return std::strcmp(env, "0") != 0;
#else
    return env != nullptr && std::strcmp(env, "1") == 0;
#endif
}

} // namespace qwengine::sycl_rt

const char* cudaGetErrorName(cudaError_t err) {
    switch (err) {
    case cudaSuccess: return "cudaSuccess";
    case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
    case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
    case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
    case cudaErrorNotSupported: return "cudaErrorNotSupported";
    case cudaErrorNotReady: return "cudaErrorNotReady";
    case cudaErrorSetOnActiveProcess: return "cudaErrorSetOnActiveProcess";
    default: return "cudaErrorUnknown";
    }
}

const char* cudaGetErrorString(cudaError_t err) { return cudaGetErrorName(err); }

cudaError_t cudaGetLastError() {
    const cudaError_t e = tl_last_err;
    tl_last_err         = cudaSuccess;
    return e;
}

cudaError_t cudaPeekAtLastError() { return tl_last_err; }

cudaError_t cudaGetDeviceCount(int* count) {
    if (!count) { return set_err(cudaErrorInvalidValue); }
    *count = static_cast<int>(state().devices.size());
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    auto& st = state();
    if (device < 0 || device >= static_cast<int>(st.devices.size())) {
        return set_err(cudaErrorInvalidDevice);
    }
    tl_device = device;
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int* device) {
    if (!device) { return set_err(cudaErrorInvalidValue); }
    *device = tl_device;
    return cudaSuccess;
}

cudaError_t cudaSetDeviceFlags(unsigned int) { return cudaSuccess; }

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    if (!prop) { return set_err(cudaErrorInvalidValue); }
    auto& st = state();
    if (device < 0 || device >= static_cast<int>(st.devices.size())) {
        return set_err(cudaErrorInvalidDevice);
    }
    const auto& d = st.devices[static_cast<std::size_t>(device)];
    *prop         = cudaDeviceProp{};
    const std::string name = d.get_info<sycl::info::device::name>();
    std::snprintf(prop->name, sizeof(prop->name), "%s", name.c_str());
    prop->totalGlobalMem      = d.get_info<sycl::info::device::global_mem_size>();
    prop->sharedMemPerBlock   = d.get_info<sycl::info::device::local_mem_size>();
    prop->multiProcessorCount = static_cast<int>(d.get_info<sycl::info::device::max_compute_units>());
    prop->maxThreadsPerBlock  = static_cast<int>(d.get_info<sycl::info::device::max_work_group_size>());
    prop->warpSize            = 16;
    prop->major               = 8;
    prop->minor               = 0;
    try {
        prop->l2CacheSize = d.get_info<sycl::info::device::global_mem_cache_size>();
    } catch (...) {
        prop->l2CacheSize = 0;
    }
    return cudaSuccess;
}

cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) { *leastPriority = 0; }
    if (greatestPriority) { *greatestPriority = 0; }
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
    try {
        resolve_queue(nullptr).wait_and_throw();
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    if (!canAccessPeer) { return set_err(cudaErrorInvalidValue); }
    *canAccessPeer = qwengine::sycl_rt::can_access_peer(device, peerDevice) ? 1 : 0;
    return cudaSuccess;
}

cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int) {
    return qwengine::sycl_rt::enable_peer_access(tl_device, peerDevice)
               ? cudaSuccess
               : set_err(cudaErrorNotSupported);
}

cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
    auto& st = state();
    if (tl_device < 0 || tl_device >= static_cast<int>(st.devices.size())) {
        return set_err(cudaErrorInvalidDevice);
    }
    const auto& d      = st.devices[static_cast<std::size_t>(tl_device)];
    const std::size_t tot = d.get_info<sycl::info::device::global_mem_size>();
    std::size_t avail     = tot;
    try {
        if (d.has(sycl::aspect::ext_intel_free_memory)) {
            avail = d.get_info<sycl::ext::intel::info::device::free_memory>();
        }
    } catch (...) {
        avail = tot;
    }
    if (total_bytes) { *total_bytes = tot; }
    if (free_bytes) { *free_bytes = avail; }
    return cudaSuccess;
}

cudaError_t cudaMalloc(void** devPtr, std::size_t size) {
    if (!devPtr) { return set_err(cudaErrorInvalidValue); }
    *devPtr = nullptr;
    if (size == 0) { return cudaSuccess; }
    auto& st = state();
    if (tl_device < 0 || tl_device >= static_cast<int>(st.devices.size())) {
        return set_err(cudaErrorInvalidDevice);
    }
    try {
        void* p = sycl::malloc_device(size, st.devices[static_cast<std::size_t>(tl_device)], *st.ctx);
        if (!p) { return set_err(cudaErrorMemoryAllocation); }
        {
            std::lock_guard<std::mutex> lk(st.alloc_mu);
            st.alloc_device[p] = tl_device;
        }
        *devPtr = p;
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorMemoryAllocation);
    }
}

cudaError_t cudaFree(void* devPtr) {
    if (!devPtr) { return cudaSuccess; }
    auto& st = state();
    try {
        {
            std::lock_guard<std::mutex> lk(st.alloc_mu);
            st.alloc_device.erase(devPtr);
        }
        sycl::free(devPtr, *st.ctx);
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaMallocHost(void** ptr, std::size_t size) {
    return cudaHostAlloc(ptr, size, cudaHostAllocDefault);
}

cudaError_t cudaHostAlloc(void** pHost, std::size_t size, unsigned int) {
    if (!pHost) { return set_err(cudaErrorInvalidValue); }
    *pHost = nullptr;
    if (size == 0) { return cudaSuccess; }
    auto& st = state();
    if (!st.ctx) { return set_err(cudaErrorInvalidDevice); }
    try {
        void* p = sycl::malloc_host(size, *st.ctx);
        if (!p) { return set_err(cudaErrorMemoryAllocation); }
        {
            std::lock_guard<std::mutex> lk(st.alloc_mu);
            st.alloc_device[p] = -1;
        }
        *pHost = p;
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorMemoryAllocation);
    }
}

cudaError_t cudaFreeHost(void* ptr) { return cudaFree(ptr); }

cudaError_t cudaHostRegister(void* ptr, std::size_t size, unsigned int) {
    if (!ptr || size == 0) { return set_err(cudaErrorInvalidValue); }
    auto& st = state();
    if (!st.p_import_ext_ptr || !st.ze_driver) { return set_err(cudaErrorNotSupported); }
    const ze_result_t res = st.p_import_ext_ptr(st.ze_driver, ptr, size);
    return res == 0 ? cudaSuccess : set_err(cudaErrorMemoryAllocation);
}

cudaError_t cudaHostUnregister(void* ptr) {
    if (!ptr) { return cudaSuccess; }
    auto& st = state();
    if (!st.p_release_ext_ptr || !st.ze_driver) { return cudaSuccess; }
    const ze_result_t res = st.p_release_ext_ptr(st.ze_driver, ptr);
    return res == 0 ? cudaSuccess : set_err(cudaErrorInvalidValue);
}

cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int) {
    if (!pDevice || !pHost) { return set_err(cudaErrorInvalidValue); }
    // Unified virtual addressing on Level Zero USM / imported host pointers.
    *pDevice = pHost;
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind) {
    if (count == 0) { return cudaSuccess; }
    if (!dst || !src) { return set_err(cudaErrorInvalidValue); }
    if (kind == cudaMemcpyHostToHost) {
        std::memcpy(dst, src, count);
        return cudaSuccess;
    }
    try {
        auto& q = resolve_queue(nullptr);
        q.memcpy(dst, src, count).wait_and_throw();
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream) {
    if (count == 0) { return cudaSuccess; }
    if (!dst || !src) { return set_err(cudaErrorInvalidValue); }
    if (kind == cudaMemcpyHostToHost) {
        std::memcpy(dst, src, count);
        return cudaSuccess;
    }
    try {
        auto& q = resolve_queue(stream);
        q.memcpy(dst, src, count);
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaMemset(void* devPtr, int value, std::size_t count) {
    if (count == 0) { return cudaSuccess; }
    if (!devPtr) { return set_err(cudaErrorInvalidValue); }
    try {
        auto& q = resolve_queue(nullptr);
        q.memset(devPtr, value, count).wait_and_throw();
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaMemsetAsync(void* devPtr, int value, std::size_t count, cudaStream_t stream) {
    if (count == 0) { return cudaSuccess; }
    if (!devPtr) { return set_err(cudaErrorInvalidValue); }
    try {
        auto& q = resolve_queue(stream);
        q.memset(devPtr, value, count);
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
    return cudaStreamCreateWithFlags(pStream, cudaStreamDefault);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
    return cudaStreamCreateWithPriority(pStream, flags, 0);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int, int) {
    if (!pStream) { return set_err(cudaErrorInvalidValue); }
    auto& st = state();
    if (tl_device < 0 || tl_device >= static_cast<int>(st.devices.size())) {
        return set_err(cudaErrorInvalidDevice);
    }
    try {
        sycl::queue q(*st.ctx, st.devices[static_cast<std::size_t>(tl_device)],
                      sycl::property::queue::in_order{});
        *pStream = new QwSyclStream(tl_device, std::move(q));
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    if (!stream) { return cudaSuccess; }
    try {
        stream->q.wait();
    } catch (...) {}
    delete stream;
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    try {
        resolve_queue(stream).wait_and_throw();
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int) {
    if (!event) { return set_err(cudaErrorInvalidValue); }
    if (!event->recorded) { return cudaSuccess; }
    try {
        auto& q = resolve_queue(stream);
        q.ext_oneapi_submit_barrier({event->ev});
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    if (!event) { return set_err(cudaErrorInvalidValue); }
    auto* e   = new QwSyclEvent();
    e->timing = (flags & cudaEventDisableTiming) == 0;
    *event    = e;
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    delete event;
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (!event) { return set_err(cudaErrorInvalidValue); }
    try {
        auto& q             = resolve_queue(stream);
        event->device_index = qwengine::sycl_rt::stream_device(stream);
        event->ev           = q.ext_oneapi_submit_barrier();
        event->recorded     = true;
        if (event->timing) { event->host_ts = std::chrono::steady_clock::now(); }
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    if (!event) { return set_err(cudaErrorInvalidValue); }
    if (!event->recorded) { return cudaSuccess; }
    try {
        const auto status = event->ev.get_info<sycl::info::event::command_execution_status>();
        return status == sycl::info::event_command_status::complete ? cudaSuccess
                                                                    : cudaErrorNotReady;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    if (!event) { return set_err(cudaErrorInvalidValue); }
    if (!event->recorded) { return cudaSuccess; }
    try {
        event->ev.wait_and_throw();
        if (event->timing) { event->host_ts = std::chrono::steady_clock::now(); }
        return cudaSuccess;
    } catch (...) {
        return set_err(cudaErrorUnknown);
    }
}

cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    if (!ms || !start || !end) { return set_err(cudaErrorInvalidValue); }
    const double dt = std::chrono::duration<double, std::milli>(end->host_ts - start->host_ts).count();
    *ms             = static_cast<float>(dt < 0.0 ? 0.0 : dt);
    return cudaSuccess;
}
