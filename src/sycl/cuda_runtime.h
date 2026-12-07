#pragma once

// SYCL / Level Zero runtime layer exposing the narrow CUDA Runtime API surface
// consumed by qwengine's shared host/model/engine/serve layers.

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

struct alignas(8) int2 {
    int x;
    int y;
};

struct alignas(16) int4 {
    int x;
    int y;
    int z;
    int w;
};

struct alignas(8) float2 {
    float x;
    float y;
};

struct alignas(16) float4 {
    float x;
    float y;
    float z;
    float w;
};

struct alignas(8) uint2 {
    unsigned int x;
    unsigned int y;
};

struct alignas(16) uint4 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    unsigned int w;
};

inline int4 make_int4(int x, int y, int z, int w) noexcept { return int4{x, y, z, w}; }
inline float2 make_float2(float x, float y) noexcept { return float2{x, y}; }
inline float4 make_float4(float x, float y, float z, float w) noexcept { return float4{x, y, z, w}; }
inline uint2 make_uint2(unsigned int x, unsigned int y) noexcept { return uint2{x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) noexcept {
    return uint4{x, y, z, w};
}

struct QwSyclStream;
struct QwSyclEvent;
struct QwSyclGraph;
struct QwSyclGraphExec;

using cudaStream_t    = QwSyclStream*;
using cudaEvent_t     = QwSyclEvent*;
using cudaGraph_t     = QwSyclGraph*;
using cudaGraphExec_t = QwSyclGraphExec*;
using cudaGraphNode_t = void*;

enum cudaError_t : int {
    cudaSuccess                        = 0,
    cudaErrorInvalidValue              = 1,
    cudaErrorMemoryAllocation          = 2,
    cudaErrorInvalidDevice             = 10,
    cudaErrorNotSupported              = 801,
    cudaErrorNotReady                  = 600,
    cudaErrorSetOnActiveProcess        = 36,
    cudaErrorPeerAccessAlreadyEnabled  = 704,
    cudaErrorUnknown                   = 999,
};

enum cudaMemcpyKind : int {
    cudaMemcpyHostToHost     = 0,
    cudaMemcpyHostToDevice   = 1,
    cudaMemcpyDeviceToHost   = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault        = 4,
};

enum cudaStreamCaptureMode : int {
    cudaStreamCaptureModeGlobal      = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed     = 2,
};

enum cudaGraphNodeType : int {
    cudaGraphNodeTypeKernel = 0,
    cudaGraphNodeTypeEmpty  = 9,
};

enum cudaGraphExecUpdateResult : int {
    cudaGraphExecUpdateSuccess                 = 0,
    cudaGraphExecUpdateError                   = 1,
    cudaGraphExecUpdateErrorTopologyChanged    = 2,
};

struct cudaGraphExecUpdateResultInfo {
    cudaGraphExecUpdateResult result = cudaGraphExecUpdateSuccess;
    cudaGraphNode_t errorNode        = nullptr;
    cudaGraphNode_t errorFromNode    = nullptr;
};

struct cudaKernelNodeParams {
    void* func = nullptr;
};

struct cudaDeviceProp {
    char name[256]{};
    std::size_t totalGlobalMem     = 0;
    std::size_t sharedMemPerBlock  = 65536;
    int multiProcessorCount        = 0;
    int major                      = 8;
    int minor                      = 0;
    int maxThreadsPerBlock         = 1024;
    int warpSize                   = 16;
    std::size_t l2CacheSize        = 0;
};

static constexpr unsigned int cudaStreamDefault          = 0x00u;
static constexpr unsigned int cudaStreamNonBlocking      = 0x01u;
static constexpr unsigned int cudaEventDefault           = 0x00u;
static constexpr unsigned int cudaEventDisableTiming     = 0x02u;
static constexpr unsigned int cudaHostAllocDefault       = 0x00u;
static constexpr unsigned int cudaHostAllocPortable      = 0x01u;
static constexpr unsigned int cudaHostAllocMapped        = 0x02u;
static constexpr unsigned int cudaHostRegisterPortable   = 0x01u;
static constexpr unsigned int cudaHostRegisterMapped     = 0x02u;
static constexpr unsigned int cudaDeviceScheduleSpin     = 0x01u;
static constexpr unsigned int cudaDeviceMapHost          = 0x08u;

const char* cudaGetErrorName(cudaError_t err);
const char* cudaGetErrorString(cudaError_t err);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();

cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDeviceFlags(unsigned int flags);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device);
cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice);
cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags);

cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes);
cudaError_t cudaMalloc(void** devPtr, std::size_t size);
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, std::size_t size) {
    return cudaMalloc(reinterpret_cast<void**>(devPtr), size);
}
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMallocHost(void** ptr, std::size_t size);
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, std::size_t size) {
    return cudaMallocHost(reinterpret_cast<void**>(ptr), size);
}
cudaError_t cudaHostAlloc(void** pHost, std::size_t size, unsigned int flags);
template <typename T>
inline cudaError_t cudaHostAlloc(T** pHost, std::size_t size, unsigned int flags) {
    return cudaHostAlloc(reinterpret_cast<void**>(pHost), size, flags);
}
cudaError_t cudaFreeHost(void* ptr);
cudaError_t cudaHostRegister(void* ptr, std::size_t size, unsigned int flags);
cudaError_t cudaHostUnregister(void* ptr);
cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags);
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags) {
    return cudaHostGetDevicePointer(reinterpret_cast<void**>(pDevice), pHost, flags);
}

cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream = nullptr);
cudaError_t cudaMemset(void* devPtr, int value, std::size_t count);
cudaError_t cudaMemsetAsync(void* devPtr, int value, std::size_t count,
                            cudaStream_t stream = nullptr);

cudaError_t cudaStreamCreate(cudaStream_t* pStream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0);

cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end);

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode);
cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph);
cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                 cudaGraphNode_t* pErrorNode = nullptr,
                                 char* pLogBuffer = nullptr, std::size_t bufferSize = 0);
cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream);
cudaError_t cudaGraphDestroy(cudaGraph_t graph);
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec);

// Internal SYCL runtime helpers for native SYCL/ESIMD kernels.
namespace qwengine::sycl_rt {

int device_count();
int current_device();
const sycl::device& device(int index);
const sycl::context& context();
sycl::queue& queue(cudaStream_t stream);
sycl::queue& default_queue(int device_index = -1);
int stream_device(cudaStream_t stream);
bool can_access_peer(int dev0, int dev1, bool* atomics_supported = nullptr);
bool enable_peer_access(int dev0, int dev1);
bool is_pvc(int device_index = -1);
bool sycl_graph_enabled();

} // namespace qwengine::sycl_rt
