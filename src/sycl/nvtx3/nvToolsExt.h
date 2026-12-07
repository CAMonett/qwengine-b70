#pragma once

#include <cstdint>

using nvtxDomainHandle_t = void*;
using nvtxStringHandle_t = void*;
using nvtxRangeId_t      = std::uint64_t;

static constexpr std::uint16_t NVTX_VERSION                    = 3;
static constexpr std::uint16_t NVTX_EVENT_ATTRIB_STRUCT_SIZE   = 48;
static constexpr std::uint32_t NVTX_COLOR_ARGB                 = 1;
static constexpr std::uint32_t NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 = 1;
static constexpr std::uint32_t NVTX_MESSAGE_TYPE_REGISTERED    = 3;

struct nvtxEventAttributes_t {
    std::uint16_t version     = 0;
    std::uint16_t size        = 0;
    std::uint32_t category    = 0;
    std::uint32_t colorType   = 0;
    std::uint32_t color       = 0;
    std::uint32_t payloadType = 0;
    union {
        std::uint64_t ullValue;
    } payload{};
    std::uint32_t messageType = 0;
    union {
        nvtxStringHandle_t registered;
    } message{};
};

inline nvtxDomainHandle_t nvtxDomainCreateA(const char*) noexcept { return nullptr; }
inline void nvtxDomainNameCategoryA(nvtxDomainHandle_t, std::uint32_t, const char*) noexcept {}
inline nvtxStringHandle_t nvtxDomainRegisterStringA(nvtxDomainHandle_t, const char*) noexcept {
    return nullptr;
}
inline int nvtxDomainRangePushEx(nvtxDomainHandle_t, const nvtxEventAttributes_t*) noexcept {
    return 0;
}
inline int nvtxDomainRangePop(nvtxDomainHandle_t) noexcept { return 0; }
inline nvtxRangeId_t nvtxDomainRangeStartEx(nvtxDomainHandle_t,
                                            const nvtxEventAttributes_t*) noexcept {
    return 0;
}
inline void nvtxDomainRangeEnd(nvtxDomainHandle_t, nvtxRangeId_t) noexcept {}
