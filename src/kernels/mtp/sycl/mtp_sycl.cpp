// SYCL implementation of MTP glue kernels: whole-row RMSNorm to BF16 and stream merge h + e.

#include "kernels/mtp/mtp.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/common/math.h"
#include "kernels/common/sycl_codecs.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using namespace sycl_util;

inline constexpr int kNormThreads = 256;
inline constexpr int kNormSubGroups = kNormThreads / 16;  // 16
inline constexpr int kMergeThreads = 256;
inline constexpr int kMergeChunks = dims::kStreamHidden / 8;  // 1024

inline void load8(const __nv_bfloat16* p, float (&out)[8]) {
    alignas(16) __nv_bfloat16 vals[8];
    *reinterpret_cast<sycl::uint4*>(vals) = *reinterpret_cast<const sycl::uint4*>(p);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = static_cast<float>(vals[i]);
}

inline void load8(const float* p, float (&out)[8]) {
    const auto a = *reinterpret_cast<const sycl::float4*>(p);
    const auto b = *reinterpret_cast<const sycl::float4*>(p + 4);
    out[0] = a.x();
    out[1] = a.y();
    out[2] = a.z();
    out[3] = a.w();
    out[4] = b.x();
    out[5] = b.y();
    out[6] = b.z();
    out[7] = b.w();
}

template <class In>
void rmsnorm_launch(const In* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                    __nv_bfloat16* out, cudaStream_t stream) {
    if (T == 0) return;
    if (n_cols <= 0 || n_cols % 8 != 0) {
        throw std::invalid_argument("rmsnorm_bf16: n_cols must be a positive multiple of 8");
    }
    if (reinterpret_cast<std::uintptr_t>(x) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(out) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(mult) % 16 != 0) {
        throw std::invalid_argument("rmsnorm_bf16: x, mult and out must be 16-byte aligned");
    }
    auto& q = sycl_rt::queue(stream);
    const int chunks = n_cols / 8;
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> red(kNormSubGroups, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<std::size_t>(T) * kNormThreads, kNormThreads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int row_id = static_cast<int>(item.get_group_linear_id());
                const int tid = static_cast<int>(item.get_local_linear_id());
                auto sg = item.get_sub_group();
                const In* row = x + static_cast<std::int64_t>(row_id) * n_cols;
                __nv_bfloat16* orow = out + static_cast<std::int64_t>(row_id) * n_cols;

                float sum = 0.0f;
                for (int c = tid; c < chunks; c += kNormThreads) {
                    float v[8];
                    load8(row + c * 8, v);
#pragma unroll
                    for (int e = 0; e < 8; ++e) sum = sycl::fma(v[e], v[e], sum);
                }
                sum = sg16_sum(sg, sum);
                if (sg.get_local_linear_id() == 0) {
                    red[sg.get_group_linear_id()] = sum;
                }
                sycl::group_barrier(item.get_group());
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kNormSubGroups; ++w) total += red[w];
                const float r = 1.0f / sycl::sqrt(total / static_cast<float>(n_cols) + dims::kRmsEps);

                for (int c = tid; c < chunks; c += kNormThreads) {
                    float v[8];
                    load8(row + c * 8, v);
                    const auto m0 = *reinterpret_cast<const sycl::float4*>(mult + c * 8);
                    const auto m1 = *reinterpret_cast<const sycl::float4*>(mult + c * 8 + 4);
                    const float m[8] = {m0.x(), m0.y(), m0.z(), m0.w(),
                                        m1.x(), m1.y(), m1.z(), m1.w()};
                    alignas(16) __nv_bfloat16 o[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) o[e] = __float2bfloat16_rn(v[e] * r * m[e]);
                    *reinterpret_cast<sycl::uint4*>(orow + c * 8) =
                        *reinterpret_cast<const sycl::uint4*>(o);
                }
            });
    });
}

}  // namespace

void rmsnorm_bf16(const __nv_bfloat16* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  __nv_bfloat16* out, cudaStream_t stream) {
    rmsnorm_launch(x, T, n_cols, mult, out, stream);
}

void rmsnorm_bf16(const float* x, std::int32_t T, std::int32_t n_cols, const float* mult,
                  __nv_bfloat16* out, cudaStream_t stream) {
    rmsnorm_launch(x, T, n_cols, mult, out, stream);
}

void mtp_merge_streams(const __nv_bfloat16* h, const __nv_bfloat16* e, std::int32_t T,
                       float* X_mtp, cudaStream_t stream) {
    if (T == 0) return;
    auto& q = sycl_rt::queue(stream);
    const std::int64_t items = static_cast<std::int64_t>(T) * kMergeChunks;
    const std::size_t groups = static_cast<std::size_t>(div_up<std::int64_t>(items, kMergeThreads));
    q.parallel_for(
        sycl::nd_range<1>(groups * kMergeThreads, kMergeThreads),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const std::int64_t idx = static_cast<std::int64_t>(item.get_global_linear_id());
            if (idx >= items) return;
            const std::int64_t t = idx / kMergeChunks;
            const int ch0 = static_cast<int>(idx - t * kMergeChunks) * 8;
            const int d0 = ch0 % dims::kHidden;
            float hv[8], ev[8];
            load8(h + t * dims::kStreamHidden + ch0, hv);
            load8(e + t * dims::kHidden + d0, ev);
            float o[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[i] = static_cast<float>(__float2bfloat16_rn(hv[i] + ev[i]));
            }
            auto* dst = reinterpret_cast<sycl::float4*>(X_mtp + t * dims::kStreamHidden + ch0);
            dst[0] = sycl::float4(o[0], o[1], o[2], o[3]);
            dst[1] = sycl::float4(o[4], o[5], o[6], o[7]);
        });
}

}  // namespace qwengine::kernels
