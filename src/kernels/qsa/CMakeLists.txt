if(QWENGINE_BACKEND STREQUAL "SYCL")
  add_library(qwengine_kernels_qsa STATIC
    sycl/qsa_sycl.cpp
  )
else()
  add_library(qwengine_kernels_qsa STATIC
    attention.cu
    indexer.cu
    kv_append.cu
    qk_norm_rope.cu
  )
endif()
qwengine_cuda_target(qwengine_kernels_qsa)
qwengine_internal_includes(qwengine_kernels_qsa)
target_link_libraries(qwengine_kernels_qsa PUBLIC qwengine_core)
