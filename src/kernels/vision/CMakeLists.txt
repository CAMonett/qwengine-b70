if(QWENGINE_BACKEND STREQUAL "SYCL")
  add_library(qwengine_kernels_vision STATIC
    sycl/vision_sycl.cpp
  )
  qwengine_cuda_target(qwengine_kernels_vision)
  qwengine_internal_includes(qwengine_kernels_vision)
  target_link_libraries(qwengine_kernels_vision PUBLIC qwengine_core CUDA::cublasLt)
endif()
