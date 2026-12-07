if(QWENGINE_BACKEND STREQUAL "SYCL")
  add_library(qwengine_kernels_comm STATIC
    sycl/p2p_comm_sycl.cpp
  )
else()
  add_library(qwengine_kernels_comm STATIC
    p2p_comm.cu
  )
endif()
qwengine_cuda_target(qwengine_kernels_comm)
qwengine_internal_includes(qwengine_kernels_comm)
target_link_libraries(qwengine_kernels_comm PUBLIC qwengine_core)
