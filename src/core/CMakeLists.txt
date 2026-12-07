if(QWENGINE_BACKEND STREQUAL "SYCL")
  set(QWENGINE_CORE_SOURCES
    arena.cu
    device.cu
    dtype.cpp
    host_memory.cpp
    safetensors.cpp
    tensor.cpp
    sycl/decode_graph_sycl.cpp
    sycl/sycl_runtime.cpp
  )
  set_source_files_properties(arena.cu device.cu PROPERTIES LANGUAGE CXX)
else()
  set(QWENGINE_CORE_SOURCES
    arena.cu
    decode_graph.cpp
    device.cu
    dtype.cpp
    host_memory.cpp
    safetensors.cpp
    tensor.cpp
  )
endif()

add_library(qwengine_core STATIC ${QWENGINE_CORE_SOURCES})
qwengine_cuda_target(qwengine_core)
qwengine_internal_includes(qwengine_core)
target_include_directories(qwengine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(qwengine_core PUBLIC CUDA::cudart Threads::Threads qwengine::json spdlog::spdlog)
