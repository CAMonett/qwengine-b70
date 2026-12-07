# Modified for qwengine from fngine:cmake/Dependencies.cmake (derived from cinference). See NOTICE.
find_package(Threads REQUIRED)

if(QWENGINE_BACKEND STREQUAL "SYCL")
  set(MKL_ARCH intel64)
  set(MKL_INTERFACE lp64)
  set(MKL_THREADING tbb_thread)
  set(MKL_LINK dynamic)
  set(ENABLE_BLAS95 OFF)
  set(ENABLE_LAPACK95 OFF)
  find_package(MKL CONFIG REQUIRED HINTS
    /opt/intel/oneapi/mkl/latest/lib/cmake/mkl
    "$ENV{MKLROOT}/lib/cmake/mkl")

  set(_sycl_flags -fsycl)
  if(QWENGINE_SYCL_AOT)
    list(APPEND _sycl_flags "-fsycl-targets=spir64,${QWENGINE_SYCL_AOT}")
  endif()

  add_library(qwengine_sycl_iface INTERFACE)
  target_include_directories(qwengine_sycl_iface INTERFACE ${PROJECT_SOURCE_DIR}/src/sycl)
  target_compile_options(qwengine_sycl_iface INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${_sycl_flags}>)
  target_link_options(qwengine_sycl_iface INTERFACE ${_sycl_flags})
  target_link_libraries(qwengine_sycl_iface INTERFACE ${CMAKE_DL_LIBS})
  add_library(CUDA::cudart ALIAS qwengine_sycl_iface)

  add_library(qwengine_sycl_blas_iface INTERFACE)
  target_link_libraries(qwengine_sycl_blas_iface INTERFACE MKL::MKL_DPCPP qwengine_sycl_iface)
  add_library(CUDA::cublasLt ALIAS qwengine_sycl_blas_iface)
else()
  find_package(CUDAToolkit REQUIRED)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(qwengine::json INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::json INTERFACE ${PROJECT_SOURCE_DIR}/third_party)

add_library(qwengine::httplib INTERFACE IMPORTED GLOBAL)
target_include_directories(qwengine::httplib INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)

add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)

# Internal headers: public API in include/, implementation in src/.
function(qwengine_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/third_party)
  if(QWENGINE_BACKEND STREQUAL "SYCL")
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src/sycl)
  endif()
endfunction()

function(qwengine_cuda_target target)
  if(QWENGINE_BACKEND STREQUAL "SYCL")
    target_link_libraries(${target} PUBLIC CUDA::cudart)
  else()
    set_target_properties(${target} PROPERTIES
      CUDA_SEPARABLE_COMPILATION OFF
      CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
  endif()
endfunction()

# Test oracles: no reassociation or contraction.
set(QWENGINE_ORACLE_FLAGS -fno-fast-math -ffp-contract=off)
