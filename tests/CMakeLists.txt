if(QWENGINE_BACKEND STREQUAL "SYCL")
  set_source_files_properties(
    test_nvfp4_moe.cu
    test_ple_and_kernels.cu
    test_dflash2.cu
    test_tp2.cu
    test_paged_parallel.cu
    PROPERTIES LANGUAGE CXX)

  add_executable(test_sycl_core test_sycl_core.cpp)
  qwengine_internal_includes(test_sycl_core)
  target_link_libraries(test_sycl_core PRIVATE qwengine_core CUDA::cudart)
  add_test(NAME sycl_core COMMAND test_sycl_core)
endif()

if(TARGET qwengine_kernels_moe AND TARGET qwengine_kernels_linear)
  add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
  qwengine_internal_includes(test_nvfp4_moe)
  target_link_libraries(test_nvfp4_moe PRIVATE
    qwengine_kernels_moe
    qwengine_kernels_linear
    qwengine_core
    CUDA::cudart)
  add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)
endif()

if(TARGET qwengine_kernels_ple AND TARGET qwengine_kernels_gr AND TARGET qwengine_kernels_linear)
  add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
  qwengine_internal_includes(test_ple_and_kernels)
  target_link_libraries(test_ple_and_kernels PRIVATE
    qwengine_kernels_ple
    qwengine_kernels_gr
    qwengine_kernels_linear
    qwengine_io
    qwengine_core
    CUDA::cudart)
  add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)
endif()

if(TARGET qwengine_speculation)
  add_executable(test_text_and_spec test_text_and_spec.cpp)
  qwengine_internal_includes(test_text_and_spec)
  target_link_libraries(test_text_and_spec PRIVATE
    qwengine_text
    qwengine_speculation
    qwengine_serve_protocol)
  add_test(NAME text_and_spec COMMAND test_text_and_spec)
endif()

if(TARGET qwengine_kernels_dflash AND TARGET qwengine_kernels_linear)
  add_executable(test_dflash2 test_dflash2.cu)
  qwengine_internal_includes(test_dflash2)
  target_link_libraries(test_dflash2 PRIVATE
    qwengine_kernels_dflash
    qwengine_kernels_linear
    qwengine_core
    CUDA::cudart)
  add_test(NAME dflash2 COMMAND test_dflash2)
endif()

if(TARGET qwengine_kernels_comm AND TARGET qwengine_kernels_moe AND TARGET qwengine_kernels_gdn AND TARGET qwengine_kernels_qsa)
  add_executable(test_tp2 test_tp2.cu)
  qwengine_internal_includes(test_tp2)
  target_link_libraries(test_tp2 PRIVATE
    qwengine_kernels_comm
    qwengine_kernels_moe
    qwengine_kernels_gdn
    qwengine_kernels_qsa
    qwengine_core
    CUDA::cudart)
  add_test(NAME tp2 COMMAND test_tp2)
endif()

if(TARGET qwengine_kernels_vision AND TARGET qwengine_kernels_head AND TARGET qwengine_kernels_qsa)
  add_executable(test_vision test_vision.cpp)
  qwengine_internal_includes(test_vision)
  target_link_libraries(test_vision PRIVATE
    qwengine_kernels_vision
    qwengine_kernels_head
    qwengine_kernels_qsa
    qwengine_io
    qwengine_text
    qwengine_serve_protocol
    qwengine_core
    CUDA::cudart)
  add_test(NAME vision COMMAND test_vision)
endif()

if(TARGET qwengine_engine AND TARGET qwengine_kernels_qsa AND TARGET qwengine_kernels_gdn AND TARGET qwengine_kernels_ple AND TARGET qwengine_kernels_dflash AND TARGET qwengine_kernels_head)
  add_executable(test_paged_parallel test_paged_parallel.cu)
  qwengine_internal_includes(test_paged_parallel)
  target_link_libraries(test_paged_parallel PRIVATE
    qwengine_engine
    qwengine_kernels_qsa
    qwengine_kernels_gdn
    qwengine_kernels_ple
    qwengine_kernels_dflash
    qwengine_kernels_head
    qwengine_core
    CUDA::cudart)
  add_test(NAME paged_parallel COMMAND test_paged_parallel)
endif()

# Host-only (no GPU): PleStore mmap vs anon residency on a synthetic multi-file checkpoint.
if(TARGET qwengine_io)
  add_executable(test_ple_residency test_ple_residency.cpp)
  qwengine_internal_includes(test_ple_residency)
  target_link_libraries(test_ple_residency PRIVATE qwengine_io qwengine_core qwengine::json)
  add_test(NAME ple_residency COMMAND test_ple_residency)
endif()
