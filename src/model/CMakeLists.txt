# qwengine_model: config, safetensors weight loader, per-sequence state, workspace,
# forward composition, CUDA/SYCL step graphs, and ModelRuntime.
if(QWENGINE_BACKEND STREQUAL "SYCL")
  set(QWENGINE_STEP_KERNELS_SRC sycl/step_kernels_sycl.cpp)
else()
  set(QWENGINE_STEP_KERNELS_SRC step_kernels.cu)
endif()

set(QWENGINE_MODEL_SOURCES
  config.cpp
  dflash_weights.cpp
  forward.cpp
  runtime.cpp
  state.cpp
  step_graph.cpp
  ${QWENGINE_STEP_KERNELS_SRC}
  vision_weights.cpp
  weights.cpp
  workspace.cpp
)

add_library(qwengine_model STATIC ${QWENGINE_MODEL_SOURCES})
qwengine_cuda_target(qwengine_model)
qwengine_internal_includes(qwengine_model)
target_link_libraries(qwengine_model PUBLIC qwengine_core qwengine_io qwengine_kernels spdlog::spdlog)
