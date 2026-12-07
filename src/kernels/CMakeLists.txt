# Kernel areas. Each area directory defines qwengine_kernels_<area> (STATIC) and owns its
# sources. qwengine_kernels links every area that is implemented for the active backend.
add_library(qwengine_kernels INTERFACE)
foreach(area comm linear gr gdn qsa ple moe head mtp dflash vision)
  if(QWENGINE_BACKEND STREQUAL "SYCL")
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${area}/sycl)
      add_subdirectory(${area})
      target_link_libraries(qwengine_kernels INTERFACE qwengine_kernels_${area})
    endif()
  elseif(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${area}/CMakeLists.txt)
    add_subdirectory(${area})
    target_link_libraries(qwengine_kernels INTERFACE qwengine_kernels_${area})
  endif()
endforeach()
