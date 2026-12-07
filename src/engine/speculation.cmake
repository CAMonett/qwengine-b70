# qwengine_speculation: cost-model speculation controller (pure host logic).
# Included by src/engine/CMakeLists.txt.
add_library(qwengine_speculation STATIC ${CMAKE_CURRENT_LIST_DIR}/speculation.cpp)
qwengine_internal_includes(qwengine_speculation)
target_include_directories(qwengine_speculation PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
