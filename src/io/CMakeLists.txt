add_library(qwengine_io STATIC
  image_preprocess.cpp
  ple_store.cpp
  video_preprocess.cpp
)
qwengine_internal_includes(qwengine_io)
target_link_libraries(qwengine_io PUBLIC qwengine_core PRIVATE qwengine::json)
