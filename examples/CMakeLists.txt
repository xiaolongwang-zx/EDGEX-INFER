# EdgeX-Infer Examples
# Use --whole-archive to ensure static registration macros are not stripped

set(EDGEX_LINK_LIBS
    -Wl,--whole-archive edgex_core -Wl,--no-whole-archive
    ${OpenCV_LIBS}
)

# Detection demo
add_executable(demo_detection demo_detection.cpp)
target_link_libraries(demo_detection PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_detection PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Classification demo
add_executable(demo_classification demo_classification.cpp)
target_link_libraries(demo_classification PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_classification PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Segmentation demo
add_executable(demo_segmentation demo_segmentation.cpp)
target_link_libraries(demo_segmentation PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_segmentation PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Instance segmentation demo
add_executable(demo_instance_segmentation demo_instance_segmentation.cpp)
target_link_libraries(demo_instance_segmentation PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_instance_segmentation PRIVATE ${CMAKE_SOURCE_DIR}/src)

# OCR demo
add_executable(demo_ocr demo_ocr.cpp)
target_link_libraries(demo_ocr PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_ocr PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Tracking demo
add_executable(demo_tracking demo_tracking.cpp)
target_link_libraries(demo_tracking PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_tracking PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Pipeline demo
add_executable(demo_pipeline demo_pipeline.cpp)
target_link_libraries(demo_pipeline PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_pipeline PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Multi-stream pipeline demo
add_executable(demo_pipeline_mt demo_pipeline_mt.cpp)
target_link_libraries(demo_pipeline_mt PRIVATE ${EDGEX_LINK_LIBS})
target_include_directories(demo_pipeline_mt PRIVATE ${CMAKE_SOURCE_DIR}/src)
