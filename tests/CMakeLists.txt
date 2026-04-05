cmake_minimum_required(VERSION 3.14)

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
FetchContent_MakeAvailable(googletest)

enable_testing()

# Common includes
set(EDGEX_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src)

# Test: image_utils
add_executable(test_image_utils test_image_utils.cpp)
target_include_directories(test_image_utils PRIVATE ${EDGEX_INCLUDE_DIR})
target_link_libraries(test_image_utils GTest::gtest_main ${OpenCV_LIBS})
add_test(NAME ImageUtils COMMAND test_image_utils)

# Test: backend_registry
add_executable(test_backend_registry
    test_backend_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/backend_registry.cpp
)
target_include_directories(test_backend_registry PRIVATE ${EDGEX_INCLUDE_DIR})
target_link_libraries(test_backend_registry GTest::gtest_main ${OpenCV_LIBS})
add_test(NAME BackendRegistry COMMAND test_backend_registry)

# Test: detection post-process
add_executable(test_detection
    test_detection_task.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/backend_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/task_factory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/backend/cpu/cpu_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/task/detection/detection_task.cpp
)
target_include_directories(test_detection PRIVATE ${EDGEX_INCLUDE_DIR})
target_link_libraries(test_detection GTest::gtest_main ${OpenCV_LIBS})
add_test(NAME Detection COMMAND test_detection)

# Test: classification post-process
add_executable(test_classification
    test_classification_task.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/backend_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/task_factory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/backend/cpu/cpu_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/task/classification/classification_task.cpp
)
target_include_directories(test_classification PRIVATE ${EDGEX_INCLUDE_DIR})
target_link_libraries(test_classification GTest::gtest_main ${OpenCV_LIBS})
add_test(NAME Classification COMMAND test_classification)

# Test: segmentation post-process
add_executable(test_segmentation
    test_segmentation_task.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/backend_registry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/task_factory.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/backend/cpu/cpu_engine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/task/segmentation/segmentation_task.cpp
)
target_include_directories(test_segmentation PRIVATE ${EDGEX_INCLUDE_DIR})
target_link_libraries(test_segmentation GTest::gtest_main ${OpenCV_LIBS})
add_test(NAME Segmentation COMMAND test_segmentation)
