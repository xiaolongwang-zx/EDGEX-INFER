cmake_minimum_required(VERSION 3.14)
project(edgex-infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options: enable/disable backends
option(EDGEX_BACKEND_QUALCOMM    "Enable Qualcomm SNPE/QNN backend"     OFF)
option(EDGEX_BACKEND_HORIZON     "Enable Horizon BPU backend"           OFF)
option(EDGEX_BACKEND_ROCKCHIP    "Enable Rockchip RKNN backend"         OFF)
option(EDGEX_BACKEND_NVIDIA      "Enable NVIDIA TensorRT backend"       OFF)
option(EDGEX_BACKEND_BLACKSESAME "Enable Black Sesame NPU backend"      OFF)

# Dependencies
find_package(OpenCV REQUIRED)

# Core library
file(GLOB_RECURSE CORE_SRCS src/core/*.cpp src/common/*.cpp)
add_library(edgex_core ${CORE_SRCS})
target_include_directories(edgex_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(edgex_core PUBLIC ${OpenCV_LIBS})

# Backend libraries (conditionally compiled)
if(EDGEX_BACKEND_QUALCOMM)
    file(GLOB_RECURSE QUALCOMM_SRCS src/backend/qualcomm/*.cpp)
    add_library(edgex_backend_qualcomm ${QUALCOMM_SRCS})
    target_link_libraries(edgex_backend_qualcomm PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_QUALCOMM)
endif()

if(EDGEX_BACKEND_HORIZON)
    file(GLOB_RECURSE HORIZON_SRCS src/backend/horizon/*.cpp)
    add_library(edgex_backend_horizon ${HORIZON_SRCS})
    target_link_libraries(edgex_backend_horizon PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_HORIZON)
endif()

if(EDGEX_BACKEND_ROCKCHIP)
    file(GLOB_RECURSE ROCKCHIP_SRCS src/backend/rockchip/*.cpp)
    add_library(edgex_backend_rockchip ${ROCKCHIP_SRCS})
    target_link_libraries(edgex_backend_rockchip PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_ROCKCHIP)
endif()

if(EDGEX_BACKEND_NVIDIA)
    file(GLOB_RECURSE NVIDIA_SRCS src/backend/nvidia/*.cpp)
    add_library(edgex_backend_nvidia ${NVIDIA_SRCS})
    target_link_libraries(edgex_backend_nvidia PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_NVIDIA)
endif()

if(EDGEX_BACKEND_BLACKSESAME)
    file(GLOB_RECURSE BST_SRCS src/backend/blacksesame/*.cpp)
    add_library(edgex_backend_blacksesame ${BST_SRCS})
    target_link_libraries(edgex_backend_blacksesame PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_BLACKSESAME)
endif()

# Task libraries
file(GLOB_RECURSE TASK_SRCS src/task/*.cpp)
if(TASK_SRCS)
    add_library(edgex_task ${TASK_SRCS})
    target_link_libraries(edgex_task PUBLIC edgex_core)
endif()

# Examples
option(EDGEX_BUILD_EXAMPLES "Build examples" ON)
if(EDGEX_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
option(EDGEX_BUILD_TESTS "Build tests" OFF)
if(EDGEX_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
