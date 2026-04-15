cmake_minimum_required(VERSION 3.14)
project(edgex-infer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options: enable/disable backends
option(EDGEX_BACKEND_QUALCOMM    "Enable Qualcomm SNPE/QNN backend"     OFF)
option(EDGEX_BACKEND_HORIZON     "Enable Horizon BPU backend"           OFF)
option(EDGEX_BACKEND_ROCKCHIP    "Enable Rockchip RKNN backend"         OFF)
option(EDGEX_BACKEND_NVIDIA      "Enable NVIDIA CUDA backend"           OFF)
option(EDGEX_BACKEND_BLACKSESAME "Enable Black Sesame NPU backend"      OFF)
option(EDGEX_BACKEND_OPENVINO    "Enable OpenVINO backend"              OFF)
option(EDGEX_BUILD_ANDROID       "Build for Android (NDK cross-compile)" OFF)
set(EDGEX_OPENVINO_ROOT "" CACHE PATH "Path to the OpenVINO runtime root")

# Dependencies
if(EDGEX_BUILD_ANDROID)
    # Android NDK cross-compilation
    if(NOT DEFINED ANDROID_NDK)
        message(FATAL_ERROR "ANDROID_NDK must be set for Android builds")
    endif()
    # OpenCV Android SDK
    if(DEFINED OPENCV_ANDROID_SDK)
        set(OpenCV_DIR "${OPENCV_ANDROID_SDK}/sdk/native/jni")
    endif()
endif()

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

# Core library
file(GLOB_RECURSE CORE_SRCS src/core/*.cpp src/common/*.cpp)
add_library(edgex_core ${CORE_SRCS})
target_include_directories(edgex_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(edgex_core PUBLIC ${OpenCV_LIBS} Threads::Threads)

# CPU backend (always built) — compiled into edgex_core to ensure registration runs
file(GLOB_RECURSE CPU_SRCS src/backend/cpu/*.cpp)
if(CPU_SRCS)
    target_sources(edgex_core PRIVATE ${CPU_SRCS})
endif()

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
    if(NVIDIA_SRCS)
        target_sources(edgex_core PRIVATE ${NVIDIA_SRCS})
    endif()
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_NVIDIA)
endif()

if(EDGEX_BACKEND_BLACKSESAME)
    file(GLOB_RECURSE BST_SRCS src/backend/blacksesame/*.cpp)
    add_library(edgex_backend_blacksesame ${BST_SRCS})
    target_link_libraries(edgex_backend_blacksesame PRIVATE edgex_core)
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_BLACKSESAME)
endif()

if(EDGEX_BACKEND_OPENVINO)
    if(NOT EDGEX_OPENVINO_ROOT AND DEFINED ENV{INTEL_OPENVINO_DIR})
        set(EDGEX_OPENVINO_ROOT "$ENV{INTEL_OPENVINO_DIR}")
    elseif(NOT EDGEX_OPENVINO_ROOT AND DEFINED ENV{OpenVINO_DIR})
        set(EDGEX_OPENVINO_ROOT "$ENV{OpenVINO_DIR}")
    endif()

    if(NOT EDGEX_OPENVINO_ROOT)
        message(FATAL_ERROR "EDGEX_BACKEND_OPENVINO=ON requires EDGEX_OPENVINO_ROOT or INTEL_OPENVINO_DIR")
    endif()

    file(TO_CMAKE_PATH "${EDGEX_OPENVINO_ROOT}" EDGEX_OPENVINO_ROOT)
    set(EDGEX_OPENVINO_INCLUDE_DIR "${EDGEX_OPENVINO_ROOT}/runtime/include")
    if(NOT EXISTS "${EDGEX_OPENVINO_INCLUDE_DIR}/openvino/c/openvino.h")
        message(FATAL_ERROR "OpenVINO headers not found under ${EDGEX_OPENVINO_INCLUDE_DIR}")
    endif()

    file(GLOB_RECURSE OPENVINO_SRCS src/backend/openvino/*.cpp)
    if(OPENVINO_SRCS)
        target_sources(edgex_core PRIVATE ${OPENVINO_SRCS})
    endif()
    target_include_directories(edgex_core PUBLIC ${EDGEX_OPENVINO_INCLUDE_DIR})
    target_compile_definitions(edgex_core PUBLIC EDGEX_HAS_OPENVINO)
endif()

# Task libraries — compiled into edgex_core to ensure static registration macros run
file(GLOB_RECURSE TASK_SRCS src/task/*.cpp)
if(TASK_SRCS)
    # Add task sources directly to edgex_core to avoid static-init stripping
    target_sources(edgex_core PRIVATE ${TASK_SRCS})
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

# Android cross-compilation helper
# Usage:
#   mkdir build-android && cd build-android
#   cmake .. -DEDGEX_BUILD_ANDROID=ON \
#     -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a \
#     -DANDROID_PLATFORM=android-24 \
#     -DANDROID_NDK=$ANDROID_NDK \
#     -DOPENCV_ANDROID_SDK=/path/to/OpenCV-android-sdk
