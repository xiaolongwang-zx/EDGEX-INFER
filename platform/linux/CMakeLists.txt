cmake_minimum_required(VERSION 3.14)
project(edgex-infer-linux LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Embedded Linux cross-compilation platform
# Usage:
#   mkdir build && cd build
#   cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/aarch64-linux-gnu.cmake \
#            -DOPENCV_DIR=/path/to/opencv-aarch64
# ============================================================

# EdgeX root
set(EDGEX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# Backend options (enable per-chip SDK)
option(EDGEX_BACKEND_QUALCOMM    "Enable Qualcomm SNPE/QNN"     OFF)
option(EDGEX_BACKEND_HORIZON     "Enable Horizon BPU"           OFF)
option(EDGEX_BACKEND_ROCKCHIP    "Enable Rockchip RKNN"         OFF)
option(EDGEX_BACKEND_NVIDIA      "Enable NVIDIA CUDA backend"   OFF)
option(EDGEX_BACKEND_BLACKSESAME "Enable Black Sesame NPU"      OFF)
option(EDGEX_BACKEND_OPENVINO    "Enable OpenVINO backend"      OFF)
option(EDGEX_BUILD_EXAMPLES      "Build platform examples"      ON)
set(EDGEX_OPENVINO_ROOT "" CACHE PATH "Path to the OpenVINO runtime root")

# OpenCV
find_package(OpenCV REQUIRED)

# Core sources
file(GLOB_RECURSE CORE_SRCS
    "${EDGEX_ROOT}/src/core/*.cpp"
    "${EDGEX_ROOT}/src/common/*.cpp"
    "${EDGEX_ROOT}/src/backend/cpu/*.cpp"
    "${EDGEX_ROOT}/src/task/detection/*.cpp"
    "${EDGEX_ROOT}/src/task/classification/*.cpp"
    "${EDGEX_ROOT}/src/task/segmentation/*.cpp"
)

# Shared library
add_library(edgex SHARED ${CORE_SRCS})
target_include_directories(edgex PUBLIC
    "${EDGEX_ROOT}/src"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(edgex PUBLIC ${OpenCV_LIBS} pthread)

# Chip-specific backends
if(EDGEX_BACKEND_QUALCOMM)
    find_library(SNPE_LIB SNPE HINTS ${SNPE_ROOT}/lib)
    file(GLOB_RECURSE QUALCOMM_SRCS "${EDGEX_ROOT}/src/backend/qualcomm/*.cpp")
    target_sources(edgex PRIVATE ${QUALCOMM_SRCS})
    target_link_libraries(edgex PRIVATE ${SNPE_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_QUALCOMM)
endif()

if(EDGEX_BACKEND_HORIZON)
    find_library(BPU_LIB dnn HINTS ${HORIZON_SDK}/lib)
    file(GLOB_RECURSE HORIZON_SRCS "${EDGEX_ROOT}/src/backend/horizon/*.cpp")
    target_sources(edgex PRIVATE ${HORIZON_SRCS})
    target_link_libraries(edgex PRIVATE ${BPU_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_HORIZON)
endif()

if(EDGEX_BACKEND_ROCKCHIP)
    find_library(RKNN_LIB rknnrt HINTS ${RKNN_SDK}/lib)
    file(GLOB_RECURSE ROCKCHIP_SRCS "${EDGEX_ROOT}/src/backend/rockchip/*.cpp")
    target_sources(edgex PRIVATE ${ROCKCHIP_SRCS})
    target_link_libraries(edgex PRIVATE ${RKNN_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_ROCKCHIP)
endif()

if(EDGEX_BACKEND_NVIDIA)
    file(GLOB_RECURSE NVIDIA_SRCS "${EDGEX_ROOT}/src/backend/nvidia/*.cpp")
    target_sources(edgex PRIVATE ${NVIDIA_SRCS})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_NVIDIA)
endif()

if(EDGEX_BACKEND_BLACKSESAME)
    find_library(BST_LIB bst_npu HINTS ${BST_SDK}/lib)
    file(GLOB_RECURSE BST_SRCS "${EDGEX_ROOT}/src/backend/blacksesame/*.cpp")
    target_sources(edgex PRIVATE ${BST_SRCS})
    target_link_libraries(edgex PRIVATE ${BST_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_BLACKSESAME)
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

    file(GLOB_RECURSE OPENVINO_SRCS "${EDGEX_ROOT}/src/backend/openvino/*.cpp")
    target_sources(edgex PRIVATE ${OPENVINO_SRCS})
    target_include_directories(edgex PUBLIC ${EDGEX_OPENVINO_INCLUDE_DIR})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_OPENVINO)
endif()

# Install
install(TARGETS edgex LIBRARY DESTINATION lib)
install(DIRECTORY "${EDGEX_ROOT}/src" DESTINATION include)

# Examples
if(EDGEX_BUILD_EXAMPLES)
    add_executable(demo_camera examples/demo_camera.cpp)
    target_link_libraries(demo_camera PRIVATE edgex)

    add_executable(demo_pipeline examples/demo_pipeline.cpp)
    target_link_libraries(demo_pipeline PRIVATE edgex)
endif()
