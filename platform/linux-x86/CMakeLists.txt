cmake_minimum_required(VERSION 3.14)
project(edgex-infer-x86 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Linux x86_64 / Desktop / Server platform
# Native build for development, debugging, benchmarking
# Usage:
#   mkdir build && cd build
#   cmake .. && make -j$(nproc)
# ============================================================

set(EDGEX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

option(EDGEX_BACKEND_NVIDIA  "Enable NVIDIA CUDA backend (dGPU)" OFF)
option(EDGEX_BACKEND_OPENVINO "Enable OpenVINO backend" OFF)
option(EDGEX_BUILD_PYTHON    "Build Python binding (pybind11)" OFF)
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

# NVIDIA dGPU backend (OpenCV DNN CUDA baseline)
if(EDGEX_BACKEND_NVIDIA)
    file(GLOB_RECURSE NVIDIA_SRCS "${EDGEX_ROOT}/src/backend/nvidia/*.cpp")
    target_sources(edgex PRIVATE ${NVIDIA_SRCS})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_NVIDIA)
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

# Python binding
if(EDGEX_BUILD_PYTHON)
    add_subdirectory(python)
endif()
