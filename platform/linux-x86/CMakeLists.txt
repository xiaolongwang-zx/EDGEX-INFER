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

option(EDGEX_BACKEND_NVIDIA  "Enable NVIDIA TensorRT (dGPU)" OFF)
option(EDGEX_BUILD_PYTHON    "Build Python binding (pybind11)" OFF)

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

# NVIDIA dGPU backend (server/workstation)
if(EDGEX_BACKEND_NVIDIA)
    find_package(CUDA)
    find_library(NVINFER_LIB nvinfer)
    file(GLOB_RECURSE NVIDIA_SRCS "${EDGEX_ROOT}/src/backend/nvidia/*.cpp")
    target_sources(edgex PRIVATE ${NVIDIA_SRCS})
    target_link_libraries(edgex PRIVATE ${NVINFER_LIB} ${CUDA_LIBRARIES})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_NVIDIA)
endif()

# Install
install(TARGETS edgex LIBRARY DESTINATION lib)
install(DIRECTORY "${EDGEX_ROOT}/src" DESTINATION include)

# Python binding
if(EDGEX_BUILD_PYTHON)
    add_subdirectory(python)
endif()
