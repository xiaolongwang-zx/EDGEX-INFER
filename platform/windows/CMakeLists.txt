cmake_minimum_required(VERSION 3.14)
project(edgex-infer-windows LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Windows platform (MSVC / MinGW)
# For development, debugging, and model validation
# Usage:
#   mkdir build && cd build
#   cmake .. -G "Visual Studio 17 2022" -A x64
#   cmake --build . --config Release
# ============================================================

set(EDGEX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

option(EDGEX_BACKEND_NVIDIA "Enable NVIDIA TensorRT (dGPU)" OFF)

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

# Shared library (DLL)
add_library(edgex SHARED ${CORE_SRCS})
target_include_directories(edgex PUBLIC
    "${EDGEX_ROOT}/src"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(edgex PUBLIC ${OpenCV_LIBS})

# MSVC-specific: export all symbols
set_target_properties(edgex PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

# NVIDIA dGPU backend
if(EDGEX_BACKEND_NVIDIA)
    find_package(CUDA)
    find_library(NVINFER_LIB nvinfer)
    file(GLOB_RECURSE NVIDIA_SRCS "${EDGEX_ROOT}/src/backend/nvidia/*.cpp")
    target_sources(edgex PRIVATE ${NVIDIA_SRCS})
    target_link_libraries(edgex PRIVATE ${NVINFER_LIB} ${CUDA_LIBRARIES})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_NVIDIA)
endif()

# Install
install(TARGETS edgex
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(DIRECTORY "${EDGEX_ROOT}/src" DESTINATION include)
