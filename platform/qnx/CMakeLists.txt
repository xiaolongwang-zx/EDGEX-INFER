cmake_minimum_required(VERSION 3.14)
project(edgex-infer-qnx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# QNX RTOS platform (automotive / safety-critical)
# Usage:
#   source /opt/qnx710/qnxsdp-env.sh
#   mkdir build && cd build
#   cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/qnx710-aarch64.cmake \
#            -DOpenCV_DIR=/path/to/opencv-qnx
# ============================================================

set(EDGEX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

option(EDGEX_BACKEND_QUALCOMM    "Enable Qualcomm SNPE/QNN"     OFF)
option(EDGEX_BACKEND_BLACKSESAME "Enable Black Sesame NPU"      OFF)

# OpenCV (must be cross-compiled for QNX)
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

# Static library (preferred for QNX safety-critical deployment)
add_library(edgex STATIC ${CORE_SRCS})
target_include_directories(edgex PUBLIC
    "${EDGEX_ROOT}/src"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(edgex PUBLIC ${OpenCV_LIBS})

# QNX-specific: link socket for network if needed
target_link_libraries(edgex PUBLIC socket)

# Chip backends (QNX supports Qualcomm SA8155P and Black Sesame A1000)
if(EDGEX_BACKEND_QUALCOMM)
    find_library(SNPE_LIB SNPE HINTS ${SNPE_ROOT}/lib)
    file(GLOB_RECURSE QUALCOMM_SRCS "${EDGEX_ROOT}/src/backend/qualcomm/*.cpp")
    target_sources(edgex PRIVATE ${QUALCOMM_SRCS})
    target_link_libraries(edgex PRIVATE ${SNPE_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_QUALCOMM)
endif()

if(EDGEX_BACKEND_BLACKSESAME)
    find_library(BST_LIB bst_npu HINTS ${BST_SDK}/lib)
    file(GLOB_RECURSE BST_SRCS "${EDGEX_ROOT}/src/backend/blacksesame/*.cpp")
    target_sources(edgex PRIVATE ${BST_SRCS})
    target_link_libraries(edgex PRIVATE ${BST_LIB})
    target_compile_definitions(edgex PUBLIC EDGEX_HAS_BLACKSESAME)
endif()

# Install
install(TARGETS edgex ARCHIVE DESTINATION lib)
install(DIRECTORY "${EDGEX_ROOT}/src" DESTINATION include)
