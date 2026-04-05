# Rockchip RK3588 cross-compilation toolchain
# Requires: RKNN-Toolkit2 SDK installed
# Usage: cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/rockchip-rk3588.cmake \
#                 -DRKNN_SDK=/opt/rknn-toolkit2/rknpu2

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# RKNN SDK path
set(RKNN_SDK "/opt/rknn-toolkit2/rknpu2" CACHE PATH "RKNN SDK root")

set(CROSS_PREFIX "aarch64-linux-gnu-" CACHE STRING "Cross compiler prefix")

set(CMAKE_C_COMPILER   ${CROSS_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}g++)
set(CMAKE_STRIP        ${CROSS_PREFIX}strip)

# RKNN runtime
set(CMAKE_FIND_ROOT_PATH "${RKNN_SDK}/runtime/Linux/librknn_api/aarch64")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Enable Rockchip backend by default
set(EDGEX_BACKEND_ROCKCHIP ON CACHE BOOL "" FORCE)
