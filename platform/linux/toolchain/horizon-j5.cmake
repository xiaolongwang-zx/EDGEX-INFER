# Horizon J5/J6 (Sunrise/Journey) cross-compilation toolchain
# Requires: Horizon OpenExplorer SDK installed
# Usage: cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/horizon-j5.cmake \
#                 -DHORIZON_SDK=/opt/horizon/j5_sdk

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# Horizon SDK path
set(HORIZON_SDK "/opt/horizon/j5_sdk" CACHE PATH "Horizon J5 SDK root")

# Toolchain from Horizon SDK (Linaro-based)
set(CROSS_PREFIX "${HORIZON_SDK}/host/bin/aarch64-linux-gnu-")

set(CMAKE_C_COMPILER   ${CROSS_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}g++)
set(CMAKE_STRIP        ${CROSS_PREFIX}strip)

# Sysroot
set(CMAKE_SYSROOT "${HORIZON_SDK}/sysroot")

# BPU runtime headers and libs
set(CMAKE_FIND_ROOT_PATH "${HORIZON_SDK}/sysroot" "${HORIZON_SDK}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Enable Horizon backend by default
set(EDGEX_BACKEND_HORIZON ON CACHE BOOL "" FORCE)
