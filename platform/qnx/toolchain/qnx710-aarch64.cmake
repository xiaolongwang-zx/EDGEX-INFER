# QNX 7.1 AArch64 cross-compilation toolchain
# Requires: QNX SDP 7.1 installed
# Usage: cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/qnx710-aarch64.cmake

set(CMAKE_SYSTEM_NAME QNX)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# QNX SDP root (set QNX_HOST and QNX_TARGET environment variables)
if(NOT DEFINED ENV{QNX_HOST} OR NOT DEFINED ENV{QNX_TARGET})
    message(FATAL_ERROR "QNX_HOST and QNX_TARGET must be set. Source qnxsdp-env.sh first.")
endif()

set(QNX_HOST "$ENV{QNX_HOST}")
set(QNX_TARGET "$ENV{QNX_TARGET}")

set(CMAKE_C_COMPILER   "${QNX_HOST}/usr/bin/qcc")
set(CMAKE_CXX_COMPILER "${QNX_HOST}/usr/bin/q++")
set(CMAKE_AR           "${QNX_HOST}/usr/bin/ntoaarch64-ar")
set(CMAKE_RANLIB       "${QNX_HOST}/usr/bin/ntoaarch64-ranlib")
set(CMAKE_STRIP        "${QNX_HOST}/usr/bin/ntoaarch64-strip")

# QCC compiler flags for AArch64
set(CMAKE_C_FLAGS   "-Vgcc_ntoaarch64le" CACHE STRING "")
set(CMAKE_CXX_FLAGS "-Vgcc_ntoaarch64le -std=c++17" CACHE STRING "")

set(CMAKE_SYSROOT "${QNX_TARGET}")

set(CMAKE_FIND_ROOT_PATH "${QNX_TARGET}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
