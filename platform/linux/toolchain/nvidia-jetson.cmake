# NVIDIA Jetson (Orin/Xavier/Nano) cross-compilation toolchain
# Requires: JetPack SDK / L4T toolchain installed
# Usage: cmake .. -DCMAKE_TOOLCHAIN_FILE=../toolchain/nvidia-jetson.cmake

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# Jetson toolchain (from JetPack / L4T)
set(L4T_TOOLCHAIN "/opt/l4t-gcc" CACHE PATH "L4T GCC toolchain root")

set(CROSS_PREFIX "${L4T_TOOLCHAIN}/bin/aarch64-buildroot-linux-gnu-")

set(CMAKE_C_COMPILER   ${CROSS_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}g++)
set(CMAKE_STRIP        ${CROSS_PREFIX}strip)

# TensorRT / CUDA paths (on Jetson sysroot or host)
set(TENSORRT_ROOT "/usr/lib/aarch64-linux-gnu" CACHE PATH "TensorRT library path")
set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda" CACHE PATH "CUDA toolkit path")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Enable NVIDIA backend by default
set(EDGEX_BACKEND_NVIDIA ON CACHE BOOL "" FORCE)
