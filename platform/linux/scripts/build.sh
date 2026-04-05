#!/bin/bash
# EdgeX-Infer Linux embedded platform build script
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLATFORM_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PLATFORM_DIR/build"

print_usage() {
    echo "Usage: ./build.sh [options]"
    echo ""
    echo "Options:"
    echo "  --toolchain <file>   CMake toolchain file (default: native build)"
    echo "  --opencv <path>      OpenCV install path for target platform"
    echo "  --chip <name>        Shortcut: rk3588 | jetson | horizon | generic-aarch64 | armhf"
    echo "  --sdk <path>         Chip SDK path (RKNN_SDK / HORIZON_SDK / etc.)"
    echo "  --release            Build in Release mode"
    echo "  --install <prefix>   Install to prefix (default: build/install)"
    echo "  --no-examples        Skip building examples"
    echo ""
    echo "Examples:"
    echo "  # Native build (x86 host)"
    echo "  ./build.sh"
    echo ""
    echo "  # Rockchip RK3588"
    echo "  ./build.sh --chip rk3588 --opencv /opt/opencv-aarch64 --sdk /opt/rknn-toolkit2/rknpu2"
    echo ""
    echo "  # NVIDIA Jetson"
    echo "  ./build.sh --chip jetson --opencv /opt/opencv-jetson"
    echo ""
    echo "  # Horizon J5"
    echo "  ./build.sh --chip horizon --opencv /opt/opencv-aarch64 --sdk /opt/horizon/j5_sdk"
    echo ""
    echo "  # Generic AArch64 (CPU only)"
    echo "  ./build.sh --chip generic-aarch64 --opencv /opt/opencv-aarch64"
}

TOOLCHAIN=""
OPENCV_DIR=""
CHIP=""
SDK_PATH=""
BUILD_TYPE="Debug"
INSTALL_PREFIX=""
BUILD_EXAMPLES="ON"

while [ $# -gt 0 ]; do
    case "$1" in
        --toolchain)  TOOLCHAIN="$2"; shift ;;
        --opencv)     OPENCV_DIR="$2"; shift ;;
        --chip)       CHIP="$2"; shift ;;
        --sdk)        SDK_PATH="$2"; shift ;;
        --release)    BUILD_TYPE="Release" ;;
        --install)    INSTALL_PREFIX="$2"; shift ;;
        --no-examples) BUILD_EXAMPLES="OFF" ;;
        -h|--help)    print_usage; exit 0 ;;
        *)            echo "Unknown: $1"; print_usage; exit 1 ;;
    esac
    shift
done

# Resolve chip shortcut to toolchain file
if [ -n "$CHIP" ] && [ -z "$TOOLCHAIN" ]; then
    case "$CHIP" in
        rk3588)           TOOLCHAIN="$PLATFORM_DIR/toolchain/rockchip-rk3588.cmake" ;;
        jetson)           TOOLCHAIN="$PLATFORM_DIR/toolchain/nvidia-jetson.cmake" ;;
        horizon)          TOOLCHAIN="$PLATFORM_DIR/toolchain/horizon-j5.cmake" ;;
        generic-aarch64)  TOOLCHAIN="$PLATFORM_DIR/toolchain/aarch64-linux-gnu.cmake" ;;
        armhf)            TOOLCHAIN="$PLATFORM_DIR/toolchain/armhf-linux-gnueabihf.cmake" ;;
        *)                echo "Unknown chip: $CHIP"; exit 1 ;;
    esac
fi

# Build directory per chip
if [ -n "$CHIP" ]; then
    BUILD_DIR="$PLATFORM_DIR/build-$CHIP"
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# CMake arguments
CMAKE_ARGS="-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BUILD_EXAMPLES=$BUILD_EXAMPLES"
[ -n "$TOOLCHAIN" ]      && CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_TOOLCHAIN_FILE=$TOOLCHAIN"
[ -n "$OPENCV_DIR" ]     && CMAKE_ARGS="$CMAKE_ARGS -DOpenCV_DIR=$OPENCV_DIR"
[ -n "$SDK_PATH" ]       && CMAKE_ARGS="$CMAKE_ARGS -DRKNN_SDK=$SDK_PATH -DHORIZON_SDK=$SDK_PATH"
[ -n "$INSTALL_PREFIX" ] && CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX"

echo "[EdgeX] Configuring: cmake $PLATFORM_DIR $CMAKE_ARGS"
cmake "$PLATFORM_DIR" $CMAKE_ARGS

echo "[EdgeX] Building..."
cmake --build . -j "$(nproc 2>/dev/null || echo 4)"

if [ -n "$INSTALL_PREFIX" ]; then
    cmake --install .
    echo "[EdgeX] Installed to: $INSTALL_PREFIX"
fi

echo "[EdgeX] Build complete: $BUILD_DIR"
