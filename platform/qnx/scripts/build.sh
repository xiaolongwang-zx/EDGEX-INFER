#!/bin/bash
# EdgeX-Infer QNX platform build script
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLATFORM_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PLATFORM_DIR/build"

print_usage() {
    echo "Usage: ./build.sh [options]"
    echo ""
    echo "Prerequisites:"
    echo "  source /opt/qnx710/qnxsdp-env.sh"
    echo ""
    echo "Options:"
    echo "  --opencv <path>      OpenCV install path (cross-compiled for QNX)"
    echo "  --qualcomm           Enable Qualcomm SNPE backend"
    echo "  --blacksesame        Enable Black Sesame NPU backend"
    echo "  --snpe-root <path>   SNPE SDK root"
    echo "  --bst-sdk <path>     Black Sesame SDK root"
    echo "  --release            Build in Release mode"
    echo "  --install <prefix>   Install to prefix"
}

OPENCV_DIR=""
BUILD_TYPE="Debug"
INSTALL_PREFIX=""
ENABLE_QUALCOMM="OFF"
ENABLE_BST="OFF"
SNPE_ROOT=""
BST_SDK=""

while [ $# -gt 0 ]; do
    case "$1" in
        --opencv)       OPENCV_DIR="$2"; shift ;;
        --qualcomm)     ENABLE_QUALCOMM="ON" ;;
        --blacksesame)  ENABLE_BST="ON" ;;
        --snpe-root)    SNPE_ROOT="$2"; shift ;;
        --bst-sdk)      BST_SDK="$2"; shift ;;
        --release)      BUILD_TYPE="Release" ;;
        --install)      INSTALL_PREFIX="$2"; shift ;;
        -h|--help)      print_usage; exit 0 ;;
        *)              echo "Unknown: $1"; exit 1 ;;
    esac
    shift
done

# Verify QNX environment
if [ -z "$QNX_HOST" ] || [ -z "$QNX_TARGET" ]; then
    echo "Error: QNX environment not set. Run: source /opt/qnx710/qnxsdp-env.sh"
    exit 1
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

CMAKE_ARGS="-DCMAKE_TOOLCHAIN_FILE=$PLATFORM_DIR/toolchain/qnx710-aarch64.cmake"
CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_BUILD_TYPE=$BUILD_TYPE"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BACKEND_QUALCOMM=$ENABLE_QUALCOMM"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BACKEND_BLACKSESAME=$ENABLE_BST"
[ -n "$OPENCV_DIR" ]     && CMAKE_ARGS="$CMAKE_ARGS -DOpenCV_DIR=$OPENCV_DIR"
[ -n "$SNPE_ROOT" ]      && CMAKE_ARGS="$CMAKE_ARGS -DSNPE_ROOT=$SNPE_ROOT"
[ -n "$BST_SDK" ]        && CMAKE_ARGS="$CMAKE_ARGS -DBST_SDK=$BST_SDK"
[ -n "$INSTALL_PREFIX" ] && CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX"

echo "[EdgeX-QNX] Configuring..."
cmake "$PLATFORM_DIR" $CMAKE_ARGS

echo "[EdgeX-QNX] Building..."
cmake --build . -j "$(nproc 2>/dev/null || echo 4)"

if [ -n "$INSTALL_PREFIX" ]; then
    cmake --install .
fi

echo "[EdgeX-QNX] Build complete: $BUILD_DIR"
