#!/bin/bash
# EdgeX-Infer Linux x86_64 build script
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PLATFORM_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PLATFORM_DIR/build"

print_usage() {
    echo "Usage: ./build.sh [options]"
    echo ""
    echo "Options:"
    echo "  --opencv <path>    OpenCV install path"
    echo "  --nvidia           Enable NVIDIA CUDA backend"
    echo "  --openvino         Enable OpenVINO backend"
    echo "  --python           Build Python binding (requires pybind11)"
    echo "  --release          Build in Release mode"
    echo "  --install <prefix> Install to prefix"
}

OPENCV_DIR=""
BUILD_TYPE="Debug"
INSTALL_PREFIX=""
ENABLE_NVIDIA="OFF"
ENABLE_OPENVINO="OFF"
ENABLE_PYTHON="OFF"

while [ $# -gt 0 ]; do
    case "$1" in
        --opencv)   OPENCV_DIR="$2"; shift ;;
        --nvidia)   ENABLE_NVIDIA="ON" ;;
        --openvino) ENABLE_OPENVINO="ON" ;;
        --python)   ENABLE_PYTHON="ON" ;;
        --release)  BUILD_TYPE="Release" ;;
        --install)  INSTALL_PREFIX="$2"; shift ;;
        -h|--help)  print_usage; exit 0 ;;
        *)          echo "Unknown: $1"; exit 1 ;;
    esac
    shift
done

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

CMAKE_ARGS="-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BACKEND_NVIDIA=$ENABLE_NVIDIA"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BACKEND_OPENVINO=$ENABLE_OPENVINO"
CMAKE_ARGS="$CMAKE_ARGS -DEDGEX_BUILD_PYTHON=$ENABLE_PYTHON"
[ -n "$OPENCV_DIR" ]     && CMAKE_ARGS="$CMAKE_ARGS -DOpenCV_DIR=$OPENCV_DIR"
[ -n "$INSTALL_PREFIX" ] && CMAKE_ARGS="$CMAKE_ARGS -DCMAKE_INSTALL_PREFIX=$INSTALL_PREFIX"

echo "[EdgeX-x86] Configuring..."
cmake "$PLATFORM_DIR" $CMAKE_ARGS

echo "[EdgeX-x86] Building..."
cmake --build . -j "$(nproc 2>/dev/null || echo 4)"

if [ -n "$INSTALL_PREFIX" ]; then
    cmake --install .
fi

echo "[EdgeX-x86] Build complete: $BUILD_DIR"

if [ "$ENABLE_PYTHON" = "ON" ]; then
    echo "[EdgeX-x86] Python module: $BUILD_DIR/python/edgex*.so"
    echo "  Usage: PYTHONPATH=$BUILD_DIR/python python -c 'import edgex; print(edgex.version())'"
fi
