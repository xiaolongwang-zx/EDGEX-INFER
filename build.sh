#!/bin/bash
# ============================================================
# EdgeX-Infer Build Script
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"
BUILD_DIR="$PROJECT_ROOT/build"
BUILD_TEST_DIR="$PROJECT_ROOT/build-test"
BUILD_ANDROID_DIR="$PROJECT_ROOT/build-android"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

print_usage() {
    echo "Usage: ./build.sh <command> [options]"
    echo ""
    echo "Commands:"
    echo "  cpp           Build C++ core library (desktop)"
    echo "  test          Build and run C++ unit tests"
    echo "  android       Build Android library (.aar)"
    echo "  android-test  Run Android instrumented tests"
    echo "  android-app   Build and install example app"
    echo "  linux         Build for embedded Linux (cross-compile)"
    echo "  qnx           Build for QNX RTOS (cross-compile)"
    echo "  linux-x86     Build for Linux x86_64 (native)"
    echo "  windows       Build for Windows (calls build.bat)"
    echo "  clean         Remove all build directories"
    echo ""
    echo "Options:"
    echo "  --opencv <path>          Path to OpenCV install (desktop)"
    echo "  --opencv-android <path>  Path to OpenCV Android SDK"
    echo "  --ndk <path>             Path to Android NDK"
    echo "  --abi <abi>              Android ABI (default: arm64-v8a)"
    echo "  --chip <name>            Target chip: rk3588 | jetson | horizon | generic-aarch64 | armhf"
    echo "  --sdk <path>             Chip SDK path"
    echo "  --nvidia                 Enable NVIDIA backend where supported"
    echo "  --openvino               Enable OpenVINO backend where supported"
    echo "  --python                 Build Python binding (linux-x86 only)"
    echo "  --release                Build in Release mode"
    echo ""
    echo "Examples:"
    echo "  ./build.sh test"
    echo "  ./build.sh android --opencv-android /opt/OpenCV-android-sdk"
    echo "  ./build.sh linux --chip rk3588 --opencv /opt/opencv-aarch64 --sdk /opt/rknn"
    echo "  ./build.sh linux --chip jetson --opencv /opt/opencv-jetson"
    echo "  ./build.sh qnx --opencv /opt/opencv-qnx"
    echo "  ./build.sh linux-x86 --python"
    echo "  ./build.sh windows --opencv C:/opencv/build"
}

# ============================================================
# C++ Desktop Build
# ============================================================
build_cpp() {
    echo -e "${GREEN}[EdgeX] Building C++ core library...${NC}"
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"

    local cmake_args="-DEDGEX_BUILD_EXAMPLES=ON -DEDGEX_BUILD_TESTS=OFF"
    [ -n "$OPENCV_DIR" ] && cmake_args="$cmake_args -DOpenCV_DIR=$OPENCV_DIR"
    [ "$ENABLE_NVIDIA" = true ] && cmake_args="$cmake_args -DEDGEX_BACKEND_NVIDIA=ON"
    [ "$ENABLE_OPENVINO" = true ] && cmake_args="$cmake_args -DEDGEX_BACKEND_OPENVINO=ON"
    [ "$BUILD_TYPE" = "Release" ] && cmake_args="$cmake_args -DCMAKE_BUILD_TYPE=Release"

    cmake .. $cmake_args
    cmake --build . --config "${BUILD_TYPE:-Debug}" -j "$(nproc 2>/dev/null || echo 4)"

    echo -e "${GREEN}[EdgeX] C++ build complete: $BUILD_DIR${NC}"
}

# ============================================================
# C++ Unit Tests
# ============================================================
build_test() {
    echo -e "${GREEN}[EdgeX] Building and running C++ tests...${NC}"
    mkdir -p "$BUILD_TEST_DIR"
    cd "$BUILD_TEST_DIR"

    local cmake_args="-DEDGEX_BUILD_TESTS=ON -DEDGEX_BUILD_EXAMPLES=OFF"
    [ -n "$OPENCV_DIR" ] && cmake_args="$cmake_args -DOpenCV_DIR=$OPENCV_DIR"
    [ "$ENABLE_NVIDIA" = true ] && cmake_args="$cmake_args -DEDGEX_BACKEND_NVIDIA=ON"
    [ "$ENABLE_OPENVINO" = true ] && cmake_args="$cmake_args -DEDGEX_BACKEND_OPENVINO=ON"

    cmake .. $cmake_args
    cmake --build . --config Debug -j "$(nproc 2>/dev/null || echo 4)"

    echo -e "${GREEN}[EdgeX] Running tests...${NC}"
    ctest --output-on-failure --test-dir .
    echo -e "${GREEN}[EdgeX] All tests passed.${NC}"
}

# ============================================================
# Android Library Build
# ============================================================
build_android() {
    echo -e "${GREEN}[EdgeX] Building Android library...${NC}"

    if [ -z "$OPENCV_ANDROID_SDK" ]; then
        echo -e "${RED}[EdgeX] Error: --opencv-android is required${NC}"
        echo "  ./build.sh android --opencv-android /path/to/OpenCV-android-sdk"
        exit 1
    fi

    cd "$PROJECT_ROOT/platform/android"

    ./gradlew assembleDebug \
        -POPENCV_ANDROID_SDK="$OPENCV_ANDROID_SDK" \
        ${ANDROID_NDK:+-Pandroid.ndkPath=$ANDROID_NDK}

    local aar_path="build/outputs/aar/"
    echo -e "${GREEN}[EdgeX] Android library built: platform/android/$aar_path${NC}"
}

# ============================================================
# Android Instrumented Tests
# ============================================================
build_android_test() {
    echo -e "${GREEN}[EdgeX] Running Android instrumented tests...${NC}"

    if [ -z "$OPENCV_ANDROID_SDK" ]; then
        echo -e "${RED}[EdgeX] Error: --opencv-android is required${NC}"
        exit 1
    fi

    # Check device connected
    if ! adb devices | grep -q "device$"; then
        echo -e "${RED}[EdgeX] Error: No Android device connected${NC}"
        echo "  Connect a device or start an emulator first."
        exit 1
    fi

    cd "$PROJECT_ROOT/platform/android"

    ./gradlew connectedAndroidTest \
        -POPENCV_ANDROID_SDK="$OPENCV_ANDROID_SDK" \
        ${ANDROID_NDK:+-Pandroid.ndkPath=$ANDROID_NDK}

    echo -e "${GREEN}[EdgeX] Android tests complete.${NC}"
}

# ============================================================
# Android Example App
# ============================================================
build_android_app() {
    echo -e "${GREEN}[EdgeX] Building and installing example app...${NC}"

    if [ -z "$OPENCV_ANDROID_SDK" ]; then
        echo -e "${RED}[EdgeX] Error: --opencv-android is required${NC}"
        exit 1
    fi

    # Check model files
    local assets_dir="$PROJECT_ROOT/examples/android/src/main/assets/models"
    if [ ! -d "$assets_dir" ] || [ -z "$(ls -A "$assets_dir" 2>/dev/null)" ]; then
        echo -e "${YELLOW}[EdgeX] Warning: No model files in $assets_dir${NC}"
        echo "  Place .onnx model files there before running the app."
    fi

    cd "$PROJECT_ROOT/examples/android"

    ./gradlew installDebug \
        -POPENCV_ANDROID_SDK="$OPENCV_ANDROID_SDK" \
        ${ANDROID_NDK:+-Pandroid.ndkPath=$ANDROID_NDK}

    echo -e "${GREEN}[EdgeX] Example app installed. Launch 'EdgeX Demo' on device.${NC}"
}

# ============================================================
# Clean
# ============================================================
do_clean() {
    echo -e "${YELLOW}[EdgeX] Cleaning build directories...${NC}"
    rm -rf "$BUILD_DIR" "$BUILD_TEST_DIR" "$BUILD_ANDROID_DIR"
    rm -rf "$PROJECT_ROOT/platform/android/build" "$PROJECT_ROOT/platform/android/.gradle"
    rm -rf "$PROJECT_ROOT/platform/linux/build"* "$PROJECT_ROOT/platform/qnx/build"
    rm -rf "$PROJECT_ROOT/platform/linux-x86/build" "$PROJECT_ROOT/platform/windows/build"
    rm -rf "$PROJECT_ROOT/examples/android/build"
    echo -e "${GREEN}[EdgeX] Clean complete.${NC}"
}

# ============================================================
# Embedded Linux Build
# ============================================================
build_linux() {
    echo -e "${GREEN}[EdgeX] Building for embedded Linux...${NC}"
    cd "$PROJECT_ROOT/platform/linux/scripts"

    local args=""
    [ -n "$CHIP" ]       && args="$args --chip $CHIP"
    [ -n "$OPENCV_DIR" ] && args="$args --opencv $OPENCV_DIR"
    [ -n "$SDK_PATH" ]   && args="$args --sdk $SDK_PATH"
    [ "$BUILD_TYPE" = "Release" ] && args="$args --release"

    bash build.sh $args
}

# ============================================================
# QNX Build
# ============================================================
build_qnx() {
    echo -e "${GREEN}[EdgeX] Building for QNX...${NC}"
    cd "$PROJECT_ROOT/platform/qnx/scripts"

    local args=""
    [ -n "$OPENCV_DIR" ] && args="$args --opencv $OPENCV_DIR"
    [ "$BUILD_TYPE" = "Release" ] && args="$args --release"

    bash build.sh $args
}

# ============================================================
# Linux x86_64 Build
# ============================================================
build_linux_x86() {
    echo -e "${GREEN}[EdgeX] Building for Linux x86_64...${NC}"
    cd "$PROJECT_ROOT/platform/linux-x86/scripts"

    local args=""
    [ -n "$OPENCV_DIR" ]       && args="$args --opencv $OPENCV_DIR"
    [ "$BUILD_TYPE" = "Release" ] && args="$args --release"
    [ "$ENABLE_NVIDIA" = true ] && args="$args --nvidia"
    [ "$ENABLE_OPENVINO" = true ] && args="$args --openvino"
    [ "$ENABLE_PYTHON" = true ] && args="$args --python"

    bash build.sh $args
}

# ============================================================
# Windows Build
# ============================================================
build_windows() {
    echo -e "${GREEN}[EdgeX] Building for Windows...${NC}"
    local bat="$PROJECT_ROOT/platform/windows/scripts/build.bat"
    if [ -f "$bat" ]; then
        local args=""
        [ -n "$OPENCV_DIR" ] && args="$args --opencv $OPENCV_DIR"
        [ "$BUILD_TYPE" = "Debug" ] && args="$args --debug"
        [ "$ENABLE_NVIDIA" = true ] && args="$args --nvidia"
        [ "$ENABLE_OPENVINO" = true ] && args="$args --openvino"
        cmd.exe /c "$(cygpath -w "$bat")" $args
    else
        echo -e "${RED}[EdgeX] build.bat not found${NC}"
        exit 1
    fi
}

# ============================================================
# Parse Arguments
# ============================================================
COMMAND=""
BUILD_TYPE="Debug"
OPENCV_DIR=""
OPENCV_ANDROID_SDK=""
ANDROID_NDK="${ANDROID_NDK:-}"
ANDROID_ABI="arm64-v8a"
CHIP=""
SDK_PATH=""
ENABLE_PYTHON=false
ENABLE_NVIDIA=false
ENABLE_OPENVINO=false

while [ $# -gt 0 ]; do
    case "$1" in
        cpp|test|android|android-test|android-app|linux|qnx|linux-x86|windows|clean)
            COMMAND="$1" ;;
        --opencv)
            OPENCV_DIR="$2"; shift ;;
        --opencv-android)
            OPENCV_ANDROID_SDK="$2"; shift ;;
        --ndk)
            ANDROID_NDK="$2"; shift ;;
        --abi)
            ANDROID_ABI="$2"; shift ;;
        --chip)
            CHIP="$2"; shift ;;
        --sdk)
            SDK_PATH="$2"; shift ;;
        --nvidia)
            ENABLE_NVIDIA=true ;;
        --openvino)
            ENABLE_OPENVINO=true ;;
        --python)
            ENABLE_PYTHON=true ;;
        --release)
            BUILD_TYPE="Release" ;;
        -h|--help)
            print_usage; exit 0 ;;
        *)
            echo -e "${RED}Unknown argument: $1${NC}"; print_usage; exit 1 ;;
    esac
    shift
done

if [ -z "$COMMAND" ]; then
    print_usage
    exit 1
fi

case "$COMMAND" in
    cpp)          build_cpp ;;
    test)         build_test ;;
    android)      build_android ;;
    android-test) build_android_test ;;
    android-app)  build_android_app ;;
    linux)        build_linux ;;
    qnx)          build_qnx ;;
    linux-x86)    build_linux_x86 ;;
    windows)      build_windows ;;
    clean)        do_clean ;;
esac
