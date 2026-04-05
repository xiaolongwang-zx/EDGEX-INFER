#!/bin/bash
# ============================================================
# EdgeX-Infer 本机环境安装 + 编译验证脚本（纯 C++）
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log()  { echo -e "${GREEN}[EdgeX]${NC} $1"; }
warn() { echo -e "${YELLOW}[EdgeX]${NC} $1"; }
err()  { echo -e "${RED}[EdgeX]${NC} $1"; }

print_usage() {
    echo "Usage: ./setup_and_verify.sh <command>"
    echo ""
    echo "Commands:"
    echo "  all       Run all steps (install + build + test)"
    echo "  install   Install MSYS2 MinGW deps (GCC + CMake + OpenCV)"
    echo "  models    Download ONNX models via ultralytics/torch"
    echo "  build     Build C++ core library + examples + unit tests"
    echo "  test      Run C++ unit tests (ctest)"
    echo "  verify    Build + run demo_pipeline locally (CPU backend)"
    echo "  status    Check environment status"
}

# ============================================================
# Step 1: Install MSYS2 MinGW toolchain + OpenCV C++
# ============================================================
install_msys2_deps() {
    log "Step 1: Installing MSYS2 MinGW packages..."

    PACMAN="/c/msys64/usr/bin/pacman.exe"
    if [ ! -f "$PACMAN" ]; then
        err "MSYS2 not found. Install via: winget install MSYS2.MSYS2"
        exit 1
    fi

    # Remove stale lock if present
    rm -f /c/msys64/var/lib/pacman/db.lck

    $PACMAN -Sy --noconfirm \
        mingw-w64-x86_64-gcc \
        mingw-w64-x86_64-cmake \
        mingw-w64-x86_64-make \
        mingw-w64-x86_64-ninja \
        mingw-w64-x86_64-opencv

    log "MinGW GCC + OpenCV installed."
}

# ============================================================
# Step 2: Download ONNX models
# ============================================================
download_models() {
    log "Step 2: Downloading ONNX models..."

    MODEL_DIR="$PROJECT_ROOT/models"
    mkdir -p "$MODEL_DIR"

    # YOLOv8n via ultralytics
    if [ ! -f "$MODEL_DIR/yolov8n.onnx" ]; then
        log "  Downloading YOLOv8n..."
        pip install ultralytics -q && \
        python -c "
from ultralytics import YOLO
import shutil, os
YOLO('yolov8n.pt').export(format='onnx', imgsz=640)
shutil.move('yolov8n.onnx', '$MODEL_DIR/yolov8n.onnx')
" && log "  YOLOv8n OK" || warn "  YOLOv8n failed"
    else
        log "  YOLOv8n already exists"
    fi

    # MobileNetV2 from ONNX Model Zoo
    if [ ! -f "$MODEL_DIR/mobilenetv2.onnx" ]; then
        log "  Downloading MobileNetV2..."
        python -c "
import urllib.request
urllib.request.urlretrieve(
    'https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx',
    '$MODEL_DIR/mobilenetv2.onnx')
" && log "  MobileNetV2 OK" || warn "  MobileNetV2 failed"
    else
        log "  MobileNetV2 already exists"
    fi

    # DeepLabV3 via PyTorch export
    if [ ! -f "$MODEL_DIR/deeplabv3.onnx" ]; then
        log "  Exporting DeepLabV3..."
        python -c "
import torch
m = torch.hub.load('pytorch/vision:v0.10.0','deeplabv3_mobilenet_v3_large',pretrained=True)
m.eval()
torch.onnx.export(m, torch.randn(1,3,512,512), '$MODEL_DIR/deeplabv3.onnx', opset_version=12)
" && log "  DeepLabV3 OK" || warn "  DeepLabV3 failed"
    else
        log "  DeepLabV3 already exists"
    fi

    # COCO labels
    if [ ! -f "$MODEL_DIR/coco_labels.txt" ]; then
        cat > "$MODEL_DIR/coco_labels.txt" << 'EOF'
person
bicycle
car
motorcycle
airplane
bus
train
truck
boat
traffic light
fire hydrant
stop sign
parking meter
bench
bird
cat
dog
horse
sheep
cow
elephant
bear
zebra
giraffe
backpack
umbrella
handbag
tie
suitcase
frisbee
skis
snowboard
sports ball
kite
baseball bat
baseball glove
skateboard
surfboard
tennis racket
bottle
wine glass
cup
fork
knife
spoon
bowl
banana
apple
sandwich
orange
broccoli
carrot
hot dog
pizza
donut
cake
chair
couch
potted plant
bed
dining table
toilet
tv
laptop
mouse
remote
keyboard
cell phone
microwave
oven
toaster
sink
refrigerator
book
clock
vase
scissors
teddy bear
hair drier
toothbrush
EOF
        log "  COCO labels written"
    fi

    log "Models ready: $MODEL_DIR"
}

# ============================================================
# Step 3: Build C++ (tests + examples)
# ============================================================
build_cpp() {
    log "Step 3: Building C++ (tests + examples)..."

    export PATH="/c/msys64/mingw64/bin:$PATH"

    if ! command -v g++ &>/dev/null; then
        err "g++ not found. Run: ./setup_and_verify.sh install"
        exit 1
    fi

    log "  GCC:   $(g++ --version | head -1)"
    log "  CMake: $(cmake --version | head -1)"

    cd "$PROJECT_ROOT"
    mkdir -p build && cd build

    cmake .. \
        -G "MinGW Makefiles" \
        -DEDGEX_BUILD_TESTS=ON \
        -DEDGEX_BUILD_EXAMPLES=ON \
        -DCMAKE_BUILD_TYPE=Release

    cmake --build . -j "$(nproc 2>/dev/null || echo 4)"
    log "Build complete: $PROJECT_ROOT/build"
}

# ============================================================
# Step 4: Run C++ unit tests
# ============================================================
run_tests() {
    log "Step 4: Running C++ unit tests..."
    export PATH="/c/msys64/mingw64/bin:$PATH"

    cd "$PROJECT_ROOT/build"
    ctest --output-on-failure
    log "All tests passed."
}

# ============================================================
# Step 5: Local end-to-end verify (CPU backend)
# Run demo_pipeline locally, output visualization images
# ============================================================
run_verify() {
    log "Step 5: Local end-to-end verification (CPU backend)..."
    export PATH="/c/msys64/mingw64/bin:$PATH"

    BINARY=""
    for candidate in \
        "$PROJECT_ROOT/build/examples/demo_pipeline.exe" \
        "$PROJECT_ROOT/build/examples/demo_pipeline" \
        "$PROJECT_ROOT/build/examples/Release/demo_pipeline.exe"; do
        [ -f "$candidate" ] && BINARY="$candidate" && break
    done

    if [ -z "$BINARY" ]; then
        err "demo_pipeline not found. Run: ./setup_and_verify.sh build"
        exit 1
    fi

    MODEL_DIR="$PROJECT_ROOT/models"
    RESULT_DIR="$PROJECT_ROOT/results/cpu_verify"
    mkdir -p "$RESULT_DIR"

    # Check models
    DET="$MODEL_DIR/yolov8n.onnx"
    CLS="$MODEL_DIR/mobilenetv2.onnx"
    SEG="$MODEL_DIR/deeplabv3.onnx"

    for f in "$DET" "$CLS" "$SEG"; do
        [ ! -f "$f" ] && warn "Missing: $f"
    done

    # Use first available image or generate one
    TEST_IMG="$RESULT_DIR/test_input.jpg"
    if ls "$MODEL_DIR"/*.jpg &>/dev/null 2>&1; then
        TEST_IMG=$(ls "$MODEL_DIR"/*.jpg | head -1)
    else
        # Generate synthetic test image using C++ (OpenCV)
        cat > /tmp/gen_test_img.cpp << 'CPPEOF'
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
int main(int argc, char* argv[]) {
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(128,128,128));
    cv::rectangle(img, {50,50}, {200,300}, {0,0,255}, -1);
    cv::rectangle(img, {300,100}, {500,350}, {0,255,0}, -1);
    cv::circle(img, {400,200}, 80, {255,0,0}, -1);
    cv::putText(img, "EdgeX Test", {180,430},
                cv::FONT_HERSHEY_SIMPLEX, 1, {255,255,255}, 2);
    cv::imwrite(argv[1], img);
    return 0;
}
CPPEOF
        g++ /tmp/gen_test_img.cpp -o /tmp/gen_test_img \
            $(pkg-config --cflags --libs opencv4 2>/dev/null || \
              echo "-I/c/msys64/mingw64/include/opencv4 -lopencv_core -lopencv_imgcodecs -lopencv_imgproc") \
            2>/dev/null && /tmp/gen_test_img "$TEST_IMG" && \
            log "  Generated test image: $TEST_IMG" || \
            warn "  Could not generate test image. Provide a real image in models/"
    fi

    log "  Running: demo_pipeline"
    log "    det:    $DET"
    log "    cls:    $CLS"
    log "    seg:    $SEG"
    log "    image:  $TEST_IMG"
    log "    output: $RESULT_DIR"

    "$BINARY" "$DET" "$CLS" "$SEG" "$TEST_IMG" "$RESULT_DIR" cpu

    log ""
    log "Results in: $RESULT_DIR"
    for img in vis_detection.jpg vis_classification.jpg vis_segmentation.jpg dashboard.jpg; do
        [ -f "$RESULT_DIR/$img" ] && log "  OK: $img" || warn "  Missing: $img"
    done
}

# ============================================================
# Status check
# ============================================================
check_status() {
    log "Environment status:"
    export PATH="/c/msys64/mingw64/bin:$PATH"
    echo -n "  CMake:    "; cmake --version 2>/dev/null | head -1 || echo "NOT FOUND"
    echo -n "  GCC:      "; g++ --version 2>/dev/null | head -1 || echo "NOT FOUND"
    echo -n "  MSYS2:    "; [ -d /c/msys64 ] && echo "Installed" || echo "NOT FOUND"
    echo -n "  OpenCV:   "
    pkg-config --modversion opencv4 2>/dev/null || \
    pkg-config --modversion opencv 2>/dev/null || \
    (ls /c/msys64/mingw64/lib/libopencv_core* &>/dev/null && echo "Found (MSYS2)") || \
    echo "NOT FOUND"
    echo -n "  Models:   "; ls "$PROJECT_ROOT/models/"*.onnx 2>/dev/null | wc -l | tr -d ' '; echo " ONNX files"
    echo -n "  Binary:   "
    for b in "$PROJECT_ROOT/build/examples/demo_pipeline.exe" \
              "$PROJECT_ROOT/build/examples/demo_pipeline"; do
        [ -f "$b" ] && echo "$b" && break
    done || echo "NOT BUILT"
}

# ============================================================
# Main
# ============================================================
case "${1:-}" in
    all)     install_msys2_deps; download_models; build_cpp; run_tests; run_verify ;;
    install) install_msys2_deps ;;
    models)  download_models ;;
    build)   build_cpp ;;
    test)    run_tests ;;
    verify)  run_verify ;;
    status)  check_status ;;
    *)       print_usage ;;
esac
