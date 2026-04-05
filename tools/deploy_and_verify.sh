#!/bin/bash
# ============================================================
# EdgeX-Infer 一键上板部署验证脚本（纯 C++）
# 流程：
#   1. 交叉编译 C++ demo_pipeline
#   2. 推送 binary + models + 测试图片到设备
#   3. 板端运行 C++ 推理 + 可视化（直接生成 jpg）
#   4. 拉取可视化图片到本机查看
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
    echo "Usage: ./deploy_and_verify.sh [options]"
    echo ""
    echo "Options:"
    echo "  --chip <name>        Target: rk3588 | jetson | horizon | generic-aarch64 | armhf"
    echo "  --host <user@ip>     SSH target (e.g. root@192.168.1.100)"
    echo "  --opencv <path>      Cross-compiled OpenCV path"
    echo "  --sdk <path>         Chip SDK path (RKNN/BPU/SNPE)"
    echo "  --model-dir <path>   Local model directory (default: PROJECT_ROOT/models)"
    echo "  --test-image <path>  Test image (default: auto-generate via C++)"
    echo "  --dest <path>        Remote install path (default: /opt/edgex)"
    echo "  --skip-build         Skip compilation, only deploy and verify"
    echo "  --skip-deploy        Skip deploy, only run inference and pull results"
    echo ""
    echo "Examples:"
    echo "  ./deploy_and_verify.sh --chip rk3588 --host root@192.168.1.100 \\"
    echo "      --opencv /opt/opencv-aarch64 --sdk /opt/rknn-toolkit2/rknpu2"
    echo ""
    echo "  ./deploy_and_verify.sh --chip jetson --host user@jetson.local \\"
    echo "      --opencv /opt/opencv-jetson"
}

CHIP=""
HOST=""
OPENCV_DIR=""
SDK_PATH=""
MODEL_DIR="$PROJECT_ROOT/models"
TEST_IMAGE=""
DEST="/opt/edgex"
SKIP_BUILD=false
SKIP_DEPLOY=false

while [ $# -gt 0 ]; do
    case "$1" in
        --chip)        CHIP="$2"; shift ;;
        --host)        HOST="$2"; shift ;;
        --opencv)      OPENCV_DIR="$2"; shift ;;
        --sdk)         SDK_PATH="$2"; shift ;;
        --model-dir)   MODEL_DIR="$2"; shift ;;
        --test-image)  TEST_IMAGE="$2"; shift ;;
        --dest)        DEST="$2"; shift ;;
        --skip-build)  SKIP_BUILD=true ;;
        --skip-deploy) SKIP_DEPLOY=true ;;
        -h|--help)     print_usage; exit 0 ;;
        *)             err "Unknown: $1"; exit 1 ;;
    esac
    shift
done

[ -z "$CHIP" ] && { err "--chip is required"; print_usage; exit 1; }
[ -z "$HOST" ] && { err "--host is required"; print_usage; exit 1; }

BUILD_DIR="$PROJECT_ROOT/platform/linux/build-$CHIP"
RESULT_DIR="$PROJECT_ROOT/results/$CHIP-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_DIR"

# Determine backend name from chip
BACKEND_NAME="cpu"
case "$CHIP" in
    rk3588)          BACKEND_NAME="rockchip" ;;
    jetson)          BACKEND_NAME="nvidia" ;;
    horizon)         BACKEND_NAME="horizon" ;;
    qualcomm)        BACKEND_NAME="qualcomm" ;;
    blacksesame)     BACKEND_NAME="blacksesame" ;;
esac

# ============================================================
# Step 1: Cross-compile
# ============================================================
if [ "$SKIP_BUILD" = false ]; then
    log "Step 1: Cross-compiling for $CHIP..."

    BUILD_ARGS="--chip $CHIP --release"
    [ -n "$OPENCV_DIR" ] && BUILD_ARGS="$BUILD_ARGS --opencv $OPENCV_DIR"
    [ -n "$SDK_PATH" ]   && BUILD_ARGS="$BUILD_ARGS --sdk $SDK_PATH"

    bash "$PROJECT_ROOT/platform/linux/scripts/build.sh" $BUILD_ARGS
    log "Build complete: $BUILD_DIR"
else
    log "Step 1: Skipping build"
    [ ! -d "$BUILD_DIR" ] && { err "Build dir not found: $BUILD_DIR"; exit 1; }
fi

# ============================================================
# Step 2: Generate test image (C++ on device, or use provided)
# ============================================================
if [ -z "$TEST_IMAGE" ]; then
    # Use a real image if available in models dir, else use a sample
    if ls "$MODEL_DIR"/*.jpg &>/dev/null 2>&1; then
        TEST_IMAGE=$(ls "$MODEL_DIR"/*.jpg | head -1)
        log "Step 2: Using test image: $TEST_IMAGE"
    elif ls "$MODEL_DIR"/*.png &>/dev/null 2>&1; then
        TEST_IMAGE=$(ls "$MODEL_DIR"/*.png | head -1)
        log "Step 2: Using test image: $TEST_IMAGE"
    else
        # Generate a synthetic test image using C++ demo_generate_image if available
        # Otherwise create a minimal valid JPEG via shell
        TEST_IMAGE="$RESULT_DIR/test_input.jpg"
        log "Step 2: No test image found, generating synthetic image on device after deploy"
        TEST_IMAGE=""  # will be generated on device
    fi
fi

# ============================================================
# Step 3: Deploy to device
# ============================================================
if [ "$SKIP_DEPLOY" = false ]; then
    log "Step 3: Deploying to $HOST:$DEST ..."

    ssh "$HOST" "mkdir -p $DEST/lib $DEST/bin $DEST/models $DEST/results"

    # Libraries
    for lib in "$BUILD_DIR"/libedgex*.so*; do
        [ -f "$lib" ] && scp "$lib" "$HOST:$DEST/lib/"
    done

    # Executables
    for bin in demo_pipeline demo_camera; do
        [ -f "$BUILD_DIR/$bin" ] && scp "$BUILD_DIR/$bin" "$HOST:$DEST/bin/" && \
            ssh "$HOST" "chmod +x $DEST/bin/$bin"
    done

    # Models (chip-specific format first, fallback to onnx)
    if [ -d "$MODEL_DIR" ]; then
        case "$CHIP" in
            rk3588)   scp "$MODEL_DIR"/*.rknn "$HOST:$DEST/models/" 2>/dev/null || true ;;
            jetson)   scp "$MODEL_DIR"/*.engine "$HOST:$DEST/models/" 2>/dev/null || true ;;
            horizon)  scp "$MODEL_DIR"/*.bin "$HOST:$DEST/models/" 2>/dev/null || true ;;
            qualcomm) scp "$MODEL_DIR"/*.dlc "$HOST:$DEST/models/" 2>/dev/null || true ;;
        esac
        # Always push ONNX as fallback
        scp "$MODEL_DIR"/*.onnx "$HOST:$DEST/models/" 2>/dev/null || true
        scp "$MODEL_DIR"/*.txt  "$HOST:$DEST/models/" 2>/dev/null || true
    fi

    # Test image
    if [ -n "$TEST_IMAGE" ] && [ -f "$TEST_IMAGE" ]; then
        scp "$TEST_IMAGE" "$HOST:$DEST/test_input.jpg"
    else
        # Generate synthetic test image on device using OpenCV
        ssh "$HOST" "cat > /tmp/gen_img.cpp << 'CPPEOF'
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
int main() {
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(128,128,128));
    cv::rectangle(img, {50,50}, {200,300}, {0,0,255}, -1);
    cv::rectangle(img, {300,100}, {500,350}, {0,255,0}, -1);
    cv::circle(img, {400,200}, 80, {255,0,0}, -1);
    cv::putText(img, \"EdgeX Test\", {180,430}, cv::FONT_HERSHEY_SIMPLEX, 1, {255,255,255}, 2);
    cv::imwrite(\"/opt/edgex/test_input.jpg\", img);
}
CPPEOF
g++ /tmp/gen_img.cpp -o /tmp/gen_img \$(pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv) && /tmp/gen_img && echo 'Test image generated'" 2>/dev/null || \
        warn "Could not generate test image on device. Provide --test-image manually."
    fi

    # LD_LIBRARY_PATH env script
    ssh "$HOST" "printf 'export LD_LIBRARY_PATH=%s/lib:\$LD_LIBRARY_PATH\nexport PATH=%s/bin:\$PATH\n' $DEST $DEST > $DEST/env.sh"

    log "Deploy complete."
fi

# ============================================================
# Step 4: Run C++ inference + visualization on device
# ============================================================
log "Step 4: Running C++ inference on device ($BACKEND_NAME backend)..."

# Determine model filenames based on chip
case "$CHIP" in
    rk3588)
        DET_MODEL="$DEST/models/yolov8n.rknn"
        CLS_MODEL="$DEST/models/mobilenetv2.rknn"
        SEG_MODEL="$DEST/models/deeplabv3.rknn"
        ;;
    jetson)
        DET_MODEL="$DEST/models/yolov8n.engine"
        CLS_MODEL="$DEST/models/mobilenetv2.engine"
        SEG_MODEL="$DEST/models/deeplabv3.engine"
        ;;
    horizon)
        DET_MODEL="$DEST/models/yolov8n.bin"
        CLS_MODEL="$DEST/models/mobilenetv2.bin"
        SEG_MODEL="$DEST/models/deeplabv3.bin"
        ;;
    *)
        DET_MODEL="$DEST/models/yolov8n.onnx"
        CLS_MODEL="$DEST/models/mobilenetv2.onnx"
        SEG_MODEL="$DEST/models/deeplabv3.onnx"
        ;;
esac

INFERENCE_LOG=$(ssh "$HOST" "
    source $DEST/env.sh
    mkdir -p $DEST/results
    $DEST/bin/demo_pipeline \
        $DET_MODEL \
        $CLS_MODEL \
        $SEG_MODEL \
        $DEST/test_input.jpg \
        $DEST/results \
        $BACKEND_NAME 2>&1
" || echo "INFERENCE_FAILED")

echo "$INFERENCE_LOG" | tee "$RESULT_DIR/inference_log.txt"

if echo "$INFERENCE_LOG" | grep -q "INFERENCE_FAILED"; then
    err "Inference failed. Check $RESULT_DIR/inference_log.txt"
    exit 1
fi

# ============================================================
# Step 5: Pull visualization images from device
# ============================================================
log "Step 5: Pulling visualization images from device..."

for img in vis_detection.jpg vis_classification.jpg vis_segmentation.jpg dashboard.jpg; do
    scp "$HOST:$DEST/results/$img" "$RESULT_DIR/$img" 2>/dev/null && \
        log "  Pulled: $img" || warn "  Not found: $img"
done

# Also pull test input for reference
scp "$HOST:$DEST/test_input.jpg" "$RESULT_DIR/test_input.jpg" 2>/dev/null || true

# ============================================================
# Step 6: Report
# ============================================================
cat > "$RESULT_DIR/report.txt" << EOF
EdgeX-Infer Deployment Verification Report
==========================================
Date:     $(date)
Chip:     $CHIP
Backend:  $BACKEND_NAME
Device:   $HOST
Dest:     $DEST

Inference Log:
$INFERENCE_LOG

Files pulled:
$(ls -la "$RESULT_DIR"/*.jpg 2>/dev/null)
EOF

log "=========================================="
log "Done. Results: $RESULT_DIR"
log ""
log "  test_input.jpg         — Input image"
log "  vis_detection.jpg      — Detection boxes (C++ rendered)"
log "  vis_classification.jpg — Classification top-5 (C++ rendered)"
log "  vis_segmentation.jpg   — Segmentation mask (C++ rendered)"
log "  dashboard.jpg          — Combined 2x2 (C++ rendered)"
log "  inference_log.txt      — Board inference log"
log "  report.txt             — Full report"
