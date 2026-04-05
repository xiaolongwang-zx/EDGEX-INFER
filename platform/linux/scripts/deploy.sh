#!/bin/bash
# Deploy EdgeX-Infer to embedded Linux device via SSH/ADB
set -e

print_usage() {
    echo "Usage: ./deploy.sh [options]"
    echo ""
    echo "Options:"
    echo "  --host <user@ip>     SSH target (e.g. root@192.168.1.100)"
    echo "  --adb                Deploy via ADB (for Android-based Linux)"
    echo "  --build <dir>        Build directory (default: ../build)"
    echo "  --dest <path>        Remote install path (default: /opt/edgex)"
    echo "  --model <dir>        Local model directory to deploy"
    echo ""
    echo "Examples:"
    echo "  ./deploy.sh --host root@192.168.1.100 --model ../../models"
    echo "  ./deploy.sh --adb --build ../build-rk3588"
}

HOST=""
USE_ADB=false
BUILD_DIR="$(dirname "$0")/../build"
DEST="/opt/edgex"
MODEL_DIR=""

while [ $# -gt 0 ]; do
    case "$1" in
        --host)   HOST="$2"; shift ;;
        --adb)    USE_ADB=true ;;
        --build)  BUILD_DIR="$2"; shift ;;
        --dest)   DEST="$2"; shift ;;
        --model)  MODEL_DIR="$2"; shift ;;
        -h|--help) print_usage; exit 0 ;;
        *)        echo "Unknown: $1"; exit 1 ;;
    esac
    shift
done

if [ -z "$HOST" ] && [ "$USE_ADB" = false ]; then
    echo "Error: specify --host or --adb"
    print_usage
    exit 1
fi

deploy_file() {
    local src="$1" dst="$2"
    if [ "$USE_ADB" = true ]; then
        adb push "$src" "$dst"
    else
        scp -r "$src" "$HOST:$dst"
    fi
}

run_remote() {
    if [ "$USE_ADB" = true ]; then
        adb shell "$@"
    else
        ssh "$HOST" "$@"
    fi
}

echo "[EdgeX] Creating remote directory: $DEST"
run_remote "mkdir -p $DEST/lib $DEST/bin $DEST/models"

echo "[EdgeX] Deploying libraries..."
deploy_file "$BUILD_DIR/libedgex.so" "$DEST/lib/"

echo "[EdgeX] Deploying executables..."
for bin in demo_camera demo_pipeline; do
    if [ -f "$BUILD_DIR/$bin" ]; then
        deploy_file "$BUILD_DIR/$bin" "$DEST/bin/"
    fi
done

if [ -n "$MODEL_DIR" ] && [ -d "$MODEL_DIR" ]; then
    echo "[EdgeX] Deploying models..."
    deploy_file "$MODEL_DIR/"* "$DEST/models/"
fi

echo "[EdgeX] Setting LD_LIBRARY_PATH..."
run_remote "echo 'export LD_LIBRARY_PATH=$DEST/lib:\$LD_LIBRARY_PATH' > $DEST/env.sh"

echo "[EdgeX] Deploy complete."
echo "  On device: source $DEST/env.sh && $DEST/bin/demo_camera $DEST/models/yolov8n.onnx 0"
