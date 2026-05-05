# EdgeX-Infer Build And Verification Guide

This guide covers local builds, test execution, and CPU smoke verification with
the unified model/data layout.

## Requirements

| Dependency | Version | Purpose |
|:-----------|:--------|:--------|
| CMake | >= 3.14 | C++ build |
| C++ compiler | C++17 capable | Core library and examples |
| OpenCV | >= 4.0 with DNN | Image processing and CPU inference |
| GTest | fetched by CMake when tests are enabled | Unit tests |

On Windows with MSYS2/MinGW, make sure `C:\msys64\mingw64\bin` is in `PATH`
before building or running examples.

## Build

```bash
mkdir build
cd build
cmake .. -DEDGEX_BUILD_EXAMPLES=ON -DEDGEX_BUILD_TESTS=ON
cmake --build .
```

Build outputs include:

- `libedgex_core`
- `demo_detection`
- `demo_classification`
- `demo_segmentation`
- `demo_instance_segmentation`
- `demo_ocr`
- `demo_pipeline`
- `demo_pipeline_mt`

## Model And Data Layout

All task assets use the same layout:

```text
models/<task>/<model>/                 # local model cache, ignored by git
testdata/<task>/<model>/               # small smoke-test inputs
artifacts/<task>/<model>/<backend>/    # generated outputs, ignored by git
manifests/models/<task>/<model>.yaml   # model metadata and task parameters
```

Current CPU smoke assets:

| Task | Manifest | Model | Test Input |
|:-----|:---------|:------|:-----------|
| Detection | `manifests/models/detection/yolov8n.yaml` | `models/detection/yolov8n/model.onnx` | `testdata/detection/bus.jpg` |
| Detection | `manifests/models/detection/yolo11n.yaml` | `models/detection/yolo11n/model.onnx` | `testdata/detection/bus.jpg` |
| Detection | `manifests/models/detection/yolo26n.yaml` | `models/detection/yolo26n/model.onnx` | `testdata/detection/bus.jpg` |
| Classification | `manifests/models/classification/mobilenetv2.yaml` | `models/classification/mobilenetv2/model.onnx` | `testdata/classification/test_input.jpg` |
| Segmentation | `manifests/models/segmentation/deeplabv3.yaml` | `models/segmentation/deeplabv3/model.onnx` | `testdata/segmentation/test_input.jpg` |
| Instance Segmentation | `manifests/models/instance_segmentation/yolov8n_seg.yaml` | `models/instance_segmentation/yolov8n_seg/model.onnx` | `testdata/instance_segmentation/bus.jpg` |
| Instance Segmentation | `manifests/models/instance_segmentation/yoloe_26n_seg.yaml` | `models/instance_segmentation/yoloe_26n_seg/model.onnx` | `testdata/instance_segmentation/bus.jpg` |
| OCR | `manifests/models/ocr/ppocrv3_crnn_en.yaml` | `models/ocr/ppocrv3_crnn_en/` | `testdata/ocr/ppocrv3_crnn_en/` |

## CPU Smoke Verification

Run commands from the `build/` directory.

### Detection

```bash
./examples/demo_detection \
  ../models/detection/yolov8n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolov8n/cpu/bus_result.jpg

./examples/demo_detection \
  ../models/detection/yolo11n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolo11n/cpu/bus_result.jpg

./examples/demo_detection \
  ../models/detection/yolo26n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolo26n/cpu/bus_result.jpg
```

### Classification

```bash
./examples/demo_classification \
  ../models/classification/mobilenetv2/model.onnx \
  ../testdata/classification/test_input.jpg \
  cpu
```

### Segmentation

```bash
./examples/demo_segmentation \
  ../models/segmentation/deeplabv3/model.onnx \
  ../testdata/segmentation/test_input.jpg \
  ../artifacts/segmentation/deeplabv3/cpu/test_input_result.jpg
```

### Instance Segmentation

```bash
./examples/demo_instance_segmentation \
  ../models/instance_segmentation/yolov8n_seg/model.onnx \
  ../testdata/instance_segmentation/bus.jpg \
  ../artifacts/instance_segmentation/yolov8n_seg/cpu/bus_result.jpg \
  ../models/instance_segmentation/yolov8n_seg/labels.txt

./examples/demo_instance_segmentation \
  ../models/instance_segmentation/yoloe_26n_seg/model.onnx \
  ../testdata/instance_segmentation/bus.jpg \
  ../artifacts/instance_segmentation/yoloe_26n_seg/cpu/bus_result.jpg \
  ../models/instance_segmentation/yoloe_26n_seg/labels.txt
```

### OCR

```bash
./examples/demo_ocr \
  ../models/ocr/ppocrv3_crnn_en/det.onnx \
  ../models/ocr/ppocrv3_crnn_en/rec.onnx \
  ../testdata/ocr/ppocrv3_crnn_en/gsoc.jpg \
  ../models/ocr/ppocrv3_crnn_en/charset.txt \
  ../artifacts/ocr/ppocrv3_crnn_en/cpu/gsoc_result.jpg
```

### Pipeline

```bash
./examples/demo_pipeline \
  ../models/detection/yolov8n/model.onnx \
  ../models/classification/mobilenetv2/model.onnx \
  ../models/segmentation/deeplabv3/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/pipeline/cpu/
```

## Tests

```bash
ctest --test-dir build --output-on-failure --timeout 30
```

Current suites:

| Suite | Coverage |
|:------|:---------|
| ImageUtils | Letterbox, NMS, layout helpers |
| BackendRegistry | backend registration and factory |
| Detection | Ultralytics YOLO center/end-to-end post-process |
| Classification | softmax and top-k |
| Segmentation | argmax mask post-process and instance task registration |
| OCR | OCR task registration and CTC decode behavior |
| Pipeline | scheduler behavior |

## Model Latency Benchmark

Latency benchmark uses the C++ demo binaries under `build/examples/`.
Build examples first, then run the benchmark runner from the repository root.

The measured latency is `Task::Process()` latency:

```text
preprocess + backend inference + postprocess
```

Inspect commands without running inference:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --dry-run
```

Run one model:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolov8n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "cpu release benchmark"
```

Run the YOLO11, YOLO26, and YOLOE CPU benchmark targets:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo11n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "YOLO11 cpu release benchmark"

python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo26n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "YOLO26 cpu release benchmark"

python tools/bench/run_benchmark.py \
  --task instance_segmentation \
  --model yoloe_26n_seg \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "YOLOE cpu release benchmark"
```

Run all registered benchmark targets for one backend:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50
```

The runner writes raw reports under:

```text
artifacts/benchmarks/<task>/<model>/<backend>/<timestamp>/report.json
```

It also updates:

```text
manifests/benchmarks/latency.json
docs/benchmarks/latency_matrix.md
```

Use `--no-update-registry` when you want only raw reports. Use
`tools/bench/latency_registry.py add` to import measurements collected on
external hardware.

See `tools/bench/README.md` for the full benchmark workflow.

## Other Build Entrypoints

```bash
./build.sh cpp
./build.sh test
./build.sh android --opencv-android /path/to/OpenCV-android-sdk
./build.sh linux --chip generic-aarch64 --opencv /path/to/opencv-aarch64
./build.sh windows
```

Android demo models should be copied into
`platform/android/examples/src/main/assets/models/` for packaging.

## Troubleshooting

- OpenCV not found: pass `--opencv /path/to/opencv/build` or set `OpenCV_DIR`.
- GTest download timeout: configure with
  `-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/path/to/googletest`.
- A task fails to initialize: check that the model path matches the task type.
- Windows MinGW compile exits without diagnostics: ensure
  `C:\msys64\mingw64\bin` is in `PATH` so GCC can find its runtime DLLs.
