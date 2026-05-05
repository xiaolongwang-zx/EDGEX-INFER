<p align="center">
  <img src="docs/banner.svg" alt="EdgeX-Infer" width="100%"/>
</p>

<h3 align="center">Heterogeneous Edge AI Inference Framework</h3>
<p align="center"><i>One SDK · Multiple chips · Production-ready</i></p>

<p align="center">
  <code>C++17</code>&ensp;·&ensp;<code>CMake ≥ 3.14</code>&ensp;·&ensp;<code>7 Backends</code>&ensp;·&ensp;<code>7 Tasks</code>&ensp;·&ensp;<code>6 Platforms</code>&ensp;·&ensp;<code>Apache-2.0</code>
</p>

<p align="center">
  <a href="docs/architecture.md">&#x1F3D7;&#xFE0F; Architecture</a>&ensp;|&ensp;<a href="docs/build_readme.md">&#x1F528; Build Guide</a>&ensp;|&ensp;<a href="docs/android/object_detection.md">&#x1F4F2; Android</a>
</p>

---

EdgeX-Infer unifies heterogeneous AI chip runtimes behind a **single task-level C++ SDK** — from model loading to on-device visualization — so the same code runs across Qualcomm, NVIDIA, Rockchip, Intel, and more.

> **Not** another inference runtime. A **deployment engineering layer** that sits *above* vendor runtimes and turns model demos into reproducible, multi-chip production deliveries.

## &#x2728; Highlights

&#x1F50C; **Plug-in backends** — register new chips via a single macro (`EDGEX_REGISTER_BACKEND`)

&#x1F3AF; **Task-level API** — get `DetectionResult` / `ClassificationResult`, not raw tensors

&#x1F4F1; **Multi-platform** — C++, Android Kotlin, Python, Linux ARM, Windows, QNX from one codebase

&#x1F3ED; **Production toolchain** — convert &#x2192; benchmark &#x2192; validate &#x2192; release gate *(building)*

&#x26A1; **Lightweight core** — header-only utilities, single `libedgex_core` library

## &#x1F9E9; Architecture

```
┌─────────────────────────────────────────────────────────┐
│  SDK          C++ / Android JNI / Python binding         │
├─────────────────────────────────────────────────────────┤
│  Task API     Detect │ Classify │ Segment │ Track │ ... │
├─────────────────────────────────────────────────────────┤
│  Core         IEngine • ITask • TensorBuffer • Registry  │
├─────────────────────────────────────────────────────────┤
│  Backend      CPU │ OpenVINO │ NVIDIA │ RKNN │ QNN │ ...│
└─────────────────────────────────────────────────────────┘
```

## &#x1F50C; Backend Support

| Backend | Chip | Status |
|:--------|:-----|:------:|
| CPU (OpenCV DNN) | Any | &#x2705; Verified |
| OpenVINO | Intel CPU / iGPU | &#x2705; Verified |
| NVIDIA CUDA | dGPU / Jetson | &#x2705; Baseline |
| RKNN | RK3588 / RK3576 | &#x1F527; Building |
| QNN / SNPE | Snapdragon | &#x1F527; Building |
| Horizon BPU | J5 / J6 | &#x1F527; Building |
| Black Sesame NPU | A1000 | &#x1F527; Building |

> Adding a new backend? Implement `IEngine`, register with one line:
> ```cpp
> EDGEX_REGISTER_BACKEND(BackendType::kMyChip, MyChipEngine);
> ```

## &#x1F3AF; Task API

| Task | Result Type | Status |
|:-----|:------------|:------:|
| Object Detection | `DetectionResult` &#x2192; bounding boxes | &#x2705; |
| Classification | `ClassificationResult` &#x2192; top-K classes | &#x2705; |
| Semantic Segmentation | `SegmentationResult` &#x2192; pixel mask | &#x2705; |
| Instance Segmentation | `InstanceSegResult` &#x2192; instance masks | &#x2705; CPU |
| Object Tracking | `TrackingResult` &#x2192; tracked objects | &#x2705; CPU |
| OCR | `OCRResult` &#x2192; text blocks | &#x2705; CPU |
| Foundation Models | SAM / DINO / VGGT | &#x1F527; |

```cpp
// 5 lines — detect objects on any backend
auto task = edgex::CreateTask(edgex::TaskType::kDetection);
task->Init(config);
std::shared_ptr<edgex::BaseResult> result;
task->Process(image, result);
auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
```

## &#x1F4F1; Platform Support

| Platform | Interface | Status |
|:---------|:----------|:------:|
| Linux x86 | C++ / Python | &#x2705; |
| Windows | C++ | &#x2705; |
| Android | Kotlin SDK + JNI | &#x2705; |
| Linux ARM | C++ (cross-compile) | &#x2705; |
| QNX | C++ (cross-compile) | &#x1F527; |
| macOS | C++ | &#x1F527; |

## &#x1F680; Quick Start

**Prerequisites:** CMake &#x2265; 3.14 &#xB7; C++17 compiler &#xB7; OpenCV &#x2265; 4.0

```bash
# Build
mkdir build && cd build
cmake .. -DEDGEX_BUILD_EXAMPLES=ON
cmake --build . -j$(nproc)

# Run detection
./examples/demo_detection \
  ../models/detection/yolov8n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolov8n/cpu/bus_result.jpg

# Run newer YOLO detection exports on the CPU backend
./examples/demo_detection \
  ../models/detection/yolo11n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolo11n/cpu/bus_result.jpg

./examples/demo_detection \
  ../models/detection/yolo26n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/detection/yolo26n/cpu/bus_result.jpg

# Run full pipeline (detection + classification + segmentation)
./examples/demo_pipeline \
  ../models/detection/yolov8n/model.onnx \
  ../models/classification/mobilenetv2/model.onnx \
  ../models/segmentation/deeplabv3/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/pipeline/cpu/

# Run instance segmentation
./examples/demo_instance_segmentation \
  ../models/instance_segmentation/yolov8n_seg/model.onnx \
  ../testdata/instance_segmentation/bus.jpg \
  ../artifacts/instance_segmentation/yolov8n_seg/cpu/bus_result.jpg \
  ../models/instance_segmentation/yolov8n_seg/labels.txt

# Run YOLOE instance segmentation
./examples/demo_instance_segmentation \
  ../models/instance_segmentation/yoloe_26n_seg/model.onnx \
  ../testdata/instance_segmentation/bus.jpg \
  ../artifacts/instance_segmentation/yoloe_26n_seg/cpu/bus_result.jpg \
  ../models/instance_segmentation/yoloe_26n_seg/labels.txt

# Run OCR
./examples/demo_ocr \
  ../models/ocr/ppocrv3_crnn_en/det.onnx \
  ../models/ocr/ppocrv3_crnn_en/rec.onnx \
  ../testdata/ocr/ppocrv3_crnn_en/gsoc.jpg \
  ../models/ocr/ppocrv3_crnn_en/charset.txt \
  ../artifacts/ocr/ppocrv3_crnn_en/cpu/gsoc_result.jpg

# Run tracking with ByteTrack, BoT-SORT, or OC-SORT
./examples/demo_tracking \
  ../models/detection/yolov8n/model.onnx \
  ../testdata/detection/bus.jpg \
  ../artifacts/tracking/yolov8n/cpu/bus_bytetrack.jpg \
  none bytetrack cpu repeat=5
```

<details>
<summary>&#x1F527; <b>More build options</b></summary>

```bash
# Enable OpenVINO backend
cmake .. -DEDGEX_BACKEND_OPENVINO=ON -DEDGEX_OPENVINO_ROOT=/path/to/openvino

# Enable NVIDIA CUDA backend
cmake .. -DEDGEX_BACKEND_NVIDIA=ON

# Build & run tests
cmake .. -DEDGEX_BUILD_TESTS=ON && cmake --build . && ctest

# Unified build script
./build.sh cpp                                        # default build
./build.sh cpp --openvino                             # with OpenVINO
./build.sh android --opencv-android /path/to/sdk      # Android AAR
./build.sh linux --chip rk3588 --opencv /path/to/cv   # cross-compile
./build.sh test                                       # unit tests
```

</details>

<details>
<summary>&#x1F4F2; <b>On-device deployment</b></summary>

```bash
# Deploy to RK3588 board
./tools/deploy_and_verify.sh --chip rk3588 --host root@192.168.1.100 \
    --opencv /opt/opencv-aarch64 --sdk /opt/rknn

# Deploy to Jetson
./tools/deploy_and_verify.sh --chip jetson --host user@jetson.local \
    --opencv /opt/opencv-jetson
```

</details>

## &#x1F4C1; Project Structure

```
edgex-infer/
├── src/
│   ├── core/           # IEngine, ITask, Registry contracts
│   ├── backend/        # CPU, NVIDIA, OpenVINO engines
│   ├── task/           # Detection, Classification, Segmentation ...
│   └── common/         # Image, Tensor, Visualization utilities
├── platform/           # Android, Linux, Windows, QNX, Python
├── examples/           # C++ demos
├── tests/              # GTest unit tests
├── tools/              # convert, bench, validate, deploy scripts
├── manifests/          # Model & backend capability manifests
└── docs/               # Architecture, build guide, roadmap
```

## Model And Data Layout

Models, test inputs, and generated outputs are separated so every task follows
the same contract:

```text
models/<task>/<model>/                 # local model cache, large files ignored
testdata/<task>/<model>/               # small smoke-test inputs
artifacts/<task>/<model>/<backend>/    # generated results and reports
manifests/models/<task>/<model>.yaml   # paths, sha256, preprocessing, postprocess
```

Current CPU smoke assets:

| Task | Model Cache | Test Input | Output |
|:-----|:------------|:-----------|:-------|
| Detection | `models/detection/yolov8n/model.onnx` | `testdata/detection/bus.jpg` | `artifacts/detection/yolov8n/cpu/` |
| Detection | `models/detection/yolo11n/model.onnx` | `testdata/detection/bus.jpg` | `artifacts/detection/yolo11n/cpu/` |
| Detection | `models/detection/yolo26n/model.onnx` | `testdata/detection/bus.jpg` | `artifacts/detection/yolo26n/cpu/` |
| Tracking | `models/detection/yolov8n/model.onnx` | `testdata/detection/bus.jpg` | `artifacts/tracking/yolov8n/cpu/` |
| Classification | `models/classification/mobilenetv2/model.onnx` | `testdata/classification/test_input.jpg` | `artifacts/classification/mobilenetv2/cpu/` |
| Segmentation | `models/segmentation/deeplabv3/model.onnx` | `testdata/segmentation/test_input.jpg` | `artifacts/segmentation/deeplabv3/cpu/` |
| Instance Segmentation | `models/instance_segmentation/yolov8n_seg/model.onnx` | `testdata/instance_segmentation/bus.jpg` | `artifacts/instance_segmentation/yolov8n_seg/cpu/` |
| Instance Segmentation | `models/instance_segmentation/yoloe_26n_seg/model.onnx` | `testdata/instance_segmentation/bus.jpg` | `artifacts/instance_segmentation/yoloe_26n_seg/cpu/` |
| OCR | `models/ocr/ppocrv3_crnn_en/` | `testdata/ocr/ppocrv3_crnn_en/` | `artifacts/ocr/ppocrv3_crnn_en/cpu/` |

`models/` and generated `artifacts/` are local cache/output directories and are
ignored by git. Commit manifests and small `testdata/` files instead.

## Model Latency Benchmark

Model latency is maintained as an executable benchmark workflow.

```bash
# Inspect generated demo commands
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --dry-run

# Run one model benchmark
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolov8n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50

# Run the YOLO11 / YOLO26 CPU benchmark targets
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo11n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50

python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo26n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50

# Run the YOLOE CPU benchmark target
python tools/bench/run_benchmark.py \
  --task instance_segmentation \
  --model yoloe_26n_seg \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50

# Run one tracking algorithm benchmark
python tools/bench/run_benchmark.py \
  --task tracking \
  --model yolov8n \
  --algorithm bytetrack \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 3

# Run every registered model for one backend profile
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50
```

The runner records `Task::Process()` latency, generates raw reports under
`artifacts/benchmarks/`, updates `manifests/benchmarks/latency.json`, and
refreshes the readable matrix at `docs/benchmarks/latency_matrix.md`.

Full instructions are in `tools/bench/README.md`.

## &#x1F5FA;&#xFE0F; Roadmap

| Milestone | Target | Key Deliverables |
|:----------|:-------|:-----------------|
| **M1** &#x2014; Infrastructure | Week 1-4 | TensorRT backend, benchmark framework |
| **M2** &#x2014; Real delivery | Week 5-8 | RKNN backend, conversion pipeline |
| **M3** &#x2014; Release ready | Week 9-12 | Validation chain, v1.0 release gate |

## &#x1F310; EdgeX Ecosystem

| Repository | Purpose | Status |
|:-----------|:--------|:------:|
| **edgex-infer** | Core inference framework *(this repo)* | &#x1F7E2; Active |
| edgex-det | Detection algorithm collection | &#x1F4CB; Planned |
| edgex-seg | Segmentation algorithms | &#x1F4CB; Planned |
| edgex-track | Tracking algorithms | &#x1F4CB; Planned |
| edgex-ocr | OCR pipeline | &#x1F4CB; Planned |
| edgex-vlm | VLM / LLM edge deployment | &#x1F4CB; Planned |

## &#x1F4D6; Documentation

| Doc | Description |
|:----|:------------|
| [&#x1F3D7;&#xFE0F; Architecture](docs/architecture.md) | Module responsibilities, data flow, design contracts |
| [&#x1F528; Build Guide](docs/build_readme.md) | Build, test, deploy across all platforms |
| [Benchmarks](docs/benchmarks/latency_matrix.md) | Latency matrix by algorithm, model, backend, and hardware |
| [&#x1F4F2; Android Detection](docs/android/object_detection.md) | End-to-end Android integration guide |

## &#x1F4C4; License

This project is licensed under the [Apache License 2.0](LICENSE).
