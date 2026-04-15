<p align="center">
  <img src="docs/banner.svg" alt="EdgeX-Infer" width="100%"/>
</p>

<h3 align="center">Heterogeneous Edge AI Inference Framework</h3>
<p align="center"><i>One SDK · Multiple chips · Production-ready</i></p>

<p align="center">
  <code>C++17</code>&ensp;·&ensp;<code>CMake ≥ 3.14</code>&ensp;·&ensp;<code>7 Backends</code>&ensp;·&ensp;<code>7 Tasks</code>&ensp;·&ensp;<code>6 Platforms</code>&ensp;·&ensp;<code>CC BY-NC 4.0</code>
</p>

<p align="center">
  <a href="docs/architecture.md">&#x1F3D7;&#xFE0F; Architecture</a>&ensp;|&ensp;<a href="docs/build_readme.md">&#x1F528; Build Guide</a>&ensp;|&ensp;<a href="docs/project_strategy_and_roadmap.md">&#x1F5FA;&#xFE0F; Roadmap</a>&ensp;|&ensp;<a href="docs/android/object_detection.md">&#x1F4F2; Android</a>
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
| Instance Segmentation | `InstanceSegResult` &#x2192; instance masks | &#x1F527; |
| Object Tracking | `TrackingResult` &#x2192; tracked objects | &#x1F527; |
| OCR | `OCRResult` &#x2192; text blocks | &#x1F527; |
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
./examples/demo_detection yolov8n.onnx test.jpg

# Run full pipeline (detection + classification + segmentation)
./examples/demo_pipeline yolov8n.onnx mobilenetv2.onnx deeplabv3.onnx test.jpg output/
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

## &#x1F5FA;&#xFE0F; Roadmap

| Milestone | Target | Key Deliverables |
|:----------|:-------|:-----------------|
| **M1** &#x2014; Infrastructure | Week 1-4 | TensorRT backend, benchmark framework |
| **M2** &#x2014; Real delivery | Week 5-8 | RKNN backend, conversion pipeline |
| **M3** &#x2014; Release ready | Week 9-12 | Validation chain, v1.0 release gate |

See [full roadmap &#x2192;](docs/project_strategy_and_roadmap.md)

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
| [&#x1F5FA;&#xFE0F; Strategy & Roadmap](docs/project_strategy_and_roadmap.md) | Positioning, commercialization, 12-week plan |
| [&#x1F4F2; Android Detection](docs/android/object_detection.md) | End-to-end Android integration guide |

## &#x1F4C4; License

This project is licensed under [CC BY-NC 4.0](LICENSE). Evaluating transition to Apache-2.0 for the core framework — see [roadmap](docs/project_strategy_and_roadmap.md#7-开源策略建议) for details.
