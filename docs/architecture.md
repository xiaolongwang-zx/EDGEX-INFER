# 🏗️ EdgeX-Infer Architecture

> This document describes the **finalized architecture** of EdgeX-Infer.
> The module boundaries, interface contracts, and product shape are fixed.
> Subsequent work adds implementations within this structure — not new structural elements.

---

## 📋 Table of Contents

- [Design Principles](#-design-principles)
- [Architecture Overview](#-architecture-overview)
- [Plane Responsibilities](#-plane-responsibilities)
- [Main Pipeline](#-main-pipeline)
- [Toolchain Pipelines](#-toolchain-pipelines)
- [Repository Mapping](#-repository-mapping)
- [Implementation Status](#-implementation-status)
- [Non-Goals](#-non-goals)

---

## 🎯 Design Principles

| # | Principle | Meaning |
|:-:|:----------|:--------|
| 1 | **Fixed planes** | 6 architectural planes — no new planes will be added |
| 2 | **Fixed boundaries** | Task owns algorithms, Backend owns runtime, Toolchain owns workflows |
| 3 | **Stable contracts** | `IEngine`, `ITask`, `TensorBuffer`, Registry macros are long-term stable |
| 4 | **Extension by addition** | New backends, tasks, manifests — never structural changes |
| 5 | **Phased implementation** | Incomplete modules are still part of the architecture |

---

## 🔭 Architecture Overview

```
┌──────────────────────────────────────────────────────────────┐
│  📱 Application / SDK Plane                                  │
│     C++ SDK  •  Android Kotlin  •  Python  •  Device Demos   │
├──────────────────────────────────────────────────────────────┤
│  🎯 Task Plane                                               │
│     Detection │ Classification │ Segmentation │ Tracking     │
│     OCR │ Foundation Model │ LLM / VLM                       │
├──────────────────────────────────────────────────────────────┤
│  ⚙️ Core Plane                                               │
│     IEngine  •  ITask  •  TensorBuffer                       │
│     BackendRegistry  •  TaskRegistry  •  Config / Result     │
├──────────────────────────────────────────────────────────────┤
│  🔌 Runtime Pack Plane                                       │
│     CPU │ OpenVINO │ NVIDIA │ RKNN │ QNN │ Horizon │ BST     │
├──────────────────────────────────────────────────────────────┤
│  🔧 Toolchain Plane                                          │
│     edgex-convert  •  edgex-bench  •  edgex-validate         │
│     Model Manifests  •  Backend Capability Manifests         │
├──────────────────────────────────────────────────────────────┤
│  📦 Release Plane                                            │
│     Host CI • Device CI • Artifacts • Reports • Release Gate │
└──────────────────────────────────────────────────────────────┘
```

---

## 📐 Plane Responsibilities

### 📱 Application / SDK Plane

Delivers core capabilities to end users through platform-specific wrappers.

| Component | Role |
|:----------|:-----|
| C++ examples | Desktop / embedded demos |
| Android JNI + Kotlin SDK | Mobile integration |
| Python binding (pybind11) | Prototyping & scripting |
| Device examples | On-board validation demos |

**Rule:** Platform wrappers do not duplicate algorithm logic — they call through `ITask`.

### 🎯 Task Plane

The key differentiator. Each task owns:

```
Preprocess → Engine::Run() → Postprocess → Typed Result
```

| Task | Input | Output |
|:-----|:------|:-------|
| Detection | `cv::Mat` | `DetectionResult` (boxes + scores + labels) |
| Classification | `cv::Mat` | `ClassificationResult` (top-K classes) |
| Segmentation | `cv::Mat` | `SegmentationResult` (pixel mask) |
| Tracking | `cv::Mat` | `TrackingResult` (tracked IDs + boxes) |
| OCR | `cv::Mat` | `OCRResult` (text regions + strings) |
| Foundation | `cv::Mat` + prompt | `SAMResult` / `DINOResult` |
| LLM / VLM | `ChatMessage[]` | `LLMResult` (text + token counts) |

**Rule:** Tasks never depend on a specific backend. Tasks never do platform wrapping.
Tasks in the LLM family use `ILLMTask` (not `ITask`) and `LLMStreamCallback` (not `StreamCallback`)
to avoid naming conflicts with the Pipeline streaming callback.

### ⚙️ Core Plane

Long-term stable contracts that everything else depends on.

| Contract | Purpose |
|:---------|:--------|
| `IEngine` | Abstract inference engine — `Init`, `SetInput`, `Run`, `GetOutput` |
| `ITask` / `TaskBase` | Abstract task — `Init`, `Process`, `ProcessBatch` |
| `TensorBuffer` | Cross-boundary tensor payload (name + dtype + shape + bytes) |
| `BackendRegistry` | Singleton factory — backends self-register via macro |
| `TaskRegistry` | Singleton factory — tasks self-register via macro |

**Rule:** Changes to Core affect *all* backends, tasks, and platforms. Must remain stable.

### 🔌 Runtime Pack Plane

Each backend implements `IEngine` for one chip vendor runtime.

| Responsibility | ✅ Yes | ❌ No |
|:---------------|:-------|:------|
| Model loading | ✅ | |
| Tensor I/O | ✅ | |
| Inference execution | ✅ | |
| Error reporting | ✅ | |
| | | ❌ Task postprocessing |
| | | ❌ Visualization |
| | | ❌ Platform packaging |

### 🔧 Toolchain Plane

Elevates EdgeX-Infer from an inference wrapper to a **deployment framework**.

| Tool | Pipeline |
|:-----|:---------|
| **edgex-convert** | Training output → ONNX → backend artifact → smoke test |
| **edgex-bench** | Warmup → latency/throughput/memory → accuracy regression → report |
| **edgex-validate** | Host CI → device deploy → smoke test → golden compare → release gate |

### 📦 Release Plane

Transforms implementation into publishable, verifiable deliverables.

| Output | Format |
|:-------|:-------|
| Backend capability matrix | JSON + Markdown |
| Benchmark reports | JSON + Markdown |
| Model artifacts | Per-backend packages |
| Validation logs | Structured logs |
| Release notes | Versioned documents |

---

## 🔄 Main Pipeline

Using Detection as example — the flow is identical for all tasks:

```
CreateTask(TaskType::kDetection)
  → DetectionTask::Init(TaskConfig)
    → CreateEngine(BackendType)
    → Engine::Init(model)

DetectionTask::Process(image)
  → Preprocess (color convert / letterbox / blob)
  → MatToTensorBuffer(blob)
  → Engine::SetInput()
  → Engine::Run()
  → Engine::GetOutput()
  → TensorBufferToMat(output)
  → Postprocess (decode / NMS / result)
```

**Fixed boundary:** Task = algorithm semantics, Engine = inference execution, Backend = vendor runtime, Platform = distribution.

---

## 🔧 Toolchain Pipelines

### Convert Pipeline
```
PyTorch / PaddlePaddle / ...
  → ONNX (unified intermediate)
  → Backend-specific conversion
  → Smoke inference
  → Accuracy check
  → Artifact packaging
```

### Benchmark Pipeline
```
Model + Device + Backend
  → Warmup
  → Latency / Throughput / Memory
  → Accuracy regression
  → JSON + Markdown report
```

### Validation / Release Pipeline
```
Build → Host CI → Device deploy → Smoke test
  → Golden compare → Benchmark regression → Release gate
```

---

## 📁 Repository Mapping

```
edgex-infer/
├── src/core/               ← ⚙️ Core Plane
├── src/backend/            ← 🔌 Runtime Pack Plane
├── src/task/               ← 🎯 Task Plane
├── src/common/             ← Shared utilities
├── platform/               ← 📱 Application / SDK Plane
├── examples/               ← 📱 Application / SDK Plane
├── tests/                  ← Core / Task / Backend tests
├── tools/
│   ├── convert/            ← 🔧 Toolchain Plane
│   ├── bench/              ← 🔧 Toolchain Plane
│   ├── validate/           ← 🔧 Toolchain Plane
│   └── device/             ← 🔧 Toolchain Plane
├── manifests/              ← 🔧 Toolchain Plane
├── artifacts/              ← 📦 Release Plane
└── docs/                   ← Documentation
```

---

## 📊 Implementation Status

### What is **finalized** (architecture)

- ✅ Six architectural planes
- ✅ Backend family boundary (7 backends)
- ✅ Task family boundary (7 task types)
- ✅ Toolchain position (convert / bench / validate)
- ✅ Manifest & artifact structure
- ✅ Release plane responsibilities

### What is **in progress** (implementation)

- 🔧 TensorRT / RKNN / QNN / Horizon / BST backend code
- 🔧 Tracking / OCR / Foundation / LLM task implementations
- 🔧 edgex-convert / edgex-bench / edgex-validate CLI tools
- 🔧 Device certification rules
- 🔧 Release gate automation

> **Architecture boundaries don't change. Implementation progresses within them.**

---

## 🚫 Non-Goals

To keep the project focused, the following are **explicitly not goals**:

| Not a goal | Why |
|:-----------|:----|
| Reimplement all runtime capabilities | We wrap vendor runtimes, not replace them |
| Support every chip and every model | Focus on high-value backends first |
| Prioritize LLM/VLM before v1.0 | Core vision tasks come first |
| Be the "fastest" runtime | Value is in unified deployment, not raw speed |
| Build an all-in-one training + inference platform | Training belongs in separate repos |

---

## 📚 Related Documents

| Document | Scope |
|:---------|:------|
| [🗺️ Strategy & Roadmap](project_strategy_and_roadmap.md) | Market analysis, commercialization, 12-week plan |
| [🔨 Build Guide](build_readme.md) | Build, test, deploy instructions |
| [📊 Benchmarks](benchmarks/README.md) | Performance reports |
| [📦 Release](release/README.md) | Release gate, certification levels |
