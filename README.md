# EdgeX-Infer

<p align="center">
  <img src="docs/banner.svg" alt="EdgeX-Infer Banner" width="100%"/>
</p>

<p align="center">
  <strong>EdgeX 体系 — 边端多平台 AI 推理框架</strong>
</p>

EdgeX-Infer 是 EdgeX 体系的核心推理框架，提供统一的跨芯片平台推理抽象层，让算法在不同嵌入式硬件上实现"一次开发，多端部署"。

---

## EdgeX 体系

| 仓库 | 定位 | 状态 |
|------|------|------|
| **edgex-infer** | 边端推理框架（本仓库） | Active |
| edgex-det | 目标检测算法集 | Planned |
| edgex-seg | 语义分割 / 实例分割 | Planned |
| edgex-track | 目标跟踪 | Planned |
| edgex-ocr | 字符识别 | Planned |
| edgex-sam | SAM / 基础视觉模型 | Planned |
| edgex-vlm | VLM / LLM 边端部署 | Planned |
| edgex-train | 训练工具链 | Planned |

---

## 核心特性

**多芯片后端** — 插件化 Backend 机制，实现 `IEngine` 接口即可接入新芯片

| 芯片平台 | 推理运行时 | 典型设备 |
|----------|-----------|---------|
| Qualcomm | SNPE / QNN | RB5, SA8155P |
| Horizon | BPU Runtime | J3/J5/J6 征程系列 |
| Rockchip | RKNN-Toolkit | RK3588/RK3576 |
| NVIDIA | TensorRT / CUDA | Jetson Orin/Xavier |
| Black Sesame | BST NPU SDK | A1000/A1000L |
| CPU | OpenCV DNN | 通用 x86/ARM |

**多算法任务** — 统一 Task API，已实现检测/分类/分割，接口预留跟踪/OCR/SAM/LLM

**多操作系统** — Android / 嵌入式 Linux / QNX / Linux x86 / Windows

**C++ 全链路** — 推理 + 后处理 + 可视化全部 C++ 实现，板端直接输出可视化图片

---

## 架构

```
┌─────────────────────────────────────────────────────┐
│                   Application Layer                  │
├─────────────────────────────────────────────────────┤
│                    Task API Layer                    │
│  ┌──────────┬──────────┬──────────┬───────────────┐ │
│  │ Classify │ Detect   │ Segment  │ LLM/VLM  ...  │ │
│  └──────────┴──────────┴──────────┴───────────────┘ │
├─────────────────────────────────────────────────────┤
│                  Core Engine Layer                   │
│         IEngine / ITask / BackendRegistry            │
├─────────────────────────────────────────────────────┤
│                   Backend Layer                      │
│  ┌─────────┬─────────┬────────┬────────┬──────────┐ │
│  │Qualcomm │Horizon  │Rockchip│ NVIDIA │BlackSesame│ │
│  └─────────┴─────────┴────────┴────────┴──────────┘ │
├─────────────────────────────────────────────────────┤
│                   Hardware Layer                     │
│          DSP / BPU / NPU / GPU / CPU                │
└─────────────────────────────────────────────────────┘
```

---

## 算法 × 芯片支持矩阵

> ✅ 已验证 &nbsp; 📋 计划中 &nbsp; — 不适用

| 算法任务 | Qualcomm | Horizon | Rockchip | NVIDIA | BlackSesame | CPU |
|:---------|:--------:|:-------:|:--------:|:------:|:-----------:|:---:|
| 目标检测 (YOLOv8) | 📋 | 📋 | 📋 | 📋 | 📋 | ✅ |
| 图像分类 (MobileNetV2) | 📋 | 📋 | 📋 | 📋 | 📋 | ✅ |
| 语义分割 (DeepLabV3) | 📋 | 📋 | 📋 | 📋 | 📋 | ✅ |
| 实例分割 | 📋 | 📋 | 📋 | 📋 | 📋 | 📋 |
| 目标跟踪 | 📋 | 📋 | 📋 | 📋 | 📋 | 📋 |
| OCR | 📋 | 📋 | 📋 | 📋 | 📋 | 📋 |
| SAM / DINO / VGGT | — | — | 📋 | 📋 | — | 📋 |
| LLM / VLM | — | — | — | 📋 | — | 📋 |

---

## 平台 × 芯片支持矩阵

| 芯片平台 | Android | Linux 嵌入式 | QNX 车载 | Linux x86 | Windows |
|----------|:-------:|:-----------:|:--------:|:---------:|:-------:|
| Qualcomm | ✅ | ✅ | ✅ | ✅ 仿真 | — |
| Horizon | ✅ | ✅ | — | ✅ 仿真 | — |
| Rockchip | ✅ | ✅ | — | ✅ 仿真 | — |
| NVIDIA | ✅ | ✅ | — | ✅ dGPU | ✅ dGPU |
| Black Sesame | — | ✅ | ✅ | — | — |
| CPU | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 项目结构

```
edgex-infer/
├── src/                            # 源码（头文件 + 实现，按模块聚合）
│   ├── edgex.h                     #   统一导出头文件
│   ├── core/                       #   engine.h, task.h, task_registry.h, *.cpp
│   ├── backend/                    #   backend.h + cpu/cpu_engine.h/.cpp
│   ├── common/                     #   image_utils.h, visualize.h
│   └── task/                       #   detection/, classification/, segmentation/, ...
├── platform/                       # 多平台适配
│   ├── android/                    #   JNI + Kotlin API + 示例 App + 测试
│   ├── linux/                      #   交叉编译工具链 + V4L2 摄像头示例
│   ├── qnx/                        #   QNX 7.1 工具链
│   ├── linux-x86/                  #   桌面编译 + Python binding
│   └── windows/                    #   MSVC 编译
├── examples/                       # C++ 示例（检测/分类/分割/Pipeline）
├── tests/                          # C++ 单元测试 (GTest)
├── tools/                          # 自动化脚本
│   ├── setup_and_verify.sh         #   本机环境安装 + 编译验证
│   └── deploy_and_verify.sh        #   一键上板部署验证
├── docs/                           # 文档
├── build.sh                        # 统一编译入口
└── models/                         # 模型文件 (gitignore)
```

---

## 快速开始

### 环境要求

- CMake >= 3.14, C++17 编译器, OpenCV >= 4.0

### 编译 + 运行

```bash
# 一键安装环境 + 编译 + 验证 (Windows/MSYS2)
bash tools/setup_and_verify.sh all

# 或手动编译
mkdir build && cd build
cmake .. -G "MinGW Makefiles" -DEDGEX_BUILD_EXAMPLES=ON
cmake --build . -j4

# 运行检测
./examples/demo_pipeline yolov8n.onnx none none test.jpg output/ cpu

# 运行全部任务（检测+分类+分割，板端直接输出可视化图片）
./examples/demo_pipeline yolov8n.onnx mobilenetv2.onnx deeplabv3.onnx test.jpg output/ cpu
```

### 上板部署（拿到设备后一键执行）

```bash
# RK3588
./tools/deploy_and_verify.sh --chip rk3588 --host root@192.168.1.100 \
    --opencv /opt/opencv-aarch64 --sdk /opt/rknn

# Jetson
./tools/deploy_and_verify.sh --chip jetson --host user@jetson.local \
    --opencv /opt/opencv-jetson
```

流程：交叉编译 → 推送到设备 → 板端 C++ 推理+可视化 → 拉取 jpg 到本机查看

### 全平台编译

```bash
./build.sh cpp                                         # 本机 C++ 编译
./build.sh test                                        # C++ 单元测试
./build.sh android --opencv-android /path/to/sdk       # Android
./build.sh linux --chip rk3588 --opencv /path/to/cv    # 嵌入式 Linux
./build.sh qnx --opencv /path/to/cv                   # QNX 车载
./build.sh linux-x86 --python                          # Linux x86 + Python
./build.sh windows --opencv C:/opencv/build            # Windows
./build.sh clean                                       # 清理
```

---

## 扩展

### 新增芯片后端

实现 `IEngine` 接口，用 `EDGEX_REGISTER_BACKEND` 宏注册：

```cpp
#include "edgex/backend/backend.h"

class MyChipEngine : public edgex::IEngine {
    // 实现 Init, SetInput, Run, GetOutput ...
};

EDGEX_REGISTER_BACKEND(edgex::BackendType::kMyChip, MyChipEngine);
```

### 新增算法任务

在 `include/edgex/task/` 定义结果结构体，在 `src/task/` 实现 `ITask` 接口，用 `EDGEX_REGISTER_TASK` 注册。

---

## 文档

| 文档 | 说明 |
|------|------|
| [编译与验证指南](docs/build_readme.md) | 全平台编译、测试、部署、验证清单 |
| [Android 目标检测指南](docs/android/object_detection.md) | Android 端检测算法集成全流程 |

---

## 路线图

- [x] 核心抽象层 (IEngine / ITask / BackendRegistry / TaskRegistry)
- [x] CPU 后端 (OpenCV DNN)
- [x] 目标检测 (YOLOv8 前后处理 + NMS)
- [x] 图像分类 (Softmax + Top-K)
- [x] 语义分割 (Argmax + Mask)
- [x] C++ 可视化 (检测框/分类/分割/Dashboard)
- [x] Android 平台 (JNI + Kotlin API + 示例 App)
- [x] 嵌入式 Linux 平台 (5 套交叉编译工具链)
- [x] QNX / Windows / Linux-x86 平台
- [x] C++ 单元测试 + Android 设备测试
- [x] 一键上板部署验证脚本
- [x] CPU 后端端到端验证通过 (Detection 4 objects / Classification / Segmentation 21 classes)
- [ ] NVIDIA TensorRT 后端
- [ ] Rockchip RKNN 后端
- [ ] Horizon BPU 后端
- [ ] Qualcomm SNPE 后端
- [ ] 性能 Benchmark 工具
- [ ] Python Binding (pybind11)
- [ ] LLM/VLM 推理管线

---

## License

CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)

本项目仅供个人学习、学术研究及非商业用途。未经授权，禁止将本项目用于任何商业目的。详见 [LICENSE](LICENSE) 文件。
