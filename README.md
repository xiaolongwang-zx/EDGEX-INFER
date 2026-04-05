# EdgeX-Infer

**EdgeX 体系 — 边端多平台 AI 推理框架**

EdgeX-Infer 是 EdgeX 体系的核心推理框架，提供统一的跨芯片平台推理抽象层，让算法在不同嵌入式硬件上实现"一次开发，多端部署"。

> 灵感来源于 Google MediaPipe 的 Task API 设计理念 — 统一接口、硬件解耦、插件化后端。

---

## EdgeX 体系全景

EdgeX 是一套面向嵌入式边端设备的 AI 算法研发与部署体系，各子项目分工明确：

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

### 多芯片后端支持

通过插件化 Backend 机制，统一适配不同芯片的推理运行时：

| 芯片平台 | 推理运行时 | 典型设备 |
|----------|-----------|---------|
| Qualcomm | SNPE / QNN | RB5, SA8155P, QCS6490 |
| Horizon (地平线) | BPU Runtime | J3/J5/J6 征程系列 |
| Rockchip (瑞芯微) | RKNN-Toolkit | RK3588/RK3576/RV1126 |
| NVIDIA | TensorRT / CUDA | Jetson Orin/Xavier/Nano |
| Black Sesame (黑芝麻) | BST NPU SDK | A1000/A1000L |
| CPU | OpenCV DNN / ONNXRuntime | 通用 x86/ARM |

> 新增芯片只需实现 `IEngine` 接口并通过 `EDGEX_REGISTER_BACKEND` 宏注册，零侵入扩展。

### 多算法任务支持

统一的 Task API 覆盖主流边端 AI 场景：

**视觉基础任务**
- 图像分类 (Classification)
- 目标检测 (Detection)
- 语义分割 (Semantic Segmentation)
- 实例分割 (Instance Segmentation)
- 目标跟踪 (Tracking)
- 字符识别 (OCR)

**基础大模型**
- SAM (Segment Anything Model)
- Grounding DINO
- VGGT (Visual Geometry Grounded Transformer)

**LLM / VLM**
- 豆包 (Doubao)
- Qwen-VL
- 其他支持 ONNX/TFLite 导出的模型

---

## 架构设计

```
┌─────────────────────────────────────────────────────┐
│                   Application Layer                  │
│            (edgex-det / edgex-seg / edgex-vlm ...)  │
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
│  │SNPE/QNN │  BPU    │ RKNN   │TensorRT│  BST NPU │ │
│  └─────────┴─────────┴────────┴────────┴──────────┘ │
├─────────────────────────────────────────────────────┤
│                   Hardware Layer                     │
│          DSP / BPU / NPU / GPU / CPU                │
└─────────────────────────────────────────────────────┘
```

---

## 项目结构

```
edgex-infer/
├── CMakeLists.txt              # 构建配置
├── include/edgex/
│   ├── core/
│   │   ├── engine.h            # 推理引擎抽象接口
│   │   └── task.h              # 任务抽象接口
│   ├── backend/
│   │   └── backend.h           # 后端注册机制
│   └── task/
│       ├── classification.h    # 分类结果定义
│       ├── detection.h         # 检测结果定义
│       ├── segmentation.h      # 分割结果定义
│       ├── tracking.h          # 跟踪结果定义
│       ├── ocr.h               # OCR 结果定义
│       ├── foundation.h        # SAM/DINO/VGGT 定义
│       └── llm.h               # LLM/VLM 接口定义
├── src/
│   ├── core/                   # 核心实现
│   ├── backend/
│   │   ├── qualcomm/           # 高通后端
│   │   ├── horizon/            # 地平线后端
│   │   ├── rockchip/           # 瑞芯微后端
│   │   ├── nvidia/             # 英伟达后端
│   │   └── blacksesame/        # 黑芝麻后端
│   ├── task/                   # 各任务实现
│   └── common/                 # 公共工具
├── examples/                   # 示例代码
├── configs/                    # 模型与任务配置
├── tests/                      # 单元测试
├── tools/                      # 辅助工具脚本
├── docs/                       # 文档
└── third_party/                # 第三方依赖
```

---

## 快速开始

### 环境要求

- CMake >= 3.14
- C++17 编译器
- OpenCV >= 4.0
- 对应芯片 SDK（按需）

### 编译

```bash
mkdir build && cd build

# 基础编译（仅 CPU 后端）
cmake .. && make -j$(nproc)

# 启用特定芯片后端
cmake .. -DEDGEX_BACKEND_NVIDIA=ON      # NVIDIA TensorRT
cmake .. -DEDGEX_BACKEND_ROCKCHIP=ON    # Rockchip RKNN
cmake .. -DEDGEX_BACKEND_HORIZON=ON     # Horizon BPU
cmake .. -DEDGEX_BACKEND_QUALCOMM=ON    # Qualcomm SNPE/QNN
cmake .. -DEDGEX_BACKEND_BLACKSESAME=ON # Black Sesame NPU
```

### 使用示例

```cpp
#include "edgex/core/task.h"
#include "edgex/task/detection.h"

// 配置
edgex::TaskConfig config;
config.type = edgex::TaskType::kDetection;
config.engine.backend = edgex::BackendType::kRockchip;
config.engine.model_path = "yolov8n.rknn";

// 创建任务并推理
auto task = edgex::CreateTask(edgex::TaskType::kDetection);
task->Init(config);

cv::Mat image = cv::imread("test.jpg");
std::shared_ptr<edgex::BaseResult> result;
task->Process(image, result);

auto det = std::dynamic_pointer_cast<edgex::DetectionResult>(result);
for (const auto& box : det->boxes) {
    std::cout << box.label << ": " << box.score << std::endl;
}
```

---

## 扩展指南

### 新增芯片后端

1. 在 `src/backend/` 下创建新目录
2. 实现 `IEngine` 接口
3. 使用 `EDGEX_REGISTER_BACKEND` 宏注册
4. 在 `CMakeLists.txt` 中添加编译选项

```cpp
// src/backend/myChip/my_engine.cpp
#include "edgex/backend/backend.h"

class MyChipEngine : public edgex::IEngine {
    // 实现所有虚函数 ...
};

EDGEX_REGISTER_BACKEND(edgex::BackendType::kMyChip, MyChipEngine);
```

### 新增算法任务

1. 在 `include/edgex/task/` 定义结果结构体
2. 在 `src/task/` 实现 `ITask` 接口
3. 注册到 `CreateTask` 工厂

---

## 路线图

- [x] 核心抽象层设计 (IEngine / ITask / Backend Registry)
- [ ] CPU 参考后端实现 (OpenCV DNN / ONNXRuntime)
- [ ] NVIDIA TensorRT 后端
- [ ] Rockchip RKNN 后端
- [ ] Horizon BPU 后端
- [ ] Qualcomm SNPE 后端
- [ ] 目标检测 Task 完整实现
- [ ] 图像分类 Task 完整实现
- [ ] 性能 Benchmark 工具
- [ ] Python Binding (pybind11)
- [ ] LLM/VLM 推理管线

---

## License

CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)

本项目仅供个人学习、学术研究及非商业用途。未经授权，禁止将本项目用于任何商业目的。详见 [LICENSE](LICENSE) 文件。
