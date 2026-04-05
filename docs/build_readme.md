# EdgeX-Infer 编译与验证指南

## 环境要求

| 依赖 | 版本 | 用途 |
|------|------|------|
| CMake | >= 3.14 | C++ 构建 |
| C++17 编译器 | GCC 7+ / Clang 5+ / MSVC 2017+ | 核心库编译 |
| OpenCV | >= 4.0 | 图像处理 + DNN 推理 |

Android 额外需要：Android Studio + NDK r21e+ + OpenCV Android SDK 4.x

---

## 统一编译入口

```bash
./build.sh <command> [options]
```

| 命令 | 说明 |
|------|------|
| `cpp` | 编译 C++ 核心库 + 示例 |
| `test` | 编译并运行 C++ 单元测试 |
| `android` | 编译 Android 库 (.aar) |
| `android-test` | 运行 Android 设备测试 |
| `android-app` | 编译安装示例 App |
| `linux` | 嵌入式 Linux 交叉编译 |
| `qnx` | QNX 车载系统编译 |
| `linux-x86` | Linux x86_64 桌面编译 |
| `windows` | Windows MSVC 编译 |
| `clean` | 清理所有构建产物 |

---

## 1. 本机编译 + 验证（Windows/Linux/macOS）

```bash
# 一键完成（Windows MSYS2 环境）
bash tools/setup_and_verify.sh all

# 或手动
mkdir build && cd build
cmake .. -DEDGEX_BUILD_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build . -j4
```

编译产物：
- `libedgex_core` — 核心库（含 CPU 后端 + 所有任务实现）
- `demo_detection` / `demo_classification` / `demo_segmentation` / `demo_pipeline`

运行验证：

```bash
# 仅检测
./examples/demo_pipeline yolov8n.onnx none none test.jpg output/ cpu

# 全部任务（检测+分类+分割，直接输出可视化图片）
./examples/demo_pipeline yolov8n.onnx mobilenetv2.onnx deeplabv3.onnx test.jpg output/ cpu
```

输出文件：`vis_detection.jpg` / `vis_classification.jpg` / `vis_segmentation.jpg` / `dashboard.jpg`

---

## 2. C++ 单元测试

```bash
./build.sh test
```

| 测试套件 | 验证内容 |
|----------|---------|
| ImageUtils | Letterbox、NMS、HWC2CHW、归一化 |
| BackendRegistry | 后端注册/创建、单例、工厂函数 |
| Detection | YOLOv8 后处理、置信度过滤、NMS 去重 |
| Classification | Softmax、Top-K、标签映射 |
| Segmentation | Argmax 掩码、多区域、尺寸还原 |

---

## 3. Android

```bash
# 编译库
./build.sh android --opencv-android /path/to/OpenCV-android-sdk

# 设备测试
./build.sh android-test --opencv-android /path/to/OpenCV-android-sdk

# 安装示例 App
./build.sh android-app --opencv-android /path/to/OpenCV-android-sdk
```

模型放入 `platform/android/examples/src/main/assets/models/`。

---

## 4. 嵌入式 Linux（交叉编译）

```bash
# Rockchip RK3588
./build.sh linux --chip rk3588 --opencv /opt/opencv-aarch64 --sdk /opt/rknn

# NVIDIA Jetson
./build.sh linux --chip jetson --opencv /opt/opencv-jetson

# Horizon J5
./build.sh linux --chip horizon --opencv /opt/opencv-aarch64 --sdk /opt/horizon/j5_sdk

# 通用 AArch64 (CPU only)
./build.sh linux --chip generic-aarch64 --opencv /opt/opencv-aarch64
```

可用工具链：`aarch64-linux-gnu` / `armhf` / `rockchip-rk3588` / `nvidia-jetson` / `horizon-j5`

---

## 5. 一键上板部署验证

```bash
./tools/deploy_and_verify.sh --chip rk3588 --host root@192.168.1.100 \
    --opencv /opt/opencv-aarch64 --sdk /opt/rknn
```

流程（纯 C++）：
```
交叉编译 → 推送 binary+models → 板端 C++ 推理+可视化 → scp 拉取 jpg → 本机查看
```

输出在 `results/<chip>-<timestamp>/` 下：
- `dashboard.jpg` — 2x2 合成图（检测/分类/分割）
- `vis_detection.jpg` / `vis_classification.jpg` / `vis_segmentation.jpg`

---

## 6. QNX / Windows / Linux-x86

```bash
# QNX（需先 source qnxsdp-env.sh）
./build.sh qnx --opencv /opt/opencv-qnx

# Windows
platform\windows\scripts\build.bat --opencv C:\opencv\build

# Linux x86 + Python binding
./build.sh linux-x86 --python
```

---

## 验证清单

| # | 验证项 | 命令 | 通过标准 |
|---|--------|------|---------|
| 1 | C++ 编译 | `./build.sh cpp` | 无编译错误 |
| 2 | 单元测试 | `./build.sh test` | 全部 PASS |
| 3 | CPU 端到端 | `demo_pipeline ... cpu` | 输出可视化 jpg |
| 4 | Android 编译 | `./build.sh android ...` | 生成 .aar |
| 5 | Android 测试 | `./build.sh android-test ...` | 全部 PASS |
| 6 | 嵌入式编译 | `./build.sh linux --chip ...` | 生成 libedgex.so |
| 7 | 上板验证 | `deploy_and_verify.sh ...` | 拉回 dashboard.jpg |

---

## 常见问题

**CMake 找不到 OpenCV？** 指定路径：`./build.sh cpp --opencv /path/to/opencv/build`

**Android NDK 找不到？** `./build.sh android --opencv-android ... --ndk /path/to/ndk`

**GTest 下载超时？** 手动下载 googletest v1.14.0 后：`cmake .. -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/path/to/googletest`

**QNX 报 QNX_HOST 未设置？** 先 `source /opt/qnx710/qnxsdp-env.sh`

**嵌入式 Linux 找不到 OpenCV？** 需先为目标平台交叉编译 OpenCV

**demo_pipeline 某个任务 Init failed？** 模型格式与任务不匹配，用 `none` 跳过：`demo_pipeline yolov8n.onnx none none ...`
