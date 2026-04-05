# EdgeX-Infer Android 目标检测指南

本文档介绍如何在 Android 设备上使用 EdgeX-Infer 框架集成目标检测算法，参考 Google MediaPipe Object Detector 的设计模式，结合 EdgeX 多芯片后端的特性，实现高效的端侧目标检测。

---

## 目录

- [概述](#概述)
- [支持的模型与芯片](#支持的模型与芯片)
- [环境准备](#环境准备)
- [快速开始](#快速开始)
- [详细集成步骤](#详细集成步骤)
  - [1. 添加依赖](#1-添加依赖)
  - [2. 模型准备](#2-模型准备)
  - [3. 创建检测任务](#3-创建检测任务)
  - [4. 配置选项](#4-配置选项)
  - [5. 数据准备](#5-数据准备)
  - [6. 运行推理](#6-运行推理)
  - [7. 处理检测结果](#7-处理检测结果)
  - [8. 结果可视化](#8-结果可视化)
- [运行模式](#运行模式)
- [API 参考](#api-参考)
- [性能优化](#性能优化)
- [常见问题](#常见问题)

---

## 概述

EdgeX-Infer 目标检测模块可以识别图像或视频流中已知的物体集合，返回每个检测到的物体的边界框坐标、类别标签和置信度分数。

支持三种运行模式：
- **IMAGE** — 单张图片检测
- **VIDEO** — 视频逐帧检测
- **LIVE_STREAM** — 相机实时流检测（异步回调）

<!-- PLACEHOLDER_SECTION_1 -->

---

## 支持的模型与芯片

### 检测模型

| 模型 | 输入尺寸 | 精度 (COCO mAP) | 推荐场景 |
|------|---------|-----------------|---------|
| YOLOv8n | 640x640 | 37.3 | 实时检测，资源受限设备 |
| YOLOv8s | 640x640 | 44.9 | 实时检测，均衡性能 |
| YOLOv8m | 640x640 | 50.2 | 高精度场景 |
| YOLOv5s | 640x640 | 37.4 | 轻量部署 |
| SSD MobileNetV2 | 300x300 | 22.0 | 极致轻量 |
| EfficientDet-Lite0 | 320x320 | 25.7 | 低功耗设备 |

### 芯片后端支持

| 芯片平台 | Android 支持 | 推理运行时 | 典型设备 |
|----------|:-----------:|-----------|---------|
| Qualcomm | ✅ | SNPE / QNN | 骁龙 8 Gen 系列手机、RB5 |
| NVIDIA | ✅ | TensorRT | Jetson Orin (Android BSP) |
| Rockchip | ✅ | RKNN | RK3588 Android 平板 |
| Horizon | 🔧 | BPU Runtime | J6 Android 车机 |
| CPU | ✅ | ONNXRuntime / NNAPI | 所有 Android 设备 |

---

## 环境准备

### 开发环境

- Android Studio Arctic Fox (2020.3.1) 或更高版本
- Android SDK API Level 24+ (Android 7.0+)
- NDK r21e 或更高版本
- CMake 3.18+
- Gradle 7.0+

### 设备要求

- ARM64-v8a 架构（推荐）
- 至少 2GB RAM
- 对应芯片 SDK 已安装（如使用 NPU 加速）

---

## 快速开始

最简示例 — 3 步完成目标检测：

```kotlin
// 1. 创建检测器
val detector = EdgeXDetector.create(context) {
    modelPath = "yolov8n.onnx"
    backend = Backend.CPU
    confidenceThreshold = 0.5f
}

// 2. 运行检测
val bitmap = BitmapFactory.decodeResource(resources, R.drawable.test_image)
val results = detector.detect(bitmap)

// 3. 处理结果
results.detections.forEach { det ->
    Log.d("EdgeX", "${det.label}: ${det.score} at ${det.boundingBox}")
}
```

---

## 详细集成步骤

### 1. 添加依赖

在项目根目录 `build.gradle` 中添加 EdgeX Maven 仓库：

```groovy
// build.gradle (Project)
allprojects {
    repositories {
        google()
        mavenCentral()
        maven { url 'https://maven.edgex.dev/releases' }
    }
}
```

在 app 模块的 `build.gradle` 中添加依赖：

```groovy
// build.gradle (Module: app)
dependencies {
    // 核心库
    implementation 'dev.edgex:edgex-core:0.1.0'
    // 目标检测任务
    implementation 'dev.edgex:edgex-task-detection:0.1.0'

    // 按需添加芯片后端（选择一个或多个）
    implementation 'dev.edgex:edgex-backend-cpu:0.1.0'        // CPU (默认)
    // implementation 'dev.edgex:edgex-backend-qualcomm:0.1.0' // 高通 SNPE
    // implementation 'dev.edgex:edgex-backend-rknn:0.1.0'     // 瑞芯微 RKNN
    // implementation 'dev.edgex:edgex-backend-nvidia:0.1.0'   // NVIDIA TensorRT
}
```

在 `AndroidManifest.xml` 中添加必要权限：

```xml
<!-- 相机权限（实时流检测需要） -->
<uses-permission android:name="android.permission.CAMERA" />
<!-- 存储权限（读取本地图片/视频） -->
<uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE" />
```

<!-- PLACEHOLDER_SECTION_2 -->

### 2. 模型准备

将检测模型文件放入 `app/src/main/assets/` 目录：

```
app/src/main/assets/
├── models/
│   ├── yolov8n.onnx          # ONNX 通用格式
│   ├── yolov8n.rknn          # Rockchip RKNN 格式
│   ├── yolov8n.dlc           # Qualcomm SNPE 格式
│   └── yolov8n.engine        # NVIDIA TensorRT 格式
└── labels/
    └── coco_labels.txt        # 类别标签文件
```

**模型格式转换**

不同芯片后端需要对应格式的模型文件：

| 后端 | 模型格式 | 转换工具 |
|------|---------|---------|
| CPU | `.onnx` | PyTorch → ONNX (`torch.onnx.export`) |
| Qualcomm | `.dlc` | `snpe-onnx-to-dlc` / `qnn-onnx-converter` |
| Rockchip | `.rknn` | `rknn-toolkit2` (`rknn.export_rknn`) |
| NVIDIA | `.engine` | `trtexec --onnx=model.onnx --saveEngine=model.engine` |
| Horizon | `.bin` | `hb_mapper` (Horizon OpenExplorer) |

**标签文件格式** (`coco_labels.txt`)：

```
person
bicycle
car
motorcycle
airplane
bus
...
```

每行一个类别名称，行号对应 class_id（从 0 开始）。

### 3. 创建检测任务

#### 基础创建方式

```kotlin
import dev.edgex.core.Backend
import dev.edgex.task.detection.EdgeXDetector
import dev.edgex.task.detection.DetectorOptions

// 方式一：使用 DSL 构建器
val detector = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.onnx"
    labelsPath = "labels/coco_labels.txt"
    backend = Backend.CPU
    numThreads = 4
    confidenceThreshold = 0.5f
    maxResults = 10
}

// 方式二：使用 Options 对象
val options = DetectorOptions.builder()
    .setModelPath("models/yolov8n.onnx")
    .setLabelsPath("labels/coco_labels.txt")
    .setBackend(Backend.CPU)
    .setNumThreads(4)
    .setConfidenceThreshold(0.5f)
    .setMaxResults(10)
    .build()

val detector = EdgeXDetector.create(context, options)
```

#### 使用 NPU 加速

```kotlin
// 高通 SNPE 后端
val detectorQualcomm = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.dlc"
    labelsPath = "labels/coco_labels.txt"
    backend = Backend.QUALCOMM
    // SNPE 特定选项
    backendOptions = mapOf(
        "runtime" to "dsp",           // cpu / gpu / dsp
        "performance_profile" to "high_performance"
    )
}

// 瑞芯微 RKNN 后端
val detectorRKNN = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.rknn"
    labelsPath = "labels/coco_labels.txt"
    backend = Backend.ROCKCHIP
    backendOptions = mapOf(
        "core_mask" to "3"  // 使用双核 NPU
    )
}

// NVIDIA TensorRT 后端
val detectorNvidia = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.engine"
    labelsPath = "labels/coco_labels.txt"
    backend = Backend.NVIDIA
    backendOptions = mapOf(
        "precision" to "fp16",
        "device_id" to "0"
    )
}
```

<!-- PLACEHOLDER_SECTION_3 -->

### 4. 配置选项

`DetectorOptions` 完整参数说明：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `modelPath` | String | 必填 | 模型文件路径（assets 相对路径或绝对路径） |
| `labelsPath` | String | null | 类别标签文件路径 |
| `backend` | Backend | CPU | 推理后端：`CPU`, `QUALCOMM`, `ROCKCHIP`, `NVIDIA`, `HORIZON` |
| `numThreads` | Int | 4 | CPU 推理线程数 |
| `confidenceThreshold` | Float | 0.5 | 置信度阈值，低于此值的检测结果将被过滤 |
| `nmsThreshold` | Float | 0.45 | NMS（非极大值抑制）IoU 阈值 |
| `maxResults` | Int | -1 | 最大返回结果数，-1 表示不限制 |
| `inputWidth` | Int | 640 | 模型输入宽度 |
| `inputHeight` | Int | 640 | 模型输入高度 |
| `runningMode` | RunningMode | IMAGE | 运行模式：`IMAGE`, `VIDEO`, `LIVE_STREAM` |
| `resultListener` | DetectorListener? | null | 异步结果回调（LIVE_STREAM 模式必填） |
| `errorListener` | ErrorListener? | null | 错误回调 |
| `backendOptions` | Map<String, String> | emptyMap | 芯片后端特定配置键值对 |

### 5. 数据准备

EdgeX 支持多种输入数据格式：

```kotlin
import dev.edgex.core.EdgeXImage

// 从 Bitmap 创建
val image1 = EdgeXImage.fromBitmap(bitmap)

// 从文件路径创建
val image2 = EdgeXImage.fromFile("/sdcard/DCIM/photo.jpg")

// 从 Android Uri 创建
val image3 = EdgeXImage.fromUri(context, imageUri)

// 从 CameraX ImageProxy 创建（实时流）
val image4 = EdgeXImage.fromImageProxy(imageProxy)

// 从 ByteBuffer 创建（YUV / RGB 原始数据）
val image5 = EdgeXImage.fromBuffer(
    buffer = byteBuffer,
    width = 1920,
    height = 1080,
    format = ImageFormat.NV21
)

// 从 Android MediaImage 创建
val image6 = EdgeXImage.fromMediaImage(mediaImage, rotationDegrees)
```

**图像预处理**

框架内部自动处理以下预处理步骤：
- 色彩空间转换（YUV → RGB）
- 尺寸缩放（Resize to model input size）
- 归一化（Normalize to [0, 1] or [-1, 1]）
- 旋转校正（根据 EXIF 或传感器方向）
- Letterbox / CenterCrop 填充

### 6. 运行推理

#### IMAGE 模式 — 单张图片

```kotlin
val detector = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.onnx"
    backend = Backend.CPU
    runningMode = RunningMode.IMAGE
}

val bitmap = BitmapFactory.decodeResource(resources, R.drawable.test)
val result = detector.detect(bitmap)

// 获取推理耗时
Log.d("EdgeX", "Inference time: ${result.inferenceTimeMs}ms")
```

#### VIDEO 模式 — 视频逐帧

```kotlin
val detector = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.onnx"
    backend = Backend.CPU
    runningMode = RunningMode.VIDEO
}

// 需要传入帧时间戳（毫秒），确保递增
val result = detector.detectForVideo(bitmap, timestampMs = frameTimeMs)
```

#### LIVE_STREAM 模式 — 相机实时流

```kotlin
val detector = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.onnx"
    backend = Backend.QUALCOMM
    runningMode = RunningMode.LIVE_STREAM
    resultListener = object : DetectorListener {
        override fun onResults(result: DetectionResult) {
            runOnUiThread {
                overlayView.drawDetections(result.detections)
                tvFps.text = "FPS: ${result.fps}"
            }
        }
    }
    errorListener = object : ErrorListener {
        override fun onError(error: EdgeXException) {
            Log.e("EdgeX", "Detection error: ${error.message}")
        }
    }
}

// 在 CameraX 的 ImageAnalysis 回调中调用
imageAnalysis.setAnalyzer(executor) { imageProxy ->
    detector.detectAsync(imageProxy, imageProxy.imageInfo.timestamp)
    imageProxy.close()
}
```

<!-- PLACEHOLDER_SECTION_4 -->

### 7. 处理检测结果

`DetectionResult` 数据结构：

```kotlin
data class DetectionResult(
    val detections: List<Detection>,   // 检测到的目标列表
    val inferenceTimeMs: Long,         // 推理耗时（毫秒）
    val preProcessTimeMs: Long,        // 预处理耗时
    val postProcessTimeMs: Long,       // 后处理耗时
    val fps: Float,                    // 实时帧率（LIVE_STREAM 模式）
    val imageWidth: Int,               // 原始图像宽度
    val imageHeight: Int               // 原始图像高度
)

data class Detection(
    val boundingBox: RectF,            // 边界框 [left, top, right, bottom]（原图坐标）
    val classId: Int,                  // 类别 ID
    val label: String,                 // 类别名称
    val score: Float                   // 置信度 [0.0, 1.0]
)
```

**结果处理示例**

```kotlin
val result = detector.detect(bitmap)

// 遍历所有检测结果
result.detections.forEach { det ->
    println("目标: ${det.label}")
    println("  置信度: ${"%.2f".format(det.score * 100)}%")
    println("  位置: (${det.boundingBox.left.toInt()}, ${det.boundingBox.top.toInt()}) " +
            "- (${det.boundingBox.right.toInt()}, ${det.boundingBox.bottom.toInt()})")
}

// 按类别过滤
val persons = result.detections.filter { it.label == "person" }
val vehicles = result.detections.filter { it.label in listOf("car", "bus", "truck") }

// 按置信度排序
val topResults = result.detections.sortedByDescending { it.score }.take(5)
```

### 8. 结果可视化

在自定义 `OverlayView` 上绘制检测框：

```kotlin
class DetectionOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {

    private var detections: List<Detection> = emptyList()
    private var scaleFactor: Float = 1f

    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 36f
        typeface = Typeface.DEFAULT_BOLD
    }

    private val bgPaint = Paint().apply {
        color = Color.argb(160, 0, 0, 0)
        style = Paint.Style.FILL
    }

    fun drawDetections(results: List<Detection>, imageWidth: Int, imageHeight: Int) {
        detections = results
        scaleFactor = minOf(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        detections.forEach { det ->
            val rect = RectF(
                det.boundingBox.left * scaleFactor,
                det.boundingBox.top * scaleFactor,
                det.boundingBox.right * scaleFactor,
                det.boundingBox.bottom * scaleFactor
            )
            // 绘制边界框
            canvas.drawRect(rect, boxPaint)

            // 绘制标签背景和文字
            val label = "${det.label} ${"%.0f".format(det.score * 100)}%"
            val textWidth = textPaint.measureText(label)
            canvas.drawRect(rect.left, rect.top - 44f, rect.left + textWidth + 16f, rect.top, bgPaint)
            canvas.drawText(label, rect.left + 8f, rect.top - 12f, textPaint)
        }
    }

    fun clear() {
        detections = emptyList()
        invalidate()
    }
}
```

布局文件中使用：

```xml
<FrameLayout
    android:layout_width="match_parent"
    android:layout_height="match_parent">

    <androidx.camera.view.PreviewView
        android:id="@+id/previewView"
        android:layout_width="match_parent"
        android:layout_height="match_parent" />

    <dev.edgex.example.DetectionOverlayView
        android:id="@+id/overlayView"
        android:layout_width="match_parent"
        android:layout_height="match_parent" />
</FrameLayout>
```

---

## 运行模式

EdgeX 检测器支持三种运行模式，适配不同使用场景：

| 模式 | 适用场景 | 输入方式 | 输出方式 | 线程 |
|------|---------|---------|---------|------|
| `IMAGE` | 单张图片分析 | `detect(bitmap)` | 同步返回 | 调用线程 |
| `VIDEO` | 视频文件逐帧处理 | `detectForVideo(bitmap, timestamp)` | 同步返回 | 调用线程 |
| `LIVE_STREAM` | 相机实时预览 | `detectAsync(imageProxy, timestamp)` | 异步回调 | 内部线程池 |

**注意事项：**
- `LIVE_STREAM` 模式下，`resultListener` 为必填参数
- `VIDEO` 模式下，时间戳必须严格递增
- 不同模式之间切换需要重新创建检测器实例
- `LIVE_STREAM` 模式内部自动处理帧丢弃，保证不会积压

---

## API 参考

### EdgeXDetector

```kotlin
class EdgeXDetector {
    companion object {
        // 创建检测器（DSL 方式）
        fun create(context: Context, block: DetectorOptions.Builder.() -> Unit): EdgeXDetector

        // 创建检测器（Options 方式）
        fun create(context: Context, options: DetectorOptions): EdgeXDetector
    }

    // IMAGE 模式：同步检测
    fun detect(bitmap: Bitmap): DetectionResult
    fun detect(image: EdgeXImage): DetectionResult

    // VIDEO 模式：带时间戳的同步检测
    fun detectForVideo(bitmap: Bitmap, timestampMs: Long): DetectionResult
    fun detectForVideo(image: EdgeXImage, timestampMs: Long): DetectionResult

    // LIVE_STREAM 模式：异步检测
    fun detectAsync(imageProxy: ImageProxy, timestampMs: Long)
    fun detectAsync(image: EdgeXImage, timestampMs: Long)

    // 获取当前后端信息
    fun getBackendInfo(): BackendInfo

    // 释放资源
    fun close()
}
```

### 生命周期管理

```kotlin
class DetectionActivity : AppCompatActivity() {
    private lateinit var detector: EdgeXDetector

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        detector = EdgeXDetector.create(this) {
            modelPath = "models/yolov8n.onnx"
            backend = Backend.CPU
            runningMode = RunningMode.LIVE_STREAM
            resultListener = { result -> updateUI(result) }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        detector.close()  // 必须释放，避免内存泄漏
    }
}
```

---

## 性能优化

### 后端选择策略

```kotlin
// 自动选择最优后端
val bestBackend = EdgeXDetector.findBestBackend(context)
Log.d("EdgeX", "Recommended backend: $bestBackend")

val detector = EdgeXDetector.create(context) {
    modelPath = "models/yolov8n.onnx"
    backend = bestBackend
}
```

### 性能对比参考

以 YOLOv8n (640x640) 为例：

| 设备 | 后端 | 推理耗时 | FPS |
|------|------|---------|-----|
| 骁龙 8 Gen 2 | SNPE (DSP) | ~8ms | ~120 |
| 骁龙 8 Gen 2 | CPU (4线程) | ~35ms | ~28 |
| RK3588 | RKNN (NPU) | ~12ms | ~80 |
| RK3588 | CPU (4线程) | ~45ms | ~22 |
| Jetson Orin Nano | TensorRT (FP16) | ~6ms | ~160 |
| Pixel 7 | NNAPI (GPU) | ~18ms | ~55 |

> 以上数据为参考值，实际性能因模型、输入尺寸和设备状态而异。

### 优化建议

1. **模型量化** — 使用 INT8 量化可显著降低推理耗时和内存占用
2. **输入尺寸** — 在精度可接受的前提下，使用较小的输入尺寸（如 320x320）
3. **NPU 优先** — 有 NPU 的设备优先使用芯片专用后端
4. **帧率控制** — LIVE_STREAM 模式下，根据业务需求限制检测帧率
5. **ROI 裁剪** — 只对感兴趣区域进行检测，减少计算量

---

## 常见问题

**Q: 模型加载失败怎么办？**

检查以下几点：
- 模型文件是否正确放置在 `assets/` 目录下
- 模型格式是否与选择的后端匹配（如 RKNN 后端需要 `.rknn` 格式）
- 设备是否安装了对应芯片的运行时库

**Q: 检测结果坐标不正确？**

- 确认输入图像的旋转方向是否正确（特别是相机输入）
- 检查 `inputWidth` / `inputHeight` 是否与模型实际输入尺寸一致
- 可视化时注意坐标系缩放（检测结果基于原图坐标）

**Q: LIVE_STREAM 模式下帧率很低？**

- 优先使用 NPU 后端加速
- 降低模型输入分辨率
- 检查是否在主线程执行了耗时操作
- 使用 `detectAsync` 而非在回调中阻塞

**Q: 如何支持自定义训练的模型？**

- 使用 `edgex-train` 工具链训练并导出模型
- 或使用标准框架（PyTorch/TensorFlow）训练后，转换为对应后端格式
- 提供对应的标签文件即可

**Q: 多个检测器实例能否并行运行？**

可以。每个 `EdgeXDetector` 实例独立管理资源，可在不同线程中并行运行。但需注意 NPU 资源有限，过多实例可能导致性能下降。

---

> 更多示例代码请参考 [examples/android/](../../examples/) 目录。



