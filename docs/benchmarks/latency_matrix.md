# Latency Matrix

Generated from `manifests/benchmarks/latency.json`.

## Method

- Scope: Task Process() latency including preprocess, backend inference, and postprocess.
- Recommended warmup runs: 5
- Recommended sample runs: 50
- Notes: Smoke entries may use fewer samples and must state that in notes.

## Summary

| Algorithm / Model | cpu<br>local_windows_cpu | openvino<br>intel_cpu_or_igpu | nvidia<br>nvidia_gpu_or_jetson | rockchip<br>rk3588_or_rk3576 | qualcomm<br>snapdragon | horizon<br>j5_or_j6 | blacksesame<br>a1000 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| detection: `yolov8n` | 268.3 ms<br>n=1 | - | - | - | - | - | - |
| detection: `yolo11n` | 301.1 ms<br>p95 562.0<br>n=50 | - | - | - | - | - | - |
| detection: `yolo26n` | 304.4 ms<br>p95 347.2<br>n=50 | - | - | - | - | - | - |
| tracking: `yolov8n` + `bytetrack` | 275.1 ms<br>p95 278.6<br>n=5 | - | - | - | - | - | - |
| tracking: `yolov8n` + `botsort` | 293.8 ms<br>p95 348.5<br>n=5 | - | - | - | - | - | - |
| tracking: `yolov8n` + `ocsort` | 337.3 ms<br>p95 347.3<br>n=5 | - | - | - | - | - | - |
| classification: `mobilenetv2` | 16.04 ms<br>p95 17.64<br>n=2 | - | - | - | - | - | - |
| segmentation: `deeplabv3` | 264.0 ms<br>n=1 | - | - | - | - | - | - |
| instance_segmentation: `yolov8n_seg` | 478.9 ms<br>n=1 | - | - | - | - | - | - |
| instance_segmentation: `yoloe_26n_seg` | 515.7 ms<br>p95 552.1<br>n=50 | - | - | - | - | - | - |
| ocr: `ppocrv3_crnn_en` | 331.6 ms<br>n=1 | - | - | - | - | - | - |

## Measurement Details

| Task | Model | Algorithm | Backend | Hardware | Runtime | Precision | Mean | P50 | P90 | P95 | P99 | Samples | Date | Commit | Report | Notes |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| classification | `mobilenetv2` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 16.04 | 16.04 | 17.46 | 17.64 | 17.78 | 2 | 2026-04-19 | 8e5a7fd | artifacts/benchmarks/classification/mobilenetv2/cpu/20260419_190711/report.json | runner smoke verification |
| detection | `yolo11n` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 353.0 | 301.1 | 368.3 | 562.0 | 1183.2 | 50 | 2026-05-05 | c302069 | artifacts/benchmarks/detection/yolo11n/cpu/20260505_205910/report.json | YOLO11n CPU OpenCV DNN release benchmark; MinGW OpenCV 4.13 local Windows |
| detection | `yolo26n` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 311.2 | 304.4 | 332.2 | 347.2 | 374.2 | 50 | 2026-05-05 | c302069 | artifacts/benchmarks/detection/yolo26n/cpu/20260505_210144/report.json | YOLO26n CPU OpenCV DNN release benchmark; MinGW OpenCV 4.13 local Windows |
| detection | `yolov8n` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 268.3 | 268.3 | - | - | - | 1 | 2026-04-19 | working-tree | - | single-run local CPU smoke; not release benchmark |
| instance_segmentation | `yoloe_26n_seg` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 517.6 | 515.7 | 540.3 | 552.1 | 575.9 | 50 | 2026-05-05 | c302069 | artifacts/benchmarks/instance_segmentation/yoloe_26n_seg/cpu/20260505_213608/report.json | YOLOE-26n-seg COCO80-fused raw-head CPU OpenCV DNN release benchmark; MinGW OpenCV 4.13 local Windows |
| instance_segmentation | `yolov8n_seg` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 478.9 | 478.9 | - | - | - | 1 | 2026-04-19 | working-tree | - | single-run local CPU smoke; not release benchmark |
| ocr | `ppocrv3_crnn_en` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 331.6 | 331.6 | - | - | - | 1 | 2026-04-19 | working-tree | - | single-run local CPU smoke; not release benchmark |
| segmentation | `deeplabv3` | - | cpu | local_windows_cpu | opencv_dnn | fp32 | 264.0 | 264.0 | - | - | - | 1 | 2026-04-19 | working-tree | - | single-run local CPU smoke; not release benchmark |
| tracking | `yolov8n` | botsort | cpu | local_windows_cpu | opencv_dnn | fp32 | 308.3 | 293.8 | 346.8 | 348.5 | 349.9 | 5 | 2026-04-19 | 8e5a7fd | artifacts/benchmarks/tracking/yolov8n/botsort/cpu/20260419_195228/report.json | tracking smoke benchmark; image repeat=5; MinGW OpenCV DNN CPU |
| tracking | `yolov8n` | bytetrack | cpu | local_windows_cpu | opencv_dnn | fp32 | 275.0 | 275.1 | 277.8 | 278.6 | 279.2 | 5 | 2026-04-19 | 8e5a7fd | artifacts/benchmarks/tracking/yolov8n/bytetrack/cpu/20260419_195218/report.json | tracking smoke benchmark; image repeat=5; MinGW OpenCV DNN CPU |
| tracking | `yolov8n` | ocsort | cpu | local_windows_cpu | opencv_dnn | fp32 | 335.6 | 337.3 | 345.6 | 347.3 | 348.6 | 5 | 2026-04-19 | 8e5a7fd | artifacts/benchmarks/tracking/yolov8n/ocsort/cpu/20260419_195239/report.json | tracking smoke benchmark; image repeat=5; MinGW OpenCV DNN CPU |
