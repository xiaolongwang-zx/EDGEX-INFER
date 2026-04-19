# Tracking Algorithm Selection

Search date: 2026-04-19.

## Benchmark Snapshot

MOTChallenge public-detection leaderboards currently rank FastTracker, FLWM,
and FeatureSORT at the top of MOT17/MOT20 HOTA. Those entries are useful as a
research reference, but they depend on benchmark-specific pipelines, scene
priors, or code paths that are not yet shaped as small EdgeX task plugins.

For this C++ SDK pass, the integrated set is the production-friendly
tracking-by-detection group already compatible with the current YOLOv8 ONNX
detector path:

| Tracker | Selection reason | Reference |
|:---|:---|:---|
| ByteTrack | Strong accuracy/speed balance and simple two-stage association over high/low confidence detections. | https://arxiv.org/abs/2110.06864 |
| BoT-SORT | Higher association quality through score-fused matching and robust MOT17/MOT20 results. | https://arxiv.org/abs/2206.14651 |
| OC-SORT | Fast motion-centric association that handles non-linear motion better than plain SORT-style prediction. | https://github.com/noahcao/OC_SORT |

The benchmark matrix measures EdgeX `Task::Process()` latency for all three
using the same `yolov8n` detector and CPU OpenCV DNN backend.
