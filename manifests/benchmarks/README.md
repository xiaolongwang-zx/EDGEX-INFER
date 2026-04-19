# benchmark manifests

Benchmark manifests are the tracked source of truth for latency and throughput
measurements.

## Main Registry

```text
manifests/benchmarks/latency.json
```

The registry is reviewed and committed. Raw benchmark reports are generated
under `artifacts/benchmarks/` and are ignored by git by default.

## Registry Sections

`latency.json` contains:

| Section | Purpose |
|:--------|:--------|
| `schema_version` | registry format version |
| `units` | units for latency and throughput fields |
| `method` | measurement policy and recommended sample counts |
| `backend_profiles` | named hardware/backend/runtime profiles |
| `targets` | task/model pairs to benchmark |
| `measurements` | curated measured latency rows |

## Backend Profiles

A backend profile describes one execution environment:

```json
{
  "profile_id": "cpu_opencv_dnn_local",
  "backend": "cpu",
  "hardware": "local_windows_cpu",
  "runtime": "opencv_dnn",
  "precision": "fp32",
  "status": "active"
}
```

`profile_id` is the stable key used by benchmark measurements. `backend` must
match the backend argument accepted by the demo binaries.

## Targets

A target connects the benchmark matrix to a model manifest:

```json
{
  "task": "detection",
  "model": "yolov8n",
  "manifest": "manifests/models/detection/yolov8n.yaml"
}
```

`tools/bench/run_benchmark.py` resolves model paths and smoke inputs from that
model manifest.

## Measurements

Each measurement is keyed by:

```text
task + model + profile_id
```

Running or importing a new result for the same key replaces the previous
curated entry.

Typical measurement fields:

```json
{
  "task": "classification",
  "model": "mobilenetv2",
  "profile_id": "cpu_opencv_dnn_local",
  "backend": "cpu",
  "hardware": "local_windows_cpu",
  "runtime": "opencv_dnn",
  "precision": "fp32",
  "samples": 50,
  "warmup": 5,
  "latency_ms": {
    "mean": 16.0,
    "p50": 15.8,
    "p90": 17.1,
    "p95": 17.5,
    "p99": 18.2,
    "min": 14.9,
    "max": 18.6,
    "stddev": 0.7
  },
  "throughput_fps": 62.5,
  "date": "2026-04-19",
  "commit": "8e5a7fd",
  "report": "artifacts/benchmarks/classification/mobilenetv2/cpu/.../report.json",
  "notes": "release benchmark"
}
```

## Run Benchmarks

Run one target:

```bash
python tools/bench/run_benchmark.py \
  --task classification \
  --model mobilenetv2 \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50
```

Run all targets for one backend profile:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50
```

Import a result collected on another device:

```bash
python tools/bench/latency_registry.py add \
  --task detection \
  --model yolov8n \
  --profile-id rockchip_rknn \
  --mean 8.4 \
  --p50 8.2 \
  --p95 9.4 \
  --samples 50 \
  --warmup 5 \
  --notes "RK3588 int8 release benchmark" \
  --render
```

## Regenerate Markdown

If the registry is edited manually:

```bash
python tools/bench/latency_registry.py render \
  --output docs/benchmarks/latency_matrix.md
```
