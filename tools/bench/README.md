# edgex-bench

`tools/bench` contains the executable benchmark workflow for model latency,
throughput, raw reports, and the human-readable latency matrix.

## What Gets Measured

The latency number is `Task::Process()` latency:

```text
image preprocess + backend inference + task postprocess
```

It does not include process startup time. The runner executes the existing C++
demo binaries repeatedly and parses the latency printed by each task result.

The runner records:

- `mean`
- `p50`
- `p90`
- `p95`
- `p99`
- `min`
- `max`
- `stddev`
- `throughput_fps`
- environment metadata
- command line
- git commit

## Files

| File | Purpose |
|:-----|:--------|
| `tools/bench/run_benchmark.py` | Runs benchmarks, writes raw reports, updates the registry, regenerates the matrix |
| `tools/bench/latency_registry.py` | Manually imports or edits curated latency entries |
| `manifests/benchmarks/latency.json` | Tracked source of truth for backend profiles, benchmark targets, and curated results |
| `docs/benchmarks/latency_matrix.md` | Generated table for reading model latency by algorithm/backend |
| `artifacts/benchmarks/<task>/<model>/<algorithm>/<backend>/<timestamp>/report.json` | Raw tracking report, ignored by git |
| `artifacts/benchmarks/<task>/<model>/<backend>/<timestamp>/report.json` | Raw non-tracking report, ignored by git |

## Prerequisites

Build the examples first:

```bash
cmake -S . -B build -DEDGEX_BUILD_EXAMPLES=ON -DEDGEX_BUILD_TESTS=ON
cmake --build build
```

On Windows with MSYS2/MinGW, put MinGW runtime DLLs in `PATH` before building
or running benchmarks:

```powershell
$env:PATH='C:\msys64\mingw64\bin;' + $env:PATH
```

Models must be available under `models/`, and smoke inputs must be available
under `testdata/`. The benchmark runner resolves these paths from
`manifests/models/**/*.yaml`.

## Dry Run

Use dry run first to confirm which command will be executed:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolov8n \
  --profile-id cpu_opencv_dnn_local \
  --dry-run
```

Dry run does not execute the demo, write raw reports, or update the registry.

## Run One Model

Run one task/model on one backend profile:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolov8n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "release benchmark"
```

For quick local smoke verification:

```bash
python tools/bench/run_benchmark.py \
  --task classification \
  --model mobilenetv2 \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 3 \
  --notes "local smoke"
```

The CPU detection benchmark set includes the original YOLOv8 target plus
YOLO11 and YOLO26 exports:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo11n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 3 \
  --notes "YOLO11 CPU smoke"

python tools/bench/run_benchmark.py \
  --task detection \
  --model yolo26n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 3 \
  --notes "YOLO26 CPU smoke"
```

YOLOE is tracked as an instance segmentation target. The CPU/OpenCV DNN target
uses a COCO80-fused raw-head export so the C++ postprocess handles NMS and mask
assembly:

```bash
python tools/bench/run_benchmark.py \
  --task instance_segmentation \
  --model yoloe_26n_seg \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 3 \
  --notes "YOLOE CPU smoke"
```

For tracking targets, pass `--algorithm` to select one tracker under the same
detector model:

```bash
python tools/bench/run_benchmark.py \
  --task tracking \
  --model yolov8n \
  --algorithm bytetrack \
  --profile-id cpu_opencv_dnn_local \
  --warmup 1 \
  --samples 5 \
  --notes "tracking smoke"
```

## Run All Models For One Backend

Run every target listed in `manifests/benchmarks/latency.json` for one backend
profile:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "cpu release sweep"
```

This updates one matrix column for all supported benchmark targets.

## Run Without Updating The Matrix

Use this when you only want raw JSON reports:

```bash
python tools/bench/run_benchmark.py \
  --task segmentation \
  --model deeplabv3 \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --no-update-registry
```

The report is still written under `artifacts/benchmarks/`, but
`manifests/benchmarks/latency.json` and `docs/benchmarks/latency_matrix.md`
are left unchanged.

## Output Artifacts

Each benchmark run creates a raw report:

```text
artifacts/benchmarks/<task>/<model>/<backend>/<timestamp>/report.json
artifacts/benchmarks/<task>/<model>/<algorithm>/<backend>/<timestamp>/report.json
```

The report contains:

- model target and backend profile
- warmup/sample counts
- every sampled latency
- computed statistics
- process elapsed time statistics
- runtime command
- environment information

Generated artifacts are ignored by git. Commit only curated registry updates
and the generated Markdown matrix.

## Registry Update

By default, `run_benchmark.py` updates:

```text
manifests/benchmarks/latency.json
docs/benchmarks/latency_matrix.md
```

Registry entries are keyed by:

```text
non-tracking: task + model + profile_id
tracking: task + model + algorithm + profile_id
```

Running the same key again replaces that row with the latest curated result.

## Import External Device Results

When measurements are collected outside this runner, add them manually:

```bash
python tools/bench/latency_registry.py add \
  --task detection \
  --model yolov8n \
  --profile-id rockchip_rknn \
  --mean 8.4 \
  --p50 8.2 \
  --p90 9.1 \
  --p95 9.4 \
  --p99 10.0 \
  --min 7.9 \
  --max 10.5 \
  --throughput-fps 119.0 \
  --samples 50 \
  --warmup 5 \
  --commit <git-sha-or-release-tag> \
  --command "device command used to collect the result" \
  --report "artifacts/benchmarks/detection/yolov8n/rockchip/..." \
  --notes "RK3588 int8 release benchmark" \
  --render
```

Use manual import only for external hardware or vendor tools that cannot run
through the local C++ demos.

## Regenerate The Matrix

If `latency.json` was edited directly:

```bash
python tools/bench/latency_registry.py render \
  --output docs/benchmarks/latency_matrix.md
```

## Add A New Benchmark Target

1. Add or update the model manifest under `manifests/models/<task>/<model>.yaml`.
2. Add the target to `manifests/benchmarks/latency.json`:

```json
{
  "task": "tracking",
  "model": "yolov8n",
  "algorithm": "bytetrack",
  "manifest": "manifests/models/tracking/yolov8n.yaml",
  "repeat": 5
}
```

3. Make sure `tools/bench/run_benchmark.py` knows how to build the demo command
   for that task type.
4. Run `--dry-run`.
5. Run a smoke benchmark.
6. Run a release benchmark when the command is stable.

## Add A New Backend Profile

Add a profile under `backend_profiles` in
`manifests/benchmarks/latency.json`:

```json
{
  "profile_id": "my_backend_profile",
  "backend": "openvino",
  "hardware": "intel_core_ultra",
  "runtime": "openvino",
  "precision": "fp32",
  "status": "active"
}
```

Then run:

```bash
python tools/bench/run_benchmark.py \
  --profile-id my_backend_profile \
  --task detection \
  --model yolov8n \
  --dry-run
```

The `backend` value must match a backend name accepted by the demo binaries
such as `cpu`, `openvino`, `nvidia`, `rockchip`, `qualcomm`, `horizon`, or
`blacksesame`.

## Recommended Release Procedure

Use this procedure before publishing benchmark numbers:

1. Confirm the repo is built from the intended commit.
2. Confirm the model files match the SHA256 values in `manifests/models/`.
3. Run a dry run for the target.
4. Run `warmup=5` and `samples=50`.
5. Inspect the raw `report.json`.
6. Commit `manifests/benchmarks/latency.json` and
   `docs/benchmarks/latency_matrix.md`.
7. Keep raw reports in `artifacts/benchmarks/` locally or archive them with the
   release package.

## Troubleshooting

- `Benchmark executable not found`: build examples first with
  `-DEDGEX_BUILD_EXAMPLES=ON`.
- `Could not parse latency`: check that the demo prints `latency: <value>ms`.
- `Failed to init task`: check model paths and backend support.
- Windows DLL errors: ensure `C:\msys64\mingw64\bin` is in `PATH`.
- Slow first sample: increase warmup count so model loading and runtime caches
  do not pollute the reported samples.
