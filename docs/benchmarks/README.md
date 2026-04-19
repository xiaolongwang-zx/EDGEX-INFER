# Benchmarks

This directory is the documentation entry point for model latency results.

## Read The Current Results

Open the generated latency table:

```text
docs/benchmarks/latency_matrix.md
```

The table is organized by:

- algorithm task
- model name
- backend profile
- hardware/runtime profile
- latency statistics
- raw report path when available

## Run A Benchmark

Build the demos first:

```bash
cmake -S . -B build -DEDGEX_BUILD_EXAMPLES=ON -DEDGEX_BUILD_TESTS=ON
cmake --build build
```

Run one model:

```bash
python tools/bench/run_benchmark.py \
  --task detection \
  --model yolov8n \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50 \
  --notes "release benchmark"
```

Run every benchmark target for a backend profile:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --warmup 5 \
  --samples 50
```

Inspect commands without running anything:

```bash
python tools/bench/run_benchmark.py \
  --profile-id cpu_opencv_dnn_local \
  --dry-run
```

## Data Flow

```text
manifests/benchmarks/latency.json
        |
        v
tools/bench/run_benchmark.py
        |
        +--> build/examples/demo_*
        |
        +--> artifacts/benchmarks/<task>/<model>/<backend>/<timestamp>/report.json
        +--> artifacts/benchmarks/<task>/<model>/<algorithm>/<backend>/<timestamp>/report.json
        |
        +--> manifests/benchmarks/latency.json
        |
        +--> docs/benchmarks/latency_matrix.md
```

## Where Data Lives

| Path | Commit? | Purpose |
|:-----|:--------|:--------|
| `manifests/benchmarks/latency.json` | yes | curated latency registry |
| `docs/benchmarks/latency_matrix.md` | yes | generated human-readable table |
| `artifacts/benchmarks/**/report.json` | no by default | raw per-run report |
| `tools/bench/run_benchmark.py` | yes | executable benchmark runner |
| `tools/bench/latency_registry.py` | yes | manual import and matrix renderer |

## Measurement Policy

- Release numbers should use `warmup=5` and `samples=50`.
- Quick local smoke numbers may use fewer samples, but `notes` must say so.
- The recorded latency is `Task::Process()` latency, including preprocess,
  backend inference, and postprocess.
- Raw reports should be preserved for release validation, but they are ignored
  by git by default.
- For external devices that cannot run this runner, import results through
  `tools/bench/latency_registry.py add`.

## More Details

Use the detailed operation manual:

```text
tools/bench/README.md
```

Use the tracking algorithm selection note:

```text
docs/benchmarks/tracking_selection.md
```

Use the registry schema notes:

```text
manifests/benchmarks/README.md
```
