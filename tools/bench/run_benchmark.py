#!/usr/bin/env python3
"""Run EdgeX-Infer demos as benchmarks and update the latency registry."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import latency_registry


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "manifests" / "benchmarks" / "latency.json"
DEFAULT_MARKDOWN = ROOT / "docs" / "benchmarks" / "latency_matrix.md"
DEFAULT_ARTIFACT_ROOT = ROOT / "artifacts" / "benchmarks"

LATENCY_RE = re.compile(
    r"(?:avg_)?latency\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms",
    re.IGNORECASE,
)


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def repo_path(path: str) -> Path:
    parsed = Path(path)
    return parsed if parsed.is_absolute() else ROOT / parsed


def load_simple_yaml(path: Path) -> Dict[str, Any]:
    """Load the small manifest subset used by this repository.

    This parser intentionally handles only nested mappings and scalar lists.
    It avoids adding a PyYAML dependency for the benchmark tools.
    """

    meaningful: List[Tuple[int, str]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        meaningful.append((indent, line.strip()))

    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]

    for idx, (indent, stripped) in enumerate(meaningful):
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if stripped.startswith("- "):
            value = parse_scalar(stripped[2:].strip())
            if isinstance(parent, list):
                parent.append(value)
            continue

        if ":" not in stripped:
            continue

        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not isinstance(parent, dict):
            continue

        if value == "":
            next_is_list = (
                idx + 1 < len(meaningful)
                and meaningful[idx + 1][0] > indent
                and meaningful[idx + 1][1].startswith("- ")
            )
            obj: Any = [] if next_is_list else {}
            parent[key] = obj
            stack.append((indent, obj))
        elif value in (">-", "|-"):
            parent[key] = ""
        else:
            parent[key] = parse_scalar(value)

    return root


def parse_scalar(value: str) -> Any:
    if not value:
        return ""
    if value[0] in ("'", '"') and value[-1:] == value[0]:
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        items = [item.strip() for item in value[1:-1].split(",") if item.strip()]
        return [parse_scalar(item) for item in items]
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def nested_get(data: Dict[str, Any], path: Sequence[str]) -> Optional[Any]:
    cur: Any = data
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def as_repo_path(value: Any) -> str:
    if value is None:
        raise ValueError("missing manifest path value")
    return str(value).replace("/", os.sep)


def resolve_executable(build_dir: Path, name: str, require: bool = True) -> Path:
    candidates = [
        build_dir / "examples" / f"{name}.exe",
        build_dir / "examples" / name,
        build_dir / f"{name}.exe",
        build_dir / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if not require:
        return candidates[0]
    raise FileNotFoundError(
        f"Benchmark executable not found for {name}; build examples first under {build_dir}"
    )


def target_algorithm(target: Dict[str, Any]) -> str:
    algorithm = target.get("algorithm", "")
    return str(algorithm) if algorithm is not None else ""


def target_output(report_dir: Path, task: str, algorithm: str = "") -> Path:
    suffix = ".jpg"
    name = f"{task}_{algorithm}_output" if algorithm else f"{task}_output"
    return report_dir / f"{name}{suffix}"


def build_command(target: Dict[str, Any], profile: Dict[str, Any],
                  build_dir: Path, report_dir: Path,
                  require_executable: bool = True) -> List[str]:
    task = target["task"]
    manifest_path = ROOT / target["manifest"]
    manifest = load_simple_yaml(manifest_path)
    backend = profile.get("backend", "cpu")

    if task == "detection":
        exe = resolve_executable(build_dir, "demo_detection", require_executable)
        return [
            str(exe),
            as_repo_path(nested_get(manifest, ("model", "path"))),
            as_repo_path(nested_get(manifest, ("inputs", "image", "path"))),
            str(target_output(report_dir, task)),
            backend,
        ]

    if task == "classification":
        exe = resolve_executable(build_dir, "demo_classification", require_executable)
        return [
            str(exe),
            as_repo_path(nested_get(manifest, ("model", "path"))),
            as_repo_path(nested_get(manifest, ("inputs", "image", "path"))),
            backend,
        ]

    if task == "segmentation":
        exe = resolve_executable(build_dir, "demo_segmentation", require_executable)
        return [
            str(exe),
            as_repo_path(nested_get(manifest, ("model", "path"))),
            as_repo_path(nested_get(manifest, ("inputs", "image", "path"))),
            str(target_output(report_dir, task)),
            backend,
        ]

    if task == "instance_segmentation":
        exe = resolve_executable(build_dir, "demo_instance_segmentation", require_executable)
        return [
            str(exe),
            as_repo_path(nested_get(manifest, ("model", "files", "model", "path"))),
            as_repo_path(nested_get(manifest, ("testdata", "image", "path"))),
            str(target_output(report_dir, task)),
            as_repo_path(nested_get(manifest, ("model", "files", "labels", "path"))),
            backend,
        ]

    if task == "ocr":
        exe = resolve_executable(build_dir, "demo_ocr", require_executable)
        images = nested_get(manifest, ("inputs", "images"))
        if isinstance(images, dict) and "images" in images:
            images = images["images"]
        if not isinstance(images, list) or not images:
            raise ValueError("OCR manifest must define inputs.images")
        return [
            str(exe),
            as_repo_path(nested_get(manifest, ("models", "detection", "path"))),
            as_repo_path(nested_get(manifest, ("models", "recognition", "path"))),
            as_repo_path(images[0]),
            as_repo_path(nested_get(manifest, ("models", "charset", "path"))),
            str(target_output(report_dir, task)),
            backend,
        ]

    if task == "tracking":
        exe = resolve_executable(build_dir, "demo_tracking", require_executable)
        algorithm = target_algorithm(target)
        labels_path = nested_get(manifest, ("labels", "path"))
        if labels_path is None:
            labels_path = nested_get(manifest, ("model", "labels", "path"))
        input_path = nested_get(manifest, ("inputs", "video", "path"))
        if input_path is None:
            input_path = nested_get(manifest, ("inputs", "image", "path"))

        command = [
            str(exe),
            as_repo_path(nested_get(manifest, ("model", "path"))),
            as_repo_path(input_path),
            str(target_output(report_dir, task, algorithm)),
            as_repo_path(labels_path) if labels_path else "none",
        ]
        if algorithm:
            command.append(algorithm)
        command.append(backend)
        repeat = target.get("repeat")
        if repeat:
            command.append(f"repeat={repeat}")
        return command

    raise ValueError(f"Unsupported benchmark task: {task}")


def parse_latency(output: str) -> float:
    match = LATENCY_RE.search(output)
    if not match:
        raise ValueError(f"Could not parse latency from output:\n{output}")
    return float(match.group(1))


def run_once(command: Sequence[str], timeout: int) -> Tuple[float, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        list(command),
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark command failed with exit code {proc.returncode}:\n{proc.stdout}"
        )
    latency_ms = parse_latency(proc.stdout)
    return latency_ms, proc.stdout, elapsed_ms


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile requires non-empty values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def stats(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "min": min(values),
        "max": max(values),
        "stddev": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def current_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return "working-tree"


def environment_info() -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }


def select_targets(data: Dict[str, Any], task: Optional[str], model: Optional[str],
                   algorithm: Optional[str]) -> List[Dict[str, Any]]:
    targets = data.get("targets", [])
    selected = []
    for target in targets:
        if task and target.get("task") != task:
            continue
        if model and target.get("model") != model:
            continue
        if algorithm and target_algorithm(target) != algorithm:
            continue
        selected.append(target)
    if not selected:
        raise SystemExit("No benchmark targets matched the requested filters.")
    return selected


def run_target(target: Dict[str, Any], profile: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    task = target["task"]
    model = target["model"]
    algorithm = target_algorithm(target)
    backend = profile.get("backend", args.profile_id)
    report_parts = [repo_path(args.artifact_root), Path(task), Path(model)]
    if algorithm:
        report_parts.append(Path(algorithm))
    report_parts.extend([Path(backend), Path(timestamp)])
    report_dir = Path(*report_parts)
    report_dir.mkdir(parents=True, exist_ok=True)

    command = build_command(
        target,
        profile,
        repo_path(args.build_dir),
        report_dir,
        require_executable=not args.dry_run,
    )
    if args.dry_run:
        return {
            "task": task,
            "model": model,
            "algorithm": algorithm,
            "profile_id": args.profile_id,
            "dry_run": True,
            "command": command,
            "report_dir": str(report_dir),
        }

    warmup_outputs: List[str] = []
    sample_outputs: List[str] = []
    sample_latencies: List[float] = []
    process_elapsed_ms: List[float] = []

    for _ in range(args.warmup):
        _, output, _ = run_once(command, args.timeout)
        warmup_outputs.append(output)

    for _ in range(args.samples):
        latency_ms, output, elapsed_ms = run_once(command, args.timeout)
        sample_latencies.append(latency_ms)
        sample_outputs.append(output)
        process_elapsed_ms.append(elapsed_ms)

    latency_stats = stats(sample_latencies)
    throughput_fps = 1000.0 / latency_stats["mean"] if latency_stats["mean"] > 0 else 0.0
    report_path = report_dir / "report.json"
    report = {
        "schema_version": 1,
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "task": task,
        "model": model,
        "algorithm": algorithm,
        "manifest": target.get("manifest"),
        "profile_id": args.profile_id,
        "backend": profile.get("backend"),
        "hardware": profile.get("hardware"),
        "runtime": profile.get("runtime"),
        "precision": profile.get("precision"),
        "warmup": args.warmup,
        "samples": args.samples,
        "latencies_ms": sample_latencies,
        "latency_ms": latency_stats,
        "throughput_fps": throughput_fps,
        "process_elapsed_ms": stats(process_elapsed_ms),
        "command": command,
        "environment": environment_info(),
        "commit": args.commit or current_commit(),
        "notes": args.notes,
        "report_path": str(report_path.relative_to(ROOT)).replace("\\", "/"),
    }
    write_json(report_path, report)

    if args.keep_output:
        write_json(report_dir / "stdout.json", {
            "warmup_outputs": warmup_outputs,
            "sample_outputs": sample_outputs,
        })

    return report


def update_registry(data: Dict[str, Any], reports: Sequence[Dict[str, Any]], registry_path: Path,
                    markdown_path: Path, render: bool) -> None:
    for report in reports:
        if report.get("dry_run"):
            continue
        measurement = {
            "task": report["task"],
            "model": report["model"],
            "algorithm": report.get("algorithm", ""),
            "profile_id": report["profile_id"],
            "backend": report.get("backend"),
            "hardware": report.get("hardware"),
            "runtime": report.get("runtime"),
            "precision": report.get("precision"),
            "samples": report["samples"],
            "warmup": report["warmup"],
            "latency_ms": report["latency_ms"],
            "throughput_fps": report["throughput_fps"],
            "date": report["generated_at"].split("T", 1)[0],
            "commit": report.get("commit", "working-tree"),
            "command": " ".join(report["command"]),
            "report": report.get("report_path"),
            "notes": report.get("notes", ""),
        }
        latency_registry.upsert_measurement(data, measurement)

    latency_registry.save_registry(registry_path, data)
    if render:
        latency_registry.write_text(markdown_path, latency_registry.render_matrix(data))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--profile-id", default="cpu_opencv_dnn_local")
    parser.add_argument("--task")
    parser.add_argument("--model")
    parser.add_argument("--algorithm")
    parser.add_argument("--build-dir", default=str(ROOT / "build"))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACT_ROOT))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--commit")
    parser.add_argument("--notes", default="")
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--keep-output", action="store_true")
    parser.add_argument("--no-update-registry", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.samples <= 0:
        raise SystemExit("--samples must be > 0")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    if args.timeout <= 0:
        raise SystemExit("--timeout must be > 0")


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args)

    registry_path = repo_path(args.registry)
    data = latency_registry.load_registry(registry_path)
    profile = latency_registry.find_profile(data, args.profile_id)
    targets = select_targets(data, args.task, args.model, args.algorithm)

    reports = []
    for target in targets:
        print(
            f"[bench] {target['task']}/{target['model']}"
            f"{('/' + target_algorithm(target)) if target_algorithm(target) else ''} "
            f"on {args.profile_id} "
            f"warmup={args.warmup} samples={args.samples}"
        )
        report = run_target(target, profile, args)
        reports.append(report)
        if report.get("dry_run"):
            print("[bench] command:", " ".join(report["command"]))
        else:
            latency = report["latency_ms"]
            print(
                f"[bench] mean={latency['mean']:.3f}ms "
                f"p50={latency['p50']:.3f}ms p95={latency['p95']:.3f}ms"
            )

    if not args.dry_run and not args.no_update_registry:
        update_registry(
            data,
            reports,
            registry_path,
            repo_path(args.markdown),
            render=not args.no_render,
        )
        print(f"[bench] registry updated: {registry_path}")
        if not args.no_render:
            print(f"[bench] matrix updated: {args.markdown}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
