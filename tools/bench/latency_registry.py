#!/usr/bin/env python3
"""Maintain EdgeX-Infer latency measurements and render Markdown tables.

The registry is intentionally JSON so it can be edited and processed with only
the Python standard library.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "manifests" / "benchmarks" / "latency.json"
DEFAULT_MARKDOWN = ROOT / "docs" / "benchmarks" / "latency_matrix.md"


def load_registry(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def find_profile(data: Dict[str, Any], profile_id: str) -> Dict[str, Any]:
    for profile in data.get("backend_profiles", []):
        if profile.get("profile_id") == profile_id:
            return profile
    raise SystemExit(f"Unknown backend profile: {profile_id}")


def measurement_key(measurement: Dict[str, Any]) -> tuple:
    return (
        measurement.get("task", ""),
        measurement.get("model", ""),
        measurement.get("algorithm", ""),
        measurement.get("profile_id", ""),
    )


def upsert_measurement(data: Dict[str, Any], measurement: Dict[str, Any]) -> None:
    key = measurement_key(measurement)
    measurements = data.setdefault("measurements", [])
    for idx, existing in enumerate(measurements):
        if measurement_key(existing) == key:
            measurements[idx] = measurement
            break
    else:
        measurements.append(measurement)

    measurements.sort(key=measurement_key)


def fmt_ms(value: Optional[float]) -> str:
    if value is None:
        return "-"
    if value >= 100:
        return f"{value:.1f}"
    if value >= 10:
        return f"{value:.2f}"
    return f"{value:.3f}"


def best_latency(latency: Dict[str, Any]) -> Optional[float]:
    for key in ("p50", "mean", "avg", "p95", "p99", "max"):
        value = latency.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def latency_cell(measurement: Optional[Dict[str, Any]]) -> str:
    if not measurement:
        return "-"
    latency = measurement.get("latency_ms", {})
    primary = best_latency(latency)
    if primary is None:
        return "-"

    parts = [f"{fmt_ms(primary)} ms"]
    if isinstance(latency.get("p95"), (int, float)):
        parts.append(f"p95 {fmt_ms(float(latency['p95']))}")
    samples = measurement.get("samples")
    if isinstance(samples, int) and samples > 0:
        parts.append(f"n={samples}")
    return "<br>".join(parts)


def profile_label(profile: Dict[str, Any]) -> str:
    backend = profile.get("backend", profile.get("profile_id", "unknown"))
    hardware = profile.get("hardware", "")
    return f"{backend}<br>{hardware}" if hardware else backend


def target_label(target: Dict[str, Any]) -> str:
    label = f"{target.get('task', '-')}: `{target.get('model', '-')}`"
    if target.get("algorithm"):
        label += f" + `{target['algorithm']}`"
    return label


def render_matrix(data: Dict[str, Any]) -> str:
    profiles = data.get("backend_profiles", [])
    targets = data.get("targets", [])
    measurements = {
        measurement_key(item): item for item in data.get("measurements", [])
    }

    lines: List[str] = []
    lines.append("# Latency Matrix")
    lines.append("")
    lines.append("Generated from `manifests/benchmarks/latency.json`.")
    lines.append("")

    method = data.get("method", {})
    if method:
        lines.append("## Method")
        lines.append("")
        lines.append(f"- Scope: {method.get('scope', '-')}")
        lines.append(
            f"- Recommended warmup runs: {method.get('recommended_warmup_runs', '-')}"
        )
        lines.append(
            f"- Recommended sample runs: {method.get('recommended_sample_runs', '-')}"
        )
        if method.get("notes"):
            lines.append(f"- Notes: {method['notes']}")
        lines.append("")

    lines.append("## Summary")
    lines.append("")
    header = ["Algorithm / Model"] + [profile_label(p) for p in profiles]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(":---" for _ in header) + "|")
    for target in targets:
        row = [target_label(target)]
        for profile in profiles:
            key = (
                target.get("task", ""),
                target.get("model", ""),
                target.get("algorithm", ""),
                profile.get("profile_id", ""),
            )
            row.append(latency_cell(measurements.get(key)))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append("## Measurement Details")
    lines.append("")
    detail_header = [
        "Task",
        "Model",
        "Algorithm",
        "Backend",
        "Hardware",
        "Runtime",
        "Precision",
        "Mean",
        "P50",
        "P90",
        "P95",
        "P99",
        "Samples",
        "Date",
        "Commit",
        "Report",
        "Notes",
    ]
    lines.append("| " + " | ".join(detail_header) + " |")
    lines.append("|" + "|".join(":---" for _ in detail_header) + "|")

    profile_by_id = {p.get("profile_id"): p for p in profiles}
    for item in sorted(data.get("measurements", []), key=measurement_key):
        profile = profile_by_id.get(item.get("profile_id"), {})
        latency = item.get("latency_ms", {})
        row = [
            item.get("task", "-"),
            f"`{item.get('model', '-')}`",
            item.get("algorithm", "-") or "-",
            item.get("backend") or profile.get("backend", "-"),
            item.get("hardware") or profile.get("hardware", "-"),
            item.get("runtime") or profile.get("runtime", "-"),
            item.get("precision") or profile.get("precision", "-"),
            fmt_ms(latency.get("mean") if isinstance(latency.get("mean"), (int, float)) else None),
            fmt_ms(latency.get("p50") if isinstance(latency.get("p50"), (int, float)) else None),
            fmt_ms(latency.get("p90") if isinstance(latency.get("p90"), (int, float)) else None),
            fmt_ms(latency.get("p95") if isinstance(latency.get("p95"), (int, float)) else None),
            fmt_ms(latency.get("p99") if isinstance(latency.get("p99"), (int, float)) else None),
            str(item.get("samples", "-")),
            item.get("date", "-"),
            item.get("commit", "-"),
            item.get("report", "-"),
            item.get("notes", "").replace("|", "\\|"),
        ]
        lines.append("| " + " | ".join(row) + " |")

    if not data.get("measurements"):
        lines.append("| - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)


def positive_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("latency values must be non-negative")
    return parsed


def add_command(args: argparse.Namespace) -> None:
    registry_path = Path(args.registry)
    data = load_registry(registry_path)
    profile = find_profile(data, args.profile_id)

    latency = {
        key: value
        for key, value in {
            "mean": args.mean,
            "p50": args.p50,
            "p90": args.p90,
            "p95": args.p95,
            "p99": args.p99,
            "min": args.min,
            "max": args.max,
        }.items()
        if value is not None
    }
    if not latency:
        raise SystemExit("At least one latency metric is required.")

    measurement = {
        "task": args.task,
        "model": args.model,
        "algorithm": args.algorithm or "",
        "profile_id": args.profile_id,
        "backend": args.backend or profile.get("backend"),
        "hardware": args.hardware or profile.get("hardware"),
        "runtime": args.runtime or profile.get("runtime"),
        "precision": args.precision or profile.get("precision"),
        "samples": args.samples,
        "warmup": args.warmup,
        "latency_ms": latency,
        "throughput_fps": args.throughput_fps,
        "date": args.date or _dt.date.today().isoformat(),
        "commit": args.commit,
        "command": args.command,
        "report": args.report,
        "notes": args.notes,
    }
    measurement = {k: v for k, v in measurement.items() if v not in (None, "")}
    upsert_measurement(data, measurement)
    save_registry(registry_path, data)

    if args.render:
        output = Path(args.output)
        write_text(output, render_matrix(data))


def render_command(args: argparse.Namespace) -> None:
    data = load_registry(Path(args.registry))
    markdown = render_matrix(data)
    if args.output == "-":
        print(markdown)
        return
    output = Path(args.output)
    write_text(output, markdown)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="Add or update one curated measurement")
    add.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    add.add_argument("--task", required=True)
    add.add_argument("--model", required=True)
    add.add_argument("--algorithm")
    add.add_argument("--profile-id", required=True)
    add.add_argument("--backend")
    add.add_argument("--hardware")
    add.add_argument("--runtime")
    add.add_argument("--precision")
    add.add_argument("--samples", type=int, default=1)
    add.add_argument("--warmup", type=int, default=0)
    add.add_argument("--mean", type=positive_float)
    add.add_argument("--p50", type=positive_float)
    add.add_argument("--p90", type=positive_float)
    add.add_argument("--p95", type=positive_float)
    add.add_argument("--p99", type=positive_float)
    add.add_argument("--min", type=positive_float)
    add.add_argument("--max", type=positive_float)
    add.add_argument("--throughput-fps", type=positive_float)
    add.add_argument("--date")
    add.add_argument("--commit", default="working-tree")
    add.add_argument("--command")
    add.add_argument("--report")
    add.add_argument("--notes", default="")
    add.add_argument("--render", action="store_true")
    add.add_argument("--output", default=str(DEFAULT_MARKDOWN))
    add.set_defaults(func=add_command)

    render = sub.add_parser("render", help="Render the Markdown latency matrix")
    render.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    render.add_argument("--output", default=str(DEFAULT_MARKDOWN))
    render.set_defaults(func=render_command)

    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
