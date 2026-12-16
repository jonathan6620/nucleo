"""Summarize one completed, separate profiler pass; not the timing estimate."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def main() -> None:
    source = ROOT / "export_attempt02/n256_d2/trace.json"
    events = json.loads(source.read_text())["traceEvents"]
    window = next(
        event
        for event in events
        if event.get("cat") == "user_annotation" and event.get("name") == "cycle_measured_eager"
    )
    kernels = [
        event
        for event in events
        if event.get("cat") == "kernel"
        and window["ts"] <= event.get("ts", -1) < window["ts"] + window["dur"]
    ]
    assert len(kernels) == 98
    assert len({event["args"]["stream"] for event in kernels}) == 1
    total = sum(event["dur"] for event in kernels)
    span = max(event["ts"] + event["dur"] for event in kernels) - min(
        event["ts"] for event in kernels
    )
    groups: dict[str, list[float]] = defaultdict(list)
    for event in kernels:
        name = event["name"]
        group = next(
            (
                token
                for token in (
                    "flashGridF32",
                    "sgemm",
                    "triGateK",
                    "swigluK",
                    "layerNormK",
                    "gatedAddK",
                )
                if token in name
            ),
            "other",
        )
        groups[group].append(event["dur"])
    result: dict[str, Any] = {
        "source": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "range": window["name"],
        "kernel_count": len(kernels),
        "kernel_ms": total / 1000,
        "kernel_span_ms": span / 1000,
        "kernel_fraction_of_span": total / span,
        "groups": sorted(
            [
                {
                    "name": name,
                    "calls": len(times),
                    "gpu_ms": sum(times) / 1000,
                    "fraction": sum(times) / total,
                }
                for name, times in groups.items()
            ],
            key=lambda row: row["gpu_ms"],
            reverse=True,
        ),
        "interpretation": (
            "The native pass is dominated by FP32 attention and matrix multiplication. "
            "Little inter-kernel idle time remains for graph replay to eliminate. "
            "Investigate FP32 attention parallelization and projection/activation fusion. "
            "Region costs are not predicted savings. This profiler pass is separate "
            "from the unprofiled median and does not estimate full-model speed."
        ),
    }
    (ROOT / "profile_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
