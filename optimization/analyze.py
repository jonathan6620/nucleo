"""Verify recovered outputs and independently check the resident timing traces."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fp32_resident/export"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_trace(path: Path) -> dict[str, Any]:
    events = json.loads(path.read_text())["traceEvents"]
    windows = [
        e
        for e in events
        if e.get("cat") == "user_annotation"
        and e.get("name") in ["measured_reference", "measured_native"]
    ]
    violations = []
    for event in events:
        name = event.get("name", "")
        forbidden = any(
            word in name.lower()
            for word in ["htod", "dtoh", "unified", "page fault", "cudamallocmanaged"]
        )
        allocation = name in ["cudaMalloc", "cudaMallocAsync", "cudaFree", "cudaFreeAsync"]
        inside = any(w["ts"] <= event.get("ts", -1) < w["ts"] + w["dur"] for w in windows)
        if inside and (forbidden or allocation):
            violations.append(name)
    kernels = [e for e in events if e.get("cat") == "kernel"]
    return {
        "cpu_windows": len(windows),
        "violations": violations,
        "kernel_events": len(kernels),
        "kernel_streams": sorted({e.get("args", {}).get("stream", -1) for e in kernels}),
        "valid": len(windows) == 2 and not violations and bool(kernels),
        "sha256": sha(path),
    }


def main() -> None:
    terminal_path = OUT / "terminal.json"
    terminal = json.loads(terminal_path.read_text())
    mismatches = [
        name
        for name, digest in terminal["files"].items()
        if not (OUT / name).is_file() or sha(OUT / name) != digest
    ]
    if mismatches:
        raise RuntimeError(f"Recovered files fail verification: {mismatches}")
    rows = []
    sources = {str(terminal_path.relative_to(ROOT)): sha(terminal_path)}
    environments = {}
    for baseline, directory in [
        ("torch_layernorm", OUT),
        ("fused_layernorm", OUT / "fused_layernorm"),
    ]:
        result_path = directory / "stage_results.json"
        if not result_path.exists():
            continue
        data = json.loads(result_path.read_text())
        sources[str(result_path.relative_to(ROOT))] = sha(result_path)
        environments[baseline] = {k: data.get(k) for k in ["gpu", "torch", "precision", "status"]}
        for case in data["cases"]:
            row = {k: case[k] for k in ["mode", "stage", "label", "tokens", "errors", "equivalent"]}
            row.update(baseline=baseline, timing_valid=False)
            if "reference_prefix_vs_actual_block" in case:
                row["reference_prefix_vs_actual_block"] = case["reference_prefix_vs_actual_block"]
            if "gpu_ms" in case:
                row["trace_review"] = check_trace(
                    directory / f"fp32_stage_{case['stage']}.trace.json"
                )
                row["free_gib"] = (
                    min(case["memory"][key] for key in ["free_before_bytes", "free_after_bytes"])
                    / 2**30
                )
                row["timing_valid"] = (
                    case["equivalent"]
                    and row["trace_review"]["valid"]
                    and row["free_gib"] >= 20
                    and not case["memory"]["native_short_pair"]
                )
                timings = case["gpu_ms"]
                ratios = [
                    a / b for a, b in zip(timings["reference"], timings["native"], strict=True)
                ]
                for arm in ["reference", "native"]:
                    row[arm + "_median_ms"] = statistics.median(timings[arm])
                    row[arm + "_wall_median_ms"] = statistics.median(case["wall_ms"][arm])
                row["paired_speed_ratio"] = {
                    "median": statistics.median(ratios),
                    "min": min(ratios),
                    "max": max(ratios),
                    "n": len(ratios),
                }
            rows.append(row)
    primary = (
        "fused_layernorm"
        if any(
            r["baseline"] == "fused_layernorm"
            and r["stage"] == 6
            and r["mode"] == "fp32"
            and r["timing_valid"]
            for r in rows
        )
        else "torch_layernorm"
    )
    chosen = [row for row in rows if row["baseline"] == primary]
    old = ROOT.parent / "nucleo_cuda_20261216/export/cold/features.A101.json"
    captured = ROOT / "export/capture_log/features.A101.json"
    summary = {
        "terminal_status": terminal["status"],
        "recovered_files_verified": len(terminal["files"]),
        "primary_baseline": primary,
        "environments": environments,
        "gpu": environments[primary]["gpu"],
        "torch": environments[primary]["torch"],
        "stages": chosen,
        "all_baselines": rows,
        "sources": sources,
        "historical_features_identical": json.loads(old.read_text())
        == json.loads(captured.read_text()),
        "matched_fp32_block_equivalent": any(
            r["stage"] == 6 and r["mode"] == "fp32" and r["equivalent"] for r in chosen
        ),
        "production_block_equivalent": None,
        "trace_correction": "Select CPU user_annotation ranges; GPU names are duplicates. "
        "Raw fallback flags remain unchanged; traces are independently rechecked.",
        "excluded_attempts": [
            "First-worker nondefault-stream numerical comparisons are invalid.",
            "resident_replay setup failed before measurement.",
            "fp32_replay registration/resume failed before staging.",
        ],
        "scope": "One CP11 activation and one trained block; FP32 technical repeats; no production "
        "BF16 or full-model speed or equivalence claim.",
    }
    target = ROOT / "analysis.json"
    if target.exists():
        raise FileExistsError("Preserve prior analysis")
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "primary": primary,
                "verified_files": len(terminal["files"]),
                "valid_primary_timings": sum(row["timing_valid"] for row in chosen),
                "block_equivalent": summary["matched_fp32_block_equivalent"],
            }
        )
    )


if __name__ == "__main__":
    main()
