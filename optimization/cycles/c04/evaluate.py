"""Matched strict-FP32 original/native/C04 attention comparison for one fixed case."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
from native_runtime import LEGACY_STREAM, PREALLOCATION_SHAPES, NativeStack, TensorBuffers
from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
from nucleo.model.modules.pairformer import PairformerBlock

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "c01"
FLAGS = {"attention": 1}
NAMES = ("single", "pair")


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def error(reference: torch.Tensor, observed: torch.Tensor, limit: float) -> dict[str, Any]:
    a, b = reference.float(), observed.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"finite": False, "passed": False}
    delta = b - a
    rms = float(delta.square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-12))
    maximum = float(delta.abs().max() / a.abs().max().clamp_min(1e-12))
    return {
        "finite": True,
        "relative_rms": rms,
        "scaled_max": maximum,
        "passed": rms <= limit and maximum <= limit * 10,
    }


def compare(reference: TensorBuffers, observed: TensorBuffers, limit: float) -> dict[str, Any]:
    result = {name: error(reference[name], observed[name], limit) for name in NAMES}
    return {"tensors": result, "passed": all(row["passed"] for row in result.values())}


def assert_idle() -> None:
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    assert not any(int(x) != os.getpid() for x in pids.splitlines() if x.strip().isdigit()), pids


def trace_audit(path: Path, expected: int) -> dict[str, Any]:
    events = json.loads(path.read_text())["traceEvents"]
    windows = [
        event
        for event in events
        if event.get("cat") == "user_annotation"
        and event.get("name", "").startswith("cycle_measured_")
    ]
    forbidden = (
        "htod",
        "dtoh",
        "host to device",
        "device to host",
        "cudamalloc",
        "cudafree",
        "cumemalloc",
        "cumemfree",
        "cumemcreate",
        "cumemmap",
        "cumemunmap",
        "cumemaddressreserve",
        "cumemaddressfree",
        "cumemrelease",
        "unified",
        "page fault",
    )
    ranges = []
    for window in windows:
        inside = [
            event
            for event in events
            if window["ts"] <= event.get("ts", -1) < window["ts"] + window["dur"]
        ]
        bad = [
            event["name"]
            for event in inside
            if any(term in event.get("name", "").lower() for term in forbidden)
        ]
        kernels = sum(event.get("cat") == "kernel" for event in inside)
        ranges.append(
            {
                "name": window["name"],
                "kernel_events": kernels,
                "forbidden_events": bad,
                "passed": kernels > 0 and not bad,
            }
        )
    return {
        "ranges": ranges,
        "passed": len(ranges) == expected and all(r["passed"] for r in ranges),
        "driver_api_events": sum("driver" in e.get("cat", "").lower() for e in events),
        "limit": (
            "Incomplete driver visibility is supplemented by native "
            "allocation counters and headroom."
        ),
    }


def main(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(exist_ok=False)
    report: dict[str, Any] = {
        "tokens": args.tokens,
        "depth": args.depth,
        "candidate": args.candidate,
        "status": "running",
        "equivalence": [],
        "timings": [],
        "precision": "FP32 TF32off noFP8",
        "scope": (
            "Repeated captured first-block control; not BF16 production or heterogeneous depth"
        ),
        "attention_preparation": {
            "stream": LEGACY_STREAM,
            "preallocation_shapes_n_heads_rows": PREALLOCATION_SHAPES,
            "library_workspace_bytes": 4 * 1024**2,
            "before_warmup": True,
        },
    }
    save(output / "result.json", report)
    try:
        assert_idle()
        torch.set_num_threads(4)
        torch.cuda.set_stream(torch.cuda.default_stream())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        capture = torch.load(BASE / "prepared/capture.pt", map_location="cpu", weights_only=True)
        block = PairformerBlock(c_z=128, c_s=384).eval().cuda()
        block.load_state_dict(capture["state_dict"], strict=True)
        assert isinstance(block.pair_transition.layernorm1, FusedLayerNorm), (
            "Fused reference unavailable"
        )
        report["fused_layernorm_sha256"] = hashlib.sha256(
            Path(kernel().__file__).read_bytes()
        ).hexdigest()
        report["torch"] = torch.__version__
        report["gpu"] = torch.cuda.get_device_name(0)
        native = NativeStack(ROOT / "stack_stage.so", BASE / "prepared/weights")
        report["native_library_sha256"] = hashlib.sha256(
            (ROOT / "stack_stage.so").read_bytes()
        ).hexdigest()
        n, depth = args.tokens, args.depth
        original = {
            "single": capture["s"][:n].contiguous().to("cuda", torch.float32),
            "pair": capture["z"][:n, :n].contiguous().to("cuda", torch.float32),
        }
        changed = {name: value * 0.97 for name, value in original.items()}
        buffers = {name: torch.empty_like(value) for name, value in original.items()}
        buffers.update(mask=torch.ones(n, n, device="cuda"), seq=torch.ones(n, device="cuda"))

        def prepare(variant: str, inputs: TensorBuffers) -> None:
            native.select(FLAGS[args.candidate] if variant == "candidate" else 0)
            for name in NAMES:
                buffers[name].copy_(inputs[name])
            torch.cuda.synchronize()

        def operation(variant: str) -> TensorBuffers:
            if variant == "reference":
                single, pair = buffers["single"], buffers["pair"]
                for _ in range(depth):
                    single, pair = block(
                        single,
                        pair,
                        pair_mask=None,
                        inplace_safe=True,
                        triangle_multiplicative="torch",
                        triangle_attention="torch",
                        chunk_size=256,
                    )
                return {"single": single, "pair": pair}
            for index in range(depth):
                native.run(buffers, LEGACY_STREAM, index, 1)
            return buffers

        def run_copy(variant: str, inputs: TensorBuffers) -> TensorBuffers:
            prepare(variant, inputs)
            values = operation(variant)
            return {name: values[name].clone() for name in NAMES}

        variants = ["reference", "baseline", "candidate"]
        for label, inputs in [
            ("original", original),
            ("changed", changed),
            ("original_again", original),
        ]:
            reference = run_copy("reference", inputs)
            baseline = run_copy("baseline", inputs)
            candidate = run_copy("candidate", inputs)
            row: dict[str, Any] = {
                "input": label,
                "baseline_vs_reference": compare(reference, baseline, 1e-4),
                "candidate_vs_reference": compare(reference, candidate, 1e-4),
                "candidate_vs_baseline": compare(baseline, candidate, 1e-4),
            }
            row["passed"] = all(value["passed"] for key, value in row.items() if "_vs_" in key)
            report["equivalence"].append(row)
        report["equivalent"] = all(row["passed"] for row in report["equivalence"])
        if not report["equivalent"]:
            report["status"] = "rejected_numerically"
            return
        for variant in variants:
            for _ in range(3):
                prepare(variant, original)
                operation(variant)
        torch.cuda.synchronize()
        before = native.memory_token()
        assert before[3] == 1 and native.short_pair(n) == 0, "Native low-memory path active"
        stats_before = torch.cuda.memory_stats()
        minimum_free = torch.cuda.mem_get_info()[0]
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        end.record()
        end.synchronize()
        for iteration in range(18):
            order = variants[iteration % 3 :] + variants[: iteration % 3]
            if iteration % 2:
                order = order[::-1]
            for variant in order:
                prepare(variant, original)
                started = time.perf_counter()
                begin.record()
                operation(variant)
                end.record()
                end.synchronize()
                report["timings"].append(
                    {
                        "iteration": iteration,
                        "variant": variant,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": (time.perf_counter() - started) * 1000,
                    }
                )
                minimum_free = min(minimum_free, torch.cuda.mem_get_info()[0])
        after = native.memory_token()
        stats_after = torch.cuda.memory_stats()
        report["memory"] = {
            "before": list(before),
            "after": list(after),
            "minimum_free_bytes": minimum_free,
            "allocator_retries": stats_after["num_alloc_retries"]
            - stats_before["num_alloc_retries"],
            "allocator_ooms": stats_after["num_ooms"] - stats_before["num_ooms"],
        }
        assert after == before and minimum_free >= 1024**3, "Resident-memory control failed"
        assert report["memory"]["allocator_retries"] == report["memory"]["allocator_ooms"] == 0
        indexed = {
            variant: {r["iteration"]: r for r in report["timings"] if r["variant"] == variant}
            for variant in variants
        }
        report["summary"] = {
            variant: {
                key: statistics.median(r[key] for r in indexed[variant].values())
                for key in ("gpu_ms", "wall_ms")
            }
            for variant in variants
        }
        ratios = [
            indexed["baseline"][i]["gpu_ms"] / indexed["candidate"][i]["gpu_ms"] for i in range(18)
        ]
        report["paired_speedup"] = {
            "median": statistics.median(ratios),
            "range": [min(ratios), max(ratios)],
            "ratios": ratios,
        }
        profile_before = native.memory_token()
        profile_stats_before = torch.cuda.memory_stats()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            for variant in variants:
                prepare(variant, original)
                with torch.profiler.record_function("cycle_measured_" + variant):
                    operation(variant)
                    torch.cuda.synchronize()
        path = output / "trace.json"
        profiler.export_chrome_trace(str(path))
        report["trace"] = trace_audit(path, 3)
        profile_after = native.memory_token()
        profile_stats_after = torch.cuda.memory_stats()
        report["profile_memory"] = {
            "before": list(profile_before),
            "after": list(profile_after),
            "allocator_retries": profile_stats_after["num_alloc_retries"]
            - profile_stats_before["num_alloc_retries"],
            "allocator_ooms": profile_stats_after["num_ooms"]
            - profile_stats_before["num_ooms"],
            "free_bytes_after": torch.cuda.mem_get_info()[0],
        }
        assert profile_after == profile_before == before, "Native profile scratch changed"
        assert report["profile_memory"]["allocator_retries"] == 0
        assert report["profile_memory"]["allocator_ooms"] == 0
        assert report["profile_memory"]["free_bytes_after"] >= 1024**3
        report["status"] = "completed" if report["trace"]["passed"] else "residency_unresolved"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(output / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=[128, 256], required=True)
    parser.add_argument("--depth", type=int, choices=[1, 2], default=1)
    parser.add_argument("--candidate", choices=list(FLAGS), required=True)
    parser.add_argument("--output", required=True)
    with torch.inference_mode():
        main(parser.parse_args())
