"""One fixed-shape cycle cell: equivalence, interleaved timing, separate trace."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from graph_runtime import CudaGraphRuntime, TensorBuffers
from native_runtime import NativeStack
from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
from nucleo.model.modules.pairformer import PairformerBlock

ROOT = Path(__file__).resolve().parent
NAMES = ("single", "pair")


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def diagnostics(reference: TensorBuffers, observed: TensorBuffers, limit: float) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in NAMES:
        a, b = reference[name], observed[name]
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        if finite:
            error = b - a
            rms = float(error.square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-12))
            maximum = float(error.abs().max() / a.abs().max().clamp_min(1e-12))
            result[name] = {
                "finite": True,
                "relative_rms": rms,
                "scaled_max": maximum,
                "passed": rms <= limit and maximum <= limit * 10,
            }
        else:
            result[name] = {"finite": False, "passed": False}
    result["passed"] = all(result[name]["passed"] for name in NAMES)
    return result


def main(args: argparse.Namespace) -> None:
    output = Path(args.output)
    output.mkdir(exist_ok=False)
    report: dict[str, Any] = {
        "tokens": args.tokens,
        "depth": args.depth,
        "status": "running",
        "scope": "Cropped actual first-block activations; repeated same trained block at depth2",
        "precision": "FP32; TF32 off; no FP8",
        "equivalence": {},
        "timings": [],
        "graphs": {},
    }
    save(output / "result.json", report)
    graphs: dict[str, CudaGraphRuntime] = {}
    try:
        pids = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        )
        active = [int(x) for x in pids.splitlines() if x.strip().isdigit()]
        assert not any(pid != os.getpid() for pid in active), f"Other GPU jobs: {active}"
        torch.cuda.set_stream(torch.cuda.default_stream())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(4)
        capture = torch.load(ROOT / "prepared/capture.pt", map_location="cpu", weights_only=True)
        block = PairformerBlock(c_z=128, c_s=384).eval().cuda()
        block.load_state_dict(capture["state_dict"], strict=True)
        assert isinstance(block.pair_transition.layernorm1, FusedLayerNorm), (
            "Fused reference unavailable"
        )
        report["fused_layernorm"] = str(kernel().__file__)
        report["fused_layernorm_sha256"] = hashlib.sha256(
            Path(report["fused_layernorm"]).read_bytes()
        ).hexdigest()
        report["torch"] = torch.__version__
        gpu = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": gpu.name,
            "memory_bytes": gpu.total_memory,
            "capability": list(torch.cuda.get_device_capability(0)),
        }
        n, depth = args.tokens, args.depth
        original = {
            "single": capture["s"][:n].contiguous().to("cuda", torch.float32),
            "pair": capture["z"][:n, :n].contiguous().to("cuda", torch.float32),
        }
        changed = {key: value * 0.97 for key, value in original.items()}
        mask = torch.ones(n, n, device="cuda")
        seq = torch.ones(n, device="cuda")
        buffers = {key: torch.empty_like(value) for key, value in original.items()}
        buffers.update(mask=mask, seq=seq)
        native = NativeStack(ROOT / "stack_stage.so", ROOT / "prepared/weights")

        def native_eager(values: TensorBuffers, stream: int) -> None:
            for index in range(depth):
                native.run(values, stream, index, 1)

        def native_batch(values: TensorBuffers, stream: int) -> None:
            native.run(values, stream, 0, depth)

        def reset(inputs: TensorBuffers) -> None:
            for key in NAMES:
                buffers[key].copy_(inputs[key])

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
            if variant == "eager":
                native_eager(buffers, 1)
            elif variant == "batched":
                native_batch(buffers, 1)
            else:
                return graphs[variant].replay()
            return buffers

        def prepare(variant: str, inputs: TensorBuffers) -> None:
            if variant in graphs:
                graphs[variant].reset_inputs(inputs)
            else:
                reset(inputs)
            torch.cuda.synchronize()

        def run_copy(variant: str, inputs: TensorBuffers) -> TensorBuffers:
            prepare(variant, inputs)
            values = operation(variant)
            return {key: values[key].clone() for key in NAMES}

        valid = ["reference"]
        expected = {
            label: run_copy("reference", values)
            for label, values in [("original", original), ("changed", changed)]
        }
        report["input_change_control"] = diagnostics(
            expected["original"], expected["changed"], 1e-6
        )
        assert not report["input_change_control"]["passed"], "Changed input is not distinguishable"
        eager_values: dict[str, TensorBuffers] = {}
        for variant in ("eager", "batched", "graph", "combined"):
            if variant == "combined" and not all(k in valid for k in ("batched", "graph")):
                report["equivalence"][variant] = {
                    "passed": False,
                    "reason": "Independent gate failed",
                }
                continue
            if variant in ("graph", "combined"):
                owned = {key: torch.empty_like(value) for key, value in original.items()}
                owned.update(mask=mask, seq=seq)
                graph = CudaGraphRuntime(
                    native_eager if variant == "graph" else native_batch,
                    owned,
                    input_names=NAMES,
                    resources=(native,),
                    resource_probe=native.memory_token,
                )
                graphs[variant] = graph
                report["graphs"][variant] = asdict(graph.build(original, warmup=3))
            comparisons = []
            for label, inputs in [
                ("original", original),
                ("changed", changed),
                ("original_again", original),
            ]:
                values = run_copy(variant, inputs)
                reference_key = "changed" if label == "changed" else "original"
                comparison: dict[str, Any] = {
                    "input": label,
                    "vs_reference": diagnostics(expected[reference_key], values, 1e-4),
                }
                if variant == "eager":
                    eager_values[reference_key] = values
                else:
                    comparison["vs_eager"] = diagnostics(eager_values[reference_key], values, 1e-6)
                comparison["passed"] = all(
                    v["passed"] for k, v in comparison.items() if k.startswith("vs_")
                )
                comparisons.append(comparison)
            passed = all(v["passed"] for v in comparisons)
            report["equivalence"][variant] = {"passed": passed, "comparisons": comparisons}
            if passed:
                valid.append(variant)
            save(output / "result.json", report)
            if variant == "eager" and not passed:
                raise RuntimeError("Native baseline differs from fused Nucleo reference")
        report["short_pair"] = native.short_pair(n)
        assert report["short_pair"] == 0, "Memory fallback active"
        for variant in valid:
            for _ in range(3):
                prepare(variant, original)
                operation(variant)
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        end.record()
        end.synchronize()
        min_free = torch.cuda.mem_get_info()[0]
        scratch_before = native.memory_token()
        assert scratch_before[3] == 1, "Native VMM page path active"
        allocator_before = torch.cuda.memory_stats()
        for iteration in range(16):
            order = valid[iteration % len(valid) :] + valid[: iteration % len(valid)]
            if iteration % 2:
                order = order[::-1]
            for variant in order:
                prepare(variant, original)
                started = time.perf_counter()
                begin.record()
                operation(variant)
                end.record()
                end.synchronize()
                wall_ms = (time.perf_counter() - started) * 1000
                report["timings"].append(
                    {
                        "iteration": iteration,
                        "variant": variant,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": wall_ms,
                    }
                )
                min_free = min(min_free, torch.cuda.mem_get_info()[0])
        assert native.memory_token() == scratch_before, "Native scratch changed during timing"
        allocator_after = torch.cuda.memory_stats()
        report["memory"] = {
            "allocator_retry_delta": allocator_after["num_alloc_retries"]
            - allocator_before["num_alloc_retries"],
            "allocator_oom_delta": allocator_after["num_ooms"] - allocator_before["num_ooms"],
            "min_free_bytes": min_free,
            "scratch_bytes": native.scratch_bytes(),
            "native_memory_token_before": list(scratch_before),
            "native_memory_token_after": list(native.memory_token()),
            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
            "required_headroom_bytes": 1024**3,
        }
        assert min_free >= 1024**3, "Insufficient declared memory headroom"
        assert report["memory"]["allocator_retry_delta"] == 0, "Allocator retry during timing"
        assert report["memory"]["allocator_oom_delta"] == 0, "Allocator OOM during timing"
        report["summary"] = {}
        for variant in valid:
            rows = [r for r in report["timings"] if r["variant"] == variant]
            report["summary"][variant] = {
                key: statistics.median(r[key] for r in rows) for key in ("gpu_ms", "wall_ms")
            }
        baseline = {r["iteration"]: r for r in report["timings"] if r["variant"] == "eager"}
        for variant in valid:
            ratios = [
                baseline[r["iteration"]]["gpu_ms"] / r["gpu_ms"]
                for r in report["timings"]
                if r["variant"] == variant
            ]
            report["summary"][variant]["paired_speedup_vs_eager"] = statistics.median(ratios)
            report["summary"][variant]["paired_speedup_range"] = [min(ratios), max(ratios)]
        # Separate trace prevents profiler overhead from contaminating the speed estimate.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            for variant in valid:
                prepare(variant, original)
                with torch.profiler.record_function("cycle_measured_" + variant):
                    operation(variant)
                    torch.cuda.synchronize()
        trace = output / "trace.json"
        profiler.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
        windows = [
            e
            for e in events
            if e.get("cat") == "user_annotation" and e.get("name", "").startswith("cycle_measured_")
        ]
        audits = []
        for window in windows:
            lo, hi = window["ts"], window["ts"] + window["dur"]
            inside = [e for e in events if lo <= e.get("ts", -1) < hi]
            forbidden = [
                e["name"]
                for e in inside
                if any(
                    term in e.get("name", "").lower()
                    for term in (
                        "htod",
                        "dtoh",
                        "host to device",
                        "device to host",
                        "cudamalloc",
                        "cudafree",
                        "uvm",
                        "pagefault",
                        "page fault",
                        "cumemalloc",
                        "cumemfree",
                        "cumemcreate",
                        "cumemmap",
                        "cumemunmap",
                        "cumemaddressreserve",
                        "cumemaddressfree",
                        "cumemrelease",
                        "unified",
                    )
                )
            ]
            kernels = sum(e.get("cat") == "kernel" for e in inside)
            audits.append(
                {
                    "range": window["name"],
                    "kernel_events": kernels,
                    "forbidden_events": forbidden,
                    "passed": kernels > 0 and not forbidden,
                }
            )
        driver_events = [e for e in events if "driver" in e.get("cat", "").lower()]
        report["trace_audit"] = {
            "driver_api_events": len(driver_events),
            "coverage_limit": (
                "Profiler may omit driver APIs; interpret together with fixed scratch, "
                "allocator stats, free memory and the pinned allocator implementation."
            ),
            "ranges": audits,
            "passed": len(windows) == len(valid) and all(a["passed"] for a in audits),
        }
        report["status"] = (
            "completed" if report["trace_audit"]["passed"] and len(valid) == 5 else "partial"
        )
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save(output / "result.json", report)
        for graph in graphs.values():
            graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=[128, 256], required=True)
    parser.add_argument("--depth", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", required=True)
    with torch.inference_mode():
        main(parser.parse_args())
