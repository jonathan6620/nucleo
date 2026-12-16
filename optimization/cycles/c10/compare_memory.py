#!/usr/bin/env python3
"""Matched 48-block BF16 comparison of original and shorter-lived triangle tensors."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

STUDY = Path(__file__).resolve().parents[2]
BASELINE_SHA = "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a"
SUPPORT_SHA = "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
NAMES = ("single", "pair")
Values = dict[str, torch.Tensor]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def save(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args: argparse.Namespace, report: dict[str, Any], support: Any, baseline: Any) -> None:
    compare = baseline.compare
    forward_token = baseline.forward_token
    allocator_token = baseline.allocator_token
    trace_audit = baseline.trace_audit
    torch.set_num_threads(4)
    states, capture = baseline.read_inputs(args, report, support)
    versions = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "triton",
            "cuequivariance",
            "cuequivariance-torch",
            "cuequivariance-ops-cu12",
            "cuequivariance-ops-torch-cu12",
        )
    }
    require(
        versions["torch"] == "2.8.0+cu128" and versions["triton"] == "3.4.0",
        "Use the frozen C03 environment",
    )
    require(
        all(
            version == "0.9.1"
            for name, version in versions.items()
            if name.startswith("cuequivariance")
        ),
        "CuEq must be exactly 0.9.1",
    )
    expected_cache = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == expected_cache,
        "Use the isolated C03 LayerNorm cache",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in defaults.items():
        require(os.environ.get(name, default) == default, f"Production setting changed: {name}")
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 disabled by environment")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "cache": str(expected_cache),
        "effective_defaults": defaults,
    }
    original = {
        "single": capture["s"][: args.tokens].contiguous().clone(),
        "pair": capture["z"][: args.tokens, : args.tokens].contiguous().clone(),
    }
    changed = {name: (value.float() * 0.97).to(torch.bfloat16) for name, value in original.items()}
    report["input_stats"] = {
        label: {name: support.tensor_stats(value) for name, value in inputs.items()}
        for label, inputs in (("original", original), ("changed", changed))
    }
    require(
        all(row["finite"] for rows in report["input_stats"].values() for row in rows.values()),
        "Non-finite input",
    )
    guard: Any = None
    try:
        guard = support.DeviceGuard()
        require(torch.cuda.device_count() == 1, "One visible Dell GPU is required")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(torch.cuda.get_device_capability(0) == (8, 9), "Expected audited sm89 Dell")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        for name, expected in support.SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            actual = digest(path)
            require(actual == expected, f"Pinned original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": actual}
        models = {
            arm: [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(48)]
            for arm in ("reference", "triangle_memory")
        }
        for blocks in models.values():
            for index, block in enumerate(blocks):
                block.load_state_dict(states[index], strict=True)
                require(
                    isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
                    "Original fused LayerNorm is required",
                )
                require(
                    all(p.dtype == torch.float32 and p.requires_grad for p in block.parameters()),
                    "Keep original FP32 leaf parameters and autocast eligibility",
                )
                block.cuda()
        original_forward_token = forward_token(models["reference"])
        candidate_forward_token = forward_token(models["triangle_memory"])
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original fused LayerNorm binary changed")
        report["fused_layernorm"] = {
            "path": str(ln_path),
            "sha256": LAYER_NORM_SHA,
            "stream": "legacy default; original source unchanged",
        }
        patch_path = Path(__file__).with_name("triangle_memory.py")
        patch_sha = digest(patch_path)
        patch = load_module("_c10_triangle_memory", patch_path)
        report["triangle_memory_source"] = {"path": str(patch_path), "sha256": patch_sha}
        buffers = {
            arm: {name: torch.empty_like(value, device="cuda") for name, value in original.items()}
            for arm in models
        }

        def barrier() -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= support.MIN_FREE, "Headroom below 1 GiB")
            require(
                torch.cuda.current_stream().cuda_stream == 0, "Original LN requires legacy default"
            )

        def reset(arm: str, inputs: Values) -> None:
            for name in NAMES:
                buffers[arm][name].copy_(inputs[name])

        def operation(arm: str) -> Values:
            require(torch.is_autocast_enabled("cuda"), "Outer CUDA autocast must remain open")
            single, pair = buffers[arm]["single"], buffers[arm]["pair"]
            for block in models[arm]:
                single, pair = block(
                    single,
                    pair,
                    pair_mask=None,
                    triangle_multiplicative="cuequivariance",
                    triangle_attention="cuequivariance",
                    inplace_safe=True,
                    chunk_size=256,
                )
            require(
                single.dtype == torch.bfloat16 and pair.dtype == torch.bfloat16,
                "Both arms must retain original BF16 boundaries",
            )
            return {"single": single, "pair": pair}

        with (
            torch.no_grad(),
            patch.TriangleMemory(models["triangle_memory"]) as adapter,
        ):
            adapter.validate()
            adapter_baseline = adapter.snapshot()
            require(adapter_baseline["allocated_bytes"] == 0, "Candidate must not cache tensors")
            report["triangle_memory_baseline"] = adapter_baseline
            require(
                forward_token(models["reference"]) == original_forward_token,
                "Candidate installation changed original module forwards",
            )

            def check_adapter() -> None:
                adapter.validate()
                require(
                    adapter.snapshot() == adapter_baseline,
                    "Triangle adapter module/parameter identities or generation changed",
                )
                require(
                    forward_token(models["reference"]) == original_forward_token,
                    "Original module forwards changed",
                )

            # One outer context stays open through correctness, warmup, timing and trace.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
                barrier()
                controls: dict[str, Values] = {}
                valid = True
                for label, inputs in (
                    ("original", original),
                    ("changed", changed),
                    ("original_again", original),
                ):
                    outputs: dict[str, Values] = {}
                    case: dict[str, Any] = {"input": label, "backend": {}}
                    report["correctness"].append(case)
                    for arm in models:
                        check_adapter()
                        reset(arm, inputs)
                        barrier()
                        with support.BackendAudit() as audit:
                            values = operation(arm)
                        barrier()
                        counts = dict(audit.counts)
                        backend_ok = (
                            counts.get("triangle_multiplicative_update", 0) == 96
                            and counts.get("triangle_attention", 0) == 96
                            and not any(v for k, v in counts.items() if k.startswith("fallback:"))
                        )
                        case["backend"][arm] = {"calls": counts, "passed": backend_ok}
                        require(backend_ok, f"CuEq backend/fallback mismatch: {arm}")
                        outputs[arm] = support.cpu_copy(values)
                        del values
                        check_adapter()
                    case["candidate_vs_reference"] = compare(
                        support, outputs["reference"], outputs["triangle_memory"]
                    )
                    require(
                        all(case["candidate_vs_reference"][name]["finite"] for name in NAMES),
                        "Non-finite output",
                    )
                    case["passed"] = case["candidate_vs_reference"]["passed"]
                    if label == "original":
                        controls = outputs
                    elif label == "changed":
                        case["changed_input_control"] = {
                            arm: compare(support, controls[arm], outputs[arm]) for arm in models
                        }
                        require(
                            all(
                                not row["exact_equal"]
                                for row in case["changed_input_control"].values()
                            ),
                            "Changed inputs did not affect both arms",
                        )
                    else:
                        case["repeat_control"] = {
                            arm: compare(support, controls[arm], outputs[arm]) for arm in models
                        }
                        case["passed"] = case["passed"] and all(
                            row["passed"] for row in case["repeat_control"].values()
                        )
                    valid = valid and case["passed"]
                    save(args.output / "result.json", report)
                report["numerical_gate_passed"] = valid
                if not valid:
                    report["status"] = "numerical_failure"
                    report["timing_skipped"] = "Strict original-math gate failed"
                    return

                for _ in range(3):
                    for arm in models:
                        reset(arm, original)
                        operation(arm)
                        barrier()
                        check_adapter()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                end.record()
                end.synchronize()
                allocator_baseline = allocator_token()
                report["allocator_baseline"] = allocator_baseline
                allocated_baseline = torch.cuda.memory_allocated()
                reserved_baseline = torch.cuda.memory_reserved()
                for pair_index in range(6):
                    order = list(models) if pair_index % 2 == 0 else list(reversed(models))
                    for arm in order:
                        check_adapter()
                        reset(arm, original)
                        barrier()
                        require(
                            allocator_token() == allocator_baseline,
                            "Allocator device-allocation counters changed before timing",
                        )
                        allocated_before = torch.cuda.memory_allocated()
                        reserved_before = torch.cuda.memory_reserved()
                        require(
                            allocated_before == allocated_baseline
                            and reserved_before == reserved_baseline,
                            "Resident memory baseline changed between measured arms",
                        )
                        torch.cuda.reset_peak_memory_stats()
                        started = time.perf_counter()
                        begin.record()
                        operation(arm)
                        end.record()
                        end.synchronize()
                        wall_ms = (time.perf_counter() - started) * 1000
                        memory = {
                            "allocated_before_bytes": allocated_before,
                            "allocated_after_bytes": torch.cuda.memory_allocated(),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "reserved_before_bytes": reserved_before,
                            "reserved_after_bytes": torch.cuda.memory_reserved(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        }
                        memory["peak_extra_allocated_bytes"] = (
                            memory["peak_allocated_bytes"] - allocated_before
                        )
                        memory["peak_extra_reserved_bytes"] = (
                            memory["peak_reserved_bytes"] - reserved_before
                        )
                        report["timings"].append(
                            {
                                "pair": pair_index,
                                "order": order,
                                "arm": arm,
                                "gpu_ms": begin.elapsed_time(end),
                                "wall_ms": wall_ms,
                                "memory": memory,
                            }
                        )
                        require(
                            memory["allocated_after_bytes"] == allocated_before,
                            "A timed invocation retained new live tensors",
                        )
                        barrier()
                        check_adapter()
                        current = allocator_token()
                        report["timings"][-1]["allocator_counters"] = current
                        require(
                            current == allocator_baseline,
                            "Allocator device-allocation counters changed in timing",
                        )
                        save(args.output / "result.json", report)
                report["summary"] = {
                    arm: {
                        "gpu_ms_median": statistics.median(
                            row["gpu_ms"] for row in report["timings"] if row["arm"] == arm
                        ),
                        "wall_ms_median": statistics.median(
                            row["wall_ms"] for row in report["timings"] if row["arm"] == arm
                        ),
                    }
                    for arm in models
                }
                report["summary"]["paired_gpu_speedup_median"] = statistics.median(
                    next(
                        row["gpu_ms"]
                        for row in report["timings"]
                        if row["pair"] == index and row["arm"] == "reference"
                    )
                    / next(
                        row["gpu_ms"]
                        for row in report["timings"]
                        if row["pair"] == index and row["arm"] == "triangle_memory"
                    )
                    for index in range(6)
                )
                report["timing_memory"] = {
                    "resident_baseline": {
                        "allocated_bytes": allocated_baseline,
                        "reserved_bytes": reserved_baseline,
                    },
                    "scope": (
                        "Peak stats reset before each timed invocation; both models and buffers "
                        "stay resident, with one shared warm autocast context. No pool flush."
                    ),
                    "arms": {
                        arm: {
                            key + "_median": statistics.median(
                                row["memory"][key] for row in report["timings"] if row["arm"] == arm
                            )
                            for key in (
                                "allocated_before_bytes",
                                "allocated_after_bytes",
                                "peak_allocated_bytes",
                                "peak_extra_allocated_bytes",
                                "reserved_before_bytes",
                                "peak_reserved_bytes",
                                "peak_extra_reserved_bytes",
                            )
                        }
                        for arm in models
                    },
                    "paired_peak_extra_allocated_reduction_bytes_median": statistics.median(
                        next(
                            row["memory"]["peak_extra_allocated_bytes"]
                            for row in report["timings"]
                            if row["pair"] == index and row["arm"] == "reference"
                        )
                        - next(
                            row["memory"]["peak_extra_allocated_bytes"]
                            for row in report["timings"]
                            if row["pair"] == index and row["arm"] == "triangle_memory"
                        )
                        for index in range(6)
                    ),
                    "allocator_end": allocator_token(),
                }
                # Profiling is separate; the shared warm AMP context remains alive.
                from torch.profiler import ProfilerActivity, profile, record_function

                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    profile_memory=True,
                    record_shapes=False,
                ) as profiler:
                    for arm in models:
                        check_adapter()
                        reset(arm, original)
                        barrier()
                        with record_function("cycle_measured_" + arm):
                            operation(arm)
                            torch.cuda.synchronize()
                        barrier()
                        check_adapter()
                        require(
                            allocator_token() == allocator_baseline,
                            "Allocator device-allocation counters changed in trace",
                        )
                trace_path = args.output / "trace.json"
                profiler.export_chrome_trace(str(trace_path))
                report["trace"] = {
                    "path": str(trace_path),
                    "sha256": digest(trace_path),
                    "separate_from_timing": True,
                    "audit": trace_audit(trace_path),
                }
                require(report["trace"]["audit"]["passed"], "Separate trace residency audit failed")
                report["triangle_memory_end"] = adapter.snapshot()
                require(
                    digest(patch_path) == patch_sha, "Triangle-memory source changed during run"
                )
                require(digest(ln_path) == LAYER_NORM_SHA, "Original LayerNorm binary changed")
                report["status"] = "passed"
        require(
            forward_token(models["reference"]) == original_forward_token,
            "Original forwards changed after candidate context exit",
        )
        require(
            forward_token(models["triangle_memory"]) == candidate_forward_token,
            "Candidate instance methods were not restored on context exit",
        )
        report["instance_methods_restored"] = True
    finally:
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("states", "capture", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=int, choices=(128, 256))
    args = parser.parse_args()
    for name in ("states", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c10_original_triangle_memory_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": 48,
        "limits": LIMITS,
        "reference": "Unmodified original 48 genuine Pairformer blocks",
        "candidate": "Same classes/FP32 weights; only earlier triangle temporary deletion",
        "parameter_cache": False,
        "intervention": "Delete ab/a/b after contraction; delete x after output normalization",
        "precision": "BF16 CUDA autocast; original FP32 parameters; CuEq0.9.1; TF32",
        "autocast_scope": "One outer context spans correctness, warmups, all pairs and trace",
        "peak_memory_scope": "Independent peak-stat reset per timed arm; same resident baseline",
        "grad_mode": "torch.no_grad, matching original prediction caller",
        "stream": "legacy default; unchanged original fused LayerNorm",
        "graph": False,
        "timing_pairs": 6,
        "warmup_pairs": 3,
        "correctness": [],
        "timings": [],
        "numerical_gate_passed": False,
        "scope": "Cropped 48-block technical pilot; no full-model throughput claim",
    }
    save(args.output / "result.json", report)
    try:
        baseline_path = STUDY / "cycles/c08/compare_original.py"
        require(digest(baseline_path) == BASELINE_SHA, "Frozen C08 helpers changed")
        baseline = load_module("_c10_crop_baseline", baseline_path)
        report["baseline_helpers"] = {"path": str(baseline_path), "sha256": BASELINE_SHA}
        support_path = STUDY / "cycles/c03/production_probe.py"
        require(digest(support_path) == SUPPORT_SHA, "Pinned C03 support changed")
        support = load_module("_c10_production_support", support_path)
        report["support"] = {"path": str(support_path), "sha256": SUPPORT_SHA}
        run(args, report, support, baseline)
    except Exception as error:
        report["status"] = "blocked"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save(args.output / "result.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "numerical_gate_passed": report["numerical_gate_passed"],
            }
        )
    )
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
