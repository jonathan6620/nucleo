#!/usr/bin/env python3
"""Matched original-math 48-block BF16 comparison with warm parameter caches."""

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
SUPPORT_SHA = "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916"
CAPTURE_SHA = "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
NAMES = ("single", "pair")
Values = dict[str, torch.Tensor]
ALLOCATOR_KEYS = (
    "segment.all.allocated",
    "segment.all.freed",
    "num_alloc_retries",
    "num_ooms",
    "num_device_alloc",
    "num_device_free",
)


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


def compare(support: Any, expected: Values, observed: Values) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in NAMES:
        row = support.errors(expected[name], observed[name])
        row["passed"] = (
            row["finite"]
            and row["relative_rms"] <= LIMITS["relative_rms"]
            and row["scaled_max"] <= LIMITS["scaled_max"]
        )
        row["exact_equal"] = torch.equal(expected[name].cpu(), observed[name].cpu())
        result[name] = row
    result["passed"] = all(result[name]["passed"] for name in NAMES)
    result["exact_equal"] = all(result[name]["exact_equal"] for name in NAMES)
    return result


def allocator_token() -> dict[str, int]:
    stats = torch.cuda.memory_stats()
    require(all(key in stats for key in ALLOCATOR_KEYS[:4]), "Missing allocator counters")
    return {key: int(stats[key]) for key in ALLOCATOR_KEYS if key in stats}


def forward_token(blocks: list[Any]) -> list[tuple[int, str, int, int]]:
    return [
        (index, name, id(type(module).forward), id(module.__dict__.get("forward")))
        for index, block in enumerate(blocks)
        for name, module in block.named_modules()
    ]


def trace_audit(path: Path) -> dict[str, Any]:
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
                "kernels": kernels,
                "forbidden_events": bad,
                "passed": kernels > 0 and not bad,
            }
        )
    return {
        "ranges": ranges,
        "passed": len(ranges) == 2 and all(row["passed"] for row in ranges),
        "driver_api_events": sum("driver" in event.get("cat", "").lower() for event in events),
        "scope": "Separate trace plus allocator/cache counters and sampled memory headroom",
    }


def read_inputs(args: argparse.Namespace, report: dict[str, Any], support: Any) -> tuple[Any, Any]:
    manifest_path = STUDY / "manifest.json"
    require(digest(manifest_path) == support.MANIFEST_SHA, "Parent threshold manifest changed")
    require(
        json.loads(manifest_path.read_text())["tolerances"]["strict"] == LIMITS,
        "Strict parent thresholds changed",
    )
    require(digest(args.states) == support.STATES_SHA, "Original ordered state file changed")
    require(digest(args.capture) == CAPTURE_SHA, "Actual C01 BF16 capture changed")
    states = torch.load(args.states, map_location="cpu", mmap=True, weights_only=True)
    require(
        isinstance(states, list) and len(states) == 48, "Expected 48 original state dictionaries"
    )
    canonical = [support.canonical_state(state) for state in states]
    require(len(set(canonical)) == 48, "Repeated trained-block states are excluded")
    capture = torch.load(args.capture, map_location="cpu", mmap=True, weights_only=True)
    require(
        support.canonical_state(capture["state_dict"]) == canonical[0], "Capture block0 mismatch"
    )
    require(
        capture["s"].dtype == torch.bfloat16 and capture["z"].dtype == torch.bfloat16,
        "Actual captured boundary must be BF16",
    )
    report["inputs"] = {
        "states": {"path": str(args.states), "sha256": support.STATES_SHA},
        "capture": {"path": str(args.capture), "sha256": CAPTURE_SHA},
        "checkpoint_sha256": support.CHECKPOINT_SHA,
        "canonical_state_sha256": canonical,
        "tolerance_source": {
            "path": str(manifest_path),
            "sha256": support.MANIFEST_SHA,
            "key": "tolerances.strict",
            "limits": LIMITS,
        },
    }
    return states, capture


def run(args: argparse.Namespace, report: dict[str, Any], support: Any) -> None:
    torch.set_num_threads(4)
    states, capture = read_inputs(args, report, support)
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
            for arm in ("reference", "parameter_cache")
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
        candidate_forward_token = forward_token(models["parameter_cache"])
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original fused LayerNorm binary changed")
        report["fused_layernorm"] = {
            "path": str(ln_path),
            "sha256": LAYER_NORM_SHA,
            "stream": "legacy default; original source unchanged",
        }
        patch_path = Path(__file__).with_name("parameter_cache.py")
        patch_sha = digest(patch_path)
        patch = load_module("_c08_parameter_cache", patch_path)
        report["parameter_cache_source"] = {"path": str(patch_path), "sha256": patch_sha}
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
            patch.ParameterCache(
                models["parameter_cache"], dtypes=(torch.bfloat16, torch.float32)
            ) as cache,
        ):
            cache.prepare()
            cache.validate()
            cache_baseline = cache.snapshot()
            report["parameter_cache_baseline"] = cache_baseline
            require(
                forward_token(models["reference"]) == original_forward_token,
                "Candidate installation changed original module forwards",
            )

            def check_cache() -> None:
                cache.validate()
                require(
                    cache.snapshot() == cache_baseline,
                    "Parameter cache pointers/generation changed",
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
                        check_cache()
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
                        check_cache()
                    case["candidate_vs_reference"] = compare(
                        support, outputs["reference"], outputs["parameter_cache"]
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
                        check_cache()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                end.record()
                end.synchronize()
                allocator_baseline = allocator_token()
                report["allocator_baseline"] = allocator_baseline
                torch.cuda.reset_peak_memory_stats()
                for pair_index in range(6):
                    order = list(models) if pair_index % 2 == 0 else list(reversed(models))
                    for arm in order:
                        check_cache()
                        reset(arm, original)
                        barrier()
                        require(
                            allocator_token() == allocator_baseline,
                            "Allocator device-allocation counters changed before timing",
                        )
                        started = time.perf_counter()
                        begin.record()
                        operation(arm)
                        end.record()
                        end.synchronize()
                        report["timings"].append(
                            {
                                "pair": pair_index,
                                "order": order,
                                "arm": arm,
                                "gpu_ms": begin.elapsed_time(end),
                                "wall_ms": (time.perf_counter() - started) * 1000,
                            }
                        )
                        barrier()
                        check_cache()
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
                        if row["pair"] == index and row["arm"] == "parameter_cache"
                    )
                    for index in range(6)
                )
                report["timing_memory"] = {
                    "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "allocator_end": allocator_token(),
                }
                # Profiling is separate; warm AMP and parameter caches remain alive.
                from torch.profiler import ProfilerActivity, profile, record_function

                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    profile_memory=True,
                    record_shapes=False,
                ) as profiler:
                    for arm in models:
                        check_cache()
                        reset(arm, original)
                        barrier()
                        with record_function("cycle_measured_" + arm):
                            values = operation(arm)
                            torch.cuda.synchronize()
                        barrier()
                        check_cache()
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
                report["parameter_cache_end"] = cache.snapshot()
                require(
                    digest(patch_path) == patch_sha, "Parameter-cache source changed during run"
                )
                require(digest(ln_path) == LAYER_NORM_SHA, "Original LayerNorm binary changed")
                report["status"] = "passed"
        require(
            forward_token(models["reference"]) == original_forward_token,
            "Original forwards changed after candidate context exit",
        )
        require(
            forward_token(models["parameter_cache"]) == candidate_forward_token,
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
        "schema": "nucleo_c08_original_parameter_cache_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": 48,
        "limits": LIMITS,
        "reference": "Unmodified original 48 genuine Pairformer blocks",
        "candidate": "Same classes/FP32 weights; instance-local parameter-only cache",
        "precision": "BF16 CUDA autocast; original FP32 parameters; CuEq0.9.1; TF32",
        "autocast_scope": "One outer context spans correctness, warmups, all pairs and trace",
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
        support_path = STUDY / "cycles/c03/production_probe.py"
        require(digest(support_path) == SUPPORT_SHA, "Pinned C03 support changed")
        support = load_module("_c08_production_support", support_path)
        report["support"] = {"path": str(support_path), "sha256": SUPPORT_SHA}
        run(args, report, support)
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
