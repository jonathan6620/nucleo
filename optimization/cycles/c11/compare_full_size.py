#!/usr/bin/env python3
"""Compact, admitted N1434 comparison using one resident original weight set."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import statistics
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

STUDY = Path(__file__).resolve().parents[2]
SOURCE_PINS = {
    "baseline": (
        "cycles/c08/compare_original.py",
        "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a",
    ),
    "support": (
        "cycles/c03/production_probe.py",
        "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916",
    ),
    "adapter": (
        "cycles/c10/triangle_memory.py",
        "6c9c8268a09f628c66dc5868ef79f05fca66a8ad86ee5950e1c569f862aeac0e",
    ),
}
CAPTURE_SHA = "f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
ARMS = ("reference", "triangle_memory")
NAMES = ("single", "pair")
TOKENS = 1434
P = TOKENS * TOKENS * 128 * 2
S = TOKENS * 384 * 2
M = TOKENS * TOKENS * 2
FREE_FLOOR = 512 << 20
ALLOWANCE = 256 << 20
POLICY: dict[str, Any] = {
    "free_floor_bytes": FREE_FLOOR,
    "unmodelled_allowance_bytes": ALLOWANCE,
    "pair_plane_bytes": P,
    "single_bytes": S,
    "mask_bytes": M,
    "required_free_bytes": {
        "reference": 8 * P + S + M + ALLOWANCE + FREE_FLOOR,
        "triangle_memory": 6 * P + S + M + ALLOWANCE + FREE_FLOOR,
    },
    "retry_or_lowered_limits": False,
}
Values = dict[str, torch.Tensor]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_sources(report: dict[str, Any]) -> dict[str, Any]:
    modules = {}
    report["sources"] = {}
    for name, (relative, expected) in SOURCE_PINS.items():
        path = STUDY / relative
        require(digest(path) == expected, f"Pinned {name} source changed")
        spec = importlib.util.spec_from_file_location("_c11_" + name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        modules[name] = module
        report["sources"][name] = {"path": str(path), "sha256": expected}
    return modules


def read_inputs(
    args: argparse.Namespace, support: Any, report: dict[str, Any]
) -> tuple[Any, Values]:
    manifest = STUDY / "manifest.json"
    require(digest(manifest) == support.MANIFEST_SHA, "Parent manifest changed")
    require(
        json.loads(manifest.read_text())["tolerances"]["strict"] == LIMITS, "Strict limits changed"
    )
    require(digest(args.states) == support.STATES_SHA, "Original ordered states changed")
    require(digest(args.capture) == CAPTURE_SHA, "Actual full-size capture changed")
    states = torch.load(args.states, map_location="cpu", mmap=True, weights_only=True)
    require(
        isinstance(states, list) and len(states) == 48, "Expected 48 original state dictionaries"
    )
    hashes = [support.canonical_state(state) for state in states]
    require(len(set(hashes)) == 48, "Repeated trained states are excluded")
    capture = torch.load(args.capture, map_location="cpu", mmap=True, weights_only=True)
    require(support.canonical_state(capture["state_dict"]) == hashes[0], "Capture block0 mismatch")
    require(tuple(capture["s"].shape) == (TOKENS, 384), "Full single capture shape changed")
    require(tuple(capture["z"].shape) == (TOKENS, TOKENS, 128), "Full pair capture shape changed")
    require(capture["s"].dtype == capture["z"].dtype == torch.bfloat16, "Capture must be BF16")
    report["inputs"] = {
        "states": {"path": str(args.states), "sha256": support.STATES_SHA},
        "capture": {"path": str(args.capture), "sha256": CAPTURE_SHA},
        "checkpoint_sha256": support.CHECKPOINT_SHA,
        "canonical_state_sha256": hashes,
        "tolerance_source": {
            "path": str(manifest),
            "sha256": support.MANIFEST_SHA,
            "key": "tolerances.strict",
        },
    }
    return states, {"single": capture["s"], "pair": capture["z"]}


def runtime_projection(summary: dict[str, Any]) -> dict[str, Any]:
    t2 = max(summary[arm]["wall_ms_median"] for arm in ARMS) / 1000
    require(math.isfinite(t2) and t2 > 0, "Pilot duration must be finite and positive")
    projected = 1.25 * 20 * 24 * t2 + 120
    return {
        "slower_warmed_depth2_wall_seconds": t2,
        "formula": "1.25 * 20 * 24 * t2 + 120",
        "projected_full_stage_seconds": projected,
        "full_stage_limit_seconds": 3600,
        "eligible": projected <= 3600,
        "core_passes": 20,
        "separate_trace_passes": 2,
    }


def check_pilot(args: argparse.Namespace, report: dict[str, Any]) -> None:
    if args.depth == 2:
        require(args.pilot_result is None, "Depth2 does not consume a pilot result")
        return
    require(args.pilot_result is not None, "Depth48 requires --pilot-result")
    pilot = json.loads(args.pilot_result.read_text())
    require(
        pilot["status"] == "passed" and pilot["depth"] == 2 and pilot["tokens"] == TOKENS,
        "Pilot did not pass",
    )
    require(pilot["script_sha256"] == report["script_sha256"], "Pilot used another harness")
    require(
        pilot["limits"] == LIMITS and pilot["admission_policy"] == POLICY, "Pilot policy changed"
    )
    require(pilot["inputs"] == report["inputs"], "Pilot input/provenance differs")
    require(pilot["sources"] == report["sources"], "Pilot helper sources differ")
    require(
        pilot["numerical_gate_passed"] and len(pilot["timings"]) == 12,
        "Incomplete pilot controls/timing",
    )
    require(all(row["passed"] for row in pilot["admissions"]), "Pilot admission failed")
    require(
        pilot["gpu_guard"]["failure"] is None and not pilot["gpu_guard"]["other_compute_pids"],
        "Pilot resource guard failed",
    )
    require(
        pilot["gpu_guard"]["required_free_bytes"] == FREE_FLOOR
        and pilot["gpu_guard"]["minimum_observed_free_bytes"] >= FREE_FLOOR,
        "Pilot headroom policy did not pass",
    )
    require(pilot["trace"]["audit"]["passed"], "Pilot trace failed")
    projection = runtime_projection(pilot["summary"])
    report["pilot"] = {
        "path": str(args.pilot_result),
        "sha256": digest(args.pilot_result),
        "runtime_projection": projection,
    }
    require(projection["eligible"], "Measured depth2 runtime exceeds fixed full-stage budget")


def run(
    args: argparse.Namespace, report: dict[str, Any], modules: dict[str, Any], deadline: float
) -> None:
    support, baseline, patch = (modules[name] for name in ("support", "baseline", "adapter"))
    torch.set_num_threads(4)
    states, original = read_inputs(args, support, report)
    check_pilot(args, report)
    changed = {name: (value.float() * 0.97).to(torch.bfloat16) for name, value in original.items()}
    report["input_stats"] = {
        label: {name: support.tensor_stats(value) for name, value in inputs.items()}
        for label, inputs in (("original", original), ("changed", changed))
    }
    require(
        all(row["finite"] for rows in report["input_stats"].values() for row in rows.values()),
        "Non-finite input",
    )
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
        "Use frozen C03 Torch/Triton",
    )
    require(
        all(
            value == "0.9.1"
            for name, value in versions.items()
            if name.startswith("cuequivariance")
        ),
        "Use CuEq0.9.1",
    )
    expected_cache = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == expected_cache,
        "Use C03 LayerNorm cache",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in defaults.items():
        require(os.environ.get(name, default) == default, f"Production setting changed: {name}")
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 disabled")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "cache": str(expected_cache),
        "effective_defaults": defaults,
    }

    class FullGuard(support.DeviceGuard):  # type: ignore[name-defined, misc]
        minimum_free: int
        samples: int
        foreign_pids: set[int]
        failure: str | None

        def sample(self) -> None:
            memory = self.nv.nvmlDeviceGetMemoryInfo(self.device)
            self.minimum_free = min(self.minimum_free, int(memory.free))
            self.samples += 1
            processes = self.nv.nvmlDeviceGetComputeRunningProcesses(self.device)
            self.foreign_pids.update(int(p.pid) for p in processes if int(p.pid) != os.getpid())
            if memory.free < FREE_FLOOR:
                self.failure = f"C11 free memory below fixed 512 MiB floor: {memory.free} bytes"
            if self.foreign_pids:
                self.failure = f"Other GPU compute processes: {sorted(self.foreign_pids)}"

        def receipt(self) -> dict[str, Any]:
            result = dict(super().receipt())
            result["required_free_bytes"] = FREE_FLOOR
            return result

    guard: Any = None
    try:
        guard = FullGuard()
        require(torch.cuda.device_count() == 1, "Expected one visible Dell GPU")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(torch.cuda.get_device_capability() == (8, 9), "Expected sm89 Dell")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        for name, expected in support.SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            require(digest(path) == expected, f"Original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        blocks = [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(48)]
        for index, block in enumerate(blocks):
            block.load_state_dict(states[index], strict=True)
            require(
                isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
                "Original fused LayerNorm required",
            )
            require(
                all(p.dtype == torch.float32 and p.requires_grad for p in block.parameters()),
                "Preserve original FP32 leaf parameters",
            )
            block.cuda()
        parameter_token = patch._parameter_token(blocks)
        method_token = baseline.forward_token(blocks)
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original LayerNorm binary changed")
        report["fused_layernorm"] = {"path": str(ln_path), "sha256": LAYER_NORM_SHA}
        report["resident_weights"] = {
            "blocks": 48,
            "fp32_parameter_bytes": sum(
                p.numel() * p.element_size() for block in blocks for p in block.parameters()
            ),
            "sets": 1,
        }
        executed = blocks[: args.depth]
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        initial_counters = baseline.allocator_token()
        report["allocator_initial"] = initial_counters
        require(
            all(initial_counters[key] == 0 for key in ("num_alloc_retries", "num_ooms")),
            "Initial allocator retry/OOM counters must be zero",
        )

        def barrier() -> None:
            require(time.monotonic() < deadline, "Fixed stage runtime limit reached")
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= FREE_FLOOR, "C11 headroom below fixed 512 MiB")
            require(
                torch.cuda.current_stream().cuda_stream == 0,
                "Original LayerNorm needs legacy default stream",
            )
            counters = baseline.allocator_token()
            require(
                all(
                    counters[key] == initial_counters[key]
                    for key in ("num_alloc_retries", "num_ooms")
                ),
                "Allocator retry/OOM occurred; no retry permitted",
            )

        def identities() -> None:
            require(
                baseline.forward_token(blocks) == method_token,
                "Original instance forwards were not restored",
            )
            require(
                patch._parameter_token(blocks) == parameter_token,
                "Resident parameter identity/version changed",
            )

        def upload(inputs: Values) -> Values:
            return {name: value.to(device="cuda") for name, value in inputs.items()}

        def operation(holder: Values, sequence: list[Any]) -> Values:
            require(torch.is_autocast_enabled("cuda"), "Outer BF16 autocast must stay open")
            single, pair = holder.pop("single"), holder.pop("pair")
            for block in sequence:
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
                single.dtype == pair.dtype == torch.bfloat16, "Original BF16 boundaries changed"
            )
            return {"single": single, "pair": pair}

        def clean_epoch(label: str) -> None:
            barrier()
            identities()
            torch.cuda.empty_cache()
            barrier()
            free, total = torch.cuda.mem_get_info()
            row = {
                "epoch": label,
                "free_bytes": free,
                "total_bytes": total,
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "required_free_bytes": POLICY["required_free_bytes"],
                "arms": {arm: free >= POLICY["required_free_bytes"][arm] for arm in ARMS},
                "allocator_counters": baseline.allocator_token(),
            }
            row["passed"] = all(row["arms"].values())
            report["admissions"].append(row)
            save(args.output / "result.json", report)
            require(
                row["passed"],
                "Fixed paired full-size admission failed; no full-size allocation/retry",
            )

        def invoke(
            arm: str,
            inputs: Values,
            *,
            copy_outputs: bool = False,
            audit_backend: bool = False,
            timed: bool = False,
            stable: dict[str, int] | None = None,
            trace: bool = False,
        ) -> tuple[Values | None, dict[str, Any]]:
            identities()
            context = patch.TriangleMemory(blocks) if arm == "triangle_memory" else nullcontext()
            with context as adapter:
                token = adapter.snapshot() if adapter is not None else None
                if token is not None:
                    require(token["allocated_bytes"] == 0, "C10 must not own cached tensors")
                    report.setdefault("adapter_snapshot", token)
                barrier()
                resident_allocated = torch.cuda.memory_allocated()
                resident_reserved = torch.cuda.memory_reserved()
                holder = upload(inputs)
                barrier()
                if stable is not None:
                    require(
                        baseline.allocator_token() == stable,
                        "Device allocator counters changed during reset",
                    )
                torch.cuda.reset_peak_memory_stats()
                audit = support.BackendAudit() if audit_backend else nullcontext()
                from torch.profiler import record_function

                trace_context = record_function("cycle_measured_" + arm) if trace else nullcontext()
                with audit as observer, trace_context:
                    if timed:
                        started = time.perf_counter()
                        begin.record()
                    values = operation(holder, executed)
                    if timed:
                        end.record()
                        end.synchronize()
                        wall_ms = (time.perf_counter() - started) * 1000
                    elif trace:
                        torch.cuda.synchronize()
                require(not holder, "Operation retained GPU input holder entries")
                barrier()
                memory = {
                    "resident_allocated_bytes": resident_allocated,
                    "resident_reserved_bytes": resident_reserved,
                    "allocated_output_bytes": torch.cuda.memory_allocated(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
                memory["peak_extra_allocated_bytes"] = (
                    memory["peak_allocated_bytes"] - resident_allocated
                )
                row: dict[str, Any] = {"arm": arm, "memory": memory}
                if timed:
                    row.update({"gpu_ms": begin.elapsed_time(end), "wall_ms": wall_ms})
                if audit_backend:
                    assert observer is not None
                    counts = dict(observer.counts)
                    backend_ok = (
                        counts.get("triangle_multiplicative_update", 0) == 2 * args.depth
                        and counts.get("triangle_attention", 0)
                        == 2 * args.depth * ((TOKENS + 255) // 256)
                        and not any(v for k, v in counts.items() if k.startswith("fallback:"))
                    )
                    row["backend"] = {
                        "calls": counts,
                        "passed": backend_ok,
                        "expected": {
                            "triangle_multiplicative_update": 2 * args.depth,
                            "triangle_attention": 2 * args.depth * ((TOKENS + 255) // 256),
                        },
                    }
                    require(backend_ok, "Original CuEq dispatch/fallback mismatch")
                cpu = support.cpu_copy(values) if copy_outputs else None
                del values
                barrier()
                memory["allocated_after_release_bytes"] = torch.cuda.memory_allocated()
                memory["reserved_after_bytes"] = torch.cuda.memory_reserved()
                require(
                    memory["allocated_after_release_bytes"] == resident_allocated,
                    "GPU activation/output survived invocation",
                )
                row["allocator_counters"] = baseline.allocator_token()
                if stable is not None:
                    require(
                        row["allocator_counters"] == stable,
                        "Device allocator counters changed during measured execution",
                    )
                if adapter is not None:
                    adapter.validate()
                    require(
                        adapter.snapshot() == token,
                        "C10 adapter identities changed within invocation",
                    )
            identities()
            return cpu, row

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
            crop = {
                "single": original["single"][:128].contiguous(),
                "pair": original["pair"][:128, :128].contiguous(),
            }
            crop_holder = upload(crop)
            crop_output = operation(crop_holder, blocks)
            require(not crop_holder, "Crop holder was not consumed")
            del crop_output, crop_holder, crop
            begin.record()
            end.record()
            end.synchronize()
            clean_epoch("after_all48_n128_amp_warm")
            report["resident_after_crop_warm"] = report["admissions"][-1]
            controls: dict[str, Values] = {}
            valid = True
            for label, inputs in (
                ("original", original),
                ("changed", changed),
                ("original_again", original),
            ):
                outputs: dict[str, Values] = {}
                case: dict[str, Any] = {"input": label, "arms": {}}
                report["correctness"].append(case)
                for arm in ARMS:
                    clean_epoch("correctness_" + label + "_" + arm)
                    values_cpu, row = invoke(arm, inputs, copy_outputs=True, audit_backend=True)
                    assert values_cpu is not None
                    outputs[arm] = values_cpu
                    case["arms"][arm] = row
                case["candidate_vs_reference"] = baseline.compare(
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
                        arm: baseline.compare(support, controls[arm], outputs[arm]) for arm in ARMS
                    }
                    require(
                        all(
                            not row["exact_equal"] for row in case["changed_input_control"].values()
                        ),
                        "Changed input did not affect both arms",
                    )
                else:
                    case["repeat_control"] = {
                        arm: baseline.compare(support, controls[arm], outputs[arm]) for arm in ARMS
                    }
                    case["passed"] = case["passed"] and all(
                        row["passed"] for row in case["repeat_control"].values()
                    )
                valid = valid and case["passed"]
                save(args.output / "result.json", report)
            report["numerical_gate_passed"] = valid
            if not valid:
                report["status"] = "numerical_failure"
                report["timing_skipped"] = "Strict full-size gate failed"
                return
            for arm in reversed(ARMS):
                clean_epoch("isolated_warm_peak_" + arm)
                _, row = invoke(arm, original, timed=True)
                report["warm_epochs"].append(row)
                save(args.output / "result.json", report)
            stable = baseline.allocator_token()
            report["allocator_baseline"] = stable
            for pair_index in range(6):
                order = list(ARMS) if pair_index % 2 == 0 else list(reversed(ARMS))
                for arm in order:
                    _, row = invoke(arm, original, timed=True, stable=stable)
                    row.update({"pair": pair_index, "order": order})
                    report["timings"].append(row)
                    save(args.output / "result.json", report)
            report["summary"] = {
                arm: {
                    key + "_median": statistics.median(
                        row[key] for row in report["timings"] if row["arm"] == arm
                    )
                    for key in ("gpu_ms", "wall_ms")
                }
                for arm in ARMS
            }
            report["summary"]["paired_gpu_speedup_median"] = statistics.median(
                next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == i and row["arm"] == "reference"
                )
                / next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == i and row["arm"] == "triangle_memory"
                )
                for i in range(6)
            )
            report["timing_memory"] = {
                "arms": {
                    arm: {
                        key + "_median": statistics.median(
                            row["memory"][key] for row in report["timings"] if row["arm"] == arm
                        )
                        for key in (
                            "resident_allocated_bytes",
                            "peak_allocated_bytes",
                            "peak_extra_allocated_bytes",
                            "peak_reserved_bytes",
                        )
                    }
                    for arm in ARMS
                },
                "scope": (
                    "Stable warmed pool; CPU resets outside measured operation; "
                    "no persistent GPU gold/input"
                ),
            }
            from torch.profiler import ProfilerActivity, profile

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                profile_memory=False,
                record_shapes=False,
            ) as profiler:
                for arm in ARMS:
                    invoke(arm, original, stable=stable, trace=True)
            trace_path = args.output / "trace.json"
            profiler.export_chrome_trace(str(trace_path))
            report["trace"] = {
                "path": str(trace_path),
                "sha256": digest(trace_path),
                "separate_from_timing": True,
                "extra_passes": 2,
                "profile_memory": False,
                "record_shapes": False,
                "audit": baseline.trace_audit(trace_path),
            }
            require(report["trace"]["audit"]["passed"], "Full-size trace residency audit failed")
            if args.depth == 2:
                report["expansion"] = runtime_projection(report["summary"])
            identities()
            require(digest(ln_path) == LAYER_NORM_SHA, "LayerNorm binary changed during run")
            for relative, expected in SOURCE_PINS.values():
                require(digest(STUDY / relative) == expected, "Pinned helper changed during run")
            report["instance_methods_restored"] = True
            require(time.monotonic() < deadline, "Fixed stage runtime limit reached")
            report["status"] = "passed"
    finally:
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("states", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--depth", type=int, choices=(2, 48), required=True)
    parser.add_argument("--pilot-result", type=Path)
    args = parser.parse_args()
    for name in ("states", "capture", "output", "pilot_result"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    cap = 300 if args.depth == 2 else 3600
    started = time.monotonic()
    report: dict[str, Any] = {
        "schema": "nucleo_c11_compact_full_size_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": TOKENS,
        "depth": args.depth,
        "resident_blocks": 48,
        "limits": LIMITS,
        "admission_policy": POLICY,
        "stage_limit_seconds": cap,
        "parameter_cache": False,
        "graph": False,
        "precision": "Original BF16 CUDA autocast; FP32 parameters; CuEq0.9.1; TF32",
        "autocast_scope": "One outer context, all48 N128 warm through final full-size trace",
        "core_full_size_passes": 20,
        "separate_trace_passes": 2,
        "timing_pairs": 6,
        "correctness": [],
        "warm_epochs": [],
        "timings": [],
        "admissions": [],
        "numerical_gate_passed": False,
        "scope": "Actual1434 Pairformer boundary; not a complete fold",
    }
    save(args.output / "result.json", report)
    try:
        modules = load_sources(report)
        run(args, report, modules, started + cap)
    except Exception as error:
        report["status"] = "blocked"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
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
