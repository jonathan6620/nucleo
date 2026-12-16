#!/usr/bin/env python3
"""C12: original BF16 pair transition in every otherwise native mixed block."""

from __future__ import annotations

import argparse
import ctypes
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
MODULE_PINS = {
    "support": (
        "cycles/c03/production_probe.py",
        "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916",
    ),
    "diagnostic": (
        "cycles/c05/diagnose_precision.py",
        "47a3ff4db1ac24421784b3a4cb4b182aacd00077147e96a7229657e9a5dd24c8",
    ),
    "baseline": (
        "cycles/c08/compare_original.py",
        "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a",
    ),
}
NATIVE_PROVENANCE = {
    "cycles/c05/precision_api.cuh": (
        "74f5675a21935868fd7abdb200182c790f4cbac357dfc542b3a762964aa5809d"
    ),
    "cycles/c05/build.json": "bdf32134cb615c6086a9ba0cb8838c1a9710d769deb9dfb5190e001ba845eb0d",
}
LIBRARY_SHA = "2501fee346a67b6860a6d4bc60397491174155370005a37b56886f88cd97d8b8"
CAPTURE_SHA = "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
PRIMITIVES_SHA = "1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef"
SNAPSHOT_PINS = {
    128: {
        "result.json": "5a0971a07d826673eb93a9e2776d7db760ec2162f7373b3e1ddf18181a1a93a8",
        "stage4_attention2.pt": "f5e53fbe0aab1be61d36dc76cab3bea136ac632337fc055d1d1ceb4974eec461",
        "stage5_pair_transition.pt": (
            "03619a717f7579a55121d1570b8e522b913bdac3af5498f2f0c08a9c2144b9c7"
        ),
        "native_full48.pt": "ae1cf85cc93ff79074488fe56138a83560c987c9776140b3a7697ac4a670cdb2",
        "original_full48.pt": "e6dcd69dbef5828c513412adb75aac5a91a325a090e876ca145ed4ce809fef3a",
    },
    256: {
        "result.json": "6b039f53bd33ad47de9b2e9517fbf5a01b4583686c72135996a8a357a2b0639c",
        "stage4_attention2.pt": "fd29c626c56530296b3945376bb94a96294db7a060331857cae716815b11a58c",
        "stage5_pair_transition.pt": (
            "5c7d527a332cb8ab46a78c1f6c1f8df97e9706df07d378d1b47755cb0247632f"
        ),
        "native_full48.pt": "b7d94fb4d3ade5dc90073c5035ddfb7a9c4f7fb7eb4f3ee2f65611f79c29445d",
        "original_full48.pt": "d0cb2c54b6f3fd7cde6724964bd8cde00a9f22fb322c481a4a0e220bc5e35ebf",
    },
}
LIMITS = {"relative_rms": 0.01, "scaled_max": 0.05}
ARMS = ("reference", "hybrid")
NAMES = ("single", "pair")
Values = dict[str, torch.Tensor]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_modules(report: dict[str, Any]) -> dict[str, Any]:
    modules = {}
    report["sources"] = {}
    for name, (relative, expected) in MODULE_PINS.items():
        path = STUDY / relative
        require(digest(path) == expected, f"Pinned {name} source changed")
        spec = importlib.util.spec_from_file_location("_c12_" + name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
        modules[name] = module
        report["sources"][name] = {"path": str(path), "sha256": expected}
    for relative, expected in NATIVE_PROVENANCE.items():
        path = STUDY / relative
        require(digest(path) == expected, f"C05 provenance changed: {relative}")
        report["sources"][relative] = {"path": str(path), "sha256": expected}
    return modules


def load_snapshots(tokens: int, support: Any, report: dict[str, Any]) -> dict[str, Any]:
    root = STUDY / "cycles/c05/export_attempt01" / f"n{tokens}_diagnostic"
    report["saved_diagnostic"] = {}
    loaded = {}
    for name, expected in SNAPSHOT_PINS[tokens].items():
        path = root / name
        require(digest(path) == expected, f"Saved C05 evidence changed: {name}")
        report["saved_diagnostic"][name] = {"path": str(path), "sha256": expected}
        if path.suffix == ".pt":
            loaded[name] = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        else:
            prior = json.loads(path.read_text())
            require(
                prior["status"] == "complete"
                and prior["tokens"] == tokens
                and prior["depth"] == 48,
                "Wrong C05 diagnostic",
            )
            require(
                prior["inputs"]["states"]["sha256"] == support.STATES_SHA
                and prior["inputs"]["capture"]["sha256"] == CAPTURE_SHA,
                "C05 input identity changed",
            )
            report["retained_native_failure"] = prior["comparisons"]["native_full48_vs_original"]
    return loaded


def compare(diagnostic: Any, support: Any, expected: Values, observed: Values) -> dict[str, Any]:
    result = diagnostic.detailed_errors(support, expected, observed)
    for name in NAMES:
        result[name]["exact_equal"] = torch.equal(expected[name].cpu(), observed[name].cpu())
    result["exact_equal"] = all(result[name]["exact_equal"] for name in NAMES)
    return dict(result)


def parameter_token(blocks: list[Any]) -> tuple[Any, ...]:
    return tuple(
        (
            id(p),
            p.data_ptr(),
            p._version,
            str(p.dtype),
            str(p.device),
            tuple(p.shape),
            tuple(p.stride()),
        )
        for block in blocks
        for p in block.parameters()
    )


def run(args: argparse.Namespace, report: dict[str, Any], modules: dict[str, Any]) -> None:
    support, diagnostic, baseline = (
        modules[name] for name in ("support", "diagnostic", "baseline")
    )
    torch.set_num_threads(4)
    args.depth = 48
    require(support.LIMITS == LIMITS, "Parent mixed limits changed")
    require(digest(args.library) == LIBRARY_SHA, "Use the immutable C05 library")
    require(digest(args.capture) == CAPTURE_SHA, "Use the exact actual C01 capture")
    states, capture, prefixes = support.read_inputs(args, report)
    require(len(prefixes) == 48, "All 48 genuine native weights must be resident")
    snapshots = load_snapshots(args.tokens, support, report)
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
    cache = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == cache,
        "Use original C03 LayerNorm cache",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in defaults.items():
        require(
            os.environ.get(name, default) == default,
            f"Production setting changed: {name}",
        )
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 disabled")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "cache": str(cache),
        "effective_defaults": defaults,
    }
    guard: Any = None
    try:
        guard = support.DeviceGuard()
        require(torch.cuda.device_count() == 1, "Expected one visible Dell GPU")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(torch.cuda.get_device_capability() == (8, 9), "Expected sm89 Dell")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
        from nucleo.model.modules import primitives
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        pins = {
            **support.SOURCE_PINS,
            "nucleo.model.modules.primitives": PRIMITIVES_SHA,
        }
        for name, expected in pins.items():
            path = Path(inspect.getfile(sys.modules[name]))
            require(digest(path) == expected, f"Original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        blocks = [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(48)]
        for index, block in enumerate(blocks):
            block.load_state_dict(states[index], strict=True)
            require(
                isinstance(block.pair_transition, primitives.Transition),
                "Original transition class required",
            )
            require(
                isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
                "Original fused LayerNorm required",
            )
            require(
                all(p.dtype == torch.float32 and p.requires_grad for p in block.parameters()),
                "Keep original FP32 leaf parameters",
            )
            block.cuda()
        methods = baseline.forward_token(blocks)
        parameters = parameter_token(blocks)
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original fused LayerNorm binary changed")
        report["fused_layernorm"] = {"path": str(ln_path), "sha256": LAYER_NORM_SHA}
        native = support.Native(args.library, args.weights, prefixes)
        stage_fn = native.lib.native_stack_run_stages
        stage_fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        stage_fn.restype = ctypes.c_int
        mask = torch.ones(args.tokens, args.tokens, device="cuda", dtype=torch.float32)
        seq = torch.ones(args.tokens, device="cuda", dtype=torch.float32)
        mixed = {
            arm: {
                "single": torch.empty(args.tokens, 384, device="cuda", dtype=torch.float32),
                "pair": torch.empty_like(original["pair"], device="cuda"),
                "mask": mask,
                "seq": seq,
            }
            for arm in ("native", "hybrid")
        }
        reference_buffers = {
            name: torch.empty_like(value, device="cuda") for name, value in original.items()
        }
        final_single = {arm: torch.empty_like(reference_buffers["single"]) for arm in mixed}
        native_baseline: tuple[int, ...] | None = None
        initial_allocator = baseline.allocator_token()
        require(
            all(initial_allocator[key] == 0 for key in ("num_alloc_retries", "num_ooms")),
            "Initial allocator retry/OOM counters must be zero",
        )
        report["allocator_initial"] = initial_allocator

        def identities() -> None:
            require(
                baseline.forward_token(blocks) == methods,
                "Original module methods changed",
            )
            require(
                parameter_token(blocks) == parameters,
                "Original parameter metadata changed",
            )

        def barrier(*, dispatched: bool = True) -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= support.MIN_FREE, "Headroom below 1 GiB")
            require(
                torch.cuda.current_stream().cuda_stream == 0,
                "Original LayerNorm needs legacy default stream",
            )
            require(native.token()[3] == 1, "Native VMM is active")
            if dispatched:
                require(
                    native.lib.native_stack_short_pair(args.tokens) == 0,
                    "Native short-pair fallback is active",
                )
            if native_baseline is not None:
                require(
                    native.token() == native_baseline,
                    "Native scratch/generation/release counters changed",
                )
            current = baseline.allocator_token()
            require(
                all(
                    current[key] == initial_allocator[key]
                    for key in ("num_alloc_retries", "num_ooms")
                ),
                "Torch allocator retry/OOM occurred",
            )

        def reset(destination: Values, inputs: Values) -> None:
            for name in NAMES:
                destination[name].copy_(inputs[name])

        def native_values(arm: str) -> Values:
            final_single[arm].copy_(mixed[arm]["single"])
            return {"single": final_single[arm], "pair": mixed[arm]["pair"]}

        def stages(arm: str, index: int, first: int, count: int) -> None:
            values = mixed[arm]
            native.check(
                stage_fn(
                    values["pair"].data_ptr(),
                    values["single"].data_ptr(),
                    mask.data_ptr(),
                    seq.data_ptr(),
                    args.tokens,
                    index,
                    first,
                    count,
                    1,
                    1,
                    1,
                )
            )

        def original_transition(index: int, pair: torch.Tensor) -> None:
            require(
                torch.is_autocast_enabled("cuda") and pair.dtype == torch.bfloat16,
                "Original BF16 transition requires outer autocast",
            )
            pair.add_(blocks[index].pair_transition(pair))

        def hybrid_step(index: int) -> None:
            stages("hybrid", index, 0, 4)
            original_transition(index, mixed["hybrid"]["pair"])
            stages("hybrid", index, 5, 1)

        def reference_step(index: int, values: Values) -> Values:
            single, pair = blocks[index](
                values["single"],
                values["pair"],
                pair_mask=None,
                triangle_multiplicative="cuequivariance",
                triangle_attention="cuequivariance",
                inplace_safe=True,
                chunk_size=256,
            )
            require(
                single.dtype == pair.dtype == torch.bfloat16,
                "Reference BF16 boundaries changed",
            )
            return {"single": single, "pair": pair}

        def operation(arm: str) -> Values:
            require(
                torch.is_autocast_enabled("cuda"),
                "One warm outer AMP scope is required",
            )
            if arm == "reference":
                values = reference_buffers
                for index in range(48):
                    values = reference_step(index, values)
                return values
            for index in range(48):
                hybrid_step(index)
            return native_values("hybrid")

        def checked_compare(expected: Values, observed: Values, label: str) -> dict[str, Any]:
            result = compare(diagnostic, support, expected, observed)
            require(all(result[name]["finite"] for name in NAMES), f"Non-finite {label}")
            return result

        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True),
        ):
            barrier(dispatched=False)
            post_attention = snapshots["stage4_attention2.pt"]["reference"]
            post_transition = snapshots["stage5_pair_transition.pt"]["reference"]
            reset(mixed["hybrid"], post_attention)
            original_transition(47, mixed["hybrid"]["pair"])
            barrier(dispatched=False)
            exact = checked_compare(
                post_transition,
                support.cpu_copy(native_values("hybrid")),
                "isolated original transition",
            )
            report["isolated_transition"] = {
                "block": 47,
                "input": "C05 original post-attention2",
                "hybrid_original_vs_saved_original": exact,
            }
            save(args.output / "result.json", report)
            require(
                exact["exact_equal"],
                "Original transition/residual subcontrol is not bitwise",
            )
            reset(mixed["native"], post_attention)
            stages("native", 47, 4, 1)
            barrier()
            report["isolated_transition"]["native_vs_original_on_identical_input"] = (
                checked_compare(
                    post_transition,
                    support.cpu_copy(native_values("native")),
                    "isolated native transition",
                )
            )
            # Unchanged full-native ABI warms every original stage and all weight mirrors.
            reset(mixed["native"], original)
            native.run(mixed["native"], 0, 48)
            barrier()
            native_full = support.cpu_copy(native_values("native"))
            native_raw_single = mixed["native"]["single"].detach().cpu().clone()
            report["native_control"] = {
                "against_saved_original": checked_compare(
                    snapshots["original_full48.pt"], native_full, "native baseline"
                ),
                "against_saved_native": checked_compare(
                    snapshots["native_full48.pt"], native_full, "native replay"
                ),
                "timing_eligible": False,
            }
            require(
                report["native_control"]["against_saved_native"]["exact_equal"],
                "Unchanged native baseline does not reproduce saved C05 output",
            )
            native_baseline = native.token()
            report["native_counter_baseline"] = list(native_baseline)
            reset(mixed["hybrid"], original)
            for index in range(48):
                stages("hybrid", index, 0, 4)
                stages("hybrid", index, 4, 1)
                stages("hybrid", index, 5, 1)
            barrier()
            routing = checked_compare(
                native_full,
                support.cpu_copy(native_values("hybrid")),
                "split-native routing",
            )
            routing["raw_fp32_single_exact"] = torch.equal(
                native_raw_single, mixed["hybrid"]["single"].detach().cpu()
            )
            report["native_control"]["split_native_vs_full_abi"] = routing
            save(args.output / "result.json", report)
            require(
                routing["exact_equal"] and routing["raw_fp32_single_exact"],
                "Native stage partition differs from unchanged full ABI",
            )
            controls: dict[str, Values] = {}
            valid = True
            for label, inputs in (
                ("original", original),
                ("changed", changed),
                ("original_again", original),
            ):
                reset(reference_buffers, inputs)
                for values in mixed.values():
                    reset(values, inputs)
                reference_values = reference_buffers
                case: dict[str, Any] = {"input": label, "blocks": [], "passed": True}
                report["correctness"].append(case)
                for index in range(48):
                    identities()
                    with support.BackendAudit() as audit:
                        reference_values = reference_step(index, reference_values)
                    backend = diagnostic.backend_receipt(audit, 2, 2)
                    require(backend["passed"], "Original CuEq dispatch/fallback mismatch")
                    native.run(mixed["native"], index, 1)
                    hybrid_step(index)
                    barrier()
                    gold = support.cpu_copy(reference_values)
                    observed_native = support.cpu_copy(native_values("native"))
                    observed_hybrid = support.cpu_copy(native_values("hybrid"))
                    row = {
                        "block": index,
                        "prefix": prefixes[index],
                        "backend": backend,
                        "native_vs_reference": checked_compare(
                            gold, observed_native, "cumulative native"
                        ),
                        "hybrid_vs_reference": checked_compare(
                            gold, observed_hybrid, "cumulative hybrid"
                        ),
                    }
                    case["blocks"].append(row)
                    case["passed"] = case["passed"] and row["hybrid_vs_reference"]["passed"]
                final = {
                    "reference": gold,
                    "native": observed_native,
                    "hybrid": observed_hybrid,
                }
                del reference_values
                if label == "original":
                    controls = final
                    report["original_replay"] = checked_compare(
                        snapshots["original_full48.pt"],
                        final["reference"],
                        "original replay",
                    )
                    save(args.output / "result.json", report)
                    require(
                        report["original_replay"]["exact_equal"],
                        "Unchanged original does not reproduce saved C05 output",
                    )
                    report["native_control"]["blockwise_vs_full_abi"] = checked_compare(
                        native_full, final["native"], "blockwise native routing"
                    )
                    require(
                        report["native_control"]["blockwise_vs_full_abi"]["exact_equal"],
                        "Native blockwise diagnostics differ from full ABI",
                    )
                    report["native_control"]["against_current_original"] = checked_compare(
                        final["reference"], native_full, "current native baseline"
                    )
                elif label == "changed":
                    case["changed_input_control"] = {
                        arm: checked_compare(controls[arm], final[arm], "changed input")
                        for arm in final
                    }
                    require(
                        all(
                            not row["exact_equal"] for row in case["changed_input_control"].values()
                        ),
                        "Changed inputs did not affect every arm",
                    )
                else:
                    case["repeat_control"] = {
                        arm: checked_compare(controls[arm], final[arm], "reset repeat")
                        for arm in final
                    }
                    case["passed"] = case["passed"] and all(
                        row["passed"] for row in case["repeat_control"].values()
                    )
                valid = valid and case["passed"]
                save(args.output / "result.json", report)
            for arm in ARMS:
                reset(reference_buffers if arm == "reference" else mixed[arm], original)
                values = operation(arm)
                barrier()
                observed = support.cpu_copy(values)
                del values
                gate = checked_compare(controls["reference"], observed, "whole-stack hybrid gate")
                gate["matches_diagnostic_exact"] = checked_compare(
                    controls[arm], observed, "timed-path routing"
                )["exact_equal"]
                report["whole_stack_gate"][arm] = gate
                require(
                    gate["matches_diagnostic_exact"],
                    "Timed operation differs from cumulative diagnostic",
                )
                valid = valid and gate["passed"]
            report["numerical_gate_passed"] = valid
            save(args.output / "result.json", report)
            if not valid:
                report["status"] = "numerical_failure"
                report["timing_skipped"] = (
                    "Existing mixed limits failed; no relaxed or native-control timing"
                )
                return
            for _ in range(3):
                for arm in ARMS:
                    reset(
                        reference_buffers if arm == "reference" else mixed[arm],
                        original,
                    )
                    operation(arm)
                    barrier()
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
            end.record()
            end.synchronize()
            stable = baseline.allocator_token()
            report["allocator_baseline"] = stable
            for pair_index in range(6):
                order = list(ARMS) if pair_index % 2 == 0 else list(reversed(ARMS))
                for arm in order:
                    identities()
                    reset(
                        reference_buffers if arm == "reference" else mixed[arm],
                        original,
                    )
                    barrier()
                    require(
                        baseline.allocator_token() == stable,
                        "Allocator counters changed before timing",
                    )
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    begin.record()
                    operation(arm)
                    end.record()
                    end.synchronize()
                    wall_ms = (time.perf_counter() - started) * 1000
                    row = {
                        "pair": pair_index,
                        "order": order,
                        "arm": arm,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": wall_ms,
                        "memory": {
                            "allocated_before_bytes": allocated,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        },
                    }
                    report["timings"].append(row)
                    barrier()
                    identities()
                    row["allocator_counters"] = baseline.allocator_token()
                    row["native_counters"] = list(native.token())
                    require(
                        row["allocator_counters"] == stable,
                        "Allocator counters changed in timing",
                    )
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
                    if row["pair"] == i and row["arm"] == "hybrid"
                )
                for i in range(6)
            )
            from torch.profiler import ProfilerActivity, profile, record_function

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
            ) as profiler:
                for arm in ARMS:
                    reset(
                        reference_buffers if arm == "reference" else mixed[arm],
                        original,
                    )
                    barrier()
                    with record_function("cycle_measured_" + arm):
                        operation(arm)
                        torch.cuda.synchronize()
                    barrier()
                    identities()
                    require(
                        baseline.allocator_token() == stable,
                        "Allocator counters changed in trace",
                    )
            trace_path = args.output / "trace.json"
            profiler.export_chrome_trace(str(trace_path))
            report["trace"] = {
                "path": str(trace_path),
                "sha256": digest(trace_path),
                "separate_from_timing": True,
                "audit": baseline.trace_audit(trace_path),
            }
            require(report["trace"]["audit"]["passed"], "Trace residency audit failed")
            report["native_counter_end"] = list(native.token())
            require(
                digest(args.library) == LIBRARY_SHA and digest(ln_path) == LAYER_NORM_SHA,
                "Pinned native/LayerNorm binary changed",
            )
            identities()
            report["status"] = "passed"
    finally:
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "weights", "states", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=(128, 256), required=True)
    args = parser.parse_args()
    for name in ("library", "weights", "states", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c12_original_pair_transition_hybrid_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": 48,
        "limits": LIMITS,
        "candidate_flags": 0,
        "graph": False,
        "parameter_cache": False,
        "precision": {
            "reference": "Original BF16/CuEq0.9.1; FP32 parameters; TF32",
            "hybrid": (
                "Native fast1/tf321 stages0-3/5; FP16 internals and FP32 single residual; "
                "original BF16 transition+BF16 add in every block"
            ),
            "final_single": "FP32 native single copied to preallocated BF16 inside operation",
            "stream": "Original Torch legacy default; explicit native legacy handle1",
        },
        "autocast_scope": "One warm outer BF16 context spans controls, warmups, timing and trace",
        "timing_pairs": 6,
        "warmup_pairs": 3,
        "correctness": [],
        "whole_stack_gate": {},
        "timings": [],
        "numerical_gate_passed": False,
        "scope": (
            "Cropped genuine48-block hybrid; native baseline is diagnostic only; "
            "no full-model claim"
        ),
    }
    save(args.output / "result.json", report)
    try:
        run(args, report, load_modules(report))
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
