#!/usr/bin/env python3
"""C13: selective BF16 single-transition weight storage, unchanged original math."""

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
MODULE_PINS = {
    "support": (
        "cycles/c03/production_probe.py",
        "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916",
    ),
    "baseline": (
        "cycles/c08/compare_original.py",
        "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a",
    ),
}
PREPARATION_SHA = "4cffb30df5fda282fed057258f91b9690a6cb23ef4c2ccd4895a1060fafa066f"
PRIMITIVES_SHA = "1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
WHITELIST = frozenset(
    {
        "single_transition.linear_no_bias_a.weight",
        "single_transition.linear_no_bias_b.weight",
        "single_transition.linear_no_bias.weight",
    }
)
EXPECTED_BYTES = {"reference": 589602816, "bf16_weights": 419733504}
NAMES = ("single", "pair")
ARMS = ("reference", "bf16_weights")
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


def load_module(name: str, path: Path, expected: str) -> Any:
    require(digest(path) == expected, f"Pinned source changed: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def parameter_token(blocks: list[Any]) -> tuple[Any, ...]:
    return tuple(
        (
            index,
            name,
            id(parameter),
            parameter.data_ptr(),
            parameter._version,
            str(parameter.dtype),
            str(parameter.device),
            tuple(parameter.shape),
            tuple(parameter.stride()),
            parameter.storage_offset(),
            parameter.requires_grad,
        )
        for index, block in enumerate(blocks)
        for name, parameter in block.named_parameters()
    )


def parameter_bytes(blocks: list[Any]) -> dict[str, int]:
    selected = unselected = count = 0
    for block in blocks:
        for name, parameter in block.named_parameters():
            size = parameter.numel() * parameter.element_size()
            if name in WHITELIST:
                selected += size
                count += 1
            else:
                unselected += size
    return {
        "total": selected + unselected,
        "selected": selected,
        "unselected": unselected,
        "selected_tensor_count": count,
    }


def verify_cpu_parameters(models: dict[str, list[Any]], states: Any) -> dict[str, Any]:
    """Check the converter independently, before either model is placed on CUDA."""
    receipt: dict[str, Any] = {"blocks": []}
    for index in range(48):
        original = dict(models["reference"][index].named_parameters())
        candidate = dict(models["bf16_weights"][index].named_parameters())
        state = states[index]
        require(set(original) == set(candidate) == set(state), "Parameter/checkpoint keys differ")
        require(WHITELIST <= set(original), "Missing selected transition weights")
        for name, expected in original.items():
            observed = candidate[name]
            require(expected.device.type == observed.device.type == "cpu", "Prepare on CPU")
            require(expected.dtype == torch.float32, "Reference parameter dtype changed")
            require(expected.requires_grad and observed.requires_grad, "Leaf eligibility changed")
            require(
                torch.equal(expected, state[name]), f"Reference parameter changed: {index}:{name}"
            )
            require(
                expected.data_ptr() != observed.data_ptr(), "The two models share parameter storage"
            )
            if name in WHITELIST:
                require(observed.dtype == torch.bfloat16, "Selected weight is not BF16")
                target = state[name].to(torch.bfloat16)
            else:
                require(observed.dtype == torch.float32, "Unselected weight dtype changed")
                target = state[name]
            require(torch.equal(observed, target), f"Candidate value mismatch: {index}:{name}")
        receipt["blocks"].append({"block": index, "parameters": len(original), "passed": True})
    receipt["stored_parameter_bytes"] = {arm: parameter_bytes(models[arm]) for arm in ARMS}
    for arm in ARMS:
        row = receipt["stored_parameter_bytes"][arm]
        require(row["total"] == EXPECTED_BYTES[arm], f"Unexpected stored bytes for {arm}")
        require(row["selected_tensor_count"] == 144, "Expected three selected weights per block")
    receipt["passed"] = True
    return receipt


def verify_cuda_parameters(models: dict[str, list[Any]]) -> dict[str, Any]:
    """Compare candidate storage with actual GPU casts, outside AMP and measurement."""
    require(not torch.is_autocast_enabled("cuda"), "GPU value proof must precede warm AMP")
    selected = unselected = 0
    with torch.no_grad():
        for index in range(48):
            original = dict(models["reference"][index].named_parameters())
            candidate = dict(models["bf16_weights"][index].named_parameters())
            for name, expected in original.items():
                observed = candidate[name]
                require(expected.device == observed.device, "Parameter devices differ")
                require(expected.device.type == "cuda", "GPU parameter proof needs CUDA storage")
                require(expected.data_ptr() != observed.data_ptr(), "Model storage aliases")
                if name in WHITELIST:
                    converted = expected.to(dtype=torch.bfloat16)
                    equal = torch.equal(observed, converted)
                    del converted
                    selected += 1
                else:
                    equal = torch.equal(observed, expected)
                    unselected += 1
                require(equal, f"GPU parameter value mismatch: {index}:{name}")
    return {
        "selected_gpu_bf16_cast_exact": True,
        "unselected_gpu_exact": True,
        "selected_tensor_count": selected,
        "unselected_tensor_count": unselected,
        "outside_autocast_and_timing": True,
    }


def memory_snapshot() -> dict[str, int]:
    stats = torch.cuda.memory_stats()
    keys = (
        "allocated_bytes.all.current",
        "requested_bytes.all.current",
        "reserved_bytes.all.current",
        "active_bytes.all.current",
        "allocated_bytes.all.peak",
        "requested_bytes.all.peak",
        "reserved_bytes.all.peak",
    )
    require(all(key in stats for key in keys), "Missing allocated/requested memory statistics")
    return {key: int(stats[key]) for key in keys}


def run(args: argparse.Namespace, report: dict[str, Any], modules: dict[str, Any]) -> None:
    support, baseline = modules["support"], modules["baseline"]
    torch.set_num_threads(4)
    require(baseline.LIMITS == LIMITS, "Strict comparison thresholds changed")
    states, capture = baseline.read_inputs(args, report, support)
    require(capture["s"].shape[0] >= args.tokens, "Crop exceeds captured single input")
    require(min(capture["z"].shape[:2]) >= args.tokens, "Crop exceeds captured pair input")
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
            version == "0.9.1"
            for name, version in versions.items()
            if name.startswith("cuequivariance")
        ),
        "Use CuEq 0.9.1",
    )
    cache_path = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == cache_path,
        "Use unchanged C03 LayerNorm cache",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in defaults.items():
        require(os.environ.get(name, default) == default, f"Production setting changed: {name}")
    require(
        "CUEQ_TRITON_TUNING" not in os.environ,
        "Unset CUEQ_TRITON_TUNING for the frozen default policy",
    )
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 disabled by environment")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "cache": str(cache_path),
        "effective_defaults": defaults,
        "CUEQ_TRITON_TUNING": None,
    }
    preparation_path = Path(__file__).with_name("prepare_weights.py")
    preparation = load_module("_c13_weight_preparation", preparation_path, PREPARATION_SHA)
    report["preparation_source"] = {"path": str(preparation_path), "sha256": PREPARATION_SHA}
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
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        pins = {**support.SOURCE_PINS, "nucleo.model.modules.primitives": PRIMITIVES_SHA}
        for name, expected in pins.items():
            path = Path(inspect.getfile(sys.modules[name]))
            require(digest(path) == expected, f"Original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        models = {
            arm: [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(48)] for arm in ARMS
        }
        for blocks in models.values():
            for index, block in enumerate(blocks):
                block.load_state_dict(states[index], strict=True)
                require(
                    isinstance(block.single_transition.layernorm1, FusedLayerNorm),
                    "Keep original single-transition LayerNorm",
                )
                require(
                    all(p.dtype == torch.float32 and p.requires_grad for p in block.parameters()),
                    "Load original FP32 leaf parameters",
                )
        methods = {arm: baseline.forward_token(models[arm]) for arm in ARMS}
        report["preparation"] = preparation.prepare_single_transition_weights(
            models["bf16_weights"]
        )
        preparation.validate_prepared_weights(models["bf16_weights"], report["preparation"])
        report["cpu_parameter_proof"] = verify_cpu_parameters(models, states)
        for arm in ARMS:
            require(
                baseline.forward_token(models[arm]) == methods[arm],
                "Preparation changed module forwards",
            )
            for block in models[arm]:
                block.cuda()
        report["gpu_parameter_proof"] = verify_cuda_parameters(models)
        report["stored_parameter_bytes"] = {arm: parameter_bytes(models[arm]) for arm in ARMS}
        require(
            report["stored_parameter_bytes"]
            == report["cpu_parameter_proof"]["stored_parameter_bytes"],
            "Device placement changed parameter bytes",
        )
        parameters = {arm: parameter_token(models[arm]) for arm in ARMS}
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original LayerNorm binary changed")
        report["fused_layernorm"] = {
            "path": str(ln_path),
            "sha256": LAYER_NORM_SHA,
            "stream": "legacy default",
        }
        buffers = {
            arm: {name: torch.empty_like(value, device="cuda") for name, value in original.items()}
            for arm in ARMS
        }
        initial_allocator = baseline.allocator_token()
        require(
            all(initial_allocator[key] == 0 for key in ("num_alloc_retries", "num_ooms")),
            "Initial retry/OOM counters must be zero",
        )
        report["allocator_initial"] = initial_allocator
        report["memory_before_warm_amp"] = memory_snapshot()

        def barrier() -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= support.MIN_FREE, "Headroom below 1 GiB")
            require(
                torch.cuda.current_stream().cuda_stream == 0,
                "Original LayerNorm requires legacy default",
            )
            current = baseline.allocator_token()
            require(
                all(
                    current[key] == initial_allocator[key]
                    for key in ("num_alloc_retries", "num_ooms")
                ),
                "Torch allocator retry/OOM occurred",
            )

        def reset(arm: str, inputs: Values) -> None:
            for name in NAMES:
                buffers[arm][name].copy_(inputs[name])

        def operation(arm: str) -> Values:
            require(torch.is_autocast_enabled("cuda"), "One warm outer autocast scope is required")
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
                single.dtype == pair.dtype == torch.bfloat16,
                "Original BF16 output boundary changed",
            )
            return {"single": single, "pair": pair}

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
            prepared_token = preparation.validate_prepared_weights(
                models["bf16_weights"], report["preparation"], require_runtime=True
            )
            report["prepared_parameter_token"] = prepared_token

            def identities() -> None:
                require(
                    not torch.is_grad_enabled() and not torch.is_inference_mode_enabled(),
                    "Use the original no_grad caller",
                )
                require(
                    torch.is_autocast_enabled("cuda")
                    and torch.get_autocast_dtype("cuda") == torch.bfloat16,
                    "Keep BF16 autocast",
                )
                require(
                    preparation.validate_prepared_weights(
                        models["bf16_weights"], report["preparation"], require_runtime=True
                    )
                    == prepared_token,
                    "Prepared weight metadata changed",
                )
                for arm in ARMS:
                    require(
                        baseline.forward_token(models[arm]) == methods[arm],
                        "Original module forwards changed",
                    )
                    require(
                        parameter_token(models[arm]) == parameters[arm],
                        "Parameter metadata changed",
                    )
                    require(
                        all(
                            not module.training
                            for block in models[arm]
                            for module in block.modules()
                        ),
                        "Inference evaluation mode changed",
                    )

            barrier()
            controls: dict[str, Values] = {}
            valid = True
            for label, inputs in (
                ("original", original),
                ("changed", changed),
                ("original_again", original),
            ):
                outputs: dict[str, Values] = {}
                case: dict[str, Any] = {"input": label, "backend": {}, "memory_after_release": {}}
                report["correctness"].append(case)
                for arm in ARMS:
                    identities()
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
                    barrier()
                    case["memory_after_release"][arm] = memory_snapshot()
                    identities()
                comparison = baseline.compare(
                    support, outputs["reference"], outputs["bf16_weights"]
                )
                case["candidate_vs_reference"] = comparison
                require(all(comparison[name]["finite"] for name in NAMES), "Non-finite output")
                case["passed"] = comparison["passed"] and comparison["exact_equal"]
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
                        "Changed inputs did not affect both arms",
                    )
                else:
                    case["repeat_control"] = {
                        arm: baseline.compare(support, controls[arm], outputs[arm]) for arm in ARMS
                    }
                    case["passed"] = case["passed"] and all(
                        row["passed"] and row["exact_equal"]
                        for row in case["repeat_control"].values()
                    )
                valid = valid and case["passed"]
                save(args.output / "result.json", report)
            report["numerical_gate_passed"] = valid
            if not valid:
                report["status"] = "numerical_failure"
                report["timing_skipped"] = "Strict or bitwise original-math control failed"
                return
            report["warmup_memory"] = []
            for warmup in range(3):
                for arm in ARMS:
                    identities()
                    reset(arm, original)
                    operation(arm)
                    barrier()
                    report["warmup_memory"].append(
                        {"pass": warmup, "arm": arm, "after_release": memory_snapshot()}
                    )
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            end.record()
            end.synchronize()
            allocator_baseline = baseline.allocator_token()
            live_baseline = memory_snapshot()
            report["allocator_baseline"] = allocator_baseline
            report["after_warm_memory"] = live_baseline
            stable_current = {
                key: value for key, value in live_baseline.items() if key.endswith(".current")
            }

            def stable_resources(label: str) -> dict[str, Any]:
                allocator = baseline.allocator_token()
                memory = memory_snapshot()
                row = {"label": label, "allocator": allocator, "memory": memory}
                report["resource_checks"].append(row)
                require(
                    allocator == allocator_baseline, "Allocator device-allocation counters changed"
                )
                require(
                    {key: memory[key] for key in stable_current} == stable_current,
                    "Resident allocated/requested bytes changed",
                )
                return row

            for pair_index in range(6):
                order = list(ARMS) if pair_index % 2 == 0 else list(reversed(ARMS))
                for arm in order:
                    identities()
                    reset(arm, original)
                    barrier()
                    before = stable_resources(f"timing:{pair_index}:{arm}:before")
                    torch.cuda.reset_peak_memory_stats()
                    started = time.perf_counter()
                    begin.record()
                    operation(arm)
                    end.record()
                    end.synchronize()
                    row = {
                        "pair": pair_index,
                        "order": order,
                        "arm": arm,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": (time.perf_counter() - started) * 1000,
                    }
                    report["timings"].append(row)
                    barrier()
                    identities()
                    after = stable_resources(f"timing:{pair_index}:{arm}:after")
                    row["memory"] = {
                        "before": before["memory"],
                        "after": after["memory"],
                        "peak_extra_allocated_bytes": after["memory"]["allocated_bytes.all.peak"]
                        - before["memory"]["allocated_bytes.all.current"],
                        "peak_extra_requested_bytes": after["memory"]["requested_bytes.all.peak"]
                        - before["memory"]["requested_bytes.all.current"],
                    }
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
            paired = []
            for pair_index in range(6):
                reference_ms = next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == pair_index and row["arm"] == "reference"
                )
                candidate_ms = next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == pair_index and row["arm"] == "bf16_weights"
                )
                paired.append(
                    {
                        "pair": pair_index,
                        "ratio": reference_ms / candidate_ms,
                        "saving_ms": reference_ms - candidate_ms,
                    }
                )
            report["summary"]["paired"] = paired
            report["summary"]["paired_gpu_speedup_median"] = statistics.median(
                row["ratio"] for row in paired
            )
            report["summary"]["stored_parameter_reduction_bytes"] = (
                EXPECTED_BYTES["reference"] - EXPECTED_BYTES["bf16_weights"]
            )
            from torch.profiler import ProfilerActivity, profile, record_function

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
            ) as profiler:
                for arm in ARMS:
                    identities()
                    reset(arm, original)
                    barrier()
                    stable_resources(f"trace:{arm}:before")
                    with record_function("cycle_measured_" + arm):
                        operation(arm)
                        torch.cuda.synchronize()
                    barrier()
                    identities()
                    stable_resources(f"trace:{arm}:after")
            trace_path = args.output / "trace.json"
            profiler.export_chrome_trace(str(trace_path))
            report["trace"] = {
                "path": str(trace_path),
                "sha256": digest(trace_path),
                "separate_from_timing": True,
                "audit": baseline.trace_audit(trace_path),
            }
            require(report["trace"]["audit"]["passed"], "Separate trace residency audit failed")
            report["prepared_parameter_token_end"] = preparation.validate_prepared_weights(
                models["bf16_weights"], report["preparation"], require_runtime=True
            )
            identities()
            require(
                digest(preparation_path) == PREPARATION_SHA and digest(ln_path) == LAYER_NORM_SHA,
                "Pinned preparation/LayerNorm changed",
            )
            report["status"] = "passed"
    finally:
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("states", "capture", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tokens", type=int, choices=(128, 256), required=True)
    args = parser.parse_args()
    for name in ("states", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c13_selective_weight_storage_comparison_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": 48,
        "limits": LIMITS,
        "bitwise_required": True,
        "whitelist": sorted(WHITELIST),
        "reference": "Original 48 genuine blocks, all parameters FP32",
        "candidate": "Same forwards; only three single-transition weights per block stored BF16",
        "precision": "Original BF16/CuEq0.9.1, original LayerNorm, TF32",
        "autocast_scope": (
            "One warm outer BF16 context spans all controls, warmups, timings and trace"
        ),
        "grad_mode": "no_grad, not inference_mode",
        "stream": "legacy default",
        "graph": False,
        "parameter_cache": False,
        "triangle_memory": False,
        "native": False,
        "timing_pairs": 6,
        "warmup_pairs": 3,
        "correctness": [],
        "timings": [],
        "resource_checks": [],
        "numerical_gate_passed": False,
        "memory_scope": (
            "Both models and their AMP caches jointly resident; allocated/requested statistics "
            "and per-call peak increments do not measure standalone model saving"
        ),
        "scope": "N128/N256 real-input crops; no full-size or end-to-end speed claim",
    }
    save(args.output / "result.json", report)
    try:
        modules = {}
        report["sources"] = {}
        for name, (relative, expected) in MODULE_PINS.items():
            path = STUDY / relative
            modules[name] = load_module("_c13_" + name, path, expected)
            report["sources"][name] = {"path": str(path), "sha256": expected}
        run(args, report, modules)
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
