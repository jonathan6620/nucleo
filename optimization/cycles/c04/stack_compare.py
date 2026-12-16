"""C04 N256 actual 48-block FP32 original/baseline/candidate comparison."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import inspect
import itertools
import json
import statistics
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT.parent / "c03"))
import stack_benchmark_v2 as base  # noqa: E402

VARIANTS = ("reference", "baseline", "candidate")
ORDERS = tuple(itertools.permutations(VARIANTS))
LN_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
NAMES = base.NAMES


def execute(config: base.Config, report: dict[str, Any]) -> None:
    import torch
    from evaluate import compare, trace_audit
    from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
    from nucleo.model.modules.pairformer import PairformerBlock

    base.assert_idle()
    base.require(torch.cuda.is_available(), "gpu_unavailable", "CUDA is required")
    base.require(
        str(torch.__version__) == "2.8.0+cu128",
        "environment_mismatch",
        "Use the preserved C03 environment",
    )
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    stream = torch.cuda.default_stream()
    torch.cuda.set_stream(stream)
    base.require(int(stream.cuda_stream) == 0, "stream_mismatch", "Legacy default stream required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    base.require(
        base.digest(config.states) == base.STATES_SHA256,
        "input_mismatch",
        "Prepared 48-state artifact changed",
    )
    base.require(
        base.digest(config.capture) == base.CAPTURE_SHA256,
        "input_mismatch",
        "Prepared capture changed",
    )
    states = torch.load(config.states, map_location="cpu", weights_only=True, mmap=True)
    base.require(
        isinstance(states, list) and len(states) == 48,
        "input_mismatch",
        "Expected 48 ordered actual states",
    )
    state_hashes = [base.canonical_state_hash(state) for state in states]
    base.require(len(set(state_hashes)) == 48, "input_mismatch", "Trained states must all differ")
    manifest = base.validate_export(config.weights, 48, state_hashes)
    capture = torch.load(config.capture, map_location="cpu", weights_only=True, mmap=True)
    saved = capture["state_dict"]
    same = set(saved) == set(states[0]) and all(
        saved[key].dtype == states[0][key].dtype
        and saved[key].shape == states[0][key].shape
        and torch.equal(saved[key], states[0][key])
        for key in states[0]
    )
    base.require(same, "input_mismatch", "Capture block0 differs from trained block0")
    base.require(
        tuple(capture["s"].shape) == (256, 384) and tuple(capture["z"].shape) == (256, 256, 128),
        "input_mismatch",
        "Unexpected prepared capture shape",
    )
    base.require(
        all(bool(torch.isfinite(capture[key]).all()) for key in ("s", "z")),
        "input_mismatch",
        "Non-finite captured input",
    )
    source, layernorm = Path(inspect.getfile(PairformerBlock)), Path(kernel().__file__)
    base.require(
        base.digest(layernorm) == LN_SHA, "environment_mismatch", "Original fused LayerNorm changed"
    )
    report["provenance"] = {
        "checkpoint_sha256": base.CHECKPOINT_SHA256,
        "states_sha256": base.STATES_SHA256,
        "state_hashes": state_hashes,
        "distinct_states": 48,
        "block0_equals_capture": {"passed": True, "tensor_count": 57},
        "capture_sha256": base.CAPTURE_SHA256,
        "library_sha256": base.digest(config.library),
        "weights_manifest_sha256": base.digest(config.weights / "stack.json"),
        "prefixes": manifest["prefixes"],
        "native_files": manifest["files"],
        "source_pins": manifest["source_pins"],
        "helpers": {
            str(path): base.digest(path)
            for path in (Path(base.__file__), ROOT / "evaluate.py", ROOT / "native_runtime.py")
        },
    }
    properties = torch.cuda.get_device_properties(0)
    report["environment"] = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cuequivariance": importlib.metadata.version("cuequivariance"),
        "cuequivariance_torch": importlib.metadata.version("cuequivariance-torch"),
        "pairformer_source_sha256": base.digest(source),
        "fused_layernorm_sha256": LN_SHA,
        "fused_layernorm": str(layernorm),
        "gpu": properties.name,
        "gpu_memory_bytes": properties.total_memory,
        "pytorch_stream": 0,
        "native_stream": 1,
    }

    minimum_free = int(torch.cuda.mem_get_info()[0])

    def memory_check(phase: str) -> int:
        nonlocal minimum_free
        free = int(torch.cuda.mem_get_info()[0])
        minimum_free = min(minimum_free, free)
        report["minimum_free_bytes"] = minimum_free
        base.require(
            free >= base.HEADROOM,
            "insufficient_gpu_headroom",
            f"{phase}: {free} bytes free; no offload attempted",
        )
        return free

    memory_check("before weight loading")
    blocks: list[Any] = []
    for index, state in enumerate(states):
        block = PairformerBlock(c_z=128, c_s=384).eval()
        block.load_state_dict(state, strict=True)
        base.require(
            isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
            "environment_mismatch",
            "Original fused LayerNorm unavailable",
        )
        blocks.append(block.to(device="cuda", dtype=torch.float32))
        memory_check(f"reference weights {index}")
    parameters = [parameter for block in blocks for parameter in block.parameters()]
    parameter_ptrs = [parameter.data_ptr() for parameter in parameters]
    base.require(
        all(value.is_cuda and value.dtype == torch.float32 for value in parameters),
        "residency_failed",
        "Reference weights are not resident FP32",
    )
    report["resident_weights"] = {
        "reference_blocks": 48,
        "reference_bytes": sum(value.numel() * value.element_size() for value in parameters),
        "native_parameter_bytes": manifest["files"]["model.bin"]["bytes"],
        "native_weight_sets": 1,
    }
    # Config fixes selection to zero: C04 resources must precede the first flag1.
    native = base.NativeStack(config, manifest["prefixes"])
    native.lib.native_attention_prepare.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    native.lib.native_attention_prepare.restype = ctypes.c_int
    native.check(native.lib.native_attention_prepare(256, 4, 256, 1))
    report["attention_preparation"] = {
        "request_n_heads_rows_stream": [256, 4, 256, 1],
        "before_candidate_selection": True,
        "library_workspace_bytes": 4 * 1024**2,
        "shared_resident_resources_for_both_native_arms": True,
    }
    memory_check("all weights and C04 resources loaded")

    original = {
        "single": capture["s"].contiguous().to(device="cuda", dtype=torch.float32),
        "pair": capture["z"].contiguous().to(device="cuda", dtype=torch.float32),
    }
    changed = {name: value * 0.97 for name, value in original.items()}
    base.require(
        all(not torch.equal(original[name], changed[name]) for name in NAMES),
        "changed_input_control_failed",
        "Perturbation did not change both inputs",
    )
    reference_buffers = {name: torch.empty_like(value) for name, value in original.items()}
    native_buffers = {name: torch.empty_like(value) for name, value in original.items()}
    native_buffers.update(
        mask=torch.ones(256, 256, device="cuda"), seq=torch.ones(256, device="cuda")
    )

    def prepare(variant: str, inputs: base.TensorBuffers) -> None:
        native.check(native.lib.native_stack_set_candidate(int(variant == "candidate")))
        buffers = reference_buffers if variant == "reference" else native_buffers
        for name in NAMES:
            buffers[name].copy_(inputs[name])
        torch.cuda.synchronize()

    def operation(variant: str) -> base.TensorBuffers:
        if variant == "reference":
            for block in blocks:
                single, pair = block.forward(
                    reference_buffers["single"],
                    reference_buffers["pair"],
                    pair_mask=None,
                    inplace_safe=True,
                    triangle_multiplicative="torch",
                    triangle_attention="torch",
                    chunk_size=256,
                )
                reference_buffers.update(single=single, pair=pair)
            return reference_buffers
        native.run(native_buffers, 0, 48)
        return native_buffers

    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        gold: dict[str, base.TensorBuffers] = {}
        for label, inputs in (
            ("original", original),
            ("changed", changed),
            ("original_again", original),
        ):
            base.assert_idle()
            observed: dict[str, base.TensorBuffers] = {}
            for variant in VARIANTS:
                prepare(variant, inputs)
                values = operation(variant)
                torch.cuda.synchronize()
                base.require(
                    all(values[name].dtype == torch.float32 for name in NAMES),
                    "precision_mismatch",
                    "An arm left the FP32 panel",
                )
                observed[variant] = {name: values[name].clone() for name in NAMES}
                memory_check(f"{label}, {variant}")
            row = {
                "input": label,
                "baseline_vs_reference": compare(observed["reference"], observed["baseline"], 1e-4),
                "candidate_vs_reference": compare(
                    observed["reference"], observed["candidate"], 1e-4
                ),
                "candidate_vs_baseline": compare(observed["baseline"], observed["candidate"], 1e-6),
            }
            row["passed"] = all(value["passed"] for key, value in row.items() if "_vs_" in key)
            report["equivalence"].append(row)
            if label == "original":
                gold = observed
            elif label == "changed":
                responses = {
                    variant: compare(gold[variant], observed[variant], 1e-4) for variant in VARIANTS
                }
                report["changed_input_control"] = {
                    "response_metrics": responses,
                    "passed": all(
                        metric["finite"] and metric.get("relative_rms", 0) > 0
                        for result in responses.values()
                        for metric in result["tensors"].values()
                    ),
                    "criterion": "Finite nonzero response in both tensors of each arm",
                }
            else:
                repeated = {
                    variant: compare(gold[variant], observed[variant], 1e-6) for variant in VARIANTS
                }
                report["repeat_control"] = {
                    "comparisons": repeated,
                    "passed": all(value["passed"] for value in repeated.values()),
                }
            base.progress(
                config.output, "whole_stack_equivalence", input=label, passed=row["passed"]
            )
        gold.clear()
        observed.clear()
        report["equivalent"] = all(row["passed"] for row in report["equivalence"])
        base.require(report["equivalent"], "rejected_numerically", "Whole-stack parity failed")
        base.require(
            report["changed_input_control"]["passed"] and report["repeat_control"]["passed"],
            "changed_input_control_failed",
            "Input/reset control failed",
        )

        for iteration in range(3):
            for variant in VARIANTS:
                prepare(variant, original)
                operation(variant)
                torch.cuda.synchronize()
                memory_check(f"warmup {iteration}, {variant}")
        base.require(
            native.short_pair(256) == 0 and native.memory_token()[3] == 1,
            "residency_failed",
            "Native low-memory/VMM path active",
        )
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record(stream)
        end.record(stream)
        end.synchronize()
        before, stats_before = native.memory_token(), torch.cuda.memory_stats()
        minimum_timed_free = int(torch.cuda.mem_get_info()[0])
        for iteration, order in enumerate(ORDERS):
            base.assert_idle()
            for variant in order:
                prepare(variant, original)
                started = time.perf_counter()
                begin.record(stream)
                operation(variant)
                end.record(stream)
                end.synchronize()
                report["timings"].append(
                    {
                        "iteration": iteration,
                        "variant": variant,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": (time.perf_counter() - started) * 1000,
                    }
                )
                minimum_timed_free = min(
                    minimum_timed_free, memory_check(f"timing {iteration}, {variant}")
                )
                base.require(
                    native.memory_token() == before,
                    "residency_failed",
                    "Native allocation/release state changed",
                )
            base.progress(config.output, "timing_round", iteration=iteration, order=list(order))
        base.assert_idle()
        stats_after = torch.cuda.memory_stats()
        report["memory"] = {
            "before": list(before),
            "after": list(native.memory_token()),
            "minimum_free_bytes": minimum_free,
            "minimum_timed_free_bytes": minimum_timed_free,
            "allocator_retries": stats_after["num_alloc_retries"]
            - stats_before["num_alloc_retries"],
            "allocator_ooms": stats_after["num_ooms"] - stats_before["num_ooms"],
            "reference_parameter_addresses_unchanged": parameter_ptrs
            == [value.data_ptr() for value in parameters],
            "peak_torch_reserved_bytes": stats_after["reserved_bytes.all.peak"],
            "peak_torch_allocated_bytes": stats_after["allocated_bytes.all.peak"],
            "short_pair": native.short_pair(256),
            "required_headroom_bytes": base.HEADROOM,
        }
        base.require(
            report["memory"]["allocator_retries"] == report["memory"]["allocator_ooms"] == 0
            and report["memory"]["reference_parameter_addresses_unchanged"],
            "residency_failed",
            "Resident-memory controls failed",
        )
        indexed = {
            variant: {
                row["iteration"]: row for row in report["timings"] if row["variant"] == variant
            }
            for variant in VARIANTS
        }
        report["summary"] = {
            variant: {
                key: statistics.median(row[key] for row in indexed[variant].values())
                for key in ("gpu_ms", "wall_ms")
            }
            for variant in VARIANTS
        }
        report["speedups"] = {}
        for numerator, denominator in (
            ("baseline", "candidate"),
            ("reference", "baseline"),
            ("reference", "candidate"),
        ):
            ratios = [
                indexed[numerator][i]["gpu_ms"] / indexed[denominator][i]["gpu_ms"]
                for i in range(6)
            ]
            report["speedups"][f"{numerator}_over_{denominator}"] = {
                "median": statistics.median(ratios),
                "range": [min(ratios), max(ratios)],
                "ratios": ratios,
            }
        report["paired_speedup"] = report["speedups"]["baseline_over_candidate"]

        profile_before, profile_stats = native.memory_token(), torch.cuda.memory_stats()
        base.assert_idle()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profiler:
            for variant in VARIANTS:
                prepare(variant, original)
                with torch.profiler.record_function("cycle_measured_" + variant):
                    operation(variant)
                    torch.cuda.synchronize()
                memory_check(f"profile {variant}")
        path = config.output / "trace.json"
        base.require(not path.exists(), "output_exists", "Refusing to overwrite trace")
        profiler.export_chrome_trace(str(path))
        report["trace"] = trace_audit(path, 3)
        profile_after = torch.cuda.memory_stats()
        report["profile_memory"] = {
            "before": list(profile_before),
            "after": list(native.memory_token()),
            "allocator_retries": profile_after["num_alloc_retries"]
            - profile_stats["num_alloc_retries"],
            "allocator_ooms": profile_after["num_ooms"] - profile_stats["num_ooms"],
            "free_bytes_after": memory_check("profile completed"),
        }
        base.require(
            native.memory_token() == profile_before == before
            and report["profile_memory"]["allocator_retries"]
            == report["profile_memory"]["allocator_ooms"]
            == 0
            and report["trace"]["passed"],
            "residency_unresolved",
            "Profile residency control failed",
        )
        base.assert_idle()
        report["status"] = "completed"


def parse_args(arguments: Sequence[str] | None = None) -> base.Config:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {
        "library": ROOT / "stack_stage.so",
        "weights": ROOT.parent / "c02/prepared/weights48",
        "states": ROOT.parent / "c02/prepared/stack_states.pt",
        "capture": ROOT.parent / "c01/prepared/capture.pt",
    }
    for name, value in defaults.items():
        parser.add_argument("--" + name, type=Path, default=value)
    parser.add_argument("--tokens", type=int, choices=(256,), default=256)
    parser.add_argument("--depth", type=int, choices=(48,), default=48)
    parser.add_argument("--output", type=Path, required=True)
    return base.Config(**vars(parser.parse_args(arguments)), candidate_flags=0, profile=True)


def main(arguments: Sequence[str] | None = None) -> int:
    config = parse_args(arguments)
    config.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "starting",
        "equivalent": False,
        "equivalence": [],
        "timings": [],
        "tokens": 256,
        "depth": 48,
        "candidate": "C04 attention",
        "candidate_flags": {"baseline": 0, "candidate": 1},
        "scope": (
            "Actual 48 distinct trained blocks, captured N256 crop; "
            "not a complete fold or BF16 production comparison"
        ),
        "precision": "FP32; TF32/autocast/FP8 disabled",
        "tolerances": {
            "vs_reference": {"relative_rms": 1e-4, "scaled_max": 1e-3},
            "candidate_vs_baseline": {"relative_rms": 1e-6, "scaled_max": 1e-5},
        },
        "timing_rounds": 6,
        "orders": [list(order) for order in ORDERS],
        "native_calls_per_measured_stack": 1,
        "native_first": 0,
        "native_count": 48,
        "timing_excludes": [
            "loading",
            "preallocation",
            "controls",
            "warmup",
            "input resets",
            "selector changes",
            "profiling",
        ],
        "reference": {
            "pair_mask": None,
            "inplace_safe": True,
            "triangle_multiplicative": "torch",
            "triangle_attention": "torch",
            "chunk_size": 256,
        },
        "argv": sys.argv if arguments is None else list(arguments),
        "cwd": str(Path.cwd()),
        "paths": {
            name: str(getattr(config, name).resolve())
            for name in ("library", "weights", "states", "capture", "output")
        },
        "script_sha256": base.digest(Path(__file__)),
        "python": sys.version,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    base.write_json(config.output / "started.json", report)
    started = time.monotonic()
    try:
        base.progress(config.output, "validate_and_load")
        execute(config, report)
    except Exception as exc:
        status = exc.status if isinstance(exc, base.BenchmarkFailure) else "failed"
        if type(exc).__name__ == "OutOfMemoryError":
            status = "insufficient_gpu_memory"
        report.update(
            status=status, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        base.write_json(config.output / "result.json", report)
    print(json.dumps({"status": report["status"], "result": str(config.output / "result.json")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
