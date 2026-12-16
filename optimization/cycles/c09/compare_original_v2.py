#!/usr/bin/env python3
"""C09 v2: consistent discarded outputs and diagnostic allocator snapshots.

Arithmetic, numerical gates and the graph runtime are unchanged from v1.
The obsolete GPU control output is released before graph warmup. Warmup,
timing and trace all discard dispatch returns instead of retaining a previous
eager output while evaluating the next dispatch. Allocator snapshots are
recorded before assertions so a future failure retains its counter evidence.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from build import (
    MODULE_NAME,
    ORIGINAL_BINARY_SHA,
    PATCHED_CUDA_SHA,
    SOURCE_PINS,
    load_module,
)
from graph_runtime import ScopedGraph, Values, tensor_token

STUDY = Path(__file__).resolve().parents[2]
C08_SHA = "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a"
CACHE_SHA = "7bc4ae5726afc03e90e33025612ba93460fffa1a65a5f107a5fc115103944aae"
SUPPORT_SHA = "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
NAMES = ("single", "pair")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parameter_token(blocks: list[Any]) -> tuple[Any, ...]:
    return tuple(
        (index, name, id(value), value._version, tensor_token(value))
        for index, block in enumerate(blocks)
        for name, value in block.named_parameters()
    )


def load_extensions(
    args: argparse.Namespace, helpers: Any, report: dict[str, Any]
) -> tuple[Any, Any]:
    receipt = json.loads(args.build.read_text())
    require(receipt["status"] == "built_cpu_only", "C09 isolated build is incomplete")
    require(receipt["module_name"] == MODULE_NAME, "Wrong C09 extension module")
    require(
        receipt["original_source_pins"] == SOURCE_PINS,
        "Original LN source pins changed",
    )
    require(
        receipt["staged_source_pins"]["kernel/layer_norm_cuda_kernel.cu"]
        == PATCHED_CUDA_SHA,
        "Not the exact 11-launch stream-only patch",
    )
    require(
        receipt["build_script_sha256"]
        == helpers.digest(Path(__file__).with_name("build.py")),
        "Build script changed after the isolated build",
    )
    for name, expected in receipt["staged_source_pins"].items():
        require(
            helpers.digest(args.build.parent / "source" / name) == expected,
            "Staged source changed",
        )
    fixed_path = Path(receipt["binary"]["path"])
    require(
        fixed_path.is_relative_to(args.build.parent),
        "Extension must remain in its isolated build",
    )
    require(
        helpers.digest(fixed_path) == receipt["binary"]["sha256"],
        "Fixed LN binary changed",
    )
    old_path = (
        STUDY
        / "cycles/c03/layernorm_cache/2.8.0_cu128_12.8_sm89/fast_layer_norm_cuda_v2.so"
    )
    require(
        helpers.digest(old_path) == ORIGINAL_BINARY_SHA,
        "Original C03 LN binary changed",
    )
    original = load_module("fast_layer_norm_cuda_v2", old_path)
    fixed = load_module(MODULE_NAME, fixed_path)
    report["layernorm"] = {
        "build": {"path": str(args.build), "sha256": helpers.digest(args.build)},
        "original": {"path": str(old_path), "sha256": ORIGINAL_BINARY_SHA},
        "fixed": {"path": str(fixed_path), "sha256": receipt["binary"]["sha256"]},
        "injection": "Explicit loaded module objects; original loader/cache never invoked",
    }
    return original, fixed


def layernorm_controls(
    original: Any, fixed: Any, blocks: list[Any], inputs: Values, report: dict[str, Any]
) -> None:
    """Consume outputs on a third stream after asynchronous producer -> LN handoff."""
    producer, worker, consumer = (torch.cuda.Stream() for _ in range(3))
    default = torch.cuda.default_stream()
    rows = []
    for name, layer in (
        ("pair", blocks[0].pair_transition.layernorm1),
        ("single", blocks[0].single_transition.layernorm1),
    ):
        source = inputs[name]
        weight, bias = layer.weight.to(source.dtype), layer.bias.to(source.dtype)
        for affine in ("both", "weight", "bias", "none"):
            function = "forward_" + (
                "none_affine" if affine == "none" else "with_" + affine + "_affine"
            )
            arguments: list[Any] = [source, layer.normalized_shape]
            if affine in ("both", "weight"):
                arguments.append(weight)
            if affine in ("both", "bias"):
                arguments.append(bias)
            arguments.append(layer.eps)
            expected = getattr(original, function)(*arguments)
            default_observed = getattr(fixed, function)(*arguments)
            default.synchronize()
            ready_input = torch.empty_like(source)
            producer.wait_stream(default)
            with torch.cuda.stream(producer):
                ready_input.copy_(source, non_blocking=True)
                ready_input.record_stream(producer)
            worker.wait_stream(producer)
            with torch.cuda.stream(worker):
                side_observed = getattr(fixed, function)(ready_input, *arguments[1:])
                ready_input.record_stream(worker)
            consumer.wait_stream(worker)
            with torch.cuda.stream(consumer):
                consumed = tuple(value.clone() for value in side_observed)
                for value in side_observed:
                    value.record_stream(consumer)
            consumer.synchronize()
            default.wait_stream(consumer)
            row: dict[str, Any] = {
                "input": name,
                "affine": affine,
                "shape": list(source.shape),
            }
            for label, observed in (
                ("fixed_default", default_observed),
                ("fixed_nondefault", consumed),
            ):
                row[label] = {
                    key: torch.equal(left.cpu(), right.cpu())
                    for key, left, right in zip(
                        ("output", "mean", "invvar"), expected, observed, strict=True
                    )
                }
                require(
                    all(row[label].values()),
                    f"Bitwise LN control failed: {name}/{affine}/{label}",
                )
            rows.append(row)
            report["layernorm_controls"] = rows


def run(
    args: argparse.Namespace, report: dict[str, Any], helpers: Any, support: Any
) -> None:
    torch.set_num_threads(4)
    states, capture = helpers.read_inputs(args, report, support)
    require(
        capture["s"].shape[0] >= args.tokens, "Capture shorter than requested tokens"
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
        "Use C03 environment",
    )
    require(
        all(
            v == "0.9.1" for k, v in versions.items() if k.startswith("cuequivariance")
        ),
        "CuEq version changed",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, value in defaults.items():
        require(
            os.environ.get(name, value) == value, f"Production setting changed: {name}"
        )
    require(
        os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 disabled by environment"
    )
    require(
        os.environ.get("CUEQ_TRITON_TUNING") is None,
        "Unset CUEQ_TRITON_TUNING; even an empty value is non-default in CuEq0.9.1",
    )
    require(
        os.environ.get("CUEQ_TRITON_IGNORE_EXISTING_CACHE") != "1",
        "Preserve existing CuEq tuning selection",
    )
    report["environment"] = {
        "versions": versions,
        "defaults": defaults,
        "python": sys.executable,
        "triton_cache": os.environ.get("TRITON_CACHE_DIR"),
        "cueq_cache": os.environ.get("CUEQ_TRITON_CACHE_DIR"),
        "cueq_tuning": os.environ.get("CUEQ_TRITON_TUNING"),
    }
    cache_module: Any = None
    if args.cache_result is not None:
        approved = json.loads(args.cache_result.read_text())
        require(
            approved["status"] == "passed" and approved["numerical_gate_passed"],
            "C08 has not passed",
        )
        require(
            approved["tokens"] == args.tokens and approved["depth"] == 48,
            "C08 result scope mismatch",
        )
        require(approved["limits"] == LIMITS, "C08 did not use strict parent limits")
        require(
            approved["script_sha256"] == C08_SHA, "C08 result uses a different harness"
        )
        require(
            approved["parameter_cache_source"]["sha256"] == CACHE_SHA,
            "C08 cache source changed",
        )
        cache_path = STUDY / "cycles/c08/parameter_cache.py"
        require(
            helpers.digest(cache_path) == CACHE_SHA, "Parameter-cache source changed"
        )
        cache_module = helpers.load_module("_c09_parameter_cache", cache_path)
        report["parameter_cache_source"] = {
            "path": str(cache_path),
            "sha256": CACHE_SHA,
        }
        report["cache_approval"] = {
            "path": str(args.cache_result),
            "sha256": helpers.digest(args.cache_result),
        }
    report["comparison"] = (
        "cache-only eager versus cache+graph"
        if cache_module
        else "original eager versus graph"
    )
    cpu_inputs = {
        "single": capture["s"][: args.tokens].contiguous().clone(),
        "pair": capture["z"][: args.tokens, : args.tokens].contiguous().clone(),
    }
    changed_cpu = {
        name: (value.float() * 0.97).to(torch.bfloat16)
        for name, value in cpu_inputs.items()
    }
    require(
        all(not torch.equal(cpu_inputs[k], changed_cpu[k]) for k in NAMES),
        "Changed inputs are indistinguishable",
    )
    guard: Any = None
    graph: ScopedGraph | None = None
    ln: Any = None
    old_extension: Any = None
    try:
        guard = support.DeviceGuard()
        require(torch.cuda.device_count() == 1, "One visible Dell GPU required")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(
            torch.cuda.get_device_capability() == (8, 9), "Expected audited sm89 Dell"
        )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from nucleo.model.layer_norm import layer_norm as ln_module
        from nucleo.model.modules.pairformer import PairformerBlock

        ln = ln_module
        report["reference_sources"] = {}
        for name, expected in support.SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            require(
                helpers.digest(path) == expected,
                f"Original Python source changed: {name}",
            )
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        blocks = [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(args.depth)]
        original_blocks = [
            PairformerBlock(c_z=128, c_s=384).eval() for _ in range(args.depth)
        ]
        for selected in (original_blocks, blocks):
            for index, block in enumerate(selected):
                block.load_state_dict(states[index], strict=True)
                require(
                    isinstance(block.pair_transition.layernorm1, ln.FusedLayerNorm),
                    "Fused LN unavailable",
                )
                require(
                    all(
                        p.dtype == torch.float32 and p.requires_grad
                        for p in block.parameters()
                    ),
                    "Keep FP32 leaf parameters",
                )
                block.cuda()
        old_extension, fixed_extension = load_extensions(args, helpers, report)
        ln._KERNEL = old_extension
        original = {name: value.cuda() for name, value in cpu_inputs.items()}
        changed = {name: value.cuda() for name, value in changed_cpu.items()}
        eager_buffers = {
            name: torch.empty_like(value) for name, value in original.items()
        }
        graph_buffers = {
            name: torch.empty_like(value) for name, value in original.items()
        }
        side = torch.cuda.Stream()

        def barrier() -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(
                torch.cuda.mem_get_info()[0] >= support.MIN_FREE, "Headroom below 1 GiB"
            )
            require(
                torch.cuda.current_stream().cuda_stream == 0,
                "Caller must stay on legacy default",
            )

        def reset_eager(inputs: Values) -> None:
            for name in NAMES:
                eager_buffers[name].copy_(inputs[name], non_blocking=True)

        def operation(inputs: Values, selected: list[Any] | None = None) -> Values:
            require(torch.is_autocast_enabled("cuda"), "Keep outer CUDA autocast open")
            single, pair = inputs["single"], inputs["pair"]
            for block in blocks if selected is None else selected:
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
                "BF16 boundary changed",
            )
            return {"single": single, "pair": pair}

        unpatched_methods = helpers.forward_token(blocks)
        original_methods = helpers.forward_token(original_blocks)
        with torch.no_grad(), ExitStack() as contexts:
            cache: Any = None
            if cache_module is not None:
                cache = contexts.enter_context(
                    cache_module.ParameterCache(
                        blocks, dtypes=(torch.bfloat16, torch.float32)
                    )
                )
                cache.prepare()
                cache.validate()
            cache_baseline = cache.snapshot() if cache is not None else None
            weight_baseline = parameter_token(original_blocks + blocks)
            methods_baseline = helpers.forward_token(blocks)
            report["parameter_cache_baseline"] = cache_baseline

            def validate() -> None:
                require(
                    parameter_token(original_blocks + blocks) == weight_baseline,
                    "Weight pointers/version/dtype changed",
                )
                require(
                    helpers.forward_token(blocks) == methods_baseline,
                    "Module methods changed",
                )
                require(
                    helpers.forward_token(original_blocks) == original_methods,
                    "Original control module methods changed",
                )
                if cache is not None:
                    cache.validate()
                    require(
                        cache.snapshot() == cache_baseline,
                        "Parameter cache changed; rebuild graph",
                    )
                if graph is not None:
                    require(
                        ln._KERNEL is fixed_extension, "Graph LayerNorm module changed"
                    )
                    graph.validate()

            # AMP casted parameters may become graph inputs.
            # Destroy the graph before leaving THIS uninterrupted scope.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
                try:
                    barrier()
                    layernorm_controls(
                        old_extension, fixed_extension, blocks, original, report
                    )
                    helpers.save(args.output / "result.json", report)
                    import cuequivariance_ops_torch

                    cuequivariance_ops_torch.init_triton_cache()
                    controls: dict[str, Values] = {}
                    reference_by_input: dict[str, Values] = {}
                    for label, inputs in (
                        ("original", original),
                        ("changed", changed),
                        ("original_again", original),
                    ):
                        row: dict[str, Any] = {
                            "input": label,
                            "backend": {},
                            "comparisons": {},
                        }
                        report["stream_controls"].append(row)
                        outputs: dict[str, Values] = {}
                        for arm in (
                            "legacy_original",
                            "fixed_default",
                            "fixed_nondefault",
                        ):
                            ln._KERNEL = (
                                old_extension
                                if arm == "legacy_original"
                                else fixed_extension
                            )
                            validate()
                            reset_eager(inputs)
                            barrier()
                            with support.BackendAudit() as audit:
                                if arm == "fixed_nondefault":
                                    side.wait_stream(torch.cuda.current_stream())
                                    with torch.cuda.stream(side):
                                        values = operation(eager_buffers)
                                    torch.cuda.current_stream().wait_stream(side)
                                else:
                                    values = operation(
                                        eager_buffers,
                                        original_blocks
                                        if arm == "legacy_original"
                                        else blocks,
                                    )
                            barrier()
                            counts = dict(audit.counts)
                            backend_ok = (
                                counts.get("triangle_multiplicative_update", 0)
                                == 2 * args.depth
                                and counts.get("triangle_attention", 0)
                                == 2 * args.depth
                                and not any(
                                    v
                                    for k, v in counts.items()
                                    if k.startswith("fallback:")
                                )
                            )
                            row["backend"][arm] = {
                                "calls": counts,
                                "passed": backend_ok,
                            }
                            require(backend_ok, f"CuEq backend/fallback changed: {arm}")
                            outputs[arm] = support.cpu_copy(values)
                        for arm in ("fixed_default", "fixed_nondefault"):
                            row["comparisons"][arm] = helpers.compare(
                                support, outputs["legacy_original"], outputs[arm]
                            )
                            require(
                                row["comparisons"][arm]["passed"],
                                f"Strict stream parity failed: {arm}",
                            )
                        reference_by_input[label] = outputs["legacy_original"]
                        if label == "original":
                            controls = outputs
                        elif label == "changed":
                            row["changed_input"] = {
                                arm: helpers.compare(
                                    support, controls[arm], outputs[arm]
                                )
                                for arm in outputs
                            }
                            require(
                                all(
                                    not r["exact_equal"]
                                    for r in row["changed_input"].values()
                                ),
                                "Changed inputs did not affect eager controls",
                            )
                        else:
                            row["repeat"] = {
                                arm: helpers.compare(
                                    support, controls[arm], outputs[arm]
                                )
                                for arm in outputs
                            }
                            require(
                                all(r["passed"] for r in row["repeat"].values()),
                                "Eager repeat control failed",
                            )
                        helpers.save(args.output / "result.json", report)
                    # All retained controls are CPU copies. Release the obsolete
                    # nondefault-stream GPU output before graph/eager warmups.
                    del values
                    ln._KERNEL = fixed_extension
                    validate()
                    graph = ScopedGraph(
                        operation,
                        graph_buffers,
                        owners=(blocks, cache, old_extension, fixed_extension),
                        resource_check=validate,
                    )
                    report["graph_build"] = graph.build(original)
                    barrier()
                    validate()
                    graph_controls: dict[str, Values] = {}
                    for label, inputs in (
                        ("original", original),
                        ("changed", changed),
                        ("original_again", original),
                    ):
                        validate()
                        graph.reset(inputs)
                        barrier()
                        reset_exact = {
                            name: torch.equal(
                                graph.buffers[name].cpu(), inputs[name].cpu()
                            )
                            for name in NAMES
                        }
                        require(
                            all(reset_exact.values()),
                            "Graph reset did not update both inputs",
                        )
                        observed = support.cpu_copy(graph.replay())
                        barrier()
                        row = {
                            "input": label,
                            "reset_exact": reset_exact,
                            "vs_original": helpers.compare(
                                support, reference_by_input[label], observed
                            ),
                        }
                        report["graph_controls"].append(row)
                        require(
                            row["vs_original"]["passed"],
                            "Strict graph/original gate failed",
                        )
                        if label == "original":
                            graph_controls = observed
                        else:
                            row["vs_first_replay"] = helpers.compare(
                                support, graph_controls, observed
                            )
                            require(
                                not row["vs_first_replay"]["exact_equal"]
                                if label == "changed"
                                else row["vs_first_replay"]["passed"],
                                "Graph input changed/repeat control failed",
                            )
                        helpers.save(args.output / "result.json", report)
                    report["numerical_gate_passed"] = True
                    report["final_48_gate_passed"] = args.depth == 48
                    arms = ("eager", "graph")

                    def reset(arm: str) -> None:
                        if arm == "eager":
                            reset_eager(original)
                        else:
                            assert graph is not None
                            graph.reset(original)

                    def dispatch(arm: str) -> Values:
                        if arm == "eager":
                            return operation(eager_buffers)
                        assert graph is not None
                        return graph.replay()

                    for _ in range(3):
                        for arm in arms:
                            reset(arm)
                            dispatch(arm)
                            barrier()
                            validate()
                    begin, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    begin.record()
                    end.record()
                    end.synchronize()
                    allocator_baseline = helpers.allocator_token()
                    report["allocator_baseline"] = allocator_baseline
                    previous_allocator = dict(allocator_baseline)

                    def check_allocator(
                        phase: str, arm: str, pair_index: int | None = None
                    ) -> None:
                        nonlocal previous_allocator
                        current = helpers.allocator_token()
                        report["allocator_checks"].append(
                            {
                                "phase": phase,
                                "arm": arm,
                                "pair": pair_index,
                                "previous": previous_allocator,
                                "current": current,
                                "delta_from_previous": {
                                    key: current[key] - previous_allocator.get(key, 0)
                                    for key in current
                                },
                                "delta_from_baseline": {
                                    key: current[key] - allocator_baseline.get(key, 0)
                                    for key in current
                                },
                            }
                        )
                        previous_allocator = current
                        # main's finally persists this snapshot even when this assertion fails.
                        require(
                            current == allocator_baseline,
                            "Device allocations changed " + phase,
                        )

                    torch.cuda.reset_peak_memory_stats()
                    for pair_index in range(6):
                        order = arms if pair_index % 2 == 0 else tuple(reversed(arms))
                        for arm in order:
                            validate()
                            reset(arm)
                            barrier()
                            check_allocator("before timing", arm, pair_index)
                            started = time.perf_counter()
                            begin.record()
                            dispatch(arm)
                            end.record()
                            end.synchronize()
                            report["timings"].append(
                                {
                                    "pair": pair_index,
                                    "order": list(order),
                                    "arm": arm,
                                    "gpu_ms": begin.elapsed_time(end),
                                    "wall_ms": (time.perf_counter() - started) * 1000,
                                }
                            )
                            barrier()
                            validate()
                            check_allocator("during timing", arm, pair_index)
                            helpers.save(args.output / "result.json", report)
                    report["summary"] = {
                        arm: {
                            key + "_median": statistics.median(
                                r[key] for r in report["timings"] if r["arm"] == arm
                            )
                            for key in ("gpu_ms", "wall_ms")
                        }
                        for arm in arms
                    }
                    report["summary"]["paired_gpu_speedup_median"] = statistics.median(
                        next(
                            r["gpu_ms"]
                            for r in report["timings"]
                            if r["pair"] == i and r["arm"] == "eager"
                        )
                        / next(
                            r["gpu_ms"]
                            for r in report["timings"]
                            if r["pair"] == i and r["arm"] == "graph"
                        )
                        for i in range(6)
                    )
                    report["timing_memory"] = {
                        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "allocator_end": helpers.allocator_token(),
                    }
                    from torch.profiler import (
                        ProfilerActivity,
                        profile,
                        record_function,
                    )

                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        profile_memory=True,
                        record_shapes=False,
                    ) as profiler:
                        for arm in arms:
                            validate()
                            reset(arm)
                            barrier()
                            with record_function("cycle_measured_" + arm):
                                dispatch(arm)
                                torch.cuda.synchronize()
                            barrier()
                            check_allocator("during trace", arm)
                    trace = args.output / "trace.json"
                    profiler.export_chrome_trace(str(trace))
                    report["trace"] = {
                        "path": str(trace),
                        "sha256": helpers.digest(trace),
                        "audit": helpers.trace_audit(trace),
                    }
                    require(
                        report["trace"]["audit"]["passed"],
                        "Graph/eager trace residency audit failed",
                    )
                    validate()
                    report["parameter_cache_end"] = (
                        cache.snapshot() if cache is not None else None
                    )
                    report["status"] = "passed"
                finally:
                    if graph is not None:
                        graph.close()
                        report["graph_destroyed_before_autocast_exit"] = graph.closed
            ln._KERNEL = old_extension
        require(
            helpers.forward_token(blocks) == unpatched_methods,
            "Cache instance methods not restored",
        )
        report["instance_methods_restored"] = True
    finally:
        if ln is not None and old_extension is not None:
            ln._KERNEL = old_extension
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("states", "capture", "output", "build"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=128, choices=(128, 256))
    parser.add_argument("--depth", type=int, default=48, choices=(1, 2, 48))
    parser.add_argument(
        "--cache-result",
        type=Path,
        help="Passing same-N C08 result; otherwise uncached original",
    )
    args = parser.parse_args()
    for name in ("states", "capture", "output", "build", "cache_result"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    helpers_path = STUDY / "cycles/c08/compare_original.py"
    from build import digest

    require(digest(helpers_path) == C08_SHA, "Pinned C08 harness helpers changed")
    helpers = load_module("_c09_c08_helpers", helpers_path)
    report: dict[str, Any] = {
        "schema": "nucleo_c09_original_stream_graph_v2",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "graph_runtime_sha256": digest(Path(__file__).with_name("graph_runtime.py")),
        "helper_sha256": C08_SHA,
        "parent_harness_sha256": "76785335eb0330d1f43fe5eb33b1ce3c2eda8adcbd41017a119fa23c2ce517d7",
        "output_lifetime": "Release obsolete control output; discard warmup/timing/trace returns",
        "allocator_checks": [],
        "tokens": args.tokens,
        "depth": args.depth,
        "limits": LIMITS,
        "precision": "Original BF16 autocast, FP32 trained parameters, CuEq0.9.1, TF32 unchanged",
        "original_control": "Separate original instances, original LN, no ParameterCache",
        "autocast_scope": "One uninterrupted no_grad/autocast scope; graph destroyed before exit",
        "timing_design": (
            "Six alternating pairs; both-arm input reset outside timing; graph handoff included"
        ),
        "stream_controls": [],
        "graph_controls": [],
        "timings": [],
        "numerical_gate_passed": False,
        "final_48_gate_passed": False,
        "scope": "Cropped fixed-shape technical pilot; no sampling/full-model throughput claim",
    }
    helpers.save(args.output / "result.json", report)
    try:
        support_path = STUDY / "cycles/c03/production_probe.py"
        require(digest(support_path) == SUPPORT_SHA, "Pinned C03 support changed")
        support = load_module("_c09_production_support", support_path)
        run(args, report, helpers, support)
    except Exception as error:
        report["status"] = "blocked"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        helpers.save(args.output / "result.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "final_48_gate_passed": report["final_48_gate_passed"],
            }
        )
    )
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
