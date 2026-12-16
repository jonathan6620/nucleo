"""Resident FP32 comparison of actual consecutive trained Pairformer blocks."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    import torch

TensorBuffers: TypeAlias = dict[str, "torch.Tensor"]
NAMES = ("single", "pair")
HEADROOM = 1024**3
RMS_LIMIT = 1e-4
MAX_LIMIT = 1e-3
CHECKPOINT_SHA256 = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
STATES_SHA256 = "ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693"
CAPTURE_SHA256 = "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf"
MAPPING_SHA256 = "106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0"
NUCLEO_REVISION = "030a0045a32b4961a38cdaddc690b4726255287a"


@dataclass(frozen=True)
class Config:
    library: Path
    weights: Path
    states: Path
    capture: Path
    tokens: int
    depth: int
    output: Path
    candidate_flags: int = 0
    profile: bool = False


class BenchmarkFailure(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


def require(condition: bool, status: str, message: str) -> None:
    if not condition:
        raise BenchmarkFailure(status, message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with path.open("x") as handle:
        handle.write(text)


def progress(directory: Path, phase: str, **values: Any) -> None:
    row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "phase": phase, **values}
    line = json.dumps(row, allow_nan=False)
    with (directory / "progress.jsonl").open("a") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def assert_idle() -> None:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    )
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    require(all(line.isdigit() for line in lines), "gpu_state_unresolved", output)
    other = sorted({int(line) for line in lines} - {os.getpid()})
    require(not other, "gpu_busy", f"Other compute processes are active: {other}")


def canonical_state_hash(state: Mapping[str, Any]) -> str:
    """Same key/shape/exact-FP32 encoding as C01 export_stack._state_receipt."""
    import torch

    require(len(state) == 57, "input_mismatch", "A trained block must contain all 57 tensors")
    require(all(isinstance(key, str) for key in state), "input_mismatch", "Non-string tensor key")
    result = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        require(
            isinstance(tensor, torch.Tensor)
            and tensor.dtype == torch.float32
            and tensor.layout == torch.strided
            and tensor.device.type == "cpu",
            "input_mismatch",
            f"Expected a dense CPU FP32 checkpoint parameter: {name}",
        )
        cpu = tensor.detach().contiguous()
        require(bool(torch.isfinite(cpu).all()), "input_mismatch", f"Non-finite parameter: {name}")
        result.update(name.encode() + b"\0")
        result.update(json.dumps(list(cpu.shape), separators=(",", ":")).encode("ascii") + b"\0")
        result.update(cpu.numpy().astype("<f4", copy=False).tobytes())
    return result.hexdigest()


def validate_export(directory: Path, depth: int, state_hashes: Sequence[str]) -> dict[str, Any]:
    manifest = json.loads((directory / "stack.json").read_text())
    require(
        manifest.get("schema") == "nucleo_native_stack_v1"
        and manifest.get("abi_version") == 1
        and manifest.get("complete") is True
        and manifest.get("execution_test") is False
        and not manifest.get("duplicate_state_groups")
        and manifest.get("block_count") == depth,
        "input_mismatch",
        "Expected a complete distinct-trained-block export matching --depth",
    )
    prefixes = [f"block{i}" for i in range(depth)]
    require(
        manifest.get("prefixes") == prefixes, "input_mismatch", "Unexpected block order/prefixes"
    )
    require(
        manifest.get("mapping", {}).get("sha256") == MAPPING_SHA256
        and manifest.get("source_pins", {}).get("checkpoint_sha256") == CHECKPOINT_SHA256
        and manifest.get("source_pins", {}).get("nucleo") == NUCLEO_REVISION,
        "input_mismatch",
        "Export does not identify the pinned mapping/checkpoint/source",
    )
    blocks = manifest.get("blocks", [])
    require(len(blocks) == depth, "input_mismatch", "Incomplete block manifest")
    for i, block in enumerate(blocks):
        require(
            block.get("index") == i
            and block.get("prefix") == prefixes[i]
            and block.get("source_tensors") == 57
            and block.get("source_state_sha256") == state_hashes[i]
            and block.get("source_label")
            == f"{CHECKPOINT_SHA256}:model.pairformer_stack.blocks.{i}",
            "input_mismatch",
            f"Native export and trained state disagree at block {i}",
        )
    for name in ("model.bin", "model.idx"):
        path = directory / name
        record = manifest["files"][name]
        require(
            path.stat().st_size == record["bytes"] and digest(path) == record["sha256"],
            "input_mismatch",
            f"Export file fails size/SHA256 verification: {path}",
        )
    return manifest


def error(reference: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    """C02 evaluate.error metrics, with explicit non-finite metric handling."""
    import torch

    require(
        tuple(reference.shape) == tuple(observed.shape), "shape_mismatch", "Output shape mismatch"
    )
    a, b = reference.float(), observed.float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return {"finite": False, "passed": False}
    delta = b - a
    rms = float(delta.square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-12))
    absolute = float(delta.abs().max())
    maximum = absolute / max(float(a.abs().max()), 1e-12)
    if not all(math.isfinite(value) for value in (rms, absolute, maximum)):
        return {"finite": True, "metrics_finite": False, "passed": False}
    return {
        "finite": True,
        "relative_rms": rms,
        "scaled_max": maximum,
        "absolute_max": absolute,
        "passed": rms <= RMS_LIMIT and maximum <= MAX_LIMIT,
    }


def compare(reference: TensorBuffers, observed: TensorBuffers) -> dict[str, Any]:
    values = {name: error(reference[name], observed[name]) for name in NAMES}
    return {"tensors": values, "passed": all(value["passed"] for value in values.values())}


def trace_audit(path: Path) -> dict[str, Any]:
    """C02 residency checks, attributing kernels by runtime correlation IDs."""
    events = json.loads(path.read_text())["traceEvents"]
    expected = {"cycle_measured_reference", "cycle_measured_native"}
    windows = [
        event
        for event in events
        if event.get("cat") == "user_annotation" and event.get("name") in expected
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
    ranges: list[dict[str, Any]] = []
    for window in windows:
        inside = [
            event
            for event in events
            if window["ts"] <= event.get("ts", -1) < window["ts"] + window["dur"]
        ]
        correlations = {
            event.get("args", {}).get("correlation")
            for event in inside
            if "runtime" in event.get("cat", "") or "driver" in event.get("cat", "")
        } - {None}
        correlated = [
            event for event in events if event.get("args", {}).get("correlation") in correlations
        ]
        kernels = [event for event in correlated if event.get("cat") == "kernel"]
        bad = [
            event["name"]
            for event in inside + correlated
            if any(term in event.get("name", "").lower() for term in forbidden)
        ]
        ranges.append(
            {
                "name": window["name"],
                "kernel_events": len(kernels),
                "summed_kernel_us": sum(event.get("dur", 0) for event in kernels),
                "forbidden_events": sorted(set(bad)),
                "passed": bool(kernels) and not bad,
            }
        )
    return {
        "ranges": ranges,
        "passed": len(ranges) == 2
        and {row["name"] for row in ranges} == expected
        and all(row["passed"] for row in ranges),
        "driver_api_events": sum("driver" in event.get("cat", "").lower() for event in events),
        "kernel_assignment": "runtime/driver correlation IDs within each CPU annotation",
        "coverage_limit": (
            "Driver APIs may be absent; interpret with native allocation/release counters, "
            "VMM inactivity, Torch allocator statistics and sampled free memory."
        ),
    }


class NativeStack:
    def __init__(self, config: Config, prefixes: Sequence[str]) -> None:
        self.lib = ctypes.CDLL(str(config.library.resolve()), mode=ctypes.RTLD_LOCAL)
        specifications: dict[str, tuple[list[Any], Any]] = {
            "native_stack_abi_version": ([], ctypes.c_int),
            "native_stack_last_error": ([], ctypes.c_char_p),
            "native_stack_configure": ([ctypes.c_int, ctypes.c_double], ctypes.c_int),
            "native_stack_init": (
                [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_void_p],
                ctypes.c_int,
            ),
            "native_stack_run": (
                [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p],
                ctypes.c_int,
            ),
            "native_stack_block_count": ([], ctypes.c_int),
            "native_stack_scratch_bytes": ([], ctypes.c_size_t),
            "native_stack_memory_generation": ([], ctypes.c_uint64),
            "native_stack_scratch_releases": ([], ctypes.c_uint64),
            "native_stack_vmm_inactive": ([], ctypes.c_int),
            "native_stack_short_pair": ([ctypes.c_int], ctypes.c_int),
        }
        for name, (arguments, result) in specifications.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result
        require(
            self.lib.native_stack_abi_version() == 1, "abi_mismatch", "Expected native stack ABI 1"
        )
        self.prefixes = (ctypes.c_char_p * len(prefixes))(*(prefix.encode() for prefix in prefixes))
        self.check(self.lib.native_stack_configure(1, 18.0))
        self.check(
            self.lib.native_stack_init(
                str(config.weights.resolve()).encode(), self.prefixes, len(prefixes), 1
            )
        )
        require(
            self.lib.native_stack_block_count() == config.depth,
            "abi_mismatch",
            "Loaded block count differs",
        )
        selector = getattr(self.lib, "native_stack_set_candidate", None)
        if selector is not None:
            selector.argtypes, selector.restype = [ctypes.c_int], ctypes.c_int
            self.check(selector(config.candidate_flags))
        else:
            require(
                config.candidate_flags == 0, "abi_mismatch", "Library has no candidate selector"
            )

    def check(self, code: int) -> None:
        if code:
            detail = self.lib.native_stack_last_error()
            raise BenchmarkFailure(
                "native_error",
                f"Native status {code}: {detail.decode() if detail else 'no detail'}",
            )

    def run(self, buffers: TensorBuffers, first: int, count: int) -> None:
        self.check(
            self.lib.native_stack_run(
                buffers["pair"].data_ptr(),
                buffers["single"].data_ptr(),
                buffers["mask"].data_ptr(),
                buffers["seq"].data_ptr(),
                buffers["single"].shape[0],
                first,
                count,
                0,
                0,
                1,
            )
        )

    def memory_token(self) -> tuple[int, int, int, int]:
        return (
            int(self.lib.native_stack_scratch_bytes()),
            int(self.lib.native_stack_memory_generation()),
            int(self.lib.native_stack_scratch_releases()),
            int(self.lib.native_stack_vmm_inactive()),
        )

    def short_pair(self, tokens: int) -> int:
        value = int(self.lib.native_stack_short_pair(tokens))
        if value < 0:
            self.check(value)
        return value


def execute(config: Config, report: dict[str, Any]) -> None:
    import torch
    from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
    from nucleo.model.modules.pairformer import PairformerBlock

    assert_idle()
    require(torch.cuda.is_available(), "gpu_unavailable", "A CUDA GPU is required")
    require(
        str(torch.__version__) == "2.8.0+cu128",
        "environment_mismatch",
        "Use the preserved C03 Torch2.8.0+cu128 environment",
    )
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    stream = torch.cuda.default_stream()
    torch.cuda.set_stream(stream)
    require(
        int(stream.cuda_stream) == 0,
        "stream_mismatch",
        "Original fused LayerNorm requires the legacy default stream",
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(
        digest(config.states) == STATES_SHA256,
        "input_mismatch",
        "--states is not the verified C02 48-block artifact",
    )
    states = torch.load(config.states, map_location="cpu", weights_only=True, mmap=True)
    require(
        isinstance(states, list) and len(states) == 48,
        "input_mismatch",
        "Expected the ordered list of 48 trained state_dicts",
    )
    state_hashes = [canonical_state_hash(state) for state in states]
    require(
        len(set(state_hashes)) == 48,
        "input_mismatch",
        "The trained-stack states are not all distinct",
    )
    manifest = validate_export(config.weights, config.depth, state_hashes)
    require(
        digest(config.capture) == CAPTURE_SHA256,
        "input_mismatch",
        "--capture is not the verified C01 cropped capture",
    )
    capture = torch.load(config.capture, map_location="cpu", weights_only=True, mmap=True)
    saved_state = capture["state_dict"]
    equal = set(saved_state) == set(states[0]) and all(
        saved_state[name].dtype == states[0][name].dtype
        and tuple(saved_state[name].shape) == tuple(states[0][name].shape)
        and torch.equal(saved_state[name], states[0][name])
        for name in states[0]
    )
    require(equal, "input_mismatch", "Captured block0 differs from the trained checkpoint")
    n = config.tokens
    require(
        capture["s"].ndim == 2
        and capture["s"].shape[0] >= n
        and capture["s"].shape[1] == 384
        and capture["z"].ndim == 3
        and min(capture["z"].shape[:2]) >= n
        and capture["z"].shape[2] == 128,
        "input_mismatch",
        "Capture cannot supply the requested real token crop",
    )
    require(
        all(bool(torch.isfinite(capture[key]).all()) for key in ("s", "z")),
        "input_mismatch",
        "Capture contains non-finite values",
    )
    report["provenance"] = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "states_sha256": STATES_SHA256,
        "state_hashes": state_hashes,
        "distinct_states": 48,
        "prefixes": manifest["prefixes"],
        "block0_equals_capture": {"passed": True, "tensor_count": 57},
        "capture_sha256": digest(config.capture),
        "library_sha256": digest(config.library),
        "weights_manifest_sha256": digest(config.weights / "stack.json"),
        "native_files": manifest["files"],
        "source_pins": manifest["source_pins"],
        "captured_dtypes": {key: str(capture[key].dtype) for key in ("s", "z")},
        "captured_shapes": {key: list(capture[key].shape) for key in ("s", "z")},
    }
    source = Path(inspect.getfile(PairformerBlock))
    ln_path = Path(kernel().__file__)
    require(
        digest(ln_path) == "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a",
        "environment_mismatch",
        "Original fused LayerNorm cache changed after preflight",
    )
    properties = torch.cuda.get_device_properties(0)
    report["environment"] = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cuequivariance": importlib.metadata.version("cuequivariance"),
        "cuequivariance_torch": importlib.metadata.version("cuequivariance-torch"),
        "pairformer_source": str(source),
        "pairformer_source_sha256": digest(source),
        "fused_layernorm": str(ln_path),
        "fused_layernorm_sha256": digest(ln_path),
        "gpu": {
            "name": properties.name,
            "memory_bytes": properties.total_memory,
            "capability": [properties.major, properties.minor],
        },
        "pytorch_stream": int(stream.cuda_stream),
        "native_stream": 1,
    }
    minimum_free = torch.cuda.mem_get_info()[0]

    def memory_check(phase: str) -> int:
        nonlocal minimum_free
        free = int(torch.cuda.mem_get_info()[0])
        minimum_free = min(minimum_free, free)
        report["minimum_free_bytes"] = minimum_free
        require(
            free >= HEADROOM,
            "insufficient_gpu_headroom",
            f"{phase}: free={free} bytes, required={HEADROOM}; no offload attempted",
        )
        return free

    memory_check("before weight loading")
    blocks: list[Any] = []
    for index in range(config.depth):
        block = PairformerBlock(c_z=128, c_s=384).eval()
        block.load_state_dict(states[index], strict=True)
        require(
            isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
            "environment_mismatch",
            "Original fused LayerNorm is unavailable",
        )
        blocks.append(block.to(device="cuda", dtype=torch.float32))
        memory_check(f"reference block {index} loaded")
    parameters = [parameter for block in blocks for parameter in block.parameters()]
    parameter_ptrs = [parameter.data_ptr() for parameter in parameters]
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    require(
        all(
            parameter.device.type == "cuda" and parameter.dtype == torch.float32
            for parameter in parameters
        ),
        "residency_failed",
        "Reference parameters are not all resident FP32 CUDA tensors",
    )
    report["resident_weights"] = {
        "reference_blocks": len(blocks),
        "reference_bytes": parameter_bytes,
        "native_parameter_bytes": manifest["files"]["model.bin"]["bytes"],
    }
    progress(config.output, "native_init", depth=config.depth)
    native = NativeStack(config, manifest["prefixes"])
    memory_check("native weights loaded")
    require(native.memory_token()[3] == 1, "residency_failed", "Native VMM path is active")
    original = {
        "single": capture["s"][:n].contiguous().to(device="cuda", dtype=torch.float32),
        "pair": capture["z"][:n, :n].contiguous().to(device="cuda", dtype=torch.float32),
    }
    changed = {name: value * 0.97 for name, value in original.items()}
    require(
        all(not torch.equal(original[name], changed[name]) for name in NAMES),
        "changed_input_control_failed",
        "Perturbation did not change both captured tensors",
    )
    reference_buffers = {name: torch.empty_like(value) for name, value in original.items()}
    native_buffers = {name: torch.empty_like(value) for name, value in original.items()}
    native_buffers.update(
        mask=torch.ones((n, n), device="cuda", dtype=torch.float32),
        seq=torch.ones(n, device="cuda", dtype=torch.float32),
    )

    def reset(buffers: TensorBuffers, inputs: TensorBuffers) -> None:
        for name in NAMES:
            buffers[name].copy_(inputs[name])
        torch.cuda.synchronize()

    def original_layer(index: int) -> None:
        single, pair = blocks[index].forward(
            reference_buffers["single"],
            reference_buffers["pair"],
            pair_mask=None,
            inplace_safe=True,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            chunk_size=256,
        )
        reference_buffers.update(single=single, pair=pair)

    def operation(variant: str) -> None:
        if variant == "reference":
            for index in range(config.depth):
                original_layer(index)
        else:
            native.run(native_buffers, 0, config.depth)

    def run_reset(variant: str) -> None:
        reset(reference_buffers if variant == "reference" else native_buffers, original)

    gold: dict[str, TensorBuffers] = {}
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        report["equivalence"] = []
        for label, inputs in (
            ("original", original),
            ("changed", changed),
            ("original_again", original),
        ):
            assert_idle()
            reset(reference_buffers, inputs)
            reset(native_buffers, inputs)
            layers: list[dict[str, Any]] = []
            for index in range(config.depth):
                original_layer(index)
                native.run(native_buffers, index, 1)
                torch.cuda.synchronize()
                require(
                    all(reference_buffers[name].dtype == torch.float32 for name in NAMES),
                    "precision_mismatch",
                    "Reference left the FP32 panel",
                )
                result = compare(reference_buffers, native_buffers)
                layers.append({"layer": index, "cumulative_blocks": index + 1, **result})
                free = memory_check(f"{label}, cumulative layer {index}")
                progress(
                    config.output,
                    "cumulative_equivalence",
                    input=label,
                    layer=index,
                    passed=result["passed"],
                    free_bytes=free,
                )
            cumulative = {name: native_buffers[name].clone() for name in NAMES}
            reset(native_buffers, inputs)
            native.run(native_buffers, 0, config.depth)
            torch.cuda.synchronize()
            row: dict[str, Any] = {
                "input": label,
                "layers": layers,
                "batched_vs_reference": compare(reference_buffers, native_buffers),
                "batched_vs_cumulative_native": compare(cumulative, native_buffers),
            }
            row["passed"] = (
                all(layer["passed"] for layer in layers)
                and row["batched_vs_reference"]["passed"]
                and row["batched_vs_cumulative_native"]["passed"]
            )
            report["equivalence"].append(row)
            del cumulative
            if label == "original":
                gold = {
                    "reference": {name: reference_buffers[name].clone() for name in NAMES},
                    "native": {name: native_buffers[name].clone() for name in NAMES},
                }
            elif label == "changed":
                changes = {
                    variant: compare(gold[variant], values)
                    for variant, values in (
                        ("reference", reference_buffers),
                        ("native", native_buffers),
                    )
                }
                report["changed_input_control"] = {
                    "perturbation": "Both FP32 captured inputs multiplied by 0.97 before reset",
                    "response_metrics": changes,
                    "passed": all(
                        value.get("finite") and value.get("absolute_max", 0) > 0
                        for comparison in changes.values()
                        for value in comparison["tensors"].values()
                    ),
                    "note": (
                        "Response comparison tolerances describe differences; "
                        "nonzero finite responses are required here."
                    ),
                }
            else:
                repeated = {
                    variant: compare(gold[variant], values)
                    for variant, values in (
                        ("reference", reference_buffers),
                        ("native", native_buffers),
                    )
                }
                report["repeat_control"] = {
                    "comparisons": repeated,
                    "passed": all(value["passed"] for value in repeated.values()),
                }
            memory_check(f"{label}, end-stack checks")
        gold.clear()
        report["equivalent"] = all(row["passed"] for row in report["equivalence"])
        require(
            report["equivalent"],
            "rejected_numerically",
            "Cumulative or batched trained-stack equivalence failed",
        )
        require(
            report["changed_input_control"]["passed"] and report["repeat_control"]["passed"],
            "changed_input_control_failed",
            "Changed-input or reset control failed",
        )

        for iteration in range(3):
            for variant in ("reference", "native"):
                run_reset(variant)
                operation(variant)
                torch.cuda.synchronize()
                memory_check(f"warmup {iteration}, {variant}")
        require(
            native.short_pair(n) == 0 and native.memory_token()[3] == 1,
            "residency_failed",
            "Native low-memory/VMM path is active",
        )
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record(stream)
        end.record(stream)
        end.synchronize()
        before = native.memory_token()
        stats_before = torch.cuda.memory_stats()
        minimum_timed_free = int(torch.cuda.mem_get_info()[0])
        pairs = 6 if config.depth == 48 else 12
        report["timings"] = []
        for iteration in range(pairs):
            assert_idle()
            order = ("reference", "native") if iteration % 2 == 0 else ("native", "reference")
            for variant in order:
                run_reset(variant)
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
                require(
                    native.memory_token() == before,
                    "residency_failed",
                    "Native allocation/release state changed during warmed timing",
                )
            progress(config.output, "timing_pair", iteration=iteration, order=list(order))
        assert_idle()
        after = native.memory_token()
        stats_after = torch.cuda.memory_stats()
        report["memory"] = {
            "native_before": list(before),
            "native_after": list(after),
            "minimum_free_bytes": minimum_free,
            "minimum_timed_free_bytes": minimum_timed_free,
            "required_headroom_bytes": HEADROOM,
            "short_pair": native.short_pair(n),
            "allocator_retry_delta": stats_after["num_alloc_retries"]
            - stats_before["num_alloc_retries"],
            "allocator_oom_delta": stats_after["num_ooms"] - stats_before["num_ooms"],
            "peak_torch_reserved_bytes": stats_after["reserved_bytes.all.peak"],
            "peak_torch_allocated_bytes": stats_after["allocated_bytes.all.peak"],
            "reference_parameter_addresses_unchanged": parameter_ptrs
            == [parameter.data_ptr() for parameter in parameters],
            "headroom_measurement": (
                "Sampled after each cumulative layer, validation panel, warmup and "
                "timed operation; Torch allocator peaks also recorded."
            ),
        }
        require(
            after == before
            and after[3] == 1
            and report["memory"]["allocator_retry_delta"]
            == report["memory"]["allocator_oom_delta"]
            == 0
            and report["memory"]["reference_parameter_addresses_unchanged"],
            "residency_failed",
            "Resident-memory controls failed",
        )
        indexed = {
            variant: {
                row["iteration"]: row for row in report["timings"] if row["variant"] == variant
            }
            for variant in ("reference", "native")
        }
        ratios = [
            indexed["reference"][i]["gpu_ms"] / indexed["native"][i]["gpu_ms"] for i in range(pairs)
        ]
        report["summary"] = {
            "timing_pairs": pairs,
            "reference": {
                key: statistics.median(row[key] for row in indexed["reference"].values())
                for key in ("gpu_ms", "wall_ms")
            },
            "native": {
                key: statistics.median(row[key] for row in indexed["native"].values())
                for key in ("gpu_ms", "wall_ms")
            },
            "native_speedup_vs_reference": {
                "median": statistics.median(ratios),
                "range": [min(ratios), max(ratios)],
                "ratios": ratios,
            },
        }
        if config.profile:
            profile_before = native.memory_token()
            profile_stats = torch.cuda.memory_stats()
            assert_idle()
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                for variant in ("reference", "native"):
                    run_reset(variant)
                    with torch.profiler.record_function("cycle_measured_" + variant):
                        operation(variant)
                        torch.cuda.synchronize()
                    memory_check(f"profile {variant}")
            trace = config.output / "trace.json"
            require(not trace.exists(), "output_exists", "Refusing to overwrite a trace")
            profiler.export_chrome_trace(str(trace))
            report["trace_audit"] = trace_audit(trace)
            profile_after = torch.cuda.memory_stats()
            report["profile_memory"] = {
                "native_before": list(profile_before),
                "native_after": list(native.memory_token()),
                "allocator_retry_delta": profile_after["num_alloc_retries"]
                - profile_stats["num_alloc_retries"],
                "allocator_oom_delta": profile_after["num_ooms"] - profile_stats["num_ooms"],
            }
            require(
                native.memory_token() == profile_before
                and report["profile_memory"]["allocator_retry_delta"]
                == report["profile_memory"]["allocator_oom_delta"]
                == 0
                and report["trace_audit"]["passed"],
                "residency_failed",
                "Optional profile residency checks failed",
            )
            assert_idle()
        report["status"] = "completed"


def parse_args(arguments: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "weights", "states", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=(128, 256), required=True)
    parser.add_argument("--depth", type=int, choices=(2, 4, 48), required=True)
    parser.add_argument("--candidate-flags", type=int, default=0)
    parser.add_argument(
        "--profile", action="store_true", help="Collect a separate post-timing trace"
    )
    values = parser.parse_args(arguments)
    if values.candidate_flags < 0:
        parser.error("--candidate-flags must be nonnegative")
    return Config(**vars(values))


def main(arguments: Sequence[str] | None = None) -> int:
    config = parse_args(arguments)
    config.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "starting",
        "tokens": config.tokens,
        "depth": config.depth,
        "candidate_flags": config.candidate_flags,
        "profile_requested": config.profile,
        "precision": "FP32; TF32 disabled; autocast disabled; no FP8",
        "scope": (
            "Actual consecutive distinct trained blocks on cropped captured first-block "
            "activations; not a full-model or deployed BF16 comparison."
        ),
        "tolerances": {"relative_rms": RMS_LIMIT, "scaled_max": MAX_LIMIT},
        "reference": {
            "call": "original PairformerBlock.forward",
            "pair_mask": None,
            "inplace_safe": True,
            "triangle_multiplicative": "torch",
            "triangle_attention": "torch",
            "chunk_size": 256,
        },
        "native": {
            "first": 0,
            "count": config.depth,
            "one_C_call_per_timed_stack": True,
            "mask_all_ones": True,
            "short_pair_times": 18,
        },
        "timing_excludes": [
            "file loading",
            "weight upload",
            "initialization",
            "validation",
            "warmup",
            "input reset",
            "optional profiling",
        ],
        "argv": sys.argv if arguments is None else list(arguments),
        "cwd": str(Path.cwd()),
        "paths": {
            name: str(getattr(config, name).resolve())
            for name in ("library", "weights", "states", "capture", "output")
        },
        "script_sha256": digest(Path(__file__)),
        "python": sys.version,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(config.output / "started.json", report)
    started = time.monotonic()
    try:
        progress(config.output, "validate_and_load")
        execute(config, report)
    except Exception as exc:
        status = exc.status if isinstance(exc, BenchmarkFailure) else "failed"
        if type(exc).__name__ == "OutOfMemoryError":
            status = "insufficient_gpu_memory"
        report.update(
            status=status, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()
        )
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(config.output / "result.json", report)
    print(json.dumps({"status": report["status"], "result": str(config.output / "result.json")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
