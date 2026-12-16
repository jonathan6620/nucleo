#!/usr/bin/env python3
"""Audited production BF16 reference versus the established native mixed path."""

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
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from types import FrameType
from typing import Any

import torch

STUDY = Path(__file__).resolve().parents[2]
LIMITS = {"relative_rms": 0.01, "scaled_max": 0.05}
MANIFEST_SHA = "25e7ed0c7784998ce31c64b80fe7c154777a9652f8f0c05fdb36a594eb696a8d"
STATES_SHA = "ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693"
CHECKPOINT_SHA = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
MIN_FREE = 1 << 30
NAMES = ("single", "pair")
SOURCE_PINS = {
    "nucleo.model.modules.pairformer": (
        "e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544"
    ),
    "nucleo.model.triangular.triangular": (
        "2744d0beec418c3fc65891773e461250b9c698211d870acd20e936fb2e3c5486"
    ),
    "nucleo.model.triangular.layers": (
        "8db44607de20e2ab9a8a01cd8a6f4a76a6bf46c20d83176875fe2dd27f25b171"
    ),
    "nucleo.model.layer_norm.layer_norm": (
        "ec749e68f172d196c2bf0e79e61f58b6dc08632e85241176daf708b956cc2e13"
    ),
}
Values = dict[str, torch.Tensor]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def tensor_stats(value: torch.Tensor) -> dict[str, Any]:
    """CPU reductions in bounded chunks; no extra full-size FP32 GPU tensor."""
    cpu = value.detach().cpu().contiguous().view(-1)
    square_sum, maximum, minimum = 0.0, -math.inf, math.inf
    for part in cpu.split(1 << 20):
        floating = part.float()
        if not bool(torch.isfinite(floating).all()):
            return {"finite": False, "dtype": str(value.dtype), "shape": list(value.shape)}
        square_sum += float(floating.square().sum(dtype=torch.float64))
        maximum = max(maximum, float(floating.max()))
        minimum = min(minimum, float(floating.min()))
    return {
        "finite": True,
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "rms": math.sqrt(square_sum / cpu.numel()),
        "min": minimum,
        "max": maximum,
    }


def errors(reference: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    """Parent stages.py formulas; FP32 deltas, double scalar accumulation on CPU."""
    require(reference.shape == observed.shape, "Comparison shape mismatch")
    a = reference.detach().cpu().contiguous().view(-1)
    b = observed.detach().cpu().contiguous().view(-1)
    error_square, reference_square, delta_max, reference_max = 0.0, 0.0, 0.0, 0.0
    for left, right in zip(a.split(1 << 20), b.split(1 << 20), strict=True):
        left, right = left.float(), right.float()
        if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
            return {"finite": False, "passed": False}
        delta = right - left
        error_square += float(delta.square().sum(dtype=torch.float64))
        reference_square += float(left.square().sum(dtype=torch.float64))
        delta_max = max(delta_max, float(delta.abs().max()))
        reference_max = max(reference_max, float(left.abs().max()))
    relative = math.sqrt(error_square / a.numel()) / max(
        math.sqrt(reference_square / a.numel()), 1e-12
    )
    scaled = delta_max / max(reference_max, 1e-12)
    return {
        "finite": True,
        "relative_rms": relative,
        "scaled_max": scaled,
        "max_abs": delta_max,
        "passed": relative <= LIMITS["relative_rms"] and scaled <= LIMITS["scaled_max"],
    }


def compare(reference: Values, observed: Values) -> dict[str, Any]:
    result = {key: errors(reference[key], observed[key]) for key in NAMES}
    return {**result, "passed": all(result[key]["passed"] for key in NAMES)}


def cpu_copy(values: Values) -> Values:
    return {key: values[key].detach().cpu().clone() for key in NAMES}


def canonical_state(state: dict[str, torch.Tensor]) -> str:
    value = hashlib.sha256()
    require(len(state) == 57, "Each trained block must have all 57 original tensors")
    for name, tensor in sorted(state.items()):
        require(tensor.dtype == torch.float32, f"Original parameter is not FP32: {name}")
        value.update(name.encode() + b"\0")
        value.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode() + b"\0")
        value.update(tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return value.hexdigest()


def read_inputs(args: argparse.Namespace, report: dict[str, Any]) -> tuple[Any, Any, list[str]]:
    manifest_path = STUDY / "manifest.json"
    require(digest(manifest_path) == MANIFEST_SHA, "Parent tolerance manifest pin changed")
    limits = json.loads(manifest_path.read_text())["tolerances"]["fast"]
    require(limits == LIMITS, "Parent mixed thresholds changed; audit a new protocol")
    require(digest(args.states) == STATES_SHA, "Ordered C02 state-file SHA256 mismatch")
    states = torch.load(args.states, map_location="cpu", mmap=True, weights_only=True)
    require(isinstance(states, list) and len(states) == 48, "Expected 48 ordered original states")
    stack_path = args.weights / "stack.json"
    stack = json.loads(stack_path.read_text())
    count, prefixes = stack["block_count"], stack["prefixes"]
    require(stack["complete"] and stack["abi_version"] == 1, "Incomplete or wrong-ABI export")
    require(
        not stack["execution_test"] and not stack["duplicate_state_groups"],
        "Repeated-block execution exports are excluded",
    )
    require(prefixes == [f"block{i}" for i in range(count)], "Non-consecutive native prefixes")
    require(args.depth <= count <= 48, "Export does not contain requested genuine block prefix")
    require(stack["source_pins"]["checkpoint_sha256"] == CHECKPOINT_SHA, "Wrong checkpoint pin")
    for name, receipt in stack["files"].items():
        path = args.weights / name
        require(path.parent == args.weights, "Unexpected nested export path")
        require(
            path.stat().st_size == receipt["bytes"] and digest(path) == receipt["sha256"],
            f"Native export changed: {name}",
        )
    state_hashes = [canonical_state(state) for state in states]
    require(len(set(state_hashes)) == 48, "The ordered states are not all distinct")
    for index, block in enumerate(stack["blocks"]):
        require(
            block["index"] == index and block["prefix"] == prefixes[index],
            "Export block ordering changed",
        )
        require(
            block["source_state_sha256"] == state_hashes[index],
            f"Native/source parameter mismatch at block {index}",
        )
    capture = torch.load(args.capture, map_location="cpu", mmap=True, weights_only=True)
    n = args.tokens
    require(
        capture["s"].dtype == torch.bfloat16 and capture["z"].dtype == torch.bfloat16,
        "Expected the actual BF16 production boundary, without recasting an FP32 capture",
    )
    require(
        capture["s"].ndim == 2 and capture["s"].shape[1] == 384, "Invalid captured single shape"
    )
    require(
        capture["z"].shape == (capture["s"].shape[0], capture["s"].shape[0], 128),
        "Invalid captured pair shape",
    )
    require(capture["s"].shape[0] >= n, "Requested tokens exceed the real capture; no padding")
    require(canonical_state(capture["state_dict"]) == state_hashes[0], "Wrong captured block 0")
    report["inputs"] = {
        "library": {"path": str(args.library), "sha256": digest(args.library)},
        "states": {"path": str(args.states), "sha256": STATES_SHA},
        "capture": {
            "path": str(args.capture),
            "sha256": digest(args.capture),
            "source_tokens": capture["s"].shape[0],
        },
        "export": {
            "path": str(args.weights),
            "manifest_sha256": digest(stack_path),
            "files": stack["files"],
            "loaded_prefixes": prefixes,
            "executed_prefixes": prefixes[: args.depth],
        },
        "canonical_original_state_sha256": state_hashes,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "tolerance_source": {
            "path": str(manifest_path),
            "sha256": MANIFEST_SHA,
            "key": "tolerances.fast",
            "limits": LIMITS,
        },
    }
    return states, capture, prefixes


class DeviceGuard:
    """Bounded CPU NVML sampling throughout execution, including native allocation."""

    def __init__(self) -> None:
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        require(pynvml.nvmlDeviceGetCount() == 1, "This probe is scoped to the single-GPU Dell")
        self.device = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.stop = threading.Event()
        self.failure: str | None = None
        self.minimum_free = 1 << 63
        self.samples = 0
        self.foreign_pids: set[int] = set()
        self.sample()
        self.check()
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def sample(self) -> None:
        memory = self.nv.nvmlDeviceGetMemoryInfo(self.device)
        self.minimum_free = min(self.minimum_free, int(memory.free))
        self.samples += 1
        processes = self.nv.nvmlDeviceGetComputeRunningProcesses(self.device)
        self.foreign_pids.update(int(p.pid) for p in processes if int(p.pid) != os.getpid())
        if memory.free < MIN_FREE:
            self.failure = f"GPU free memory below 1 GiB: {memory.free} bytes"
        if self.foreign_pids:
            self.failure = f"Other GPU compute processes observed: {sorted(self.foreign_pids)}"

    def loop(self) -> None:
        while not self.stop.wait(0.05):
            try:
                self.sample()
            except Exception as error:
                self.failure = f"NVML sampling failed: {error}"
                return

    def check(self) -> None:
        if self.failure:
            raise RuntimeError(self.failure)

    def receipt(self) -> dict[str, Any]:
        return {
            "sample_interval_seconds": 0.05,
            "samples": self.samples,
            "minimum_observed_free_bytes": self.minimum_free,
            "required_free_bytes": MIN_FREE,
            "other_compute_pids": sorted(self.foreign_pids),
            "failure": self.failure,
            "limit": "50 ms NVML samples plus synchronized boundary checks; not continuous proof",
        }

    def close(self) -> None:
        self.stop.set()
        self.worker.join(timeout=2)
        self.nv.nvmlShutdown()


class Native:
    def __init__(self, library: Path, weights: Path, prefixes: list[str]) -> None:
        self.lib = ctypes.CDLL(str(library), mode=ctypes.RTLD_LOCAL)
        signatures = {
            "native_stack_abi_version": ([], ctypes.c_int),
            "native_stack_last_error": ([], ctypes.c_char_p),
            "native_stack_configure": ([ctypes.c_int, ctypes.c_double], ctypes.c_int),
            "native_stack_set_candidate": ([ctypes.c_int], ctypes.c_int),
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
        for name, (arguments, result) in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, result
        require(self.lib.native_stack_abi_version() == 1, "Native stack ABI must be version 1")
        self.check(self.lib.native_stack_configure(1, 18.0))
        self.check(self.lib.native_stack_set_candidate(0))
        self.prefixes = (ctypes.c_char_p * len(prefixes))(*(p.encode() for p in prefixes))
        self.check(
            self.lib.native_stack_init(str(weights).encode(), self.prefixes, len(prefixes), 1)
        )
        require(
            self.lib.native_stack_block_count() == len(prefixes), "Native prefix count mismatch"
        )

    def check(self, code: int) -> None:
        if code:
            raise RuntimeError(self.lib.native_stack_last_error().decode())

    def run(self, values: Values, first: int, count: int) -> None:
        self.check(
            self.lib.native_stack_run(
                values["pair"].data_ptr(),
                values["single"].data_ptr(),
                values["mask"].data_ptr(),
                values["seq"].data_ptr(),
                values["single"].shape[0],
                first,
                count,
                1,
                1,
                1,
            )
        )

    def token(self) -> tuple[int, int, int, int]:
        return (
            int(self.lib.native_stack_scratch_bytes()),
            int(self.lib.native_stack_memory_generation()),
            int(self.lib.native_stack_scratch_releases()),
            int(self.lib.native_stack_vmm_inactive()),
        )


class BackendAudit:
    """Observe original Python dispatch in diagnostics without replacing any kernel."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()

    def profile(self, frame: FrameType, event: str, argument: Any) -> None:
        if event != "call":
            return
        path, name = frame.f_code.co_filename, frame.f_code.co_name
        if "cuequivariance_torch/primitives/triangle.py" in path and name in (
            "triangle_attention",
            "triangle_multiplicative_update",
        ):
            self.counts[name] += 1
        if "cuequivariance_ops_torch/" in path and name in (
            "_triangle_attention_torch",
            "_tri_mul_torch",
        ):
            self.counts["fallback:" + name] += 1

    def __enter__(self) -> BackendAudit:
        require(sys.getprofile() is None, "Unexpected existing Python profiler")
        sys.setprofile(self.profile)
        return self

    def __exit__(self, *unused: Any) -> None:
        sys.setprofile(None)

    def receipt(self) -> dict[str, Any]:
        passed = (
            self.counts["triangle_attention"] >= 2
            and self.counts["triangle_multiplicative_update"] == 2
            and not any(
                value for name, value in self.counts.items() if name.startswith("fallback:")
            )
        )
        return {
            "calls": dict(self.counts),
            "passed": passed,
            "scope": "Original CuEq Python dispatch; explicit Torch fallback excluded",
        }


class StageDiagnostics:
    def __init__(self, block: Any, rows: list[dict[str, Any]], index: int) -> None:
        self.handles: list[Any] = []
        for name in (
            "tri_mul_out",
            "tri_mul_in",
            "tri_att_start",
            "tri_att_end",
            "pair_transition",
            "attention_pair_bias",
            "single_transition",
        ):

            def hook(module: Any, args: Any, kwargs: Any, result: Any, stage: str = name) -> None:
                cpu = result.detach().cpu()
                residual = stage not in ("tri_mul_out", "tri_mul_in")
                if residual:
                    original = kwargs["a"] if stage == "attention_pair_bias" else args[0]
                    cpu = original.detach().cpu().clone().add_(cpu)
                row: dict[str, Any] = {
                    "block": index,
                    "stage": stage,
                    "meaning": "post-residual activation",
                    "stats": tensor_stats(cpu),
                }
                rows.append(row)
                require(row["stats"]["finite"], f"Non-finite original stage: block {index} {stage}")

            self.handles.append(getattr(block, name).register_forward_hook(hook, with_kwargs=True))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def run(args: argparse.Namespace, report: dict[str, Any], output: Path) -> None:
    torch.set_num_threads(4)
    states, capture, prefixes = read_inputs(args, report)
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
        "Use the frozen C03 Torch/Triton environment",
    )
    require(
        all(
            version == "0.9.1"
            for name, version in versions.items()
            if name.startswith("cuequivariance")
        ),
        "CuEq must be exactly 0.9.1",
    )
    report["versions"] = versions
    effective_environment = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in effective_environment.items():
        require(os.environ.get(name, default) == default, f"Production default changed: {name}")
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "NVIDIA_TF32_OVERRIDE disables TF32")
    report["effective_environment"] = {
        **effective_environment,
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "NUCLEO_KERNEL_CACHE": os.environ.get("NUCLEO_KERNEL_CACHE"),
    }
    original = {
        "single": capture["s"][: args.tokens].contiguous().clone(),
        "pair": capture["z"][: args.tokens, : args.tokens].contiguous().clone(),
    }
    changed = {name: (value.float() * 0.97).to(torch.bfloat16) for name, value in original.items()}
    report["input_stats"] = {
        label: {name: tensor_stats(value) for name, value in values.items()}
        for label, values in (("original", original), ("changed", changed))
    }
    require(
        all(row["finite"] for rows in report["input_stats"].values() for row in rows.values()),
        "Non-finite captured or changed input",
    )
    require(
        all(not torch.equal(original[key], changed[key]) for key in NAMES),
        "Changed BF16 input must be distinguishable",
    )
    guard: DeviceGuard | None = None
    try:
        guard = DeviceGuard()
        require(torch.cuda.device_count() == 1, "One visible Dell GPU is required")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(
            torch.cuda.current_stream().cuda_stream == 0,
            "Original fused LN requires legacy default",
        )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": gpu.name,
            "total_memory_bytes": gpu.total_memory,
            "capability": list(torch.cuda.get_device_capability(0)),
        }
        require(torch.cuda.get_device_capability(0) == (8, 9), "Expected the audited sm89 Dell")
        from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        for name, expected in SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            actual = digest(path)
            report["reference_sources"][name] = {"path": str(path), "sha256": actual}
            require(actual == expected, f"Pinned original source changed: {name}")
        blocks = [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(args.depth)]
        for index, block in enumerate(blocks):
            block.load_state_dict(states[index], strict=True)
            require(
                isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
                "Original fused LayerNorm unavailable; no fallback allowed",
            )
            block.cuda()
        ln_path = Path(kernel().__file__)
        require(
            digest(ln_path) == "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a",
            "Original fused LayerNorm changed after cache preflight",
        )
        report["fused_layernorm"] = {
            "path": str(ln_path),
            "sha256": digest(ln_path),
            "stream": "legacy default, native handle 1",
        }
        reference = {
            name: torch.empty_like(value, device="cuda") for name, value in original.items()
        }
        native_buffers = {
            "single": torch.empty((args.tokens, 384), device="cuda", dtype=torch.float32),
            "pair": torch.empty_like(original["pair"], device="cuda"),
            "mask": torch.ones(args.tokens, args.tokens, device="cuda", dtype=torch.float32),
            "seq": torch.ones(args.tokens, device="cuda", dtype=torch.float32),
        }
        final_single = torch.empty_like(reference["single"])
        native = Native(args.library, args.weights, prefixes)

        def barrier(*, check_short_pair: bool = True) -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= MIN_FREE, "CUDA headroom below 1 GiB")
            require(native.token()[3] == 1, "Native VMM/page path is active")
            if check_short_pair:
                require(
                    native.lib.native_stack_short_pair(args.tokens) == 0,
                    "Native memory fallback active",
                )

        def reset(which: str, inputs: Values) -> None:
            destination = reference if which == "reference" else native_buffers
            for name in NAMES:
                destination[name].copy_(inputs[name])

        def reference_block(index: int, values: Values) -> Values:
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
                single.dtype == torch.bfloat16 and pair.dtype == torch.bfloat16,
                "Original production boundary stopped being BF16",
            )
            return {"single": single, "pair": pair}

        def native_result() -> Values:
            # This copy converts into a preallocated BF16 output and is INSIDE operation/timing.
            final_single.copy_(native_buffers["single"])
            return {"single": final_single, "pair": native_buffers["pair"]}

        def operation(which: str) -> Values:
            if which == "native":
                native.run(native_buffers, 0, args.depth)
                return native_result()
            values = reference
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for index in range(args.depth):
                    values = reference_block(index, values)
            return values

        # PAIR16 is set by the first native dispatch, not native_stack_init.
        barrier(check_short_pair=False)
        with torch.inference_mode():
            originals: dict[str, Values] = {}
            numerical_pass = True
            for label, inputs in (
                ("original", original),
                ("changed", changed),
                ("original_again", original),
            ):
                reset("reference", inputs)
                reset("native", inputs)
                values = reference
                case: dict[str, Any] = {"input": label, "blocks": [], "passed": True}
                report["diagnostics"].append(case)
                for index in range(args.depth):
                    hooks = (
                        StageDiagnostics(blocks[index], report["original_stages"], index)
                        if label == "original"
                        else None
                    )
                    try:
                        with (
                            BackendAudit() as backend,
                            torch.autocast("cuda", dtype=torch.bfloat16),
                        ):
                            values = reference_block(index, values)
                    finally:
                        if hooks:
                            hooks.close()
                    native.run(native_buffers, index, 1)
                    observed = native_result()
                    barrier()
                    row: dict[str, Any] = {
                        "block": index,
                        "prefix": prefixes[index],
                        "cumulative_error": compare(values, observed),
                        "backend": backend.receipt(),
                    }
                    case["blocks"].append(row)
                    require(
                        row["backend"]["passed"], "CuEq dispatch absent or Torch fallback observed"
                    )
                    case["passed"] = case["passed"] and row["cumulative_error"]["passed"]
                    save(output / "result.json", report)
                    require(
                        all(row["cumulative_error"][name]["finite"] for name in NAMES),
                        f"Non-finite cumulative block {index}",
                    )
                final = {"reference": cpu_copy(values), "native": cpu_copy(observed)}
                if label == "original":
                    originals = final
                elif label == "changed":
                    case["fresh_input_control"] = {
                        arm: compare(originals[arm], final[arm]) for arm in ("reference", "native")
                    }
                    require(
                        all(
                            any(
                                case["fresh_input_control"][arm][name]["max_abs"] > 0
                                for name in NAMES
                            )
                            for arm in ("reference", "native")
                        ),
                        "Changed input did not change both implementations' outputs",
                    )
                else:
                    case["repeat_control"] = {
                        arm: compare(originals[arm], final[arm]) for arm in ("reference", "native")
                    }
                    case["passed"] = case["passed"] and all(
                        row["passed"] for row in case["repeat_control"].values()
                    )
                numerical_pass = numerical_pass and case["passed"]
            # Confirm the exact timed whole-stack dispatch against the diagnostic reference.
            for which in ("reference", "native"):
                reset(which, original)
                values = operation(which)
                barrier()
                report["whole_stack_gate"][which] = compare(originals["reference"], values)
                numerical_pass = numerical_pass and report["whole_stack_gate"][which]["passed"]
            report["numerical_gate_passed"] = numerical_pass
            save(output / "result.json", report)
            if not numerical_pass:
                report["status"] = "numerical_failure"
                report["timing_skipped"] = (
                    "Pinned mixed tolerance failed; no relaxed or fallback timings"
                )
                return
            for _ in range(3):
                for which in ("reference", "native"):
                    reset(which, original)
                    operation(which)
                    barrier()
            baseline = native.token()
            report["native_counter_baseline"] = list(baseline)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            end.record()
            end.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for pair in range(6):
                order = ("reference", "native") if pair % 2 == 0 else ("native", "reference")
                for which in order:
                    reset(which, original)
                    barrier()
                    started = time.perf_counter()
                    begin.record()
                    values = operation(which)
                    end.record()
                    end.synchronize()
                    row = {
                        "pair": pair,
                        "order": list(order),
                        "arm": which,
                        "gpu_ms": begin.elapsed_time(end),
                        "wall_ms": (time.perf_counter() - started) * 1000,
                    }
                    report["timings"].append(row)
                    barrier()
                    require(
                        native.token() == baseline,
                        "Native allocation/release counters changed during timing",
                    )
                    save(output / "result.json", report)
            report["timing_summary"] = {
                which: {
                    "gpu_ms_median": statistics.median(
                        row["gpu_ms"] for row in report["timings"] if row["arm"] == which
                    ),
                    "wall_ms_median": statistics.median(
                        row["wall_ms"] for row in report["timings"] if row["arm"] == which
                    ),
                }
                for which in ("reference", "native")
            }
            report["timing_summary"]["paired_gpu_speedup_median"] = statistics.median(
                next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == pair and row["arm"] == "reference"
                )
                / next(
                    row["gpu_ms"]
                    for row in report["timings"]
                    if row["pair"] == pair and row["arm"] == "native"
                )
                for pair in range(6)
            )
            report["timing_memory"] = {
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "native_counters_end": list(native.token()),
            }
            if args.trace:
                report["trace"] = {"status": "running", "separate_from_timing": True}
                save(output / "result.json", report)
                from torch.profiler import ProfilerActivity, profile, record_function

                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    profile_memory=True,
                    record_shapes=False,
                ) as profiler:
                    for which in ("reference", "native"):
                        reset(which, original)
                        barrier()
                        with record_function("cycle_measured_" + which):
                            operation(which)
                            torch.cuda.synchronize()
                        barrier()
                profiler.export_chrome_trace(str(output / "trace.json"))
                report["trace"] = {
                    "status": "complete",
                    "path": "trace.json",
                    "sha256": digest(output / "trace.json"),
                    "separate_from_timing": True,
                }
                from evaluate import trace_audit

                report["trace"]["audit"] = trace_audit(output / "trace.json", 2)
                require(report["trace"]["audit"]["passed"], "Trace residency check failed")
                require(native.token() == baseline, "Native counters changed in separate trace")
            report["status"] = "passed"
    finally:
        if guard is not None:
            report["gpu_guard"] = guard.receipt()
            guard.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "weights", "states", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=(128, 256, 1434), required=True)
    parser.add_argument("--depth", type=int, choices=(1, 2, 48), required=True)
    parser.add_argument(
        "--trace", action="store_true", help="Separate trace after all gates and six timing pairs"
    )
    args = parser.parse_args()
    for name in ("library", "weights", "states", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c03_production_probe_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "cwd": str(Path.cwd()),
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": args.depth,
        "candidate_flags": 0,
        "scope": "Consecutive trained block prefix at captured boundary; no full-model claim",
        "reference": {
            "inputs": "BF16 single and pair",
            "parameters": "original FP32",
            "autocast": "CUDA BF16",
            "triangle_multiplicative": "cuequivariance",
            "triangle_attention": "cuequivariance",
            "tf32": True,
            "eval": True,
            "inplace_safe": True,
            "pair_mask": None,
            "chunk_size": 256,
            "fused_layernorm_required": True,
            "stream": "legacy default",
        },
        "native": {
            "fast": 1,
            "tf32": 1,
            "pair": "BF16",
            "single": "FP32 from BF16 input",
            "arithmetic": (
                "mixed: FP16 internals, different LayerNorm, FP32 intermediate single residual"
            ),
            "identical_bf16_arithmetic": False,
            "fp8": False,
            "final_single": "preallocated BF16 conversion inside every measured operation",
        },
        "limits": LIMITS,
        "diagnostics": [],
        "original_stages": [],
        "whole_stack_gate": {},
        "native_internal_stages": "unavailable; current ABI provides cumulative block errors only",
        "timing_design": "six alternating pairs, three warmups per arm; technical pilot only",
        "numerical_gate_passed": False,
        "timings": [],
        "trace": {"status": "requested" if args.trace else "not_requested"},
    }
    save(args.output / "result.json", report)
    try:
        run(args, report, args.output)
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
