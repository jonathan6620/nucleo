#!/usr/bin/env python3
"""C17 N128 triangle arithmetic localization; observation controls, no timings."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from observers import BOUNDARIES, OriginalTaps

STUDY = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
C16_SHA = "e722780ed216e847e221d8ca080a1fa708a5ccdee09c4b9e8e59acef27b490c6"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_module(name: str, path: Path) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


require(digest(STUDY / "cycles/c16/compare_triangle.py") == C16_SHA, "Frozen C16 harness changed")
c16 = load_module("_c17_c16", STUDY / "cycles/c16/compare_triangle.py")
LIMITS, BLOCKS, ARMS, STAGES = c16.LIMITS, c16.BLOCKS, c16.ARMS, c16.STAGES
CROP_SHA, FULL_SHA, LAYER_NORM_SHA = c16.CROP_SHA, c16.FULL_SHA, c16.LAYER_NORM_SHA
CUEQ_SOURCE_PINS = c16.CUEQ_SOURCE_PINS
load_snapshots, pair_error, reduction_token = (
    c16.load_snapshots,
    c16.pair_error,
    c16.reduction_token,
)
operand_proof = c16.operand_proof
TensorHolder = dict[str, torch.Tensor]


def bitwise(expected: torch.Tensor, observed: torch.Tensor) -> bool:
    return bool(
        expected.shape == observed.shape
        and expected.dtype == observed.dtype
        and torch.equal(
            expected.contiguous().view(torch.uint8), observed.contiguous().view(torch.uint8)
        )
    )


def boundary_stats(support: Any, expected: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    result: dict[str, Any] = pair_error(support, expected, observed)
    require(expected.dtype == observed.dtype == torch.bfloat16, "Boundary dtype changed")
    require(expected.shape == observed.shape == (128, 128, 128), "Boundary shape changed")
    result["bitwise_equal"] = bitwise(expected, observed)
    result["different_bf16_values"] = int((expected != observed).sum())
    result["different_bf16_bits"] = int(
        (expected.view(torch.int16) != observed.view(torch.int16)).sum()
    )
    result["elements"] = expected.numel()
    result["different_fraction"] = result["different_bf16_bits"] / expected.numel()
    return result


def verify_build(args: argparse.Namespace, report: dict[str, Any]) -> str:
    require(digest(args.build_receipt) == args.build_sha256, "C17 receipt SHA mismatch")
    record = json.loads(args.build_receipt.read_text())
    require(
        record["schema"] == "nucleo_c17_triangle_tap_build_v1"
        and record["status"] == "compiled"
        and record["exit_code"] == 0,
        "C17 was not compiled successfully",
    )
    builder = load_module("_c17_builder", ROOT / "build.py")
    parent = builder.parent_builder()
    require(record["c16"] == builder.C16_PINS, "C16 source pins changed")
    for name in ("build.py", "triangle_taps.cuh"):
        require(
            record["candidate"][name] == record["inputs"][name] == digest(ROOT / name),
            "C17 candidate differs from build",
        )
    generated, proof = builder.generate_taps((STUDY / "cycles/c16/bf16_triangle.cuh").read_text())
    require(
        record["tap_proof"] == proof
        and record["inputs"]["tap_functions.inc"] == hashlib.sha256(generated.encode()).hexdigest(),
        "C17 reverse-transform proof changed",
    )
    baseline = record["baseline"]
    require(
        parent.tree_digest(baseline["native_source_files"]) == parent.SOURCE_TREE_SHA256
        and parent.tree_digest(baseline["cpp_headers"]) == parent.CPP_HEADERS_SHA256,
        "Pinned native header trees changed",
    )
    stage = (STUDY / "cycles/c01/stack_stage.cu").read_bytes()
    precision = (STUDY / "cycles/c05/precision_api.cuh").read_bytes()
    require(
        hashlib.sha256(stage).hexdigest() == parent.STAGE_SHA256
        and hashlib.sha256(precision).hexdigest() == parent.PRECISION_SHA256,
        "Original C01/C05 prefix changed",
    )
    prefix = stage + b"\n" + precision + b'\n#include "triangle_api.cuh"\n'
    require(
        record["preserved_c16_prefix_bytes"] == len(prefix)
        and record["preserved_c16_prefix_sha256"] == hashlib.sha256(prefix).hexdigest(),
        "C16 translation-unit prefix changed",
    )
    require(
        record["inputs"]["stack_triangle_taps.cu"]
        == hashlib.sha256(prefix + b'#include "triangle_taps.cuh"\n').hexdigest(),
        "C17 translation unit changed",
    )
    require(
        all(
            record["inputs"][name] == builder.C16_PINS[name]
            for name in ("bf16_triangle.cuh", "triangle_api.cuh")
        ),
        "C16 headers were modified",
    )
    require(
        all(
            flag in record["command"]
            for flag in ("-O1", "-std=c++17", "-gencode=arch=compute_89,code=sm_89")
        )
        and "--use_fast_math" not in record["command"],
        "Compiler settings changed",
    )
    binary = digest(args.library)
    require(
        record["binary_sha256"] == binary and record["binary_bytes"] == args.library.stat().st_size,
        "C17 library differs from pinned build",
    )
    report["build"] = {
        "receipt": str(args.build_receipt),
        "sha256": args.build_sha256,
        "binary_sha256": binary,
        "tap_proof": proof,
        "c16": record["c16"],
        "candidate": record["candidate"],
    }
    return binary


class Triangle:
    def __init__(self, native: Any) -> None:
        self.base = c16.Triangle(native)
        self.native = native
        self.buffers: list[torch.Tensor] = []
        lib = native.lib
        lib.native_stack_triangle_bf16_tap_bind.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.native_stack_triangle_bf16_tap_bind.restype = ctypes.c_int
        lib.native_stack_triangle_bf16_tap_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.native_stack_triangle_bf16_tap_run.restype = ctypes.c_int
        lib.native_stack_triangle_bf16_tap_stats.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.native_stack_triangle_bf16_tap_stats.restype = ctypes.c_int

    def bind_taps(self) -> None:
        require(not self.buffers, "Bind C17 snapshots only once")
        self.buffers = [
            torch.empty(128 * 128 * 128, dtype=torch.bfloat16, device="cuda") for _ in range(6)
        ]
        descriptor = (ctypes.c_uint64 * 12)(
            *[value for tensor in self.buffers for value in (tensor.data_ptr(), tensor.numel())]
        )
        self.native.check(
            self.native.lib.native_stack_triangle_bf16_tap_bind(descriptor, 12, 128, 1)
        )

    def tap_stats(self) -> tuple[int, ...]:
        out = (ctypes.c_uint64 * 9)()
        self.native.check(self.native.lib.native_stack_triangle_bf16_tap_stats(out, 9))
        return tuple(int(value) for value in out)

    def stats(self) -> tuple[int, ...]:
        return tuple(self.base.stats())

    def run(self, z: torch.Tensor, mask: torch.Tensor, n: int, index: int, incoming: int) -> None:
        self.base.run(z, mask, n, index, incoming)

    def stable(self) -> tuple[int, ...]:
        return tuple(self.base.stable()) + self.tap_stats()[:6]

    def tapped(
        self, z: torch.Tensor, mask: torch.Tensor, index: int, incoming: int
    ) -> dict[str, Any]:
        require(
            z.dtype == torch.bfloat16 and z.shape == (128, 128, 128) and z.is_contiguous(),
            "C17 candidate input changed",
        )
        self.native.check(
            self.native.lib.native_stack_triangle_bf16_tap_run(
                z.data_ptr(), mask.data_ptr(), 128, index, incoming, 1
            )
        )
        values = {}
        for slot, name in enumerate(BOUNDARIES[:-1]):
            cpu = self.buffers[slot].cpu()
            values[name] = (
                cpu.reshape(128, 128, 128).permute(1, 2, 0)
                if slot in (1, 2, 3)
                else cpu.reshape(128, 128, 128)
            ).contiguous()
        return {"direction": "incoming" if incoming else "outgoing", "values": values}


def run(
    args: argparse.Namespace,
    report: dict[str, Any],
    reuse: Any,
    modules: dict[str, Any],
) -> None:
    support, diagnostic, baseline = (
        modules[name] for name in ("support", "diagnostic", "baseline")
    )
    require(args.tokens == 128, "C17 first diagnostic scope is N128")
    torch.set_num_threads(4)
    library_sha = verify_build(args, report)
    require(digest(args.capture) == CROP_SHA, "Actual cropped capture changed")
    crop = torch.load(args.capture, map_location="cpu", mmap=True, weights_only=True)
    selected = argparse.Namespace(**vars(args))
    selected.depth = 48
    if args.tokens == 257:
        require(
            args.full_capture is not None and digest(args.full_capture) == FULL_SHA,
            "N257 requires the pinned full1434 capture",
        )
        selected.capture = args.full_capture
    states, capture, prefixes = support.read_inputs(selected, report)
    require(len(prefixes) == 48, "All48 distinct native blocks must be resident")
    require(
        json.loads((STUDY / "manifest.json").read_text())["tolerances"]["strict"] == LIMITS,
        "Strict parent limits changed",
    )
    report["inputs"]["tolerance_source"].update(key="tolerances.strict", limits=LIMITS)
    report["inputs"]["export"]["executed_prefixes"] = [prefixes[i] for i in BLOCKS]
    report["inputs"]["crop_capture"] = {"path": str(args.capture), "sha256": CROP_SHA}
    replay_n = args.tokens if args.tokens < 257 else 256
    snapshots = load_snapshots(replay_n, reuse, support, report)
    original0 = capture["z"][: args.tokens, : args.tokens].contiguous().clone()
    require(
        original0.dtype == torch.bfloat16 and original0.shape == (args.tokens, args.tokens, 128),
        "Invalid actual triangle input",
    )
    original47 = (
        snapshots["original_prefix47.pt"]["pair"] if args.tokens < 257 else original0.clone()
    )
    inputs = {0: original0, 47: original47}
    changed = {i: (value.float() * 0.97).to(torch.bfloat16) for i, value in inputs.items()}
    require(
        all(not torch.equal(inputs[i], changed[i]) for i in BLOCKS),
        "Changed control inputs must differ from original",
    )
    report["stage_inputs"] = {
        str(i): {
            "original": support.tensor_stats(value),
            "changed": support.tensor_stats(changed[i]),
            "changed_differs_from_original": True,
            "boundary": "captured cycle0 block0"
            if i == 0
            else (
                "saved original prefix47"
                if args.tokens < 257
                else (
                    "N257 execution test: actual block0 crop with block47 weights; "
                    "not a prefix47 claim"
                )
            ),
        }
        for i, value in inputs.items()
    }
    require(
        all(
            row[label]["finite"]
            for row in report["stage_inputs"].values()
            for label in ("original", "changed")
        ),
        "Non-finite captured input",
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
        all(v == "0.9.1" for k, v in versions.items() if k.startswith("cuequivariance")),
        "Use CuEq0.9.1",
    )
    cache = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == cache,
        "Use original C03 fused-LN cache",
    )
    defaults = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    require(
        all(os.environ.get(k, v) == v for k, v in defaults.items()),
        "Production fallback settings changed",
    )
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "Original TF32 disabled")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "effective_defaults": defaults,
        "cache": str(cache),
    }
    guard: Any = None
    try:
        guard = support.DeviceGuard()
        require(torch.cuda.device_count() == 1, "One visible Dell GPU is required")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(torch.cuda.get_device_capability() == (8, 9), "Expected Dell sm89")
        initial_reduction = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        reductions = reduction_token()
        report["precision"] = {
            "reference": "Original BF16/CuEq0.9.1, FP32 parameters, warm outer AMP",
            "candidate": "BF16 operands/storage, FP32 gated projections and LN affines",
            "torch_matmul": reductions,
            "original_bf16_reduction_flag": initial_reduction,
            "original_reduction_flags_unchanged": True,
            "candidate_disallows_reduced_precision_reduction": True,
        }
        from nucleo.model.layer_norm.layer_norm import kernel
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        for name, expected in support.SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            require(digest(path) == expected, f"Pinned original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        for name, expected in CUEQ_SOURCE_PINS.items():
            module = importlib.import_module(name)
            path = Path(inspect.getfile(module))
            require(digest(path) == expected, f"Pinned CuEq source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": expected}
        blocks = {}
        for index in BLOCKS:
            block = PairformerBlock(c_z=128, c_s=384).eval()
            block.load_state_dict(states[index], strict=True)
            require(
                all(p.dtype == torch.float32 and p.requires_grad for p in block.parameters()),
                "Keep original FP32 leaf parameters",
            )
            blocks[index] = block.cuda()
        originals = list(blocks.values())
        methods, parameters = (
            baseline.forward_token(originals),
            reuse.parameter_token(originals),
        )
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Original fused LayerNorm binary changed")
        report["fused_layernorm"] = {"path": str(ln_path), "sha256": LAYER_NORM_SHA}
        native = support.Native(args.library, args.weights, prefixes)
        stage_fn = native.lib.native_stack_run_stages
        stage_fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        stage_fn.restype = ctypes.c_int
        triangle = Triangle(native)
        initial_allocator = baseline.allocator_token()
        require(
            all(initial_allocator[k] == 0 for k in ("num_alloc_retries", "num_ooms")),
            "Initial allocator retry/OOM counters must be zero",
        )
        report["allocator_initial"] = initial_allocator
        native_frozen: Any = None
        c16_frozen: Any = None
        allocator_frozen: Any = None

        def identities() -> None:
            require(baseline.forward_token(originals) == methods, "Original methods changed")
            require(
                reuse.parameter_token(originals) == parameters,
                "Original parameters changed",
            )
            require(
                reduction_token() == reductions
                and bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
                == initial_reduction,
                "Original reduction/precision flags changed",
            )

        def barrier(label: str) -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            free = int(torch.cuda.mem_get_info()[0])
            require(free >= support.MIN_FREE, "Headroom below1GiB")
            require(
                torch.cuda.current_stream().cuda_stream == 0,
                "Legacy default stream required",
            )
            token = native.token()
            require(token[3] == 1, "Native VMM is active")
            require(
                native.lib.native_stack_short_pair(args.tokens) == 0,
                "Native short-pair fallback active",
            )
            current = baseline.allocator_token()
            require(
                all(current[k] == initial_allocator[k] for k in ("num_alloc_retries", "num_ooms")),
                "Torch allocator retry/OOM occurred",
            )
            if native_frozen is not None:
                require(
                    token == native_frozen,
                    "Native allocation/generation/release changed",
                )
                require(
                    triangle.stable() == c16_frozen,
                    "C16 retained resources/counters changed",
                )
                require(
                    current == allocator_frozen,
                    "Warmed Torch allocator device counters changed",
                )
            identities()
            report["resource_checks"].append(
                {
                    "phase": label,
                    "free_bytes": free,
                    "native": list(token),
                    "allocator": current,
                    "c16": list(triangle.stats()),
                    "c17": list(triangle.tap_stats()),
                }
            )

        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True),
        ):
            # Same-DSO native48 replay also warms every baseline stage and weight.
            replay = {
                "single": crop["s"][:replay_n].float().cuda(),
                "pair": crop["z"][:replay_n, :replay_n].contiguous().cuda(),
                "mask": torch.ones(replay_n, replay_n, device="cuda", dtype=torch.float32),
                "seq": torch.ones(replay_n, device="cuda", dtype=torch.float32),
            }
            native.run(replay, 0, 48)
            barrier("native_full48_replay")
            observed = {
                "single": replay["single"].to(torch.bfloat16).cpu(),
                "pair": replay["pair"].cpu(),
            }
            native_replay = {
                name: pair_error(support, snapshots["native_full48.pt"][name], value)
                for name, value in observed.items()
            }
            require(
                all(row["exact_equal"] for row in native_replay.values()),
                "Preserved C05 native48 replay changed",
            )
            report["native_full48_replay"] = {
                "tokens": replay_n,
                "bitwise_required": True,
                "errors": native_replay,
                "passed": True,
                "scope": "Unchanged C05 ABI only; no C16 stack composition",
            }
            del observed
            # Saved block47 stage replay on the identical original prefix47 input.
            prefix = snapshots["original_prefix47.pt"]
            report["original_stage_replay"] = []
            for stop, name in ((1, "stage1_outgoing.pt"), (2, "stage2_incoming.pt")):
                s, z = prefix["single"].cuda(), prefix["pair"].cuda()
                with support.BackendAudit() as audit:
                    s, z = diagnostic.reference(blocks[47], s, z, stop, "cuequivariance")
                backend = diagnostic.backend_receipt(audit, stop, 0)
                require(backend["passed"], "Saved original stage replay changed backend")
                errors = {
                    "single": pair_error(support, snapshots[name]["reference"]["single"], s.cpu()),
                    "pair": pair_error(support, snapshots[name]["reference"]["pair"], z.cpu()),
                }
                require(
                    all(row["exact_equal"] for row in errors.values()),
                    "Saved original stage replay changed",
                )
                del s, z
                replay["single"].copy_(prefix["single"])
                replay["pair"].copy_(prefix["pair"])
                native.check(
                    stage_fn(
                        replay["pair"].data_ptr(),
                        replay["single"].data_ptr(),
                        replay["mask"].data_ptr(),
                        replay["seq"].data_ptr(),
                        replay_n,
                        47,
                        0,
                        stop,
                        1,
                        1,
                        1,
                    )
                )
                barrier("saved_stage_replay")
                native_errors = {
                    "pair": pair_error(
                        support, snapshots[name]["native"]["pair"], replay["pair"].cpu()
                    ),
                    "single_fp32": pair_error(
                        support,
                        snapshots[name]["native_single_fp32"],
                        replay["single"].cpu(),
                    ),
                }
                require(
                    all(row["exact_equal"] for row in native_errors.values()),
                    "Saved native stage replay changed",
                )
                report["original_stage_replay"].append(
                    {
                        "tokens": replay_n,
                        "block": 47,
                        "stop": stop,
                        "original": errors,
                        "native": native_errors,
                        "backend": backend,
                        "passed": True,
                    }
                )
            del replay
            report["native_before_prepare"] = list(native.token())
            native.check(native.lib.native_stack_triangle_bf16_prepare(257, 4096, 1))
            stats = triangle.stats()
            require(
                stats[:5] == (1, 1, 257, 4096, 48)
                and stats[6:8] == (384, 18874368)
                and stats[10] == 81265664,
                "Unexpected C16 prepared inventory",
            )
            report["c16_prepared"] = list(stats)
            # Deliberately outside AMP so expected CUDA casts are explicit.
            with torch.autocast("cuda", enabled=False):
                report["operand_proof"] = operand_proof(triangle, states)
            triangle.bind_taps()
            report["c17_bound"] = list(triangle.tap_stats())
            n = args.tokens
            rows = torch.arange(n, dtype=torch.int64)
            asymmetric_cpu = ((rows[:, None] * 17 + rows[None, :] * 7) % 11 != 0).float()
            asymmetric_cpu.fill_diagonal_(1)
            require(
                not torch.equal(asymmetric_cpu, asymmetric_cpu.T)
                and bool((asymmetric_cpu == 0).any()),
                "Mask control must be asymmetric and nontrivial",
            )
            masks = {
                "ones": torch.ones(n, n, device="cuda", dtype=torch.float32),
                "asymmetric": asymmetric_cpu.cuda(),
            }
            report["mask_control"] = {
                "formula": "((17*i+7*j)%11 != 0), diagonal=1",
                "asymmetric": True,
                "zero_count": int((asymmetric_cpu == 0).sum()),
                "one_count": int((asymmetric_cpu == 1).sum()),
                "dtype": "torch.float32",
            }
            holders: dict[str, TensorHolder] = {
                arm: {"pair": torch.empty_like(original0, device="cuda")} for arm in ARMS
            }

            def reset(arm: str, value: torch.Tensor) -> None:
                holders[arm]["pair"].copy_(value)

            def operation(
                arm: str, index: int, stage: str, mask_name: str, *, tapped: bool = False
            ) -> list[dict[str, Any]]:
                z = holders[arm].pop("pair")
                records: list[dict[str, Any]] = []
                with (
                    OriginalTaps(n) if arm == "reference" and tapped else nullcontext()
                ) as observer:
                    for incoming in STAGES[stage]:
                        if arm == "reference":
                            module = (
                                blocks[index].tri_mul_in if incoming else blocks[index].tri_mul_out
                            )
                            z = module(
                                z,
                                mask=None if mask_name == "ones" else masks[mask_name],
                                inplace_safe=True,
                                _add_with_inplace=True,
                                triangle_multiplicative="cuequivariance",
                            )
                            if observer is not None:
                                record = observer.records[-1]
                        elif tapped:
                            record = triangle.tapped(z, masks[mask_name], index, incoming)
                        else:
                            triangle.run(z, masks[mask_name], n, index, incoming)
                        if tapped:
                            record["values"]["residual"] = z.detach().cpu()
                            records.append(record)
                holders[arm]["pair"] = z
                return records

            # Both arms and every stage/shape are warm inside this single AMP scope.
            for _ in range(2):
                for index in BLOCKS:
                    for mask_name in masks:
                        for stage in STAGES:
                            for arm in ARMS:
                                for tapped in (False, True):
                                    reset(arm, inputs[index])
                                    operation(arm, index, stage, mask_name, tapped=tapped)
            barrier("all_stage_warmup")
            native_frozen = native.token()
            c16_frozen = triangle.stable()
            allocator_frozen = baseline.allocator_token()
            require(
                triangle.stats()[12] == 4,
                "All block/direction shape triples must be warmed",
            )
            report["native_frozen"] = list(native_frozen)
            report["c16_frozen"] = list(triangle.stats())
            report["allocator_frozen"] = allocator_frozen
            valid_end = True
            for index in BLOCKS:
                for mask_name in masks:
                    for stage, directions in STAGES.items():
                        retained: dict[str, torch.Tensor] = {}
                        case: dict[str, Any] = {
                            "block": index,
                            "stage": stage,
                            "mask": mask_name,
                            "panels": [],
                        }
                        for panel, cpu_input in (
                            ("original", inputs[index]),
                            ("changed", changed[index]),
                            ("original_reset", inputs[index]),
                        ):
                            outputs: dict[str, torch.Tensor] = {}
                            snapshots_by_arm: dict[str, list[dict[str, Any]]] = {}
                            controls: dict[str, Any] = {}
                            for arm in ARMS:
                                observed_modes = {}
                                for tapped in (False, True):
                                    reset(arm, cpu_input)
                                    barrier("diagnostic_reset")
                                    before = triangle.stats()[11]
                                    before_taps = triangle.tap_stats()[6]
                                    if arm == "reference":
                                        with support.BackendAudit() as audit:
                                            captured_records = operation(
                                                arm, index, stage, mask_name, tapped=tapped
                                            )
                                        backend = diagnostic.backend_receipt(
                                            audit, len(directions), 0
                                        )
                                        require(backend["passed"], "C17 original backend changed")
                                    else:
                                        captured_records = operation(
                                            arm, index, stage, mask_name, tapped=tapped
                                        )
                                        backend = {}
                                    output = holders[arm]["pair"].cpu()
                                    barrier("diagnostic_output")
                                    require(
                                        triangle.stats()[11] - before
                                        == (len(directions) if arm == "candidate" else 0),
                                        "C17 changed native dispatch count",
                                    )
                                    require(
                                        triangle.tap_stats()[6] - before_taps
                                        == (
                                            len(directions) if arm == "candidate" and tapped else 0
                                        ),
                                        "C17 changed tap dispatch count",
                                    )
                                    observed_modes[tapped] = output
                                    if tapped:
                                        require(
                                            len(captured_records) == len(directions),
                                            "C17 missed a triangle's snapshots",
                                        )
                                        snapshots_by_arm[arm] = captured_records
                                    controls[
                                        arm + ("_tapped_backend" if tapped else "_untapped_backend")
                                    ] = backend
                                equal = bitwise(observed_modes[False], observed_modes[True])
                                controls[arm + "_observation_bitwise_equal"] = equal
                                require(equal, "C17 observation changed an end output")
                                outputs[arm] = observed_modes[False]
                                if panel == "original":
                                    retained[arm] = outputs[arm]
                                elif panel == "changed":
                                    require(
                                        not bitwise(retained[arm], outputs[arm]),
                                        "C17 changed input was stale",
                                    )
                                    controls[arm + "_changed_differs"] = True
                                else:
                                    require(
                                        bitwise(retained[arm], outputs[arm]),
                                        "C17 original reset changed output",
                                    )
                                    controls[arm + "_reset_bitwise_equal"] = True
                            boundaries: list[dict[str, Any]] = []
                            for position, incoming in enumerate(directions):
                                expected_record = snapshots_by_arm["reference"][position]
                                observed_record = snapshots_by_arm["candidate"][position]
                                direction = "incoming" if incoming else "outgoing"
                                require(
                                    expected_record["direction"]
                                    == observed_record["direction"]
                                    == direction,
                                    "C17 direction routing changed",
                                )
                                for name in BOUNDARIES:
                                    expected = expected_record["values"][name]
                                    observed_value = observed_record["values"][name]
                                    boundaries.append(
                                        {
                                            "direction": direction,
                                            "boundary": name,
                                            "statistics": boundary_stats(
                                                support, expected, observed_value
                                            ),
                                        }
                                    )
                            final = boundary_stats(
                                support, outputs["reference"], outputs["candidate"]
                            )
                            valid_end = valid_end and final["passed"]

                            def first_where(key: str) -> dict[str, str] | None:
                                for row in boundaries:
                                    if not row["statistics"][key]:
                                        return {
                                            "direction": row["direction"],
                                            "boundary": row["boundary"],
                                        }
                                return None

                            case["panels"].append(
                                {
                                    "panel": panel,
                                    "observation_controls": controls,
                                    "boundaries": boundaries,
                                    "first_nonbitwise": first_where("bitwise_equal"),
                                    "first_strict_failure": first_where("passed"),
                                    "end_candidate_vs_reference": final,
                                }
                            )
                            del snapshots_by_arm, outputs, observed_modes, captured_records
                        report["correctness"].append(case)
                        c16.save(
                            args.output / "progress.json",
                            {
                                "completed_cases": len(report["correctness"]),
                                "expected_cases": 12,
                                "status": "running",
                            },
                        )
            barrier("diagnostics_complete")
            require(
                digest(args.library) == library_sha and digest(ln_path) == LAYER_NORM_SHA,
                "A loaded binary changed",
            )
            identities()
            report["candidate_equivalent"] = bool(valid_end)
            report["equivalent"] = bool(valid_end)
            report["diagnostic_controls_passed"] = True
            report["native_end"] = list(native.token())
            report["c16_end"] = list(triangle.stats())
            report["c17_end"] = list(triangle.tap_stats())
            report["raw_tensor_archives"] = []
            report["snapshot_gpu_bytes"] = sum(
                t.numel() * t.element_size() for t in triangle.buffers
            )
            report["status"] = "completed"
    finally:
        if guard is not None:
            guard.close()
            report["gpu_guard"] = guard.receipt()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "build-receipt", "states", "weights", "capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--build-sha256", required=True)
    parser.add_argument("--tokens", type=int, choices=(128,), default=128)
    args = parser.parse_args()
    for name in ("library", "build_receipt", "states", "weights", "capture", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c17_triangle_arithmetic_diagnostic_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "observer_sha256": digest(ROOT / "observers.py"),
        "tokens": 128,
        "loaded_native_depth": 48,
        "original_blocks": list(BLOCKS),
        "candidate_flags": 0,
        "limits": LIMITS,
        "raw_bitwise_required_for_observation_controls": True,
        "candidate_full48_composition": False,
        "correctness": [],
        "resource_checks": [],
        "timings": [],
        "trace": {
            "executed": False,
            "reason": (
                "Observation-only diagnostic deliberately copies boundaries to CPU; "
                "no resident speed claim"
            ),
        },
    }
    code = 1
    try:
        reuse, modules = c16.load_modules(report)
        run(args, report, reuse, modules)
        code = 0 if report["status"] == "completed" and report["diagnostic_controls_passed"] else 2
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        c16.save(args.output / "result.json", report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
