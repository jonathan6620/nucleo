#!/usr/bin/env python3
"""C16 isolated BF16 triangles: original CuEq, preserved C05 replay and residency."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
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
REUSE_SHA = "5d6493d0004bb878367b225dca352c46274a873793ed336aa137ebb9da16fc28"
CROP_SHA = "355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf"
FULL_SHA = "f22f07e7b879679f2bf7d4ff8661854fbca139ea91231dcb34f61cde2f5d8b47"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
SOURCE_PINS = {
    "bf16_triangle.cuh": "6e703105e3f83fd1da8dc24b7bc1d8bb47520bc09628cfeb5c02b799912a3bed",
    "triangle_api.cuh": "b6154b707cd3c856a60ac242d180719d8007442cca758764c50efc0fe0061c9c",
    "build.py": "857544f71c623eb07767b0e41130ef7004e0d069ba9b0ea38bc976a9c2d0552f",
}
CUEQ_SOURCE_PINS = {
    "cuequivariance_ops_torch.triangle_multiplicative_update": (
        "3ab67c528533852a3026f8b3110c1d8960642e5760aaf363e500d2be94e04def"
    ),
    "cuequivariance_ops_torch.gated_gemm_torch": (
        "cb7180436602ac2278b3a8fc03bf1e3136cd17ef34885e097ce375717d93e87e"
    ),
    "cuequivariance_ops.triton.gated_gemm_triton": (
        "da45be27cbae839c3b9ea85198ddbfa077af7b007d6b5aee56f6c399615c63f3"
    ),
    "cuequivariance_ops_torch.fused_layer_norm_torch": (
        "503555253e3d5a2237f16d8041b3f1ffb52e8fe5213c492320d712274a0d96cc"
    ),
    "cuequivariance_ops.triton.fused_layer_norm_triton": (
        "0177348734ebf2aafef3b1242ed798c51d04a9479ffa42c155b518f6ebb6a61f"
    ),
}
DESIGN_SHA = "8dce6e4aa320fa3e990460c5e6135957adc9227b4bc8f60b488f3c78a2c2ca30"
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
BLOCKS = (0, 47)
ARMS = ("reference", "candidate")
STAGES = {"outgoing": (0,), "incoming": (1,), "pair": (0, 1)}
STABLE_C16 = tuple(i for i in range(16) if i != 11)
TensorHolder = dict[str, torch.Tensor]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path) -> Any:
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def load_modules(report: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    path = STUDY / "cycles/c12/compare_hybrid.py"
    require(digest(path) == REUSE_SHA, "Frozen C12 support changed")
    reuse = load_module("_c16_reuse", path)
    modules = reuse.load_modules(report)
    report["sources"]["c12_harness"] = {"path": str(path), "sha256": REUSE_SHA}
    return reuse, modules


def verify_build(args: argparse.Namespace, report: dict[str, Any]) -> str:
    require(
        len(args.build_sha256) == 64,
        "Supply the independently pinned build receipt SHA256",
    )
    require(
        digest(args.build_receipt) == args.build_sha256,
        "C16 build receipt pin mismatch",
    )
    receipt = json.loads(args.build_receipt.read_text())
    require(receipt["exit_code"] == 0, "C16 build did not complete")
    require(receipt["candidate"] == SOURCE_PINS, "Wrong C16 candidate sources")
    root = STUDY / "cycles/c16"
    for name, expected in SOURCE_PINS.items():
        require(digest(root / name) == expected, f"Frozen C16 source changed: {name}")
        require(receipt["inputs"][name] == expected, f"Archived C16 source mismatch: {name}")
    require(digest(root / "DESIGN.md") == DESIGN_SHA, "Frozen C16 design changed")
    build = load_module("_c16_build", root / "build.py")
    baseline = receipt["baseline"]
    checks = {
        "stack_stage_sha256": build.STAGE_SHA256,
        "precision_api_sha256": build.PRECISION_SHA256,
        "c05_build_sha256": build.C05_BUILD_SHA256,
        "mapper_sha256": build.MAPPER_SHA256,
        "design_sha256": DESIGN_SHA,
        "source_tree_sha256": build.SOURCE_TREE_SHA256,
        "cpp_headers_sha256": build.CPP_HEADERS_SHA256,
    }
    require(
        all(baseline[k] == v for k, v in checks.items()),
        "Original build provenance changed",
    )
    require(len(baseline["native_source_files"]) == 30, "Wrong native source count")
    require(len(baseline["cpp_headers"]) == 87, "Wrong cpp header count")
    require(
        build.tree_digest(baseline["native_source_files"]) == build.SOURCE_TREE_SHA256,
        "Native tree receipt digest mismatch",
    )
    require(
        build.tree_digest(baseline["cpp_headers"]) == build.CPP_HEADERS_SHA256,
        "Cpp header receipt digest mismatch",
    )
    stage = (STUDY / "cycles/c01/stack_stage.cu").read_bytes()
    precision = (STUDY / "cycles/c05/precision_api.cuh").read_bytes()
    require(hashlib.sha256(stage).hexdigest() == build.STAGE_SHA256, "C01 prefix changed")
    require(
        hashlib.sha256(precision).hexdigest() == build.PRECISION_SHA256,
        "C05 prefix changed",
    )
    prefix = stage + b"\n" + precision
    source = prefix + b'\n#include "triangle_api.cuh"\n'
    require(
        receipt["preserved_prefix_bytes"] == len(prefix),
        "Preserved prefix length mismatch",
    )
    require(
        receipt["preserved_prefix_sha256"] == hashlib.sha256(prefix).hexdigest(),
        "Preserved baseline prefix mismatch",
    )
    require(
        receipt["inputs"]["stack_bf16_triangle.cu"] == hashlib.sha256(source).hexdigest(),
        "Generated translation unit mismatch",
    )
    command = receipt["command"]
    require(
        all(
            flag in command for flag in ("-O1", "-std=c++17", "-gencode=arch=compute_89,code=sm_89")
        ),
        "Unexpected C16 compiler settings",
    )
    require("--use_fast_math" not in command, "Fast math is excluded")
    sha = digest(args.library)
    require(
        sha == receipt["binary_sha256"] and args.library.stat().st_size == receipt["binary_bytes"],
        "Candidate DSO differs from the successful pinned build",
    )
    report["build"] = {
        "path": str(args.build_receipt),
        "sha256": args.build_sha256,
        "binary_sha256": sha,
        "baseline": checks,
        "candidate": SOURCE_PINS,
        "preserved_prefix_sha256": receipt["preserved_prefix_sha256"],
    }
    return sha


def load_snapshots(n: int, reuse: Any, support: Any, report: dict[str, Any]) -> dict[str, Any]:
    root = STUDY / "cycles/c05/export_attempt01" / f"n{n}_diagnostic"
    path = root / "result.json"
    require(
        digest(path) == reuse.SNAPSHOT_PINS[n]["result.json"],
        "Saved C05 result changed",
    )
    prior = json.loads(path.read_text())
    require(
        prior["status"] == "complete" and prior["tokens"] == n and prior["depth"] == 48,
        "Wrong saved C05 diagnostic",
    )
    require(
        prior["inputs"]["states"]["sha256"] == support.STATES_SHA
        and prior["inputs"]["capture"]["sha256"] == CROP_SHA
        and prior["inputs"]["library"]["sha256"] == reuse.LIBRARY_SHA,
        "C05 replay provenance mismatch",
    )
    report["saved_c05"] = {
        "tokens": n,
        "result": {"path": str(path), "sha256": digest(path)},
        "snapshots": {},
    }
    loaded = {}
    for name in (
        "original_prefix47.pt",
        "stage1_outgoing.pt",
        "stage2_incoming.pt",
        "native_full48.pt",
    ):
        path = root / name
        pin = prior["snapshots"][name]
        require(
            path.stat().st_size == pin["bytes"] and digest(path) == pin["sha256"],
            f"Saved C05 tensor changed: {name}",
        )
        loaded[name] = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        report["saved_c05"]["snapshots"][name] = {"path": str(path), **pin}
    return loaded


def pair_error(support: Any, expected: torch.Tensor, observed: torch.Tensor) -> dict[str, Any]:
    row: dict[str, Any] = support.errors(expected, observed)
    row["passed"] = bool(
        row["finite"]
        and row["relative_rms"] <= LIMITS["relative_rms"]
        and row["scaled_max"] <= LIMITS["scaled_max"]
    )
    row["exact_equal"] = torch.equal(expected.cpu(), observed.cpu())
    return row


def reduction_token() -> dict[str, bool]:
    matmul = torch.backends.cuda.matmul
    names = (
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_reduced_precision_reduction",
        "allow_tf32",
        "allow_bf16_reduced_precision_reduction",
    )
    result = {name: bool(getattr(matmul, name)) for name in names}
    if hasattr(matmul, "allow_bf16_reduced_precision_reduction"):
        result["allow_bf16_reduced_precision_reduction"] = bool(
            matmul.allow_bf16_reduced_precision_reduction
        )
    return result


class Triangle:
    def __init__(self, native: Any) -> None:
        self.native = native
        lib = native.lib
        signatures = {
            "native_stack_triangle_bf16_prepare": (
                [ctypes.c_int, ctypes.c_int, ctypes.c_void_p],
                ctypes.c_int,
            ),
            "native_stack_triangle_bf16_run": (
                [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 3 + [ctypes.c_void_p],
                ctypes.c_int,
            ),
            "native_stack_triangle_bf16_stats": (
                [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t],
                ctypes.c_int,
            ),
            "native_stack_triangle_bf16_operands": (
                [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.c_size_t,
                ],
                ctypes.c_int,
            ),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = arguments, result

    def stats(self) -> tuple[int, ...]:
        out = (ctypes.c_uint64 * 16)()
        self.native.check(self.native.lib.native_stack_triangle_bf16_stats(out, 16))
        return tuple(int(v) for v in out)

    def stable(self) -> tuple[int, ...]:
        stats = self.stats()
        return tuple(stats[i] for i in STABLE_C16)

    def run(self, z: torch.Tensor, mask: torch.Tensor, n: int, block: int, incoming: int) -> None:
        require(
            z.dtype == torch.bfloat16 and z.is_contiguous() and z.shape == (n, n, 128),
            "Candidate pair storage changed",
        )
        self.native.check(
            self.native.lib.native_stack_triangle_bf16_run(
                z.data_ptr(), mask.data_ptr(), n, block, incoming, 1
            )
        )


def operand_proof(triangle: Triangle, states: Any) -> dict[str, Any]:
    # CUDA runtime is already loaded by Torch. This exposes copy only, not a
    # second model DSO or foreign allocation. All copy destinations are owned by Torch.
    cudart = ctypes.CDLL("libcudart.so.12")
    copy = cudart.cudaMemcpyAsync
    copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    copy.restype = ctypes.c_int
    records = []
    for block, state in enumerate(states):
        for incoming, prefix in enumerate(("tri_mul_out", "tri_mul_in")):
            out = (ctypes.c_uint64 * 32)()
            triangle.native.check(
                triangle.native.lib.native_stack_triangle_bf16_operands(block, incoming, out, 32)
            )
            proof = []
            for index in range(8):
                ptr, rows, cols, dtype_code = (int(out[4 * index + j]) for j in range(4))
                expected_shape = (128, 256 if index < 2 else 128) if index < 4 else (1, 128)
                require(
                    ptr != 0
                    and (rows, cols) == expected_shape
                    and dtype_code == (1 if index < 4 else 2),
                    "Invalid candidate operand descriptor",
                )
                dtype = torch.bfloat16 if index < 4 else torch.float32
                observed = torch.empty((rows, cols), device="cuda", dtype=dtype)
                require(
                    copy(
                        observed.data_ptr(),
                        ptr,
                        observed.numel() * observed.element_size(),
                        3,
                        1,
                    )
                    == 0,
                    "Operand device copy failed",
                )
                if index < 2:
                    suffix = "p" if index == 0 else "g"
                    a = state[f"{prefix}.linear_a_{suffix}.weight"].cuda().to(torch.bfloat16)
                    b = state[f"{prefix}.linear_b_{suffix}.weight"].cuda().to(torch.bfloat16)
                    if incoming:
                        a, b = b, a
                    expected = torch.stack((a, b), dim=1).reshape(256, 128).T.contiguous()
                    del a, b
                elif index < 4:
                    name = "linear_z" if index == 2 else "linear_g"
                    expected = (
                        state[f"{prefix}.{name}.weight"].cuda().to(torch.bfloat16).T.contiguous()
                    )
                else:
                    layer = "layer_norm_in" if index < 6 else "layer_norm_out"
                    leaf = "weight" if index % 2 == 0 else "bias"
                    expected = state[f"{prefix}.{layer}.{leaf}"].cuda().view(1, 128)
                equal = torch.equal(observed, expected)
                proof.append(
                    {
                        "record": index,
                        "address": ptr,
                        "shape": [rows, cols],
                        "dtype": str(dtype),
                        "exact_equal": equal,
                    }
                )
                del expected, observed
                require(equal, f"Operand mismatch block{block}/{prefix}/{index}")
            records.append({"block": block, "incoming": incoming, "records": proof})
    torch.cuda.synchronize()
    return {
        "passed": True,
        "matrix_count": 384,
        "affine_count": 384,
        "source": (
            "Original FP32 checkpoint tensors copied to CUDA, then "
            "exact CUDA BF16 casts; affines FP32"
        ),
        "records": records,
    }


def run(
    args: argparse.Namespace,
    report: dict[str, Any],
    reuse: Any,
    modules: dict[str, Any],
) -> None:
    support, diagnostic, baseline = (
        modules[name] for name in ("support", "diagnostic", "baseline")
    )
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

            def operation(arm: str, index: int, stage: str, mask_name: str) -> None:
                # Pop removes the persistent old-input reference. CuEq returns a
                # new residual tensor; replace the holder with that actual result.
                z = holders[arm].pop("pair")
                for incoming in STAGES[stage]:
                    if arm == "reference":
                        module = blocks[index].tri_mul_in if incoming else blocks[index].tri_mul_out
                        z = module(
                            z,
                            mask=None if mask_name == "ones" else masks[mask_name],
                            inplace_safe=True,
                            _add_with_inplace=True,
                            triangle_multiplicative="cuequivariance",
                        )
                    else:
                        triangle.run(z, masks[mask_name], n, index, incoming)
                holders[arm]["pair"] = z

            # Both arms and every stage/shape are warm inside this single AMP scope.
            for _ in range(2):
                for index in BLOCKS:
                    for mask_name in masks:
                        for stage in STAGES:
                            for arm in ARMS:
                                reset(arm, inputs[index])
                                operation(arm, index, stage, mask_name)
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
            valid = True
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
                            outputs = {}
                            backend = {}
                            for arm in ARMS:
                                reset(arm, cpu_input)
                                barrier("control_reset")
                                before = triangle.stats()[11]
                                if arm == "reference":
                                    with support.BackendAudit() as audit:
                                        operation(arm, index, stage, mask_name)
                                    backend = diagnostic.backend_receipt(audit, len(directions), 0)
                                    require(
                                        backend["passed"],
                                        "Original triangle backend/fallback mismatch",
                                    )
                                else:
                                    operation(arm, index, stage, mask_name)
                                barrier("control_output")
                                require(
                                    triangle.stats()[11] - before
                                    == (len(directions) if arm == "candidate" else 0),
                                    "Candidate enqueue route mismatch",
                                )
                                outputs[arm] = holders[arm]["pair"].detach().cpu()
                            error = pair_error(support, outputs["reference"], outputs["candidate"])
                            row = {
                                "panel": panel,
                                "candidate_vs_reference": error,
                                "backend": backend,
                            }
                            valid = valid and error["passed"]
                            if panel == "original":
                                retained = outputs
                            elif panel == "changed":
                                changes = {
                                    arm: {
                                        "differs_from_original": not torch.equal(
                                            retained[arm], outputs[arm]
                                        )
                                    }
                                    for arm in ARMS
                                }
                                row["changed_control"] = changes
                                valid = valid and all(
                                    r["differs_from_original"] for r in changes.values()
                                )
                            elif panel == "original_reset":
                                repeats = {
                                    arm: pair_error(support, retained[arm], outputs[arm])
                                    for arm in ARMS
                                }
                                row["repeat_control"] = repeats
                                valid = valid and all(r["exact_equal"] for r in repeats.values())
                            case["panels"].append(row)
                        report["correctness"].append(case)
                        del outputs, retained
                        save(args.output / "result.json", report)
            report["numerical_gate_passed"] = bool(valid)
            report["equivalent"] = bool(valid)
            if not valid:
                report["status"] = "numerical_failure"
                report["timing_skipped"] = (
                    "At least one strict stage/repeat gate failed; limits unchanged"
                )
                return
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
            end.record()
            end.synchronize()
            barrier("timing_event_warmup")
            for index in BLOCKS:
                for stage in STAGES:
                    for pair in range(6):
                        order = ARMS if pair % 2 == 0 else tuple(reversed(ARMS))
                        for arm in order:
                            reset(arm, inputs[index])
                            barrier("timing_reset")
                            allocated = torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            started = time.perf_counter()
                            begin.record()
                            operation(arm, index, stage, "ones")
                            end.record()
                            end.synchronize()
                            wall = (time.perf_counter() - started) * 1000
                            report["timings"].append(
                                {
                                    "block": index,
                                    "stage": stage,
                                    "pair": pair,
                                    "order": list(order),
                                    "arm": arm,
                                    "gpu_ms": begin.elapsed_time(end),
                                    "wall_ms": wall,
                                    "allocated_before_bytes": allocated,
                                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                                }
                            )
                            barrier("timing_output")
            report["summary"] = {}
            for index in BLOCKS:
                for stage in STAGES:
                    rows_t = [
                        r for r in report["timings"] if r["block"] == index and r["stage"] == stage
                    ]
                    report["summary"][f"block{index}_{stage}"] = {
                        **{
                            arm: {
                                key + "_median": statistics.median(
                                    r[key] for r in rows_t if r["arm"] == arm
                                )
                                for key in ("gpu_ms", "wall_ms")
                            }
                            for arm in ARMS
                        },
                        "paired_gpu_speedup_median": statistics.median(
                            next(
                                r["gpu_ms"]
                                for r in rows_t
                                if r["pair"] == i and r["arm"] == "reference"
                            )
                            / next(
                                r["gpu_ms"]
                                for r in rows_t
                                if r["pair"] == i and r["arm"] == "candidate"
                            )
                            for i in range(6)
                        ),
                    }
            from torch.profiler import ProfilerActivity, profile, record_function

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
            ) as profiler:
                for arm in ARMS:
                    reset(arm, inputs[47])
                    barrier("trace_reset")
                    with record_function("cycle_measured_" + arm):
                        operation(arm, 47, "pair", "ones")
                        torch.cuda.synchronize()
                    barrier("trace_output")
            path = args.output / "trace.json"
            profiler.export_chrome_trace(str(path))
            report["trace"] = {
                "path": str(path),
                "sha256": digest(path),
                "separate_from_timing": True,
                "scope": "One block47 cumulative triangle pair per arm",
                "audit": baseline.trace_audit(path),
            }
            require(
                report["trace"]["audit"]["passed"],
                "Separate trace residency audit failed",
            )
            require(
                digest(args.library) == library_sha and digest(ln_path) == LAYER_NORM_SHA,
                "A loaded binary changed",
            )
            identities()
            report["native_end"] = list(native.token())
            report["c16_end"] = list(triangle.stats())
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
    parser.add_argument("--full-capture", type=Path)
    parser.add_argument("--tokens", type=int, choices=(128, 256, 257), required=True)
    args = parser.parse_args()
    for name in (
        "library",
        "build_receipt",
        "states",
        "weights",
        "capture",
        "output",
        "full_capture",
    ):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c16_isolated_triangles_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__).resolve()),
        "tokens": args.tokens,
        "loaded_native_depth": 48,
        "original_blocks": list(BLOCKS),
        "candidate_flags": 0,
        "limits": LIMITS,
        "bitwise_reported": True,
        "timing_pairs_per_case": 6,
        "candidate_full48_composition": False,
        "correctness": [],
        "resource_checks": [],
        "timings": [],
    }
    code = 1
    try:
        reuse, modules = load_modules(report)
        run(args, report, reuse, modules)
        code = 0 if report["status"] == "completed" else 2
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save(args.output / "result.json", report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
