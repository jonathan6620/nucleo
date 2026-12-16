#!/usr/bin/env python3
"""Untimed localization of the final genuine production Pairformer block."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

STUDY = Path(__file__).resolve().parents[2]
SUPPORT_SHA = "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916"
REFERENCE_FUNCTION_SHA = "7a57faeac4be315800f4024be2d0760baecaaebb78bc51c63bc547228e712a3f"
PARENT_STAGES_SHA = "b5e5523f0c52b71024499a0cd824b73daed520d42b8b8bb520bfaec2ea01186f"
LAYER_NORM_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
STAGES = ("outgoing", "incoming", "attention1", "attention2", "pair_transition", "single_track")
NAMES = ("single", "pair")
Values = dict[str, torch.Tensor]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_support() -> Any:
    path = STUDY / "cycles/c03/production_probe.py"
    require(digest(path) == SUPPORT_SHA, "Pinned C03 production support changed")
    spec = importlib.util.spec_from_file_location("_c05_production_support", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


# Exact reference function from pinned parent stages.py. Keep its text unchanged.
def reference(block: Any, s: Any, z: Any, stop: int, implementation: str) -> tuple[Any, Any]:
    z = block.tri_mul_out(
        z,
        mask=None,
        inplace_safe=True,
        _add_with_inplace=True,
        triangle_multiplicative=implementation,
    )
    if stop == 1:
        return s, z
    z = block.tri_mul_in(
        z,
        mask=None,
        inplace_safe=True,
        _add_with_inplace=True,
        triangle_multiplicative=implementation,
    )
    if stop == 2:
        return s, z
    z += block.tri_att_start(
        z,
        mask=None,
        triangle_attention=implementation,
        inplace_safe=True,
        chunk_size=256,
    )
    if stop == 3:
        return s, z
    z = z.transpose(-2, -3).contiguous()
    z += block.tri_att_end(
        z,
        mask=None,
        triangle_attention=implementation,
        inplace_safe=True,
        chunk_size=256,
    )
    z = z.transpose(-2, -3).contiguous()
    if stop == 4:
        return s, z
    z += block.pair_transition(z)
    if stop == 5:
        return s, z
    s += block.attention_pair_bias(a=s, s=None, z=z)
    s += block.single_transition(s)
    return s, z


def detailed_errors(support: Any, expected: Values, observed: Values) -> dict[str, Any]:
    result = support.compare(expected, observed)
    for name in NAMES:
        row = result[name]
        row["reference_stats"] = support.tensor_stats(expected[name])
        row["observed_stats"] = support.tensor_stats(observed[name])
        if row["finite"]:
            row["absolute_rms"] = row["relative_rms"] * max(row["reference_stats"]["rms"], 1e-12)
    return dict(result)


def backend_receipt(audit: Any, multiplication: int, attention: int) -> dict[str, Any]:
    counts = dict(audit.counts)
    passed = (
        counts.get("triangle_multiplicative_update", 0) == multiplication
        and counts.get("triangle_attention", 0) == attention
        and not any(value for name, value in counts.items() if name.startswith("fallback:"))
    )
    return {
        "calls": counts,
        "passed": passed,
        "expected_multiplication": multiplication,
        "expected_attention": attention,
    }


def run(args: argparse.Namespace, report: dict[str, Any], support: Any) -> None:
    torch.set_num_threads(4)
    args.depth = 48
    states, capture, prefixes = support.read_inputs(args, report)
    require(len(prefixes) == 48, "C05 needs all 48 genuine native weight prefixes")
    require(
        hashlib.sha256(inspect.getsource(reference).strip().encode()).hexdigest()
        == REFERENCE_FUNCTION_SHA,
        "Exact parent stage function changed",
    )
    expected_cache = STUDY / "cycles/c03/layernorm_cache"
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve() == expected_cache,
        "Use the isolated C03 LayerNorm cache",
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
        "Use the frozen C03 environment",
    )
    require(
        all(
            version == "0.9.1"
            for name, version in versions.items()
            if name.startswith("cuequivariance")
        ),
        "CuEq must be 0.9.1",
    )
    effective = {
        "CUEQ_TRIATTN_FALLBACK_THRESHOLD": "100",
        "CUEQ_TRIMUL_FALLBACK_THRESHOLD": "100",
        "NUCLEO_FORCE_TORCH_TRIMUL_N": "4096",
    }
    for name, default in effective.items():
        require(os.environ.get(name, default) == default, f"Changed production setting: {name}")
    require(os.environ.get("NVIDIA_TF32_OVERRIDE") != "0", "TF32 is disabled by environment")
    report["environment"] = {
        "python": sys.executable,
        "versions": versions,
        "effective_defaults": effective,
        "cache": str(expected_cache),
    }
    if args.prior_result:
        prior = json.loads(args.prior_result.read_text())
        require(
            prior["tokens"] == args.tokens and prior["depth"] == 48,
            "Prior result must match this token count and 48-block depth",
        )
        require(
            prior["inputs"]["states"]["sha256"] == support.STATES_SHA,
            "Prior result uses different original states",
        )
        report["retained_prior_result"] = {
            "path": str(args.prior_result),
            "sha256": digest(args.prior_result),
            "status": prior["status"],
            "whole_stack_gate": prior.get("whole_stack_gate"),
            "last_blocks": [case["blocks"][-2:] for case in prior.get("diagnostics", [])],
        }
    original = {
        "single": capture["s"][: args.tokens].contiguous().clone(),
        "pair": capture["z"][: args.tokens, : args.tokens].contiguous().clone(),
    }
    guard: Any = None
    try:
        guard = support.DeviceGuard()
        require(torch.cuda.device_count() == 1, "One visible Dell GPU is required")
        torch.cuda.set_device(0)
        torch.cuda.set_stream(torch.cuda.default_stream())
        require(torch.cuda.current_stream().cuda_stream == 0, "Legacy default stream is required")
        require(torch.cuda.get_device_capability(0) == (8, 9), "Expected the audited sm89 Dell")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from nucleo.model.layer_norm.layer_norm import FusedLayerNorm, kernel
        from nucleo.model.modules.pairformer import PairformerBlock

        report["reference_sources"] = {}
        for name, expected in support.SOURCE_PINS.items():
            path = Path(inspect.getfile(sys.modules[name]))
            actual = digest(path)
            require(actual == expected, f"Original source changed: {name}")
            report["reference_sources"][name] = {"path": str(path), "sha256": actual}
        blocks = [PairformerBlock(c_z=128, c_s=384).eval() for _ in range(48)]
        for index, block in enumerate(blocks):
            block.load_state_dict(states[index], strict=True)
            require(
                isinstance(block.pair_transition.layernorm1, FusedLayerNorm),
                "Original fused LayerNorm is required",
            )
            block.cuda()
        ln_path = Path(kernel().__file__)
        require(digest(ln_path) == LAYER_NORM_SHA, "Isolated original fused LayerNorm hash changed")
        report["fused_layernorm"] = {"path": str(ln_path), "sha256": LAYER_NORM_SHA}
        report["resident_original_blocks"] = 48
        native = support.Native(args.library, args.weights, prefixes)
        stage_fn = native.lib.native_stack_run_stages
        stage_fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        stage_fn.restype = ctypes.c_int
        buffers = {
            "single": torch.empty(args.tokens, 384, device="cuda", dtype=torch.float32),
            "pair": torch.empty_like(original["pair"], device="cuda"),
            "mask": torch.ones(args.tokens, args.tokens, device="cuda", dtype=torch.float32),
            "seq": torch.ones(args.tokens, device="cuda", dtype=torch.float32),
        }
        reference_buffers = {
            name: torch.empty_like(value, device="cuda") for name, value in original.items()
        }
        final_single = torch.empty_like(reference_buffers["single"])
        baseline: tuple[int, ...] | None = None

        def barrier(*, native_dispatched: bool = True) -> None:
            torch.cuda.synchronize()
            guard.sample()
            guard.check()
            require(torch.cuda.mem_get_info()[0] >= support.MIN_FREE, "Headroom below 1 GiB")
            require(native.token()[3] == 1, "Native VMM must remain inactive")
            if native_dispatched:
                require(
                    native.lib.native_stack_short_pair(args.tokens) == 0,
                    "Native memory fallback is active",
                )
            if baseline is not None:
                require(
                    native.token() == baseline, "Native resource counters changed after full warmup"
                )

        def reset(destination: Values, inputs: Values) -> None:
            for name in NAMES:
                destination[name].copy_(inputs[name])

        def native_values() -> Values:
            final_single.copy_(buffers["single"])
            return {"single": final_single, "pair": buffers["pair"]}

        def forward(index: int, values: Values) -> Values:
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
                "Reference activations must remain BF16",
            )
            return {"single": single, "pair": pair}

        def snapshot(name: str, payload: Any) -> None:
            path = args.output / name
            with path.open("xb") as handle:
                torch.save(payload, handle)
            report["snapshots"][name] = {"sha256": digest(path), "bytes": path.stat().st_size}
            support.save(args.output / "result.json", report)

        def compare(label: str, expected: Values, observed: Values) -> dict[str, Any]:
            result = detailed_errors(support, expected, observed)
            report["comparisons"][label] = result
            support.save(args.output / "result.json", report)
            require(all(result[name]["finite"] for name in NAMES), f"Non-finite {label}")
            return result

        barrier(native_dispatched=False)
        with torch.inference_mode():
            reset(reference_buffers, original)
            values = reference_buffers
            report["original_prefix_backend"] = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for index in range(47):
                    with support.BackendAudit() as audit:
                        values = forward(index, values)
                    backend = backend_receipt(audit, 2, 2)
                    report["original_prefix_backend"].append({"block": index, **backend})
                    require(backend["passed"], f"CuEq backend/fallback mismatch in block {index}")
                    barrier(native_dispatched=False)
                gold47 = support.cpu_copy(values)
                snapshot("original_prefix47.pt", gold47)
                with support.BackendAudit() as audit:
                    gold_values = forward(47, values)
                report["original_final_backend"] = backend_receipt(audit, 2, 2)
                require(report["original_final_backend"]["passed"], "Final original CuEq fallback")
            barrier(native_dispatched=False)
            gold48 = support.cpu_copy(gold_values)
            snapshot("original_full48.pt", gold48)
            # This full native evaluation also warms every genuine block and stage once.
            reset(buffers, original)
            native.run(buffers, 0, 48)
            barrier()
            native48 = support.cpu_copy(native_values())
            snapshot("native_full48.pt", native48)
            compare("native_full48_vs_original", gold48, native48)
            baseline = native.token()
            report["native_resource_baseline"] = list(baseline)
            reset(buffers, original)
            native.run(buffers, 0, 47)
            barrier()
            native47_bf16 = support.cpu_copy(native_values())
            native47_fp32 = buffers["single"].detach().cpu().clone()
            snapshot("native_prefix47.pt", {**native47_bf16, "single_fp32": native47_fp32})
            compare("native_prefix47_vs_original", gold47, native47_bf16)
            # Keep the FP32 single residual through the native final block.
            native.run(buffers, 47, 1)
            barrier()
            split48 = support.cpu_copy(native_values())
            split_check = compare("native_split47_plus1_vs_native_full48", native48, split48)
            require(
                all(split_check[name]["max_abs"] == 0 for name in NAMES),
                "Native split dispatch changed the full-stack result",
            )
            # Explicit BF16 boundary conversion, then the untouched original final block.
            reset(reference_buffers, native47_bf16)
            with support.BackendAudit() as audit, torch.autocast("cuda", dtype=torch.bfloat16):
                hybrid = forward(47, reference_buffers)
            report["hybrid_backend"] = backend_receipt(audit, 2, 2)
            require(report["hybrid_backend"]["passed"], "Hybrid last block changed CuEq backend")
            barrier()
            hybrid48 = support.cpu_copy(hybrid)
            snapshot("hybrid48.pt", hybrid48)
            compare("hybrid_native47_original1_vs_original48", gold48, hybrid48)
            # Every arm/stop starts from the same actual original prefix47.
            full_stage_native: Values = {}
            for stop, name in enumerate(STAGES, 1):
                reset(reference_buffers, gold47)
                with support.BackendAudit() as audit, torch.autocast("cuda", dtype=torch.bfloat16):
                    single, pair = reference(
                        blocks[47],
                        reference_buffers["single"],
                        reference_buffers["pair"],
                        stop,
                        "cuequivariance",
                    )
                expected = support.cpu_copy({"single": single, "pair": pair})
                backend = backend_receipt(audit, min(stop, 2), max(0, min(stop - 2, 2)))
                require(backend["passed"], f"Original stage {stop} changed CuEq backend")
                reset(buffers, gold47)
                native.check(
                    stage_fn(
                        buffers["pair"].data_ptr(),
                        buffers["single"].data_ptr(),
                        buffers["mask"].data_ptr(),
                        buffers["seq"].data_ptr(),
                        args.tokens,
                        47,
                        0,
                        stop,
                        1,
                        1,
                        1,
                    )
                )
                barrier()
                actual = support.cpu_copy(native_values())
                error = detailed_errors(support, expected, actual)
                row = {
                    "stop": stop,
                    "stage": name,
                    "input": "identical original prefix47",
                    "errors": error,
                    "backend": backend,
                }
                report["last_block_stages"].append(row)
                snapshot(
                    f"stage{stop}_{name}.pt",
                    {
                        "reference": expected,
                        "native": actual,
                        "native_single_fp32": buffers["single"].detach().cpu(),
                    },
                )
                require(all(error[key]["finite"] for key in NAMES), f"Non-finite stage {stop}")
                if stop == 6:
                    control = compare(
                        "stage_reference_fullblock_vs_actual_forward", gold48, expected
                    )
                    require(
                        all(control[key]["max_abs"] == 0 for key in NAMES),
                        "Staged original differs from actual PairformerBlock.forward",
                    )
                    full_stage_native = actual
            reset(buffers, gold47)
            native.run(buffers, 47, 1)
            barrier()
            control = compare(
                "native_stage_fullblock_vs_actual_native_block",
                full_stage_native,
                support.cpu_copy(native_values()),
            )
            require(
                all(control[key]["max_abs"] == 0 for key in NAMES),
                "Six-stage native dispatch differs from unchanged full-block dispatch",
            )
            report["native_resource_end"] = list(native.token())
            report["diagnostic_findings"] = {
                "local_last_block_all_stages_within_mixed_limits": all(
                    row["errors"]["passed"] for row in report["last_block_stages"]
                ),
                "cumulative_native48_within_mixed_limits": report["comparisons"][
                    "native_full48_vs_original"
                ]["passed"],
                "hybrid48_within_mixed_limits": report["comparisons"][
                    "hybrid_native47_original1_vs_original48"
                ]["passed"],
                "timing_collected": False,
            }
            report["status"] = "complete"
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
    parser.add_argument("--prior-result", type=Path)
    args = parser.parse_args()
    for name in ("library", "weights", "states", "capture", "output", "prior_result"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "schema": "nucleo_c05_last_block_precision_diagnostic_v1",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
        "script_sha256": digest(Path(__file__)),
        "tokens": args.tokens,
        "depth": 48,
        "last_block_index": 47,
        "candidate_flags": 0,
        "reference_stage_source": {
            "parent": "stages.py",
            "parent_sha256": PARENT_STAGES_SHA,
            "exact_function_sha256": REFERENCE_FUNCTION_SHA,
        },
        "support": {"path": str(STUDY / "cycles/c03/production_probe.py"), "sha256": SUPPORT_SHA},
        "precision": {
            "reference": "original FP32 parameters; BF16 activations/autocast, CuEq0.9.1, TF32",
            "native": "fast1/tf321: BF16 pair, FP16 internals, FP32 single residual, different LN",
            "stage_native_single": "BF16 output conversion only; FP32 through internal stages",
            "hybrid_boundary": "native47 single rounded to BF16 before original last block",
        },
        "timings": [],
        "snapshots": {},
        "comparisons": {},
        "last_block_stages": [],
        "scope": "Untimed diagnosis; complete does not imply numerical validation or promotion",
    }

    def save() -> None:
        temporary = args.output / "result.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "result.json")

    save()
    try:
        support = load_support()
        report["limits"] = support.LIMITS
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
        save()
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "diagnostic_findings": report.get("diagnostic_findings"),
            }
        )
    )
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
