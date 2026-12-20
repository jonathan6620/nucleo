"""Separate original denoiser repeatability from the C19 observation control."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "native_port"))
original = importlib.import_module("compare_denoiser_v2")
require = original.require


def run(args: argparse.Namespace, report: dict[str, Any]) -> None:
    torch, bundle, support = original.environment(args.source)
    np = original.np
    saved, receipt = original.read_entry(args, bundle, torch, report)
    env = receipt["environment"]
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.default_stream())
    torch.backends.cuda.matmul.allow_tf32 = env["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = env["cudnn_tf32"]
    require(not torch.is_autocast_enabled("cuda"), "AMP enabled")
    current = bundle.numerical_environment(torch, np)
    report["environment"] = current
    numerical_keys = (
        "torch",
        "cuda",
        "packages",
        "cuda_devices",
        "current_device",
        "cudnn",
        "matmul_tf32",
        "cudnn_tf32",
        "bf16_reduced_precision_reduction",
        "fp16_reduced_precision_reduction",
        "fp16_accumulation",
        "matmul_precision",
        "cudnn_benchmark",
        "cudnn_deterministic",
        "deterministic_algorithms",
        "deterministic_warn_only",
        "default_dtype",
        "default_device",
        "environment",
    )
    require(
        all(current[k] == env[k] for k in numerical_keys), "Capture environment changed"
    )
    guard = support.DeviceGuard()
    try:
        with torch.no_grad():
            weights = (
                STUDY
                / "native_port/exports/diffusion_identity_20261216T181434Z/identity"
            )
            model, _, _ = original.original_model(
                weights / "weights.json",
                weights / "weights.bin",
                receipt["model_config"]["model"]["diffusion_module"],
                torch,
            )
            entry = original.device_tree(saved["entry"], torch)
            z = saved["trunk_before_cache"]["z_trunk"].float().contiguous().cuda()
            kwargs = dict(entry, z_trunk=z, pair_z=None, p_lm=None, c_l=None)
            inputs = bundle.feature_inventory(original.cpu_tree(kwargs, torch))

            def state() -> dict[str, str]:
                return {
                    k: original.tensor_sha(v, torch)
                    for k, v in model.state_dict().items()
                }

            before = state()
            initial = bundle.rng_snapshot(torch, np)
            stats = torch.cuda.memory_stats()
            outputs: list[Any] = []

            def forward(label: str) -> Any:
                guard.check()
                out = model(**kwargs).detach().cpu()
                torch.cuda.synchronize()
                guard.check()
                same_rng = bundle.same_rng(
                    initial, bundle.rng_snapshot(torch, np), torch
                )
                same_inputs = inputs == bundle.feature_inventory(
                    original.cpu_tree(kwargs, torch)
                )
                report["calls"].append(
                    dict(
                        label=label,
                        sha256=original.tensor_sha(out, torch),
                        rng_equal=same_rng,
                        inputs_equal=same_inputs,
                    )
                )
                if outputs:
                    error = original.error(support, outputs[-1], out, torch)
                    report["panels"].append(
                        dict(
                            pair=[report["calls"][-2]["label"], label],
                            passed=error["bitwise_equal"] and same_rng and same_inputs,
                            error=error,
                        )
                    )
                outputs.append(out)
                require(same_rng and same_inputs, "Original RNG or input changed")
                require(bool(torch.isfinite(out).all()), "Nonfinite output")
                return out

            forward("plain1")
            forward("plain2")
            forward("plain3")
            if all(row["passed"] for row in report["panels"]):

                class Probe:
                    named_modules = model.named_modules

                    def __call__(self, **values: Any) -> Any:
                        require(
                            values.keys() == kwargs.keys()
                            and all(values[k] is v for k, v in kwargs.items()),
                            "Unexpected hook inputs",
                        )
                        return forward("plain4" if len(outputs) == 3 else "observed")

                try:
                    report["hooks"] = original.observe_boundaries(
                        Probe(), kwargs, torch, support, args.output
                    )
                except RuntimeError as exc:
                    if str(exc) != "Original boundary observation changed output":
                        raise
                    report["hook_error"] = str(exc)
                forward("after_removal")
            report["state_equal"] = before == state()
            require(report["state_equal"], "Original weights changed")
            for key in ("num_ooms", "num_alloc_retries"):
                require(torch.cuda.memory_stats()[key] == stats[key], key)
            report["status"] = (
                "repeatable"
                if "hooks" in report and all(x["passed"] for x in report["panels"])
                else "different"
            )
    finally:
        report["device_guard"] = guard.receipt()
        guard.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    for name in ("source", "entry", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--entry-sha256", required=True)
    parser.add_argument("--tokens", type=int, choices=(128,), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = dict(
        schema="original_denoiser_repeat_v1", tokens=args.tokens, calls=[], panels=[]
    )
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "repeatable" else 1


if __name__ == "__main__":
    raise SystemExit(main())
