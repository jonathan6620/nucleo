"""Three complete predictions on one original runner with exact adjacent controls."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

STUDY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STUDY / "cycles/c20"))
c20 = importlib.import_module("compare_transfer")
require, sha = c20.require, c20.sha
HELPER_SHA = c20.HELPER_SHA
load, inventory, same_tree = c20.load, c20.inventory, c20.same_tree


def run(args: argparse.Namespace, report: dict[str, Any]) -> None:
    helper = load(
        "c20_original_helpers", STUDY / "native_port/compare_denoiser.py", HELPER_SHA
    )
    bundle = helper.local("feature_bundle.py")
    require(sha(args.preflight) == args.preflight_sha256, "Preflight receipt changed")
    preflight = json.loads(args.preflight.read_text())
    require(
        preflight["parent_feature_comparison"]["exact_all_tensors"],
        "Parent features did not reproduce",
    )
    raw_path = args.preflight.parent / "raw_cpu_features.pt"
    require(sha(raw_path) == preflight["payload_sha256"], "Raw CPU features changed")
    torch = importlib.import_module("torch")
    np = importlib.import_module("numpy")
    raw = torch.load(raw_path, map_location="cpu", weights_only=True, mmap=True)
    require(
        raw["schema"] == "nucleo_cpu_feature_preflight_v1", "Feature schema changed"
    )
    require(
        bundle.feature_inventory(raw["data"]) == preflight["inventory"],
        "Full raw inventory changed",
    )
    base, crop = helper.crop_features(raw["data"], args.tokens, torch)
    del raw
    report["crop"] = crop
    report["crop_inventory"] = bundle.feature_inventory(base)
    torch, bundle, support = helper.environment(args.source)
    require(
        torch.cuda.current_stream().cuda_stream == 0,
        "Original legacy-default LayerNorm requires default stream",
    )
    cfg = copy.deepcopy(preflight["per_target_config"])
    require(
        bundle.config_hash(cfg)[1] == preflight["per_target_config_sha256"],
        "Parent resolved config changed",
    )
    require(
        cfg["model"]["N_cycle"] == 10 and cfg["sample_diffusion"]["N_sample"] == 1,
        "Parent recycle/sample count changed",
    )
    require(
        cfg["skip_amp"]["sample_diffusion"] and cfg["skip_amp"]["confidence_head"],
        "Keep N1434 FP32 diffusion/confidence policy",
    )
    require(
        cfg["triangle_attention"] == "cuequivariance"
        and cfg["triangle_multiplicative"] == "cuequivariance",
        "Original CuEq backend changed",
    )
    require(not cfg.get("inference_dropout", False), "Dropout inference unsupported")
    report["parent_config"] = copy.deepcopy(cfg)
    cfg["dump_dir"] = str(args.output / "original_runner")
    require(
        sha(Path(cfg["load_checkpoint_dir"]) / (cfg["model_name"] + ".pt"))
        == bundle.CHECKPOINT_SHA,
        "Checkpoint changed",
    )
    ConfigDict = importlib.import_module("ml_collections").ConfigDict
    original = importlib.import_module("runner.predict_rna")
    guard = support.DeviceGuard()
    start = time.perf_counter()
    report["panels"] = []
    try:
        guard.check()
        runner = original.NucleoInferenceRunner(ConfigDict(cfg))
        report["runner_identity"] = bundle.runner_identity(runner)
        report["effective_identity"] = bundle.effective_identity(runner)
        original.seed_everything(101, cfg["deterministic"])
        initial_rng = bundle.rng_snapshot(torch, np)
        torch.save(initial_rng, args.output / "initial_rng.pt")
        report["initial_rng_sha256"] = sha(args.output / "initial_rng.pt")
        require(cfg["sample_diffusion"]["N_step"] == 200, "Step count changed")
        previous = None
        report["runs"] = []
        for number in range(1, 4):
            require(time.perf_counter() - start < args.max_seconds, "Replay deadline")
            working = copy.deepcopy(base)
            guard.check()
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats()
            torch.cuda.reset_peak_memory_stats()
            bundle.restore_rng(initial_rng, torch, np)
            require(
                bundle.same_rng(initial_rng, bundle.rng_snapshot(torch, np), torch),
                "RNG reset failed",
            )
            prediction = runner.predict(working)
            torch.cuda.synchronize()
            final_rng = bundle.rng_snapshot(torch, np)
            outputs = inventory(prediction, torch, np)
            cpu = c20.cpu_tree(prediction, torch, np)
            mutations = inventory(working, torch, np)
            after = torch.cuda.memory_stats()
            for key in ("num_ooms", "num_alloc_retries"):
                require(before[key] == after[key], key)
            guard.check()
            payload = args.output / f"O{number}.pt"
            torch.save({"prediction": cpu, "final_rng": final_rng}, payload)
            report["runs"].append(
                dict(
                    output=outputs,
                    mutations=mutations,
                    sha256=sha(payload),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                )
            )
            del prediction, working
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if previous is not None:
                old_cpu, old_rng, old_outputs, old_mutations = previous
                gates = dict(
                    output=same_tree(old_cpu, cpu, torch, np),
                    inventory=old_outputs == outputs,
                    inputs=old_mutations == mutations,
                    rng=bundle.same_rng(old_rng, final_rng, torch)
                    and same_tree(old_rng, final_rng, torch, np),
                )
                report["panels"].append(
                    dict(
                        pair=f"O{number - 1}/O{number}",
                        gates=gates,
                        passed=all(gates.values()),
                    )
                )
            previous = cpu, final_rng, outputs, mutations
            (args.output / "progress.json").write_text(json.dumps(report, indent=2))
        report["environment"] = bundle.numerical_environment(torch, np)
        report["final_runner_identity"] = bundle.runner_identity(runner)
        report["status"] = (
            "repeatable" if all(x["passed"] for x in report["panels"]) else "different"
        )
    finally:
        report["device_guard"] = guard.receipt()
        guard.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--tokens", type=int, choices=(128,), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new immutable output path")
    args.output.mkdir(parents=True)
    report: dict[str, Any] = {
        "schema": "original_prediction_repeat_v1",
        "tokens": args.tokens,
        "status": "running",
        "panels": [],
    }
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "repeatable" else 1


if __name__ == "__main__":
    raise SystemExit(main())
