"""Complete original prediction parity for one inference-only CPU-resident feature."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time
import traceback
from typing import Any

STUDY = Path(__file__).resolve().parents[2]
HELPER_SHA = "7bde815002228b7bd693e546528b8a194cbb64ec7d829bbda5b168caae7783dd"
ADAPTER_SHA = "fd43eace205a35f112ab42fe2f72de52ebc1906040dd3f926171ce060b1eb957"
TARGET = ("input_feature_dict", "bond_mask")


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(name: str, path: Path, expected: str) -> Any:
    require(sha(path) == expected, "Frozen helper changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot load helper")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tensor_hash(value: Any, torch: Any) -> str:
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    digest = hashlib.sha256()
    for offset in range(0, raw.numel(), 8 * 1024 * 1024):
        digest.update(raw[offset : offset + 8 * 1024 * 1024].numpy().tobytes())
    return digest.hexdigest()


def cpu_tree(
    value: Any, torch: Any, np: Any, memo: dict[int, Any] | None = None
) -> Any:
    """Copy complete returned values; preserve repeated object references."""
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if type(value) is torch.Tensor:
        result: Any = value.detach().cpu().clone()
    elif type(value) is dict:
        result = {key: cpu_tree(child, torch, np, memo) for key, child in value.items()}
    elif type(value) is list:
        result = [cpu_tree(child, torch, np, memo) for child in value]
    elif type(value) is tuple:
        result = tuple(cpu_tree(child, torch, np, memo) for child in value)
    elif isinstance(value, np.ndarray):
        result = value.copy()
    else:
        require(
            value is None
            or type(value) in (str, bool, int, float)
            or isinstance(value, np.generic),
            "Unsupported output leaf: " + str(type(value)),
        )
        return value
    memo[id(value)] = result
    return result


def same_tree(left: Any, right: Any, torch: Any, np: Any) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is torch.Tensor:
        return bool(
            left.dtype == right.dtype
            and left.shape == right.shape
            and torch.equal(
                left.contiguous().reshape(-1).view(torch.uint8),
                right.contiguous().reshape(-1).view(torch.uint8),
            )
        )
    if type(left) is dict:
        return list(left) == list(right) and all(
            same_tree(left[key], right[key], torch, np) for key in left
        )
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(
            same_tree(a, b, torch, np) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (np.ndarray, np.generic)):
        return bool(
            left.dtype == right.dtype
            and left.shape == right.shape
            and left.tobytes() == right.tobytes()
        )
    if type(left) is float:
        return struct.pack("!d", left) == struct.pack("!d", right)
    return bool(left == right)


def inventory(
    value: Any, torch: Any, np: Any, *, normalize_bond_device: bool = False
) -> list[dict[str, Any]]:
    """Complete key order, values and tensor/object/storage alias metadata."""
    result: list[dict[str, Any]] = []
    objects: dict[int, int] = {}
    storages: dict[tuple[str, int], int] = {}

    def walk(node: Any, path: tuple[Any, ...]) -> None:
        if type(node) in (dict, list, tuple, torch.Tensor) or isinstance(
            node, np.ndarray
        ):
            if id(node) in objects:
                result.append({"path": list(path), "reference": objects[id(node)]})
                return
            group = objects.setdefault(id(node), len(objects))
        else:
            group = -1
        record: dict[str, Any] = {"path": list(path), "type": type(node).__name__}
        if group >= 0:
            record["object_group"] = group
        if type(node) is torch.Tensor:
            require(
                node.layout == torch.strided, "Unsupported output/input tensor layout"
            )
            storage = node.untyped_storage()
            key = (str(node.device), int(storage._cdata))
            record.update(
                shape=list(node.shape),
                dtype=str(node.dtype),
                stride=list(node.stride()),
                storage_offset=int(node.storage_offset()),
                storage_group=storages.setdefault(key, len(storages)),
                sha256=tensor_hash(node, torch),
                device="bond-exception"
                if normalize_bond_device and path == TARGET
                else str(node.device),
            )
            if node.is_floating_point() or node.is_complex():
                record["finite"] = bool(torch.isfinite(node).all().item())
                require(record["finite"], "Non-finite result/input at " + str(path))
        elif type(node) is dict:
            require(all(type(key) is str for key in node), "Unsupported dictionary key")
            record["keys"] = list(node)
        elif type(node) in (list, tuple):
            record["length"] = len(node)
        elif isinstance(node, (np.ndarray, np.generic)):
            record.update(
                shape=list(node.shape),
                dtype=str(node.dtype),
                sha256=hashlib.sha256(node.tobytes()).hexdigest(),
            )
        elif type(node) is float:
            record["float64_bits"] = struct.pack("!d", node).hex()
        else:
            require(
                node is None or type(node) in (str, bool, int), "Unsupported tree leaf"
            )
            record["value"] = node
        result.append(record)
        if type(node) is dict:
            for key, child in node.items():
                walk(child, (*path, key))
        elif type(node) in (list, tuple):
            for index, child in enumerate(node):
                walk(child, (*path, index))

    walk(value, ())
    return result


def run(args: argparse.Namespace, report: dict[str, Any]) -> None:
    helper = load(
        "c20_original_helpers", STUDY / "native_port/compare_denoiser.py", HELPER_SHA
    )
    adapter = load(
        "c20_bond_adapter", STUDY / "native_port/bond_mask_transfer.py", ADAPTER_SHA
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
    changed = copy.deepcopy(base)
    changed["input_feature_dict"]["ref_pos"] *= 0.97
    require(
        tensor_hash(base["input_feature_dict"]["ref_pos"], torch)
        != tensor_hash(changed["input_feature_dict"]["ref_pos"], torch),
        "Changed control is ineffective",
    )
    report["changed_control"] = (
        "Only CPU ref_pos multiplied by0.97 in its original dtype; no RNG draws"
    )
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
    first: dict[str, Any] = {}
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
        for panel, template in (
            ("original", base),
            ("changed", changed),
            ("reset", base),
        ):
            outcomes: dict[str, Any] = {}
            row: dict[str, Any] = {"panel": panel, "arms": {}}
            report["panels"].append(row)
            for arm in ("original", "cpu_bond_mask"):
                require(
                    time.perf_counter() - start < args.max_seconds,
                    "Full-prediction parity deadline reached",
                )
                working = copy.deepcopy(template)
                bond = working["input_feature_dict"]["bond_mask"]
                bond_hash = tensor_hash(bond, torch)
                baseline_stats = torch.cuda.memory_stats()
                guard.check()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                transfer = (
                    adapter.KeepBondMaskCPU(runner) if arm == "cpu_bond_mask" else None
                )
                if transfer is not None:
                    transfer.__enter__()
                try:
                    bundle.restore_rng(initial_rng, torch, np)
                    prediction = runner.predict(working)
                    torch.cuda.synchronize()
                    final_rng = bundle.rng_snapshot(torch, np)
                    output_inventory = inventory(prediction, torch, np)
                    cpu_output = cpu_tree(prediction, torch, np)
                    input_inventory = inventory(
                        working, torch, np, normalize_bond_device=True
                    )
                    if transfer is not None:
                        require(
                            working["input_feature_dict"]["bond_mask"] is bond
                            and bond.device.type == "cpu",
                            "CPU mask identity/device changed",
                        )
                        require(
                            tensor_hash(bond, torch) == bond_hash,
                            "Retained mask values changed",
                        )
                    stats = torch.cuda.memory_stats()
                    require(
                        stats.get("num_ooms", 0) == baseline_stats.get("num_ooms", 0)
                        and stats.get("num_alloc_retries", 0)
                        == baseline_stats.get("num_alloc_retries", 0),
                        "Allocator retry/OOM during complete prediction",
                    )
                    guard.check()
                    payload = args.output / f"{panel}_{arm}.pt"
                    torch.save(
                        {"prediction": cpu_output, "final_rng": final_rng}, payload
                    )
                    row["arms"][arm] = {
                        "payload": str(payload),
                        "sha256": sha(payload),
                        "bytes": payload.stat().st_size,
                        "output_inventory": output_inventory,
                        "mutated_input_inventory": input_inventory,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "free_cuda_bytes": torch.cuda.mem_get_info()[0],
                        "transfer": transfer.snapshot()
                        if transfer is not None
                        else None,
                    }
                    outcomes[arm] = (
                        cpu_output,
                        final_rng,
                        output_inventory,
                        input_inventory,
                    )
                    del prediction
                finally:
                    if transfer is not None:
                        transfer.__exit__(None, None, None)
                del working, bond
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            baseline, candidate = outcomes["original"], outcomes["cpu_bond_mask"]
            row["complete_output_bitwise_equal"] = same_tree(
                baseline[0], candidate[0], torch, np
            )
            row["complete_output_metadata_equal"] = baseline[2] == candidate[2]
            row["all_rng_equal"] = bundle.same_rng(
                baseline[1], candidate[1], torch
            ) and same_tree(baseline[1], candidate[1], torch, np)
            row["other_input_mutations_equal"] = baseline[3] == candidate[3]
            require(
                all(
                    row[key]
                    for key in (
                        "complete_output_bitwise_equal",
                        "complete_output_metadata_equal",
                        "all_rng_equal",
                        "other_input_mutations_equal",
                    )
                ),
                "Complete prediction parity failed in " + panel,
            )
            if panel == "original":
                first = outcomes
            elif panel == "changed":
                row["changed_original_output_differs"] = not same_tree(
                    first["original"][0], baseline[0], torch, np
                )
                require(
                    row["changed_original_output_differs"],
                    "Changed control did not change original output",
                )
            else:
                row["reset_outputs_equal"] = all(
                    same_tree(first[arm][0], outcomes[arm][0], torch, np)
                    and bundle.same_rng(first[arm][1], outcomes[arm][1], torch)
                    and same_tree(first[arm][1], outcomes[arm][1], torch, np)
                    for arm in outcomes
                )
                require(row["reset_outputs_equal"], "Original/reset replay failed")
        report["environment"] = bundle.numerical_environment(torch, np)
        report["final_runner_identity"] = bundle.runner_identity(runner)
        report["status"] = "complete_prediction_bitwise_parity_passed"
    finally:
        report["device_guard"] = guard.receipt()
        report["elapsed_seconds_not_a_benchmark"] = time.perf_counter() - start
        guard.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--preflight-sha256", required=True)
    parser.add_argument("--tokens", type=int, choices=(128, 256), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=900)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new immutable output path")
    args.output.mkdir(parents=True)
    report: dict[str, Any] = {
        "schema": "nucleo_bond_cpu_full_prediction_parity_v1",
        "status": "running",
        "helper_sha256": sha(Path(__file__)),
        "crop_helper_sha256": HELPER_SHA,
        "adapter_sha256": ADAPTER_SHA,
        "scope": "Actual-derived crop, complete original configured prediction; only bond_mask transfer location changes",
        "speed_claim": False,
        "full1434_fit_claim": False,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    try:
        run(args, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report.get(key) for key in ("status", "error")}, indent=2))
    return 0 if report["status"] == "complete_prediction_bitwise_parity_passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
