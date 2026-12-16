"""Original CP11 feature preflight and pre-predict bundle capture; no forward."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from typing import Any, Callable


class Captured(BaseException):
    pass


def compare_parent(
    inventory: list[dict[str, Any]], parent: dict[str, Any]
) -> dict[str, Any]:
    groups = {
        item["object_group"]: item for item in inventory if "object_group" in item
    }
    actual = {}
    for item in inventory:
        path = item["path"]
        if len(path) != 2 or path[0] != "input_feature_dict":
            continue
        record = groups[item["reference"]] if "reference" in item else item
        if record.get("kind") == "tensor":
            actual[path[1]] = {key: record[key] for key in ("shape", "dtype", "sha256")}
    differences = {
        key: {
            field: {"parent": parent[key][field], "current": actual[key][field]}
            for field in ("shape", "dtype", "sha256")
            if parent[key][field] != actual[key][field]
        }
        for key in sorted(parent.keys() & actual.keys())
    }
    differences = {key: value for key, value in differences.items() if value}
    missing = sorted(parent.keys() - actual.keys())
    extra = sorted(actual.keys() - parent.keys())
    return {
        "parent_tensors": len(parent),
        "current_tensors": len(actual),
        "missing": missing,
        "extra": extra,
        "differences": differences,
        "exact_all_tensors": not (missing or extra or differences),
    }


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(8 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def intercept_driver(
    function: Callable[..., Any], callback: Callable[..., Any]
) -> Callable[..., Any]:
    """Replace exactly the driver's predict call, preserving runner/model methods."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    matches = 0

    class Replace(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            nonlocal matches
            if ast.unparse(node) == "prediction = runner.predict(data)":
                matches += 1
                return ast.copy_location(
                    ast.Expr(
                        value=ast.Call(
                            func=ast.Name(id="_capture_boundary", ctx=ast.Load()),
                            args=[
                                ast.Name(id="runner", ctx=ast.Load()),
                                ast.Name(id="data", ctx=ast.Load()),
                            ],
                            keywords=[],
                        )
                    ),
                    node,
                )
            return node

    tree = ast.fix_missing_locations(Replace().visit(tree))
    if matches != 1:
        raise ValueError(f"Expected exactly one original predict call, found {matches}")
    namespace = function.__globals__.copy()
    namespace["_capture_boundary"] = callback
    exec(compile(tree, function.__code__.co_filename, "exec"), namespace)
    result: Callable[..., Any] = namespace[function.__name__]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=["cpu-features", "runner-bundle"], required=True
    )
    args, upstream_args = parser.parse_known_args()
    if args.mode == "cpu-features" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU feature preflight requires CUDA_VISIBLE_DEVICES=''")
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parent))
    bundle = importlib.import_module("feature_bundle")
    source = args.source.resolve()
    if sha(source / "runner/predict_rna.py") != bundle.RUNNER_SHA:
        raise ValueError("Original runner source differs from the pinned revision")
    sources = {
        str(path.relative_to(source)): sha(path)
        for path in sorted((source / "nucleo").rglob("*"))
        if path.is_file() and path.suffix in {".py", ".cpp", ".cu", ".h"}
    }
    sources["runner/predict_rna.py"] = bundle.RUNNER_SHA
    if bundle.config_hash(sources)[1] != bundle.SOURCE_TREE_SHA:
        raise ValueError("Original model source tree differs")
    asset_plan = json.loads((root / "assets.json").read_text())
    if sha(root / "input_1434.json") != asset_plan["derived_input"]["sha256"]:
        raise ValueError("Derived input file changed")
    for spec in asset_plan["existing_input_files"].values():
        if sha(Path(spec["dell"])) != spec["sha256"]:
            raise ValueError("Input asset changed: " + spec["dell"])
    checkpoint = Path(asset_plan["checkpoint"]["dell"])
    if sha(checkpoint) != asset_plan["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint hash differs")
    sys.path.insert(0, str(source))
    upstream: Any = importlib.import_module("runner.predict_rna")
    torch = importlib.import_module("torch")
    configs_data = importlib.import_module("configs.configs_data")
    ccd = {}
    ccd_expected = json.loads((root / "ccd_assets.json").read_text())["files"]
    for key in ("ccd_components_file", "ccd_components_rdkit_mol_file"):
        path = Path(configs_data.data_configs[key]).resolve()
        ccd[key] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha(path),
        }
        if ccd[key]["sha256"] != ccd_expected[path.name]["sha256"]:
            raise ValueError("CCD hash differs: " + str(path))
    original_main, original_driver = upstream.main, upstream.infer_predict
    start = time.perf_counter()

    def validate_configs(configs: Any) -> None:
        if (
            Path(configs.input_json_path).resolve()
            != (root / "input_1434.json").resolve()
        ):
            raise ValueError("Use the frozen derived CP11 input path")
        if list(configs.seeds) != [101] or configs.sample_diffusion.N_sample != 1:
            raise ValueError("Expected the original seed101/sample1 protocol")
        if (
            configs.num_workers != 0
            or configs.use_wandb
            or configs.postprocess.recipe != "none"
        ):
            raise ValueError(
                "Capture requires original workers0, wandb off and no postprocessing"
            )

    def cpu_main(configs: Any) -> None:
        validate_configs(configs)
        if torch.cuda.is_available() or torch.cuda.is_initialized():
            raise RuntimeError("GPU must remain unavailable and uninitialized")
        loader = upstream.get_rna_inference_dataloader(configs=configs)
        if len(loader.dataset) != 1:
            raise ValueError("Expected one actual CP11 target")
        batches = upstream.reseeded_batches(loader, 101, configs.deterministic)
        data, _atom_array, error = next(iter(batches))[0]
        if error:
            raise RuntimeError("Original featurization failed: " + str(error))
        counts = {
            key: int(data[key].item())
            for key in ["N_token", "N_atom", "N_asym", "N_msa"]
        }
        if counts["N_token"] != 1434:
            raise ValueError(f"Expected1434 actual tokens, got {counts}")
        inventory = bundle.feature_inventory(data)
        parent_path = root / "parent_features.A101.json"
        if (
            sha(parent_path)
            != "db0828feb27e85b5a17a4403180f857b66b475db5362ed8fc4fa9cfad49aae01"
        ):
            raise ValueError("Retained parent inventory changed")
        parent_comparison = compare_parent(
            inventory, json.loads(parent_path.read_text())
        )
        config, config_sha = bundle.config_hash(configs)
        per_target = upstream.update_inference_configs(
            configs,
            counts["N_token"],
            counts["N_atom"],
            default_chunk=configs.infer_setting.sample_diffusion_chunk_size,
        )
        target_config, target_config_sha = bundle.config_hash(per_target)
        args.output.mkdir(parents=True, exist_ok=False)
        torch.save(
            {"schema": "nucleo_cpu_feature_preflight_v1", "data": data},
            args.output / "raw_cpu_features.pt",
        )
        versions = {
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "triton",
                "numpy",
                "scipy",
                "biotite",
                "biotraj",
                "rdkit",
                "pandas",
                "scikit-learn",
                "gemmi",
                "cuequivariance",
                "cuequivariance-torch",
                "cuequivariance-ops-cu12",
                "cuequivariance-ops-torch-cu12",
            ]
        }
        result = {
            "status": "actual_cpu_features_preflight_passed",
            "counts": counts,
            "sample_name": data["sample_name"],
            "inventory": inventory,
            "parent_feature_inventory_sha256": sha(parent_path),
            "parent_feature_comparison": parent_comparison,
            "config": config,
            "config_sha256": config_sha,
            "per_target_config": target_config,
            "per_target_config_sha256": target_config_sha,
            "source_tree_sha256": bundle.SOURCE_TREE_SHA,
            "input_sha256": asset_plan["derived_input"]["sha256"],
            "ccd_assets": ccd,
            "packages": versions,
            "checkpoint_sha256": asset_plan["checkpoint"]["sha256"],
            "payload_sha256": sha(args.output / "raw_cpu_features.pt"),
            "payload_bytes": (args.output / "raw_cpu_features.pt").stat().st_size,
            "elapsed_seconds": time.perf_counter() - start,
            "cuda_initialized": torch.cuda.is_initialized(),
            "runner_initialized": False,
            "model_initialized": False,
            "prediction_executed": False,
            "replay_bundle": False,
        }
        (args.output / "cpu_preflight.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(
            json.dumps(
                {
                    key: value
                    for key, value in result.items()
                    if key not in {"inventory", "config", "per_target_config"}
                },
                indent=2,
            )
        )
        raise Captured()

    def capture_boundary(runner: Any, data: Any) -> None:
        validate_configs(runner.configs)
        if int(data["N_token"].item()) != 1434:
            raise ValueError("Wrong target at original predict boundary")
        bundle.capture_runner_inputs(runner, data, args.output)
        (args.output / "capture_assets.json").write_text(
            json.dumps(
                {
                    "ccd_assets": ccd,
                    "asset_plan_sha256": sha(root / "assets.json"),
                    "wrapper_sha256": sha(Path(__file__)),
                    "prediction_executed": False,
                },
                indent=2,
            )
            + "\n"
        )
        raise Captured()

    sys.argv = [str(source / "runner/predict_rna.py"), *upstream_args]
    try:
        if args.mode == "cpu-features":
            upstream.main = cpu_main
        else:
            upstream.infer_predict = intercept_driver(original_driver, capture_boundary)
        upstream.run()
        raise RuntimeError("Original driver returned without a capture")
    except Captured:
        pass
    finally:
        upstream.main, upstream.infer_predict = original_main, original_driver


if __name__ == "__main__":
    main()
