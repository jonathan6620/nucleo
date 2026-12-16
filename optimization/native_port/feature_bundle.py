"""Immutable original-runner CPU data/RNG bundles; no prediction at import or capture."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import random
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, cast

RUNNER_SHA = "e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8"
MODEL_SHA = "7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d"
CHECKPOINT_SHA = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
# All 106 .py/.cpp/.cu/.h files under pinned nucleo/, plus runner/predict_rna.py.
SOURCE_TREE_SHA = "f1d78b9c63c12b1a44f7a7ca8a8868dd664eaa3481ca031e5e1a5fbb842fe7c6"
SCHEMA = "nucleo_original_feature_bundle_v2"
PACKAGES = (
    "scipy",
    "triton",
    "cuequivariance",
    "cuequivariance-torch",
    "cuequivariance-ops-torch-cu12",
    "cuequivariance-ops-cu12",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def plain(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if isinstance(value, Mapping):
        require(all(type(k) is str for k in value), "Configuration keys must be strings")
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    require(value is None or type(value) in (str, bool, int, float), "Unsupported config value")
    return value


def config_hash(config: Any) -> tuple[dict[str, Any], str]:
    data = plain(config)
    require(type(data) is dict, "Resolved configuration must be a mapping")
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return data, hashlib.sha256(encoded).hexdigest()


def runner_identity(runner: Any) -> dict[str, Any]:
    require(type(runner).__name__ == "NucleoInferenceRunner", "Use the original runner class")
    model = runner.model
    require(type(model).__name__ == "Nucleo", "Use the original unwrapped Nucleo model")
    require("predict" not in vars(runner), "Runner predict was replaced on the instance")
    source_paths = {
        "runner": Path(inspect.getfile(type(runner))).resolve(),
        "model": Path(inspect.getfile(type(model))).resolve(),
    }
    for label, expected in (("runner", RUNNER_SHA), ("model", MODEL_SHA)):
        require(digest(source_paths[label]) == expected, f"Original {label} source changed")
    root = source_paths["runner"].parent.parent
    require(source_paths["model"] == root / "nucleo/model/nucleo.py", "Mixed source checkouts")
    sources = {
        str(path.relative_to(root)): digest(path)
        for path in sorted((root / "nucleo").rglob("*"))
        if path.is_file() and path.suffix in {".py", ".cpp", ".cu", ".h"}
    }
    sources["runner/predict_rna.py"] = RUNNER_SHA
    require(config_hash(sources)[1] == SOURCE_TREE_SHA, "Original Nucleo source tree changed")
    for obj, method, path in (
        (runner, "predict", source_paths["runner"]),
        (model, "forward", source_paths["model"]),
    ):
        function = inspect.unwrap(getattr(type(obj), method))
        require(Path(inspect.getfile(function)).resolve() == path, f"Original {method} replaced")
    for name, module in model.named_modules():
        require(not module.training, f"Training module at {name}")
        require("forward" not in vars(module), f"Instance forward adapter at {name}")
        require(not getattr(module, "_compiled_call_impl", None), f"Compiled module at {name}")
        require(
            not module._forward_hooks and not module._forward_pre_hooks, f"Forward hook at {name}"
        )
    return {
        "runner": RUNNER_SHA,
        "model": MODEL_SHA,
        "tree": SOURCE_TREE_SHA,
        "files": len(sources),
    }


def effective_identity(runner: Any) -> dict[str, Any]:
    model = runner.model
    result: dict[str, Any] = {"configs_share_object": runner.configs is model.configs}
    for name, config in (("runner", runner.configs), ("model", model.configs)):
        data, sha = config_hash(config)
        require(not data["inference_dropout"], "Require inference without dropout")
        result[name] = {"config": data, "sha256": sha}
    names = (
        "N_cycle",
        "N_model_seed",
        "enable_diffusion_shared_vars_cache",
        "enable_efficient_fusion",
        "train_confidence_only",
        "diffusion_batch_size",
        "c_s",
        "c_z",
        "c_s_inputs",
    )
    result["cached_model"] = {key: plain(getattr(model, key)) for key in names}
    require(not model.train_confidence_only, "Require complete original inference model")
    result["noise_scheduler"] = {
        key: plain(getattr(model.inference_noise_scheduler, key))
        for key in ("sigma_data", "s_max", "s_min", "rho")
    }
    result["diffusion_sigma_data"] = plain(model.diffusion_module.sigma_data)
    result["device"] = str(runner.device)
    require(runner.device.type == "cuda", "Require the original initialized CUDA runner")
    # Metadata only: this detects storage-dtype changes but does not prove weight values.
    result["parameters"] = [
        {
            "name": name,
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
        for name, value in model.named_parameters()
    ]
    return result


def numerical_environment(torch: Any, np: Any) -> dict[str, Any]:
    require(torch.cuda.is_initialized(), "Initialize the original GPU runner first")
    require(not torch.is_inference_mode_enabled(), "Capture/replay outside inference_mode")
    require(not torch.is_autocast_enabled("cuda"), "Capture/replay before the runner's autocast")
    matmul = torch.backends.cuda.matmul
    env_keys = {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "CUBLAS_WORKSPACE_CONFIG",
        "NVIDIA_TF32_OVERRIDE",
        "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF",
        "PYTHONHASHSEED",
    }
    env_keys.update(key for key in os.environ if key.startswith(("NUCLEO_", "CUEQ_", "TRITON_")))
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "cuda_devices": [
            {
                "name": torch.cuda.get_device_name(i),
                "capability": list(torch.cuda.get_device_capability(i)),
            }
            for i in range(torch.cuda.device_count())
        ],
        "current_device": torch.cuda.current_device(),
        "cudnn": torch.backends.cudnn.version(),
        "matmul_tf32": matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "bf16_reduced_precision_reduction": matmul.allow_bf16_reduced_precision_reduction,
        "fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "fp16_accumulation": matmul.allow_fp16_accumulation,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "autocast_cache_enabled": torch.is_autocast_cache_enabled(),
        "default_dtype": str(torch.get_default_dtype()),
        "default_device": str(torch.get_default_device()),
        "environment": {key: os.environ.get(key) for key in sorted(env_keys)},
    }


def feature_inventory(features: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Inventory the complete CPU data tree, including object/storage alias topology."""
    torch = importlib.import_module("torch")
    objects: dict[int, int] = {}
    storages: dict[int, tuple[int, str]] = {}
    active: set[int] = set()
    records: list[dict[str, Any]] = []

    def visit(value: Any, path: list[str | int]) -> None:
        is_tensor = isinstance(value, torch.Tensor)
        if is_tensor or type(value) in (dict, list, tuple):
            key = id(value)
            require(key not in active, f"Cyclic data at {path}")
            if key in objects:
                records.append({"path": path, "reference": objects[key]})
                return
            group = objects.setdefault(key, len(objects))
        else:
            require(
                value is None or type(value) in (str, bool, int, float),
                f"Unsupported data at {path}",
            )
            require(
                type(value) is not float or math.isfinite(value), f"Non-finite scalar at {path}"
            )
            records.append(
                {
                    "path": path,
                    "kind": type(value).__name__,
                    "value": value.hex() if type(value) is float else value,
                }
            )
            return
        if is_tensor:
            require(type(value) is torch.Tensor, f"Tensor subclass at {path}")
            require(value.device.type == "cpu", "Capture before runner.predict transfers data")
            require(
                value.layout == torch.strided
                and not value.is_quantized
                and not value.is_nested
                and not value.requires_grad,
                f"Unsupported tensor at {path}",
            )
            require(not value.is_pinned(), "Pinned CPU storage is outside this bundle contract")
            require(
                not value.is_conj() and not value.is_neg(),
                "Lazy conjugate/negative view unsupported",
            )
            storage = value.untyped_storage()
            storage_key = int(
                storage._cdata
            )  # StorageImpl identity, including independent empty storages.
            if storage_key not in storages:
                raw_storage = torch.empty(0, dtype=torch.uint8, device="cpu").set_(
                    storage, 0, (storage.nbytes(),), (1,)
                )
                checksum = hashlib.sha256()
                for offset in range(0, storage.nbytes(), 8 * 1024 * 1024):
                    checksum.update(
                        raw_storage[offset : offset + 8 * 1024 * 1024].numpy().tobytes()
                    )
                storages[storage_key] = (len(storages), checksum.hexdigest())
            alias, storage_sha = storages[storage_key]
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
            logical_hash = hashlib.sha256()
            for offset in range(0, raw.numel(), 8 * 1024 * 1024):
                logical_hash.update(raw[offset : offset + 8 * 1024 * 1024].numpy().tobytes())
            records.append(
                {
                    "path": path,
                    "kind": "tensor",
                    "object_group": group,
                    "shape": list(value.shape),
                    "stride": list(value.stride()),
                    "dtype": str(value.dtype),
                    "storage_offset": int(value.storage_offset()),
                    "storage_bytes": int(storage.nbytes()),
                    "alias_group": alias,
                    "storage_sha256": storage_sha,
                    "sha256": logical_hash.hexdigest(),
                }
            )
            return
        active.add(id(value))
        record: dict[str, Any] = {
            "path": path,
            "kind": type(value).__name__,
            "object_group": group,
            "length": len(value),
        }
        children: Iterable[tuple[str | int, Any]]
        if type(value) is dict:
            require(all(type(key) is str for key in value), "Data keys must be strings")
            record["keys"] = list(value)
            children = value.items()
        else:
            children = enumerate(value)
        records.append(record)
        for key, child in children:
            visit(child, [*path, key])
        active.remove(id(value))

    require(type(features) is dict, "Expected a plain original data dictionary")
    visit(features, [])
    return records


def rng_snapshot(torch: Any, np: Any) -> dict[str, Any]:
    require(torch.cuda.is_initialized(), "Capture after original GPU runner initialization")
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].copy()),
            "position": numpy_state[2],
            "has_gaussian": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
        "cuda_device_count": torch.cuda.device_count(),
    }


def same_rng(left: dict[str, Any], right: dict[str, Any], torch: Any) -> bool:
    return bool(
        left["python"] == right["python"]
        and left["cuda_device_count"] == right["cuda_device_count"]
        and all(
            left["numpy"][key] == right["numpy"][key]
            for key in ("algorithm", "position", "has_gaussian", "cached_gaussian")
        )
        and torch.equal(left["numpy"]["keys"], right["numpy"]["keys"])
        and torch.equal(left["torch_cpu"], right["torch_cpu"])
        and len(left["torch_cuda"]) == len(right["torch_cuda"])
        and all(
            torch.equal(a, b) for a, b in zip(left["torch_cuda"], right["torch_cuda"], strict=True)
        )
    )


def restore_rng(state: dict[str, Any], torch: Any, np: Any) -> None:
    """Validate first; roll back all global generators if any assignment fails."""
    before = rng_snapshot(torch, np)
    require(type(state) is dict and set(state) == set(before), "Wrong RNG state schema")
    require(
        type(state["cuda_device_count"]) is int
        and state["cuda_device_count"] == before["cuda_device_count"],
        "CUDA device count changed",
    )
    n = state["numpy"]
    require(type(n) is dict and set(n) == set(before["numpy"]), "Wrong NumPy RNG schema")
    require(
        type(state["torch_cuda"]) is list
        and len(state["torch_cuda"]) == state["cuda_device_count"],
        "Wrong CUDA RNG state list",
    )
    for current, saved in [
        (before["numpy"]["keys"], n["keys"]),
        (before["torch_cpu"], state["torch_cpu"]),
        *zip(before["torch_cuda"], state["torch_cuda"], strict=True),
    ]:
        require(
            type(saved) is torch.Tensor
            and saved.device.type == "cpu"
            and saved.dtype == current.dtype
            and saved.shape == current.shape
            and saved.is_contiguous(),
            "Invalid RNG tensor",
        )
    numpy_state = (
        n["algorithm"],
        n["keys"].numpy(),
        n["position"],
        n["has_gaussian"],
        n["cached_gaussian"],
    )
    random.Random(0).setstate(state["python"])
    np.random.RandomState(0).set_state(numpy_state)
    torch.Generator(device="cpu").set_state(state["torch_cpu"])

    def assign(saved: dict[str, Any]) -> None:
        ns = saved["numpy"]
        random.setstate(saved["python"])
        np.random.set_state(
            (
                ns["algorithm"],
                ns["keys"].numpy(),
                ns["position"],
                ns["has_gaussian"],
                ns["cached_gaussian"],
            )
        )
        torch.set_rng_state(saved["torch_cpu"])
        torch.cuda.set_rng_state_all(saved["torch_cuda"])

    try:
        assign(state)
        require(same_rng(state, rng_snapshot(torch, np), torch), "RNG restoration mismatch")
    except Exception:
        assign(before)
        require(
            same_rng(before, rng_snapshot(torch, np), torch), "RNG rollback failed; discard process"
        )
        raise


def checkpoint_identity(runner: Any) -> str:
    checkpoint = Path(runner.configs.load_checkpoint_dir) / f"{runner.configs.model_name}.pt"
    require(digest(checkpoint) == CHECKPOINT_SHA, "Checkpoint identity changed")
    return CHECKPOINT_SHA


def capture_runner_inputs(runner: Any, data: Mapping[str, Any], output: Path) -> Path:
    """Save complete original CPU data and entry RNG without running or altering the model."""
    torch, np = importlib.import_module("torch"), importlib.import_module("numpy")
    state = rng_snapshot(torch, np)
    identity = runner_identity(runner)
    configs = effective_identity(runner)
    environment = numerical_environment(torch, np)
    checkpoint_sha = checkpoint_identity(runner)
    require(
        type(data) is dict and type(data["input_feature_dict"]) is dict,
        "Expected original plain data/features dictionaries",
    )
    inventory = feature_inventory(data)
    output.mkdir(parents=True, exist_ok=False)
    temporary = output / "features.tmp"
    # Save the untouched tree; torch serialization owns storage/view and object sharing.
    torch.save({"schema": SCHEMA, "data": data, "rng": state}, temporary)
    path = output / "features.pt"
    temporary.replace(path)
    require(feature_inventory(data) == inventory, "Capture mutated data values or aliases")
    require(same_rng(state, rng_snapshot(torch, np), torch), "Capture changed global RNG")
    record = {
        "schema": SCHEMA,
        "boundary": (
            "entry to original runner.predict, after per-target config update, "
            "before device transfer/forward"
        ),
        "checkpoint_sha256": checkpoint_sha,
        "source_sha256": identity,
        "effective_identity": configs,
        "bundle_sha256": digest(path),
        "bundle_bytes": path.stat().st_size,
        "data_inventory": inventory,
        "environment": environment,
        "prediction_executed": False,
        "helper_sha256": digest(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return path


def load_for_original_replay(
    runner: Any, directory: Path, *, expected_manifest_sha256: str
) -> dict[str, Any]:
    """Verify everything, then restore RNG last; invoke original predict immediately."""
    torch, np = importlib.import_module("torch"), importlib.import_module("numpy")
    before = rng_snapshot(torch, np)
    manifest_path = directory / "manifest.json"
    require(
        len(expected_manifest_sha256) == 64 and digest(manifest_path) == expected_manifest_sha256,
        "Manifest does not match the independently frozen SHA256",
    )
    manifest = json.loads(manifest_path.read_text())
    require(
        manifest["schema"] == SCHEMA and manifest["prediction_executed"] is False,
        "Wrong bundle schema/boundary",
    )
    require(manifest["helper_sha256"] == digest(Path(__file__)), "Bundle helper changed")
    require(manifest["source_sha256"] == runner_identity(runner), "Runner/model source changed")
    identity = manifest["effective_identity"]
    for key in ("runner", "model"):
        require(
            config_hash(identity[key]["config"])[1] == identity[key]["sha256"],
            "Stored config hash mismatch",
        )
    require(identity == effective_identity(runner), "Effective runner/model identity changed")
    require(
        manifest["environment"] == numerical_environment(torch, np), "Numerical environment changed"
    )
    require(manifest["checkpoint_sha256"] == checkpoint_identity(runner), "Checkpoint changed")
    path = directory / "features.pt"
    require(
        path.stat().st_size == manifest["bundle_bytes"]
        and digest(path) == manifest["bundle_sha256"],
        "Bundle content changed",
    )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(
        type(saved) is dict
        and set(saved) == {"schema", "data", "rng"}
        and saved["schema"] == SCHEMA,
        "Bundle payload schema changed",
    )
    data = saved["data"]
    require(
        type(data) is dict and type(data.get("input_feature_dict")) is dict,
        "Bundle lacks original data/features",
    )
    require(
        feature_inventory(data) == manifest["data_inventory"], "Data values/layout/aliases changed"
    )
    require(same_rng(before, rng_snapshot(torch, np), torch), "Validation changed global RNG")
    restore_rng(saved["rng"], torch, np)
    return cast(dict[str, Any], data)
