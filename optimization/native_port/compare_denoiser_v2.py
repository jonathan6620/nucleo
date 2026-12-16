#!/usr/bin/env python3
"""Actual-derived crop capture and isolated uncached FP32 denoiser comparison."""

from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
LIMITS = {"relative_rms": 1e-4, "scaled_max": 1e-3}
CAPTURE_HELPER_SHA = "7bde815002228b7bd693e546528b8a194cbb64ec7d829bbda5b168caae7783dd"
PINS = {
    "feature_bundle.py": "3489a0c9b787ab1049b1e783bf51b51571987e4c15394a7546fd31b87cd303c5",
    "flat_layout.py": "ae9103d376f138af1a0ea7a1901d7a1e2343ff9f4cb99e2029e09f917d11e4f3",
    "denoiser_adapter.py": "4655c2fd4f83ffb729168e9a8bc367dc1f62f61d4f7626fff52f7acfe86d8356",
    "export_diffusion.py": "53b61cd6440f31c5da11f7984eb24e1da8f1c3e52553e4931222a4ea825adad4",
    "checkpoint_config.json": "16ee0f789d61dcdf355e8158bd3979d31280cc88bf387424ca296ae7ff6646b1",
}
INVENTORY_SHA = "db0828feb27e85b5a17a4403180f857b66b475db5362ed8fc4fa9cfad49aae01"
SUPPORT_SHA = "c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916"
BASELINE_SHA = "91bfaa3329e13eaa3e82eec59ddb8a31d63e997c03e88a13d9fba21c9982373a"
LN_SHA = "425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a"
TOKEN = (
    "asym_id",
    "entity_id",
    "sym_id",
    "token_index",
    "residue_index",
    "restype",
    "deletion_mean",
    "profile",
    "has_frame",
    "frame_atom_index",
)
ATOM = (
    "atom_to_tokatom_idx",
    "atom_to_token_idx",
    "distogram_rep_atom_mask",
    "entity_mol_id",
    "is_dna",
    "is_ligand",
    "is_protein",
    "is_rna",
    "modified_res_mask",
    "mol_atom_index",
    "mol_id",
    "pae_rep_atom_mask",
    "plddt_m_rep_atom_mask",
    "ref_atom_name_chars",
    "ref_charge",
    "ref_element",
    "ref_mask",
    "ref_pos",
    "ref_space_uid",
)
MSA = ("msa", "msa_mask", "deletion_matrix", "deletion_value", "has_deletion")
TOKEN_PAIR = ("contact_map", "contact_map_mask", "token_bonds")
TEMPLATE_PAIR = ("rna_pred_distogram", "rna_pred_distogram_mask", "rna_pred_expdist")
TEMPLATE = ("template_coords", "template_coords_mask")
UNCHANGED = (
    "n_templates",
    "resolution",
    "prot_pair_num_alignments",
    "prot_paired_num_alignments",
    "prot_unpair_num_alignments",
    "prot_unpaired_num_alignments",
    "rna_pair_num_alignments",
    "rna_unpair_num_alignments",
    "rna_unpaired_num_alignments",
)
NATIVE_STABLE = (
    "abi_version",
    "ready",
    "bound",
    "warmed",
    "generation",
    "tokens",
    "atoms",
    "bind_calls",
    "warm_calls",
    "mem_generation",
    "scratch_releases",
    "scratch_bytes",
    "scratch_count",
    "canonical_payload_bytes",
    "device_weight_bytes",
    "derived_weight_bytes",
    "wf_count",
    "wh_count",
    "wlen_count",
    "pointer_fingerprint",
)


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_module(name: str, path: Path, expected: str) -> Any:
    require(digest(path) == expected, "Source changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot load helper")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def local(name: str) -> Any:
    return load_module(name.removesuffix(".py"), STUDY / "native_port" / name, PINS[name])


def cpu_tree(value: Any, torch: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone(memory_format=torch.preserve_format)
    if isinstance(value, dict):
        return {key: cpu_tree(item, torch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(item, torch) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item, torch) for item in value]
    require(
        value is None or type(value) in (int, str, float, bool),
        "Unsupported captured value",
    )
    return value


def device_tree(value: Any, torch: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cuda().contiguous()
    if isinstance(value, dict):
        return {key: device_tree(item, torch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(device_tree(item, torch) for item in value)
    if isinstance(value, list):
        return [device_tree(item, torch) for item in value]
    return value


def raw_inventory() -> dict[str, Any]:
    path = STUDY / "export/capture_log/features.A101.json"
    require(digest(path) == INVENTORY_SHA, "Retained full feature inventory changed")
    result: dict[str, Any] = json.loads(path.read_text())
    names = (
        *TOKEN,
        *ATOM,
        *MSA,
        *TOKEN_PAIR,
        *TEMPLATE_PAIR,
        *TEMPLATE,
        *UNCHANGED,
        "bond_mask",
    )
    require(
        len(names) == len(set(names)) == 52 and set(names) == set(result),
        "Crop rules incomplete",
    )
    return result


def crop_features(
    data: dict[str, Any], n: int, torch: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prefix crop by 52 named axes; preserve all columns, rows and category values."""
    expected = raw_inventory()
    f = data["input_feature_dict"]
    require(n in (128, 256) and set(f) == set(expected), "Raw feature field set changed")
    for name, spec in expected.items():
        value = f[name]
        require(
            type(value) is torch.Tensor and value.device.type == "cpu",
            "CPU features required",
        )
        require(
            list(value.shape) == spec["shape"] and str(value.dtype) == spec["dtype"],
            "Raw feature layout changed: " + name,
        )
    require(
        torch.equal(f["token_index"], torch.arange(1434)),
        "Token index semantics changed",
    )
    selected = torch.arange(n, dtype=torch.int64)
    mapping = f["atom_to_token_idx"]
    require(bool(((mapping >= 0) & (mapping < 1434)).all()), "Invalid original atom mapping")
    atoms = torch.nonzero(mapping < n, as_tuple=False).flatten()
    atom_inverse = torch.full((len(mapping),), -1, dtype=torch.int64)
    atom_inverse[atoms] = torch.arange(len(atoms))
    token_inverse = torch.full((1434,), -1, dtype=torch.int64)
    token_inverse[selected] = torch.arange(n)
    result: dict[str, Any] = {}
    for name in TOKEN:
        result[name] = f[name].index_select(0, selected).contiguous()
    for name in ATOM:
        result[name] = f[name].index_select(0, atoms).contiguous()
    for name in MSA:
        result[name] = f[name].index_select(1, selected).contiguous()
    for name in TOKEN_PAIR:
        result[name] = f[name].index_select(0, selected).index_select(1, selected).contiguous()
    for name in TEMPLATE_PAIR:
        result[name] = f[name].index_select(1, selected).index_select(2, selected).contiguous()
    for name in TEMPLATE:
        result[name] = f[name].index_select(1, selected).contiguous()
    for name in UNCHANGED:
        result[name] = f[name].clone()
    result["bond_mask"] = f["bond_mask"].index_select(0, atoms).index_select(1, atoms).contiguous()
    result["atom_to_token_idx"] = token_inverse[mapping[atoms]]
    frame = result["frame_atom_index"]
    require(bool(((frame >= -1) & (frame < len(mapping))).all()), "Invalid frame index")
    valid = frame >= 0
    remapped = frame.clone()
    remapped[valid] = atom_inverse[frame[valid]]
    require(bool((remapped[valid] >= 0).all()), "Crop removes a referenced frame atom")
    result["frame_atom_index"] = remapped
    require(
        len(torch.unique(result["atom_to_token_idx"])) == n,
        "Every token needs physical atoms",
    )
    counts = {
        "N_token": n,
        "N_atom": len(atoms),
        "N_asym": len(torch.unique(result["asym_id"])),
        "N_msa": len(result["msa"]),
    }
    for kind, short in (
        ("protein", "prot"),
        ("ligand", "lig"),
        ("dna", "dna"),
        ("rna", "rna"),
    ):
        mask = result["is_" + kind].bool()
        counts[f"N_{short}_atom"] = int(mask.sum())
        counts[f"N_{short}_token"] = len(torch.unique(result["atom_to_token_idx"][mask]))
    metadata = {"entity_poly_type", "sample_name", "sample_index"}
    require(
        set(data) == {"input_feature_dict", *counts, *metadata},
        "Top-level data fields changed",
    )
    output = {key: copy.deepcopy(data[key]) for key in metadata}
    output["input_feature_dict"] = result
    for key, count in counts.items():
        require(
            tuple(data[key].shape) == (1,) and data[key].dtype == torch.int64,
            "Count layout changed",
        )
        output[key] = torch.tensor([count], dtype=torch.int64)
    receipt = {
        "scope": "actual-derived prefix crop after complete original feature construction",
        "parent_tokens": 1434,
        "parent_atoms": 22712,
        "tokens": n,
        "atoms": len(atoms),
        "selected_token_indices": selected.tolist(),
        "selected_atom_indices": atoms.tolist(),
        "counts": counts,
        "retained_inventory_sha256": INVENTORY_SHA,
        "rules": {
            "token_axis0": TOKEN,
            "atom_axis0": ATOM,
            "msa_axis1": MSA,
            "token_pair_axes01": TOKEN_PAIR,
            "template_pair_axes12": TEMPLATE_PAIR,
            "template_axis1": TEMPLATE,
            "unchanged": UNCHANGED,
            "atom_pair_axes01": ["bond_mask"],
            "value_remaps": ["atom_to_token_idx", "frame_atom_index"],
        },
        "all_msa_rows_retained": True,
        "all_template_slots_and_categories_retained": True,
        "removed_frame_references": 0,
        "unknown_fields": [],
    }
    return output, receipt


def environment(source: Path) -> tuple[Any, Any, Any]:
    bundle = local("feature_bundle.py")
    sources = {
        str(path.relative_to(source)): digest(path)
        for path in sorted((source / "nucleo").rglob("*"))
        if path.is_file() and path.suffix in {".py", ".cpp", ".cu", ".h"}
    }
    sources["runner/predict_rna.py"] = digest(source / "runner/predict_rna.py")
    require(
        bundle.config_hash(sources)[1] == bundle.SOURCE_TREE_SHA,
        "Original source tree changed",
    )
    require(
        Path(os.environ.get("NUCLEO_KERNEL_CACHE", "")).resolve()
        != STUDY / "cycles/c03/layernorm_cache",
        "Do not point this environment at the frozen C03 cache",
    )
    require(importlib.metadata.version("torch") == "2.8.0+cu128", "Torch toolchain changed")
    require(importlib.metadata.version("triton") == "3.4.0", "Triton toolchain changed")
    for package in (
        "cuequivariance",
        "cuequivariance-torch",
        "cuequivariance-ops-cu12",
        "cuequivariance-ops-torch-cu12",
    ):
        require(importlib.metadata.version(package) == "0.9.1", "CuEq toolchain changed")
    for name, default in (
        ("CUEQ_TRIATTN_FALLBACK_THRESHOLD", "100"),
        ("CUEQ_TRIMUL_FALLBACK_THRESHOLD", "100"),
        ("NUCLEO_FORCE_TORCH_TRIMUL_N", "4096"),
    ):
        require(
            os.environ.get(name, default) == default,
            "Original backend policy changed: " + name,
        )
    sys.path.insert(0, str(source))
    torch = importlib.import_module("torch")
    torch.set_num_threads(4)
    ln = importlib.import_module("nucleo.model.layer_norm.layer_norm")
    adjacent = source / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"
    require(
        list(adjacent.parent.glob("fast_layer_norm_cuda_v2*.so")) == [adjacent]
        and digest(adjacent) == LN_SHA,
        "Exactly one pinned adjacent LayerNorm binary is required",
    )
    # The original loader supports this adjacent prebuilt binary. Populate its
    # module cache explicitly so an import failure cannot trigger JIT fallback.
    if ln._KERNEL is None:
        spec = importlib.util.spec_from_file_location(ln.NAME, adjacent)
        require(spec is not None and spec.loader is not None, "Cannot load adjacent LayerNorm")
        assert spec is not None and spec.loader is not None
        kernel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernel)
        assert kernel.__file__ is not None
        require(digest(Path(kernel.__file__)) == LN_SHA, "Loaded LayerNorm binary changed")
        setattr(ln, "_KERNEL", kernel)
    require(
        Path(ln.kernel().__file__).resolve() == adjacent.resolve()
        and digest(Path(ln.kernel().__file__)) == LN_SHA,
        "Unexpected cached LayerNorm module",
    )
    support = load_module("denoiser_support", STUDY / "cycles/c03/production_probe.py", SUPPORT_SHA)
    return torch, bundle, support


class EntryCaptured(BaseException):
    pass


def capture(args: argparse.Namespace, report: dict[str, Any]) -> None:
    # No CUDA operations or model construction until the CPU crop is proven.
    bundle = local("feature_bundle.py")
    require(digest(args.preflight) == args.preflight_sha256, "Preflight receipt changed")
    preflight = json.loads(args.preflight.read_text())
    require(
        preflight["status"] == "actual_cpu_features_preflight_passed",
        "No actual raw features",
    )
    raw_path = args.preflight.parent / "raw_cpu_features.pt"
    require(digest(raw_path) == preflight["payload_sha256"], "Raw feature payload changed")
    require(
        preflight["source_tree_sha256"] == bundle.SOURCE_TREE_SHA,
        "Feature source changed",
    )
    require(
        preflight["checkpoint_sha256"] == bundle.CHECKPOINT_SHA,
        "Feature checkpoint changed",
    )
    torch = importlib.import_module("torch")
    raw = torch.load(raw_path, map_location="cpu", weights_only=True, mmap=True)
    require(raw["schema"] == "nucleo_cpu_feature_preflight_v1", "Raw feature schema changed")
    require(
        bundle.feature_inventory(raw["data"]) == preflight["inventory"],
        "Raw inventory differs",
    )
    data, crop_receipt = crop_features(raw["data"], args.tokens, torch)
    crop_receipt["data_inventory"] = bundle.feature_inventory(data)
    crop_receipt["preflight_sha256"] = args.preflight_sha256
    crop_receipt["raw_payload_sha256"] = preflight["payload_sha256"]
    save(args.output / "crop.json", crop_receipt)
    del raw
    torch, bundle, support = environment(args.source)
    cfg = copy.deepcopy(preflight["per_target_config"])
    require(
        bundle.config_hash(cfg)[1] == preflight["per_target_config_sha256"],
        "Resolved config changed",
    )
    require(
        cfg["skip_amp"]["sample_diffusion"] is True,
        "Parent diffusion must be FP32 including cache",
    )
    require(
        cfg["model"]["N_cycle"] == 10 and cfg["sample_diffusion"]["N_sample"] == 1,
        "Expected original10 recycles and sample1",
    )
    require(not cfg.get("inference_dropout", False), "Dropout capture is unsupported")
    require(
        cfg["data"]["template"]["atom_template_inject_mode"] == "input",
        "Template mode changed",
    )
    # Keep the resolved N1434 config; do not re-run crop-dependent config mutation.
    report["parent_resolved_config"] = copy.deepcopy(cfg)
    cfg["dump_dir"] = str(args.output / "original_runner")
    ConfigDict = importlib.import_module("ml_collections").ConfigDict
    original = importlib.import_module("runner.predict_rna")
    require(
        digest(Path(cfg["load_checkpoint_dir"]) / (cfg["model_name"] + ".pt"))
        == bundle.CHECKPOINT_SHA,
        "Original checkpoint changed",
    )
    runner = original.NucleoInferenceRunner(ConfigDict(cfg))
    require(
        not runner.model.training and runner.model.N_cycle == 10,
        "Original inference mode changed",
    )
    guard = support.DeviceGuard()
    previous = sys.getprofile()
    trunk: dict[str, Any] = {}
    entry: dict[str, Any] = {}
    calls = 0
    code = type(runner.model).get_pairformer_output.__code__

    def observe(frame: FrameType, event: str, value: Any) -> None:
        if previous is not None:
            previous(frame, event, value)
        if frame.f_code is code and event == "return":
            require(not trunk and frame.f_locals["N_cycle"] == 10, "Unexpected trunk return")
            require(
                isinstance(value, tuple) and len(value) == 3,
                "Trunk failed before return",
            )
            trunk.update(zip(("s_inputs", "s_trunk", "z_trunk"), cpu_tree(value, torch)))

    def recycled(_module: Any, _inputs: Any, _output: Any) -> None:
        nonlocal calls
        calls += 1

    def first_entry(module: Any, positional: Any, keywords: Any) -> None:
        require(
            calls == 10 and set(trunk) == {"s_inputs", "s_trunk", "z_trunk"},
            "Capture did not execute all configured original recycles",
        )
        require(not torch.is_autocast_enabled("cuda"), "Denoiser entry is not FP32")
        bound = inspect.signature(module.forward).bind(*positional, **keywords)
        bound.apply_defaults()
        values = dict(bound.arguments)
        for key in (
            "x_noisy",
            "t_hat_noise_level",
            "s_inputs",
            "s_trunk",
            "z_trunk",
            "pair_z",
            "p_lm",
            "c_l",
        ):
            if values[key] is not None:
                require(values[key].dtype == torch.float32, "Non-FP32 entry/cache: " + key)
        require(
            bool(values["enable_efficient_fusion"]) == bool(cfg["enable_efficient_fusion"]),
            "Actual fusion setting differs",
        )
        require(
            (values["pair_z"] is not None) == bool(cfg["enable_diffusion_shared_vars_cache"]),
            "Actual shared cache differs",
        )
        entry.update(cpu_tree(values, torch))
        raise EntryCaptured()

    hooks = [
        runner.model.pairformer_stack.register_forward_hook(recycled),
        runner.model.diffusion_module.register_forward_pre_hook(first_entry, with_kwargs=True),
    ]
    try:
        guard.check()
        original.seed_everything(101, cfg["deterministic"])
        before = bundle.rng_snapshot(torch, np)
        sys.setprofile(observe)
        try:
            runner.predict(data)
            raise RuntimeError("Original forward returned without a denoiser entry")
        except EntryCaptured:
            pass
        finally:
            sys.setprofile(previous)
        guard.check()
        payload = {
            "schema": "nucleo_actual_derived_denoiser_entry_v1",
            "entry": entry,
            "trunk_before_cache": trunk,
            "entry_rng": before,
            "first_denoiser_rng": bundle.rng_snapshot(torch, np),
        }
        torch.save(payload, args.output / "entry.pt")
        report.update(
            {
                "status": "captured",
                "scope": "actual-derived crop original forward",
                "crop": crop_receipt,
                "crop_sha256": digest(args.output / "crop.json"),
                "payload_sha256": digest(args.output / "entry.pt"),
                "payload_bytes": (args.output / "entry.pt").stat().st_size,
                "resolved_config": bundle.plain(runner.configs),
                "model_config": bundle.plain(runner.model.configs),
                "recycles_executed": calls,
                "sampler_replaced": False,
                "denoiser_forward_executed": False,
                "entry_ordinal": 1,
                "seed_protocol": (
                    "Original seed_everything(101) immediately before this derived crop forward; "
                    "not parent RNG replay"
                ),
                "input_inventory": bundle.feature_inventory(payload),
                "source_tree_sha256": bundle.SOURCE_TREE_SHA,
                "checkpoint_sha256": bundle.CHECKPOINT_SHA,
                "environment": bundle.numerical_environment(torch, np),
                "device_guard": guard.receipt(),
            }
        )
    finally:
        sys.setprofile(previous)
        for hook in hooks:
            hook.remove()
        guard.close()


def equal_bytes(left: Any, right: Any, torch: Any) -> bool:
    return bool(
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(
            left.detach().cpu().contiguous().view(torch.uint8),
            right.detach().cpu().contiguous().view(torch.uint8),
        )
    )


def error(support: Any, left: Any, right: Any, torch: Any) -> dict[str, Any]:
    row: dict[str, Any] = support.errors(left, right)
    row["passed"] = bool(
        row["finite"]
        and row["relative_rms"] <= LIMITS["relative_rms"]
        and row["scaled_max"] <= LIMITS["scaled_max"]
    )
    row["bitwise_equal"] = equal_bytes(left, right, torch)
    return row


def tensor_sha(value: Any, torch: Any) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def original_model(
    index: Path, payload: Path, config: dict[str, Any], torch: Any
) -> tuple[Any, dict[str, Any], Any]:
    exporter = local("export_diffusion.py")
    adapter = local("denoiser_adapter.py")
    require(
        digest(index) == adapter.INDEX_SHA and digest(payload) == adapter.PAYLOAD_SHA,
        "Canonical diffusion export changed",
    )
    ledger = json.loads(index.read_text())
    records = {row["name"]: row for row in ledger["records"]}
    source_rows = {row["key"]: row for row in ledger["source_tensors"]}
    flat: Any = np.memmap(payload, mode="r", dtype="<f4")
    arrays = {
        name: flat[
            row["offset_bytes"] // 4 : (row["offset_bytes"] + row["length_bytes"]) // 4
        ].reshape(row["shape"])
        for name, row in records.items()
    }
    state: dict[str, Any] = {}
    for name, row in records.items():
        require(
            hashlib.sha256(arrays[name].tobytes()).hexdigest() == row["sha256"],
            "Canonical record changed: " + name,
        )
    for operation in exporter.build_plan():
        outputs = tuple(arrays[name] for name in operation.targets)
        inputs = exporter.inverse(operation, outputs)
        for name, array in zip(operation.sources, inputs, strict=True):
            contiguous = np.array(array, dtype="<f4", order="C", copy=True)
            row = source_rows[name]
            require(
                list(contiguous.shape) == row["shape"]
                and hashlib.sha256(contiguous.tobytes()).hexdigest() == row["sha256"],
                "Inverse checkpoint proof failed: " + name,
            )
            state[name.removeprefix("diffusion_module.")] = torch.from_numpy(contiguous)
    require(len(state) == 769, "Diffusion checkpoint source coverage changed")
    path = STUDY / "native_port/checkpoint_config.json"
    require(digest(path) == PINS[path.name], "Checkpoint architecture config changed")
    flags = json.loads(path.read_text())["nucleo_config"]["flags"]
    for name, value in flags.items():
        if name.startswith("model.diffusion_module."):
            parts = name.removeprefix("model.diffusion_module.").split(".")
            target = config
            for part in parts[:-1]:
                target = target[part]
            require(
                target[parts[-1]] == value,
                "Resolved diffusion architecture differs from checkpoint",
            )
    cls = importlib.import_module("nucleo.model.modules.diffusion").DiffusionModule
    with torch.device("cpu"):
        model = cls(**config)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().cuda()
    for name, value in model.state_dict().items():
        require(
            value.dtype == torch.float32
            and tensor_sha(value, torch) == source_rows["diffusion_module." + name]["sha256"],
            "Original resident checkpoint tensor changed: " + name,
        )
    return model, ledger, arrays


def native_proof(
    native: Any, layout: Any, ledger: dict[str, Any], arrays: Any, torch: Any
) -> dict[str, Any]:
    cudart = ctypes.CDLL("libcudart.so.12")
    d2d = cudart.cudaMemcpyAsync
    d2d.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    d2d.restype = ctypes.c_int

    def inspect_tensor(name: str, expected: Any) -> dict[str, Any]:
        ptr, count, kind, generation = native.view(name)
        dtype = torch.int32 if np.asarray(expected).dtype == np.int32 else torch.float32
        require(
            ptr != 0
            and count == np.asarray(expected).size
            and kind == (2 if dtype == torch.int32 else 1)
            and generation == native.generation,
            "Bad native descriptor: " + name,
        )
        observed = torch.empty(count, device="cuda", dtype=dtype)
        require(d2d(observed.data_ptr(), ptr, count * 4, 3, 1) == 0, "Audit D2D failed")
        native.synchronize()
        actual = observed.cpu().numpy().tobytes()
        wanted = np.ascontiguousarray(expected).tobytes()
        require(actual == wanted, "Native retained operand differs: " + name)
        return {
            "name": name,
            "elements": count,
            "dtype_code": kind,
            "generation": generation,
            "sha256": hashlib.sha256(actual).hexdigest(),
            "bitwise_equal": True,
        }

    operands = [inspect_tensor(row["name"], arrays[row["name"]]) for row in ledger["records"]]
    maps = {
        "flat_to_dense": "nucleo.flatToDense",
        "dense_to_flat": "batch.queriesToTokenAtoms.indices",
        "q_to_dense": "batch.tokenAtomsToQueries.indices",
        "k_to_query": "batch.queriesToKeys.indices",
        "q_to_token": "batch.tokensToQueries.indices",
        "k_to_token": "batch.tokensToKeys.indices",
        "q_presence": "batch.tokenAtomsToQueries.mask",
        "k_presence": "batch.queriesToKeys.mask",
        "dense_presence": "nucleo.physicalPresence",
    }
    gathers = [inspect_tensor(name, getattr(layout, key)) for key, name in maps.items()]
    gathers += [
        inspect_tensor("batch.predDenseAtomMask", layout.dense_presence),
        inspect_tensor("nucleo.sequenceMask", np.ones(layout.tokens, dtype=np.float32)),
    ]
    reference = np.concatenate(
        [
            arrays["atomReference." + name].reshape(-1, 128)
            for name in ("embedRefMask", "embedRefElement", "embedRefAtomName")
        ]
    )
    derived = [
        inspect_tensor("nucleo.reference.features", reference),
        inspect_tensor(
            "diffusion.transformer.pairInputLayerNormScale",
            np.ones(128, dtype=np.float32),
        ),
    ]
    for sb in range(6):
        group = f"diffusion.transformer.superBlocks.{sb}"
        pieces = []
        for block in range(4):
            name = f"{group}.blocks.{block}"
            # Match the admitted derived FP32 multiply on device, not host extended precision.
            scale = torch.from_numpy(
                np.array(arrays[name + ".pairInputLayerNormScale"], copy=True)
            ).cuda()
            projection = torch.from_numpy(
                np.array(arrays[name + ".pairLogitsProjection"], copy=True)
            ).cuda()
            pieces.append((scale.reshape(128, 1) * projection.reshape(128, 16)).cpu().numpy())
            del scale, projection
        derived.append(
            inspect_tensor(group + ".pairLogitsProjection", np.concatenate(pieces, axis=1))
        )
    return {
        "canonical_records": operands,
        "canonical_count": len(operands),
        "gathers": gathers,
        "derived_copies_and_pair_folds": derived,
        "all_bitwise_equal": True,
        "scope": (
            "All 737 canonical tensors; 9 maps plus 2 masks; reference concatenate "
            "and 6 FP32 pair folds. Other native adaptive-LN folds remain derived "
            "arithmetic tested by output parity."
        ),
    }


def observe_boundaries(
    model: Any, kwargs: dict[str, Any], torch: Any, support: Any, output: Path
) -> dict[str, Any]:
    wanted = {
        "diffusion_conditioning",
        "atom_attention_encoder",
        "linear_no_bias_s",
        "diffusion_transformer",
        "layernorm_a",
        "atom_attention_decoder",
    }
    modules = {
        name: module
        for name, module in model.named_modules()
        if name in wanted or type(module).__name__ == "DiffusionTransformerBlock"
    }
    require(len(modules) == 36, "Original diffusion module boundary count changed")
    captured: dict[str, Any] = {}
    handles = []

    def hook(name: str, block: bool) -> Any:
        def record(_module: Any, _inputs: Any, result: Any) -> None:
            require(name not in captured, "A module boundary executed more than once")
            captured[name] = cpu_tree(result[0] if block else result, torch)

        return record

    plain = model(**kwargs).detach().cpu()
    try:
        for name, module in modules.items():
            handles.append(
                module.register_forward_hook(
                    hook(name, type(module).__name__ == "DiffusionTransformerBlock")
                )
            )
        observed = model(**kwargs).detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
    require(
        equal_bytes(plain, observed, torch),
        "Original boundary observation changed output",
    )
    require(set(captured) == set(modules), "Missed original module boundary")
    torch.save(captured, output / "original_boundaries.pt")
    return {
        "count": len(captured),
        "names": list(captured),
        "observed_vs_plain_bitwise_equal": True,
        "final": error(support, plain, observed, torch),
        "payload_sha256": digest(output / "original_boundaries.pt"),
        "scope": (
            "Original module hooks only; native internal boundaries are not exposed by this ABI."
        ),
    }


def read_entry(
    args: argparse.Namespace, bundle: Any, torch: Any, report: dict[str, Any]
) -> tuple[Any, Any]:
    path = args.entry / "result.json"
    require(digest(path) == args.entry_sha256, "Entry receipt changed")
    receipt = json.loads(path.read_text())
    require(
        receipt["status"] == "captured"
        and receipt["schema"] == "nucleo_denoiser_capture_v1"
        and receipt["recycles_executed"] == 10
        and receipt["entry_ordinal"] == 1
        and receipt["sampler_replaced"] is False
        and receipt["denoiser_forward_executed"] is False,
        "Entry is not the declared original-derived crop forward",
    )
    require(
        receipt["source_tree_sha256"] == bundle.SOURCE_TREE_SHA
        and receipt["checkpoint_sha256"] == bundle.CHECKPOINT_SHA,
        "Entry source/checkpoint changed",
    )
    require(
        receipt["helper_sha256"] == CAPTURE_HELPER_SHA
        and digest(STUDY / "native_port/compare_denoiser.py") == CAPTURE_HELPER_SHA,
        "Entry capture helper differs",
    )
    require(
        receipt["crop"]["tokens"] == args.tokens
        and receipt["crop"]["unknown_fields"] == []
        and digest(args.entry / "crop.json") == receipt["crop_sha256"],
        "Crop proof changed",
    )
    require(
        receipt["resolved_config"]["skip_amp"]["sample_diffusion"] is True,
        "Refuse a BF16-prepared cache widened after capture",
    )
    payload = args.entry / "entry.pt"
    require(digest(payload) == receipt["payload_sha256"], "Actual entry payload changed")
    saved = torch.load(payload, map_location="cpu", weights_only=True, mmap=True)
    require(
        saved["schema"] == "nucleo_actual_derived_denoiser_entry_v1",
        "Wrong entry schema",
    )
    require(
        bundle.feature_inventory(saved) == receipt["input_inventory"],
        "Entry inventory changed",
    )
    actual = saved["entry"]
    expected = {
        "x_noisy",
        "t_hat_noise_level",
        "input_feature_dict",
        "s_inputs",
        "s_trunk",
        "z_trunk",
        "pair_z",
        "p_lm",
        "c_l",
        "inplace_safe",
        "chunk_size",
        "use_conditioning",
        "enable_efficient_fusion",
    }
    require(
        set(actual) == expected and actual["use_conditioning"] is True,
        "Unsupported denoiser arguments",
    )
    require(
        actual["input_feature_dict"]["atom_template_inject_mode"] == "input",
        "Unsupported template mode",
    )
    for key in (
        "x_noisy",
        "t_hat_noise_level",
        "s_inputs",
        "s_trunk",
        "pair_z",
        "p_lm",
        "c_l",
    ):
        if actual[key] is not None:
            require(
                actual[key].dtype == torch.float32,
                "Entry/cache was not captured in FP32: " + key,
            )
    require(
        tuple(actual["x_noisy"].shape) == (1, receipt["crop"]["atoms"], 3)
        and tuple(actual["t_hat_noise_level"].shape) == (1,),
        "First seam supports sample1 only",
    )
    require(
        bool(torch.isfinite(actual["x_noisy"]).all())
        and bool(torch.isfinite(actual["t_hat_noise_level"]).all())
        and float(actual["t_hat_noise_level"][0]) > 0,
        "Invalid actual noise input",
    )
    report["entry_provenance"] = {
        "receipt_sha256": args.entry_sha256,
        "payload_sha256": receipt["payload_sha256"],
        "crop_sha256": receipt["crop_sha256"],
        "scope": receipt["scope"],
        "seed_protocol": receipt["seed_protocol"],
        "resolved_config": receipt["resolved_config"],
        "captured_shared_cache": actual["pair_z"] is not None,
        "captured_efficient_fusion": actual["enable_efficient_fusion"],
    }
    return saved, receipt


def compare(args: argparse.Namespace, report: dict[str, Any]) -> None:
    torch, bundle, support = environment(args.source)
    saved, receipt = read_entry(args, bundle, torch, report)
    baseline = load_module(
        "denoiser_resource_helpers",
        STUDY / "cycles/c08/compare_original.py",
        BASELINE_SHA,
    )
    require(
        digest(STUDY / "manifest.json") == support.MANIFEST_SHA
        and json.loads((STUDY / "manifest.json").read_text())["tolerances"]["strict"] == LIMITS,
        "Parent strict numerical gates changed",
    )
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8, 9),
        "Expected the audited single sm89 GPU",
    )
    torch.cuda.set_device(0)
    torch.cuda.set_stream(torch.cuda.default_stream())
    captured_env = receipt["environment"]
    torch.backends.cuda.matmul.allow_tf32 = captured_env["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = captured_env["cudnn_tf32"]
    require(not torch.is_autocast_enabled("cuda"), "FP32 comparison forbids AMP")
    report["environment"] = bundle.numerical_environment(torch, np)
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
        all(report["environment"][key] == captured_env[key] for key in numerical_keys),
        "Numerical environment differs from actual capture",
    )
    guard = support.DeviceGuard()
    native: Any = None
    try:
        with torch.no_grad():
            report["model_initialization"] = {
                "device": "cpu",
                "checkpoint_load": {"strict": True, "assign": True},
                "generated_parameter_values_used": False,
                "cpu_torch_rng_sha256_before": tensor_sha(torch.get_rng_state(), torch),
                "rng_policy": (
                    "Original CPU construction may advance setup RNG streams. Generated "
                    "parameter values are replaced by canonical checkpoint tensors. This "
                    "fixed-input comparison reuses captured x/sigma; it is not sampler RNG "
                    "replay. The existing RNG-invariance baseline starts after setup."
                ),
            }
            model, ledger, arrays = original_model(
                args.index,
                args.weights,
                receipt["model_config"]["model"]["diffusion_module"],
                torch,
            )
            report["model_initialization"].update(
                cpu_torch_rng_sha256_after=tensor_sha(torch.get_rng_state(), torch),
                resident_checkpoint_tensors_verified=769,
            )
            guard.check()
            entry = device_tree(saved["entry"], torch)
            trunk = saved["trunk_before_cache"]
            require(
                equal_bytes(saved["entry"]["s_inputs"], trunk["s_inputs"].float(), torch)
                and equal_bytes(saved["entry"]["s_trunk"], trunk["s_trunk"].float(), torch),
                "Actual sampler entry differs from retained original trunk states",
            )
            z = trunk["z_trunk"].float().contiguous().cuda()
            require(
                tuple(z.shape) == (args.tokens, args.tokens, 128),
                "Retained pair shape changed",
            )
            # Retain every original entry feature. Explicitly widen native numeric views.
            f = entry["input_feature_dict"]
            feat = {
                "s_inputs": entry["s_inputs"],
                "s_trunk": entry["s_trunk"],
                "z_trunk": z,
                "relp": f["relp"].float().contiguous(),
                "ref_pos": f["ref_pos"].float().contiguous(),
                "ref_charge": f["ref_charge"].float().contiguous(),
                "ref_mask": f["ref_mask"].float().contiguous(),
                "ref_element": f["ref_element"].float().contiguous(),
                "ref_name": f["ref_atom_name_chars"].float().contiguous(),
                "d_lm": f["d_lm"].float().contiguous(),
                "v_lm": f["v_lm"].float().contiguous(),
                "pad_mask": f["pad_info"]["mask_trunked"].unsqueeze(-1).float().contiguous(),
            }
            x = entry["x_noisy"].squeeze(0).contiguous()
            sigma = entry["t_hat_noise_level"].contiguous()
            output = torch.empty_like(x)
            original_x = x.clone()
            original_sigma = sigma.clone()
            changed_x = x.flip(0).contiguous()
            changed_sigma = (sigma * 0.75).contiguous()
            require(
                not equal_bytes(original_x, changed_x, torch)
                and not equal_bytes(original_sigma, changed_sigma, torch),
                "Changed controls are identical",
            )
            entry["x_noisy"], entry["t_hat_noise_level"] = x.unsqueeze(0), sigma
            uncached = dict(entry, z_trunk=z, pair_z=None, p_lm=None, c_l=None)
            adapter = local("denoiser_adapter.py")
            native = adapter.NativeDenoiser(
                library=args.library,
                build_receipt=args.build_receipt,
                expected_build_sha256=args.build_sha256,
                weights=args.weights,
                index=args.index,
                stream=1,
            )
            report["native_build"] = {
                "receipt_sha256": args.build_sha256,
                "library_sha256": digest(args.library),
                "weights_sha256": adapter.PAYLOAD_SHA,
                "index_sha256": adapter.INDEX_SHA,
                "adapter_sha256": PINS["denoiser_adapter.py"],
            }
            maps = saved["entry"]["input_feature_dict"]
            layout = native.bind(
                features=feat,
                atom_to_token=maps["atom_to_token_idx"].numpy(),
                atom_to_slot=maps["atom_to_tokatom_idx"].numpy(),
                tokens=args.tokens,
                generation=1,
            )
            report["layout"] = layout.inventory()
            report["native_created_bound"] = native.stats()
            require(native.stats()["wh_count"] == 0, "Native FP16 mirrors are forbidden")
            report["construction_and_operand_proof"] = native_proof(
                native, layout, ledger, arrays, torch
            )
            native.warm(x, sigma, output)
            report["native_warmed"] = native.stats()
            # Warm may create weight-only folds but must never alter canonical stored operands.
            report["post_warm_operand_proof"] = native_proof(native, layout, ledger, arrays, torch)
            report["boundaries"] = observe_boundaries(model, uncached, torch, support, args.output)
            original_identity = baseline.forward_token([model])
            parameters = [
                (name, value.data_ptr(), value._version, str(value.dtype))
                for name, value in model.state_dict().items()
            ]
            input_signature = {key: adapter.signature(value) for key, value in feat.items()}
            initial_rng = bundle.rng_snapshot(torch, np)
            numerical_pass = True
            original_outputs: dict[str, Any] = {}
            report["panels"] = []

            def reset(which: str) -> None:
                x.copy_(changed_x if which == "changed_coordinates" else original_x)
                sigma.copy_(changed_sigma if which == "changed_sigma" else original_sigma)
                output.zero_()

            def dispatch(arm: str) -> Any:
                if arm == "native_uncached":
                    native.step(x, sigma, output)
                    return output.unsqueeze(0)
                return model(**(entry if arm == "original_captured_cache" else uncached))

            arms = ("original_captured_cache", "original_uncached", "native_uncached")
            for panel in (
                "original",
                "changed_coordinates",
                "changed_sigma",
                "original_reset",
            ):
                observations: dict[str, Any] = {}
                controls: dict[str, Any] = {}
                for arm in arms:
                    reset(panel)
                    torch.cuda.synchronize()
                    observations[arm] = dispatch(arm).detach().cpu()
                    native.synchronize()
                    if panel == "original":
                        original_outputs[arm] = observations[arm]
                    elif panel == "original_reset":
                        controls[arm + "_reset_bitwise"] = equal_bytes(
                            original_outputs[arm], observations[arm], torch
                        )
                        require(
                            controls[arm + "_reset_bitwise"],
                            "Original input reset changed output",
                        )
                    else:
                        controls[arm + "_changed_differs"] = not equal_bytes(
                            original_outputs[arm], observations[arm], torch
                        )
                        require(
                            controls[arm + "_changed_differs"],
                            "Changed input or sigma was stale",
                        )
                cache_control = error(
                    support,
                    observations["original_captured_cache"],
                    observations["original_uncached"],
                    torch,
                )
                native_control = error(
                    support,
                    observations["original_uncached"],
                    observations["native_uncached"],
                    torch,
                )
                direct_control = error(
                    support,
                    observations["original_captured_cache"],
                    observations["native_uncached"],
                    torch,
                )
                row = {
                    "panel": panel,
                    "original_cached_vs_uncached": cache_control,
                    "original_uncached_vs_native": native_control,
                    "original_captured_cache_vs_native": direct_control,
                    "controls": controls,
                }
                report["panels"].append(row)
                numerical_pass &= (
                    cache_control["passed"]
                    and native_control["passed"]
                    and direct_control["passed"]
                )
                if panel == "original":
                    torch.save(observations, args.output / "original_panel_outputs.pt")
                del observations
                guard.check()
                save(args.output / "result.json", report)
            report["equivalent"] = bool(numerical_pass)
            if not numerical_pass:
                report["status"] = "numerical_failure"
                report["timings"] = []
                return
            # Discard obsolete control outputs; dispatch return values are always discarded below.
            del original_outputs
            reset("original")
            measured = ("original_uncached", "native_uncached")
            event_pairs = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(12)
            ]
            for start, end in event_pairs:
                start.record()
                end.record()
            for _ in range(3):
                for arm in measured:
                    reset("original")
                    dispatch(arm)
            native.synchronize()
            torch.cuda.synchronize()
            native_frozen = {key: native.stats()[key] for key in NATIVE_STABLE}
            allocator_frozen = baseline.allocator_token()
            require(
                allocator_frozen["num_alloc_retries"] == 0 and allocator_frozen["num_ooms"] == 0,
                "Allocator retry/OOM occurred before timing admission",
            )
            report["frozen_resources"] = {
                "native": native_frozen,
                "allocator": allocator_frozen,
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
            }
            report["resource_checks"] = []

            def barrier(label: str) -> None:
                native.synchronize()
                torch.cuda.synchronize()
                guard.check()
                stats = native.stats()
                current_native = {key: stats[key] for key in NATIVE_STABLE}
                current_allocator = baseline.allocator_token()
                report["resource_checks"].append(
                    {
                        "label": label,
                        "native": stats,
                        "allocator": current_allocator,
                        "previous_allocator": allocator_frozen,
                    }
                )
                require(
                    current_native == native_frozen,
                    "Native allocation/weight/pointer token changed",
                )
                require(
                    current_allocator == allocator_frozen,
                    "Torch device allocation counters changed",
                )
                require(
                    stats["preparation_calls"] == 2 * stats["warm_calls"] + stats["step_calls"],
                    "Native uncached preparation was omitted or duplicated",
                )
                require(
                    baseline.forward_token([model]) == original_identity,
                    "Original forwards or hooks changed",
                )
                require(
                    [
                        (name, value.data_ptr(), value._version, str(value.dtype))
                        for name, value in model.state_dict().items()
                    ]
                    == parameters,
                    "Original checkpoint storage changed",
                )
                require(
                    {key: adapter.signature(value) for key, value in feat.items()}
                    == input_signature,
                    "Bound input feature was mutated",
                )
                require(
                    bundle.same_rng(initial_rng, bundle.rng_snapshot(torch, np), torch),
                    "Denoiser comparison consumed RNG",
                )

            # Separate resident trace is an admission gate BEFORE the paired timings.
            reset("original")
            barrier("before_trace")
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as profiler:
                for arm in measured:
                    reset("original")
                    torch.cuda.synchronize()
                    with torch.profiler.record_function("cycle_measured_" + arm):
                        dispatch(arm)
                        torch.cuda.synchronize()
            profiler.export_chrome_trace(str(args.output / "trace.json"))
            report["trace"] = baseline.trace_audit(args.output / "trace.json")
            barrier("after_trace")
            require(report["trace"]["passed"], "Resident trace gate failed")
            report["timings"] = []
            event_index = 0
            for round_index in range(6):
                order = measured if round_index % 2 == 0 else tuple(reversed(measured))
                timing_row: dict[str, Any] = {
                    "round": round_index,
                    "order": list(order),
                    "gpu_ms": {},
                    "wall_ms": {},
                }
                for arm in order:
                    reset("original")
                    barrier("before_timing_" + arm)
                    start, end = event_pairs[event_index]
                    event_index += 1
                    before = time.perf_counter()
                    start.record()
                    dispatch(arm)
                    end.record()
                    end.synchronize()
                    timing_row["wall_ms"][arm] = (time.perf_counter() - before) * 1000
                    timing_row["gpu_ms"][arm] = start.elapsed_time(end)
                    barrier("after_timing_" + arm)
                report["timings"].append(timing_row)
                save(args.output / "result.json", report)
            ratios = [
                row["gpu_ms"]["original_uncached"] / row["gpu_ms"]["native_uncached"]
                for row in report["timings"]
            ]
            report["summary"] = {
                "paired_speed_ratio": statistics.median(ratios),
                "median_gpu_ms": {
                    arm: statistics.median(row["gpu_ms"][arm] for row in report["timings"])
                    for arm in measured
                },
                "scope": (
                    "Both uncached; preparation inside each operation. Cached production denoiser "
                    "and whole-fold performance are not measured."
                ),
            }
            report["status"] = "completed"
    finally:
        report["device_guard"] = guard.receipt()
        try:
            if native is not None:
                report["native_final"] = native.stats()
                native.close()
        finally:
            guard.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("capture", "compare"):
        command = sub.add_parser(mode)
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--tokens", type=int, choices=(128, 256), required=True)
        command.add_argument("--output", type=Path, required=True)
        if mode == "capture":
            command.add_argument("--preflight", type=Path, required=True)
            command.add_argument("--preflight-sha256", required=True)
        else:
            command.add_argument("--entry", type=Path, required=True)
            command.add_argument("--entry-sha256", required=True)
            command.add_argument("--library", type=Path, required=True)
            command.add_argument("--build-receipt", type=Path, required=True)
            command.add_argument("--build-sha256", required=True)
            command.add_argument("--weights", type=Path, required=True)
            command.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new output directory")
    args.output.mkdir(parents=True)
    sys.path.insert(0, str(STUDY / "native_port"))
    local("flat_layout.py")
    report: dict[str, Any] = {
        "schema": "nucleo_denoiser_" + args.mode + "_v1",
        "status": "running",
        "helper_sha256": digest(Path(__file__)),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "limits": LIMITS,
        "whole_fold_performance": False,
    }
    require(
        os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID") == "PCI_BUS_ID",
        "Use the original runner's PCI_BUS_ID device order",
    )
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    report["original_layernorm"] = {
        "path": str(args.source / "nucleo/model/layer_norm/fast_layer_norm_cuda_v2.so"),
        "sha256": LN_SHA,
        "loading": "explicit adjacent prebuilt into original loader module cache",
        "python_source_changed": False,
        "compile_fallback": False,
    }
    try:
        (capture if args.mode == "capture" else compare)(args, report)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        save(args.output / "result.json", report)
    print(
        json.dumps(
            {key: report.get(key) for key in ("status", "equivalent", "error", "summary")},
            indent=2,
        )
    )
    return 0 if report["status"] in ("captured", "completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
