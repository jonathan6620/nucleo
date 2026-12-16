"""C13: prepare only original single-transition linear weights for BF16 inference.

Load the unchanged FP32 checkpoint into CPU eval modules first. This deliberately
changes parameter storage, never forward methods; retain the FP32 CPU checkpoint
and reload it into fresh modules for training or another precision policy.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SOURCE_PINS = {
    "nucleo.model.modules.pairformer": (
        "e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544"
    ),
    "nucleo.model.modules.primitives": (
        "1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef"
    ),
}
FUNCTION_PINS = {
    "PairformerBlock.forward": "cf14522f553bfab5385426b8c6655f0174f919264c02c42413008f757e52b27e",
    "Transition.forward": "8bf592e8dc43e67781d9163110be8917135e0272c73a65c9760f243a698273c2",
    "Linear.forward": "478863724045920f9322430c4ae65a8d6dbfca47db3f542d4643b9662f266901",
}
WEIGHT_SHAPES = {
    "single_transition.linear_no_bias_a.weight": (1536, 384),
    "single_transition.linear_no_bias_b.weight": (1536, 384),
    "single_transition.linear_no_bias.weight": (384, 1536),
}
SCHEMA = "nucleo_c13_single_transition_bf16_v1"
FP32_BYTES_PER_BLOCK = 12_283_392
SELECTED_FP32_BYTES_PER_BLOCK = 7_077_888
SELECTED_BF16_BYTES_PER_BLOCK = 3_538_944
AMP_RAW_BYTES_PER_BLOCK = 5_411_584


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"C13: {message}")


def _sources() -> tuple[Any, Any, Any]:
    torch = importlib.import_module("torch")
    _require(torch.__version__ == "2.8.0+cu128", "use the frozen Torch 2.8.0+cu128 environment")
    modules = {name: importlib.import_module(name) for name in SOURCE_PINS}
    for name, module in modules.items():
        source_file = module.__file__
        if source_file is None:
            raise RuntimeError(f"C13: missing source for {name}")
        actual = hashlib.sha256(Path(source_file).read_bytes()).hexdigest()
        _require(actual == SOURCE_PINS[name], f"source mismatch for {name}: {actual}")
    pairformer = modules["nucleo.model.modules.pairformer"]
    primitives = modules["nucleo.model.modules.primitives"]
    for cls in (pairformer.PairformerBlock, primitives.Transition, primitives.Linear):
        key = f"{cls.__name__}.forward"
        actual = hashlib.sha256(inspect.getsource(cls.forward).encode()).hexdigest()
        _require(actual == FUNCTION_PINS[key], f"forward source mismatch: {key}")
    return torch, pairformer, primitives


def _inspect_blocks(
    blocks: Sequence[Any], *, prepared: bool
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    torch, pairformer, primitives = _sources()
    _require(bool(blocks), "supply distinct, loaded Pairformer blocks")
    module_ids: set[int] = set()
    parameter_ids: set[int] = set()
    storages: set[tuple[str, int]] = set()
    rows: list[dict[str, Any]] = []
    layout: dict[str, Any] = {}
    for index, block in enumerate(blocks):
        _require(
            type(block) is pairformer.PairformerBlock, "require the exact PairformerBlock class"
        )
        _require(block.c_s == 384 and block.pair_transition.c_in == 128, "unsupported block widths")
        transition = block.single_transition
        _require(type(transition) is primitives.Transition, "require the exact Transition class")
        _require(transition.c_in == 384 and transition.n == 4, "unsupported single transition")
        for _, module in block.named_modules():
            _require(id(module) not in module_ids, "shared modules are unsupported")
            module_ids.add(id(module))
            _require(not module.training, "all modules must remain in eval mode")
            _require("forward" not in vars(module), "instance forward adapters are unsupported")
            _require(
                not module._forward_hooks and not module._forward_pre_hooks,
                "forward hooks are unsupported",
            )
        for name, shape in WEIGHT_SHAPES.items():
            linear = block.get_submodule(name.rsplit(".", 1)[0])
            _require(type(linear) is primitives.Linear, f"unexpected linear class: {name}")
            _require(
                linear.precision is None and linear.bias is None, f"non-default linear: {name}"
            )
            _require(tuple(linear.weight.shape) == shape, f"unexpected weight shape: {name}")
        parameters = dict(block.named_parameters())
        _require(len(parameters) == 57, "expected exactly 57 distinct parameters per block")
        current_layout = {}
        block_bytes = 0
        for name, value in parameters.items():
            expected_dtype = torch.bfloat16 if prepared and name in WEIGHT_SHAPES else torch.float32
            _require(value.dtype == expected_dtype, f"unexpected dtype: block{index}.{name}")
            _require(value.device.type in ("cpu", "cuda"), "unsupported parameter device")
            if not prepared:
                _require(value.device.type == "cpu", "prepare before moving any parameter to CUDA")
            _require(value.is_leaf and value.requires_grad, "preserve original leaf/gradient flags")
            _require(
                value.is_contiguous() and value.storage_offset() == 0, "require unviewed weights"
            )
            _require(id(value) not in parameter_ids, "shared parameters are unsupported")
            parameter_ids.add(id(value))
            storage = (str(value.device), int(value.untyped_storage().data_ptr()))
            _require(storage not in storages, "aliased parameter storage is unsupported")
            storages.add(storage)
            current_layout[name] = {"shape": list(value.shape), "stride": list(value.stride())}
            block_bytes += value.numel() * value.element_size()
            rows.append(
                {
                    "block": index,
                    "name": name,
                    "id": id(value),
                    "ptr": int(value.data_ptr()),
                    "version": int(value._version),
                    "device": str(value.device),
                    "dtype": str(value.dtype),
                    "requires_grad": bool(value.requires_grad),
                    **current_layout[name],
                }
            )
        expected_bytes = FP32_BYTES_PER_BLOCK - (SELECTED_BF16_BYTES_PER_BLOCK if prepared else 0)
        _require(block_bytes == expected_bytes, "unexpected per-block parameter byte inventory")
        if index == 0:
            layout = current_layout
        else:
            _require(current_layout == layout, "blocks have different parameter layouts")
    _require(len({row["device"] for row in rows}) == 1, "parameters must occupy one device")
    return torch, rows, layout


def _cpu_hash(tensor: Any, torch: Any) -> str:
    return hashlib.sha256(tensor.detach().view(torch.uint8).numpy().tobytes()).hexdigest()


def prepare_single_transition_weights(blocks: Sequence[Any]) -> dict[str, Any]:
    """Replace exactly three CPU FP32 weights per block with their BF16 casts.

    Call once, on newly loaded eval modules, before CUDA or autocast. The caller
    retains its original CPU state dictionaries. All conversions/checks finish
    before mutation; on a commit error original parameters are restored.
    """
    torch, before, layout = _inspect_blocks(blocks, prepared=False)
    _require(not torch.is_inference_mode_enabled(), "prepare ordinary versioned parameters")
    _require(
        not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu"),
        "prepare outside autocast",
    )
    replacements: list[tuple[Any, Any, Any]] = []
    conversions = []
    with torch.no_grad():
        for index, block in enumerate(blocks):
            for name in WEIGHT_SHAPES:
                owner = block.get_submodule(name.rsplit(".", 1)[0])
                old = owner.weight
                _require(bool(torch.isfinite(old).all()), f"non-finite source: block{index}.{name}")
                converted = old.detach().to(dtype=torch.bfloat16)
                _require(
                    bool(torch.isfinite(converted).all()), f"BF16 overflow: block{index}.{name}"
                )
                new = torch.nn.Parameter(converted, requires_grad=old.requires_grad)
                replacements.append((owner, old, new))
                conversions.append(
                    {
                        "block": index,
                        "name": name,
                        "fp32_sha256": _cpu_hash(old, torch),
                        "bf16_sha256": _cpu_hash(new, torch),
                    }
                )
    count = len(blocks)
    receipt = {
        "schema": SCHEMA,
        "blocks": count,
        "source_pins": dict(SOURCE_PINS),
        "function_pins": dict(FUNCTION_PINS),
        "whitelist": list(WEIGHT_SHAPES),
        "layout": layout,
        "conversions": conversions,
        "operation": "CPU weight.detach().to(dtype=torch.bfloat16), before CUDA/autocast",
        "inference_only": True,
        "requires_cpu_fp32_checkpoint": True,
        "parameter_bytes_before": FP32_BYTES_PER_BLOCK * count,
        "parameter_bytes_after": (FP32_BYTES_PER_BLOCK - SELECTED_BF16_BYTES_PER_BLOCK) * count,
        "selected_fp32_bytes_before": SELECTED_FP32_BYTES_PER_BLOCK * count,
        "selected_bf16_bytes_after": SELECTED_BF16_BYTES_PER_BLOCK * count,
        "expected_amp_raw_bytes_before": AMP_RAW_BYTES_PER_BLOCK * count,
        "expected_amp_raw_bytes_after": (AMP_RAW_BYTES_PER_BLOCK - SELECTED_BF16_BYTES_PER_BLOCK)
        * count,
        "expected_warm_payload_saving_bytes": SELECTED_FP32_BYTES_PER_BLOCK * count,
    }
    try:
        for owner, _, new in replacements:
            owner.weight = new
        _, after, after_layout = _inspect_blocks(blocks, prepared=True)
        _require(layout == after_layout, "preparation changed parameter layout")
        _require(
            [row for row in before if row["name"] not in WEIGHT_SHAPES]
            == [row for row in after if row["name"] not in WEIGHT_SHAPES],
            "an unselected parameter changed during preparation",
        )
    except Exception:
        for owner, old, _ in replacements:
            owner.weight = old
        raise
    return receipt


def validate_prepared_weights(
    blocks: Sequence[Any], receipt: dict[str, Any], *, require_runtime: bool = False
) -> dict[str, Any]:
    """Validate metadata without tensor reads, copies or casts; return a stable token.

    CPU→CUDA placement intentionally changes the token. Capture a new token after
    placement, then require equality around warmup/timing. Set require_runtime=True
    inside the caller's eval/no-grad/CUDA-BF16-autocast scope before execution.
    This helper never installs hooks or changes forward methods.
    """
    _require(
        receipt.get("schema") == SCHEMA and receipt.get("blocks") == len(blocks), "bad receipt"
    )
    _require(receipt.get("source_pins") == SOURCE_PINS, "receipt source pins changed")
    _require(receipt.get("function_pins") == FUNCTION_PINS, "receipt function pins changed")
    _require(receipt.get("whitelist") == list(WEIGHT_SHAPES), "receipt whitelist changed")
    torch, rows, layout = _inspect_blocks(blocks, prepared=True)
    _require(receipt.get("layout") == layout, "prepared parameter layout changed")
    if require_runtime:
        _require(not torch.is_grad_enabled(), "execute under torch.no_grad()")
        _require(not torch.is_inference_mode_enabled(), "use the original no_grad execution policy")
        _require(rows[0]["device"].startswith("cuda"), "runtime requires CUDA parameters")
        _require(torch.is_autocast_enabled("cuda"), "runtime requires CUDA autocast")
        _require(
            torch.get_autocast_dtype("cuda") == torch.bfloat16, "runtime requires BF16 autocast"
        )
        _require(torch.is_autocast_cache_enabled(), "retain the original warm AMP cache policy")
    return {
        "schema": SCHEMA,
        "blocks": len(blocks),
        "parameters": len(rows),
        "selected_parameters": len(blocks) * len(WEIGHT_SHAPES),
        "parameter_bytes": (FP32_BYTES_PER_BLOCK - SELECTED_BF16_BYTES_PER_BLOCK) * len(blocks),
        "device": rows[0]["device"],
        "metadata_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
