"""Compose the pinned single-block export under ordered, unique native prefixes.

The output directory is reserved exclusively and is never overwritten. A completed
export has a final stack.json; a failed export may leave an incomplete directory.
No checkpoint tensor is modified, rounded, quantized, or initialized here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

STUDY = Path(__file__).resolve().parents[2]
MAPPING_SHA256 = "106d83521db5d1d4f2f4c44f9e9b1c52ed89d85f6cd56f1e85cc063004a177e0"
MAPPING_PATH = Path(__file__).with_name("export_block.py")
if not MAPPING_PATH.is_file():
    MAPPING_PATH = STUDY / "export_block.py"
SOURCE_PINS = {
    "nucleo": "030a0045a32b4961a38cdaddc690b4726255287a",
    "colabfold_cuda": "65305ff4581d8ce48e159741ff84da24a31ff04d",
    "cpp": "91cd02173fc13bca227ce3a5d749396fd86a508b",
    "checkpoint_sha256": "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51",
    "protenix_reference": "85767b811c40ed46e73a9b39519cf6bfca8701ba",
}
PREFIX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*\Z")
PARAMETERS_PER_BLOCK = 3_070_848
BlockExporter = Callable[[dict[str, Any], Path], dict[str, Any]]


def source_shapes() -> dict[str, tuple[int, ...]]:
    """The complete 57-tensor Nucleo c_z=128, c_s=384 block schema."""
    shapes: dict[str, tuple[int, ...]] = {}

    def norm(name: str, width: int) -> None:
        for suffix in ("weight", "bias"):
            shapes[f"{name}.{suffix}"] = (width,)

    for name in ("tri_mul_out", "tri_mul_in"):
        norm(f"{name}.layer_norm_in", 128)
        norm(f"{name}.layer_norm_out", 128)
        for leaf in (
            "linear_a_p",
            "linear_b_p",
            "linear_a_g",
            "linear_b_g",
            "linear_z",
            "linear_g",
        ):
            shapes[f"{name}.{leaf}.weight"] = (128, 128)
    for name in ("tri_att_start", "tri_att_end"):
        norm(f"{name}.layer_norm", 128)
        shapes[f"{name}.linear.weight"] = (4, 128)
        for leaf in ("q", "k", "v", "g", "o"):
            shapes[f"{name}.mha.linear_{leaf}.weight"] = (128, 128)
    for name, width in (("pair_transition", 128), ("single_transition", 384)):
        norm(f"{name}.layernorm1", width)
        for leaf in ("a", "b"):
            shapes[f"{name}.linear_no_bias_{leaf}.weight"] = (4 * width, width)
        shapes[f"{name}.linear_no_bias.weight"] = (width, 4 * width)
    name = "attention_pair_bias"
    norm(f"{name}.layernorm_z", 128)
    shapes[f"{name}.linear_nobias_z.weight"] = (16, 128)
    norm(f"{name}.layernorm_a", 384)
    for leaf in ("q", "k", "v", "g", "o"):
        shapes[f"{name}.attention.linear_{leaf}.weight"] = (384, 384)
    shapes[f"{name}.attention.linear_q.bias"] = (384,)
    return shapes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _block_exporter() -> BlockExporter:
    path = MAPPING_PATH
    if _sha256(path) != MAPPING_SHA256:
        raise ValueError(f"Single-block mapping has changed: {path}")
    spec = importlib.util.spec_from_file_location("_cycle01_export_block", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the pinned block exporter: {path}")
    module = importlib.util.module_from_spec(spec)
    # Compile the pinned source directly to avoid creating a cache beside it.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return cast(BlockExporter, module.export_block)


def _state_receipt(state: Mapping[str, Any], index: int) -> dict[str, Any]:
    import torch

    expected = source_shapes()
    actual = set(state)
    if actual != set(expected):
        raise ValueError(
            f"Block {index}: missing={sorted(set(expected) - actual)}, "
            f"unmapped={sorted(actual - set(expected))}"
        )
    digest = hashlib.sha256()
    dtypes: dict[str, str] = {}
    for name in sorted(expected):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise TypeError(f"Block {index}, {name}: expected a dense torch.Tensor")
        if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise TypeError(
                f"Block {index}, {name}: {tensor.dtype} would not widen losslessly to FP32"
            )
        if tuple(tensor.shape) != expected[name]:
            raise ValueError(
                f"Block {index}, {name}: shape {tuple(tensor.shape)} != {expected[name]}"
            )
        cpu = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(cpu).all()):
            raise ValueError(f"Block {index}, {name}: non-finite checkpoint parameter")
        dtypes[name] = str(cpu.dtype)
        # Canonical FP32 bytes are exact for all permitted source dtypes and
        # detect equal-valued blocks even when their storage dtypes differ.
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(
            json.dumps(list(expected[name]), separators=(",", ":")).encode("ascii") + b"\0"
        )
        digest.update(cpu.float().numpy().astype("<f4", copy=False).tobytes())
    return {
        "source_tensors": len(expected),
        "source_state_sha256": digest.hexdigest(),
        "source_hash_encoding": (
            "sorted key + NUL + compact JSON shape + NUL + exact little-endian FP32 bytes"
        ),
        "source_dtypes": dtypes,
        "source_shapes": {name: list(shape) for name, shape in expected.items()},
        "unmapped": [],
    }


def _prefixed_index(
    path: Path, prefix: str, offset: int, mapping: Mapping[str, Any]
) -> tuple[list[str], dict[str, list[int]]]:
    entries: list[str] = []
    shapes: dict[str, list[int]] = {}
    seen: set[str] = set()
    metadata: dict[str, int] = {}
    cursor = 0
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) not in (3, 4) or not fields[1].startswith("block."):
            raise ValueError(f"Unexpected single-block index entry: {line!r}")
        kind, name = fields[:2]
        if name in seen:
            raise ValueError(f"Duplicate single-block index key: {name}")
        seen.add(name)
        target = prefix + name.removeprefix("block")
        if kind == "m" and len(fields) == 3:
            metadata[name] = int(fields[2])
            entries.append(f"m {target} {metadata[name]}")
        elif kind == "t" and len(fields) == 4:
            start, length = map(int, fields[2:])
            shape = mapping["shape_map"][name]
            if start != cursor or length != math.prod(shape):
                raise ValueError(f"Non-contiguous or inconsistent block index entry: {line!r}")
            shapes[target] = shape
            entries.append(f"t {target} {start + offset} {length}")
            cursor += length
        else:
            raise ValueError(f"Unknown single-block index entry: {line!r}")
    expected_metadata = {
        f"block.{name}.{key}": value
        for name, heads, dimension in (
            ("pairAttention1", 4, 32),
            ("pairAttention2", 4, 32),
            ("singleAttention", 16, 24),
        )
        for key, value in (("heads", heads), ("dimension", dimension))
    }
    if metadata != expected_metadata or len(shapes) != 51 or cursor != PARAMETERS_PER_BLOCK:
        raise ValueError("Unexpected native block schema or parameter count")
    return entries, shapes


def export_stack(
    states: Sequence[Mapping[str, Any]],
    directory: Path,
    *,
    prefixes: Sequence[str] | None = None,
    source_labels: Sequence[str] | None = None,
    execution_test: bool = False,
) -> dict[str, Any]:
    """Export ordered actual block state_dicts; repetitions require execution_test.

    Pass the returned ``prefixes`` in exactly that order to native_stack_init.
    Run [first, first + count) by passing those two indices to native_stack_run.
    This exports parameters; it makes no full-stack accuracy or performance claim.
    """
    states = list(states)
    if not states:
        raise ValueError("At least one block state_dict is required")
    prefixes = (
        list(prefixes) if prefixes is not None else [f"blocks.{i:03d}" for i in range(len(states))]
    )
    source_labels = (
        list(source_labels)
        if source_labels is not None
        else [f"state_dict[{i}]" for i in range(len(states))]
    )
    if len(prefixes) != len(states) or len(set(prefixes)) != len(states):
        raise ValueError("Each block must have one unique prefix")
    if any(not isinstance(prefix, str) or not PREFIX.fullmatch(prefix) for prefix in prefixes):
        raise ValueError(
            "Prefixes must be dot-separated ASCII identifiers, starting with a letter or underscore"
        )
    if len(source_labels) != len(states) or any(
        not isinstance(label, str) or not label for label in source_labels
    ):
        raise ValueError("Each block must have one nonempty source label")
    directory = Path(directory)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {directory}")
    block_export = _block_exporter()
    receipts = [_state_receipt(state, i) for i, state in enumerate(states)]
    groups: dict[str, list[int]] = {}
    for i, receipt in enumerate(receipts):
        groups.setdefault(receipt["source_state_sha256"], []).append(i)
    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    if duplicate_groups and not execution_test:
        raise ValueError(
            f"Repeated block parameters {duplicate_groups} require execution_test=True"
        )

    directory.mkdir(exist_ok=False)
    entries: list[str] = []
    shape_map: dict[str, list[int]] = {}
    combined_digest = hashlib.sha256()
    offset = 0
    with (directory / "model.bin").open("xb") as binary:
        # Compose the existing map's bytes, never repeat its parameter transforms.
        with TemporaryDirectory(prefix=".blocks-", dir=directory) as temporary:
            for i, (state, prefix, label) in enumerate(
                zip(states, prefixes, source_labels, strict=True)
            ):
                block_dir = Path(temporary) / f"block-{i:03d}"
                mapping = block_export(dict(state), block_dir)
                if (
                    mapping["source_tensors"] != 57
                    or mapping["unmapped"]
                    or mapping["parameters"] != PARAMETERS_PER_BLOCK
                ):
                    raise ValueError(f"Block {i}: incomplete parameter mapping")
                block_entries, block_shapes = _prefixed_index(
                    block_dir / "model.idx", prefix, offset, mapping
                )
                entries.extend(block_entries)
                shape_map.update(block_shapes)
                byte_count = 0
                block_digest = hashlib.sha256()
                with (block_dir / "model.bin").open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        binary.write(chunk)
                        combined_digest.update(chunk)
                        block_digest.update(chunk)
                        byte_count += len(chunk)
                if byte_count != PARAMETERS_PER_BLOCK * 4:
                    raise ValueError(f"Block {i}: unexpected binary size {byte_count}")
                if _state_receipt(state, i) != receipts[i]:
                    raise ValueError(f"Block {i}: checkpoint parameters changed during export")
                receipts[i].update(
                    index=i,
                    prefix=prefix,
                    source_label=label,
                    native_tensors=51,
                    parameters=PARAMETERS_PER_BLOCK,
                    parameter_offset=offset,
                    byte_offset=offset * 4,
                    bytes=byte_count,
                    native_block_sha256=block_digest.hexdigest(),
                )
                offset += PARAMETERS_PER_BLOCK
    with (directory / "model.idx").open("x") as handle:
        handle.write("\n".join(entries) + "\n")
    manifest: dict[str, Any] = {
        "schema": "nucleo_native_stack_v1",
        "abi_version": 1,
        "complete": True,
        "block_count": len(states),
        "prefixes": prefixes,
        "blocks": receipts,
        "duplicate_state_groups": duplicate_groups,
        "execution_test": execution_test,
        "validation_scope": "execution_test_only"
        if execution_test
        else "unvalidated_block_parameter_export",
        "scope_note": (
            "Repeated copies test execution and composition only; "
            "they do not validate a distinct 48-layer trained stack."
            if execution_test
            else "Distinct supplied state_dicts retain their ordering; "
            "export alone does not validate a trained stack."
        ),
        "parameters": offset,
        "source_tensors": 57 * len(states),
        "native_tensors": 51 * len(states),
        "unmapped": [],
        "shape_map": shape_map,
        "storage": (
            "original float32 parameters, or exact FP16/BF16 widening to float32; no quantization"
        ),
        "runtime": {"pair_channels": 128, "single_channels": 384, "fp8": False},
        "mapping": {"path": str(MAPPING_PATH), "sha256": MAPPING_SHA256},
        "source_pins": SOURCE_PINS,
        "files": {
            "model.bin": {"sha256": combined_digest.hexdigest(), "bytes": offset * 4},
            "model.idx": {
                "sha256": _sha256(directory / "model.idx"),
                "bytes": (directory / "model.idx").stat().st_size,
            },
        },
    }
    # This completion marker is written last, only after all checks succeed.
    with (directory / "stack.json").open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        action="append",
        required=True,
        type=Path,
        help="One block state_dict or capture containing state_dict; repeat in stack order",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--prefix", action="append", help="Optional unique native prefix per --state"
    )
    parser.add_argument(
        "--execution-test",
        action="store_true",
        help="Explicitly mark repeated trained-block replay as execution only",
    )
    args = parser.parse_args()
    import torch

    states: list[Mapping[str, Any]] = []
    labels: list[str] = []
    for path in args.state:
        value = torch.load(path, map_location="cpu", weights_only=True)
        state = value.get("state_dict", value) if isinstance(value, Mapping) else value
        if not isinstance(state, Mapping):
            raise TypeError(f"Expected a block state_dict in {path}")
        states.append(state)
        labels.append(f"{path.resolve()} sha256={_sha256(path)}")
    result = export_stack(
        states,
        args.output,
        prefixes=args.prefix,
        source_labels=labels,
        execution_test=args.execution_test,
    )
    print(
        json.dumps(
            {
                "directory": str(args.output),
                "block_count": result["block_count"],
                "prefixes": result["prefixes"],
                "execution_test": result["execution_test"],
            }
        )
    )


if __name__ == "__main__":
    main()
