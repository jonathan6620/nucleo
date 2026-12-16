"""Lossless CPU export of the pinned Nucleo diffusion weights, without Torch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

CHECKPOINT_SHA256 = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
CHECKPOINT_BYTES = 1_600_317_487
METADATA_SHA256 = "bd43fe0b46d6bee991e0a62735beae4b6b30d12edb7d25c055b2bb2130d48fb7"
PICKLE_SHA256 = "9fe24806fd6ef3b542dce5304860d829ddc2f34ff680ed725301da3a02456b91"
PICKLE_BYTES = 750_385
MAP_SHA256 = "6e3886f7085ae558ad27959aa0edf4c971a15c0f1f49e670fbf37b878e33606a"
PREFIX = "diffusion_module."
SOURCE_COUNT = 769
SOURCE_BYTES = 813_031_748
F32 = np.dtype("<f4")
Array = NDArray[np.float32]
Operation = Literal["identity", "transpose", "concat_transpose", "split_transpose"]
Role = Literal["mapped", "unfolded_token_pair_norm", "inactive_retained"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(8 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


@dataclass(frozen=True)
class TensorMeta:
    key: str
    storage_key: str
    storage_elements: int
    storage_offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]

    @property
    def elements(self) -> int:
        return math.prod(self.shape)

    def check(self) -> None:
        if not self.storage_key.isdecimal():
            raise ValueError(f"Unexpected storage key: {self.storage_key!r}")
        if len(self.shape) != len(self.stride) or not self.shape:
            raise ValueError(f"Invalid rank: {self.key}")
        if min(self.shape) <= 0 or min(self.stride) < 0 or self.storage_offset < 0:
            raise ValueError(f"Unsupported shape/stride/offset: {self.key}")
        last = self.storage_offset + sum(
            (size - 1) * stride for size, stride in zip(self.shape, self.stride)
        )
        if last >= self.storage_elements:
            raise ValueError(f"Tensor exceeds storage: {self.key}")


@dataclass(frozen=True)
class Transform:
    sources: tuple[str, ...]
    targets: tuple[str, ...]
    operation: Operation
    role: Role = "mapped"
    split_widths: tuple[int, ...] = ()


def build_plan() -> tuple[Transform, ...]:
    """List every actual source key; grouping changes names, never block order."""
    plan: list[Transform] = []

    def one(source: str, target: str, op: Operation = "transpose") -> None:
        plan.append(Transform((source,), (target,), op))

    def norm(source: str, target: str, bias: bool = False) -> None:
        one(source + ".weight", target + "Scale", "identity")
        if bias:
            one(source + ".bias", target + "Offset", "identity")

    def cat(a: str, b: str, target: str) -> None:
        plan.append(Transform((a, b), (target,), "concat_transpose"))

    src, dst = PREFIX + "diffusion_conditioning", "diffusion.conditioning"
    for a, b in (
        ("relpe.linear_no_bias", "relpeProjection"),
        ("linear_no_bias_z", "pairCondInitialProjection"),
        ("linear_no_bias_s", "singleCondInitialProjection"),
        ("linear_no_bias_n", "noiseEmbeddingInitialProjection"),
    ):
        one(f"{src}.{a}.weight", f"{dst}.{b}")
    for a, b in (
        ("layernorm_z", "pairCondInitialNorm"),
        ("layernorm_s", "singleCondInitialNorm"),
        ("layernorm_n", "noiseEmbeddingInitialNorm"),
    ):
        norm(f"{src}.{a}", f"{dst}.{b}")
    for a, b in (("w", "fourierWeight"), ("b", "fourierBias")):
        one(f"{src}.fourier_embedding.{a}", f"{dst}.{b}", "identity")
    for a, b in (
        ("transition_z1", "pairTransitions.0"),
        ("transition_z2", "pairTransitions.1"),
        ("transition_s1", "singleTransitions.0"),
        ("transition_s2", "singleTransitions.1"),
    ):
        p, q = f"{src}.{a}", f"{dst}.{b}"
        norm(p + ".layernorm1", q + ".ffwLayerNorm", True)
        cat(p + ".linear_no_bias_a.weight", p + ".linear_no_bias_b.weight", q + ".ffwTransition1")
        one(p + ".linear_no_bias.weight", q + ".ffwTransition2")

    src, dst = PREFIX + "atom_attention_encoder", "diffusion.encoder"
    for a, b in (
        ("linear_no_bias_ref_pos", "embedRefPos"),
        ("linear_no_bias_ref_charge", "embedRefCharge"),
    ):
        one(f"{src}.{a}.weight", "atomReference." + b)
    plan.append(
        Transform(
            (src + ".linear_no_bias_f.weight",),
            tuple(
                "atomReference." + name
                for name in ("embedRefMask", "embedRefElement", "embedRefAtomName")
            ),
            "split_transpose",
            split_widths=(1, 128, 256),
        )
    )
    for a, b in (
        ("linear_no_bias_d", "embedPairOffsets"),
        ("linear_no_bias_invd", "embedPairDistances"),
        ("linear_no_bias_v", "embedPairOffsetsValid"),
        ("linear_no_bias_cl", "singleToPairCondRow"),
        ("linear_no_bias_cm", "singleToPairCondCol"),
        ("small_mlp.1", "pairMlp1"),
        ("small_mlp.3", "pairMlp2"),
        ("small_mlp.5", "pairMlp3"),
        ("linear_no_bias_q", "projectAtomFeaturesForAggr"),
        ("linear_no_bias_s", "embedTrunkSingleCond"),
        ("linear_no_bias_z", "embedTrunkPairCond"),
        ("linear_no_bias_r", "atomPositionsToFeatures"),
    ):
        one(f"{src}.{a}.weight", f"{dst}.{b}")
    norm(src + ".layernorm_s", dst + ".lnormTrunkSingleCond")
    norm(src + ".layernorm_z", dst + ".lnormTrunkPairCond")
    for name in (
        "atom_template_invd_proj",
        "atom_template_pair_mask_proj",
        "atom_template_pair_out_proj",
    ):
        plan.append(
            Transform(
                (f"{src}.{name}.weight",),
                (f"nucleo.inactive.{name}.weight",),
                "identity",
                "inactive_retained",
            )
        )

    for original, native, count, atom in (
        ("atom_attention_encoder.atom_transformer.diffusion_transformer", "encoder", 3, True),
        ("diffusion_transformer", "transformer", 24, False),
        ("atom_attention_decoder.atom_transformer.diffusion_transformer", "decoder", 3, True),
    ):
        for block in range(count):
            p = f"{PREFIX}{original}.blocks.{block}"
            q = (
                f"diffusion.{native}.blocks.{block}"
                if atom
                else f"diffusion.transformer.superBlocks.{block // 4}.blocks.{block % 4}"
            )
            adaptive = [
                ("attention_pair_bias.layernorm_a", "qSingleCond" if atom else "SingleCond")
            ]
            if atom:
                adaptive.append(("attention_pair_bias.layernorm_kv", "kSingleCond"))
            adaptive.append(("conditioned_transition_block.adaln", "ffwSingleCond"))
            for a, b in adaptive:
                norm(f"{p}.{a}.layernorm_s", f"{q}.{b}LayerNorm")
                one(f"{p}.{a}.linear_s.weight", f"{q}.{b}ScaleWeights")
                one(f"{p}.{a}.linear_s.bias", f"{q}.{b}ScaleBias", "identity")
                one(f"{p}.{a}.linear_nobias_s.weight", f"{q}.{b}Bias")
            for a, b in (
                ("q", "qProjection"),
                ("k", "kProjection"),
                ("v", "vProjection"),
                ("g", "gatingQuery"),
                ("o", "Transition2"),
            ):
                one(f"{p}.attention_pair_bias.attention.linear_{a}.weight", f"{q}.{b}")
            one(p + ".attention_pair_bias.attention.linear_q.bias", q + ".qBias", "identity")
            for a, b in (
                ("attention_pair_bias.linear_a_last", "AdaptiveZeroCond"),
                ("conditioned_transition_block.linear_s", "ffwAdaptiveZeroCond"),
            ):
                one(f"{p}.{a}.weight", f"{q}.{b}Weights")
                one(f"{p}.{a}.bias", f"{q}.{b}Bias", "identity")
            cat(
                p + ".conditioned_transition_block.linear_nobias_a1.weight",
                p + ".conditioned_transition_block.linear_nobias_a2.weight",
                q + ".ffwTransition1",
            )
            one(p + ".conditioned_transition_block.linear_nobias_b.weight", q + ".ffwTransition2")
            if atom:
                scale, proj = (
                    f"diffusion.{native}.pairInputLayerNormScales.{block}",
                    f"diffusion.{native}.pairLogitsProjections.{block}",
                )
                role: Role = "mapped"
            else:
                scale, proj = q + ".pairInputLayerNormScale", q + ".pairLogitsProjection"
                role = "unfolded_token_pair_norm"
            plan.append(
                Transform(
                    (p + ".attention_pair_bias.layernorm_z.weight",), (scale,), "identity", role
                )
            )
            plan.append(
                Transform(
                    (p + ".attention_pair_bias.linear_nobias_z.weight",), (proj,), "transpose", role
                )
            )

    norm(PREFIX + "layernorm_s", "diffusion.singleCondEmbeddingNorm")
    one(PREFIX + "linear_no_bias_s.weight", "diffusion.singleCondEmbeddingProjection")
    norm(PREFIX + "layernorm_a", "diffusion.outputNorm")
    src, dst = PREFIX + "atom_attention_decoder", "diffusion.decoder"
    one(src + ".linear_no_bias_a.weight", dst + ".projectTokenFeaturesForBroadcast")
    norm(src + ".layernorm_q", dst + ".atomFeaturesLayerNorm")
    one(src + ".linear_no_bias_out.weight", dst + ".atomFeaturesToPositionUpdate")
    return tuple(plan)


def load_metadata(path: Path) -> dict[str, TensorMeta]:
    if sha256_file(path) != METADATA_SHA256:
        raise ValueError("Checkpoint metadata file does not match the pinned inventory")
    data = json.loads(path.read_text())
    if data["checkpoint_sha256"] != CHECKPOINT_SHA256 or data["tensor_count"] != 4712:
        raise ValueError("Unexpected checkpoint identity/inventory")
    result: dict[str, TensorMeta] = {}
    for row in data["tensors"]:
        key = row["key"].removeprefix("model.")
        if not key.startswith(PREFIX):
            continue
        if row["dtype"] != "float32" or key in result:
            raise ValueError(f"Unexpected or duplicate tensor: {key}")
        meta = TensorMeta(
            key,
            row["storage_key"],
            row["storage_elements"],
            row["storage_offset"],
            tuple(row["shape"]),
            tuple(row["stride"]),
        )
        meta.check()
        result[key] = meta
    return result


def output_shapes(
    item: Transform, shapes: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    if item.operation == "identity":
        if len(shapes) != 1 or len(item.targets) != 1:
            raise ValueError("Identity requires one input and output")
        return shapes
    if any(len(shape) != 2 for shape in shapes):
        raise ValueError("Matrix operation requires rank two")
    if item.operation == "transpose":
        if len(shapes) != 1 or len(item.targets) != 1:
            raise ValueError("Transpose requires one input and output")
        return ((shapes[0][1], shapes[0][0]),)
    if item.operation == "concat_transpose":
        if len(shapes) != 2 or shapes[0] != shapes[1] or len(item.targets) != 1:
            raise ValueError("SwiGLU requires two equal matrices and one output")
        return ((shapes[0][1], 2 * shapes[0][0]),)
    if (
        len(shapes) != 1
        or len(item.targets) != len(item.split_widths)
        or sum(item.split_widths) != shapes[0][1]
        or min(item.split_widths, default=0) <= 0
    ):
        raise ValueError("Feature split does not cover input columns")
    return tuple((width, shapes[0][0]) for width in item.split_widths)


def check_plan(plan: tuple[Transform, ...], metadata: dict[str, TensorMeta]) -> dict[str, Any]:
    sources = Counter(key for item in plan for key in item.sources)
    targets = [key for item in plan for key in item.targets]
    if set(sources) != set(metadata) or set(sources.values()) != {1}:
        raise ValueError(
            f"Source coverage mismatch: missing={sorted(set(metadata) - sources.keys())}, "
            f"extra={sorted(sources.keys() - set(metadata))}, "
            f"duplicates={sorted(k for k, n in sources.items() if n != 1)}"
        )
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate destination tensor")
    for item in plan:
        output_shapes(item, tuple(metadata[key].shape for key in item.sources))
    total = sum(meta.elements * 4 for meta in metadata.values())
    if len(sources) != SOURCE_COUNT or total != SOURCE_BYTES:
        raise ValueError(
            f"Expected {SOURCE_COUNT} tensors/{SOURCE_BYTES} bytes; found {len(sources)}/{total}"
        )
    return {
        "source_tensors": len(sources),
        "output_records": len(targets),
        "payload_bytes": total,
        "source_keys_covered_once": True,
        "omitted_source_keys": [],
        "derived_records": [],
        "inactive_retained": [
            key for item in plan if item.role == "inactive_retained" for key in item.sources
        ],
        "unfolded_token_pair_norm_records": sum(
            len(item.targets) for item in plan if item.role == "unfolded_token_pair_norm"
        ),
    }


def transform(item: Transform, arrays: tuple[Array, ...]) -> tuple[Array, ...]:
    shapes = output_shapes(item, tuple(array.shape for array in arrays))
    if any(array.dtype != F32 for array in arrays):
        raise ValueError("Only little-endian FP32 input is supported")
    if item.operation == "identity":
        result = arrays
    elif item.operation == "transpose":
        result = (arrays[0].T,)
    elif item.operation == "concat_transpose":
        result = (np.concatenate(arrays, axis=0).T,)
    else:
        result = tuple(
            part.T for part in np.split(arrays[0], np.cumsum(item.split_widths)[:-1], axis=1)
        )
    output = tuple(np.ascontiguousarray(array) for array in result)
    if tuple(array.shape for array in output) != shapes:
        raise ValueError("Transformed shape mismatch")
    return output


def inverse(item: Transform, outputs: tuple[Array, ...]) -> tuple[Array, ...]:
    if item.operation == "identity":
        return outputs
    if item.operation == "transpose":
        return (outputs[0].T,)
    if item.operation == "concat_transpose":
        left, right = np.split(outputs[0].T, 2, axis=0)
        return left, right
    return (np.concatenate([array.T for array in outputs], axis=1),)


class ArchiveReader:
    """Read numeric ZIP storage with metadata, never execute pickle or import Torch."""

    def __init__(
        self, path: Path, expected_sha: str, expected_bytes: int, pickle_sha: str, pickle_bytes: int
    ) -> None:
        self.path = path
        self.initial_stat = path.stat()
        if self.initial_stat.st_size != expected_bytes or sha256_file(path) != expected_sha:
            raise ValueError("Checkpoint size/SHA256 mismatch")
        self.archive = zipfile.ZipFile(path)
        try:
            names = self.archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate ZIP member")
            self.root = "archive"
            member = self.archive.getinfo(self.root + "/data.pkl")
            if member.file_size != pickle_bytes:
                raise ValueError("Checkpoint metadata member size mismatch")
            if hashlib.sha256(self.archive.read(member)).hexdigest() != pickle_sha:
                raise ValueError("Checkpoint metadata member SHA256 mismatch")
            endian = self.archive.getinfo(self.root + "/byteorder")
            if endian.file_size != 6 or self.archive.read(endian) != b"little":
                raise ValueError("Expected explicit little-endian checkpoint storage")
        except BaseException:
            self.archive.close()
            raise

    def read(self, meta: TensorMeta) -> Array:
        meta.check()
        member = self.archive.getinfo(f"{self.root}/data/{meta.storage_key}")
        if member.file_size != meta.storage_elements * 4:
            raise ValueError(f"Storage byte count mismatch: {meta.key}")
        raw = self.archive.read(member)
        array: Array = np.ndarray(
            meta.shape,
            dtype=F32,
            buffer=raw,
            offset=meta.storage_offset * 4,
            strides=tuple(value * 4 for value in meta.stride),
        )
        return np.ascontiguousarray(array)

    def close(self) -> None:
        self.archive.close()

    def check_unchanged(self) -> None:
        now = self.path.stat()
        if (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) != (
            self.initial_stat.st_dev,
            self.initial_stat.st_ino,
            self.initial_stat.st_size,
            self.initial_stat.st_mtime_ns,
        ):
            raise ValueError("Checkpoint file changed during export")


def write_weights(
    reader: ArchiveReader,
    plan: tuple[Transform, ...],
    metadata: dict[str, TensorMeta],
    output: Path,
) -> dict[str, Any]:
    """The caller creates a new directory; only one transform group is resident."""
    records: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    offset = 0
    digest = hashlib.sha256()
    with (output / "weights.bin").open("xb") as handle:
        for group, item in enumerate(plan):
            arrays = tuple(reader.read(metadata[key]) for key in item.sources)
            transformed = transform(item, arrays)
            restored = inverse(item, transformed)
            for key, source, rebuilt in zip(item.sources, arrays, restored):
                raw = source.tobytes(order="C")
                if rebuilt.shape != source.shape or rebuilt.tobytes(order="C") != raw:
                    raise ValueError(f"Bitwise inverse-layout check failed: {key}")
                meta = metadata[key]
                source_rows.append(
                    {
                        "key": key,
                        "shape": list(source.shape),
                        "dtype": "float32",
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "storage_key": meta.storage_key,
                        "storage_offset_elements": meta.storage_offset,
                        "source_stride_elements": list(meta.stride),
                        "transform_group": group,
                        "output_names": list(item.targets),
                        "inverse_layout_equal": True,
                    }
                )
            for name, array in zip(item.targets, transformed):
                raw = array.tobytes(order="C")
                handle.write(raw)
                digest.update(raw)
                records.append(
                    {
                        "name": name,
                        "shape": list(array.shape),
                        "dtype": "<f4",
                        "offset_bytes": offset,
                        "length_bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "role": item.role,
                        "transform_group": group,
                    }
                )
                offset += len(raw)
            del arrays, transformed, restored, source, rebuilt, array, raw
    reader.check_unchanged()
    index: dict[str, Any] = {
        "schema": "nucleo_diffusion_identity_weights_v1",
        "existing_native_runtime_ready": False,
        "runtime_blocker": (
            "Token pair LayerNorm scales remain separate; native packed/folded path is "
            "intentionally not emitted. Full feature/atom layout adapter and numerical "
            "validation are also pending."
        ),
        "storage": {
            "file": "weights.bin",
            "dtype": "little-endian float32",
            "bytes": offset,
            "sha256": digest.hexdigest(),
        },
        "feature_contract": {
            "s_inputs_width": 449,
            "s_inputs_order": ["atom384", "restype32", "profile32", "deletion_mean1"],
            "single_conditioning_width": 833,
            "padSingleCondUnknownDna": False,
            "relative_feature_width": 139,
            "feature_axis_permutation": False,
        },
        "operations": [
            {
                "sources": list(item.sources),
                "targets": list(item.targets),
                "operation": item.operation,
                "split_widths": list(item.split_widths),
                "role": item.role,
            }
            for item in plan
        ],
        "records": records,
        "source_tensors": source_rows,
        "omitted_source_keys": [],
        "derived_records": [],
        "normalization_folding": False,
        "quantization": False,
    }
    (output / "weights.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def export_checkpoint(checkpoint: Path, metadata_path: Path, output: Path) -> dict[str, Any]:
    metadata, plan = load_metadata(metadata_path), build_plan()
    coverage = check_plan(plan, metadata)
    reader = ArchiveReader(
        checkpoint, CHECKPOINT_SHA256, CHECKPOINT_BYTES, PICKLE_SHA256, PICKLE_BYTES
    )
    created = False
    try:
        output.mkdir(parents=True, exist_ok=False)
        created = True
        index = write_weights(reader, plan, metadata, output)
        if index["storage"]["bytes"] != SOURCE_BYTES:
            raise ValueError("Output payload does not preserve the full source element count")
        receipt = {
            "schema": "nucleo_diffusion_export_receipt_v1",
            "status": "exported_identity_only",
            "checkpoint": {
                "path": str(checkpoint.resolve()),
                "sha256": CHECKPOINT_SHA256,
                "bytes": CHECKPOINT_BYTES,
            },
            "checkpoint_metadata_sha256": METADATA_SHA256,
            "module_map_sha256": MAP_SHA256,
            "exporter_sha256": sha256_file(Path(__file__)),
            "coverage": coverage,
            "weights_sha256": index["storage"]["sha256"],
            "index_sha256": sha256_file(output / "weights.json"),
            "all_inverse_layout_checks_bitwise": True,
            "numpy_version": np.__version__,
            "torch_imported": "torch" in sys.modules,
            "pickle_executed": False,
            "gpu_work": False,
            "numerical_forward_validation": "not performed",
            "existing_native_runtime_ready": False,
        }
        (output / "export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt
    except BaseException as exc:
        if created:
            (output / "export_failure.json").write_text(
                json.dumps(
                    {
                        "status": "incomplete",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "retry": "Use a new output directory; preserve this attempt.",
                    },
                    indent=2,
                )
                + "\n"
            )
        raise
    finally:
        reader.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", type=Path, default=Path(__file__).with_name("checkpoint_metadata.json")
    )
    parser.add_argument(
        "--check-plan",
        action="store_true",
        help="Validate coverage using metadata only; read no tensor storage",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_plan:
        if args.checkpoint is not None or args.output is not None:
            parser.error("--check-plan cannot be combined with checkpoint/output")
        print(json.dumps(check_plan(build_plan(), load_metadata(args.metadata)), indent=2))
    else:
        if args.checkpoint is None or args.output is None:
            parser.error("--checkpoint and --output are required for tensor export")
        print(json.dumps(export_checkpoint(args.checkpoint, args.metadata, args.output), indent=2))


if __name__ == "__main__":
    main()
