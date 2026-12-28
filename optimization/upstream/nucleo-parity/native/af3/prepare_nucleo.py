#!/usr/bin/env python3
"""Convert a pinned Nucleo release to nucleo1.bin.zst (stdlib and zstd)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import struct
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

CHECKPOINT = "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51"
LAYOUT = "49f2e225135c30355885ace8cd705bb41d0fc19d9c6b134b703b57394a1d9f60"
RAW = "3e71169b93b6e6ee83ccc17e898c1897abfe37928a2f0c118c3af537ac69e0e1"
CONDITION_LAYOUT = "a3eb29eed5f01f1bfda757709dae7d4632c9db82f4e4a5b11f71a83744861ee2"
CONDITION_RAW = "7d4ee2817bdc3a8c1a5d27584fabc50c913d2e9b124a8e7398d0a7e3433b0fbe"
DISTILLED2 = "9fc38e1383b57a2589cfbfedbc76c14db54307cee744f56bcc6fe7cb4ca079d1"
DISTILLED2_RAW = "7d382c7ca5a04000bfae64bfa75ae325028ba566356f98ff8ab1d53eed9563be"
PDB2 = "fcc26b4af64a6d83a989504ba1653d92f4dc6614e12d4904ece4b1cccf3ac19c"
PDB2_RAW = "f5a12475b34d6d91e97e25f2827896615e6a8ad1d4795a451b0b845c72f2b02e"
PDB1 = "3d004b62af192e8bb168b0dc8c01da62e87c983b316ade516a8f5292382282ff"
PDB1_RAW = "ca39ae5c4558dca828e99522b16eecc49f1ce69e75e14b274f37861c76cf3d1d"

# Verified by matching tensors by name and shape to the post-CASP
# descriptors. The four atom-template projections with different shapes,
# and the entire missing contact module, lie outside these used spans.
# Distilled-1 and -3 share storage addresses. In -2 each used tensor
# starts 144 words later. Offsets are 32-bit words in the pinned archives.
DISTILLED_REGIONS = (
    (187728, 1231999, 9600),
    (1299232, 1317023, 9088),
    (13906048, 173262735, 12598080),
    (173263216, 400005231, 12598048),
)
DISTILLED2_REGIONS = tuple((lo, hi, shift - 144) for lo, hi, shift in DISTILLED_REGIONS)
# (published archive SHA-256, uncompressed template-enabled blob SHA-256).
DISTILLED_TEMPLATES = {
    1: (
        "da4c45a75abb0f800cc0f2e0a8b41e8d0729418b24cc78c3168697b8b9ed68e7",
        "b6f9fc61215a1aedca22a7bee1477cbca49b34c90644d2bddb360588e2519fd2",
    ),
    2: (DISTILLED2, "bfd5213c0952483a42cf4b1b4b3b7eb090a7a75b18bd90f048381e3c08682381"),
    3: (
        "c2ad537af7b9759498369c9c21580c6092ff239882956e6b82ad726a38b6ba6a",
        "59beafd1985d5a9822f3b284dd223b02b3429bbd54aa23569b076cb1a7dba145",
    ),
}
# Both PDB checkpoints have the same 4,470 non-contact tensor descriptors.
# PDB-1 runs without templates. PDB-2 needs its 58 template records here.
PDB_REGIONS = ((187728, 1317023, 9840), (13906048, 400005231, 12598832))


def relocate(plan: Any, regions: tuple[tuple[int, int, int], ...]) -> Any:
    """Move a whole record, preserving its interleave, padding and strides."""
    starts = plan
    span = 0
    while not isinstance(starts, list):
        span += (starts["count"] - 1) * starts["stride"]
        starts = starts["starts"]
    for first, last, shift in regions:
        if first <= min(starts) and max(starts) + span <= last:

            def moved(node: Any, delta: int = shift) -> Any:
                if isinstance(node, list):
                    return [offset - delta for offset in node]
                return {**node, "starts": moved(node["starts"])}

            return moved(plan)
    raise ValueError("Record crosses an unverified fleet storage boundary")


def distilled2_plan(plan: Any) -> Any:
    return relocate(plan, DISTILLED2_REGIONS)


def offsets(plan: Any) -> Iterator[int]:
    """Expand a small nested, strided index table. Offsets are absolute 4-byte words."""
    if isinstance(plan, list):
        yield from plan
        return
    starts = list(offsets(plan["starts"]))
    lanes = plan["lanes"]
    for i in range(0, len(starts), lanes):
        group = starts[i : i + lanes]
        for j in range(plan["count"]):
            for start in group:
                yield start + j * plan["stride"]


def tensor(src: memoryview, count: int, pad: int, plan: Any) -> bytearray:
    """Materialize one record, including zero padding in the last MSA block."""
    buf = bytearray(4 * count)
    with memoryview(buf).cast("I") as dst:
        if isinstance(plan, list):
            for i, start in enumerate(plan):
                dst[i] = src[start]
            used = len(plan)
        else:
            size, step, lanes = plan["count"], plan["stride"], plan["lanes"]
            used = 0
            for i, start in enumerate(offsets(plan["starts"])):
                at = (i // lanes) * size * lanes + i % lanes
                dst[at : at + size * lanes : lanes] = src[
                    start : start + size * step : step
                ]
                used += size
        if used + pad != count:
            raise ValueError("Wrong copy size")
    return buf


def record(
    out: BinaryIO,
    scope: str,
    name: str,
    dtype: str,
    shape: list[int],
    data: bytes | bytearray,
) -> None:
    names = [field.encode("ascii") for field in (scope, name, dtype)]
    out.write(struct.pack("<5i", *map(len, names), len(shape), len(data)))
    out.write(b"".join(names))
    out.write(struct.pack(f"<{len(shape)}i", *shape))
    out.write(data)


def layouts(conditioning: bool) -> list[list[Any]]:
    layout = Path(__file__).with_name("nucleo_layout.json").read_bytes()
    if hashlib.sha256(layout).hexdigest() != LAYOUT:
        raise ValueError("Unrecognized Nucleo conversion layout")
    records: list[list[Any]] = json.loads(layout)
    if len(records) != 361:
        raise ValueError("Incomplete Nucleo layout")
    if conditioning:
        extra = Path(__file__).with_name("nucleo_conditioning.json").read_bytes()
        if hashlib.sha256(extra).hexdigest() != CONDITION_LAYOUT:
            raise ValueError("Unrecognized conditioning layout")
        records.extend(json.loads(extra))
        records.sort(key=lambda r: (r[0], r[1]))
        if len(records) != 484 or len({(r[0], r[1]) for r in records}) != 484:
            raise ValueError("Incomplete or duplicated conditioning records")
    return records


def fleet_layout(
    templates: bool, regions: tuple[tuple[int, int, int], ...]
) -> list[list[Any]]:
    """Keep 361 base records and optionally the 58 template records."""
    records = [
        [scope, name, shape, pad, relocate(plan, regions)]
        for scope, name, shape, pad, plan in layouts(templates)
        if "/contact_map_module/" not in scope
    ]
    if len(records) != (419 if templates else 361):
        raise ValueError("Unexpected fleet record count")
    return records


def pdb_layout(templates: bool) -> list[list[Any]]:
    return fleet_layout(templates, PDB_REGIONS)


def convert(
    checkpoint: Path,
    output: Path,
    *,
    distilled2_no_templates: bool = False,
    conditioning: bool = False,
    pdb2_templates: bool = False,
    pdb1: bool = False,
    distilled_templates: int | None = None,
) -> None:
    if (
        sum(
            (
                distilled2_no_templates,
                conditioning,
                pdb2_templates,
                pdb1,
                distilled_templates is not None,
            )
        )
        > 1
    ):
        raise ValueError("Select one fleet or post-CASP profile")
    if output.exists():
        raise FileExistsError(f"Choose a new directory for the weights: {output}")
    if distilled_templates is not None:
        if distilled_templates not in DISTILLED_TEMPLATES:
            raise ValueError("Expected Distilled member 1, 2 or 3")
        source, expected = DISTILLED_TEMPLATES[distilled_templates]
        name = f"Distilled-{distilled_templates}.pt"
        regions = DISTILLED2_REGIONS if distilled_templates == 2 else DISTILLED_REGIONS
        records = fleet_layout(True, regions)
    elif pdb1:
        source, expected, name = PDB1, PDB1_RAW, "PDB-1.pt"
        records = pdb_layout(False)
    elif pdb2_templates:
        source, expected, name = PDB2, PDB2_RAW, "PDB-2.pt"
        records = pdb_layout(True)
    elif distilled2_no_templates:
        source, expected, name = DISTILLED2, DISTILLED2_RAW, "Distilled-2.pt"
        records = fleet_layout(False, DISTILLED2_REGIONS)
    else:
        source, expected, name = (
            CHECKPOINT,
            CONDITION_RAW if conditioning else RAW,
            "nucleo_post_casp.pt",
        )
        records = layouts(conditioning)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        raw = Path(directory) / "nucleo1.bin"
        with (
            checkpoint.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            if hashlib.sha256(data).hexdigest() != source:
                raise ValueError(f"Expected the released {name} (SHA-256 {source})")
            # The verified archive stores each tensor uncompressed. Treat it
            # only as bytes, without deserializing the embedded Python pickle.
            with (
                memoryview(data)[: len(data) // 4 * 4].cast("I") as src,
                raw.open("xb") as out,
            ):
                record(
                    out,
                    "__meta__",
                    "__identifier__",
                    "uint8",
                    [64],
                    b"nucleo1".ljust(64, b"\0"),
                )
                for scope, tensor_name, shape, pad, plan in records:
                    record(
                        out,
                        scope,
                        tensor_name,
                        "float32",
                        shape,
                        tensor(src, math.prod(shape), pad, plan),
                    )
        with raw.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(
                    "The converted model differs from the verified reference"
                )
        blob = raw.with_suffix(".bin.zst")
        subprocess.run(
            ["zstd", "-q", "-T2", "-3", str(raw), "-o", str(blob)], check=True
        )
        subprocess.run(["zstd", "-qt", str(blob)], check=True)
        output.mkdir()
        if source != CHECKPOINT:
            with blob.open("rb") as stream:
                compressed = hashlib.file_digest(stream, "sha256").hexdigest()
            receipt = Path(name).stem.lower().replace("-", "") + ".json"
            (output / receipt).write_text(
                json.dumps(
                    {
                        "checkpoint_sha256": source,
                        "raw_sha256": expected,
                        "compressed_sha256": compressed,
                        "templates": pdb2_templates or distilled_templates is not None,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        blob.rename(output / blob.name)
    print(f"Verified {len(records)} records, SHA-256 {expected} (uncompressed)")
    print(output / blob.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Released .pt checkpoint")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument(
        "--conditioning",
        action="store_true",
        help="Include post-CASP RNA template and contact weights for feat/nucleo1-conditioning",
    )
    profile.add_argument(
        "--distilled2-no-templates",
        action="store_true",
        help="Only Distilled-2.pt, with all template switches disabled during inference",
    )
    profile.add_argument(
        "--pdb2-templates",
        action="store_true",
        help="PDB-2.pt for fleet jobs with nonempty RNA templates and no contacts",
    )
    profile.add_argument(
        "--pdb1", action="store_true", help="PDB-1.pt with templates disabled"
    )
    profile.add_argument(
        "--distilled-templates",
        type=int,
        choices=tuple(DISTILLED_TEMPLATES),
        help="Distilled fleet member number for jobs with nonempty RNA templates and no contacts",
    )
    parser.add_argument("output", type=Path, help="Fresh --weights directory")
    args = parser.parse_args()
    convert(
        args.checkpoint,
        args.output,
        distilled2_no_templates=args.distilled2_no_templates,
        conditioning=args.conditioning,
        pdb2_templates=args.pdb2_templates,
        pdb1=args.pdb1,
        distilled_templates=args.distilled_templates,
    )
