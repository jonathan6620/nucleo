#!/usr/bin/env python3
"""Convert the pinned post-CASP release to nucleo1.bin.zst (stdlib and zstd)."""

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


def convert(checkpoint: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new directory for the weights: {output}")
    layout = Path(__file__).with_name("nucleo_layout.json").read_bytes()
    if hashlib.sha256(layout).hexdigest() != LAYOUT:
        raise ValueError("Unrecognized Nucleo conversion layout")
    records = json.loads(layout)
    if len(records) != 361:
        raise ValueError("Incomplete Nucleo layout")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        raw = Path(directory) / "nucleo1.bin"
        with (
            checkpoint.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
        ):
            if hashlib.sha256(data).hexdigest() != CHECKPOINT:
                raise ValueError(
                    "Expected the released nucleo_post_casp.pt (SHA-256 "
                    + CHECKPOINT
                    + ")"
                )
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
                for scope, name, shape, pad, plan in records:
                    record(
                        out,
                        scope,
                        name,
                        "float32",
                        shape,
                        tensor(src, math.prod(shape), pad, plan),
                    )
        with raw.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != RAW:
                raise ValueError(
                    "The converted model differs from the verified reference"
                )
        blob = raw.with_suffix(".bin.zst")
        subprocess.run(
            ["zstd", "-q", "-T2", "-3", str(raw), "-o", str(blob)], check=True
        )
        subprocess.run(["zstd", "-qt", str(blob)], check=True)
        output.mkdir()
        blob.rename(output / blob.name)
    print(f"Verified {len(records)} records, SHA-256 {RAW} (uncompressed)")
    print(output / blob.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Released nucleo_post_casp.pt")
    parser.add_argument("output", type=Path, help="Fresh --weights directory")
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
