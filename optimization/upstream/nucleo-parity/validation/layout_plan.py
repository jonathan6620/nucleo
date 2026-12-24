"""Regenerate a copy-only conversion plan from the two pinned files. Developer tool."""

from __future__ import annotations

import argparse
import io
import json
import math
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "colabfold-cuda-47"))
from prepare_weights import CHECKPOINT, CONVERTER, ReleaseReader, digest  # noqa: E402

CONDITION_CONVERTER = "8254382384a8e7d183ff71bd0ca4e4eec3a26a506b047171d5db89c0dc685096"


def partition(tag: np.ndarray[Any, Any], lanes: int) -> tuple[int, int]:
    assert tag.ndim == 1
    # Find the long regular inner operation. The first axis is normally
    # the input columns, with two interleaved streams for triangle A/B.
    if len(tag) % lanes or len(tag) < 2 * lanes:
        return 1, 1
    step = int(tag[lanes]) - int(tag[0])
    if step < 0:
        return 1, 1
    head = tag[: min(len(tag), 32768)]
    bad = np.flatnonzero((head[lanes:] - head[:-lanes]) != step)
    run = (int(bad[0]) // lanes + 1) if len(bad) else len(head) // lanes
    run = math.gcd(run, len(tag) // lanes)
    if run < 2:
        return 1, 1
    # Exceptionally, a concatenated row joins different widths.
    while run > 1:
        block = lanes * run
        ok = True
        for start in range(0, len(tag), block * max(1, 500000 // block)):
            part = tag[start : start + block * max(1, 500000 // block)].reshape(
                -1, run, lanes
            )
            wrong = (part[:, 1:, :] - part[:, :-1, :]) != step
            if wrong.any():
                run = math.gcd(run, int(np.nonzero(wrong)[1][0]) + 1)
                ok = False
                break
        if ok:
            return run, step
    return 1, 1


def encode(tag: np.ndarray[Any, Any]) -> Any:
    if not len(tag):
        raise ValueError("empty")
    if len(tag) <= 4:
        return list(map(int, tag))
    best = (1, 1, 1)
    for lanes in (1, 2):
        run, step = partition(tag, lanes)
        if run > best[0]:
            best = (run, step, lanes)
        if run >= 128:
            break
    run, step, lanes = best
    if run == 1:
        if len(tag) > 2048:
            raise ValueError((len(tag), tag[:10]))
        return list(map(int, tag))
    bases = tag.reshape(-1, run, lanes)[:, 0, :].reshape(-1)
    return dict(count=run, stride=step, lanes=lanes, starts=encode(bases))


class CopyOffsets(ReleaseReader):
    def persistent_load(self, pid: Any) -> bytes:
        kind, dtype, key, location, size = pid
        assert (kind, dtype, location) == ("storage", "float32", "cpu")
        item = self.archive.getinfo(f"archive/data/{key}")
        assert not item.compress_type and item.file_size == 4 * size
        if size == 39:  # confidence bin edges are checked and never emitted
            return self.archive.read(item)
        f = self.archive.fp
        assert f is not None
        f.seek(item.header_offset + 26)
        n, e = struct.unpack("<2H", f.read(4))
        offset = f.tell() + n + e
        assert offset % 4 == 0 and 0 < offset // 4 < 1 << 29
        return np.arange(offset // 4, offset // 4 + size, dtype="<u4").tobytes()


def build(
    release: Path, converter: Path, dest: Path, conditioning: bool = False
) -> None:
    with release.open("rb") as f:
        if digest(f) != CHECKPOINT:
            raise ValueError("Expected the pinned Nucleo checkpoint")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            model = CopyOffsets(z).load()
    mod: dict[str, Any] = {"__name__": "verified_converter", "__file__": str(converter)}
    raw = converter.read_bytes()
    if digest(io.BytesIO(raw)) != (CONDITION_CONVERTER if conditioning else CONVERTER):
        raise ValueError("converter")
    exec(compile(raw, str(converter), "exec"), mod)
    records, stats = mod["convert_state_dict"](
        model["model"], nucleo_config=model["nucleo_config"]
    )
    assert (
        stats["mapped_checkpoint_tensors"],
        stats["unaccounted_tensors"],
        len(records),
    ) == ((4446, 0, 484) if conditioning else (4083, 0, 361))
    plan = []
    for scope, key, value in sorted(records, key=lambda t: t[:2]):
        a = np.ascontiguousarray(value).view("<u4").reshape(-1)
        try:
            if a[-1] == 0:
                assert (
                    "/msa_stack/" in scope
                    and value.shape[0] == 4
                    and not a[3 * len(a) // 4 :].any()
                )
                a = a[: 3 * len(a) // 4]
            assert a.max() < release.stat().st_size // 4 and a.min() >= 700000 // 4
            layout = encode(a)
        except Exception:
            print("Problem", scope, key, value.shape, a.min(), a.max(), flush=True)
            raise
        plan.append([scope, key, list(value.shape), int(value.size - a.size), layout])
    if conditioning:
        path = Path(__file__).resolve().parents[1] / "native/af3/nucleo_layout.json"
        base = json.loads(path.read_bytes())
        keys = {(r[0], r[1]) for r in base}
        if len(keys) != 361 or [r for r in plan if (r[0], r[1]) in keys] != base:
            raise ValueError("The conditioning converter changes the base layout")
        plan = [r for r in plan if (r[0], r[1]) not in keys]
        if len({(r[0], r[1]) for r in plan}) != 123:
            raise ValueError("Unexpected conditioning records")
    with dest.open("x") as out:
        out.write(
            "[\n"
            + ",\n".join(json.dumps(item, separators=(",", ":")) for item in plan)
            + "\n]\n"
        )
    print("Generated", len(plan), "records", dest.stat().st_size, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("converter", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--conditioning",
        action="store_true",
        help="Verify all base records and export only the new contact and template offsets",
    )
    args = parser.parse_args()
    build(args.release, args.converter, args.dest, args.conditioning)
