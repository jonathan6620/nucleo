"""Rehash every local file in a completed prefix sweep without copying any structures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def report(root: Path, ref: str, candidate: str, prefix: str) -> dict[str, Any]:
    hashes = {v: sha(root / v / "cf-af3") for v in (ref, candidate)}
    if len(set(hashes.values())) != 2:
        raise ValueError("Expected two different binaries")
    total = 0
    matched = 0
    free = []
    by_sample: dict[str, str] = {}
    for samples in (1, 5):
        manifest = hashlib.sha256()
        for lo in range(16, 194, 16):
            tag = f"{prefix}-{samples}-{lo}"
            jobs = [f"p{i:03d}" for i in range(lo, min(lo + 16, 194))]
            entries = [[job, sha(root / "inputs" / f"{job}.json")] for job in jobs]
            reference = {}
            for build in (ref, candidate):
                d = root / "results" / f"{tag}-{build}"
                data = json.loads((d / "receipt.json").read_bytes())
                guard = data["guard"]
                free.append(guard["min_free_mib"])
                flags = data["command"]
                required = [
                    "--model=nucleo1",
                    "--defaults",
                    "--seed=404",
                    "--steps=8",
                    "--recycles=0",
                    f"--samples={samples}",
                ]
                if (
                    "error" in data
                    or not guard["maps_checked"]
                    or data["jobs"] != entries
                    or data["binary"] != hashes[build]
                    or any(flag not in flags for flag in required)
                ):
                    raise ValueError(f"Invalid run or settings in {d}")
                outputs = {
                    str(f.relative_to(d)): sha(f)
                    for f in sorted(d.glob("*/*"))
                    if f.is_file()
                }
                if (
                    data["outputs"] != outputs
                    or len(outputs) != len(jobs) * {1: 3, 5: 19}[samples]
                ):
                    raise ValueError(f"Changed or missing files in {d}")
                if build == ref:
                    reference = outputs
                elif reference != outputs:
                    raise ValueError(f"Different predictions in {d}")
            total += len(jobs)
            matched += len(reference)
            manifest.update(json.dumps([entries, reference], sort_keys=True).encode())
        by_sample[str(samples)] = manifest.hexdigest()
    if min(free) < 1024:
        raise ValueError("GPU guard breached")
    return dict(
        prefix=prefix,
        binary_sha256=hashes,
        first_length=16,
        last_length=193,
        samples=[1, 5],
        passes=1,
        steps=8,
        seed=404,
        pairs=total,
        matched_files=matched,
        minimum_free_mib=min(free),
        inventory_sha256=by_sample,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference")
    p.add_argument("candidate")
    p.add_argument("prefix")
    args = p.parse_args()
    print(
        json.dumps(
            report(args.root, args.reference, args.candidate, args.prefix), indent=2
        )
    )
