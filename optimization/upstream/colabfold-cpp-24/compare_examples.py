"""Compare each native example with the unmodified source that owns that dialect."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

FAMILIES = (
    "alphafold3",
    "openbind0",
    "boltz2",
    "intellifold2",
    "rosettafold3",
    "chai1",
    "protenix2",
    "mol1",
    "opendde",
    "opendde_v2",
    "helico",
    "nucleo1",
)
REFUSALS = {
    ("helico", "alphafold_input.json"): b"helico reads no alignment",
    ("nucleo1", "alphafold_input.json"): b"nucleo1 takes no template",
}


def run(
    binary: str, family: str, job: Path, expected: bytes | None
) -> tuple[int, dict[str, str] | bytes]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        proc = subprocess.run(
            [
                binary,
                "af3-featurise",
                str(out),
                "--no-weights",
                "--wide-tokens",
                "--seed=7",
                f"--ccd={os.environ['LOCALFOLD_TEST_CCD']}",
                f"--family={family}",
                f"--job={job}",
            ],
            capture_output=True,
            timeout=60,
        )
        if expected and proc.returncode == 1 and expected in proc.stderr:
            return proc.returncode, proc.stderr
        if expected or proc.returncode:
            raise RuntimeError((job.name, family, proc.returncode, proc.stderr[:400]))
        for name in ("model.bin", "model.idx"):
            if not (out / name).stat().st_size:
                raise ValueError(f"{family} produced an empty {name} for {job.name}")
        return 0, {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.rglob("*")
            if p.is_file()
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "contributor", "candidate", "examples"):
        parser.add_argument(field)
    parser.add_argument(
        "revision", nargs="?", choices=("0cd0bc4", "372897a"), default="0cd0bc4"
    )
    args = parser.parse_args()
    refusals = REFUSALS.copy()
    if args.revision == "372897a":
        # Upstream now checks link valence. Require the exact same diagnostic on both sides.
        refusals["rosettafold3", "alphafold_input.json"] = (
            b"unresolved link valence at HY3/CA"
        )
    jobs = sorted(Path(args.examples).glob("*.json"))
    if len(jobs) != 14:
        raise ValueError(f"Expected the 14 pinned jobs, found {len(jobs)}")
    counts: Counter[str] = Counter()
    for family in FAMILIES:
        reference = args.contributor if family == "nucleo1" else args.base
        for job in jobs:
            expected = refusals.get((family, job.name))
            old = run(reference, family, job, expected)
            new = run(args.candidate, family, job, expected)
            if old != new:
                counts["different"] += 1
                print("DIFFERENT", family, job.name, old[0], new[0], flush=True)
                if isinstance(old[1], dict) and isinstance(new[1], dict):
                    names = old[1].keys() | new[1].keys()
                    print(sorted(n for n in names if old[1].get(n) != new[1].get(n)))
                else:
                    print(str(old[1])[:200], str(new[1])[:200])
            else:
                counts["refusals" if old[0] else "exports"] += 1
        print(family, dict(counts), flush=True)
    if counts != {
        "exports": len(jobs) * len(FAMILIES) - len(refusals),
        "refusals": len(refusals),
    }:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
