"""Check that reversing job order preserves every native output byte."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse(directory: Path) -> tuple[dict[str, str], dict[str, Any]]:
    receipt = json.loads((directory / "receipt.json").read_bytes())
    guard = receipt["guard"]
    if "error" in receipt or guard["min_free_mib"] < 1024 or not guard["maps_checked"]:
        raise ValueError(f"Unverified run in {directory}")
    files = {}
    for key, known in receipt["outputs"].items():
        code, sep, name = key.partition("-")
        if not sep or not code.isdigit() or name in files:
            raise ValueError(f"Bad identifier {key}")
        actual = hashlib.sha256((directory / key).read_bytes()).hexdigest()
        if actual != known:
            raise ValueError(f"Changed output {key}")
        files[name] = known
    return files, receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    a, r1 = parse(args.first)
    b, r2 = parse(args.second)
    if (
        r1["jobs"] != r2["jobs"][::-1]
        or r1["binary"] != r2["binary"]
        or r1["command"][:-1] != r2["command"][:-1]
        or not all(r["command"][-1].startswith("--batch=") for r in [r1, r2])
    ):
        raise ValueError("Expect identical settings and reversed job order")
    if not a or set(a) != set(b):
        raise ValueError("Missing files")
    different = [f for f in a if a[f] != b[f]]
    structure_count = sum(name.endswith(".pdb") and "sample" in name for name in a)
    report = dict(
        binary=r1["binary"],
        settings=r1["command"][1:-1],
        orders=[[n for n, _ in r["jobs"]] for r in [r1, r2]],
        files=len(a),
        structures=structure_count,
        changed=different,
        minimum_free_mib=min(r1["guard"]["min_free_mib"], r2["guard"]["min_free_mib"]),
        samples_of_loaded_libraries=[r["guard"]["maps_checked"] for r in (r1, r2)],
    )
    report["settings"] = [
        flag for flag in report["settings"] if not flag.startswith("--weights=")
    ]
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)
    if different:
        raise SystemExit("Different output files")


if __name__ == "__main__":
    main()
