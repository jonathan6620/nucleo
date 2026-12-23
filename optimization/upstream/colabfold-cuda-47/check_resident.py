"""Compare the existing --batch interface to separate launches of the same build."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

# The guard scripts are copied together and run with python3 -I on the Dell.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_report import comparison, read, sha  # noqa: E402


def measure(build: str, prefix: str, samples: int, run: bool) -> dict[str, Any]:
    root = Path.cwd()
    binary = sha(root / build / "cf-af3")
    names = ["9CFN", "9NAM", "9E75"]
    hashes = {n: sha(root / "inputs" / f"{n}.json") for n in names}
    modes = ["separate", "batch"]
    wall: dict[str, list[float]] = {m: [] for m in modes}
    outputs: dict[str, str] = {}
    pairs = []
    previous = 0
    matched = 0
    minimum = []
    for i in range(6):
        ix = i // 2
        jobs = names[ix:] + names[:ix]
        order = modes if i % 2 == 0 else modes[::-1]
        for mode in order:
            total = 0.0
            groups = [jobs] if mode == "batch" else [[n] for n in jobs]
            for k, group in enumerate(groups):
                tag = f"{prefix}-{i}-{mode}-{k}"
                dest = root / "results" / tag
                if run:
                    study, parent = (
                        Path(os.environ["STUDY"]),
                        Path(os.environ["VALIDATION"]),
                    )
                    cmd = [
                        sys.executable,
                        "-I",
                        "tools/bench.py",
                        "--lock",
                        str(study / "dell_xps/gpu_cycle.lock"),
                        "--pause",
                        str(study / "PAUSED"),
                        "--pause",
                        str(parent / "PAUSED"),
                        "--pause",
                        str(parent / "impl135/PAUSED"),
                        tag,
                        build,
                        ",".join(group),
                        "--samples",
                        str(samples),
                    ]
                    subprocess.run(cmd, check=True, stdout=sys.stderr)
                stamp = (dest / "receipt.json").stat().st_mtime_ns
                data = read(dest, binary)
                flags = [
                    "--model=nucleo1",
                    f"--weights={root}/weights/converted",
                    "--defaults",
                    "--steps=200",
                    "--recycles=9",
                    f"--samples={samples}",
                    "--seed=404",
                ]
                if (
                    stamp <= previous
                    or data["settings"] != flags
                    or data["jobs"] != [[j, hashes[j]] for j in group]
                ):
                    raise ValueError(f"Wrong order, workload or settings in {tag}")
                previous = stamp
                for row in data["rows"]:
                    if (
                        row[1] != samples
                        or outputs.setdefault(row[0], row[-1]) != row[-1]
                    ):
                        raise ValueError(f"Output mismatch in {tag}")
                if mode == "batch":
                    matched += len(data["files"])
                minimum.append(data["free"])
                total += data["wall_ms"]
            wall[mode].append(round(total, 2))
        pairs.append(
            dict(first=order[0], jobs=jobs, wall_ms=[wall[m][-1] for m in modes])
        )
    return dict(
        prefix=prefix,
        build=build,
        binary_sha256=binary,
        samples=samples,
        modes=modes,
        inputs_sha256=hashes,
        output_list_sha256=outputs,
        matched_files=matched,
        minimum_free_mib=min(minimum),
        aggregate=comparison(wall["separate"], wall["batch"]),
        pairs=pairs,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build")
    p.add_argument("prefix")
    p.add_argument("samples", type=int, choices=(1, 5))
    p.add_argument(
        "--run",
        action="store_true",
        help="Run the trials first. By default just audit existing output.",
    )
    args = p.parse_args()
    print(
        json.dumps(
            measure(args.build, args.prefix, args.samples, args.run), sort_keys=True
        )
    )
