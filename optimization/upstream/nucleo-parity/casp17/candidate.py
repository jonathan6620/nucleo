"""Launch one resident cf-af3 batch, or read existing Nucleo predictions."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from panel import N, SEED, Row, require, sha

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
import predict  # noqa: E402


@dataclass(frozen=True)
class Prediction:
    path: Path
    rank: int
    draw: int | None
    confidence: Row


def release_files(root: Path, target: str) -> list[Prediction]:
    folder = root / target / f"seed_{SEED}" / "predictions"
    prefix = f"{target}_seed_{SEED}_"
    paths = [folder / f"{prefix}sample_{i}.cif" for i in range(N)]
    require(
        set(folder.glob(f"{prefix}sample_*.cif")) == set(paths),
        f"Need five CIFs for {target}",
    )
    rows = []
    for rank, path in enumerate(paths):
        summary = folder / f"{prefix}summary_confidence_sample_{rank}.json"
        data = json.loads(summary.read_bytes()) if summary.is_file() else {}
        rows.append(Prediction(path, rank, None, data))
    return rows


def same_selection(selected: Path, sample: Path) -> bool:
    """cf-af3 names the data block and entry after the destination file."""

    def content(path: Path) -> bytes:
        data = path.read_bytes()
        name = path.stem.encode("ascii")
        if data.startswith(b"data_" + name + b"\n"):
            data = data.replace(b"data_" + name + b"\n", b"data_model\n", 1)
        return data.replace(
            b"\n_entry.id '" + name + b"'\n", b"\n_entry.id 'model'\n", 1
        )

    return content(selected) == content(sample)


def read_native(work: Path, name: str) -> list[Prediction]:
    base = work / "_native" / name / str(SEED)
    scores: dict[int, float] = {}
    with (base / "fold_ranking_scores.csv").open() as f:
        for row in csv.DictReader(f):
            draw = int(row["sample"])
            require(
                draw not in scores and int(row["seed"]) == SEED,
                f"Duplicate draw or wrong seed on {name}",
            )
            score = float(row["ranking_score"])
            require(math.isfinite(score), "Non-finite ranking score")
            scores[draw] = score
    require(set(scores) == set(range(N)), f"Expected draws 0 to 4 on {name}")
    rows = []
    for rank, draw in enumerate(sorted(range(N), key=lambda i: -scores[i])):
        stem = f"fold_sample{draw}"
        summary = json.loads((base / f"{stem}_summary_confidences.json").read_bytes())
        # Old ports round the summary. The CSV is the native ranking authority.
        summary["ranking_score"] = scores[draw]
        summary["plddt"] = summary["mean_plddt"]
        rows.append(Prediction(base / f"{stem}.cif", rank, draw, summary))
    require(
        same_selection(base / "fold.cif", rows[0].path),
        "Selected file disagrees with CSV",
    )
    return rows


def read_batch(work: Path, jobs: list[Row]) -> dict[str, list[Prediction]]:
    """Require the exact requested inputs and draw seeds, including on replay."""
    cases = predict.jobs(json.dumps(jobs).encode(), [SEED])
    expected = []
    for case in cases:
        relative = case.directory()
        actual = json.loads((work / relative / "input.json").read_bytes())
        require(actual == case.af3(), f"Wrong input for {case.name}")
        expected.append(
            f"{relative}/fold.cif --job={relative}/input.json --seed={SEED}"
        )
    require(
        (work / "batch.txt").read_text().splitlines() == expected,
        "Unexpected batch or seed",
    )
    return {case.name: read_native(work, case.name) for case in cases}


def run_native(
    jobs: list[Row],
    binary: Path,
    weights: Path,
    work: Path,
    lock: Path | None,
    pauses: list[Path],
) -> tuple[dict[str, list[Prediction]], Row]:
    exe = binary.resolve(strict=True)
    binary_digest = sha(exe)
    model = weights.resolve(strict=True)
    require((model / "nucleo1.bin.zst").is_file(), "Expected converted Nucleo weights")
    cases = predict.jobs(json.dumps(jobs).encode(), [SEED])
    predict.prepare(work, cases)
    args = [
        str(exe),
        "--model=nucleo1",
        f"--weights={model}",
        "--defaults",
        "--f32",
        "--recycles=9",
        "--steps=200",
        f"--samples={N}",
        "--batch=batch.txt",
    ]
    timeout = 300 * len(jobs)
    guard_data = None
    if lock is not None:
        import fcntl

        sys.path.insert(0, str(KIT.parent / "colabfold-cuda-47"))
        import bench

        # Use the same lock, pause files and live process checks as the Dell tests.
        flags = [p.resolve() for p in pauses]
        with lock.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            guard = bench.Guard(flags)
            try:
                here = Path.cwd()
                try:
                    os.chdir(work)
                    seconds = bench.run(args, Path.cwd(), guard, timeout)
                finally:
                    os.chdir(here)
                guard_data = guard.report()
            finally:
                guard.nv.nvmlShutdown()
    else:
        require(not pauses, "Use --lock with --pause")
        with (work / "log").open("xb") as stream:
            start = time.monotonic()
            subprocess.run(
                args,
                cwd=work,
                check=True,
                timeout=timeout,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            seconds = time.monotonic() - start
    outputs = read_batch(work, jobs)
    require(sha(exe) == binary_digest, "The binary changed during evaluation")
    log = (work / "log").read_text()
    return outputs, dict(
        binary_sha256=binary_digest,
        compressed_weights_sha256=sha(model / "nucleo1.bin.zst"),
        flags=args[3:],
        process_s=round(seconds, 4),
        guard=guard_data,
        sampler_confirmations=log.count(
            f"nucleo1: release RNA conformers, first seed {SEED}\n"
        ),
        log_sha256=sha(work / "log"),
    )
