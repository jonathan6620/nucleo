#!/usr/bin/env python3
"""Fold unconditioned RNA jobs from Nucleo JSON using cf-af3 in FP32."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Job:
    name: str
    sequences: tuple[str, ...]
    seed: int
    alignment: str = ""

    def directory(self) -> Path:
        return Path("_native") / self.name / str(self.seed)

    def af3(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dialect": "alphafold3",
            "version": 2,
            "modelSeeds": [self.seed],
            "sequences": [
                {
                    "rna": {
                        "id": chain,
                        "sequence": sequence,
                        "unpairedMsa": self.alignment,
                    }
                }
                for chain, sequence in zip("AB", self.sequences)
            ],
        }


def seeds(spec: str) -> list[int]:
    if not re.fullmatch(r"\d+(,\d+)*", spec, re.ASCII):
        raise ValueError("Expected comma-separated integer seeds")
    values = list(map(int, spec.split(",")))
    if max(values) >= 2**32 or len(values) != len(set(values)):
        raise ValueError("Use distinct seeds from 0 through 4294967295")
    return values


def jobs(data: bytes, requested: list[int]) -> list[Job]:
    inputs = json.loads(data)
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("Input must be a nonempty Nucleo JSON array")
    by_name: dict[str, tuple[str, ...]] = {}
    for entry in inputs:
        if not isinstance(entry, dict) or set(entry) != {"name", "sequences"}:
            raise ValueError(
                "Only name and sequences are supported. Conditioning would change the prediction."
            )
        name, chains = entry["name"], entry["sequences"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
            or name in by_name
        ):
            raise ValueError(f"Use unique simple target names, received {name!r}")
        if not isinstance(chains, list) or len(chains) not in (1, 2):
            raise ValueError(f"{name} needs one or two explicit RNA chains")
        sequences = []
        for chain in chains:
            if not isinstance(chain, dict) or set(chain) != {"rnaSequence"}:
                raise ValueError(f"{name} accepts only rnaSequence")
            rna = chain["rnaSequence"]
            if (
                not isinstance(rna, dict)
                or set(rna) != {"sequence", "count"}
                or type(rna["count"]) is not int
                or rna["count"] != 1
            ):
                raise ValueError(
                    f"{name} requires sequence and count equal to one for each chain"
                )
            seq = rna["sequence"]
            if not isinstance(seq, str) or not re.fullmatch("[ACGU]+", seq):
                raise ValueError(f"{name} must contain only A, C, G and U")
            sequences.append(seq)
        by_name[name] = tuple(sequences)
    return [
        Job(name, seqs, seed) for seed in requested for name, seqs in by_name.items()
    ]


def write(path: Path, data: object) -> None:
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def prepare(output: Path, cases: list[Job]) -> None:
    output.mkdir(parents=True)
    with (output / "batch.txt").open("x") as batch:
        for job in cases:
            relative = job.directory()
            (output / relative).mkdir(parents=True)
            write(output / relative / "input.json", job.af3())
            print(
                f"{relative}/fold.cif --job={relative}/input.json --seed={job.seed}",
                file=batch,
            )


def collect(
    directory: Path, job: Job, count: int
) -> list[tuple[int, Path, dict[str, Any]]]:
    # AF3 numbers files by draw. Nucleo numbers them by decreasing confidence.
    scores: dict[int, float] = {}
    if count > 1:
        with (directory / "fold_ranking_scores.csv").open() as f:
            for row in csv.DictReader(f):
                sample = int(row["sample"])
                if int(row["seed"]) != job.seed or sample in scores:
                    raise ValueError(f"Inconsistent sample or seed in {directory}")
                scores[sample] = float(row["ranking_score"])
        if set(scores) != set(range(count)):
            raise ValueError(f"Missing or extra samples in {directory}")
    records = []
    for i in range(count):
        stem = f"fold_sample{i}" if count > 1 else "fold"
        cif = directory / f"{stem}.cif"
        summary = json.loads(
            (directory / f"{stem}_summary_confidences.json").read_bytes()
        )
        if not cif.stat().st_size or not all(
            math.isfinite(summary[k])
            for k in (
                "ptm",
                "ptm_rna",
                "iptm",
                "ranking_score",
                "mean_plddt",
                "has_clash",
            )
        ):
            raise ValueError(f"Incomplete prediction for {cif}")
        if scores and summary["ranking_score"] != scores[i]:
            raise ValueError(f"Inconsistent ranking score for {cif}")
        summary["plddt"] = summary["mean_plddt"]
        summary["has_clash"] = bool(summary["has_clash"])
        records.append((i, cif, summary))
    return sorted(records, key=lambda item: -item[2]["ranking_score"])


def rank_outputs(output: Path, cases: list[Job], count: int) -> list[dict[str, Any]]:
    log = (output / "native.log").read_text()
    observed = re.findall(
        r"^nucleo1: release RNA conformers, first seed (\d+)$", log, re.M
    )
    if list(map(int, observed)) != [job.seed for job in cases]:
        raise ValueError(
            "Native build or job did not confirm the requested RNA seed stream. Check native.log."
        )
    plans = [collect(output / job.directory(), job, count) for job in cases]
    mapping = []
    for job, records in zip(cases, plans, strict=True):
        dest = output / job.name / f"seed_{job.seed}" / "predictions"
        dest.mkdir(parents=True)
        for rank, (draw, cif, summary) in enumerate(records):
            prefix = f"{job.name}_seed_{job.seed}_"
            shutil.copyfile(cif, dest / f"{prefix}sample_{rank}.cif")
            write(dest / f"{prefix}summary_confidence_sample_{rank}.json", summary)
            mapping.append(
                dict(
                    target=job.name,
                    seed=job.seed,
                    draw=draw,
                    rank=rank,
                    score=summary["ranking_score"],
                )
            )
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("cf-af3"))
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Directory prepared by af3/prepare_nucleo.py",
    )
    parser.add_argument("--input_json_path", type=Path, required=True)
    parser.add_argument(
        "--dump_dir", type=Path, required=True, help="New local output directory"
    )
    parser.add_argument("--seeds", type=seeds, default="101")
    parser.add_argument("--samples", "--sample_diffusion.N_sample", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.samples < 2**31:
        parser.error("samples must be positive and fit in a signed 32-bit integer")
    binary, weights = (
        args.binary.resolve(strict=True),
        args.weights.resolve(strict=True),
    )
    if not (weights / "nucleo1.bin.zst").is_file():
        parser.error("missing nucleo1.bin.zst in the supplied weights directory")
    if any(
        (weights / name).exists()
        for name in ("distilled2.json", "pdb2.json", "pdb1.json")
    ):
        parser.error("Fleet weights require the dedicated campaign evaluator")
    output: Path = args.dump_dir
    data = args.input_json_path.read_bytes()
    cases = jobs(data, args.seeds)
    prepare(output, cases)
    cmd = [
        str(binary),
        "--model=nucleo1",
        f"--weights={weights}",
        "--defaults",
        "--f32",
        "--recycles=9",
        "--steps=200",
        f"--samples={args.samples}",
        "--batch=batch.txt",
    ]
    print(f"Folding {len(cases)} jobs in FP32. See {output / 'native.log'}", flush=True)
    with (output / "native.log").open("xb") as log:
        subprocess.run(
            cmd, cwd=output, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    mapping = rank_outputs(output, cases, args.samples)
    write(
        output / "manifest.json",
        dict(
            binary=hashlib.sha256(binary.read_bytes()).hexdigest(),
            input=hashlib.sha256(data).hexdigest(),
            command=cmd,
            samples=mapping,
        ),
    )
    print(f"Verified {len(mapping)} ranked predictions in {output}")


if __name__ == "__main__":
    main()
