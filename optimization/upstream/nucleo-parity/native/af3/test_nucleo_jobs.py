"""Release stream and seed precedence regression test for a built cf-af3.

python3 -IS af3/test_nucleo_jobs.py WEIGHTS NEW_DIRECTORY
Short folds exercise the job interface. They are not accuracy measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path


def same(a: Path, b: Path) -> None:
    if a.read_bytes() != b.read_bytes():
        raise ValueError(f"Expected identical files {a}, {b}")


def exercise(binary: Path, weights: Path, work: Path) -> None:
    work.mkdir(parents=True)
    job = work / "rna.json"
    # A short synthetic input exercises all four base types and both ends.
    job.write_text(
        json.dumps(
            {
                "dialect": "alphafold3",
                "version": 2,
                "name": "seed-test",
                "modelSeeds": [404],
                "sequences": [
                    {
                        "rna": {
                            "id": "A",
                            "sequence": "AUGCUACCGAAAGGUAACGUACGAUGCAGCAU",
                            "unpairedMsa": "",
                        }
                    }
                ],
            }
        )
    )
    cmd = [
        str(binary),
        "--model=nucleo1",
        f"--weights={weights}",
        "--defaults",
        "--f32",
        "--steps=4",
        "--recycles=1",
        "--samples=1",
    ]

    def launch(
        name: str, expected: list[int], flags: list[str], lines: list[str] | None = None
    ) -> Path:
        directory = work / name
        directory.mkdir()
        if lines:
            (directory / "batch.txt").write_text(
                "\n".join(
                    f"case{i}.pdb --job=../rna.json {line}"
                    for i, line in enumerate(lines)
                )
                + "\n"
            )
            extra = ["--batch=batch.txt"]
        else:
            extra = ["--job=../rna.json", "--out=fold.pdb"]
        with (directory / "run.log").open("xb") as log:
            subprocess.run(
                cmd + flags + extra,
                cwd=directory,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        labels = re.findall(
            r"^nucleo1: release RNA conformers, first seed (\d+)$",
            (directory / "run.log").read_text(),
            re.M,
        )
        if list(map(int, labels)) != expected:
            raise ValueError(f"{name}: wrong seed stream {labels}")
        return directory

    first = launch("from-json", [404], [])
    second = launch("explicit", [919], ["--seed=919"])
    if (first / "fold.pdb").read_bytes() == (second / "fold.pdb").read_bytes():
        raise ValueError("Two distinct seeds produced the same structure")
    batch = launch(
        "batch",
        [919, 404, 919, 919, 404, 919, 919],
        ["--seed=919"],
        [
            "",
            "--seed=404",
            "",
            "--schedule=karras --update=euler",
            "--seeds=404,919",
            "--samples=5",
            "--samples=6",
        ],
    )

    def compare(directory: Path, label: str, expected: Path, ref: str = "fold") -> None:
        for suffix in (".pdb", "_summary_confidences.json", "_confidences.json"):
            same(directory / (label + suffix), expected / (ref + suffix))

    for i, want in enumerate([second, first, second, second]):
        compare(batch, f"case{i}", want)
    compare(batch, "case4_seed404_sample0", first)
    compare(batch, "case4_seed919_sample0", second)
    with (batch / "case4_ranking_scores.csv").open() as f:
        if [(r["seed"], r["sample"]) for r in csv.DictReader(f)] != [
            ("404", "0"),
            ("919", "0"),
        ]:
            raise ValueError("Incorrect labels in a multi-seed job")
    for i in range(5):
        compare(batch, f"case6_sample{i}", batch, f"case5_sample{i}")
    if not (batch / "case6_sample5.pdb").stat().st_size:
        raise ValueError("Missing second diffusion chunk")
    inherited = launch(
        "inherited",
        [919, 404, 919],
        ["--seeds=404,919"],
        ["--seed=919", "", "--seeds=919,404"],
    )
    compare(inherited, "case0", second)
    for i in [1, 2]:
        compare(inherited, f"case{i}_seed404_sample0", first)
        compare(inherited, f"case{i}_seed919_sample0", second)
    different = launch(
        "alternative",
        [919],
        ["--seed=919", "--update=exponential", "--schedule=geometric"],
    )
    if (different / "fold.pdb").read_bytes() == (second / "fold.pdb").read_bytes():
        raise ValueError("Explicit sampler override had no effect")
    print(
        "Single, batch, seed precedence, multi-seed, chunking and explicit sampler checks passed"
    )
    print("Binary SHA-256", hashlib.sha256(binary.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=Path(__file__).resolve().parents[1] / "cf-af3"
    )
    a = parser.parse_args()
    exercise(
        a.binary.resolve(strict=True),
        a.weights.resolve(strict=True),
        a.output.resolve(),
    )
