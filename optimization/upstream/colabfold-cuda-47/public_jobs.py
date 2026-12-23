"""Make offline native test jobs from the public monomer fixtures only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fixtures(root: Path, output: Path, prefixes: bool) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name in ("9CFN", "9NAM", "9E75", "9KGG"):
        src = root / "agentic/benchmark/inputs_public" / name / "input.json"
        (job,) = json.loads(src.read_bytes())
        (chain,) = job["sequences"]
        rna = chain["rnaSequence"]
        seq = rna["sequence"]
        if rna["count"] != 1 or not seq or set(seq) - set("ACGU"):
            raise ValueError(f"Expected one canonical RNA in {src}")
        data = {
            "name": name,
            "dialect": "alphafold3",
            "version": 2,
            "modelSeeds": [404],
            "sequences": [{"rna": {"id": "A", "sequence": seq, "unpairedMsa": ""}}],
        }
        (output / f"{name}.json").write_text(json.dumps(data) + "\n")
        print(name, len(seq))
        if prefixes and name == "9KGG":
            if len(seq) < 193:
                raise ValueError("Prefix fixture is too short")
            for size in range(16, 194):
                job_name = f"p{size:03d}"
                item = dict(
                    data,
                    name=job_name,
                    sequences=[
                        {"rna": {"id": "A", "sequence": seq[:size], "unpairedMsa": ""}}
                    ],
                )
                (output / f"{job_name}.json").write_text(json.dumps(item) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefixes", action="store_true")
    args = parser.parse_args()
    fixtures(args.root, args.output, args.prefixes)
