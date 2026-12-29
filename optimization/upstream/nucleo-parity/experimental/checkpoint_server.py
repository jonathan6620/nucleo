"""Prepare and rank 75 post-CASP draws per public CASP17 target without PyTorch."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import panel

Row = dict[str, Any]
MODEL = "nucleo_post_casp"
TARGETS = fleet.SERVER
SOURCE = HERE / "checkpoint_inputs.sha256"
SEEDS = tuple(range(101, 116))
DIMER_MSA = "eval_internal/RNA_MSA/MOL11BAMHIDIMER_1/rnacentral.a3m"


def sources() -> dict[str, dict[str, str]]:
    entries = {}
    for row in SOURCE.read_text().splitlines():
        sha, key = row.split()
        if key in entries or len(sha) != 64:
            raise ValueError("invalid or repeated input")
        entries[key] = {"path": key, "sha256": sha}
    expected = {DIMER_MSA}
    for n in TARGETS:
        if n != fleet.DIMER:
            spec = panel.PANEL[n]
            expected.add(spec["msa"]["path"])
            if any(
                entries.get(spec[k]["path"]) != spec[k] for k in ("msa", "template")
            ):
                raise ValueError("unexpected monomer input")
        for letter in "AB"[: fleet.chains(n)]:
            expected.add(
                f"eval_internal/templates_mmseqs/{n}_{letter}.templates.csv.gz"
            )
    if set(entries) != expected:
        raise ValueError("unexpected post-CASP manifest")
    return entries


def query(data: Path, n: str) -> Row:
    if n not in TARGETS:
        raise ValueError("expected a public CASP17 server target")
    if n != fleet.DIMER:
        return panel.input_job(data, n, True)
    spec = sources()
    msa = panel.checked(data, spec[DIMER_MSA]).decode()
    seq = msa.splitlines()[1]
    if not msa.startswith(">") or len(seq) != 105 or set(seq) - set("ACGU"):
        raise ValueError("unexpected R2305 alignment")
    return {
        "name": n,
        "dialect": "alphafold3",
        "version": 2,
        "sequences": [
            {"rna": {"id": ch, "sequence": seq, "unpairedMsa": msa}} for ch in "AB"
        ],
    }


def verify(data: Path) -> None:
    specs = sources()
    for entry in specs.values():
        panel.checked(data, entry)
    for n in TARGETS:
        job = query(data, n)
        for chain in job["sequences"]:
            ch = chain["rna"]
            path = f"eval_internal/templates_mmseqs/{n}_{ch['id']}.templates.csv.gz"
            raw = gzip.decompress(panel.checked(data, specs[path])).decode()
            rows = list(csv.DictReader(io.StringIO(raw)))
            if "".join(r["resname"] for r in rows) != ch["sequence"]:
                raise ValueError("template sequence differs")
            if n != "TC19Z" and any(
                v not in ("", "NA", "NaN", "nan")
                and math.isfinite(float(v))
                and float(v) > -99999999
                for r in rows
                for k, v in r.items()
                if k.startswith("x_")
            ):
                raise ValueError("unexpected template in an unconditioned case")


def original(data: Path) -> list[Row]:
    jobs = []
    for n in TARGETS:
        if n == fleet.DIMER:
            chain = query(data, n)["sequences"][0]["rna"]
            item = {
                "sequence": chain["sequence"],
                "count": 2,
                "unpairedMsaPath": str(data.resolve() / DIMER_MSA),
            }
            jobs.append({"name": n, "sequences": [{"rnaSequence": item}]})
        else:
            jobs.extend(panel.release_input(data, [n], "matched"))
    return jobs


def files(data: Path, runner: str) -> dict[str, bytes]:
    verify(data)
    if runner == "release":
        return {
            "input.json": (
                json.dumps(original(data), sort_keys=True, indent=2, allow_nan=False)
                + "\n"
            ).encode()
        }
    if runner != "native":
        raise ValueError("unknown runner")
    result = {}
    lines = []
    jobs = {n: query(data, n) for n in TARGETS}
    for seed in SEEDS:
        for n, job in jobs.items():
            stem = f"{n}_{seed}"
            lines.append(fleet.batch_line(stem, seed))
            result[stem + "/input.json"] = (
                json.dumps({**job, "modelSeeds": [seed]}, sort_keys=True) + "\n"
            ).encode()
    result["batch.txt"] = ("\n".join(lines) + "\n").encode()
    return result


def draws(run: Path, n: str, runner: str) -> list[Row]:
    rows: list[Row] = []
    if n not in TARGETS or runner not in ("native", "release"):
        raise ValueError("unexpected target or runner")
    for seed in SEEDS:
        if runner == "native":
            batch = panel.native_draws(run, run / f"{n}_{seed}", seed)
        else:
            folder = run / "output" / n / f"seed_{seed}" / "predictions"
            batch, _ = panel.release_draws(folder, n, seed)
            for r in batch:
                r["model"] = str((folder / Path(r["model"]).name).relative_to(run))
        rows.extend({**r, "member": MODEL} for r in batch)
    return rows


def ranked(rows: list[Row]) -> list[Row]:
    keys = {(s, k) for s in SEEDS for k in range(5)}
    if (
        len(rows) != 75
        or {(r["seed"], r["index"]) for r in rows} != keys
        or any(r["member"] != MODEL or not 0 < float(r["plddt"]) <= 100 for r in rows)
    ):
        raise ValueError("invalid post-CASP draw set")
    return sorted(rows, key=lambda r: (-r["plddt"], r["seed"], r["index"]))


def selection(data: Path, run: Path, runner: str) -> Row:
    hashes = {}
    for key, raw in files(data, runner).items():
        if (run / key).read_bytes() != raw:
            raise ValueError(f"input changed in {key}")
        hashes[key] = hashlib.sha256(raw).hexdigest()
    chosen = {}
    for n in TARGETS:
        pool = ranked(draws(run, n, runner))
        if len({r["sha256"] for r in pool}) != 75:
            raise ValueError(f"repeated prediction for {n}")
        chosen[n] = {
            "top": pool[:5],
            "digest": hashlib.sha256(
                json.dumps(pool, sort_keys=True, allow_nan=False).encode()
            ).hexdigest(),
        }
    return {"runner": runner, "inputs": hashes, "targets": chosen}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fetch", "prepare", "select"])
    cli.add_argument("--runner", choices=("native", "release"), default="native")
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.action == "fetch":
        for spec in sources().values():
            panel.fetch(args.features, spec)
        verify(args.features)
    elif args.out is None:
        cli.error("choose a run with --out")
    elif args.action == "prepare":
        inputs = files(args.features, args.runner)
        args.out.mkdir(parents=True)
        for name, data in inputs.items():
            path = args.out / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    else:
        picks = selection(args.features, args.out, args.runner)
        with (args.out / "selected.json").open("x") as fp:
            json.dump(picks, fp, indent=2, sort_keys=True, allow_nan=False)
            fp.write("\n")


if __name__ == "__main__":
    main()
