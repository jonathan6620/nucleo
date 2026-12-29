"""Prepare and select the public fleet panel with the Python standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel
import paper_fleet as paper

Row = dict[str, Any]
MEMBERS = ("Distilled-3", "Distilled-2", "Distilled-1", "PDB-1", "PDB-2")
RNA_ONLY = {"Distilled-1", "PDB-2"}
SEEDS = (101, 102, 103)
SOURCE = HERE / "fleet_inputs.sha256"
# Number of query residues, then the number of C1' atoms in each archived slot.
# These are inputs only. No model in casp17/ is an experimental reference.
CASP17: dict[str, tuple[int, tuple[int, ...]]] = {
    "R2350": (389, (389,) * 4),
    "R2351": (389, (389,) * 4),
    "R2352": (389, (389,) * 4),
    "R2353": (394, (394,) * 4),
    "R2429": (345, (260,)),
    "R2452": (51, (46,) * 4),
    "R2454": (22, (13,) * 3),
}
CASP_SOURCE = HERE / "casp17_inputs.sha256"


def archived_sources(name: str) -> dict[str, dict[str, str]]:
    """Use only the three pinned inputs from this target's public record."""
    if name not in CASP17:
        raise ValueError(f"unknown CASP17 target {name}")
    items = {}
    for line in CASP_SOURCE.read_text().splitlines():
        digest, path = line.split()
        p = Path(path)
        if p.parts[:3] != ("casp17", name, "inputs"):
            continue
        if p.name == "bare_input.json":
            key = "input.json"
        elif p.name.endswith(".templates.csv"):
            key = "A.templates.csv"
        elif p.suffix == ".a3m":
            key = "msa"
        else:
            raise ValueError(f"unexpected archived input {path}")
        if key in items or ".." in p.parts:
            raise ValueError(f"invalid archived input {path}")
        items[key] = {"path": path, "sha256": digest}
    if set(items) != {"input.json", "A.templates.csv", "msa"}:
        raise ValueError(f"incomplete archived manifest for {name}")
    return items


DIMER = "MOL11BAMHIDIMER"
SERVER = ("MOL13", DIMER, "MOL14", "MOL9", "TC19Z")


def with_reference() -> set[str]:
    return set(panel.PANEL) | set(paper.CASES) | {DIMER}


def reference(name: str) -> dict[str, str]:
    if name in paper.CASES:
        return dict(paper.CASES[name]["reference"])
    if name == DIMER:
        return {
            "path": "benchmark/data/gt/internal/mol11bamhidimer.pdb",
            "sha256": "26f362f84d14173abb19287b50dc2e4c3912569112bd2ca2da33a2490c0daf80",
        }
    if name not in panel.PANEL:
        raise ValueError(f"no experimental reference registered for {name}")
    return dict(panel.PANEL[name]["reference"])


def chains(name: str) -> int:
    """Number of RNA chains, excluding any ligands."""
    if name in paper.CASES:
        return len(paper.CASES[name]["rna"])
    return 2 if name == DIMER else 1


def length(name: str) -> int:
    """Total number of RNA residues across all chains."""
    if name in paper.CASES:
        return int(sum(paper.CASES[name]["rna"]))
    if name == DIMER:
        return 210
    if name in CASP17:
        return CASP17[name][0]
    return int(panel.PANEL[name]["length"])


# DNA lengths in chain order, RNA chain in the reference and resolved RNA count.
# scoring.prep retains DNA on the model side. Scoring still maps the RNA alone.
DNA_CASES: dict[str, tuple[tuple[int, ...], str, int]] = {
    "23VW": ((39, 39), "D", 52),
    "9LIQ": ((4,), "A", 190),
    "9JFO": ((42, 42), "A", 131),
    "9K2Z": ((49, 14), "A", 313),
}


def scored_layout(rec: Any, name: str, member: str | None) -> bool:
    """Check the nucleotide counts before alignment and the assigned RNA chains."""
    bases, copies = length(name), chains(name)
    if name in DNA_CASES:
        dna, chain, observed = DNA_CASES[name]
        if (
            member not in MEMBERS
            or rec.chain_map != [("A", chain)]
            or rec.n_ref_res != observed
        ):
            return False
        if member not in RNA_ONLY:
            bases += sum(dna)
            copies += len(dna)
    return bool(
        rec.n_model_res == bases
        and rec.n_model_chains == copies
        and rec.n_ref_chains == chains(name)
    )


def coverage(name: str) -> tuple[int, ...]:
    if name in CASP17:
        return CASP17[name][1]
    if name in paper.CASES:
        return tuple((paper.CASES[name]["rna"] * 4)[:4])
    return (length(name) // chains(name),) * 4


def sources(name: str) -> dict[str, dict[str, str]]:
    if name in paper.CASES:
        return paper.sources(name)
    if name in CASP17:
        return archived_sources(name)
    if name not in with_reference():
        raise ValueError(f"unknown target {name}")
    items = {}
    for row in SOURCE.read_text().splitlines():
        digest, path = row.split()
        p = Path(path)
        if p.parent.name == name.lower():
            items[p.name] = {"path": path, "sha256": digest}
    msa = "A.MSA.fasta" if "A.MSA.fasta" in items else "A.a3m"
    if name == DIMER:
        if set(items) != {
            "input.json",
            "A.a3m",
            "B.a3m",
            "A.templates.csv",
            "B.templates.csv",
        }:
            raise ValueError(f"incomplete dimer manifest for {name}")
    elif (
        set(items) != {"input.json", "A.templates.csv", msa}
        or items[msa]["sha256"] != panel.PANEL[name]["msa"]["sha256"]
    ):
        raise ValueError(f"incomplete fleet manifest for {name}")
    items["msa"] = items.pop(msa)
    return items


def job(features: Path, name: str, member: str) -> Row:
    """Translate the released, already aligned inputs for this panel."""
    if member not in MEMBERS:
        raise ValueError(f"unknown member {member}")
    if name in paper.CASES:
        return paper.job(
            features, name, rna_only=member in RNA_ONLY, templates=member != "PDB-1"
        )
    inputs = sources(name)
    (source,) = json.loads(panel.checked(features, inputs["input.json"]))
    rna, *others = source["sequences"]
    seq = rna["rnaSequence"]["sequence"]
    msa = panel.checked(features, inputs["msa"]).decode()
    copies = chains(name)
    if name == DIMER and (
        others
        or panel.checked(features, inputs["B.a3m"]) != msa.encode()
        or panel.checked(features, inputs["B.templates.csv"])
        != panel.checked(features, inputs["A.templates.csv"])
    ):
        raise ValueError("expected identical inputs for both copies of R2305")
    if (
        source["name"].upper() != name
        or set(source) - {"name", "sequences", "covalent_bonds"}
        or source.get("covalent_bonds")
        or rna != {"rnaSequence": {"sequence": seq, "count": copies}}
        or len(seq) * copies != length(name)
        or set(seq) - set("ACGU")
        or not msa.startswith(">")
        or msa.splitlines()[1] != seq
    ):
        raise ValueError(f"unexpected RNA for {name}")
    out: Row = {
        "name": source["name"],
        "version": 2,
        "dialect": "alphafold3",
        "sequences": [
            {"rna": {"id": letter, "sequence": seq, "unpairedMsa": msa}}
            for letter in "AB"[:copies]
        ],
    }
    for i, other in enumerate(others, 1):
        code = other["ligand"]["ligand"].removeprefix("CCD_")
        if code not in ("IRI", "MG", "K") or other != {
            "ligand": {"count": 1, "ligand": "CCD_" + code}
        }:
            raise ValueError(f"unexpected ligand for {name}")
        if member not in RNA_ONLY:
            out["sequences"].append({"ligand": {"id": chr(65 + i), "ccdCodes": [code]}})
    if member != "PDB-1":
        csv_text = panel.checked(features, inputs["A.templates.csv"]).decode()
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        if len(rows) != len(seq) or any(
            row["resname"] != seq[i - 1] or int(row["ID"].rsplit("_", 1)[1]) != i
            for i, row in enumerate(rows, 1)
        ):
            raise ValueError(f"misaligned template rows for {name}")
        # Keep each slot in the query's register, even with internal gaps.
        # For the homodimer the release takes A1, B1, A2, B2 in separate
        # frames. Both CSVs are identical, and each generated CIF has chain A.
        slots = []
        for offset, count in enumerate(coverage(name)):
            k = offset // copies + 1
            slot: Row = {"chain": "A", "text": panel.frame(rows, k, count)}
            if copies > 1:
                slot["queryChain"] = offset % copies
            slots.append(slot)
        out["nucleo"] = {"templates": slots}
    return out


def batch_line(stem: str, seed: int) -> str:
    return f"{stem}/fold.cif --job={stem}/input.json --seed={seed}"


def batch_text(names: list[str], member: str) -> bytes:
    """One model load for all targets, in the release's seed-major order."""
    return "".join(
        batch_line(f"{name}/{member}/{name}_{seed}", seed) + "\n"
        for seed in SEEDS
        for name in names
    ).encode()


def files(features: Path, name: str, member: str) -> dict[str, bytes]:
    doc = job(features, name, member)
    result = {}
    lines = []
    for seed in SEEDS:
        stem = f"{name}_{seed}"
        result[f"{stem}/input.json"] = (
            json.dumps({**doc, "modelSeeds": [seed]}, sort_keys=True) + "\n"
        ).encode()
        lines.append(batch_line(stem, seed))
    result["batch.txt"] = ("\n".join(lines) + "\n").encode()
    return result


def prepare(features: Path, target: Path, name: str, member: str) -> None:
    data = files(features, name, member)
    target.mkdir(parents=True)
    for path, body in data.items():
        (target / path).parent.mkdir(exist_ok=True)
        with (target / path).open("xb") as f:
            f.write(body)


def draws(features: Path, work: Path, name: str, member: str, runner: str) -> list[Row]:
    query = job(features, name, member)
    if runner == "native":
        for key, body in files(features, name, member).items():
            if (work / key).read_bytes() != body:
                raise ValueError(f"native input changed in {work / key}")
    elif runner != "release":
        raise ValueError("unknown runner")
    rows = []
    for seed in SEEDS:
        if runner == "native":
            batch = panel.native_draws(work, work / f"{name}_{seed}", seed)
        else:
            base = work / query["name"] / f"seed_{seed}/predictions"
            batch, _ = panel.release_draws(base, query["name"], seed)
            for row in batch:
                row["model"] = str((base / Path(row["model"]).name).relative_to(work))
        for row in batch:
            rows.append(
                {**row, "member": member, "model": str(Path(member) / row["model"])}
            )
    return rows


def seed_group(first: int) -> tuple[int, int, int]:
    if first not in (101, 201, 301):
        raise ValueError("expected a registered group starting at 101, 201 or 301")
    return first, first + 1, first + 2


def parse_options(cli: argparse.ArgumentParser) -> argparse.Namespace:
    """Use one seed group for preparation, prediction and selection in this process."""
    global SEEDS
    cli.add_argument(
        "--first-seed", type=int, choices=(101, 201, 301), default=SEEDS[0]
    )
    cli.add_argument(
        "--paired-control",
        action="store_true",
        help="align the two 9NLN protein MSAs before the native reader (optional NumPy control)",
    )
    args = cli.parse_intermixed_args()
    if args.paired_control and (
        getattr(args, "runner", None) != "native"
        or args.targets != ["9NLN"]
        or getattr(args, "action", None) == "fetch"
    ):
        cli.error("--paired-control requires only the native 9NLN run")
    paper.PREPAIR = args.paired_control
    SEEDS = seed_group(args.first_seed)
    return args


def ship(rows: list[Row], *, first_seed: int | None = None) -> list[Row]:
    """Each member contributes one draw. The default native ranking is ignored."""
    seeds = SEEDS if first_seed is None else seed_group(first_seed)
    expected = {(m, s, k) for m in MEMBERS for s in seeds for k in range(5)}
    if (
        len(rows) != len(expected)
        or {(r["member"], r["seed"], r["index"]) for r in rows} != expected
    ):
        raise ValueError("expected 75 distinct member/seed/sample triples")
    if not all(0 < float(r["plddt"]) <= 100 for r in rows):
        raise ValueError("invalid pLDDT")
    ranked = sorted(
        rows,
        key=lambda r: (
            -float(r["plddt"]),
            r["seed"],
            r["index"],
            MEMBERS.index(r["member"]),
        ),
    )
    best: dict[str, Row] = {}
    for row in ranked:
        best.setdefault(row["member"], row)
    return list(best.values())


def select(features: Path, root: Path, name: str, runner: str) -> Row:
    rows = [
        row
        for member in MEMBERS
        for row in draws(features, root / member, name, member, runner)
    ]
    return {
        "target": name,
        "runner": runner,
        "top": ship(rows),
        "draws_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("fetch", "prepare", "select"))
    cli.add_argument("--features", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--batch",
        action="store_true",
        help="write or check one native batch file per member",
    )
    cli.add_argument("--runner", choices=("release", "native"), default="native")
    cli.add_argument("targets", nargs="*", metavar="ID")
    args = parse_options(cli)
    targets = args.targets or list(panel.PANEL)
    if (
        len(set(targets)) != len(targets)
        or set(targets) - with_reference() - CASP17.keys()
    ):
        cli.error("use distinct public panel IDs")
    if args.action != "fetch" and args.out is None:
        cli.error("--out is required")
    if args.action == "prepare" and args.runner != "native":
        cli.error("use fleet_predict.py for the release")
    if args.batch:
        if args.action == "fetch" or args.runner != "native":
            cli.error("--batch applies only to native prepare and select")
        for m in MEMBERS:
            path = args.out / f"batch-{m}.txt"
            if args.action == "prepare" and path.exists():
                raise FileExistsError(path)
            if args.action == "select" and path.read_bytes() != batch_text(targets, m):
                raise ValueError(f"unexpected batch for {m}")
    for name in targets:
        if args.action == "fetch":
            for spec in sources(name).values():
                if name in CASP17:
                    panel.checked(args.features, spec)
                else:
                    panel.fetch(args.features, spec)
        elif args.action == "prepare":
            for member in MEMBERS:
                prepare(args.features, args.out / name / member, name, member)
        else:
            d = args.out / name
            pick = select(args.features, d, name, args.runner)
            with (d / "selected.json").open("x") as f:
                json.dump(pick, f, sort_keys=True, indent=2, allow_nan=False)
                f.write("\n")

    if args.batch and args.action == "prepare":
        for m in MEMBERS:
            with (args.out / f"batch-{m}.txt").open("xb") as stream:
                stream.write(batch_text(targets, m))


if __name__ == "__main__":
    main()
