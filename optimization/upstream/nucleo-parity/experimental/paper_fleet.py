"""Load the 16 external fleet inputs outside the original single-RNA panel."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel

Row = dict[str, Any]
CASES: dict[str, Row] = json.loads((HERE / "paper_cases.json").read_bytes())
SOURCE = HERE / "paper_inputs.sha256"
PREPAIR = False


def sources(name: str) -> dict[str, dict[str, str]]:
    if name not in CASES:
        raise ValueError(f"unknown public target {name}")
    root = Path("eval_external/fleet_inputs") / name.lower()
    items: dict[str, dict[str, str]] = {}
    for line in SOURCE.read_text().splitlines():
        digest, path = line.split()
        p = Path(path)
        if not p.is_relative_to(root):
            continue
        key = str(p.relative_to(root))
        if key in items or ".." in p.parts:
            raise ValueError(f"invalid public input {path}")
        items[key] = {"path": path, "sha256": digest}
    for ch in "ABCD"[: len(CASES[name]["rna"])]:
        choices = set(items) & {ch + ".a3m", ch + ".MSA.fasta"}
        if len(choices) != 1 or ch + ".templates.csv" not in items:
            raise ValueError(f"incomplete public input {name} {ch}")
        items[ch + ".msa"] = items.pop(choices.pop())
    if "input.json" not in items:
        raise ValueError(f"missing job for {name}")
    return items


def load(data: Path, n: str) -> tuple[Row, dict[str, str]]:
    raw = {k: panel.checked(data, s).decode() for k, s in sources(n).items()}
    (job,) = json.loads(raw["input.json"])
    if (
        job["name"] != n
        or job.get("covalent_bonds")
        or set(job) - {"name", "sequences", "covalent_bonds"}
    ):
        raise ValueError(f"unexpected job for {n}")
    return job, raw


def variant(fp: Any, ckpt: Any, data: Path, n: str) -> Row:
    job, _ = load(data, n)
    cfg = sources(n)
    fp.resolve_msa_paths([job], (data / cfg["input.json"]["path"]).parent)
    ids = fp.extract_rna_chain_letters([job])
    if list(ids) != list("ABCD"[: len(CASES[n]["rna"])]):
        raise ValueError(f"unexpected RNA layout for {n}")
    (row,) = fp.build_variant_json(
        [job],
        ckpt,
        {ch: data / cfg[ch + ".msa"]["path"] for ch in ids},
        {ch: data / cfg[ch + ".templates.csv"]["path"] for ch in ids},
    )
    return dict(row)


def job(data: Path, n: str, *, rna_only: bool, templates: bool) -> Row:
    """Mirror the release: RNA first, then the retained molecular partners."""
    src, raw = load(data, n)
    sizes: list[int] = []
    other: list[str] = []
    seqs: list[Row] = []
    tables = []
    for item in src["sequences"]:
        ((kind, entity),) = item.items()
        count = entity["count"]
        code = entity.get("ligand", kind)
        seq = entity.get("sequence", "")
        if kind != "rnaSequence":
            other.append(code)
            if count != 1:
                raise ValueError("unexpected partner copy count")
            if rna_only:
                continue
        for copy in range(count):
            letter = chr(65 + len(seqs))
            p: Row = {"id": letter, "sequence": seq}
            if kind == "rnaSequence":
                sizes.append(len(seq))
                if (
                    other
                    or len(sizes) > 4
                    or set(seq) - set("ACGU")
                    or set(entity) != {"sequence", "count"}
                ):
                    raise ValueError(f"unexpected RNA for {n} {letter}")
                msa = raw[letter + ".msa"]
                if not msa.startswith(">") or msa.splitlines()[1] != seq:
                    raise ValueError(f"wrong query for {n} {letter}")
                if copy and msa != seqs[-1]["rna"]["unpairedMsa"]:
                    raise ValueError(f"asymmetric alignment for repeated entity {n}")
                seqs.append({"rna": {**p, "unpairedMsa": msa}})
                if templates:
                    rows = list(
                        csv.DictReader(io.StringIO(raw[letter + ".templates.csv"]))
                    )
                    if len(rows) != len(seq) or any(
                        row["resname"] != seq[i - 1]
                        or int(row["ID"].rsplit("_", 1)[1]) != i
                        for i, row in enumerate(rows, 1)
                    ):
                        raise ValueError(f"wrong template register for {n} {letter}")
                    tables.append(rows)
            elif kind == "proteinChain":
                for k in ("unpairedMsa", "pairedMsa"):
                    rel = entity[k + "Path"]
                    if (
                        not rel.startswith("protein_MSA/")
                        or raw[rel].splitlines()[1] != seq
                    ):
                        raise ValueError(f"wrong protein alignment for {n} {letter}")
                    p[k] = raw[rel]
                # The fleet disables merge_single_protein_paired_msa. The pinned
                # native reader otherwise merges these rows for post-CASP.
                if CASES[n]["components"].count("proteinChain") == 1:
                    del p["pairedMsa"]
                seqs.append({"protein": p})
            elif kind == "dnaSequence":
                if not seq or set(seq) - set("ACGT"):
                    raise ValueError(f"wrong DNA in {n}")
                seqs.append({"dna": p})
            elif kind == "ligand" and code.startswith("CCD_"):
                seqs.append({"ligand": {"id": letter, "ccdCodes": [code[4:]]}})
            else:
                raise ValueError(f"unexpected partner {kind}")
    if sizes != CASES[n]["rna"] or other != CASES[n]["components"]:
        raise ValueError(f"incorrect chain lengths or partners in {n}")
    result: Row = {"dialect": "alphafold3", "version": 2, "name": n, "sequences": seqs}
    if templates:
        slots = []
        for i in range(4):
            slot_index, ch = divmod(i, len(sizes))
            slot: Row = {
                "chain": "A",
                "text": panel.frame(tables[ch], slot_index + 1, sizes[ch]),
            }
            if len(sizes) > 1:
                slot["queryChain"] = ch
            slots.append(slot)
        result["nucleo"] = {"templates": slots}
    if PREPAIR and not rna_only:
        from prepair import prepair

        prepair(result)
    return result
