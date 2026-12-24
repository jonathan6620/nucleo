"""Public short conditioning cases for Nucleo v1.0.4 and the CUDA conditioning branch."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import predict  # noqa: E402
from campaigns import CAMPAIGNS  # noqa: E402
from panel import Row, require, sha  # noqa: E402

# HAIRPIN, KNOT, DUPLEX and the five signed pairs are fixtures in
# ramithuh/colabfold-cpp fccdf8b, featurise/nucleo_cond_test.py.
HAIRPIN = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC"
KNOT = "GGCCGAAGCGCACGGCCAAUAAGCGCAA"
DUPLEX = "GGCACUUC"
CONTACTS = ((1, 8, -1.0), (2, 6, -1.0), (7, 3, 0.0), (4, 5, 0.25), (2, 5, 1.0))
SEED = 101
TEMPLATES = {
    "R2454": (
        "R2454_regA.templates.csv",
        "341c8dc6aa70c3ea10f1139ddd9ef037e79ae3ff351171843929f35df1228d9e",
        3,
        13,
    ),
    "R2452": (
        "multi_core.templates.csv",
        "6772d945bca9139364beda3b304f0554684766913a1120c181719983a0ff9916",
        4,
        46,
    ),
}


def slots(path: Path, sequence: str) -> list[str]:
    """Keep the CSV's query positions and gaps. Never realign a template."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(sequence), "Wrong template length")
    result = []
    for k in range(1, 5):
        if f"x_{k}" not in rows[0]:
            break
        lines = []
        for i, (row, base) in enumerate(zip(rows, sequence, strict=True), 1):
            require(
                row["resname"] == base and int(row["ID"].split("_")[-1]) == i,
                "Wrong template register",
            )
            xyz = [row[f"{axis}_{k}"] for axis in "xyz"]
            if not any(xyz):
                continue
            require(all(xyz), "Incomplete template point")
            coords = "".join(f"{float(v):8.3f}" for v in xyz)
            require(
                len(coords) == 24
                and all(
                    math.isfinite(float(v)) and float(v) == round(float(v), 3)
                    for v in xyz
                ),
                "PDB would lose precision",
            )
            lines.append(
                f"ATOM  {i:5d}  C1' {base:>3s} A{i:4d}    {coords}  1.00  0.00           C"
            )
        require(lines, "Empty template")
        result.append("\n".join([*lines, "END", ""]))
    return result


@dataclass(frozen=True)
class ConditionedJob(predict.Job):
    block: Row | None = None

    def af3(self) -> Row:
        data = super().af3()
        if self.block:
            data["nucleo"] = self.block
        return data


@dataclass(frozen=True)
class Case:
    name: str
    seq: str
    control: str | None = None
    msa: Path | None = None
    template: Path | None = None
    ss: str = ""
    contacts: bool = False

    def native(self) -> ConditionedJob:
        data: Row = {}
        if self.ss:
            data["secondaryStructure"] = self.ss
        if self.contacts:
            data["contacts"] = [
                dict(residue1=["A", i], residue2=["A", j], weight=w)
                for i, j, w in CONTACTS
            ]
        if self.template:
            data["templates"] = [
                dict(text=t, chain="A") for t in slots(self.template, self.seq)
            ]
        return ConditionedJob(
            self.name, (self.seq,), SEED, self.msa.read_text() if self.msa else "", data
        )

    def original(self) -> Row:
        rna: Row = dict(sequence=self.seq, count=1)
        if self.msa:
            rna["unpairedMsaPath"] = str(self.msa.resolve())
        data: Row = {}
        if self.ss:
            data["secondary_structure"] = self.ss
        if self.contacts:
            data["contact_pairs"] = [
                dict(chain_i="A", res_i=i, chain_j="A", res_j=j, weight=w)
                for i, j, w in CONTACTS
            ]
        if self.template:
            data["template_csv_files"] = {"A": str(self.template.resolve())}
        result: Row = dict(name=self.name, sequences=[dict(rnaSequence=rna)])
        if data:
            result["conditioning"] = data
        return result

    def identity(self) -> str:
        # Hash content rather than machine-specific absolute paths.
        body = self.original()
        if self.msa:
            body["sequences"][0]["rnaSequence"]["unpairedMsaPath"] = sha(self.msa)
        if self.template:
            body["conditioning"]["template_csv_files"]["A"] = sha(self.template)
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def panel(records: Path) -> dict[str, Case]:
    seqs = {}
    files = {}
    for name, (filename, digest, nslots, points) in TEMPLATES.items():
        (job,) = json.loads(CAMPAIGNS[name].input(records).read_bytes())
        seqs[name] = job["sequences"][0]["rnaSequence"]["sequence"]
        path = records / name / "inputs/templates" / filename
        require(sha(path) == digest, "Wrong public template")
        pdb = slots(path, seqs[name])
        require(
            len(pdb) == nslots and all(t.count("ATOM  ") == points for t in pdb),
            "Wrong slot coverage",
        )
        files[name] = path
    msa = CAMPAIGNS["R2452"].msa(records)
    require(msa, "Missing alignment")
    g4, ribo = seqs["R2454"], seqs["R2452"]
    cases = [
        Case("R2454", g4),
        Case("R2454T", g4, "R2454", template=files["R2454"]),
        Case("R2452", ribo),
        Case("R2452T", ribo, "R2452", template=files["R2452"]),
        Case("R2452M", ribo, "R2452", msa=msa),
        Case("R2452MT", ribo, "R2452M", msa=msa, template=files["R2452"]),
        Case("Hairpin", HAIRPIN),
        Case("HairpinSS", HAIRPIN, "Hairpin", ss="(" * 14 + "...." + ")" * 14),
        Case("Knot", KNOT),
        Case("KnotSS", KNOT, "Knot", ss="(((((..[[[[.))))).....]]]].."),
        Case("Short", DUPLEX),
        Case("Signed", DUPLEX, "Short", contacts=True),
        Case("Priority", DUPLEX, "Signed", ss="(......)", contacts=True),
    ]
    return {case.name: case for case in cases}
