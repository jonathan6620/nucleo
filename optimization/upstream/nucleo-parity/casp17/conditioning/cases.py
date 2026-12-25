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
from campaigns import CAMPAIGNS, CORE, REGA, Campaign  # noqa: E402
from long_cases import LongCampaign  # noqa: E402
from panel import Row, require, sha  # noqa: E402

# HAIRPIN, KNOT, DUPLEX and the five signed pairs are fixtures in
# ramithuh/colabfold-cpp fccdf8b, featurise/nucleo_cond_test.py.
HAIRPIN = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC"
KNOT = "GGCCGAAGCGCACGGCCAAUAAGCGCAA"
DUPLEX = "GGCACUUC"
CONTACTS = ((1, 8, -1.0), (2, 6, -1.0), (7, 3, 0.0), (4, 5, 0.25), (2, 5, 1.0))
SEED = 101
TEMPLATES = {"R2454": REGA, "R2452": CORE}


_CIF_FIELDS = (
    "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id "
    "label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy "
    "B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
)


def slots(path: Path, sequence: str, *, mmcif: bool = False) -> list[str]:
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
            if mmcif:
                # JohnTBM CSVs include many more decimals than fit in PDB.
                # Keep the query numbering, including gaps, in the auth IDs.
                values = [float(v) for v in xyz]
                require(all(map(math.isfinite, values)), "Nonfinite template point")
                coords = " ".join(map(repr, values))
                lines.append(
                    f"""ATOM  {i} C "C1'" . {base} A 1 {i} ? {coords} 1.00 0.00 {i} A 1"""
                )
                continue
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
        if mmcif:
            fields = ["_atom_site." + key for key in _CIF_FIELDS.split()]
            result.append(
                "\n".join(["data_template", "loop_", *fields, *lines, "#", ""])
            )
        else:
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
    seed: int = SEED
    single_query: bool = False
    mmcif: bool = False

    def template_slots(self) -> list[str]:
        if not self.template:
            return []
        return slots(self.template, self.seq, mmcif=self.mmcif)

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
            data["templates"] = [dict(text=t, chain="A") for t in self.template_slots()]
        return ConditionedJob(
            self.name,
            (self.seq,),
            self.seed,
            self.msa.read_text() if self.msa else "",
            data,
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


def campaign_case(spec: Campaign, records: Path) -> Case:
    """Use the archived input with the campaign's own seed and MSA policy."""
    (job,) = json.loads(spec.input(records).read_bytes())
    seq = job["sequences"][0]["rnaSequence"]["sequence"]
    template = spec.template_path(records)
    case = Case(
        spec.target,
        seq,
        msa=spec.msa(records),
        template=template,
        seed=spec.seed,
        single_query=not spec.msa_sha,
        mmcif=isinstance(spec, LongCampaign),
    )
    if spec.template:
        require(
            [s.count("ATOM  ") for s in case.template_slots()]
            == [spec.template.points] * spec.template.slots,
            "Wrong campaign slot coverage",
        )
    return case


def panel(records: Path) -> dict[str, Case]:
    seqs = {}
    files = {}
    for name, spec in TEMPLATES.items():
        (job,) = json.loads(CAMPAIGNS[name].input(records).read_bytes())
        seqs[name] = job["sequences"][0]["rnaSequence"]["sequence"]
        path = records / name / "inputs/templates" / f"{spec.register}.templates.csv"
        require(sha(path) == spec.digest, "Wrong public template")
        pdb = slots(path, seqs[name])
        require(
            len(pdb) == spec.slots
            and all(t.count("ATOM  ") == spec.points for t in pdb),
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
