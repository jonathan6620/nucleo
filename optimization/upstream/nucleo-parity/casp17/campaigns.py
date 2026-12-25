"""Recorded CASP17 selections. The sample column is a ranked filename."""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NamedTuple

from panel import require, sha

DISTILLED2 = "9fc38e1383b57a2589cfbfedbc76c14db54307cee744f56bcc6fe7cb4ca079d1"
RAW = "7d382c7ca5a04000bfae64bfa75ae325028ba566356f98ff8ab1d53eed9563be"
PDB2 = "fcc26b4af64a6d83a989504ba1653d92f4dc6614e12d4904ece4b1cccf3ac19c"
PDB2_RAW = "f5a12475b34d6d91e97e25f2827896615e6a8ad1d4795a451b0b845c72f2b02e"
PDB1 = "3d004b62af192e8bb168b0dc8c01da62e87c983b316ade516a8f5292382282ff"
PDB1_RAW = "ca39ae5c4558dca828e99522b16eecc49f1ce69e75e14b274f37861c76cf3d1d"


class Member(NamedTuple):
    checkpoint: str
    raw: str
    receipt: str
    recorded_name: str


MEMBERS = {
    "Distilled-2": Member(
        DISTILLED2, RAW, "distilled2.json", "shape_m2_confidence_ema_s999"
    ),
    "PDB-2": Member(PDB2, PDB2_RAW, "pdb2.json", "A4_rnaonly_tpl"),
    "PDB-1": Member(PDB1, PDB1_RAW, "pdb1.json", "A1_complex_no_tpl"),
}


@dataclass(frozen=True)
class Template:
    key: str
    register: str
    digest: str
    slots: int
    points: int


REGA = Template(
    "R2454RegA",
    "R2454_regA",
    "341c8dc6aa70c3ea10f1139ddd9ef037e79ae3ff351171843929f35df1228d9e",
    3,
    13,
)
CORE = Template(
    "R2452Core",
    "multi_core",
    "6772d945bca9139364beda3b304f0554684766913a1120c181719983a0ff9916",
    4,
    46,
)
EXT = Template(
    "R2452Ext",
    "multi_ext",
    "c29af6e543a5e58a4251adcae8797a897aad6eb2bd531b75eaf8848a7356c4eb",
    4,
    50,
)


@dataclass(frozen=True)
class Campaign:
    target: str
    model: int
    seed: int
    samples: int
    rank: int
    iterations: int
    atoms: int
    input_sha: str
    table_sha: str
    msa_sha: str | None = None
    template: Template | None = None
    group: Literal["base", "server"] = "server"
    member: Literal["Distilled-2", "PDB-2", "PDB-1"] = "Distilled-2"

    @property
    def key(self) -> str:
        if self.group == "base":
            return f"{self.target}Base"
        return self.template.key if self.template else self.target

    @property
    def raw_atoms(self) -> int:
        # The two short recipes remove OP3 during finalization.
        return self.atoms + 1

    @property
    def checkpoint_sha(self) -> str:
        return MEMBERS[self.member].checkpoint

    @property
    def raw_sha(self) -> str:
        return MEMBERS[self.member].raw

    @property
    def weight_receipt(self) -> str:
        return MEMBERS[self.member].receipt

    @property
    def msa_rows(self) -> int:
        if not self.msa_sha:
            return 1
        return 1019 if self.target == "R2454" else 14

    @property
    def template_sha(self) -> str | None:
        return self.template.digest if self.template else None

    def template_path(self, records: Path) -> Path | None:
        if self.template is None:
            return None
        path = (
            records
            / self.target
            / "inputs/templates"
            / f"{self.template.register}.templates.csv"
        )
        require(sha(path) == self.template.digest, "Wrong campaign template")
        return path

    @property
    def name(self) -> str:
        code = 488 if self.group == "base" else 859
        return f"{self.target}TS{code}_{self.model}"

    def input(self, records: Path) -> Path:
        path = records / self.target / "inputs/bare_input.json"
        require(sha(path) == self.input_sha, "Unexpected campaign input")
        return path

    def msa(self, records: Path) -> Path | None:
        if not self.msa_sha:
            return None
        path = records / self.target / "inputs/msa/A.a3m"
        require(sha(path) == self.msa_sha, "Unexpected campaign alignment")
        return path

    def check_alignment(self, alignment: str) -> None:
        digest = hashlib.sha256(alignment.encode()).hexdigest() if alignment else None
        require(digest == self.msa_sha, "Wrong alignment or missing campaign alignment")

    def verify_record(self, records: Path) -> None:
        table = records / self.target / self.group / "models.tsv"
        require(sha(table) == self.table_sha, "Unexpected campaign table")
        with table.open(newline="") as f:
            (row,) = [
                r
                for r in csv.DictReader(f, delimiter="\t")
                if r["casp_file"] == self.name
            ]
        register = self.template.register if self.template else "none"
        require(
            row["checkpoint"].endswith("/" + MEMBERS[self.member].recorded_name)
            and bool(self.template) == (self.member == "PDB-2")
            and row["template"].split()[0] == register
            and row["msa"] == ("on" if self.msa_sha else "off")
            and int(row["seed"]) == self.seed
            and int(row["sample"]) == self.rank
            and 0 <= self.rank < self.samples
            and re.search(rf"\b(?:iter|relax){self.iterations}\b", row["relax"]),
            "Recipe disagrees with recorded selection",
        )

    def native_flags(self) -> list[str]:
        # With MSA off Nucleo builds a single dummy query row. The ordinary
        # RNA featurizer makes two copies even for a bare input.
        return [
            "--defaults",
            "--f32",
            *([] if self.msa_sha else ["--max-msa=1"]),
            "--recycles=3",
            "--steps=200",
            f"--samples={self.samples}",
            "--batch=batch.txt",
        ]


CAMPAIGNS = {
    "R2454": Campaign(
        "R2454",
        2,
        101,
        8,
        6,
        100,
        482,
        "27fffc3127c6eb7c214fbfff592de0b24716a7cbea3af46048629ee4ffb2f259",
        "1446f4ea0c6205443091d85e6081ca5b4285e5c6cf96384878310f504f341c81",
    ),
    "R2452": Campaign(
        "R2452",
        5,
        202,
        10,
        2,
        500,
        1080,
        "a3a4edd5a743d21caf765797f40f0fbe3c06877b578292125832e78808c083cb",
        "5098287bed6cc205117bb3bbfc45787b218899dfc7fe0193e2eb3a7e87b7603c",
        "e97398f674e14dcac7e9437e6b4c2eeffee5d02af73905c49af4fd8b1098a457",
    ),
}

# The sample counts come from each server RECIPE.md. The two R2452
# selections share a sequence and MSA but use distinct maps, seeds and pools.
PDB2_CAMPAIGNS = {
    REGA.key: replace(
        CAMPAIGNS["R2454"], model=5, samples=15, rank=0, member="PDB-2", template=REGA
    ),
    CORE.key: replace(
        CAMPAIGNS["R2452"],
        model=3,
        seed=101,
        samples=15,
        rank=9,
        iterations=100,
        member="PDB-2",
        template=CORE,
    ),
    EXT.key: replace(
        CAMPAIGNS["R2452"],
        model=1,
        rank=0,
        iterations=100,
        member="PDB-2",
        template=EXT,
    ),
}
BASE_CAMPAIGNS = {
    "R2454Base": replace(
        PDB2_CAMPAIGNS[REGA.key],
        group="base",
        model=2,
        msa_sha="d19e67df2c312ab07e5a05c19b2f4976258a644e1e06199f9e9cc3e4899baebb",
        table_sha="a377599a8781e075a208ac3053aaf073ac87a93c8f8ea76be978477f85f8f95a",
    ),
    "R2452Base": replace(
        CAMPAIGNS["R2452"],
        group="base",
        member="PDB-1",
        model=5,
        seed=303,
        samples=15,
        rank=1,
        iterations=100,
        table_sha="aea8b96dc4c1622ad0bab73cc3506188bedcf65d12d4b89a8aca11f91bd9fc67",
    ),
}
SELECTIONS = CAMPAIGNS | PDB2_CAMPAIGNS | BASE_CAMPAIGNS
