"""Two fixed Distilled-2 server submissions. The recorded sample is a file rank."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from panel import require, sha

DISTILLED2 = "9fc38e1383b57a2589cfbfedbc76c14db54307cee744f56bcc6fe7cb4ca079d1"
RAW = "7d382c7ca5a04000bfae64bfa75ae325028ba566356f98ff8ab1d53eed9563be"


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

    @property
    def name(self) -> str:
        return f"{self.target}TS859_{self.model}"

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
        table = records / self.target / "server/models.tsv"
        require(sha(table) == self.table_sha, "Unexpected campaign table")
        with table.open(newline="") as f:
            (row,) = [
                r
                for r in csv.DictReader(f, delimiter="\t")
                if r["casp_file"] == self.name
            ]
        require(
            row["checkpoint"].endswith("/shape_m2_confidence_ema_s999")
            and row["msa"] == ("on" if self.msa_sha else "off")
            and row["template"] == "none"
            and int(row["seed"]) == self.seed
            and int(row["sample"]) == self.rank
            and row["relax"].endswith(str(self.iterations)),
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
