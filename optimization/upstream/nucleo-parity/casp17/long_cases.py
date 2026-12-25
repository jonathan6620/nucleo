"""Long CASP17 RNA pools and the submitted ranks drawn from each one."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

from campaigns import MEMBERS, Campaign, Template
from panel import SUMS, TARGETS, require, sha


class Pick(NamedTuple):
    group: Literal["base", "server"]
    model: int
    rank: int
    finish: Literal["restore", "raw", "rebuild"] = "restore"


class Pool(NamedTuple):
    member: Literal["PDB-1", "PDB-2"]
    seed: int
    msa: bool
    picks: tuple[Pick, ...]


# The first pick supplies the portable score reference. Additional picks use
# the same inference run and never add to the number of draws.
POOLS = {
    "R2350A1": Pool("PDB-1", 303, True, (Pick("base", 1, 2), Pick("server", 1, 4))),
    "R2350A4": Pool("PDB-2", 303, True, (Pick("base", 4, 1, "raw"),)),
    "R2350Off": Pool("PDB-2", 202, False, (Pick("server", 5, 1),)),
    "R2351A1": Pool("PDB-1", 202, True, (Pick("base", 1, 0), Pick("server", 1, 0))),
    "R2351A4": Pool("PDB-2", 202, True, (Pick("base", 4, 0),)),
    "R2351Off": Pool("PDB-2", 101, False, (Pick("server", 5, 0, "raw"),)),
    "R2352A1": Pool("PDB-1", 202, True, (Pick("base", 1, 2), Pick("server", 1, 4))),
    # R2352 kept the OpenMM result on a tie. That historical minimization
    # left coordinates unchanged. Re-run the selected procedure independently.
    "R2352A4": Pool("PDB-2", 101, True, (Pick("base", 4, 0),)),
    "R2352Off": Pool("PDB-1", 303, False, (Pick("server", 5, 0),)),
    "R2353A1": Pool("PDB-1", 202, True, (Pick("base", 1, 1),)),
    "R2353A4": Pool("PDB-2", 202, True, (Pick("base", 4, 3),)),
    "R2353Server": Pool("PDB-1", 303, True, (Pick("server", 1, 0),)),
    "R2429A1": Pool(
        "PDB-1",
        303,
        True,
        (Pick("base", 4, 0, "rebuild"), Pick("base", 5, 1, "rebuild")),
    ),
    "R2429A4": Pool("PDB-2", 303, True, (Pick("server", 2, 2, "rebuild"),)),
    "R2429Expand": Pool("PDB-2", 505, True, (Pick("server", 1, 3, "rebuild"),)),
}

# Atom counts here include the initial OP3. The R2429 submission omits it.
RAW_ATOMS = {"R2350": 8325, "R2351": 8324, "R2352": 8327, "R2353": 8432, "R2429": 7333}
ROWS = {"R2350": 4612, "R2351": 4532, "R2352": 4509, "R2353": 4810, "R2429": 4963}


def select_pools(target: str) -> list[str]:
    """Resolve a single pool, a whole target, or the explicit long panel."""
    keys = [k for k in POOLS if target in ("long", k[:5], k)]
    require(keys, "Unknown long panel selection")
    return keys


def samples_for(key: str) -> int:
    return 15 if key.startswith("R2429") else 5


def manifest(records: Path, target: str) -> dict[Path, str]:
    path = records / target / "SHA256SUMS"
    require(sha(path) == SUMS[target], "Unrecognized public CASP manifest")
    return {
        Path(p): h
        for h, p in (line.split(maxsplit=1) for line in path.read_text().splitlines())
    }


def msa_name(target: str) -> str:
    return "msa/A.a3m" if target == "R2429" else f"{target}_A.a3m"


def template_name(target: str) -> str:
    return "templates/t0_A.templates.csv" if target == "R2429" else "A.templates.csv"


@dataclass(frozen=True, kw_only=True)
class LongCampaign(Campaign):
    pool_id: str

    @property
    def key(self) -> str:
        return self.pool_id

    @property
    def raw_atoms(self) -> int:
        return RAW_ATOMS[self.target]

    @property
    def msa_rows(self) -> int:
        return ROWS[self.target] if self.msa_sha else 1

    def msa(self, records: Path) -> Path | None:
        if not self.msa_sha:
            return None
        path = records / self.target / "inputs" / msa_name(self.target)
        require(sha(path) == self.msa_sha, "Unexpected long-case MSA")
        return path

    def template_path(self, records: Path) -> Path | None:
        if not self.template:
            return None
        path = records / self.target / "inputs" / template_name(self.target)
        require(sha(path) == self.template.digest, "Unexpected long-case template")
        return path

    def verify_record(self, records: Path) -> None:
        require(self == long_case(self.key, records), "Changed long-pool settings")
        pool = POOLS[self.key]
        folder = records / self.target
        hashes = manifest(records, self.target)
        alias = MEMBERS[self.member].recorded_name
        for pick in pool.picks:
            require(pick.finish == pool.picks[0].finish, "Mixed finalization protocols")
            rel = Path(pick.group, "models.tsv")
            table = folder / rel
            require(sha(table) == hashes[rel], "Changed selection table")
            with table.open(newline="") as f:
                (row,) = (
                    r
                    for r in csv.DictReader(f, delimiter="\t")
                    if int(r["model"]) == pick.model
                )
            arm = 488 if pick.group == "base" else 859
            name = f"{self.target}TS{arm}_{pick.model}"
            require(
                row.get("casp_file", name) == name and 0 <= pick.rank < self.samples,
                "Wrong selection",
            )
            if self.target == "R2429":
                arm_id = "expand" if self.key == "R2429Expand" else "msaon"
                require(
                    row["pool_cell"] == f"R2429_9kgg_msa_{arm_id}/{alias}_msaon"
                    and row["template"] == ("t0 (9KGG)" if self.template else "none")
                    and pick.finish == "rebuild",
                    f"Wrong {name} template arm or restoration",
                )
            else:
                treatment = row.get("relax") or row["picked_by"]
                raw = "raw kept" in treatment or "raw shipped" in treatment
                require(
                    "OpenMM" in treatment
                    and pick.finish == ("raw" if raw else "restore"),
                    f"Wrong {name} finalization",
                )
            state = "on" if pool.msa else "off"
            if "checkpoint" in row:
                family = "calibrated_20260424" + (
                    "_re0512" if self.target == "R2429" else ""
                )
                require(
                    row["checkpoint"] == f"{family}/{alias}"
                    and row["msa"] == state
                    and int(row["seed"]) == pool.seed
                    and int(row["sample"]) == pick.rank
                    and (row.get("template", row.get("template_input")) != "none")
                    == bool(self.template),
                    f"Wrong {name} source",
                )
            else:
                source = row["source"]
                require(
                    source.startswith(f"Nucleo calibrated_20260424 {alias}")
                    and f"MSA {state}" in source
                    and bool(
                        re.search(rf"\bseed {pool.seed} sample {pick.rank}\b", source)
                    )
                    and ("JohnTBM" in source) == bool(self.template),
                    f"Wrong {name} source",
                )
            if self.target != "R2429":
                variant = alias + (f"_msa{state}" if pick.group == "server" else "")
                rel = Path("inputs/fleet_variant_json", pick.group, variant + ".json")
                require(sha(folder / rel) == hashes[rel], "Changed fleet input")
                (expected,) = json.loads(self.input(records).read_bytes())
                if self.msa_sha:
                    expected["sequences"][0]["rnaSequence"]["unpairedMsaPath"] = (
                        msa_name(self.target)
                    )
                if self.template:
                    expected["conditioning"] = dict(
                        template_csv_files={"A": "A.templates.csv"},
                        template_max_slots=4,
                    )
                require(
                    json.loads((folder / rel).read_bytes()) == [expected],
                    f"Wrong {name} variant",
                )


def long_case(key: str, records: Path) -> LongCampaign:
    pool = POOLS[key]
    target = key[:5]
    pick = pool.picks[0]
    hashes = manifest(records, target)
    template = None
    if pool.member == "PDB-2":
        template = Template(
            key,
            "t0_A" if target == "R2429" else "A",
            hashes[Path("inputs", template_name(target))],
            1 if target == "R2429" else 4,
            260 if target == "R2429" else TARGETS[target],
        )
    return LongCampaign(
        pool_id=key,
        target=target,
        model=pick.model,
        group=pick.group,
        member=pool.member,
        seed=pool.seed,
        samples=samples_for(key),
        rank=pick.rank,
        iterations=0 if pick.finish == "raw" else 100,
        atoms=RAW_ATOMS[target] - int(pick.finish == "rebuild"),
        input_sha=hashes[Path("inputs/bare_input.json")],
        table_sha=hashes[Path(pick.group, "models.tsv")],
        msa_sha=hashes[Path("inputs", msa_name(target))] if pool.msa else None,
        template=template,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Print pool, checkpoint, seed and draw count"
    )
    parser.add_argument(
        "target", nargs="?", default="long", choices=("long", *ROWS, *POOLS)
    )
    for key in select_pools(parser.parse_args().target):
        pool = POOLS[key]
        print(key, pool.member, pool.seed, samples_for(key), sep="\t")
