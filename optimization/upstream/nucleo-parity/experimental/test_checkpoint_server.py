"""Offline boundaries for the 75-draw, single-checkpoint production control."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint_score as scoring
import checkpoint_server as cp
import checkpoint_summary as summary
import fleet
import fleet_summary as fs
import panel

Row = dict[str, Any]


def pool() -> list[Row]:
    return [
        {
            "member": cp.MODEL,
            "seed": s,
            "index": i,
            "plddt": 85.0,
            "raw_tm": 0.1 + i / 10,
        }
        for s in cp.SEEDS
        for i in range(5)
    ]


class Checkpoint(unittest.TestCase):
    def test_public_subset(self) -> None:
        self.assertEqual(cp.TARGETS, fleet.SERVER)
        self.assertEqual(cp.SEEDS, tuple(range(101, 116)))
        manifest = fs.ROOT / "release_data/eval_inputs.SHA256SUMS"
        hashes = {
            k.removeprefix("./"): h
            for h, k in (
                row.split()
                for row in manifest.read_text().splitlines()
                if row and not row.startswith("#")
            )
        }
        self.assertEqual(len(cp.sources()), 11)
        for key, entry in cp.sources().items():
            self.assertEqual(entry, {"path": key, "sha256": hashes[key]})
        rows = fs.published(targets=set(cp.TARGETS), model=cp.MODEL)
        self.assertEqual(set(rows), set(fleet.SERVER))
        self.assertEqual(
            [n for n in cp.TARGETS if n != fleet.DIMER and panel.PANEL[n]["slots"]],
            ["TC19Z"],
        )

    def test_reject_missing_or_foreign_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "inputs"
            entries = cp.SOURCE.read_text().splitlines()
            with patch.object(cp, "SOURCE", path):
                for variant in (
                    entries[:-1],
                    entries * 2,
                    [*entries, "0" * 64 + "  ../another"],
                ):
                    path.write_text("\n".join(variant))
                    with self.assertRaises(ValueError):
                        cp.sources()
        with self.assertRaises(ValueError):
            cp.query(Path("."), "R2350")

    def test_repeated_rna(self) -> None:
        sample = b">query\n" + b"A" * 105 + b"\n"
        with patch.object(panel, "checked", return_value=sample):
            chains = cp.query(Path("."), fleet.DIMER)["sequences"]
        self.assertEqual([c["rna"]["id"] for c in chains], ["A", "B"])
        self.assertEqual(
            chains[0]["rna"]["unpairedMsa"], chains[1]["rna"]["unpairedMsa"]
        )
        with (
            patch.object(panel, "checked", return_value=sample[:-2]),
            self.assertRaises(ValueError),
        ):
            cp.query(Path("."), fleet.DIMER)

    def test_seed_order(self) -> None:
        def fake(data: Path, n: str) -> Row:
            return {"name": n}

        with patch.object(cp, "verify"), patch.object(cp, "query", side_effect=fake):
            inputs = cp.files(Path("."), "native")
        batch = inputs.pop("batch.txt").decode().splitlines()
        self.assertEqual(len(inputs), 75)
        expected = []
        for seed in cp.SEEDS:
            for n in cp.TARGETS:
                path = f"{n}_{seed}/input.json"
                self.assertEqual(
                    json.loads(inputs[path]), {"name": n, "modelSeeds": [seed]}
                )
                expected.append(f"{n}_{seed}/fold.cif --job={path} --seed={seed}")
        self.assertEqual(batch, expected)

    def test_rank_and_ties(self) -> None:
        rows = pool()
        rows[-1]["plddt"] = 95.0
        for row in rows:
            row["ranking"] = 1 - row["index"] / 5
        choices = cp.ranked(rows[::-1])[:5]
        self.assertEqual([r["seed"] for r in choices], [115, 101, 101, 101, 101])
        self.assertEqual([r["index"] for r in choices], [4, 0, 1, 2, 3])
        for change in (
            {"member": "PDB-1"},
            {"seed": 116},
            {"plddt": float("nan")},
            {"index": 3},
        ):
            with self.assertRaises(ValueError):
                cp.ranked([*rows[:-1], {**rows[-1], **change}])
        with self.assertRaises(ValueError):
            cp.ranked(rows[:-1])

    def test_frozen_inputs_and_distinct_draws(self) -> None:
        rows = [{**r, "sha256": f"{i:064x}"} for i, r in enumerate(pool())]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(cp, "files", return_value={"input.json": b"original"}),
            patch.object(cp, "draws", return_value=rows),
        ):
            run = Path(d)
            job = run / "input.json"
            job.write_bytes(b"original")
            chosen = cp.selection(run, run, "release")
            self.assertEqual(set(chosen["targets"]), set(fleet.SERVER))
            for target in chosen["targets"].values():
                self.assertEqual(target["top"], rows[:5])
            job.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "input changed"):
                cp.selection(run, run, "release")
            job.write_bytes(b"original")
            rows[-1]["sha256"] = rows[0]["sha256"]
            with self.assertRaisesRegex(ValueError, "repeated prediction"):
                cp.selection(run, run, "release")

    def test_changed_ranking_fails_before_reading_reference(self) -> None:
        rows = pool()
        top = cp.ranked(rows)[:5]
        changed = [*rows[:-1], {**rows[-1], "plddt": 95.0}]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(cp, "draws", return_value=changed),
            patch.object(panel, "checked") as reference,
        ):
            run = Path(d)
            with self.assertRaisesRegex(ValueError, "raw ranking changed"):
                scoring.pool(run, run, run, fleet.SERVER[0], "native", top)
            reference.assert_not_called()

    def test_independent_check_of_checkpoint_summary(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            target = cp.TARGETS[0]
            arm = "native"
            rows = pool()
            rows[-1]["plddt"] = 99.0
            selected = cp.ranked(rows)[:5]
            raw = [
                {
                    "target": target,
                    "runner": arm,
                    "member": cp.MODEL,
                    "seed": row["seed"],
                    "sample": row["index"],
                    "plddt": row["plddt"],
                    "raw_tm": row["raw_tm"],
                    "rank": selected.index(row) + 1 if row in selected else 0,
                }
                for row in rows
            ]
            chosen = sorted([r for r in raw if r["rank"]], key=lambda r: r["rank"])
            finished = [
                {
                    **r,
                    "relax_status": "ok",
                    "raw_lddt_ost": 0.50,
                    "raw_gdtts_ost": 0.20,
                    "raw_rmsd_allatom_kabsch": 8.0,
                    "relaxed_tm": r["rank"] / 10,
                    "relaxed_lddt_ost": 0.75 - r["rank"] / 10,
                    "relaxed_gdtts_ost": 0.3,
                    "relaxed_rmsd_allatom_kabsch": 10.0 - r["rank"],
                }
                for r in chosen
            ]
            for filename, table in (("pool.csv", raw), ("scores.csv", finished)):
                with (folder / filename).open("x", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(table[0]))
                    w.writeheader()
                    w.writerows(table)
            v = fs.combine(folder, target, arm, rank_checkpoint=cp.ranked)
            self.assertEqual(v["top1_tm"], 0.1)
            self.assertEqual(v["best5_tm"], 0.5)
            self.assertEqual(v["best5_lddt"], 0.65)
            self.assertEqual(v["tied_members"], 1)
            with self.assertRaises(ValueError):
                fs.combine(folder, target, arm)
            with self.assertRaises(ValueError):
                fs.combine(
                    folder, target, arm, first_seed=101, rank_checkpoint=cp.ranked
                )

    def test_collection_is_separate(self) -> None:
        base = pool()[0]

        def dummy(p: Path, n: str, a: str, **kwargs: Any) -> Row:
            return {
                "target": n,
                "runner": a,
                "top1_member": base["member"],
                "length": fleet.length(n),
                "tied_members": 0,
                "fallbacks": 0,
                **dict.fromkeys(fs.KEYS + fs.EXTRA, 0.4),
            }

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(fs, "combine", side_effect=dummy),
        ):
            p = Path(d)
            results = p / "results.csv"
            summary.collect(p, results)
            self.assertEqual(set(summary.read(results)["native"]), set(cp.TARGETS))
            with self.assertRaises(FileExistsError):
                summary.collect(p, results)
            with self.assertRaises(ValueError):
                fs.read(results, targets=set(cp.TARGETS))


if __name__ == "__main__":
    unittest.main()
