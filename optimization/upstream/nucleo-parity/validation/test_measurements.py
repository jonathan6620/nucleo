"""Audit the compact measurement tables without coordinates or third-party code."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "measurements"
sys.path.insert(0, str(DATA.parent / "casp17"))
from panel import GROUPS, SEED, SUMS, TARGETS, N, match_bundle  # noqa: E402

Row = dict[str, Any]


class ReportTest(unittest.TestCase):
    def check_rows(self, report: Row) -> None:
        rows = [
            dict(zip(report["columns"], entry, strict=True))
            for entry in report["draws"]
        ]
        summary = report["summary"]
        groups: dict[tuple[str, int], list[Row]] = defaultdict(list)
        for row in rows:
            groups[row["target"], row["seed"]].append(row)
        self.assertEqual(summary["pairs"], len(rows))
        self.assertEqual(summary["jobs"], len(groups))
        self.assertEqual(
            summary["matched_ranks"],
            sum(v["rank"] == v["candidate_rank"] for v in rows),
        )
        self.assertEqual(
            summary["matched_first"],
            sum(v["rank"] == v["candidate_rank"] == 0 for v in rows),
        )
        self.assertAlmostEqual(
            summary["mean_tm"],
            statistics.fmean(v["tm_to_original"] for v in rows),
            places=8,
        )
        self.assertAlmostEqual(
            summary["mean_c1p_rmsd"],
            statistics.fmean(v["c1p_rmsd_to_original"] for v in rows),
            places=8,
        )
        self.assertEqual(summary["min_tm"], min(v["tm_to_original"] for v in rows))
        self.assertEqual(
            summary["max_c1p_rmsd"], max(v["c1p_rmsd_to_original"] for v in rows)
        )
        for method, metric, index, confidence in (
            ("torch", "original_tm_to_reference", "rank", "original_rank_score"),
            ("cuda", "native_tm_to_reference", "candidate_rank", "native_rank_score"),
        ):
            for group in groups.values():
                expected = list(range(report["settings"]["samples"]))
                self.assertEqual(sorted(r["draw"] for r in group), expected)
                self.assertEqual(sorted(r[index] for r in group), expected)
                self.assertEqual(
                    [r[confidence] for r in sorted(group, key=lambda r: r[index])],
                    sorted((r[confidence] for r in group), reverse=True),
                )
            self.assertAlmostEqual(
                summary[method]["selected_tm"],
                statistics.fmean(r[metric] for r in rows if r[index] == 0),
                places=8,
            )
            self.assertAlmostEqual(
                summary[method]["best_tm"],
                statistics.fmean(max(r[metric] for r in g) for g in groups.values()),
                places=8,
            )
            self.assertAlmostEqual(
                summary[method]["all_tm"],
                statistics.fmean(r[metric] for r in rows),
                places=8,
            )
        for receipt in report["receipts"]:
            self.assertGreater(receipt["maps_checked"], 0)
            self.assertGreaterEqual(receipt["min_free_mib"], 1024)

    def test_tables(self) -> None:
        count = 0
        for path in sorted(DATA.glob("*.json")):
            report = json.loads(path.read_bytes())
            if "draws" in report:
                with self.subTest(table=path.name):
                    self.check_rows(report)
                count += 1
        self.assertGreaterEqual(count, 3)

    def test_controlled(self) -> None:
        for samples, draws in [(1, 10), (5, 75)]:
            report = json.loads(
                (DATA / f"controlled-fp32-x{samples}.json").read_bytes()
            )
            self.assertTrue(all(report["agreement"].values()))
            self.assertIn("--f32", report["settings"]["flags"])
            self.assertEqual(report["summary"]["pairs"], draws)
            self.assertEqual(report["reference_precision"], "fp32")
            self.assertEqual(report["settings"]["samples"], samples)
            self.assertEqual(
                sum(len(x["observed_streams"]) for x in report["receipts"]),
                draws // samples,
            )
            if samples == 5:
                self.assertEqual(set(map(int, report["by_seed"])), set(range(404, 409)))

    def test_separate_precision(self) -> None:
        report = json.loads((DATA / "cross-precision.json").read_bytes())
        self.assertEqual(report["reference_precision"], "bf16")
        self.assertIn("--f32", report["settings"]["flags"])
        self.assertFalse(all(report["agreement"].values()))

    def test_release_and_atoms(self) -> None:
        counts = {"release": 75, "dimers": 10, "holdouts": 35}
        receipts: set[str] = set()
        covered: set[tuple[str, int, int]] = set()
        for group, count in counts.items():
            result = json.loads((DATA / f"{group}-fp32-x5.json").read_bytes())
            self.assertTrue(all(result["agreement"].values()))
            self.assertFalse(result["settings"]["ordered"])
            self.assertIn("--f32", result["settings"]["flags"])
            self.assertEqual(result["summary"]["pairs"], count)
            self.assertEqual(result["summary"]["matched_ranks"], count)
            receipts.update(r["sha256"] for r in result["receipts"])
            covered.update((r[0], r[1], r[2]) for r in result["draws"])
        self.assertEqual(len(covered), sum(counts.values()))
        result = json.loads((DATA / "atoms-fp32-x5.json").read_bytes())
        self.assertEqual({r["pairs_sha256"] for r in result["runs"]}, receipts)
        rows = [r for run in result["runs"] for r in run["rows"]]
        self.assertEqual(len(rows), len(covered))
        self.assertEqual({(r["target"], r["seed"], r["draw"]) for r in rows}, covered)
        self.assertEqual(result["summary"]["atoms"], sum(r["atoms"] for r in rows))
        self.assertLessEqual(max(r["rmsd"] for r in rows), 0.05)

    def test_reordered_and_adapter(self) -> None:
        native = json.loads((DATA / "native-repeat.json").read_bytes())
        self.assertEqual(native["changed"], [])
        self.assertEqual(native["orders"][0], native["orders"][1][::-1])
        self.assertEqual(native["structures"], 15)
        self.assertEqual(native["files"], 57)
        combo = json.loads((DATA / "combo-check.json").read_bytes())
        self.assertEqual(combo["binary"], native["binary"])
        self.assertEqual(combo["repeated_files"], 10)
        self.assertEqual(len(combo["compared_predictions"]), 10)
        for row in combo["compared_predictions"]:
            self.assertEqual(row["chains"], [["A", "A"], ["B", "B"]])
            self.assertGreaterEqual(row["tm"], 0.9999)
            self.assertLessEqual(row["rmsd"], 0.05)

    def test_main(self) -> None:
        for samples, cases, seeds in ((5, 50, {101, 404}), (6, 12, {0})):
            result = json.loads((DATA / f"upstream-fp32-x{samples}.json").read_bytes())
            self.assertTrue(all(result["agreement"].values()))
            self.assertEqual(result["summary"]["pairs"], cases)
            self.assertEqual(set(map(int, result["by_seed"])), seeds)
            self.assertEqual(result["settings"]["samples"], samples)
            for run in result["receipts"]:
                self.assertEqual(len(set(run["observed_streams"])), 1)
                self.assertIn(run["observed_streams"][0], seeds)

    def test_casp17(self) -> None:
        repeat = json.loads((DATA / "casp17-repeat.json").read_bytes())
        self.assertEqual(repeat["dtype"], "fp32")
        self.assertEqual(repeat["summary"]["same_rank"], N * len(TARGETS))
        self.assertLessEqual(repeat["summary"]["max_c1p_rmsd"], 0.05)
        controls = json.loads((DATA / "casp17-controls.json").read_bytes())
        self.assertEqual(
            [r["identical_to_first"] for r in controls["runs"]],
            [True, True, False, True, False],
        )
        self.assertEqual(
            controls["runs"][3]["failures"], [f"{t} server" for t in TARGETS]
        )
        self.assertTrue(controls["all_replays_identical"])
        self.assertEqual(len(controls["scoring_replays"]), 6)
        for run in controls["runs"]:
            name = run["name"]
            if name in ("strict", "pinned"):
                continue
            raw = (DATA / f"casp17-{name}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), run["sha256"])
            data = json.loads(raw)
            self.assertEqual(data["manifests"], SUMS)
            self.assertEqual(data["seed"], SEED)
            self.assertEqual(set(data["targets"]), set(TARGETS))
            for target, values in data["targets"].items():
                self.assertEqual(values["tokens"], TARGETS[target])
                arms = set(GROUPS) - ({"expert"} if target == "R2452" else set())
                self.assertEqual(set(values["submissions"]), arms)
                for arm in values["submissions"].values():
                    self.assertEqual(match_bundle(arm["matrix"]), arm)
                    self.assertFalse(arm["rank_equivalent"])
                if name != "original":
                    comp = values["original"]
                    self.assertEqual(comp["passed"], name == "main")
                    self.assertEqual(comp["passed"], all(comp["checks"].values()))
                    self.assertEqual([r["draw"] for r in comp["rows"]], list(range(N)))
                    self.assertEqual(
                        comp["summary"]["matched_ranks"],
                        sum(r["rank"] == r["original_rank"] for r in comp["rows"]),
                    )


if __name__ == "__main__":
    unittest.main()
