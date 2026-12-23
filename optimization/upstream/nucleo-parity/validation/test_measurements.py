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
from panel import (  # noqa: E402
    CHECKPOINT,
    GROUPS,
    HOLO,
    N,
    PANELS,
    QUICK,
    RELEASE,
    SEED,
    SUMS,
    TARGETS,
    held_group,
    match_bundle,
    summarize_draws,
)
from compact import scores  # noqa: E402
from summarize import limits  # noqa: E402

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

    def test_casp17_new_native_runs(self) -> None:
        for filename, panel in [
            ("pr47-parity", "quick"),
            ("pr47-small", "quick"),
            ("r2429", "r2429"),
            ("r2429-small", "r2429"),
            ("ribozymes", "ribozymes"),
        ]:
            saved = json.loads((DATA / f"casp17-{filename}.json").read_bytes())
            self.assertEqual(saved["release"], RELEASE)
            self.assertEqual(saved["checkpoint_sha256"], CHECKPOINT)
            self.assertEqual(saved["seed"], SEED)
            self.assertEqual(saved["samples"], N)
            self.assertEqual(saved["panel"], panel)
            self.assertEqual(tuple(saved["targets"]), PANELS[panel])
            self.assertEqual(saved["original_fp32_match"], panel != "ribozymes")
            self.assertEqual(saved["sampler_confirmations"], len(PANELS[panel]))
            self.assertIsNone(saved["control"])
            self.assertRegex(saved["binary_sha256"], "^[a-f0-9]{64}$")
            self.assertGreaterEqual(
                min(saved["native_min_free_mib"], saved["original_min_free_mib"]), 1024
            )
            self.assertNotEqual(saved["report_sha256"], saved["replay_sha256"])
            for name, values in saved["targets"].items():
                self.assertEqual(values["rna_length"], TARGETS[name])
                original = values["against_original"]
                self.assertEqual(original["pairs"], N)
                self.assertEqual(original["matched_ranks"], N)
                failed = {k for k, passed in limits(original).items() if not passed}
                self.assertEqual(failed, {"tm"} if name == "R2351" else set())
                self.assertEqual(original["passed"], not failed)
                self.assertEqual(
                    set(values["submissions"]), {held_group(name, g) for g in GROUPS}
                )
                for s in values["submissions"].values():
                    self.assertGreaterEqual(s["one_to_one_tm"], s["rank_matched_tm"])
                    self.assertGreaterEqual(
                        s["original_one_to_one_tm"], s["original_rank_matched_tm"]
                    )
                    self.assertFalse(s["rank_equivalent"])

    def test_rebased_pr_before_and_after(self) -> None:
        stock, patched = [
            json.loads((DATA / f"casp17-pr47-{name}.json").read_bytes())
            for name in ("stock", "parity")
        ]
        for key in (
            "release",
            "checkpoint_sha256",
            "compressed_weights_sha256",
            "original_sha256",
            "oracle_sha256",
            "seed",
            "samples",
            "panel",
            "usalign",
        ):
            self.assertEqual(stock[key], patched[key], key)
        self.assertNotEqual(stock["binary_sha256"], patched["binary_sha256"])
        self.assertNotEqual(stock["report_sha256"], stock["replay_sha256"])
        self.assertGreaterEqual(stock["native_min_free_mib"], 1024)
        self.assertFalse(stock["original_fp32_match"])
        self.assertEqual(stock["sampler_confirmations"], 0)
        self.assertEqual(tuple(stock["targets"]), QUICK)
        for name, ranks in zip(QUICK, (0, 1), strict=True):
            case = stock["targets"][name]
            ref = case["against_original"]
            self.assertEqual(ref["pairs"], N)
            self.assertEqual(ref["matched_ranks"], ranks)
            self.assertFalse(ref["passed"])
            self.assertFalse(any(limits(ref)[k] for k in ("tm", "c1p", "ranks")))
            other = patched["targets"][name]["submissions"]
            self.assertEqual(set(case["submissions"]), set(other))
            for group, metrics in case["submissions"].items():
                for key in ("original_rank_matched_tm", "original_one_to_one_tm"):
                    self.assertEqual(metrics[key], other[group][key])

    def test_casp17_reference_settings(self) -> None:
        control = json.loads((DATA / "casp17-r2429-chunks.json").read_bytes())
        native = json.loads((DATA / "casp17-r2429.json").read_bytes())
        for key in ("release", "checkpoint_sha256", "samples", "seed", "usalign"):
            self.assertEqual(control[key], native[key])
        self.assertEqual(control["target"], "R2429")
        default, reduced = control["captures"]
        self.assertEqual(default["receipt_sha256"], native["oracle_sha256"])
        self.assertNotEqual(default["receipt_sha256"], reduced["receipt_sha256"])
        self.assertIsNone(default["chunk_override"])
        self.assertIsNone(default["allocator_mib"])
        self.assertEqual(reduced["chunk_override"], 64)
        self.assertEqual(reduced["allocator_mib"], 4432)
        self.assertGreaterEqual(
            min(c["min_free_mib"] for c in control["captures"]), 1024
        )
        self.assertEqual(control["summary"], summarize_draws(control["rows"]))
        self.assertEqual(control["checks"], limits(control["summary"]))
        self.assertTrue(control["passed"] and all(control["checks"].values()))

    def test_casp17_decimal_example(self) -> None:
        data = json.loads((DATA / "casp17-decimal-example.json").read_bytes())
        self.assertEqual(data["release"], RELEASE)
        self.assertEqual(data["usalign"], "20241108")
        self.assertTrue(data["identical_coordinates"])
        reference = Path("casp17/R2351/server/submission/R2351TS859_1")
        source = next(p / reference for p in DATA.parents if (p / reference).is_file())
        self.assertEqual(
            hashlib.sha256(source.read_bytes()).hexdigest(), data["input_sha256"]
        )
        for name in ("standard_self", "exponent_self", "restored"):
            self.assertEqual(data["pairs"][name], {"tm": 1.0, "core_rmsd": 0.0})
        for name in ("standard_exponent", "exponent_standard"):
            self.assertEqual(data["pairs"][name], {"tm": 0.9979, "core_rmsd": 1.0})

    def test_casp17_one_binary_across_all_seven_cases(self) -> None:
        runs = [
            json.loads((DATA / f"casp17-{name}.json").read_bytes())
            for name in ("pr47-small", "r2429-small", "ribozymes")
        ]
        for key in (
            "binary_sha256",
            "compressed_weights_sha256",
            "checkpoint_sha256",
            "release",
            "seed",
            "samples",
            "usalign",
        ):
            self.assertEqual(len({r[key] for r in runs}), 1, key)
        baseline = json.loads((DATA / "casp17-r2429.json").read_bytes())
        for key in ("oracle_sha256", "original_sha256", "targets"):
            self.assertEqual(runs[1][key], baseline[key], key)
        targets = {name: case for run in runs for name, case in run["targets"].items()}
        self.assertEqual(set(targets), set(TARGETS) - set(HOLO))
        rows = [c["against_original"] for c in targets.values()]
        self.assertEqual(sum(row["matched_ranks"] for row in rows), 35)
        self.assertEqual(max(row["max_c1p_rmsd"] for row in rows), 0.000839)
        self.assertTrue(
            all(
                not v["submissions"]["server"]["rank_equivalent"]
                for v in targets.values()
            )
        )

    def test_casp17_long_run_and_formatting_control(self) -> None:
        run = json.loads((DATA / "casp17-ribozymes.json").read_bytes())
        audit = json.loads((DATA / "casp17-ribozymes-decimal.json").read_bytes())
        short = json.loads((DATA / "casp17-pr47-small.json").read_bytes())
        self.assertEqual(run["original_chunk_override"], 64)
        self.assertEqual(run["allocator_limit_mib"], 4432)
        for key in ("binary_sha256", "compressed_weights_sha256"):
            self.assertEqual(run[key], short[key])
        for key in ("release", "panel", "usalign", "report_sha256"):
            self.assertEqual(run[key], audit[key])
        self.assertFalse(audit["official_fp32_match"])
        self.assertTrue(audit["decimal_fp32_match"])
        self.assertEqual(tuple(audit["targets"]), PANELS["ribozymes"])
        for name, diagnostic in audit["targets"].items():
            official = diagnostic["official"]
            self.assertEqual(
                run["targets"][name]["against_original"],
                dict(passed=all(limits(official).values()), **official),
            )
            control = diagnostic["decimal"]
            self.assertEqual(control, dict(official, min_tm=1.0))
            self.assertEqual(diagnostic["decimal_checks"], limits(control))
            self.assertTrue(all(diagnostic["decimal_checks"].values()))
            if name == "R2351":
                changed = [
                    p
                    for p in diagnostic["affected"]
                    if p["official_tm"] != p["decimal_tm"]
                ]
                self.assertEqual(len(changed), 1)
                self.assertEqual(changed[0]["draw"], 1)
                self.assertEqual(changed[0]["reference_exponents"], 1)
                self.assertEqual(changed[0]["official_tm"], 0.99892)
                self.assertEqual(changed[0]["decimal_tm"], 1.0)

    def test_casp17_holo_is_an_archived_control(self) -> None:
        file = json.loads((DATA / "casp17-holo.json").read_bytes())
        self.assertEqual(file["release"], RELEASE)
        self.assertEqual(file["panel"], "holo")
        self.assertEqual(file["control"], "server")
        self.assertIsNone(file["seed"])
        self.assertNotIn("original_fp32_match", file)
        self.assertEqual(tuple(file["targets"]), PANELS["holo"])
        for name, case in file["targets"].items():
            self.assertEqual(case["rna_length"], TARGETS[name])
            self.assertEqual(case["input_ligand"], HOLO[name][1])
            self.assertEqual(set(case["submissions"]), set(GROUPS))
            self.assertNotIn("against_original", case)
            server = case["submissions"]["server"]
            self.assertTrue(server["rank_equivalent"])
            self.assertEqual(server["rank_matched_tm"], 1)
            self.assertEqual(server["one_to_one_mean_c1p"], 0)

    def test_casp17_export_detects_edited_summary(self) -> None:
        data = json.loads((DATA / "casp17-main.json").read_bytes())
        arm = data["targets"]["R2454"]["submissions"]["base"]
        self.assertEqual(scores(arm)["rank_matched_tm"], arm["rank_matched_tm"])
        arm["rank_matched_tm"] = 1.0
        with self.assertRaisesRegex(ValueError, "score matrix"):
            scores(arm)

    def test_casp17(self) -> None:
        repeat = json.loads((DATA / "casp17-repeat.json").read_bytes())
        self.assertEqual(repeat["dtype"], "fp32")
        self.assertEqual(repeat["summary"]["same_rank"], N * len(QUICK))
        self.assertLessEqual(repeat["summary"]["max_c1p_rmsd"], 0.05)
        controls = json.loads((DATA / "casp17-controls.json").read_bytes())
        self.assertEqual(
            [r["identical_to_first"] for r in controls["runs"]],
            [True, True, False, True, False],
        )
        self.assertEqual(
            controls["runs"][3]["failures"], [f"{t} server" for t in QUICK]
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
            self.assertEqual(data["manifests"], {t: SUMS[t] for t in QUICK})
            self.assertEqual(data["seed"], SEED)
            self.assertEqual(set(data["targets"]), set(QUICK))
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
