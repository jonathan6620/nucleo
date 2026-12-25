"""CPU-only tests for public long pools. No weights or CUDA required."""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from long_finalize import check_failure, finish_rank, selected_files  # noqa: E402
from long_audit import (  # noqa: E402
    FP32,
    compare_finals,
    fixed_draw,
    identical_input,
    raw_summary,
    repeatability,
    totals,
)
from long_msa import canonical, observe, row_fixture  # noqa: E402
from metrics import direct, smoke, strict_geometry, validate_scores  # noqa: E402
from receipts import SCORER, read, score_fixture, validate_predictions  # noqa: E402
from candidate import Prediction  # noqa: E402
from cases import campaign_case, slots  # noqa: E402
from long_cases import POOLS, RAW_ATOMS, ROWS, long_case, manifest, select_pools  # noqa: E402
from panel import CONFIDENCE, RELEASE, SOURCE, TARGETS, sha, write  # noqa: E402

REPO = HERE.parents[4]
RECORDS = REPO / "casp17"


class LongCases(unittest.TestCase):
    def test_selection_scopes(self) -> None:
        self.assertEqual(select_pools("long"), list(POOLS))
        self.assertEqual(select_pools("R2429"), ["R2429A1", "R2429A4", "R2429Expand"])
        self.assertEqual(select_pools("R2350Off"), ["R2350Off"])
        for key in ("", "all", "R235", "R2454", "R2350A", "R2351Off/../"):
            with self.assertRaises(ValueError):
                select_pools(key)

    def test_public_pools(self) -> None:
        self.assertEqual(len(POOLS), 15)
        self.assertEqual(sum(len(p.picks) for p in POOLS.values()), 19)
        self.assertEqual(
            sum(len({x.rank for x in p.picks}) for p in POOLS.values()), 18
        )
        self.assertEqual(sum(not p.msa for p in POOLS.values()), 3)
        seen: set[str] = set()
        draws = 0
        templates = 0
        for key, pool in POOLS.items():
            with self.subTest(key=key):
                case = long_case(key, RECORDS)
                records = selected_files(case, REPO)
                self.assertEqual(case.name, next(iter(records)))
                self.assertFalse(seen.intersection(records))
                seen.update(records)
                self.assertEqual(case.rank, pool.picks[0].rank)
                self.assertEqual(case.member, pool.member)
                self.assertEqual(case.raw_atoms, RAW_ATOMS[case.target])
                self.assertEqual(
                    case.raw_atoms - case.atoms, int(key.startswith("R2429"))
                )
                self.assertEqual(
                    case.iterations, 0 if key in ("R2350A4", "R2351Off") else 100
                )
                draws += case.samples
                recipe = campaign_case(case, RECORDS)
                job = recipe.native()
                case.check_alignment(job.alignment)
                self.assertEqual(job.seed, pool.seed)
                self.assertEqual(len(recipe.seq), TARGETS[case.target])
                self.assertEqual(recipe.single_query, not pool.msa)
                self.assertEqual(case.msa_rows, ROWS[case.target] if pool.msa else 1)
                self.assertEqual("--max-msa=1" in case.native_flags(), not pool.msa)
                self.assertIn(f"--samples={case.samples}", case.native_flags())
                self.assertEqual(bool(case.template), pool.member == "PDB-2")
                if case.template:
                    templates += len(recipe.template_slots())
        self.assertEqual((draws, len(seen), templates), (105, 19, 26))

    def test_public_recipes_and_pool_sizes(self) -> None:
        for target in RAW_ATOMS:
            hashes = manifest(RECORDS, target)
            for group in ("base", "server"):
                recipe = Path(group) / "RECIPE.md"
                path = RECORDS / target / recipe
                self.assertEqual(sha(path), hashes[recipe])
                self.assertIn("4 recycles", path.read_text())
                if target == "R2429":
                    self.assertIn("15 samples", path.read_text())
                else:
                    script = Path(group) / "scripts/single_fleet_base.sh"
                    source = RECORDS / target / script
                    self.assertEqual(sha(source), hashes[script])
                    self.assertIn('N_SAMPLE="${N_SAMPLE:-5}"', source.read_text())
                    self.assertIn('SEEDS="${SEEDS:-101,202,303}"', source.read_text())

    def test_multiple_selections(self) -> None:
        selections = {}
        for key in ("R2350A1", "R2351A1", "R2352A1", "R2429A1"):
            files = selected_files(long_case(key, RECORDS), REPO)
            selections[key] = [
                (name[5:], pick.rank) for name, (pick, _) in files.items()
            ]
        self.assertEqual(
            selections,
            {
                "R2350A1": [("TS488_1", 2), ("TS859_1", 4)],
                "R2351A1": [("TS488_1", 0), ("TS859_1", 0)],
                "R2352A1": [("TS488_1", 2), ("TS859_1", 4)],
                "R2429A1": [("TS488_4", 0), ("TS488_5", 1)],
            },
        )

    def test_reject_changed_case_or_alignment(self) -> None:
        case = long_case("R2350A1", RECORDS)
        for wrong in (
            replace(case, rank=4),
            replace(case, seed=505),
            replace(case, msa_sha=None),
        ):
            with self.assertRaisesRegex(ValueError, "Changed long-pool"):
                wrong.verify_record(RECORDS)
        with self.assertRaises(ValueError):
            case.check_alignment("")
        with self.assertRaises(ValueError):
            long_case("R2350Off", RECORDS).check_alignment(">A\nUGAA\n")

    def test_gapped_template_preserves_query_indices(self) -> None:
        case = long_case("R2429A4", RECORDS)
        recipe = campaign_case(case, RECORDS)
        assert recipe.template
        with recipe.template.open(newline="") as stream:
            expected = {
                i: tuple(float(row[f"{k}_1"]) for k in "xyz")
                for i, row in enumerate(csv.DictReader(stream), 1)
                if row["x_1"]
            }
        (rendered,) = recipe.template_slots()
        actual = {}
        for line in rendered.splitlines():
            if line.startswith("ATOM "):
                row = line.split()
                self.assertEqual(row[8], row[15])
                actual[int(row[15])] = tuple(map(float, row[10:13]))
        self.assertEqual(len(expected), 260)
        self.assertEqual(actual, expected)

    def test_four_templates_keep_full_precision(self) -> None:
        recipe = campaign_case(long_case("R2350A4", RECORDS), RECORDS)
        assert recipe.template
        with recipe.template.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        items = recipe.template_slots()
        self.assertEqual(len(items), 4)
        for i, rendered in enumerate(items, 1):
            points = [
                line.split()
                for line in rendered.splitlines()
                if line.startswith("ATOM ")
            ]
            for point, entry in zip(points, rows, strict=True):
                self.assertEqual(
                    tuple(map(float, point[10:13])),
                    tuple(float(entry[f"{axis}_{i}"]) for axis in "xyz"),
                )
        with self.assertRaisesRegex(ValueError, "lose precision"):
            slots(recipe.template, recipe.seq)

    def test_bad_template_point(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slot.csv"
            for point in ("1,,2", "nan,1,2", "0,inf,1", ",,"):
                path.write_text(f"ID,resname,x_1,y_1,z_1\nt_1,G,{point}\n")
                with self.assertRaises(ValueError):
                    slots(path, "G", mmcif=True)

    def test_off_requires_two_identical_queries(self) -> None:
        case = long_case("R2352Off", RECORDS)
        raw = np.full((2, TARGETS[case.target]), 65536 + 22, dtype=np.uint32)
        raw[:, :5] = np.arange(21, 26) + 65536
        self.assertEqual(canonical(raw, case)[0, :5].tolist(), [31, 21, 22, 23, 24])
        for code in (65536 + 23, 65536 + 30, 22, 65536 + 256 + 22):
            raw[1, -1] = code
            with self.assertRaises(ValueError):
                canonical(raw, case)

    def test_reference_draw_order_and_boundaries(self) -> None:
        case = long_case("R2352A1", RECORDS)
        raw = np.full(
            (case.msa_rows, TARGETS[case.target]), 65536 + 22, dtype=np.uint32
        )
        with patch("long_msa.subprocess.check_output") as probe:
            probe.return_value = "0 1\n1 0\n0 1\n2\n"
            draws = observe(case, raw, HERE)["draws"]
            self.assertEqual(draws[0], draws[2])
            self.assertNotEqual(draws[0], draws[1])
            self.assertEqual(draws[3]["count"], 1)
            for bad in ("", "-1", "1 1", str(case.msa_rows), "2\n3"):
                probe.return_value = "0\n0\n0\n" + bad
                with self.assertRaises(ValueError):
                    observe(case, raw, HERE)

    def test_both_stored_queries_represent_the_same_release_row(self) -> None:
        case = long_case("R2352Off", RECORDS)
        raw = np.full((2, TARGETS[case.target]), 65536 + 22, dtype=np.uint32)
        with patch("long_msa.subprocess.check_output", return_value="0\n1\n1\n0"):
            draws = observe(case, raw, HERE)["draws"]
        self.assertEqual(draws, [draws[0]] * 4)


class LongControls(unittest.TestCase):
    def test_reference_inputs_and_scores(self) -> None:
        draws = rows = 0
        for key in POOLS:
            with self.subTest(key=key):
                case = long_case(key, RECORDS)
                held = selected_files(case, REPO)[case.name][1]
                scores = score_fixture(case)
                validate_scores(case, scores, sha(held))
                validate_predictions(
                    case,
                    [
                        Prediction(held, r["rank"], r["draw"], r["confidence"])
                        for r in scores["rows"]
                    ],
                )
                self.assertTrue(smoke(case, scores, scores)["passed"])
                draws += len(scores["rows"])
                trace = row_fixture(case)
                self.assertEqual(trace["shape"], [case.msa_rows, TARGETS[case.target]])
                self.assertRegex(trace["msa_sha256"], r"^[a-f0-9]{64}$")
                self.assertEqual(
                    trace["nonzero_deletions"], {"has_deletion": 0, "deletion_value": 0}
                )
                self.assertEqual(len(trace["draws"]), 4)
                for step in trace["draws"]:
                    self.assertTrue(1 <= step["count"] <= case.msa_rows)
                    self.assertRegex(step["sha256"], r"^[a-f0-9]{64}$")
                    if case.msa_rows == 1:
                        self.assertEqual(
                            step["sha256"], hashlib.sha256(bytes(4)).hexdigest()
                        )
                    rows += step["count"]
        self.assertEqual((draws, rows), (105, 108702))

    def test_missing_duplicate_and_swapped_controls(self) -> None:
        case = long_case("R2429A4", RECORDS)
        fixture = score_fixture(case)
        rows = fixture["rows"]
        for bad in (rows[:-1], rows[:-1] + [rows[0]], rows[::-1]):
            with self.assertRaisesRegex(ValueError, "rank"):
                smoke(case, fixture | {"rows": bad}, fixture)
        swapped = [dict(r) for r in rows]
        swapped[0]["rank"], swapped[1]["rank"] = rows[1]["rank"], rows[0]["rank"]
        result = smoke(case, fixture | {"rows": swapped}, fixture)
        self.assertFalse(result["passed"])
        self.assertEqual(result["matched_ranks"], case.samples - 2)
        wrong_seed = long_case("R2429Expand", RECORDS)
        with self.assertRaises(ValueError):
            validate_scores(wrong_seed, fixture, fixture["archived_sha256"])
        with self.assertRaises(ValueError):
            row_fixture(replace(case, seed=wrong_seed.seed))


class LongComparisons(unittest.TestCase):
    def test_only_verified_openmm_nan_can_leave_the_final_score_empty(self) -> None:
        case = long_case("R2429A1", RECORDS)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pred = Prediction(out / "original.cif", 1, 0, {})
            pred.path.write_bytes(b"input")
            raw = out / "raw.pdb"
            raw.write_bytes(b"rounded")
            info = dict(
                failure="openmm_coordinate_nan",
                iterations=100,
                cpu_threads=1,
                hydrogen_seed=101,
                k=0.0,
                input_sha256=sha(pred.path),
                pdb_sha256=sha(raw),
                final_sha256=None,
            )
            write(out / "receipt.json", info)
            with patch("long_finalize.finalize") as worker:
                worker.side_effect = subprocess.CalledProcessError(3, "relax")
                self.assertEqual(finish_rank(HERE, REPO, case, pred, out), info)
                worker.side_effect = subprocess.CalledProcessError(1, "relax")
                with self.assertRaises(subprocess.CalledProcessError):
                    finish_rank(HERE, REPO, case, pred, out)
            for edit in (
                dict(iterations=50),
                dict(failure="unknown"),
                dict(pdb_sha256=""),
            ):
                with self.assertRaises(ValueError):
                    check_failure(case, out, pred, info | edit)
            (out / "final.pdb").write_bytes(raw.read_bytes())
            with self.assertRaises(ValueError):
                check_failure(case, out, pred, info)

    def test_missing_final_never_uses_the_raw_score_as_a_pass(self) -> None:
        case = long_case("R2429A1", RECORDS)
        with tempfile.TemporaryDirectory() as tmp:
            paths = {k: Path(tmp) / k for k in FP32}
            for label, path in paths.items():
                folder = path / "rank-1"
                folder.mkdir(parents=True)
                write(
                    folder / "receipt.json",
                    {"failure": "openmm_coordinate_nan"} if label == "repeat" else {},
                )
            with (
                patch(
                    "long_audit.geometry", return_value=dict(tm=1.0, c1p=0.0)
                ) as score,
                patch("long_audit.relax_inputs", return_value={}),
            ):
                pairs = compare_finals(case, 1, paths)
            self.assertEqual(score.call_count, 4)
            self.assertTrue(pairs["native_primary"]["passed"])
            for key in ("native_repeat", "repeat_primary"):
                self.assertTrue(pairs[key]["input_geometry"]["passed"])
                self.assertEqual(pairs[key]["missing"], ["repeat"])
                self.assertIsNone(pairs[key]["tm"])
                self.assertIsNone(pairs[key]["c1p"])
                self.assertFalse(pairs[key]["passed"])

    def test_identical_input_compares_distinct_runs_and_counts_shared_rank_once(
        self,
    ) -> None:
        case = long_case("R2351A1", RECORDS)
        with tempfile.TemporaryDirectory() as temp:
            first, second = (Path(temp) / d for d in ("first", "second"))
            for root in first, second:
                rank = root / "rank-0"
                rank.mkdir(parents=True)
                (root / "report.json").write_text("{}")
                for name in ("raw.pdb", "relax100.pdb", "final.pdb", "receipt.json"):
                    (rank / name).write_bytes(b"{}")
            same = identical_input(case, first, second)
            with self.assertRaisesRegex(ValueError, "Reused"):
                identical_input(case, first, first)
            (second / "rank-0/relax100.pdb").write_bytes(b"changed")
            changed = identical_input(case, first, second)
            reruns = dict.fromkeys(FP32, same) | {"native": changed}
            counts = repeatability([dict(identical_input=reruns)])
            assert counts is not None
            self.assertEqual(counts["files"], 3)
            self.assertEqual(counts["minimized_identical"], 2)
            self.assertEqual(counts["final_identical"], 3)
            (second / "rank-0/raw.pdb").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                identical_input(case, first, second)
        self.assertIsNone(repeatability([dict(identical_input=None)]))

    def test_kept_raw_file_is_not_a_minimization(self) -> None:
        case = long_case("R2350A4", RECORDS)
        with tempfile.TemporaryDirectory() as tmp:
            paths = (Path(tmp) / "first", Path(tmp) / "second")
            for root in paths:
                rank = root / "rank-1"
                rank.mkdir(parents=True)
                (root / "report.json").touch()
                for name in ("raw.pdb", "final.pdb", "receipt.json"):
                    (rank / name).write_bytes(b"{}")
            self.assertIsNone(identical_input(case, *paths)["ranks"]["1"]["minimized"])

    def test_direct_rejects_oracle_in_rank_order(self) -> None:
        case = long_case("R2350A1", RECORDS)
        predictions = [
            Prediction(HERE, i, case.samples - i - 1, {}) for i in range(case.samples)
        ]
        with self.assertRaisesRegex(ValueError, "draw order"):
            direct(case, predictions, predictions)

    def test_diagnostic_follows_bf16_without_reselection(self) -> None:
        pick = POOLS["R2351A1"].picks[0]
        a = Prediction(Path("first"), 0, 1, {})
        b = Prediction(Path("second"), 1, 0, {})
        preds = {k: [a, b] for k in ("native", "primary", "repeat", "bf16")}
        held = Path("held")
        with patch("long_audit.geometry", return_value={"tm": 0.5}) as score:
            self.assertIsNone(fixed_draw(preds, pick, held, 389))
            score.assert_not_called()
            preds["bf16"] = [replace(a, rank=1), replace(b, rank=0)]
            result = fixed_draw(preds, pick, held, 389)
            self.assertEqual(
                result,
                {
                    k: {"rank": 1, "raw": {"tm": 0.5}}
                    for k in ("native", "primary", "repeat")
                },
            )
            self.assertEqual(score.call_count, 3)
            score.assert_called_with(b.path, held, 389)
        self.assertEqual(preds["native"][0].rank, 0)

    def test_one_failed_draw_fails_the_pool(self) -> None:
        row = dict(
            draw=0,
            rank=0,
            original_rank=0,
            tm=1.0,
            c1p=0.0,
            all_atom_rmsd=0.0,
            max_b_delta=0.0,
            abs_delta=dict.fromkeys(CONFIDENCE, 0.0),
        )
        for edit in (
            dict(rank=1),
            dict(tm=0.99989),
            dict(c1p=0.051),
            dict(all_atom_rmsd=0.051),
            dict(max_b_delta=0.051),
            dict(abs_delta=dict.fromkeys(CONFIDENCE, 0.1)),
        ):
            data = dict(
                summary={},
                rows=[row, row | dict(draw=1) | edit],
                checks={"failed": False},
                passed=False,
            )
            summary = raw_summary(data)
            self.assertEqual(summary["failed_draws"], [1])
            self.assertEqual(summary["failures"], [row | dict(draw=1) | edit])
            with self.assertRaises(ValueError):
                raw_summary(data | {"passed": True})


class LongMeasurements(unittest.TestCase):
    def test_checked_report_and_frozen_controls(self) -> None:
        path = HERE.parents[1] / "measurements/casp17-fleet-long.json"
        self.assertEqual(
            sha(path),
            "2b2a255c6eb9955ca03e3dfc2eb52c1a467a0daeec6c9229d10765f43b0390c4",
        )
        data = read(path)
        self.assertEqual(data["release"], RELEASE)
        self.assertEqual(data["source_digest"], SOURCE)
        self.assertEqual(data["scorer_sha256"], SCORER)
        self.assertEqual(data["probe_sha256"], sha(HERE / "msa_rows.cpp"))
        pools = data["pools"]
        self.assertEqual(set(pools), set(POOLS))
        s = totals(pools)
        self.assertEqual(data["summary"], s)
        self.assertEqual(
            (s["pools"], s["draws"], s["submissions"], s["distinct_files"]),
            (15, 105, 19, 18),
        )
        self.assertEqual((s["templates"], s["templates_passed"]), (8, 8))
        self.assertEqual(s["raw_both"]["draws"], 101)
        self.assertEqual(s["final_both"], 11)
        self.assertEqual(s["final_distinct_both"], 10)
        self.assertEqual(s["identical_input"]["final_identical"], 53)
        self.assertEqual(s["identical_input"]["failed_twice"], 1)
        for key, r in pools.items():
            with self.subTest(key=key):
                case = long_case(key, RECORDS)
                self.assertEqual(r["samples"], case.samples)
                self.assertEqual(
                    r["row_counts"], [v["count"] for v in row_fixture(case)["draws"]]
                )
                self.assertTrue(
                    r["row_fixture_exact"] and all(r["row_checks"].values())
                )
                self.assertTrue(
                    r["primary_fixture_exact"] and r["primary_smoke"]["passed"]
                )
                self.assertGreaterEqual(
                    min(r["min_free_mib"], *r["original_min_free_mib"].values()), 1024
                )
                self.assertEqual(len(set(r["receipt_sha256"].values())), 4)
                self.assertEqual(set(r["selections"]), set(selected_files(case, REPO)))
                scores = score_fixture(case)["rows"]
                for name, sel in r["selections"].items():
                    row = scores[sel["primary"]["draw"]]
                    self.assertEqual(row["rank"], sel["rank"])
                    if name == case.name:
                        self.assertEqual(row["tm"], sel["primary"]["raw"]["tm"])
                        self.assertEqual(row["c1p"], sel["primary"]["raw"]["c1p"])
                for raw in r["raw"].values():
                    self.assertEqual(raw["passed"], not raw["failed_draws"])
                    self.assertEqual(
                        raw["failed_draws"], [f["draw"] for f in raw["failures"]]
                    )
                    self.assertEqual(
                        raw["matched_ranks"] + len(raw["rank_changes"]), case.samples
                    )

    def test_observed_draw_swap_and_missing_output_are_not_reselected(self) -> None:
        data = read(HERE.parents[1] / "measurements/casp17-fleet-long.json")["pools"]
        r = data["R2429Expand"]
        for pair in ("native_primary", "native_repeat"):
            self.assertEqual(r["raw"][pair]["failed_draws"], [1, 12])
            self.assertEqual(data["R2429A4"]["raw"][pair]["failed_draws"], [7, 10])
        sel = r["selections"]["R2429TS859_1"]
        self.assertEqual(
            (sel["rank"], sel["native"]["draw"], sel["primary"]["draw"]), (3, 1, 12)
        )
        self.assertEqual(sel["fixed_primary_draw"]["native"]["rank"], 4)
        failed = data["R2429A1"]["selections"]["R2429TS488_5"]["repeat"]
        self.assertEqual(failed["failure"], "openmm_coordinate_nan")
        self.assertIsNone(failed["final"])
        self.assertFalse(failed["archive_match"])

    def test_archive_and_final_gates_at_each_recorded_rank(self) -> None:
        data = read(HERE.parents[1] / "measurements/casp17-fleet-long.json")
        before, after, originals = set(), set(), set()
        for pool in data["pools"].values():
            for name, choice in pool["selections"].items():
                pairs = pool["final_pairs"][str(choice["rank"])]
                native = [pairs[key] for key in ("native_primary", "native_repeat")]
                if all(strict_geometry(p["input_geometry"]) for p in native):
                    before.add(name)
                for pair in pairs.values():
                    self.assertEqual(
                        pair["passed"], not pair["missing"] and strict_geometry(pair)
                    )
                if all(p["passed"] for p in native):
                    after.add(name)
                if pairs["repeat_primary"]["passed"]:
                    originals.add(name)
                for label in (*FP32, "bf16"):
                    pick = choice[label]
                    self.assertEqual(
                        pick["archive_match"],
                        pick["final"] is not None and strict_geometry(pick["final"]),
                    )
        self.assertEqual((len(before), len(after), len(originals)), (18, 11, 16))
        self.assertEqual(
            (before & originals) - after,
            {"R2350TS859_5", "R2352TS859_1", "R2353TS488_1", "R2353TS859_1"},
        )
        self.assertFalse(any(data["summary"]["archive"].values()))

    def test_fixed_bf16_diagnostic_uses_same_draw_in_fp32_fixture(self) -> None:
        pools = read(HERE.parents[1] / "measurements/casp17-fleet-long.json")["pools"]
        changed = {}
        for key, pool in pools.items():
            self.assertTrue(pool["bf16_same_rows"])
            case = long_case(key, RECORDS)
            scores = score_fixture(case)["rows"]
            for name, pick in pool["selections"].items():
                draw = pick["bf16"]["draw"]
                fixed = pick["fixed_bf16_draw"]
                if draw == pick["primary"]["draw"]:
                    self.assertIsNone(fixed)
                    continue
                changed[name] = draw
                row = scores[draw]
                self.assertNotEqual(pick["rank"], row["rank"])
                self.assertEqual(fixed["primary"]["rank"], row["rank"])
                if name == case.name:
                    self.assertEqual(
                        fixed["primary"]["raw"], {"tm": row["tm"], "c1p": row["c1p"]}
                    )
        self.assertEqual(
            changed,
            {
                "R2353TS859_1": 3,
                "R2429TS488_5": 14,
                "R2429TS859_2": 10,
                "R2429TS859_1": 13,
            },
        )

    def test_both_controls_required_for_shared_draw(self) -> None:
        data = read(HERE.parents[1] / "measurements/casp17-fleet-long.json")["pools"]
        shared = data["R2351A1"]
        d = shared["selections"]["R2351TS488_1"]["native"]["draw"]
        shared["raw"]["native_primary"]["failed_draws"] = [d]
        shared["raw"]["native_repeat"]["failed_draws"] = [(d + 1) % 5]
        t = totals({"R2351A1": shared})["raw_both"]
        self.assertEqual(t, dict(draws=3, pools=0, submissions=0, distinct_files=0))


if __name__ == "__main__":
    unittest.main()
