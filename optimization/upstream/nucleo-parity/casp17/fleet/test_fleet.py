"""CPU checks using public CASP records and the scoring environment."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import check  # noqa: E402
import audit  # noqa: E402
import receipts  # noqa: E402
import shared_pool  # noqa: E402
from campaigns import CAMPAIGNS, SELECTIONS, CORE, EXT  # noqa: E402
from candidate import Prediction, native_jobs  # noqa: E402
from cases import campaign_case  # noqa: E402
from metrics import relax_inputs, smoke, strict_geometry  # noqa: E402
from panel import RELEASE, Row, load_panel, sha, write  # noqa: E402

REPO = HERE.parents[4]
MEASUREMENTS = HERE.parents[1] / "measurements"
OFF = CAMPAIGNS["R2454"]
ON = CAMPAIGNS["R2452"]


class Recipes(unittest.TestCase):
    def test_all_pinned_selections(self) -> None:
        public = REPO / "casp17"
        expected = {
            "R2454": ("R2454TS859_2", 101, 8, 6, 7, 1, []),
            "R2452": ("R2452TS859_5", 202, 10, 2, 0, 14, []),
            "R2454RegA": ("R2454TS859_5", 101, 15, 0, 12, 1, [13] * 3),
            "R2452Core": ("R2452TS859_3", 101, 15, 9, 4, 14, [46] * 4),
            "R2452Ext": ("R2452TS859_1", 202, 10, 0, 5, 14, [50] * 4),
            "R2454Base": ("R2454TS488_2", 101, 15, 0, 9, 1019, [13] * 3),
            "R2452Base": ("R2452TS488_5", 303, 15, 1, 13, 14, []),
        }
        self.assertEqual(set(SELECTIONS), set(expected))
        self.assertEqual(sum(c.samples for c in SELECTIONS.values()), 88)
        for key, spec in SELECTIONS.items():
            with self.subTest(key=key):
                name, seed, count, rank, draw, rows, coverage = expected[key]
                self.assertEqual(spec.key, key)
                self.assertEqual(
                    (spec.name, spec.seed, spec.samples, spec.rank),
                    (name, seed, count, rank),
                )
                spec.verify_record(public)
                fixture = receipts.score_fixture(spec)
                self.assertTrue(smoke(spec, fixture, fixture)["passed"])
                self.assertEqual(fixture["rows"][draw]["rank"], rank)
                _, submissions = load_panel(REPO, (spec.target,))
                held = submissions[spec.target][spec.group][spec.model - 1]
                self.assertEqual(
                    (held.name, sha(held)), (name, fixture["archived_sha256"])
                )
                recipe = campaign_case(spec, public)
                job = recipe.native()
                spec.check_alignment(job.alignment)
                self.assertEqual(job.seed, seed)
                self.assertEqual(spec.msa_rows, rows)
                self.assertEqual(job.alignment.count(">") + 1, rows)
                self.assertEqual("--max-msa=1" in spec.native_flags(), rows == 1)
                slots = job.af3().get("nucleo", {}).get("templates", [])
                self.assertEqual([s["text"].count("ATOM  ") for s in slots], coverage)

    def test_map_and_checkpoint_swaps(self) -> None:
        case = SELECTIONS[CORE.key]
        for changed in (
            replace(case, template=EXT),
            replace(case, member="PDB-1"),
            replace(case, seed=202),
            replace(case, group="base"),
        ):
            with self.assertRaises(ValueError):
                changed.verify_record(REPO / "casp17")
        ref = receipts.score_fixture(case)
        for key in ("template_sha256", "checkpoint_sha256"):
            with self.assertRaises(ValueError):
                smoke(case, ref | {key: "wrong"}, ref)
        with self.assertRaises(ValueError):
            native_jobs([], case, "")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write(root / "pdb1.json", {})
            with self.assertRaisesRegex(ValueError, "PDB-2"):
                receipts.check_weights(root, case)
            write(root / "pdb2.json", {})
            with self.assertRaisesRegex(ValueError, "PDB-2"):
                receipts.check_weights(root, case)

    def test_shared_pool_selections(self) -> None:
        records = REPO / "casp17"
        core = SELECTIONS[CORE.key]
        pick = shared_pool.base_pick(core, records)
        self.assertEqual((pick.name, pick.rank), ("R2452TS488_1", 0))
        self.assertEqual((core.name, core.rank), ("R2452TS859_3", 9))
        self.assertEqual(campaign_case(pick, records), campaign_case(core, records))
        self.assertEqual(
            shared_pool.duplicate(REPO),
            dict(base="R2454TS488_1", server="R2454TS859_5", identical_atoms=482),
        )
        for case in (OFF, SELECTIONS[EXT.key], SELECTIONS["R2452Base"]):
            with self.assertRaisesRegex(ValueError, "shared base"):
                shared_pool.base_pick(case, records)

    def test_relax_input_deltas(self) -> None:
        _, submissions = load_panel(REPO, ("R2454",))
        source = submissions["R2454"]["server"][0]
        case = replace(OFF, atoms=OFF.atoms - 1)
        with tempfile.TemporaryDirectory() as folder:
            a, b = (Path(folder) / name for name in ("a.pdb", "b.pdb"))
            lines = [
                line
                for line in source.read_text().splitlines(True)
                if line.startswith("ATOM")
            ]
            a.write_text("".join(lines))
            line = lines[0]
            lines[0] = line[:30] + f"{float(line[30:38]) + 0.001:8.3f}" + line[38:]
            b.write_text("".join(lines))
            self.assertEqual(
                relax_inputs(case, a, b),
                dict(atoms=482, changed_atoms=1, max_coordinate_delta=0.001),
            )
            with self.assertRaises(ValueError):
                relax_inputs(OFF, a, b)

    def test_release_scorer(self) -> None:
        self.assertEqual(receipts.check_scorer(REPO), receipts.SCORER)
        with (
            patch.object(receipts, "sha", return_value="changed"),
            self.assertRaises(ValueError),
        ):
            receipts.check_scorer(REPO)

    def test_provenance_and_input(self) -> None:
        for case in (OFF, ON):
            public = REPO / "casp17"
            case.verify_record(public)
            case.input(public)
            jobs, submitted = load_panel(REPO, (case.target,))
            reference = receipts.score_fixture(case)
            file = submitted[case.target]["server"][case.model - 1]
            self.assertEqual(
                (file.name, sha(file)), (case.name, reference["archived_sha256"])
            )
            msa = case.msa(public)
            content = msa.read_text() if msa else ""
            (job,) = native_jobs(jobs, case, content)
            self.assertEqual(job.seed, case.seed)
            self.assertEqual(job.af3()["sequences"][0]["rna"]["unpairedMsa"], content)
            with self.assertRaises(ValueError):
                native_jobs(jobs, case, content + "\n")
            with self.assertRaises(ValueError):
                replace(case, rank=case.rank - 1).verify_record(public)

    def test_settings(self) -> None:
        self.assertIn("--max-msa=1", OFF.native_flags())
        self.assertNotIn("--max-msa=1", ON.native_flags())
        for case in (OFF, ON):
            self.assertIn("--recycles=3", case.native_flags())
            valid = dict(flags=case.native_flags(), sampler_confirmations=1, guard=None)
            receipts.check_native(case, valid)
            edits: list[Row] = [
                dict(flags=["--defaults"]),
                dict(sampler_confirmations=0),
                dict(guard=dict(min_free_mib=1023, maps_checked=5)),
            ]
            for edit in edits:
                with self.assertRaises(ValueError):
                    receipts.check_native(case, valid | edit)

    def test_rank_is_not_draw(self) -> None:
        for case, index in [(OFF, 7), (ON, 0)]:
            rows = receipts.score_fixture(case)["rows"]
            preds = [
                Prediction(HERE, r["rank"], r["draw"], r["confidence"]) for r in rows
            ]
            receipts.validate_predictions(case, preds)
            self.assertEqual(check.select(case, preds[::-1]).draw, index)
            for bad in [
                preds[1:],
                preds[:-1] + [preds[0]],
                [replace(preds[0], draw=None), *preds[1:]],
                [
                    replace(
                        preds[0],
                        confidence=preds[0].confidence | {"plddt": float("nan")},
                    ),
                    *preds[1:],
                ],
                [
                    replace(
                        preds[0],
                        confidence=preds[0].confidence | {"ranking_score": 10.0},
                    ),
                    *preds[1:],
                ],
            ]:
                with self.assertRaises(ValueError):
                    receipts.validate_predictions(case, bad)


class Comparisons(unittest.TestCase):
    def test_archive_diagnostic_keeps_the_recorded_rank(self) -> None:
        case = SELECTIONS["R2452Core"]
        fixture = receipts.score_fixture(case)
        chosen = fixture["rows"][4]
        report: Row = dict(
            draw=4, raw_to_archive=dict(tm=chosen["tm"], c1p=chosen["c1p"])
        )
        diagnostic = audit.archive_diagnostic(case, fixture, report)
        self.assertEqual(diagnostic["selected_tm"], chosen["tm"])
        self.assertEqual(diagnostic["best_rank"], 10)
        self.assertGreater(diagnostic["best_tm"], diagnostic["selected_tm"])
        for edit in (
            dict(draw=3),
            dict(draw=4 - case.samples),
            dict(raw_to_archive=report["raw_to_archive"] | dict(c1p=10.0)),
        ):
            with self.assertRaisesRegex(ValueError, "file rank"):
                audit.archive_diagnostic(case, fixture, report | edit)
        with self.assertRaisesRegex(ValueError, "archive"):
            audit.archive_diagnostic(case, fixture | dict(archived_sha256="wrong"))

    def test_reference_and_changed_scores(self) -> None:
        for case in (OFF, ON):
            ref = receipts.score_fixture(case)
            self.assertTrue(smoke(case, ref, ref)["passed"])
            for field, delta in [
                ("tm", 0.002),
                ("c1p", 0.006),
                ("plddt", 0.06),
                ("ranking_score", 0.0002),
            ]:
                example = deepcopy(ref)
                row = example["rows"][-1]
                values = row if field in row else row["confidence"]
                values[field] += delta
                self.assertFalse(smoke(case, example, ref)["passed"])
            changed = deepcopy(ref)
            first, second = changed["rows"][:2]
            first["rank"], second["rank"] = second["rank"], first["rank"]
            self.assertFalse(smoke(case, changed, ref)["checks"]["ranks"])

    def test_missing_or_invalid(self) -> None:
        ref = receipts.score_fixture(ON)
        rows = ref["rows"]
        for bad in [
            ref | dict(seed=101),
            ref | dict(msa_sha256=None),
            ref | dict(rows=rows[1:]),
            ref | dict(rows=rows[::-1]),
            ref | dict(rows=rows[:-1] + [rows[-1] | dict(tm=float("nan"))]),
        ]:
            with self.assertRaises(ValueError):
                smoke(ON, bad, ref)
        with (
            patch.object(receipts, "SMOKE", {OFF.target: "wrong"}),
            self.assertRaises(ValueError),
        ):
            receipts.score_fixture(OFF)

    def test_geometry_limits(self) -> None:
        self.assertTrue(strict_geometry(dict(tm=0.9999, c1p=0.05)))
        for tm, distance in [
            (0.99989, 0.02),
            (1.0, 0.0501),
            (float("nan"), 0.0),
            (1.0, -0.1),
            (1.1, 0),
        ]:
            self.assertFalse(strict_geometry(dict(tm=tm, c1p=distance)))


class Measurements(unittest.TestCase):
    def test_expanded_panel(self) -> None:
        data = receipts.read(MEASUREMENTS / "casp17-fleet-expanded.json")
        self.assertEqual(data["release"], RELEASE)
        self.assertEqual(data["scorer_sha256"], receipts.SCORER)
        results = data["targets"]
        self.assertEqual(set(results), set(SELECTIONS))
        for key, case in SELECTIONS.items():
            with self.subTest(key=key):
                row = results[key]
                fixture = receipts.score_fixture(case)
                self.assertEqual(row["submission"], case.name)
                self.assertEqual(row["checkpoint_sha256"], case.checkpoint_sha)
                self.assertEqual(row["flags"], case.native_flags())
                self.assertEqual(row["msa_rows"], case.msa_rows)
                self.assertEqual(row["file_rank"], case.rank)
                self.assertEqual(fixture["rows"][row["draw"]]["rank"], case.rank)
                self.assertEqual(
                    row["original_raw_ranks"], audit.archive_diagnostic(case, fixture)
                )
                self.assertTrue(row["smoke"]["passed"])
                if case.template:
                    features = row["features"]
                    self.assertTrue(features["passed"])
                    self.assertEqual(features["wrong_bins"], 0)
                    self.assertEqual(
                        features["covered_tokens"],
                        [case.template.points] * case.template.slots,
                    )
                else:
                    self.assertIsNone(row["features"])
                alternate = row["native_to_repeat"]
                for raw in (row["raw"], row["repeat_raw"], alternate["raw"]):
                    self.assertTrue(raw["passed"])
                    self.assertEqual(raw["pairs"], case.samples)
                    self.assertEqual(raw["matched_ranks"], case.samples)
                for final in (
                    row["relaxed"],
                    row["repeat_relaxed"],
                    alternate["relaxed"],
                ):
                    self.assertIs(final["passed"], strict_geometry(final))
                self.assertIs(
                    row["archive_match"], strict_geometry(row["native_to_archive"])
                )
                bf16 = row["original_bf16"]
                self.assertIs(bf16["archive_match"], strict_geometry(bf16["final"]))
                self.assertEqual(bf16["draw"] != row["draw"], key == "R2452Core")

    def test_fixed_draw_is_diagnostic_only(self) -> None:
        data = receipts.read(MEASUREMENTS / "casp17-fleet-expanded.json")
        row = data["targets"]["R2452Core"]
        result = receipts.read(MEASUREMENTS / "casp17-fleet-fixed-draw.json")
        for label in ("original", "native"):
            fixed = result[label]
            self.assertEqual(fixed["draw"], row["original_bf16"]["draw"])
            self.assertEqual(fixed["rank"], row[f"{label}_raw_ranks"]["best_rank"])
            self.assertNotEqual(fixed["rank"], row["file_rank"])
            self.assertEqual(fixed["raw"]["tm"], row[f"{label}_raw_ranks"]["best_tm"])
            self.assertFalse(strict_geometry(fixed["final"]))

    def test_shared_pool_measurements(self) -> None:
        panel = receipts.read(MEASUREMENTS / "casp17-fleet-expanded.json")
        data = receipts.read(MEASUREMENTS / "casp17-fleet-shared.json")
        for key in ("release", "scorer_sha256", "binary_sha256", "usalign"):
            self.assertEqual(data[key], panel[key])
        self.assertEqual(data["duplicate"], shared_pool.duplicate(REPO))
        case = SELECTIONS[data["pool"]]
        base = shared_pool.base_pick(case, REPO / "casp17")
        _, files = load_panel(REPO, (case.target,))
        self.assertEqual(data["archived_sha256"], sha(files[case.target]["base"][0]))
        self.assertEqual(data["submission"], base.name)
        self.assertEqual(data["file_rank"], base.rank)
        self.assertEqual(len(set(data["captures"].values())), 3)
        fixture = receipts.score_fixture(case)
        for label in ("native", "original", "repeat", "bf16"):
            row = data["measured"][label]
            self.assertEqual(row["rank"], base.rank)
            self.assertIs(data["archive_match"][label], strict_geometry(row["final"]))
            if label != "bf16":
                self.assertEqual(fixture["rows"][row["draw"]]["rank"], base.rank)
        for label in ("native", "original"):
            fixed = data["fixed_base_draw"][label]
            self.assertEqual(fixed["draw"], data["measured"]["bf16"]["draw"])
            self.assertNotEqual(fixed["rank"], base.rank)
            self.assertEqual(fixture["rows"][fixed["draw"]]["rank"], fixed["rank"])


class Integrity(unittest.TestCase):
    def test_mutated_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "log"
            log.write_text("nucleo1: release RNA conformers, first seed 101\n")
            process: Row = dict(
                flags=OFF.native_flags(),
                sampler_confirmations=1,
                guard=None,
                log_sha256=sha(log),
                compressed_weights_sha256="abc",
            )
            receipts.record(OFF, root, process, "abc")
            with self.assertRaisesRegex(ValueError, "profile"):
                receipts.replay(ON, root, [])
            (root / "extra").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                receipts.replay(OFF, root, [])

    def test_wrong_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "distilled2.json", dict(templates=True))
            (root / "nucleo1.bin.zst").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "receipt"):
                receipts.check_weights(root, OFF)

    def invalid(self, *args: str) -> None:
        with (
            patch.object(sys, "argv", ["check.py", "--out", "dest", *args]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            check.options()
        self.assertEqual(ctx.exception.code, 2)

    def test_no_implicit_downgrade(self) -> None:
        self.invalid("--replay", "a")
        self.invalid("--gate", "archive", "--replay", "a")
        self.invalid("--gate", "relaxed", "--replay", "a", "--oracle", "b")
        self.invalid("--gate", "smoke", "--original", "a")
        self.invalid("--gate", "capture", "--replay", "a")
        self.invalid("--gate", "smoke", "--binary", "a")
        self.invalid("--original", "a", "--oracle", "b", "--precision", "bf16")
        self.invalid("--original", "a", "--oracle", "a")

    def test_copy_is_not_a_repeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / key for key in ("a", "b")]
            for root in roots:
                folder = root / str(OFF.seed)
                folder.mkdir(parents=True)
                write(folder / "result.json", dict(status="passed"))
            self.invalid("--original", str(roots[0]), "--oracle", str(roots[1]))


if __name__ == "__main__":
    unittest.main()
