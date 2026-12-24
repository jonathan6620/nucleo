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
import receipts  # noqa: E402
from campaigns import CAMPAIGNS  # noqa: E402
from candidate import Prediction, native_jobs  # noqa: E402
from metrics import smoke, strict_geometry  # noqa: E402
from panel import Row, load_panel, sha, write  # noqa: E402

REPO = HERE.parents[4]
OFF = CAMPAIGNS["R2454"]
ON = CAMPAIGNS["R2452"]


class Recipes(unittest.TestCase):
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
                receipts.replay(ON, root, [], "")
            (root / "extra").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                receipts.replay(OFF, root, [], "")

    def test_wrong_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "distilled2.json", dict(templates=True))
            (root / "nucleo1.bin.zst").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "receipt"):
                receipts.check_weights(root)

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
