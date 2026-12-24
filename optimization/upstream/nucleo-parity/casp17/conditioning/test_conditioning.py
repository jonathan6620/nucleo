"""CPU tests for the pinned input translations and paired conditioning gates."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(HERE))
import check_conditioning as check  # noqa: E402
from audit_conditioning import passed, verified_files  # noqa: E402
from candidate import Prediction  # noqa: E402
from cases import CONTACTS, SEED, panel, slots  # noqa: E402
from features import compare, distances  # noqa: E402
from panel import CONFIDENCE, Row, sha, write  # noqa: E402
from verify import notation  # noqa: E402


class InputTest(unittest.TestCase):
    def test_profile_and_control_sequences(self) -> None:
        cases = panel(REPO / "casp17")
        self.assertEqual(len(cases), 13)
        self.assertEqual(len({case.identity() for case in cases.values()}), len(cases))
        for case in cases.values():
            job = case.native().af3()
            self.assertEqual(job["modelSeeds"], [SEED])
            native = job["sequences"][0]["rna"]
            reference = case.original()["sequences"][0]["rnaSequence"]
            self.assertEqual(native["sequence"], reference["sequence"])
            if case.control:
                self.assertEqual(case.seq, cases[case.control].seq)
            if case.msa:
                self.assertEqual(
                    native["unpairedMsa"],
                    Path(reference["unpairedMsaPath"]).read_text(),
                )
            else:
                self.assertEqual(native["unpairedMsa"], "")
            if case.ss:
                self.assertEqual(len(case.ss), len(case.seq))
                self.assertEqual(
                    job["nucleo"]["secondaryStructure"],
                    case.original()["conditioning"]["secondary_structure"],
                )
            if case.contacts:
                contacts = job["nucleo"]["contacts"]
                self.assertEqual(
                    [
                        (r["residue1"][1], r["residue2"][1], r["weight"])
                        for r in contacts
                    ],
                    list(CONTACTS),
                )
                self.assertEqual(
                    [r["weight"] for r in contacts],
                    [
                        r["weight"]
                        for r in case.original()["conditioning"]["contact_pairs"]
                    ],
                )

    def test_slots_preserve_source_indices_and_coordinates(self) -> None:
        cases = panel(REPO / "casp17")
        for name, expected in (("R2454T", 3), ("R2452MT", 4)):
            case = cases[name]
            records = case.native().af3()["nucleo"]["templates"]
            self.assertEqual(len(records), expected)
            for slot in records:
                lines = slot["text"].splitlines()[:-1]
                pairs = [(int(row[22:26]), row[17:20].strip()) for row in lines]
                self.assertEqual(len(pairs), 13 if expected == 3 else 46)
                self.assertTrue(
                    all(row[12:16].strip() == "C1'" and row[21] == "A" for row in lines)
                )
                self.assertTrue(all(case.seq[i - 1] == base for i, base in pairs))
                self.assertNotEqual(
                    [i for i, _ in pairs], list(range(1, len(lines) + 1))
                )
        first = (
            cases["R2452T"]
            .native()
            .af3()["nucleo"]["templates"][0]["text"]
            .splitlines()[0]
        )
        self.assertEqual(
            [float(first[i : i + 8]) for i in (30, 38, 46)], [51.08, 77.327, 20.51]
        )

    def test_reject_mapping_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            for fragment in (
                "q_2,A,1,2,3",
                "q_1,G,1,2,3",
                "q_1,A,1,,3",
                "q_1,A,1,2,3.0004",
                "q_1,A,1,2,nan",
            ):
                path.write_text("ID,resname,x_1,y_1,z_1\n" + fragment + "\n")
                with self.assertRaises(ValueError):
                    slots(path, "A")

    def test_gaps_open_bin_boundaries(self) -> None:
        xyz = np.zeros((6, 3), dtype=np.float32)
        xyz[:, 0] = [0, 3.25, 4, 4.5, 51.999, 9]
        d, b = distances(xyz, np.array([1, 1, 1, 1, 1, 0]))
        self.assertEqual(list(b[0]), [0, 0, 1, 0, 39, 0])
        self.assertTrue((d == d.T).all() and (b == b.T).all())
        self.assertFalse(d[-1].any())

    def test_signed_neither_and_unknown_are_distinct(self) -> None:
        case = panel(REPO / "casp17")["Signed"]
        m = np.zeros((8, 8), dtype=np.float32)
        v = np.zeros_like(m)
        for i, j, w in CONTACTS:
            m[i - 1, j - 1] = m[j - 1, i - 1] = 1
            v[i - 1, j - 1] = v[j - 1, i - 1] = w
        data = {"contact_map": v, "contact_map_mask": m}
        native = {"batch.contactMap": v.copy(), "batch.contactMapMask": m.copy()}
        self.assertTrue(compare(case, data, native)["passed"])
        native["batch.contactMapMask"][6, 2] = 0
        self.assertFalse(compare(case, data, native)["passed"])
        self.assertFalse(compare(case, {}, {})["passed"])

    def test_missing_or_displaced_slots(self) -> None:
        case = panel(REPO / "casp17")["R2454T"]
        xyz = np.zeros((3, 22, 3), dtype=np.float32)
        xyz[:, :, 0] = np.arange(22) * 2
        mask = np.zeros((3, 22), dtype=np.float32)
        mask[:, :13] = 1
        data = {"template_coords": xyz, "template_coords_mask": mask}
        native = {"batch.rnaTemplates": np.asarray(3)}
        for i in range(3):
            key = f"batch.rnaTemplate.{i}."
            native[key + "distance"], native[key + "bin"] = distances(xyz[i], mask[i])
        self.assertTrue(compare(case, data, native)["passed"])
        native["batch.rnaTemplate.2.bin"][3, 0] += 1
        self.assertFalse(compare(case, data, native)["passed"])
        with self.assertRaisesRegex(ValueError, "Missing slot"):
            compare(case, data, {})

    def test_missing_outputs_or_bad_combinations(self) -> None:
        for extra in (
            ["--binary", "x"],
            ["--replay", "prev"],
            ["--repeat", "a", "--reverse"],
            ["--repeat", "a", "--weights", "w"],
        ):
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "check_conditioning.py",
                        "--reference",
                        "ref",
                        "--out",
                        "new",
                        *extra,
                    ],
                ),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as failure,
            ):
                check.options()
            self.assertEqual(failure.exception.code, 2)

    def test_no_self_comparison(self) -> None:
        from argparse import Namespace

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("ref", "copy"):
                dest = root / name / str(SEED)
                dest.mkdir(parents=True)
                info: Row = {"status": "passed"}
                write(dest / "result.json", info)
            with self.assertRaisesRegex(ValueError, "independent"):
                check.candidate(
                    Namespace(reference=root / "ref", repeat=root / "copy"), {}, root
                )


class ResultsTest(unittest.TestCase):
    @staticmethod
    def draw() -> Row:
        return dict(
            tm=1.0,
            c1p=0.0005,
            all_atom_rmsd=0.0005,
            rank=0,
            original_rank=0,
            draw=0,
            abs_delta=dict.fromkeys(CONFIDENCE, 0.0),
            max_b_delta=0.01,
        )

    def test_diagnostic_cannot_change_gate(self) -> None:
        case = panel(REPO / "casp17")["R2452T"]
        sample = Prediction(Path("candidate"), 0, 0, {})
        batch = {case.name: [sample]}
        row = self.draw()
        row["tm"] = 0.9823
        with patch("verify.audit_pair", return_value={"decimal_tm": 1.0}) as audit:
            diagnostic = notation(case, {"rows": [row]}, batch, batch)
            self.assertEqual(diagnostic, [dict(draw=0, decimal_tm=1.0)])
            self.assertEqual(row["tm"], 0.9823)
            self.assertFalse(passed(row))
            row["all_atom_rmsd"] = 0.06
            self.assertFalse(notation(case, {"rows": [row]}, batch, batch))
            self.assertEqual(audit.call_count, 1)

    def test_all_draw_limits_apply(self) -> None:
        self.assertTrue(passed(self.draw()))
        for item, delta in (
            ("rank", 1),
            ("tm", 0.9998),
            ("c1p", 0.051),
            ("all_atom_rmsd", 0.051),
            ("max_b_delta", 0.051),
        ):
            self.assertFalse(passed({**self.draw(), item: delta}))
        for key in CONFIDENCE:
            row = self.draw()
            row["abs_delta"][key] = 1.0
            self.assertFalse(passed(row))

    def test_batch_mutation_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "fold_sample0.cif"
            output.write_text("first")
            files = {output.name: sha(output)}
            write(root / "receipt.json", dict(order=["Short"], files=files))
            expected: Row = dict(order=["Short"])
            self.assertEqual(verified_files(root, expected), files)
            with self.assertRaisesRegex(ValueError, "Changed native batch"):
                verified_files(root, dict(order=["Priority"]))
            output.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed native batch"):
                verified_files(root, expected)


if __name__ == "__main__":
    unittest.main()
