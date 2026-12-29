"""Offline checks for the complete public subset and partner handling."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet
import fleet_summary as fs
import merge_ccd
import paper_fleet as pf
import paper_summary as summary
import prepair
import score_fleet


class PublicDataset(unittest.TestCase):
    def test_reference_set_and_released_inputs(self) -> None:
        parts = summary.references()
        self.assertEqual(len(parts["external"]), 27)
        self.assertEqual(parts["internal"], set(fleet.SERVER))
        self.assertTrue(parts["external"].isdisjoint(parts["internal"]))
        self.assertTrue(summary.PANEL.isdisjoint(fleet.CASP17))
        self.assertEqual(summary.PANEL, fleet.with_reference())
        self.assertEqual(len(summary.EXTRA), 16)
        source = fs.ROOT / "release_data/eval_inputs.SHA256SUMS"
        registered = {
            k.removeprefix("./"): h
            for h, k in (
                row.split()
                for row in source.read_text().splitlines()
                if row.strip() and not row.startswith("#")
            )
        }
        used: set[str] = set()
        for n in summary.EXTRA:
            records = fleet.sources(n)
            self.assertEqual(fleet.chains(n), len(pf.CASES[n]["rna"]))
            self.assertEqual(fleet.length(n), sum(pf.CASES[n]["rna"]))
            self.assertEqual(len(fleet.coverage(n)), 4)
            for rec in records.values():
                p = rec["path"]
                self.assertEqual(registered[p], rec["sha256"])
                self.assertNotIn(p, used)
                used.add(p)
        self.assertEqual(len(used), 72)
        self.assertEqual(len(pf.SOURCE.read_text().splitlines()), len(used))
        self.assertEqual(fleet.coverage("9NBH"), (160, 160, 160, 160))
        self.assertEqual(fleet.length("9NBH"), 640)
        self.assertEqual(fleet.length("9NA1"), 198)

    def test_dna_counts_before_alignment_and_rna_correspondence(self) -> None:
        class Metric(float):
            is_ok = True

        self.assertEqual(
            set(fleet.DNA_CASES),
            {n for n, c in pf.CASES.items() if "dnaSequence" in c["components"]},
        )
        for n, total, copies, chain, observed in (
            ("23VW", 137, 3, "D", 52),
            ("9LIQ", 194, 2, "A", 190),
            ("9JFO", 279, 3, "A", 131),
            ("9K2Z", 421, 3, "A", 313),
        ):
            r = SimpleNamespace(
                tm_seqid=Metric(1),
                n_ref_chains=1,
                n_ref_res=observed,
                chain_map=[("A", chain)],
                coverage=1,
                identity=1,
                **{k: Metric(0.6) for k in score_fleet.KEYS},
            )
            for m in fleet.MEMBERS:
                r.n_model_chains = 1 if m in fleet.RNA_ONLY else copies
                r.n_model_res = fleet.length(n) if m in fleet.RNA_ONLY else total
                self.assertTrue(fleet.scored_layout(r, n, m))
                self.assertEqual(score_fleet.scores(r, n, m)["tm"], 0.6)
                for key, bad in (
                    ("n_model_chains", r.n_model_chains + 1),
                    ("n_model_res", r.n_model_res - 1),
                    ("n_ref_chains", 2),
                    ("n_ref_res", observed - 1),
                    ("chain_map", [("C", chain)]),
                    ("chain_map", [("A", "X")]),
                ):
                    with (
                        patch.object(r, key, bad),
                        self.assertRaisesRegex(ValueError, "alignment"),
                    ):
                        score_fleet.scores(r, n, m)
                self.assertFalse(fleet.scored_layout(r, n, None))
                self.assertFalse(fleet.scored_layout(r, n, "unknown"))

    def test_published_models_stay_separate(self) -> None:
        a = fs.published(targets=summary.PANEL)
        b = fs.published(targets=summary.PANEL, model="nucleo_post_casp")
        self.assertEqual(set(a), summary.PANEL)
        self.assertEqual(set(b), set(a))
        self.assertNotEqual(a, b)
        self.assertEqual(len(fs.published()), 15)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            fs.published(targets=summary.PANEL | {"R2350"})

    def test_checked_sources(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hashes"
            n = "9NLN"
            rows = [r for r in pf.SOURCE.read_text().splitlines() if "/9nln/" in r]
            valid = "\n".join(rows) + "\n"
            with patch.object(pf, "SOURCE", p):
                for invalid in (
                    valid + valid,
                    valid.replace("input.json", "../input.json"),
                    valid.replace("A.templates.csv", "A.wrong"),
                ):
                    p.write_text(invalid)
                    with self.assertRaises(ValueError):
                        pf.sources(n)
        with self.assertRaises(ValueError):
            pf.sources("MOL13")

    def test_multi_case_controls_are_not_extra_targets(self) -> None:
        self.assertEqual(
            summary.CONTROLS, {"9NA1": "shared", "9NBH": "shared", "9NLN": "ordered"}
        )
        self.assertNotIn(fleet.DIMER, summary.EXTRA)
        self.assertTrue(set(summary.CONTROLS) <= summary.EXTRA)
        # The dimer joins the first 15 and 16 new targets only once.
        self.assertEqual(len(summary.PANEL), len(summary.EXTRA) + 15 + 1)

    def test_paired_flag_scope(self) -> None:
        for runner, names in (
            ("release", ["9NLN"]),
            ("native", ["9NLN", "9RVP"]),
            ("native", ["9RVP"]),
        ):
            cli = argparse.ArgumentParser()
            cli.add_argument("--runner")
            cli.add_argument("targets", nargs="*")
            argv = ["fleet.py", "--runner", runner, "--paired-control", *names]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                fleet.parse_options(cli)
        with self.assertRaisesRegex(ValueError, "9NLN"):
            prepair.prepair({"name": "9RVP", "sequences": []})


def example(
    copies: int, proteins: int
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    seqs: list[dict[str, Any]] = [{"rnaSequence": {"sequence": "AG", "count": copies}}]
    files = {}
    cols = ["ID", "resname"] + [f"{axis}_{i}" for i in range(1, 5) for axis in "xyz"]
    rows = [",".join(cols)]
    for i, base in enumerate("AG", 1):
        rows.append(",".join([f"q_{i}", base] + [str(i + k) for k in range(12)]))
    for label in "ABCD"[:copies]:
        files[label + ".msa"] = ">query\nAG\n"
        files[label + ".templates.csv"] = "\n".join(rows) + "\n"
    for i in range(proteins):
        protein: dict[str, Any] = {"sequence": "MA", "count": 1}
        for tag in ("pairedMsa", "unpairedMsa"):
            path = f"protein_MSA/{i}/{tag}.a3m"
            files[path] = ">query\nMA\n"
            protein[tag + "Path"] = path
        seqs.append({"proteinChain": protein})
    seqs += [
        {"dnaSequence": {"sequence": "AT", "count": 1}},
        {"ligand": {"ligand": "CCD_MG", "count": 1}},
    ]
    spec = {
        "rna": [2] * copies,
        "components": ["proteinChain"] * proteins + ["dnaSequence", "CCD_MG"],
    }
    return {"name": "EXAMPLE", "sequences": seqs}, files, spec


class JobTests(unittest.TestCase):
    def test_partner_policy_by_checkpoint(self) -> None:
        for proteins in (1, 2):
            src, files, spec = example(2, proteins)
            with (
                patch.dict(pf.CASES, {"EXAMPLE": spec}),
                patch.object(pf, "load", return_value=(src, files)),
            ):
                for m in fleet.MEMBERS:
                    job = fleet.job(Path("."), "EXAMPLE", m)
                    seqs = job["sequences"]
                    self.assertEqual([next(iter(x)) for x in seqs[:2]], ["rna", "rna"])
                    self.assertEqual(
                        len(seqs), 2 if m in fleet.RNA_ONLY else 4 + proteins
                    )
                    if m not in fleet.RNA_ONLY:
                        self.assertEqual(seqs[-2]["dna"]["sequence"], "AT")
                        self.assertEqual(seqs[-1]["ligand"]["ccdCodes"], ["MG"])
                        for chain in seqs[2:-2]:
                            self.assertIn("unpairedMsa", chain["protein"])
                            self.assertEqual(
                                "pairedMsa" in chain["protein"], proteins == 2
                            )
                    self.assertEqual("nucleo" in job, m != "PDB-1")
                    if "nucleo" in job:
                        slots = job["nucleo"]["templates"]
                        self.assertEqual([s["queryChain"] for s in slots], [0, 1, 0, 1])

    def test_four_copy_slots(self) -> None:
        src, files, spec = example(4, 0)
        with (
            patch.dict(pf.CASES, {"EXAMPLE": spec}),
            patch.object(pf, "load", return_value=(src, files)),
        ):
            job = fleet.job(Path("."), "EXAMPLE", "Distilled-1")
            self.assertEqual(
                [s["queryChain"] for s in job["nucleo"]["templates"]], list(range(4))
            )
            self.assertEqual([r["rna"]["id"] for r in job["sequences"]], list("ABCD"))

    def test_alignment_and_register_are_checked(self) -> None:
        for key, bad in (
            ("A.msa", ">query\nCA\n"),
            ("B.msa", ">alias\nAG\n"),
            ("A.templates.csv", "ID,resname\nq_2,A\nq_1,G\n"),
            ("protein_MSA/0/pairedMsa.a3m", ">query\nMP\n"),
        ):
            src, files, spec = example(2, 1)
            files[key] = bad
            with (
                patch.dict(pf.CASES, {"EXAMPLE": spec}),
                patch.object(pf, "load", return_value=(src, files)),
                self.assertRaises(ValueError),
            ):
                fleet.job(Path("."), "EXAMPLE", "Distilled-3")

    def test_dictionary_inputs_and_existing_output_are_protected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base, sup, out = [Path(d) / k for k in ("base", "sup", "joined")]
            base.write_bytes(b"data_A\n#\n")
            sup.write_bytes(b"data_ignore\n#\ndata_I7U\n#\n")
            with self.assertRaisesRegex(ValueError, "supplement"):
                merge_ccd.merge(base, sup, out)
            self.assertFalse(out.exists())
            with patch.object(
                merge_ccd, "SUPPLEMENT", hashlib.sha256(sup.read_bytes()).hexdigest()
            ):
                with self.assertRaisesRegex(ValueError, "base"):
                    merge_ccd.merge(base, sup, out)
                with patch.object(
                    merge_ccd, "BASE", hashlib.sha256(base.read_bytes()).hexdigest()
                ):
                    merge_ccd.merge(base, sup, out)
                    self.assertEqual(
                        out.read_bytes(), base.read_bytes() + b"\ndata_I7U\n#\n"
                    )
                    with self.assertRaises(FileExistsError):
                        merge_ccd.merge(base, sup, out)


if __name__ == "__main__":
    unittest.main()
