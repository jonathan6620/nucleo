"""Offline checks for the CASP17 inputs, score boundary and paired comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import batch_release
import casp_server as cs
import finalize_casp
import fleet
import fleet_summary as fs
import panel
import score_fleet


class PublicCases(unittest.TestCase):
    def test_public_references(self) -> None:
        path = ROOT / "evals/structure_internal/targets.tsv"
        with path.open() as stream:
            refs = {
                row["target"].upper(): row
                for row in csv.DictReader(stream, delimiter="\t")
                if row["reference"]
            }
        self.assertEqual(set(fleet.SERVER), set(refs))
        self.assertEqual(set(cs.CASES), set(refs))
        self.assertEqual(len({v["casp"] for v in cs.CASES.values()}), 5)
        for n, entry in cs.CASES.items():
            self.assertEqual(fleet.chains(n), entry["copies"])
            self.assertEqual(fleet.length(n), entry["bases"] * entry["copies"])
            self.assertLessEqual(entry["resolved"], entry["deposit"])
            self.assertLessEqual(entry["deposit"], entry["bases"])
            spec = fleet.reference(n)
            self.assertEqual(
                spec,
                {"path": refs[n]["reference"], "sha256": refs[n]["reference_sha256"]},
            )
            self.assertTrue(panel.checked(ROOT, spec))
        release = (
            (ROOT / "release_data/eval_inputs.SHA256SUMS").read_text().splitlines()
        )
        sums = {
            p.removeprefix("./"): h
            for h, p in (
                line.split()
                for line in release
                if line.strip() and not line.startswith("#")
            )
        }
        inputs = fleet.sources(fleet.DIMER)
        self.assertEqual(len(inputs), 5)
        for v in inputs.values():
            self.assertEqual(v["sha256"], sums[v["path"]])

    def test_archives_have_only_inputs(self) -> None:
        self.assertEqual(len(fleet.CASP_SOURCE.read_text().splitlines()), 21)
        for n in fleet.CASP17:
            self.assertNotIn(n, fleet.with_reference())
            with self.assertRaisesRegex(ValueError, "no experimental"):
                fleet.reference(n)
            self.assertEqual(
                set(fleet.sources(n)), {"msa", "input.json", "A.templates.csv"}
            )
            self.assertNotIn("nucleo", fleet.job(ROOT, n, "PDB-1"))
            slots = fleet.job(ROOT, n, "Distilled-3")["nucleo"]["templates"]
            coverage = []
            for slot in slots:
                rows = [
                    line.split()
                    for line in slot["text"].splitlines()
                    if line.startswith("ATOM ")
                ]
                positions = [int(r[1]) for r in rows]
                self.assertEqual(positions, sorted(set(positions)))
                self.assertEqual([int(r[8]) for r in rows], positions)
                coverage.append(len(rows))
                if n == "R2429":
                    self.assertEqual((positions[0], positions[-1]), (22, 322))
            self.assertEqual(tuple(coverage), fleet.coverage(n))

    def test_untrusted_archived_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "manifest"
            text = fleet.CASP_SOURCE.read_text()
            with patch.object(fleet, "CASP_SOURCE", p):
                for invalid in [
                    text + text,
                    text.replace("R2350/inputs/", "R2350/inputs/../"),
                    text.replace("R2350/inputs/", "R2350/models/"),
                ]:
                    p.write_text(invalid)
                    with self.assertRaises(ValueError):
                        fleet.sources("R2350")

    def test_dimer_two_copies_and_interleaved_slots(self) -> None:
        name = fleet.DIMER
        rna = {"rnaSequence": {"count": 2, "sequence": "A" * 105}}
        msa = ">query\n" + "A" * 105 + "\n"
        tpl = "ID,resname,x_1,y_1,z_1,x_2,y_2,z_2\n" + "".join(
            f"A_{i},A,1,2,3,4,5,6\n" for i in range(1, 106)
        )
        content = {
            "input.json": json.dumps([{"name": name, "sequences": [rna]}]),
            "msa": msa,
            "B.a3m": msa,
            "A.templates.csv": tpl,
            "B.templates.csv": tpl,
        }
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            specs = {}
            for k, v in content.items():
                (tmp / k).write_text(v)
                specs[k] = {"path": k, "sha256": hashlib.sha256(v.encode()).hexdigest()}
            with patch.object(fleet, "sources", return_value=specs):
                job = fleet.job(tmp, name, "PDB-2")
                self.assertEqual([s["rna"]["id"] for s in job["sequences"]], ["A", "B"])
                slots = job["nucleo"]["templates"]
                self.assertEqual([s["queryChain"] for s in slots], [0, 1, 0, 1])
                self.assertEqual(slots[0]["text"], slots[1]["text"])
                self.assertEqual(slots[2]["text"], slots[3]["text"])
                self.assertNotEqual(slots[0]["text"], slots[2]["text"])
                api = SimpleNamespace(
                    extract_target_name=lambda jobs: jobs[0]["name"],
                    build_variant_json=lambda jobs, m, msa, templates: [
                        {"msa": msa, "slots": templates}
                    ],
                )
                row = batch_release.variant(api, "PDB-2", tmp, name)
                self.assertEqual(
                    row["slots"],
                    {letter: tmp / f"{letter}.templates.csv" for letter in "AB"},
                )
                self.assertEqual(row["msa"], {"A": tmp / "msa"})
                (tmp / "B.a3m").write_text(msa + "\n")
                specs["B.a3m"]["sha256"] = finalize_casp.digest(tmp / "B.a3m")
                with self.assertRaisesRegex(ValueError, "identical"):
                    fleet.job(tmp, name, "PDB-2")

    def test_dimer_requires_both_chains(self) -> None:
        class Metric(float):
            is_ok = True

        record = SimpleNamespace(
            tm_seqid=Metric(1),
            n_model_res=210,
            n_model_chains=2,
            n_ref_chains=2,
            coverage=1,
            identity=1,
            **{k: Metric(0.6) for k in score_fleet.KEYS},
        )
        self.assertEqual(score_fleet.scores(record, fleet.DIMER)["tm"], 0.6)
        for key, bad in [
            ("n_model_res", 105),
            ("n_model_chains", 1),
            ("n_ref_chains", 1),
        ]:
            with (
                patch.object(record, key, bad),
                self.assertRaisesRegex(ValueError, "alignment"),
            ):
                score_fleet.scores(record, fleet.DIMER)

    def test_refuse_to_replace_selection(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            stored = d / "selected.json"
            stored.write_text("{}")
            with (
                patch.object(fleet, "select", return_value={"top": []}),
                self.assertRaisesRegex(ValueError, "selection changed"),
            ):
                finalize_casp.freeze(d, d, d, d / "out", "R2454", "native", 1)
            self.assertFalse((d / "out").exists())
            with self.assertRaisesRegex(ValueError, "archived"):
                finalize_casp.freeze(d, d, d, d / "out", "MOL13", "native", 1)

    def test_wrong_seed_group(self) -> None:
        raw = [
            {"member": m, "seed": s, "index": i, "plddt": 50.0}
            for s in fleet.seed_group(201)
            for m in fleet.MEMBERS
            for i in range(5)
        ]
        self.assertEqual(len(fleet.ship(raw, first_seed=201)), 5)
        with self.assertRaisesRegex(ValueError, "75 distinct"):
            fleet.ship(raw, first_seed=301)
        with self.assertRaises(ValueError):
            fleet.seed_group(0)

    def test_complete_design(self) -> None:
        rows = []
        for seed, n, arm in cs.combinations():
            value = 0.99 if arm == "shared" else (seed - 1) / 1000
            doc = {
                "first_seed": seed,
                "casp": cs.CASES[n]["casp"],
                "pdb": cs.CASES[n]["pdb"],
                "target": n,
                "runner": arm,
                "length": fleet.length(n),
                "top1_member": fleet.MEMBERS[0],
                "fallbacks": 0,
                "tied_members": 0,
                **{k: value for k in cs.METRICS},
            }
            rows.append(doc)
        self.assertEqual(len(rows), 33)
        self.assertAlmostEqual(
            cs.summarize(cs.validate(rows), "native", fleet.SERVER, "best5_tm"), 0.20
        )
        self.assertAlmostEqual(
            cs.summarize(cs.validate(rows), "shared", (fleet.DIMER,), "best5_tm"), 0.99
        )
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.csv"
            cs.write(p, rows)
            self.assertEqual(len(cs.validate(fs.table(p))), 33)
            with self.assertRaises(FileExistsError):
                cs.write(p, rows)
        for bad in (rows[1:], rows + [rows[1]]):
            with self.assertRaises(ValueError):
                cs.validate(bad)
        for key, invalid in [
            ("casp", "R2452"),
            ("runner", "shared"),
            ("length", 1),
            ("first_seed", 401),
            ("top1_lddt", 0.9),
            ("best5_tm", "nan"),
        ]:
            with self.assertRaises(ValueError):
                cs.validate([{**rows[0], key: invalid}, *rows[1:]])


if __name__ == "__main__":
    unittest.main()
