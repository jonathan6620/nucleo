"""Offline checks for the compact native RNA benchmark."""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel
import summary


class PanelTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.work = self.root / "run"
        self.msa = self.root / "query.a3m"
        self.msa.write_bytes(b">query\nACG\n")
        template = self.root / "frames.csv.gz"
        template.write_bytes(
            gzip.compress(
                b"ID,resname,x_1,y_1,z_1\nA_1,A,0,0,0\nA_2,C,,,\nA_3,G,5,0,0\n"
            )
        )

        def file(path: Path) -> dict[str, str]:
            return {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }

        spec = {
            "length": 3,
            "msa": file(self.msa),
            "template": file(template),
            "slots": [1],
            "positions": [2],
        }
        rows = [
            {"resname": base, "x_1": x, "y_1": "0", "z_1": "0"}
            for base, x in zip("ACG", ("0", "", "5"), strict=True)
        ]
        block = {"templates": [{"chain": "A", "text": panel.frame(rows, 1, 2)}]}
        spec["block_sha256"] = hashlib.sha256(json.dumps(block).encode()).hexdigest()
        mock = patch.dict(panel.PANEL, {"example": spec})
        mock.start()
        self.addCleanup(mock.stop)

    def fake_run(self) -> None:
        panel.prepare(self.root, self.work, ["example"], "matched")
        for seed in panel.SEEDS:
            folder = self.work / f"example_{seed}"
            ranks = ["seed,sample,ranking_score"]
            for i in range(5):
                ranks.append(f"{seed},{i},{i / 10}")
                # The default winner and the pooled winner deliberately differ.
                model = f"one\ntwo\nthree\noutput {seed} {i}\n"
                (folder / f"fold_sample{i}.cif").write_text(model)
                (folder / f"fold_sample{i}_summary_confidences.json").write_text(
                    '{"mean_plddt": 60}'
                )
                if i == 4:
                    (folder / "fold.cif").write_text(model)
            (folder / "fold_ranking_scores.csv").write_text("\n".join(ranks) + "\n")

    def test_slot_gaps_and_no_reference(self) -> None:
        job = panel.input_job(self.root, "example", True)
        text = job["nucleo"]["templates"][0]["text"]
        self.assertIn("ATOM  1 ", text)
        self.assertNotIn("ATOM  2 ", text)
        self.assertIn("ATOM  3 ", text)
        self.assertNotIn("nucleo", panel.input_job(self.root, "example", False))

    def test_reject_changed_files_and_existing_destinations(self) -> None:
        panel.prepare(self.root, self.work, ["example"], "msa")
        with self.assertRaises(FileExistsError):
            panel.prepare(self.root, self.work, ["example"], "matched")
        self.msa.write_text(">query\nGGG\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            panel.input_job(self.root, "example", True)

    def test_selects_by_confidence_then_seed_and_index(self) -> None:
        self.fake_run()
        rows = panel.select(self.work)["choices"]["example"]
        self.assertEqual(
            [(r["seed"], r["index"]) for r in rows["top"]], [(101, i) for i in range(5)]
        )
        self.assertEqual(
            [(r["seed"], r["index"]) for r in rows["defaults"]],
            [(s, 4) for s in panel.SEEDS],
        )
        src = self.work / "example_101/fold_sample3_summary_confidences.json"
        src.write_text('{"mean_plddt": 61}')
        self.assertEqual(
            panel.select(self.work)["choices"]["example"]["top"][0]["index"], 3
        )
        src.write_text('{"mean_plddt": NaN}')
        with self.assertRaisesRegex(ValueError, "invalid output"):
            panel.select(self.work)

    def test_refuses_wrong_arm_or_seed(self) -> None:
        self.fake_run()
        path = self.work / "panel-run.json"
        run = json.loads(path.read_bytes())
        run["mode"] = "msa"
        path.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "unexpected template"):
            panel.select(self.work)
        run["mode"] = "matched"
        path.write_text(json.dumps(run))
        ranks = self.work / "example_101/fold_ranking_scores.csv"
        ranks.write_text(ranks.read_text().replace("101,1", "109,1"))
        with self.assertRaisesRegex(ValueError, "expected five"):
            panel.select(self.work)

    def test_public_records_cover_all_targets(self) -> None:
        original = summary.read(HERE / "baseline.csv")
        current = summary.read(HERE / "faster.csv", faster=True)
        self.assertEqual(set(summary.TARGETS), set(panel.PANEL) - {"example"})
        for n in summary.TARGETS:
            self.assertEqual(len(panel.PANEL[n]["slots"]), summary.SLOTS.get(n, 0))
            self.assertEqual(current[n, "faster_msa"], original[n, "native_msa"])


if __name__ == "__main__":
    unittest.main()
