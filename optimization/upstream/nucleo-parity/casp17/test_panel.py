"""Unit tests with no CUDA, PyTorch, site packages or predictions."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidate import read_native, same_selection  # noqa: E402
from panel import N, SEED, load_panel, match_bundle  # noqa: E402


class PanelTest(unittest.TestCase):
    def test_manifest(self) -> None:
        repo = next(
            p for p in HERE.parents if (p / "casp17/R2454/SHA256SUMS").is_file()
        )
        jobs, refs = load_panel(repo)
        self.assertEqual([r["name"] for r in jobs], ["R2454", "R2452"])
        self.assertEqual(sum(len(a) for t in refs.values() for a in t.values()), 25)
        self.assertNotIn("expert", refs["R2452"])

    def test_matching(self) -> None:
        matrix = [
            [dict(tm=float(i == j), c1p=float(i != j)) for i in range(N)]
            for j in range(N)
        ]
        identical = match_bundle(matrix)
        self.assertTrue(identical["rank_equivalent"])
        shifted = match_bundle(matrix[1:] + matrix[:1])
        self.assertFalse(shifted["rank_equivalent"])
        self.assertEqual(shifted["candidate_rank_for_submission"], [4, 0, 1, 2, 3])
        self.assertEqual(shifted["one_to_one_tm"], 1)
        self.assertEqual(shifted["rank_matched_tm"], 0)
        collapsed = match_bundle([matrix[0]] * N)
        self.assertEqual(collapsed["one_to_one_tm"], 1 / N)
        with self.assertRaises(ValueError):
            match_bundle(matrix[:-1])

    def test_mmCIF_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "fold.cif"
            source = Path(d) / "fold_sample2.cif"
            for p in (dest, source):
                p.write_text(f"data_{p.stem}\n#\n_entry.id '{p.stem}'\nATOM  1\n")
            self.assertTrue(same_selection(dest, source))
            source.write_text(source.read_text().replace("ATOM  1", "ATOM  2"))
            self.assertFalse(same_selection(dest, source))

    def test_wrong_seed_and_wrong_selection(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "_native" / "test" / str(SEED)
            base.mkdir(parents=True)
            for i in range(N):
                (base / f"fold_sample{i}.cif").write_text(str(i))
                (base / f"fold_sample{i}_summary_confidences.json").write_text(
                    json.dumps({"mean_plddt": 68.1})
                )
            path = base / "fold_ranking_scores.csv"

            def write_scores(seed: int) -> None:
                with path.open("w") as f:
                    writer = csv.writer(f)
                    writer.writerow(["seed", "sample", "ranking_score"])
                    writer.writerows((seed, i, 0.1 + i / 1000) for i in range(N))

            (base / "fold.cif").write_text("4")
            write_scores(SEED)
            records = read_native(Path(d), "test")
            self.assertEqual([r.draw for r in records], [4, 3, 2, 1, 0])
            write_scores(404)
            with self.assertRaisesRegex(ValueError, "seed"):
                read_native(Path(d), "test")
            write_scores(SEED)
            (base / "fold.cif").write_text("0")
            with self.assertRaisesRegex(ValueError, "Selected"):
                read_native(Path(d), "test")


if __name__ == "__main__":
    unittest.main()
