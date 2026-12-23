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
from candidate import read_batch, read_native, same_selection  # noqa: E402
from decimal_control import decimal_text  # noqa: E402
from panel import (  # noqa: E402
    CONFIDENCE,
    N,
    PANELS,
    SEED,
    SUMS,
    TARGETS,
    Row,
    load_panel,
    match_bundle,
    summarize_draws,
)


class PanelTest(unittest.TestCase):
    def test_exact_decimal_notation(self) -> None:
        for token, expected in (
            ("2.71828e-05", "0.0000271828"),
            ("-1.50E-4", "-0.000150"),
            ("1.3e+02", "130"),
            ("0.000", "0.000"),
            ("-0.00", "-0.00"),
        ):
            self.assertEqual(decimal_text(token), expected)
            self.assertEqual(float(token), float(expected))
        with self.assertRaisesRegex(ValueError, "Invalid coordinate"):
            decimal_text("1e999999")

    def test_manifest(self) -> None:
        repo = next(
            p for p in HERE.parents if (p / "casp17/R2454/SHA256SUMS").is_file()
        )
        jobs, refs = load_panel(repo)
        self.assertEqual([r["name"] for r in jobs], ["R2454", "R2452"])
        self.assertEqual(sum(len(a) for t in refs.values() for a in t.values()), 25)
        self.assertNotIn("expert", refs["R2452"])

    def test_additional_manifests(self) -> None:
        repo = next(
            p for p in HERE.parents if (p / "casp17/R2429/SHA256SUMS").is_file()
        )
        self.assertEqual(set(TARGETS), set(SUMS))
        for panel, lengths in [("r2429", [345]), ("ribozymes", [389, 389, 389, 394])]:
            jobs, refs = load_panel(repo, PANELS[panel])
            self.assertEqual(
                [len(j["sequences"][0]["rnaSequence"]["sequence"]) for j in jobs],
                lengths,
            )
            self.assertEqual(tuple(refs), PANELS[panel])
            self.assertEqual(
                sum(
                    len(files) for groups in refs.values() for files in groups.values()
                ),
                15 * len(jobs),
            )
        for ids in [(), ("R2452", "R2452"), ("R2453",)]:
            with self.assertRaisesRegex(ValueError, "target selection"):
                load_panel(repo, ids)

    def test_holo_records_preserve_ligands(self) -> None:
        import predict

        repo = next(
            p for p in HERE.parents if (p / "casp17/R2365/SHA256SUMS").is_file()
        )
        jobs, refs = load_panel(repo, PANELS["holo"])
        self.assertEqual(
            [j["sequences"][1]["ligand"]["ligand"] for j in jobs],
            ["CCD_GTP", "CCD_NAD", "CCD_NMN"],
        )
        self.assertEqual(
            sum(len(files) for groups in refs.values() for files in groups.values()), 45
        )
        self.assertTrue(
            all(
                "TS" in path.name
                for groups in refs.values()
                for files in groups.values()
                for path in files
            )
        )
        with self.assertRaisesRegex(ValueError, "only rnaSequence"):
            predict.jobs(json.dumps(jobs).encode(), [SEED])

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

    def test_draw_reduction_requires_exact_permutations(self) -> None:
        rows: list[Row] = [
            dict(
                draw=i,
                rank=N - i - 1,
                original_rank=i,
                tm=1.0,
                c1p=0.0,
                abs_delta=dict.fromkeys(CONFIDENCE, 0.0),
            )
            for i in range(N)
        ]
        self.assertEqual(summarize_draws(rows)["matched_ranks"], 1)
        for key in ("rank", "original_rank", "draw"):
            wrong = [dict(r) for r in rows]
            wrong[0][key] = wrong[1][key]
            with self.assertRaisesRegex(ValueError, "duplicated draws"):
                summarize_draws(wrong)
        rows[0]["abs_delta"]["ptm"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid per-draw"):
            summarize_draws(rows)

    def test_mmCIF_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "fold.cif"
            source = Path(d) / "fold_sample2.cif"
            for p in (dest, source):
                p.write_text(f"data_{p.stem}\n#\n_entry.id '{p.stem}'\nATOM  1\n")
            self.assertTrue(same_selection(dest, source))
            source.write_text(source.read_text().replace("ATOM  1", "ATOM  2"))
            self.assertFalse(same_selection(dest, source))

    def test_replay_rejects_modified_inputs(self) -> None:
        import predict

        jobs = [
            dict(
                name="test",
                sequences=[dict(rnaSequence=dict(sequence="GACU", count=1))],
            )
        ]
        with tempfile.TemporaryDirectory() as d:
            work = Path(d) / "native"
            cases = predict.jobs(json.dumps(jobs).encode(), [SEED])
            predict.prepare(work, cases)
            (work / "batch.txt").write_text("unrelated job\n")
            with self.assertRaisesRegex(ValueError, "batch or seed"):
                read_batch(work, jobs)
            (work / cases[0].directory() / "input.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Wrong input"):
                read_batch(work, jobs)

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
