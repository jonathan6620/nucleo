"""CPU-only checks for the optional standard-library CLI."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402


def entry(name: str = "fixture") -> dict[str, object]:
    return {
        "name": name,
        "sequences": [{"rnaSequence": {"count": 1, "sequence": "ACGU"}}],
    }


def payload(*items: object) -> bytes:
    return json.dumps(items).encode()


class NativeTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "working dir"
        self.cases = predict.jobs(payload(entry()), [919])
        self.job = self.cases[0]

    def test_valid(self) -> None:
        values = predict.seeds("0,404,4294967295")
        jobs = predict.jobs(payload(entry("R1"), entry("R2")), values)
        self.assertEqual([job.name for job in jobs], ["R1", "R2"] * 3)
        predict.prepare(self.output, jobs)
        lines = (self.output / "batch.txt").read_text().splitlines()
        self.assertEqual(len(lines), len(jobs))
        for line, job in zip(lines, jobs, strict=True):
            self.assertTrue(line.endswith(f"--seed={job.seed}"))
            self.assertEqual(job.af3()["modelSeeds"], [job.seed])
            self.assertEqual(job.af3()["sequences"][0]["rna"]["sequence"], "ACGU")
        with self.assertRaises(FileExistsError):
            predict.prepare(self.output, jobs)

    def test_two_explicit_chains(self) -> None:
        rna = {"rnaSequence": {"count": 1, "sequence": "ACGU"}}
        dimer = dict(entry(), sequences=[rna, rna])
        (job,) = predict.jobs(payload(dimer), [919])
        self.assertEqual(
            job.af3()["sequences"],
            [
                {"rna": {"id": id_, "sequence": "ACGU", "unpairedMsa": ""}}
                for id_ in "AB"
            ],
        )
        for chains in (
            [rna, rna, rna],
            [rna, {"proteinChain": {}}],
            [rna, {"rnaSequence": {"count": 1, "sequence": "ANN"}}],
        ):
            with self.assertRaises(ValueError):
                predict.jobs(payload(dict(entry(), sequences=chains)), [919])

    def test_reject_seed(self) -> None:
        for spec in ("1,1", "-1", "1,", "1,,2", "2, 4", "4294967296", ""):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                predict.seeds(spec)

    def test_reject_unsupported(self) -> None:
        for bad in (
            [],
            [entry(), entry()],
            [entry("../X")],
            [entry("a\nbad")],
            [dict(entry(), conditioning={})],
            [dict(entry(), sequences=[])],
            *(
                [dict(entry(), sequences=[{"rnaSequence": r}])]
                for r in (
                    dict(count=True, sequence="A"),
                    dict(count=2, sequence="A"),
                    dict(count=1, sequence="AN"),
                    dict(count=1, sequence=""),
                    dict(count=1, sequence="A", msa={}),
                    dict(count=1, sequence="A", modifications=[]),
                )
            ),
        ):
            with self.subTest(case=bad), self.assertRaises(ValueError):
                predict.jobs(json.dumps(bad).encode(), [1])

    def fixture(self, n: int) -> None:
        predict.prepare(self.output, self.cases)
        (self.output / "native.log").write_text(
            "nucleo1: release RNA conformers, first seed 919\n"
        )
        directory = self.output / self.job.directory()
        with (directory / "fold_ranking_scores.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["seed", "sample", "ranking_score"])
            for i in range(n):
                stem = "fold" if n == 1 else f"fold_sample{i}"
                score = [0.121, 0.124, 0.122][i]
                (directory / f"{stem}.cif").write_text(str(i))
                predict.write(
                    directory / f"{stem}_summary_confidences.json",
                    dict(
                        ranking_score=score,
                        ptm=0.6,
                        ptm_rna=0.58,
                        iptm=0,
                        has_clash=0,
                        mean_plddt=70,
                    ),
                )
                writer.writerow([919, i, score])

    def test_rank_unrounded(self) -> None:
        self.fixture(3)
        order = predict.rank_outputs(self.output, self.cases, 3)
        self.assertEqual([row["draw"] for row in order], [1, 2, 0])
        folder = self.output / "fixture/seed_919/predictions"
        self.assertEqual((folder / "fixture_seed_919_sample_0.cif").read_text(), "1")
        summary = json.loads(
            (folder / "fixture_seed_919_summary_confidence_sample_0.json").read_bytes()
        )
        self.assertEqual(summary["plddt"], 70)
        self.assertIs(summary["has_clash"], False)

    def test_seed_labels(self) -> None:
        self.fixture(3)
        csvfile = self.output / self.job.directory() / "fold_ranking_scores.csv"
        csvfile.write_text(csvfile.read_text().replace("919,", "404,", 1))
        with self.assertRaises(ValueError):
            predict.rank_outputs(self.output, self.cases, 3)
        self.assertFalse((self.output / self.job.name).exists())

    def test_fallback(self) -> None:
        self.fixture(1)
        (self.output / "native.log").write_text("nucleo1: standard native streams\n")
        with self.assertRaises(ValueError):
            predict.rank_outputs(self.output, self.cases, 1)

    def test_single(self) -> None:
        self.fixture(1)
        self.assertEqual(predict.rank_outputs(self.output, self.cases, 1)[0]["draw"], 0)


if __name__ == "__main__":
    unittest.main()
