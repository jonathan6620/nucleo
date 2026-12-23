"""CPU-only checks of the paired benchmark's ordering, coverage and digest gates."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from paired_report import collect, comparison, sha


class Checks(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.names = ["9CFN", "9NAM", "9E75"]
        self.builds = ["ref", "new"]
        (self.root / "inputs").mkdir()
        for name in self.names:
            (self.root / "inputs" / f"{name}.json").write_text(name)
        for build in self.builds:
            (self.root / build).mkdir()
            (self.root / build / "cf-af3").write_text(build)
        for i, build in enumerate(("ref", "new", "new", "ref")):
            path = self.root / "results" / f"pair-{i // 2}-{build}"
            path.mkdir(parents=True)
            files = {}
            jobs = []
            for k, name in enumerate(self.names):
                jobs.append([name, sha(self.root / "inputs" / f"{name}.json")])
                folder = path / f"{k:02d}-{name}"
                folder.mkdir()
                for suffix in (
                    ".pdb",
                    "_confidences.json",
                    "_summary_confidences.json",
                ):
                    out = folder / ("fold" + suffix)
                    out.write_text(name)
                    files[str(out.relative_to(path))] = sha(out)
            (path / "log").write_text(
                3
                * (
                    "fold 1: trunk 1.0 ms (10 passes), diffusion 2.0 ms (200 steps x 1), "
                    "confidence 1.0 ms, total 4.0 ms\n"
                )
            )
            binary = self.root / build / "cf-af3"
            command = [
                str(binary),
                "--model=nucleo1",
                f"--weights={self.root}/weights/converted",
                "--defaults",
                "--steps=200",
                "--recycles=9",
                "--samples=1",
                "--seed=404",
                "--batch=jobs",
            ]
            receipt = path / "receipt.json"
            receipt.write_text(
                json.dumps(
                    dict(
                        command=command,
                        binary=sha(binary),
                        jobs=jobs,
                        outputs=files,
                        wall_s=1.0 if build == "ref" else 0.75,
                        guard=dict(min_free_mib=2048, maps_checked=2),
                    )
                )
            )
            os.utime(receipt, (i + 1, i + 1))

    def test_valid(self) -> None:
        data = collect(self.root, "pair", 2, self.builds)
        self.assertEqual(data["matched_files"], 18)
        self.assertEqual(data["aggregate"]["median_paired_reduction_pct"], 25)
        self.assertEqual(data["aggregate"]["wins"], 2)
        self.assertEqual([pair["first"] for pair in data["pairs"]], self.builds)

    def test_ratio_is_paired(self) -> None:
        row = comparison([10, 40], [8, 40])
        self.assertEqual(row["median_paired_reduction_pct"], 10)
        self.assertEqual(row["wins"], 1)

    def test_modified_output(self) -> None:
        (self.root / "results/pair-1-new/01-9NAM/fold.pdb").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inventory"):
            collect(self.root, "pair", 2, self.builds)

    def test_wrong_order(self) -> None:
        os.utime(self.root / "results/pair-0-ref/receipt.json", (4, 4))
        with self.assertRaisesRegex(ValueError, "Order mismatch"):
            collect(self.root, "pair", 2, self.builds)

    def test_changed_input_or_binary(self) -> None:
        for path, message in (
            ("inputs/9E75.json", "Input or output mismatch"),
            ("new/cf-af3", "changed binary"),
        ):
            target = self.root / path
            original = target.read_bytes()
            target.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, message):
                collect(self.root, "pair", 2, self.builds)
            target.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
