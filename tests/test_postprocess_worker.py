# SPDX-License-Identifier: Apache-2.0
"""Check the OpenMM process boundary without loading OpenMM or a checkpoint."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import postprocess


class TestPostprocessWorker(unittest.TestCase):
    def command(
        self, seed: int | None = None, *, guard: bool = False, cuda: bool = False
    ) -> list[str]:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("runner.postprocess.subprocess.run") as run,
        ):
            src, dst = Path(tmp) / "input.pdb", Path(tmp) / "output.pdb"
            dst.write_text("END\n")
            run.return_value.returncode = 0
            ok, error = postprocess._run_openmm(
                src,
                dst,
                ribose_chirality_guard=guard,
                hydrogen_seed=seed,
                use_cuda=cuda,
            )
            self.assertTrue(ok, error)
            run.assert_called_once()
            cmd: list[str] = run.call_args.args[0]
            self.assertEqual(cmd[2:6], ["--input", str(src), "--output", str(dst)])
            return cmd[6:]

    def test_release_defaults(self) -> None:
        self.assertEqual(self.command(), ["--k", "0.0", "--iter", "100"])

    def test_cuda_is_explicit_for_both_variants(self) -> None:
        for guard in (False, True):
            self.assertEqual(
                self.command(101, guard=guard, cuda=True),
                [*self.command(101, guard=guard), "--cuda"],
            )

    def test_hydrogen_seed_is_optional_and_independent_of_guard(self) -> None:
        self.assertEqual(self.command(0), [*self.command(), "--hydrogen-seed", "0"])
        self.assertEqual(
            self.command(101, guard=True),
            [*self.command(), "--ribose-chirality-guard", "--hydrogen-seed", "101"],
        )


if __name__ == "__main__":
    unittest.main()
