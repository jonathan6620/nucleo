"""Only a known test child may finish asynchronously under Compute Sanitizer."""

import unittest
from pathlib import Path
from unittest.mock import patch

from bench import Guard


class GuardTests(unittest.TestCase):
    def setUp(self) -> None:
        # No NVML initialization on CPU-only test machines.
        self.guard = Guard.__new__(Guard)
        self.guard.checked_child = Path("/example/test-split")
        self.guard.child_pid = None
        self.guard.exiting_samples = 0

    def test_exiting_child(self) -> None:
        with patch("os.getpgid", return_value=101):
            with patch.object(Path, "readlink", side_effect=FileNotFoundError):
                self.assertFalse(self.guard.owns_child(101, 102))
            with patch.object(Path, "readlink", return_value=self.guard.checked_child):
                self.assertTrue(self.guard.owns_child(101, 102))
                self.assertFalse(self.guard.owns_child(101, 103))
            with patch.object(Path, "readlink", side_effect=FileNotFoundError):
                self.assertTrue(self.guard.owns_child(101, 102))
                self.assertFalse(self.guard.owns_child(101, 103))
        self.assertEqual(self.guard.exiting_samples, 1)

    def test_different_group_or_executable(self) -> None:
        with patch("os.getpgid", return_value=202):
            self.assertFalse(self.guard.owns_child(101, 102))
        with patch("os.getpgid", return_value=101):
            with patch.object(Path, "readlink", return_value=Path("/other")):
                self.assertFalse(self.guard.owns_child(101, 102))
        self.assertIsNone(self.guard.child_pid)

    def test_native_run_rejects_any_child(self) -> None:
        self.guard.checked_child = None
        self.assertFalse(self.guard.owns_child(101, 102))


if __name__ == "__main__":
    unittest.main()
