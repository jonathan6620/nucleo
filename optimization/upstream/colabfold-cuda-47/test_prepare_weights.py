"""Checks that the release-only converter fails before processing other inputs."""

import hashlib
import io
import pickle
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from prepare_weights import ReleaseReader, prepare, tensor


class PrepareTests(unittest.TestCase):
    def test_checkpoint_checksum_before_open(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            converter = root / "converter.py"
            converter.write_bytes(b"raise AssertionError('executed')")
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"invalid")
            with patch(
                "prepare_weights.CONVERTER",
                hashlib.sha256(converter.read_bytes()).hexdigest(),
            ):
                with self.assertRaisesRegex(ValueError, "published"):
                    prepare(checkpoint, converter, root / "out")
            self.assertFalse((root / "out").exists())

    def test_archive_global(self) -> None:
        with zipfile.ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("archive/data.pkl", pickle.dumps(complex(1, 2)))
            with self.assertRaisesRegex(pickle.UnpicklingError, "checkpoint global"):
                ReleaseReader(archive).load()

    def test_only_cpu_float_storage(self) -> None:
        with zipfile.ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("archive/data.pkl", b"")
            archive.writestr("archive/data/0", bytes(4))
            reader = ReleaseReader(archive)
            ref = ("storage", "float32", "0", "cpu", 1)
            self.assertEqual(reader.persistent_load(ref), bytes(4))
            for bad in (
                ("storage", "float32", "0", "cuda", 1),
                ("storage", "half", "0", "cpu", 1),
                ("storage", "float32", "x", "cpu", 1),
            ):
                with self.assertRaises(pickle.UnpicklingError):
                    reader.persistent_load(bad)
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                reader.persistent_load(("storage", "float32", "0", "cpu", 2))

    def test_unpinned_converter_does_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            converter = root / "other.py"
            converter.write_text("raise AssertionError('executed')\n")
            with self.assertRaisesRegex(ValueError, "Converter checksum"):
                prepare(root / "unknown.pt", converter, root / "out")
            self.assertFalse((root / "out").exists())

    def test_output_is_exclusive(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with self.assertRaises(FileExistsError):
                prepare(root / "any.pt", root / "any.py", root)

    def test_storage(self) -> None:
        data = np.arange(6, dtype="<f4").tobytes()
        value = tensor(data, 0, (2, 3), (3, 1), False, {})
        np.testing.assert_array_equal(value, [[0, 1, 2], [3, 4, 5]])
        self.assertFalse(value.flags.writeable)
        with self.assertRaises(ValueError):
            tensor(data, 1, (2, 3), (3, 1), False, {})
        with self.assertRaises(ValueError):
            tensor(data, 0, (3, 2), (1, 3), False, {})
        with self.assertRaises(ValueError):
            tensor(data[:-1], 0, (2, 3), (3, 1), False, {})


if __name__ == "__main__":
    unittest.main()
