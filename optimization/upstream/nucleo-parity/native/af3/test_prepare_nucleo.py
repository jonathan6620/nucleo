"""Conversion tests use synthetic 32-bit words. No checkpoint, GPU or installed packages."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import struct
import tempfile
import unittest
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "prepare_nucleo", HERE / "prepare_nucleo.py"
)
assert spec and spec.loader
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class PlanTest(unittest.TestCase):
    def test_layout(self) -> None:
        raw = (HERE / "nucleo_layout.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), prep.LAYOUT)
        records = json.loads(raw)
        self.assertEqual(len(records), 361)
        self.assertEqual(len({(r[0], r[1]) for r in records}), 361)
        self.assertEqual(sum(math.prod(r[2]) for r in records), 368134321)
        self.assertEqual(sum(r[3] for r in records), 62976)
        for scope, name, shape, pad, layout in records:
            with self.subTest(scope=scope, name=name):
                if pad:
                    self.assertIn("/msa_stack/", scope)
                    self.assertEqual(pad * 4, math.prod(shape))
                if isinstance(layout, list):
                    count, last, offsets = 1, 0, layout
                else:
                    self.assertIn(layout["lanes"], (1, 2))
                    count = layout["count"]
                    last = (count - 1) * layout["stride"]
                    offsets = list(prep.offsets(layout["starts"]))
                    self.assertEqual(len(offsets) % layout["lanes"], 0)
                self.assertEqual(len(offsets) * count + pad, math.prod(shape))
                self.assertGreaterEqual(min(offsets), 750912 // 4)
                self.assertLess(max(offsets) + last, 1600317487 // 4)

    def test_transpose_interleave_padding(self) -> None:
        # Two 3x2 arrays. Transpose, then interleave corresponding columns.
        starts = dict(count=2, stride=1, lanes=2, starts=[0, 6])
        plan = dict(count=3, stride=2, lanes=2, starts=starts)
        with memoryview(array("I", range(12))) as src:
            result = prep.tensor(src, 15, 3, plan)
            self.assertEqual(
                list(memoryview(result).cast("I")),
                [0, 6, 2, 8, 4, 10, 1, 7, 3, 9, 5, 11, 0, 0, 0],
            )
            with self.assertRaises(ValueError):
                prep.tensor(src, 15, 2, plan)

    def test_preserve_bits(self) -> None:
        words = [0xFFC12345, 0x80000000, 0x00000001]
        with memoryview(array("I", words)) as src:
            self.assertEqual(
                prep.tensor(src, 3, 0, [1, 0, 2]),
                array("I", [words[1], words[0], words[2]]).tobytes(),
            )

    def test_wire_format(self) -> None:
        out = io.BytesIO()
        prep.record(out, "a", "bc", "float32", [1, 2], b"12345678")
        self.assertEqual(
            out.getvalue(),
            struct.pack("<5i", 1, 2, 7, 2, 8)
            + b"abcfloat32"
            + struct.pack("<2i", 1, 2)
            + b"12345678",
        )

    def test_reject_other_checkpoints_and_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            out, checkpoint = Path(work) / "out", Path(work) / "wrong.pt"
            checkpoint.write_bytes(b"not the Nucleo release")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prep.convert(checkpoint, out)
            self.assertFalse(out.exists())
            out.mkdir()
            with self.assertRaises(FileExistsError):
                prep.convert(checkpoint, out)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
