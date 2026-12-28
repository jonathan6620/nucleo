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
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "prepare_nucleo", HERE / "prepare_nucleo.py"
)
assert spec and spec.loader
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class PlanTest(unittest.TestCase):
    def test_pdb_profiles(self) -> None:
        base = prep.pdb_layout(False)
        full = prep.pdb_layout(True)
        self.assertEqual((len(base), len(full)), (361, 419))
        self.assertEqual(
            base, [r for r in full if "/rna_template_embedding/" not in r[0]]
        )
        self.assertFalse(any("/contact_map_module/" in r[0] for r in full))
        src = [r for r in prep.layouts(True) if "/contact_map_module/" not in r[0]]
        for original, moved in zip(src, full, strict=True):
            self.assertEqual(original[:4], moved[:4])
            a, b = original[4], moved[4]
            while isinstance(a, dict):
                for k in ("stride", "count", "lanes"):
                    self.assertEqual(a[k], b[k])
                a, b = a["starts"], b["starts"]
            shift = 9840 if min(a) < 13906048 else 12598832
            self.assertEqual([i - shift for i in a], b)
        with self.assertRaisesRegex(ValueError, "boundary"):
            prep.relocate([1317023, 13906048], prep.PDB_REGIONS)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for options in (
                {"pdb1": True, "pdb2_templates": True},
                {"pdb1": True, "conditioning": True},
                {"distilled2_no_templates": True, "pdb2_templates": True},
            ):
                with self.assertRaisesRegex(ValueError, "profile"):
                    prep.convert(root / "wrong.pt", root / "unused", **options)
            self.assertFalse((root / "unused").exists())

    def test_conditioning_only_adds_the_two_extra_modules(self) -> None:
        old = prep.layouts(False)
        current = prep.layouts(True)
        self.assertEqual(len(old), 361)
        self.assertEqual(len(current), 484)
        self.assertEqual(current, sorted(current, key=lambda row: row[:2]))
        old_names = {tuple(r[:2]) for r in old}
        self.assertEqual(old, [r for r in current if tuple(r[:2]) in old_names])
        extra = [r for r in current if tuple(r[:2]) not in old_names]
        self.assertEqual(sum("/contact_map_module/" in r[0] for r in extra), 65)
        self.assertEqual(sum("/rna_template_embedding/" in r[0] for r in extra), 58)
        self.assertEqual(sum(math.prod(r[2]) for r in extra), 18858624)

    def test_no_conditioned_distilled2(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(ValueError, "post-CASP"),
        ):
            prep.convert(
                Path(folder) / "wrong.pt",
                Path(folder) / "unused",
                conditioning=True,
                distilled2_no_templates=True,
            )

    def test_distilled_templates(self) -> None:
        reference = [
            r for r in prep.layouts(True) if "/contact_map_module/" not in r[0]
        ]
        self.assertEqual(len(reference), 419)
        self.assertEqual(set(prep.DISTILLED_TEMPLATES), {1, 2, 3})
        for idx, (source, expected) in prep.DISTILLED_TEMPLATES.items():
            self.assertEqual(len(bytes.fromhex(source)), 32)
            self.assertEqual(len(bytes.fromhex(expected)), 32)
            self.assertNotEqual(expected, prep.DISTILLED2_RAW)
            spans = prep.DISTILLED2_REGIONS if idx == 2 else prep.DISTILLED_REGIONS
            moved = prep.fleet_layout(True, spans)
            templ = 0
            for original, export in zip(reference, moved, strict=True):
                self.assertEqual(original[:4], export[:4])
                a, b = original[4], export[4]
                while isinstance(a, dict):
                    self.assertEqual(
                        {k: v for k, v in a.items() if k != "starts"},
                        {k: v for k, v in b.items() if k != "starts"},
                    )
                    a, b = a["starts"], b["starts"]
                delta = a[0] - b[0]
                self.assertEqual([v - delta for v in a], b)
                if "/rna_template_embedding/" in export[0]:
                    templ += 1
                    self.assertEqual(delta, 12597936 if idx == 2 else 12598080)
            self.assertEqual(templ, 58)
            for word in (1232032, 1249632, 173262768, 173262848):
                with self.assertRaisesRegex(ValueError, "boundary"):
                    prep.relocate([word], spans)

    def test_distilled_validation_and_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "Distilled-3.pt"
            checkpoint.write_bytes(b"DATA")
            out = root / "weights"
            with self.assertRaisesRegex(ValueError, "member"):
                prep.convert(checkpoint, out, distilled_templates=4)
            with self.assertRaisesRegex(ValueError, "profile"):
                prep.convert(
                    checkpoint, out, distilled_templates=2, distilled2_no_templates=True
                )
            with self.assertRaisesRegex(ValueError, "Distilled-1.pt"):
                prep.convert(checkpoint, out, distilled_templates=1)
            self.assertFalse(out.exists())
            stub = io.BytesIO()
            prep.record(
                stub,
                "__meta__",
                "__identifier__",
                "uint8",
                [64],
                b"nucleo1".ljust(64, b"\0"),
            )
            prep.record(stub, "scope", "weights", "float32", [1], b"DATA")
            sha = hashlib.sha256(stub.getvalue()).hexdigest()
            original = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

            def fake_zstd(cmd: list[str], *, check: bool) -> None:
                self.assertTrue(check)
                if "-o" in cmd:
                    Path(cmd[-1]).write_bytes(b"compressed")

            with (
                redirect_stdout(io.StringIO()),
                patch.dict(prep.DISTILLED_TEMPLATES, {3: (original, sha)}),
                patch.object(
                    prep,
                    "fleet_layout",
                    return_value=[["scope", "weights", [1], 0, [0]]],
                ),
                patch.object(prep.subprocess, "run", side_effect=fake_zstd),
            ):
                prep.convert(checkpoint, out, distilled_templates=3)
            receipt = json.loads((out / "distilled3.json").read_bytes())
            self.assertEqual(receipt["checkpoint_sha256"], original)
            self.assertEqual(receipt["raw_sha256"], sha)
            self.assertTrue(receipt["templates"])
            self.assertFalse((out / "weights.json").exists())

    def test_distilled2_uses_only_known_regions(self) -> None:
        src = json.loads((HERE / "nucleo_layout.json").read_bytes())
        counts = {9456: 44, 8944: 1, 12597936: 147, 12597904: 169}
        for _, _, _, _, layout in src:
            moved = prep.distilled2_plan(layout)
            a, b = layout, moved
            while isinstance(a, dict):
                for key in ("stride", "count", "lanes"):
                    self.assertEqual(a[key], b[key])
                a, b = a["starts"], b["starts"]
            delta = a[0] - b[0]
            self.assertEqual([v - delta for v in a], b)
            counts[delta] -= 1
        self.assertEqual(set(counts.values()), {0})
        for bad in (
            [0],
            [187728, 1299232],
            {"count": 2, "lanes": 1, "stride": 1, "starts": [1231999]},
        ):
            with self.assertRaisesRegex(ValueError, "boundary"):
                prep.distilled2_plan(bad)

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
        starts = {"count": 2, "stride": 1, "lanes": 2, "starts": [0, 6]}
        plan = {"count": 3, "stride": 2, "lanes": 2, "starts": starts}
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
            with self.assertRaisesRegex(ValueError, "Distilled-2"):
                prep.convert(checkpoint, out, distilled2_no_templates=True)
            self.assertFalse(out.exists())
            out.mkdir()
            with self.assertRaises(FileExistsError):
                prep.convert(checkpoint, out)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
