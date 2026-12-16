"""Local synthetic layout/ZIP checks; no real checkpoint tensor storage is read."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np
from export_diffusion import (
    F32,
    SOURCE_BYTES,
    ArchiveReader,
    Array,
    TensorMeta,
    Transform,
    build_plan,
    check_plan,
    inverse,
    load_metadata,
    output_shapes,
    sha256_file,
    transform,
    write_weights,
)


class LayoutTests(unittest.TestCase):
    def assert_roundtrip(self, item: Transform, arrays: tuple[Array, ...]) -> None:
        for expected, actual in zip(arrays, inverse(item, transform(item, arrays))):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_transpose_and_swiglu_halves_are_not_interleaved(self) -> None:
        a = np.array([[1, 2, 3], [10, 20, 30]], dtype=F32)
        b = np.array([[101, 102, 103], [110, 120, 130]], dtype=F32)
        single = Transform(("a",), ("out",), "transpose")
        np.testing.assert_array_equal(transform(single, (a,))[0], [[1, 10], [2, 20], [3, 30]])
        paired = Transform(("a", "b"), ("out",), "concat_transpose")
        np.testing.assert_array_equal(
            transform(paired, (a, b))[0], [[1, 10, 101, 110], [2, 20, 102, 120], [3, 30, 103, 130]]
        )
        self.assert_roundtrip(single, (a,))
        self.assert_roundtrip(paired, (a, b))

    def test_atom_mask_element_name_columns_are_exhaustive(self) -> None:
        source = np.stack((np.arange(385), np.arange(385) + 1000)).astype(F32)
        item = Transform(
            ("f",), ("mask", "element", "name"), "split_transpose", split_widths=(1, 128, 256)
        )
        mask, element, name = transform(item, (source,))
        np.testing.assert_array_equal(mask, [[0, 1000]])
        np.testing.assert_array_equal(element[[0, -1]], [[1, 1001], [128, 1128]])
        np.testing.assert_array_equal(name[[0, -1]], [[129, 1129], [384, 1384]])
        self.assert_roundtrip(item, (source,))

    def test_original_449_axes_and_833_conditioning_are_unchanged(self) -> None:
        item = next(
            row
            for row in build_plan()
            if row.targets == ("diffusion.conditioning.singleCondInitialProjection",)
        )
        self.assertEqual(item.operation, "transpose")
        source = np.stack((np.arange(833), 10_000 + np.arange(833))).astype(F32)
        actual = transform(item, (source,))[0]
        for column in (0, 383, 384, 767, 768, 799, 800, 831, 832):
            np.testing.assert_array_equal(actual[column], [column, 10_000 + column])
        self.assert_roundtrip(item, (source,))

    def test_identity_is_bitwise_even_for_signed_zero_and_nan_payloads(self) -> None:
        source = np.array([0x80000000, 0x00000000, 0x7FC00003, 0x3F800001], dtype="<u4").view(F32)
        self.assert_roundtrip(Transform(("a",), ("b",), "identity"), (source,))


class CoverageTests(unittest.TestCase):
    metadata: ClassVar[dict[str, TensorMeta]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata = load_metadata(
            Path(
                os.environ.get(
                    "NUCLEO_METADATA_FOR_TEST", Path(__file__).with_name("checkpoint_metadata.json")
                )
            )
        )

    def test_exact_observed_key_and_byte_coverage(self) -> None:
        plan = build_plan()
        report = check_plan(plan, self.metadata)
        self.assertEqual(report["source_tensors"], 769)
        self.assertEqual(report["output_records"], 737)
        self.assertEqual(report["payload_bytes"], 813_031_748)
        self.assertEqual(len(report["inactive_retained"]), 3)
        self.assertEqual(report["unfolded_token_pair_norm_records"], 48)
        output_bytes = sum(
            4 * math.prod(shape)
            for item in plan
            for shape in output_shapes(
                item, tuple(self.metadata[key].shape for key in item.sources)
            )
        )
        self.assertEqual(output_bytes, SOURCE_BYTES)

    def test_all_token_blocks_have_distinct_native_group_names(self) -> None:
        plan = build_plan()
        for block in range(24):
            source = (
                f"diffusion_module.diffusion_transformer.blocks.{block}."
                "attention_pair_bias.attention.linear_q.weight"
            )
            item = next(row for row in plan if row.sources == (source,))
            self.assertEqual(
                item.targets,
                (f"diffusion.transformer.superBlocks.{block // 4}.blocks.{block % 4}.qProjection",),
            )
        scales = [
            row
            for row in plan
            if row.role == "unfolded_token_pair_norm" and row.operation == "identity"
        ]
        self.assertEqual(len(scales), 24)
        self.assertTrue(all(row.targets[0].endswith(".pairInputLayerNormScale") for row in scales))

    def test_missing_duplicate_and_extra_sources_fail(self) -> None:
        plan = build_plan()
        for invalid in (
            plan[:-1],
            plan + (plan[0],),
            (replace(plan[0], sources=("diffusion_module.unknown",)),) + plan[1:],
        ):
            with self.subTest(length=len(invalid)):
                with self.assertRaises(ValueError):
                    check_plan(invalid, self.metadata)

    def test_duplicate_destinations_fail(self) -> None:
        plan = build_plan()
        with self.assertRaisesRegex(ValueError, "Duplicate destination"):
            check_plan(
                (plan[0], replace(plan[1], targets=plan[0].targets)) + plan[2:], self.metadata
            )


class ArchiveTests(unittest.TestCase):
    def make_archive(
        self, path: Path, *, byteorder: bytes = b"little", truncate_storage: bool = False
    ) -> tuple[bytes, Array]:
        data = np.arange(30, dtype=F32) + np.float32(0.25)
        metadata = b"This is deliberately not a pickle; the reader must never execute it."
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("archive/data.pkl", metadata)
            archive.writestr("archive/byteorder", byteorder)
            archive.writestr(
                "archive/data/0", data.tobytes()[:-4] if truncate_storage else data.tobytes()
            )
        return metadata, data

    def reader(self, path: Path, payload: bytes) -> ArchiveReader:
        return ArchiveReader(
            path,
            sha256_file(path),
            path.stat().st_size,
            hashlib.sha256(payload).hexdigest(),
            len(payload),
        )

    def test_strided_storage_and_complete_synthetic_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload, data = self.make_archive(root / "checkpoint.pt")
            reader = self.reader(root / "checkpoint.pt", payload)
            try:
                meta = TensorMeta("source", "0", 30, 2, (2, 3), (5, 1))
                np.testing.assert_array_equal(
                    reader.read(meta), [[2.25, 3.25, 4.25], [7.25, 8.25, 9.25]]
                )
                output = root / "export"
                output.mkdir()
                item = Transform(("source",), ("matrix",), "transpose")
                index = write_weights(reader, (item,), {"source": meta}, output)
                expected = np.array(
                    [[data[2], data[7]], [data[3], data[8]], [data[4], data[9]]], dtype=F32
                )
                self.assertEqual((output / "weights.bin").read_bytes(), expected.tobytes())
                self.assertEqual(index["storage"]["sha256"], sha256_file(output / "weights.bin"))
                self.assertTrue(index["source_tensors"][0]["inverse_layout_equal"])
                self.assertFalse(index["existing_native_runtime_ready"])
                self.assertFalse(index["normalization_folding"])
                self.assertEqual(json.loads((output / "weights.json").read_text()), index)
                with self.assertRaises(FileExistsError):
                    write_weights(reader, (item,), {"source": meta}, output)
            finally:
                reader.close()

    def test_hash_endian_storage_bounds_and_size_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "checkpoint.pt"
            payload, _ = self.make_archive(path)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                ArchiveReader(
                    path,
                    "0" * 64,
                    path.stat().st_size,
                    hashlib.sha256(payload).hexdigest(),
                    len(payload),
                )
            with self.assertRaisesRegex(ValueError, "exceeds storage"):
                TensorMeta("bad", "0", 10, 8, (2, 3), (3, 1)).check()
            payload, _ = self.make_archive(path, byteorder=b"big")
            with self.assertRaisesRegex(ValueError, "little-endian"):
                self.reader(path, payload)
            payload, _ = self.make_archive(path, truncate_storage=True)
            reader = self.reader(path, payload)
            try:
                with self.assertRaisesRegex(ValueError, "byte count"):
                    reader.read(TensorMeta("source", "0", 30, 0, (30,), (1,)))
            finally:
                reader.close()


if __name__ == "__main__":
    unittest.main()
