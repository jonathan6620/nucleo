"""CPU tests of layout geometry, sentinel validity and exact reversible values."""

from __future__ import annotations

import unittest

import numpy as np
from flat_layout import atom_windows, dense_to_flat_values, flat_to_dense_values, make_layout


class LayoutTests(unittest.TestCase):
    def test_windows_against_scalar_definition(self) -> None:
        for atoms in (1, 31, 32, 33, 79, 127, 128, 129, 257):
            with self.subTest(atoms=atoms):
                tokens = (atoms + 23) // 24 + 1
                indices = np.arange(atoms, dtype=np.int64)
                layout = make_layout(indices // 24, indices % 24, tokens=tokens)
                values = (indices + 1).astype(np.float32)[:, None]
                queries, keys = atom_windows(values, layout)
                for b in range(layout.windows):
                    for q in range(32):
                        f = b * 32 + q
                        self.assertEqual(queries[b, q, 0], f + 1 if f < atoms else 0)
                        self.assertEqual(layout.q_presence[b * 32 + q], int(f < atoms))
                    for k in range(128):
                        f = b * 32 + k - 48
                        valid = 0 <= f < atoms
                        self.assertEqual(keys[b, k, 0], f + 1 if valid else 0)
                        self.assertEqual(layout.k_presence[b * 128 + k], int(valid))
                        self.assertEqual(layout.k_to_query[b * 128 + k], f if valid else 0)
                        self.assertEqual(layout.k_to_token[b * 128 + k], f // 24 if valid else 0)

    def test_nonmonotonic_sparse_layout_and_reference_holes(self) -> None:
        token = np.array([2, 0, 2, 1, 0], dtype=np.int64)
        slot = np.array([23, 2, 0, 14, 0], dtype=np.int32)
        reference_mask = np.array([0, 1, 0, 1, 0], dtype=np.float32)
        layout = make_layout(token, slot, tokens=4)
        np.testing.assert_array_equal(layout.flat_to_dense, [71, 2, 48, 38, 0])
        np.testing.assert_array_equal(layout.dense_to_flat[layout.flat_to_dense], np.arange(5))
        self.assertEqual(float(layout.dense_presence.sum()), 5)
        self.assertNotEqual(float(layout.dense_presence.sum()), float(reference_mask.sum()))
        values = np.arange(15, dtype=np.float32).reshape(5, 3)
        dense = flat_to_dense_values(values, layout)
        np.testing.assert_array_equal(dense_to_flat_values(dense, layout), values)
        self.assertTrue(np.all(dense[layout.dense_presence == 0] == 0))
        self.assertTrue(np.all(layout.q_to_token[5:] == 0))
        self.assertEqual(layout.inventory()["arrays"]["q_presence"]["dtype"], "float32")

    def test_exact_bytes_and_noncontiguous_values(self) -> None:
        layout = make_layout(np.array([0, 1]), np.array([1, 23]), tokens=2)
        bits = np.array([0x80000000, 0x7FC01234, 0x3F800000, 0], dtype=np.uint32)
        values = bits.view(np.float32).reshape(2, 2).T
        recovered = dense_to_flat_values(flat_to_dense_values(values, layout), layout)
        self.assertEqual(recovered.tobytes(), values.tobytes())

    def test_inputs_unchanged_and_arrays_readonly(self) -> None:
        tokens = np.array([1, 0], dtype=np.int64)
        slots = np.array([0, 23], dtype=np.int64)
        layout = make_layout(tokens, slots, tokens=2)
        np.testing.assert_array_equal(tokens, [1, 0])
        np.testing.assert_array_equal(slots, [0, 23])
        for name in layout.inventory()["arrays"]:
            self.assertFalse(getattr(layout, name).flags.writeable)
        tokens[:] = 0
        np.testing.assert_array_equal(layout.q_to_token[:2], [1, 0])

    def test_invalid_layout_rejected(self) -> None:
        cases = [
            ([0, 0], [0, 0], 1),
            ([1], [0], 1),
            ([-1], [0], 1),
            ([0], [24], 1),
            ([0], [-1], 1),
            ([], [], 1),
            ([0.5], [0], 1),
            ([0], [0], 0),
            ([0], [0], True),
            ([0], [0], 100000000),
        ]
        for tokens, slots, n in cases:
            with self.subTest(tokens=tokens, slots=slots, n=n):
                with self.assertRaises(ValueError):
                    make_layout(np.asarray(tokens), np.asarray(slots), tokens=n)
        with self.assertRaises(ValueError):
            make_layout(np.array([0]), np.array([0, 1]), tokens=2)


if __name__ == "__main__":
    unittest.main()
