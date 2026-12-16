"""CPU checks for complete nested, bitwise output comparisons."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any
import unittest

import numpy as np

from compare_transfer import cpu_tree, same_tree


class ComparisonTest(unittest.TestCase):
    def test_complete_values_types_and_bits(self) -> None:
        torch = SimpleNamespace(Tensor=type("UninstantiatedTensor", (), {}))
        left: dict[str, Any] = {
            "nested": (
                np.array([0, 1, 0x7FC00001], dtype=np.uint32).view(np.float32),
                [True, 3, "text"],
            ),
            "zero": 0.0,
        }
        right = copy.deepcopy(left)
        self.assertTrue(same_tree(left, right, torch, np))
        right["zero"] = -0.0
        self.assertFalse(same_tree(left, right, torch, np))
        right = copy.deepcopy(left)
        right["nested"][1][0] = 1
        self.assertFalse(same_tree(left, right, torch, np))
        right = copy.deepcopy(left)
        right["nested"][0].view(np.uint32)[2] += 1
        self.assertFalse(same_tree(left, right, torch, np))

    def test_cpu_tree_keeps_container_and_array_aliases(self) -> None:
        torch = SimpleNamespace(Tensor=type("UninstantiatedTensor", (), {}))
        values = np.arange(4)
        shared = [values]
        source = {"first": shared, "second": shared, "array": values}
        copied = cpu_tree(source, torch, np)
        self.assertIs(copied["first"], copied["second"])
        self.assertIs(copied["first"][0], copied["array"])
        self.assertIsNot(copied["array"], values)
        self.assertTrue(same_tree(source, copied, torch, np))


if __name__ == "__main__":
    unittest.main()
