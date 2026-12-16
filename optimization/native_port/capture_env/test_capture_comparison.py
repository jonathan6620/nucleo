"""Parent inventory comparison must account for aliases and report differences."""

from __future__ import annotations

import unittest

from capture_runner_v2 import compare_parent


class ComparisonTest(unittest.TestCase):
    def test_alias_and_explicit_content_difference(self) -> None:
        inventory = [
            {
                "path": ["input_feature_dict", "a"],
                "kind": "tensor",
                "object_group": 4,
                "shape": [2],
                "dtype": "torch.int64",
                "sha256": "current",
            },
            {"path": ["input_feature_dict", "b"], "reference": 4},
        ]
        expected = {
            "a": {"shape": [2], "dtype": "torch.int64", "sha256": "current"},
            "b": {"shape": [2], "dtype": "torch.int64", "sha256": "parent"},
        }
        result = compare_parent(inventory, expected)
        self.assertFalse(result["exact_all_tensors"])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["extra"], [])
        self.assertEqual(
            result["differences"],
            {"b": {"sha256": {"parent": "parent", "current": "current"}}},
        )


if __name__ == "__main__":
    unittest.main()
