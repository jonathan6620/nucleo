"""CPU/static tests for the exact pre-predict interception boundary."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
import unittest

from capture_runner import Captured, intercept_driver


def fixture(runner: Any, data: Any) -> None:
    runner.events.append("before")
    prediction = runner.predict(data)
    runner.events.append(prediction)


class Runner:
    def __init__(self) -> None:
        self.events: list[str] = []

    def predict(self, data: Any) -> str:
        raise AssertionError("Prediction must not run")


class BoundaryTest(unittest.TestCase):
    def test_intercept_preserves_prior_work_and_never_predicts(self) -> None:
        runner = Runner()
        data = {"untouched": object()}

        def boundary(obj: Any, values: Any) -> None:
            self.assertIs(obj, runner)
            self.assertIs(values, data)
            self.assertEqual(runner.events, ["before"])
            self.assertNotIn("predict", vars(obj))
            raise Captured()

        with self.assertRaises(Captured):
            intercept_driver(fixture, boundary)(runner, data)
        self.assertEqual(runner.events, ["before"])

    def test_pinned_original_driver_has_one_boundary(self) -> None:
        source = Path(
            "/private/tmp/nucleo-cuda-review-20261216/nucleo/runner/predict_rna.py"
        )
        tree = ast.parse(source.read_text())
        function = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "infer_predict"
        )
        matches = [
            n
            for n in ast.walk(function)
            if isinstance(n, ast.Assign)
            and ast.unparse(n) == "prediction = runner.predict(data)"
        ]
        self.assertEqual(len(matches), 1)


if __name__ == "__main__":
    unittest.main()
