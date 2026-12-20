"""Exercise C28's scope and acceptance checks without importing Torch or CUDA."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch


def module(filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        "c28_" + filename, Path(__file__).with_name(filename + ".py")
    )
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ControlTest(unittest.TestCase):
    def test_acceptance_requires_both_protocols(self) -> None:
        def check() -> int:
            data = dict(
                deterministic_atom_aggregation=True,
                scatter_counts={"[1, 2745, 768]": 1200},
            )
            self.assertTrue(driver.success(data, 0))
            self.assertFalse(driver.success(data, 1))
            self.assertFalse(driver.success(dict(data, scatter_counts={}), 0))
            self.assertFalse(
                driver.success(dict(data, deterministic_atom_aggregation=False), 0)
            )
            return 0

        driver = SimpleNamespace(
            main=check,
            success=lambda data, code: code == 0,
            validate_manifest=lambda manifest: None,
        )
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, {"cycle_driver": driver}),
        ):
            self.assertEqual(module("cycle_driver").main(), 0)

    def test_restore_on_failed_scatter(self) -> None:
        flags = [False, True]

        def toggle(mode: bool, *, warn_only: bool = False) -> None:
            flags[:] = [mode, warn_only]

        def scatter(**kwargs: Any) -> None:
            self.assertEqual(flags, [True, False])
            raise RuntimeError("injected failure")

        def aggregate() -> None:
            utils.scatter(src=SimpleNamespace(shape=(1, 2745, 768)))

        def run(args: Any, report: dict[str, Any]) -> None:
            aggregate()

        utils = SimpleNamespace(aggregate_atom_to_token=aggregate, scatter=scatter)
        torch = SimpleNamespace(
            are_deterministic_algorithms_enabled=lambda: flags[0],
            is_deterministic_algorithms_warn_only_enabled=lambda: flags[1],
            use_deterministic_algorithms=toggle,
        )
        worker = SimpleNamespace(run=run)
        worker.main = lambda: worker.run(argparse.Namespace(source=Path.cwd()), {})
        modules = {
            "compare_transfer": worker,
            "torch": torch,
            "nucleo.model.utils": utils,
        }
        with (
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, modules),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                module("repeat").main()
        self.assertIs(utils.scatter, scatter)
        self.assertEqual(flags, [False, True])


if __name__ == "__main__":
    unittest.main()
