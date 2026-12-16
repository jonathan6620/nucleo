"""No-op CLI, result-schema, and inherited watchdog checks; no model imports."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
import copy
import fcntl
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import cycle_driver as driver
import dispatch

PARENT = Path(
    "/Users/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c19/cycle_driver.py"
)


def plan() -> dict[str, Any]:
    return {
        "output": "export_attempt01",
        "cell_timeout_seconds": 960,
        "max_seconds": 1050,
        "files": {"compare_transfer.py": "0" * 64},
        "cells": [
            {
                "id": "n128",
                "script": "compare_transfer.py",
                "arguments": [
                    "--source",
                    "../../native_port/denoiser_sources/attempt01",
                    "--preflight",
                    "../../native_port/capture_env/attempts/preflight03/cpu_features/cpu_preflight.json",
                    "--preflight-sha256",
                    "0" * 64,
                    "--tokens",
                    "128",
                    "--max-seconds",
                    "900",
                ],
            }
        ],
    }


def passed() -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": "nucleo_bond_cpu_full_prediction_parity_v1",
        "status": driver.SUCCESS,
        "arguments": {"tokens": 128},
        "parent_config": {
            "model": {"N_cycle": 10},
            "sample_diffusion": {"N_step": 200, "N_sample": 1},
        },
        "panels": [],
    }
    for name in ("original", "changed", "reset"):
        result["panels"].append(
            {
                "panel": name,
                "arms": {"original": {}, "cpu_bond_mask": {}},
                "complete_output_bitwise_equal": True,
                "complete_output_metadata_equal": True,
                "all_rng_equal": True,
                "other_input_mutations_equal": True,
            }
        )
    result["panels"][1]["changed_original_output_differs"] = True
    result["panels"][2]["reset_outputs_equal"] = True
    return result


class ControllerTest(unittest.TestCase):
    def test_manifest_rejects_expansion_or_changed_bounds(self) -> None:
        driver.validate_manifest(plan())
        variants = []
        for field, value in (
            ("output", "export_attempt02"),
            ("cell_timeout_seconds", 1200),
            ("max_seconds", 1121),
        ):
            variant = plan()
            variant[field] = value
            variants.append(variant)
        variant = plan()
        variant["cells"] *= 2
        variants.append(variant)
        variant = plan()
        variant["cells"][0]["arguments"][7] = "256"
        variants.append(variant)
        variant = plan()
        variant["cells"][0]["arguments"] += ["--tokens", "128"]
        variants.append(variant)
        for variant in variants:
            with self.subTest(variant=variant):
                with self.assertRaises(AssertionError):
                    driver.validate_manifest(variant)

    def test_result_requires_all_controls_and_unchanged_full_protocol(self) -> None:
        reference = passed()
        self.assertTrue(driver.success(reference, 0))
        self.assertFalse(driver.success(reference, 124))
        self.assertFalse(driver.success({"status": driver.SUCCESS}, 0))
        for index in range(3):
            for gate in (
                "complete_output_bitwise_equal",
                "complete_output_metadata_equal",
                "all_rng_equal",
                "other_input_mutations_equal",
            ):
                changed = copy.deepcopy(reference)
                changed["panels"][index][gate] = False
                self.assertFalse(driver.success(changed, 0))
        changed = copy.deepcopy(reference)
        changed["parent_config"]["sample_diffusion"]["N_step"] = 20
        self.assertFalse(driver.success(changed, 0))
        changed = copy.deepcopy(reference)
        del changed["panels"][2]["reset_outputs_equal"]
        self.assertFalse(driver.success(changed, 0))
        changed = copy.deepcopy(reference)
        changed["panels"][1]["changed_original_output_differs"] = False
        self.assertFalse(driver.success(changed, 0))

    def test_cli_checks_cannot_launch_or_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "schema_fixture.json"
            fixture.write_text(json.dumps(plan()))
            stream = io.StringIO()
            with (
                patch.object(
                    sys, "argv", ["cycle_driver.py", "--check-manifest", str(fixture)]
                ),
                patch.object(
                    fcntl, "flock", side_effect=AssertionError("No lock allowed")
                ),
                patch.object(
                    driver,
                    "bounded_worker",
                    side_effect=AssertionError("No worker allowed"),
                ),
                redirect_stdout(stream),
            ):
                self.assertEqual(driver.main(), 0)
            self.assertEqual(
                json.loads(stream.getvalue())["status"], "validated_no_launch"
            )
        stream = io.StringIO()
        with (
            patch.object(sys, "argv", ["dispatch.py", "--print-command"]),
            patch.object(
                subprocess,
                "run",
                side_effect=AssertionError("No subprocess allowed"),
            ),
            redirect_stdout(stream),
        ):
            self.assertEqual(dispatch.main(), 0)
        printed = json.loads(stream.getvalue())
        self.assertEqual(printed["remote_timeout_seconds"], 1120)
        self.assertEqual(printed["local_ssh_timeout_seconds"], 1170)
        self.assertEqual(printed["recovery_timeout_seconds"], 300)
        self.assertIn("cycles/c20/cycle_driver.py", printed["ssh_argv"][2])
        self.assertIn("native_port/denoiser_sources/attempt01", printed["ssh_argv"][2])
        self.assertNotIn("pynvml", sys.modules)
        self.assertNotIn("torch", sys.modules)

    def test_reviewed_watchdog_and_signal_cleanup_body_preserved(self) -> None:
        parent = ast.parse(PARENT.read_text())
        current = ast.parse(Path(driver.__file__).read_text())
        for name in ("bounded_worker", "interrupted"):
            old = next(
                node
                for node in parent.body
                if isinstance(node, ast.FunctionDef) and node.name == name
            )
            new = next(
                node
                for node in current.body
                if isinstance(node, ast.FunctionDef) and node.name == name
            )
            normalized = ast.unparse(new).replace(
                "Initialization and complete prediction",
                "Initialization and untimed capture",
            )
            self.assertEqual(ast.unparse(old), normalized)


if __name__ == "__main__":
    unittest.main()
