"""CPU-only serialization tests, not original-runner or numerical-equivalence tests.

Run with CUDA_VISIBLE_DEVICES='' before importing Torch. CUDA RNG is a CPU-backed
fake; original class/source/checkpoint/environment identity is mocked only here.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import random
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import patch

import feature_bundle as bundle


class Config(dict[str, Any]):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class Model:
    def __init__(self, torch: Any, configs: Config) -> None:
        self.configs = configs
        self.N_cycle = 10
        self.N_model_seed = 1
        self.enable_diffusion_shared_vars_cache = True
        self.enable_efficient_fusion = True
        self.train_confidence_only = False
        self.diffusion_batch_size = 1
        self.c_s, self.c_z, self.c_s_inputs = 384, 128, 449
        self.inference_noise_scheduler = SimpleNamespace(
            sigma_data=16.0, s_max=160.0, s_min=4e-4, rho=7.0
        )
        self.diffusion_module = SimpleNamespace(sigma_data=16.0)
        self.weight = torch.ones(2)

    def named_parameters(self) -> Iterator[tuple[str, Any]]:
        yield "test_weight", self.weight


class FakeCUDA:
    def __init__(self, torch: Any) -> None:
        self.states = [torch.arange(48, dtype=torch.uint8), torch.arange(48, dtype=torch.uint8) + 3]
        self.fail_once = False

    def is_initialized(self) -> bool:
        return True

    def device_count(self) -> int:
        return len(self.states)

    def get_rng_state_all(self) -> list[Any]:
        return [value.clone() for value in self.states]

    def set_rng_state_all(self, states: list[Any]) -> None:
        self.states[0] = states[0].clone()
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("injected final RNG assignment failure")
        self.states = [value.clone() for value in states]


class TorchProxy:
    def __init__(self, torch: Any, cuda: FakeCUDA) -> None:
        self.original = torch
        self.cuda = cuda

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)


class FeatureBundleSerialization(unittest.TestCase):
    torch: ClassVar[Any]
    np: ClassVar[Any]

    @classmethod
    def setUpClass(cls) -> None:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' before this CPU-only test")
        cls.torch = importlib.import_module("torch")
        cls.np = importlib.import_module("numpy")
        if cls.torch.cuda.is_initialized():
            raise RuntimeError("CPU-only test must start without initialized CUDA")

    def setUp(self) -> None:
        self.real_states = (
            random.getstate(),
            self.np.random.get_state(),
            self.torch.get_rng_state(),
        )
        self.addCleanup(self.restore_real_states)
        self.cuda = FakeCUDA(self.torch)
        self.proxy = TorchProxy(self.torch, self.cuda)
        self.environment: dict[str, Any] = {"fixture": "CPU serialization only"}
        configs = Config(inference_dropout=False, dtype="bf16", sample_diffusion={"N_sample": 1})
        self.runner = SimpleNamespace(
            configs=configs,
            model=Model(self.torch, copy.deepcopy(configs)),
            device=self.torch.device("cuda:0"),
        )
        self.temporary = tempfile.TemporaryDirectory(prefix="nucleo-feature-serialization-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "bundle"
        original_import = importlib.import_module

        def fixture_import(name: str, package: str | None = None) -> Any:
            return self.proxy if name == "torch" else original_import(name, package)

        self.enterContext(
            patch.object(bundle, "importlib", SimpleNamespace(import_module=fixture_import))
        )
        self.enterContext(
            patch.object(
                bundle, "runner_identity", return_value={"fixture": "mock original runner"}
            )
        )
        self.enterContext(
            patch.object(bundle, "checkpoint_identity", return_value=bundle.CHECKPOINT_SHA)
        )
        self.enterContext(
            patch.object(
                bundle, "numerical_environment", side_effect=lambda *_: dict(self.environment)
            )
        )

    def restore_real_states(self) -> None:
        random.setstate(self.real_states[0])
        self.np.random.set_state(self.real_states[1])
        self.torch.set_rng_state(self.real_states[2])
        self.assertFalse(self.torch.cuda.is_initialized())

    def data(self) -> dict[str, Any]:
        base = self.torch.arange(32, dtype=self.torch.float32).reshape(4, 8)
        shared: list[Any] = [None, True, 7, -0.0, "rna"]
        features = {
            "base": base,
            "same_tensor": base,
            "strided": base[:, 1::2],
            "transpose": base.T,
            "empty_a": self.torch.empty(0),
            "empty_b": self.torch.empty(0),
            "shared_a": shared,
            "shared_b": shared,
            "tuple": (False, 3.5),
        }
        return {
            "input_feature_dict": features,
            "N_token": self.torch.tensor([4]),
            "sample_name": "synthetic_serialization_fixture",
            "entity_poly_type": {"1": "polyribonucleotide"},
        }

    def capture(self) -> tuple[dict[str, Any], str, dict[str, Any]]:
        data = self.data()
        state = bundle.rng_snapshot(self.proxy, self.np)
        bundle.capture_runner_inputs(self.runner, data, self.directory)
        self.assertTrue(
            bundle.same_rng(state, bundle.rng_snapshot(self.proxy, self.np), self.proxy)
        )
        return data, bundle.digest(self.directory / "manifest.json"), state

    def load(self, manifest_sha: str) -> dict[str, Any]:
        return bundle.load_for_original_replay(
            self.runner, self.directory, expected_manifest_sha256=manifest_sha
        )

    def assert_rng_unchanged(self, expected: dict[str, Any]) -> None:
        self.assertTrue(
            bundle.same_rng(expected, bundle.rng_snapshot(self.proxy, self.np), self.proxy)
        )

    def test_round_trip_values_views_and_aliases(self) -> None:
        data, manifest_sha, state = self.capture()
        original_inventory = bundle.feature_inventory(data)
        loaded = self.load(manifest_sha)
        self.assertEqual(bundle.feature_inventory(loaded), original_inventory)
        features = loaded["input_feature_dict"]
        self.assertIs(features["base"], features["same_tensor"])
        self.assertIs(features["shared_a"], features["shared_b"])
        self.assertIsInstance(features["tuple"], tuple)
        for name in ("strided", "transpose"):
            self.assertFalse(features[name].is_contiguous())
            self.assertEqual(
                features[name].untyped_storage()._cdata, features["base"].untyped_storage()._cdata
            )
            self.assertEqual(features[name].stride(), data["input_feature_dict"][name].stride())
            self.assertEqual(
                features[name].storage_offset(), data["input_feature_dict"][name].storage_offset()
            )
        self.assertEqual(features["empty_a"].data_ptr(), 0)
        self.assertEqual(features["empty_b"].data_ptr(), 0)
        self.assertNotEqual(
            features["empty_a"].untyped_storage()._cdata,
            features["empty_b"].untyped_storage()._cdata,
        )
        self.assertIsNot(features["base"], data["input_feature_dict"]["base"])
        self.assert_rng_unchanged(state)

    def test_scalar_container_and_alias_inventory_is_discriminating(self) -> None:
        inventory = bundle.feature_inventory({"a": [1, -0.0]})
        for changed in ({"a": [True, -0.0]}, {"a": [1, 0.0]}, {"a": (1, -0.0)}):
            self.assertNotEqual(bundle.feature_inventory(changed), inventory)
        self.assertNotEqual(
            bundle.feature_inventory({"a": 1, "b": 2}), bundle.feature_inventory({"b": 2, "a": 1})
        )
        shared: list[Any] = [1]
        self.assertNotEqual(
            bundle.feature_inventory({"a": shared, "b": shared}),
            bundle.feature_inventory({"a": [1], "b": [1]}),
        )
        cyclic: list[Any] = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(RuntimeError, "Cyclic data"):
            bundle.feature_inventory({"a": cyclic})

    def test_manifest_pin_rejection_preserves_rng(self) -> None:
        _, manifest_sha, state = self.capture()
        path = self.directory / "manifest.json"
        record = json.loads(path.read_text())
        record["boundary"] = "altered"
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(RuntimeError, "independently frozen SHA256"):
            self.load(manifest_sha)
        self.assert_rng_unchanged(state)

    def test_runner_and_model_configs_cached_values_and_environment_reject(self) -> None:
        _, manifest_sha, state = self.capture()
        for config in (self.runner.configs, self.runner.model.configs):
            with self.subTest(config="runner" if config is self.runner.configs else "model"):
                config["sample_diffusion"]["N_sample"] = 2
                with self.assertRaisesRegex(
                    RuntimeError, "Effective runner/model identity changed"
                ):
                    self.load(manifest_sha)
                config["sample_diffusion"]["N_sample"] = 1
                self.assert_rng_unchanged(state)
        self.runner.model.N_cycle = 11
        with self.assertRaisesRegex(RuntimeError, "Effective runner/model identity changed"):
            self.load(manifest_sha)
        self.runner.model.N_cycle = 10
        self.environment["fixture"] = "changed environment"
        with self.assertRaisesRegex(RuntimeError, "Numerical environment changed"):
            self.load(manifest_sha)
        self.assert_rng_unchanged(state)

    def test_scalar_payload_change_rejects_even_with_updated_payload_hash(self) -> None:
        _, _, state = self.capture()
        path = self.directory / "features.pt"
        saved = self.torch.load(path, map_location="cpu", weights_only=True)
        saved["data"]["sample_name"] = "changed scalar"
        self.torch.save(saved, path)
        manifest = self.directory / "manifest.json"
        record = json.loads(manifest.read_text())
        record.update(bundle_sha256=bundle.digest(path), bundle_bytes=path.stat().st_size)
        manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(RuntimeError, "Data values/layout/aliases changed"):
            self.load(bundle.digest(manifest))
        self.assert_rng_unchanged(state)

    def test_all_rng_rollback_after_partial_assignment_and_success(self) -> None:
        _, manifest_sha, captured = self.capture()
        random.random()
        self.np.random.random()
        self.torch.rand(1)
        self.cuda.states[0].add_(1)
        self.cuda.states[1].add_(2)
        before = bundle.rng_snapshot(self.proxy, self.np)
        self.assertFalse(bundle.same_rng(captured, before, self.proxy))
        self.cuda.fail_once = True
        with self.assertRaisesRegex(RuntimeError, "injected final RNG assignment failure"):
            self.load(manifest_sha)
        self.assert_rng_unchanged(before)
        self.load(manifest_sha)
        self.assert_rng_unchanged(captured)


if __name__ == "__main__":
    unittest.main()
