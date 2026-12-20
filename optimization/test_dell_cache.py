"""CPU-only tests of admission, call isolation and the full-prediction harness."""

from __future__ import annotations

import ast
import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent
CYCLES = ROOT / "cycles"
sys.path.insert(0, str(ROOT.parent))
from nucleo.model import dell_cache as cache  # noqa: E402


class Scope(unittest.TestCase):
    def setUp(self) -> None:
        self.cuda = MagicMock()
        self.cuda.get_device_name.return_value = "NVIDIA GeForce RTX 4050 Laptop GPU"
        self.cuda.mem_get_info.return_value = (2 << 30, 6 << 30)
        self.torch = SimpleNamespace(cuda=self.cuda, is_grad_enabled=lambda: False)
        block = SimpleNamespace(n_blocks=3, n_heads=4, n_queries=32, n_keys=128)
        atom = SimpleNamespace(atom_transformer=block)
        self.net = SimpleNamespace(
            training=False,
            atom_attention_encoder=atom,
            atom_attention_decoder=atom,
            diffusion_transformer=SimpleNamespace(n_blocks=24, n_heads=16),
        )
        self.inputs: dict[str, Any] = dict(
            denoise_net=self.net,
            pair_z=SimpleNamespace(
                is_cuda=True, device="cuda:0", shape=(128, 128, 128)
            ),
            p_lm=object(),
            c_l=object(),
            inplace_safe=True,
            N_sample=1,
            enable_efficient_fusion=True,
            input_feature_dict=dict(
                atom_to_token_idx=SimpleNamespace(ndim=1, numel=lambda: 2745)
            ),
        )

    def test_fallback(self) -> None:
        self.assertTrue(cache.eligible(self.inputs, self.torch))
        for key, value in (
            ("N_sample", 2),
            ("inplace_safe", False),
            ("enable_efficient_fusion", False),
            ("c_l", None),
            ("p_lm", None),
            ("pair_z", None),
            ("input_feature_dict", {}),
            ("denoise_net", None),
        ):
            self.assertFalse(
                cache.eligible({**self.inputs, key: value}, self.torch), key
            )
        self.assertFalse(
            cache.eligible(self.inputs, SimpleNamespace(is_grad_enabled=lambda: True))
        )
        self.net.training = True
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        self.net.training = False
        self.net.diffusion_transformer.n_blocks = 48
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        self.net.diffusion_transformer.n_blocks = 24
        self.inputs["pair_z"].shape = (256, 256, 128)
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        self.inputs["pair_z"].shape = (128, 128, 128)
        self.inputs["input_feature_dict"]["atom_to_token_idx"].numel = lambda: 2817
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        self.inputs["input_feature_dict"]["atom_to_token_idx"].numel = lambda: 2745
        self.inputs["input_feature_dict"]["atom_template_d_lm"] = object()
        self.assertFalse(cache.eligible(self.inputs, self.torch))

    def test_memory(self) -> None:
        cuda = self.cuda
        cuda.get_device_name.return_value = "other"
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        cuda.mem_get_info.assert_not_called()
        cuda.get_device_name.return_value = "RTX 4050"
        low, ok = (1 << 30, 6 << 30), (2 << 30, 6 << 30)
        cuda.mem_get_info.return_value = low
        cuda.memory_reserved.return_value = 2 << 30
        cuda.memory_allocated.return_value = 2 << 30
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        cuda.empty_cache.assert_not_called()
        cuda.memory_reserved.return_value = 4 << 30
        self.assertFalse(cache.eligible(self.inputs, self.torch))
        cuda.empty_cache.assert_called_once()
        cuda.mem_get_info.side_effect = [low, ok]
        self.assertTrue(cache.eligible(self.inputs, self.torch))

    def test_scope(self) -> None:
        with (
            patch.dict(sys.modules, torch=self.torch),
            patch.dict(os.environ, NUCLEO_DELL_CACHE="0"),
        ):
            with cache.sampling_cache(self.inputs, enabled=True):
                self.assertIsNone(cache.active_cache.get())
            os.environ["NUCLEO_DELL_CACHE"] = "1"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with cache.sampling_cache(self.inputs, enabled=True):
                    active = cache.active_cache.get()
                    assert active is not None
                    active[self] = object()
                    with cache.sampling_cache(self.inputs, enabled=False):
                        self.assertIsNone(cache.active_cache.get())
                    self.assertIs(cache.active_cache.get(), active)
                    raise RuntimeError("interrupted")
            self.assertIsNone(cache.active_cache.get())
            self.assertEqual(active, {})
            with cache.sampling_cache(self.inputs, enabled=True):
                self.assertEqual(cache.active_cache.get(), {})
                self.assertIsNot(cache.active_cache.get(), active)


class Harness(unittest.TestCase):
    def test_sampler_name_and_timer(self) -> None:
        module = runpy.run_path(str(CYCLES / "c42/repeat.py"))
        code = module["worker"]()
        scope: dict[str, Any] = {
            "__file__": str(CYCLES / "c42/repeat.py"),
            "__name__": "overlay",
        }
        exec(compile(code, "worker", "exec"), scope)
        self.assertIn("scope, methods_only,", code)
        self.assertIn("methods_only[method]", code)
        source = module["timed"](
            scope["program"]((CYCLES / "c20/compare_transfer.py").read_text())
        )
        compile(source, "run", "exec")
        self.assertLess(
            source.index("reset_outputs_equal"), source.index("measure.benchmark")
        )
        self.assertNotIn("KeepBondMaskCPU", source)
        # Confirm all modified methods are loaded by the comparison worker.
        for name, (_, _, classes) in scope["START"].items():
            tree = ast.parse(
                (ROOT.parent / (name.replace(".", "/") + ".py")).read_text()
            )
            for cls, expected in classes.items():
                (owner,) = [
                    n
                    for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == cls
                ]
                self.assertTrue(
                    expected
                    <= {n.name for n in owner.body if isinstance(n, ast.FunctionDef)}
                )


if __name__ == "__main__":
    unittest.main()
