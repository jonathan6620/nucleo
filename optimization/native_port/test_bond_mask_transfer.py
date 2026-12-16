"""CPU-only transfer contract against the exact pinned original function bodies."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import functools
import hashlib
import json
from pathlib import Path
import sys
import types
from typing import Any, Mapping
import unittest
from unittest.mock import patch

from bond_mask_transfer import (
    KeepBondMaskCPU,
    TARGET,
    TORCH_UTILS_SHA,
    _move,
    _validate_input,
)

SOURCE = Path("/private/tmp/nucleo-cuda-review-20261216/nucleo")


class Storage:
    next_pointer = 4096

    def __init__(self, size: int) -> None:
        self.pointer = Storage.next_pointer
        Storage.next_pointer += max(size, 1) + 4096
        self._cdata = self.pointer + 17
        self.size = size

    def data_ptr(self) -> int:
        return self.pointer

    def nbytes(self) -> int:
        return self.size


class Tensor:
    calls: list[tuple[str, str, str]] = []

    def __init__(
        self,
        label: str,
        values: tuple[int, ...],
        shape: tuple[int, ...],
        *,
        device: str = "cpu",
        storage: Storage | None = None,
    ) -> None:
        self.label, self.values, self.shape = label, values, shape
        self.device = types.SimpleNamespace(type=device)
        self.dtype = "torch.int64"
        self.ndim = len(shape)
        self.layout = "strided"
        self.requires_grad = False
        self.storage = storage if storage is not None else Storage(len(values) * 8)

    def untyped_storage(self) -> Storage:
        return self.storage

    def numel(self) -> int:
        return len(self.values)

    def element_size(self) -> int:
        return 8

    def to(self, device: str) -> Tensor:
        Tensor.calls.append((self.label, self.device.type, device))
        return (
            self
            if self.device.type == device
            else Tensor(self.label, self.values, self.shape, device=device)
        )


class FakeTorch:
    Tensor = Tensor
    int64 = "torch.int64"
    strided = "strided"
    float32, float16, bfloat16 = "fp32", "fp16", "bf16"
    cuda = types.SimpleNamespace(is_available=lambda: False)

    @staticmethod
    def no_grad() -> Any:
        def decorate(function: Any) -> Any:
            @functools.wraps(function)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                return function(*args, **kwargs)

            return wrapped

        return decorate


def original_transfer() -> Any:
    path = SOURCE / "nucleo/utils/torch_utils.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TORCH_UTILS_SHA
    node = next(
        value
        for value in ast.parse(path.read_text()).body
        if isinstance(value, ast.FunctionDef) and value.name == "to_device"
    )
    namespace: dict[str, Any] = {"torch": FakeTorch}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace["to_device"]


def inputs() -> dict[str, Any]:
    repeated = Tensor("repeated", (5, 7), (2,))
    nested = {"shared": Tensor("shared", (13, 17), (2,))}
    return {
        "before": Tensor("before", (1,), (1,)),
        "input_feature_dict": {
            "first": repeated,
            "bond_mask": Tensor("bond", (0, 1, 1, 0), (2, 2)),
            "token_bonds": Tensor("token_bonds", (0, 1, 1, 0), (2, 2)),
            "nested": nested,
            "again": repeated,
            "ignored_list": [Tensor("ignored", (11,), (1,))],
            "scalar": "unchanged",
        },
        "same_nested": nested,
        "after": Tensor("after", (19,), (1,)),
    }


def describe(data: Any) -> str:
    groups: dict[int, int] = {}
    records = []

    def visit(value: Any, path: tuple[Any, ...]) -> None:
        if isinstance(value, (Tensor, dict, list, tuple)):
            identity = id(value)
            if identity in groups:
                records.append([list(path), "alias", groups[identity]])
                return
            group = groups.setdefault(identity, len(groups))
        else:
            records.append([list(path), "scalar", value])
            return
        if isinstance(value, Tensor):
            device = "target-exception" if path == TARGET else value.device.type
            records.append(
                [
                    list(path),
                    "tensor",
                    group,
                    list(value.values),
                    list(value.shape),
                    value.dtype,
                    device,
                ]
            )
        else:
            records.append([list(path), type(value).__name__, group])
            children = value.items() if isinstance(value, dict) else enumerate(value)
            for key, child in children:
                visit(child, (*path, key))

    visit(data, ())
    return json.dumps(records)


class ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        Tensor.calls = []

    def test_exact_order_mutation_and_alias_contract(self) -> None:
        reference, candidate = inputs(), inputs()
        retained = candidate["input_feature_dict"]["bond_mask"]
        original = original_transfer()
        self.assertIs(original(reference, "cuda"), reference)
        reference_calls = list(Tensor.calls)
        Tensor.calls = []
        _validate_input(candidate, FakeTorch)
        self.assertIs(_move(candidate, "cuda", FakeTorch), candidate)
        self.assertEqual(
            Tensor.calls, [row for row in reference_calls if row[0] != "bond"]
        )
        self.assertEqual(describe(reference), describe(candidate))
        self.assertIs(candidate["input_feature_dict"]["bond_mask"], retained)
        self.assertEqual(retained.device.type, "cpu")
        self.assertEqual(
            candidate["input_feature_dict"]["token_bonds"].device.type, "cuda"
        )
        self.assertIs(
            candidate["same_nested"], candidate["input_feature_dict"]["nested"]
        )
        self.assertIsNot(
            candidate["input_feature_dict"]["first"],
            candidate["input_feature_dict"]["again"],
        )

    def test_direct_view_and_ignored_list_aliases_reject_before_transfer(self) -> None:
        for kind in ("same", "view", "list", "container", "overlap"):
            with self.subTest(kind=kind):
                data = inputs()
                bond = data["input_feature_dict"]["bond_mask"]
                alias = (
                    bond
                    if kind != "view"
                    else Tensor("view", (1,), (1,), storage=bond.storage)
                )
                if kind == "container":
                    data["alias"] = data["input_feature_dict"]
                elif kind == "overlap":
                    alias = Tensor("overlap", (1,), (1,))
                    alias.storage.pointer = bond.storage.pointer + 8
                    data["alias"] = alias
                else:
                    data["alias"] = [alias] if kind == "list" else alias
                before = describe(data)
                with self.assertRaisesRegex(RuntimeError, "storage alias"):
                    _validate_input(data, FakeTorch)
                self.assertEqual(Tensor.calls, [])
                self.assertEqual(before, describe(data))

    def test_invalid_target_and_cycle_reject(self) -> None:
        data = inputs()
        data["input_feature_dict"]["bond_mask"].device.type = "cuda"
        with self.assertRaisesRegex(RuntimeError, "start on CPU"):
            _validate_input(data, FakeTorch)
        data = inputs()
        data["cycle"] = data
        with self.assertRaisesRegex(RuntimeError, "Cyclic"):
            _validate_input(data, FakeTorch)
        self.assertEqual(Tensor.calls, [])

    def test_instance_scope_identical_predict_body_and_restore_on_exception(
        self,
    ) -> None:
        runner_path = SOURCE / "runner/predict_rna.py"
        model_path = SOURCE / "nucleo/model/nucleo.py"
        transfer = original_transfer()
        runner_module = types.ModuleType("runner.predict_rna")
        runner_module.__file__ = str(runner_path)
        model_module = types.ModuleType("nucleo.model.nucleo")
        model_module.__file__ = str(model_path)
        cls = next(
            value
            for value in ast.parse(runner_path.read_text()).body
            if isinstance(value, ast.ClassDef) and value.name == "NucleoInferenceRunner"
        )
        node = next(
            value
            for value in cls.body
            if isinstance(value, ast.FunctionDef) and value.name == "predict"
        )
        namespace: dict[str, Any] = {
            "__name__": "runner.predict_rna",
            "torch": FakeTorch,
            "to_device": transfer,
            "Mapping": Mapping,
            "Any": Any,
            "nullcontext": nullcontext,
        }
        exec(
            compile(ast.Module(body=[node], type_ignores=[]), str(runner_path), "exec"),
            namespace,
        )
        runner_class = type(
            "NucleoInferenceRunner",
            (),
            {"__module__": "runner.predict_rna", "predict": namespace["predict"]},
        )
        model_class = type(
            "Nucleo",
            (),
            {
                "__module__": "nucleo.model.nucleo",
                "training": False,
                "modules": lambda self: [self, *getattr(self, "children", [])],
                "__call__": lambda self, **kwargs: (
                    {
                        "values": kwargs["input_feature_dict"]["first"].values,
                        "mode": kwargs["mode"],
                    },
                    None,
                    None,
                ),
            },
        )
        runner = runner_class()
        runner.configs = types.SimpleNamespace(dtype="fp32", inference_dropout=False)
        runner.device = "cuda"
        runner.model = model_class()
        another = runner_class()
        old_method = runner.predict
        with patch.dict(
            sys.modules,
            {"runner.predict_rna": runner_module, "nucleo.model.nucleo": model_module},
        ):
            adapter = KeepBondMaskCPU(runner)
            data = inputs()
            with self.assertRaisesRegex(ValueError, "deliberate"):
                with adapter:
                    result = runner.predict(data)
                    self.assertEqual(result, {"values": (5, 7), "mode": "inference"})
                    self.assertNotIn("predict", vars(another))
                    self.assertIs(namespace["to_device"], transfer)
                    self.assertEqual(
                        adapter.snapshot()["retained"]["logical_bytes"], 32
                    )
                    self.assertEqual(
                        data["input_feature_dict"]["bond_mask"].device.type, "cpu"
                    )
                    runner.model.children = [types.SimpleNamespace(training=True)]
                    calls_before = list(Tensor.calls)
                    with self.assertRaisesRegex(RuntimeError, "Training"):
                        runner.predict(inputs())
                    self.assertEqual(Tensor.calls, calls_before)
                    runner.model.children = []
                    runner.configs.inference_dropout = True
                    with self.assertRaisesRegex(RuntimeError, "Dropout"):
                        runner.predict(inputs())
                    self.assertEqual(Tensor.calls, calls_before)
                    runner.configs.inference_dropout = False
                    raise ValueError("deliberate")
            self.assertNotIn("predict", vars(runner))
            self.assertEqual(runner.predict, old_method)
            self.assertFalse(adapter.snapshot()["active"])


if __name__ == "__main__":
    unittest.main()
