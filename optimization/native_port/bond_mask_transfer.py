"""Instance-local original inference transfer with exactly one tensor kept on CPU."""

from __future__ import annotations

import functools
import hashlib
import inspect
from pathlib import Path
import types
from typing import Any

RUNNER_SHA = "e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8"
TORCH_UTILS_SHA = "13276ef151a6a1f9d0b7356ec799171cc9a8151d846f4805761dc6e4b37e90cf"
MODEL_SHA = "7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d"
TARGET = ("input_feature_dict", "bond_mask")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _pin(obj: Any, expected: str) -> Path:
    path = Path(inspect.getfile(obj)).resolve()
    _require(
        hashlib.sha256(path.read_bytes()).hexdigest() == expected,
        "Original source differs: " + str(path),
    )
    return path


def _validate_input(data: Any, torch: Any) -> Any:
    """Metadata-only, before mutation: reject every other alias to retained storage."""
    _require(type(data) is dict, "Require a plain original data dictionary")
    features = data.get(TARGET[0])
    _require(type(features) is dict, "Require original input_feature_dict")
    bond = features.get(TARGET[1])
    _require(type(bond) is torch.Tensor, "Require an ordinary bond_mask tensor")
    _require(bond.device.type == "cpu", "bond_mask must start on CPU")
    _require(
        bond.dtype == torch.int64
        and bond.ndim == 2
        and bond.shape[0] == bond.shape[1]
        and bond.shape[0] > 0,
        "Require a nonempty square int64 bond_mask",
    )
    _require(
        bond.layout == torch.strided and not bond.requires_grad,
        "Require a strided inference bond_mask",
    )
    storage = bond.untyped_storage()
    storage_id = int(storage._cdata)
    first, last = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
    active: set[int] = set()

    def visit(value: Any, path: tuple[Any, ...]) -> None:
        if isinstance(value, torch.Tensor):
            if path == TARGET:
                return
            if value.device.type != "cpu" or value.layout != torch.strided:
                return
            other = value.untyped_storage()
            same = int(other._cdata) == storage_id
            overlap = (
                other.nbytes() > 0
                and first < other.data_ptr() + other.nbytes()
                and other.data_ptr() < last
            )
            _require(not (same or overlap), f"bond_mask storage alias at {path}")
        elif isinstance(value, (dict, list, tuple)):
            key = id(value)
            _require(
                key not in active,
                "Cyclic data is outside the original transfer contract",
            )
            active.add(key)
            children = value.items() if isinstance(value, dict) else enumerate(value)
            for name, child in children:
                visit(child, (*path, name))
            active.remove(key)

    visit(data, ())
    return bond


def _move(data: Any, device: Any, torch: Any, path: tuple[Any, ...] = ()) -> Any:
    """Same dict-only recursion/order/reassignment as pinned to_device; one skip."""
    if isinstance(data, dict):
        for key, value in data.items():
            child = (*path, key)
            if child == TARGET:
                continue
            if isinstance(value, dict):
                _move(value, device, torch, child)
            elif isinstance(value, torch.Tensor):
                data[key] = data[key].to(device)
    elif isinstance(data, torch.Tensor):
        data = data.to(device)
    else:
        raise Exception(f"type {type(data)} not supported")
    return data


class KeepBondMaskCPU:
    """Scoped specialization of one original runner instance, with no model patch."""

    def __init__(self, runner: Any) -> None:
        _require(
            type(runner).__name__ == "NucleoInferenceRunner",
            "Require the original inference runner",
        )
        _require(
            "predict" not in vars(runner), "An instance predict adapter already exists"
        )
        self.runner = runner
        runner_path = _pin(type(runner), RUNNER_SHA)
        _require(
            type(runner.model).__name__ == "Nucleo", "Require the original Nucleo model"
        )
        model_path = _pin(type(runner.model), MODEL_SHA)
        _require(
            model_path == runner_path.parent.parent / "nucleo/model/nucleo.py",
            "Mixed source checkouts",
        )
        _require(
            not any(module.training for module in runner.model.modules()),
            "Only original eval inference is supported",
        )
        _require(
            not getattr(runner.configs, "inference_dropout", False),
            "Dropout inference is outside this pilot",
        )
        self.original = runner.predict
        self.original_class_method = type(runner).predict
        raw = inspect.unwrap(self.original_class_method)
        _require(
            Path(inspect.getfile(raw)).resolve() == runner_path,
            "Original predict implementation replaced",
        )
        original_transfer = raw.__globals__["to_device"]
        transfer_path = _pin(original_transfer, TORCH_UTILS_SHA)
        _require(
            transfer_path == runner_path.parent.parent / "nucleo/utils/torch_utils.py",
            "Mixed transfer checkout",
        )
        self.torch = raw.__globals__["torch"]
        _require(
            original_transfer.__globals__["torch"] is self.torch, "Mixed Torch modules"
        )
        self.active = False
        self.calls = 0
        self.last: dict[str, Any] | None = None
        namespace = raw.__globals__.copy()
        namespace["to_device"] = self._transfer
        cloned = types.FunctionType(
            raw.__code__, namespace, raw.__name__, raw.__defaults__, raw.__closure__
        )
        cloned.__kwdefaults__ = raw.__kwdefaults__
        functools.update_wrapper(cloned, raw)
        _require(cloned.__code__ is raw.__code__, "Predict body must remain identical")
        self.method = types.MethodType(self.torch.no_grad()(cloned), runner)

    def _transfer(self, data: Any, device: Any) -> Any:
        self.validate()
        bond = _validate_input(data, self.torch)
        storage = bond.untyped_storage()
        before = (int(storage._cdata), storage.data_ptr(), storage.nbytes())
        result = _move(data, device, self.torch)
        _require(
            result is data and result[TARGET[0]][TARGET[1]] is bond,
            "Retained object changed",
        )
        storage = bond.untyped_storage()
        _require(
            before == (int(storage._cdata), storage.data_ptr(), storage.nbytes())
            and bond.device.type == "cpu",
            "Retained storage changed",
        )
        self.calls += 1
        self.last = {
            "path": list(TARGET),
            "shape": list(bond.shape),
            "dtype": str(bond.dtype),
            "device": "cpu",
            "logical_bytes": int(bond.numel() * bond.element_size()),
            "storage_bytes": int(storage.nbytes()),
            "storage_identity": int(storage._cdata),
            "data_ptr": int(storage.data_ptr()),
        }
        return result

    def validate(self) -> None:
        _require(self.active, "Transfer adapter is not active")
        _require(
            vars(self.runner).get("predict") is self.method, "Instance adapter changed"
        )
        _require(
            type(self.runner).predict is self.original_class_method,
            "Runner class changed",
        )
        _require(
            not any(module.training for module in self.runner.model.modules()),
            "Training is outside the inference adapter",
        )
        _require(
            not getattr(self.runner.configs, "inference_dropout", False),
            "Dropout inference is outside this pilot",
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "calls": self.calls,
            "retained": self.last,
            "source_sha256": {
                "runner": RUNNER_SHA,
                "torch_utils": TORCH_UTILS_SHA,
                "model": MODEL_SHA,
            },
            "predict_body_unchanged": True,
            "global_functions_changed": False,
            "activation_cache": False,
        }

    def __enter__(self) -> KeepBondMaskCPU:
        _require(
            not self.active and "predict" not in vars(self.runner),
            "Adapter already installed",
        )
        self.runner.predict = self.method
        self.active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if vars(self.runner).get("predict") is self.method:
            del self.runner.predict
        else:
            self.active = False
            raise RuntimeError("Instance predict changed while adapter was active")
        self.active = False
        _require(
            self.runner.predict == self.original,
            "Original bound method did not restore",
        )
