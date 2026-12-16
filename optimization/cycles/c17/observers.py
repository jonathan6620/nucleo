"""C17 source-observing Python profile hook; no original function/method mutation."""

from __future__ import annotations

import importlib
import inspect
import sys
from types import FrameType, TracebackType
from typing import Any

import torch

BOUNDARIES = ("input_ln", "gated_a", "gated_b", "contraction", "output_ln", "update", "residual")


class OriginalTaps:
    def __init__(self, n: int) -> None:
        ops = importlib.import_module("cuequivariance_ops_torch.triangle_multiplicative_update")
        norm = importlib.import_module("cuequivariance_ops_torch.fused_layer_norm_torch")
        self.inner = ops._tri_mul_update.__code__
        self.norm = norm.layer_norm_transpose.__code__
        self.n = n
        self.previous: Any = None
        self.active: int | None = None
        self.pending: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []
        self.callback = self.observe
        self.sources = {
            "inner": inspect.getfile(ops._tri_mul_update),
            "normalization": inspect.getfile(norm.layer_norm_transpose),
        }

    def cpu(self, tensor: torch.Tensor, channel_major: bool = False) -> torch.Tensor:
        if (
            tensor.dtype != torch.bfloat16
            or tensor.device.type != "cuda"
            or tensor.numel() != self.n * self.n * 128
        ):
            raise RuntimeError("C17 original boundary changed shape/dtype/device")
        value = tensor.detach().cpu()
        if channel_major:
            value = value.reshape(128, self.n, self.n).permute(1, 2, 0)
        return value.reshape(self.n, self.n, 128).contiguous()

    def observe(self, frame: FrameType, event: str, arg: Any) -> None:
        if self.previous is not None:
            self.previous(frame, event, arg)
        if frame.f_code is self.inner:
            if event == "call":
                if self.active is not None:
                    raise RuntimeError("C17 rejects nested original triangles")
                self.active = id(frame)
                self.pending = {"direction": frame.f_locals["direction"], "values": {}}
            elif event == "return":
                if self.active != id(frame):
                    raise RuntimeError("C17 original profile nesting changed")
                values = self.pending["values"]
                for name, local, major in (
                    ("input_ln", "x_in", False),
                    ("gated_a", "a", True),
                    ("gated_b", "b", True),
                    ("output_ln", "x_out", False),
                ):
                    values[name] = self.cpu(frame.f_locals[local], major)
                values["update"] = self.cpu(arg)
                if set(values) != set(BOUNDARIES[:-1]):
                    raise RuntimeError("C17 missed an original arithmetic boundary")
                self.records.append(self.pending)
                self.active, self.pending = None, {}
        elif (
            frame.f_code is self.norm
            and event == "call"
            and frame.f_back is not None
            and id(frame.f_back) == self.active
            and frame.f_locals["layout"] == "dbij->bijd"
        ):
            self.pending["values"]["contraction"] = self.cpu(frame.f_locals["x"], True)

    def __enter__(self) -> OriginalTaps:
        self.previous = sys.getprofile()
        sys.setprofile(self.callback)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        current = sys.getprofile()
        sys.setprofile(self.previous)
        if exc is None and (current != self.callback or self.active is not None):
            raise RuntimeError("C17 profile hook changed or missed triangle return")
