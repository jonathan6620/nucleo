"""Scoped CUDA graph for the fixed original BF16 Pairformer inference program.

The caller owns ONE uninterrupted no_grad + BF16 autocast(cache_enabled=True)
scope. Build, every replay and close MUST all occur inside that same scope:
warm AMP cast tensors are external graph inputs, retained by the AMP cache.
This runtime is not safe to reuse after leaving or clearing that cache.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

Values = dict[str, torch.Tensor]
Operation = Callable[[Values], Values]


def tensor_token(value: torch.Tensor) -> tuple[Any, ...]:
    return (
        value.data_ptr(),
        value.untyped_storage().data_ptr(),
        tuple(value.shape),
        tuple(value.stride()),
        value.dtype,
        value.device,
    )


class ScopedGraph:
    """Retain stable inputs, outputs, weights, modules and graph-private storage.

    operation must be deterministic, enqueue only on the current stream and
    return the actual BF16 output tensors. It may allocate through Torch during
    capture, but must not initialize libraries, tune, synchronize or sample.
    reset is outside capture/timing. Each replay consumes exactly one reset.
    Calls are serial; the caller handles any other input producer/consumer
    streams before calling reset/replay. This wrapper adds caller/graph handoff.
    The caller validates cache/weight resource tokens before build and replay.
    """

    def __init__(
        self,
        operation: Operation,
        buffers: Values,
        *,
        owners: Sequence[object],
        resource_check: Callable[[], None],
    ) -> None:
        if set(buffers) != {"single", "pair"}:
            raise ValueError("Expected owned single and pair buffers")
        self.operation = operation
        self.buffers = dict(buffers)
        self.owners = tuple(owners)
        self.resource_check = resource_check
        self.device = buffers["single"].device
        for value in buffers.values():
            if (
                value.device != self.device
                or value.dtype != torch.bfloat16
                or value.requires_grad
            ):
                raise ValueError("Expected inference BF16 buffers on one CUDA device")
        if self.device.type != "cuda":
            raise ValueError("CUDA buffers required")
        self.stream = torch.cuda.Stream(device=self.device)
        if int(self.stream.cuda_stream) in (0, 1, 2):
            raise RuntimeError("Capture stream must be non-default")
        self.input_token = {
            key: tensor_token(value) for key, value in self.buffers.items()
        }
        self.output_token: dict[str, tuple[Any, ...]] = {}
        self.outputs: Values = {}
        self.graph: torch.cuda.CUDAGraph | None = None
        self.closed = False
        self.ready = False
        self.build_attempted = False
        for value in self.buffers.values():
            value.record_stream(self.stream)

    def validate(self) -> None:
        if self.closed:
            raise RuntimeError("Graph is closed")
        if torch.is_grad_enabled() or not torch.is_autocast_enabled("cuda"):
            raise RuntimeError(
                "Keep the original no_grad + outer CUDA autocast scope open"
            )
        if (
            torch.get_autocast_dtype("cuda") != torch.bfloat16
            or not torch.is_autocast_cache_enabled()
        ):
            raise RuntimeError("Expected the same warm BF16 autocast cache scope")
        if {
            key: tensor_token(value) for key, value in self.buffers.items()
        } != self.input_token:
            raise RuntimeError("Graph input addresses/layout changed")
        if (
            self.output_token
            and {key: tensor_token(value) for key, value in self.outputs.items()}
            != self.output_token
        ):
            raise RuntimeError("Graph output addresses/layout changed")

    def reset(self, sources: Mapping[str, torch.Tensor]) -> None:
        self.validate()
        if set(sources) != set(self.buffers):
            raise ValueError("Reset requires both single and pair inputs")
        owned = {value.untyped_storage().data_ptr() for value in self.buffers.values()}
        for name, source in sources.items():
            target = self.buffers[name]
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
            ):
                raise ValueError(f"Reset shape/dtype/device mismatch: {name}")
            if source.untyped_storage().data_ptr() in owned:
                raise ValueError("Reset source aliases graph input storage")
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for name, source in sources.items():
                self.buffers[name].copy_(source, non_blocking=True)
                source.record_stream(self.stream)
        caller.wait_stream(self.stream)
        self.ready = True

    def build(
        self, sources: Mapping[str, torch.Tensor], *, warmup: int = 3
    ) -> dict[str, Any]:
        self.validate()
        if self.build_attempted or warmup < 3:
            raise RuntimeError(
                "Build once, with at least three exact-shape side-stream warmups"
            )
        self.build_attempted = True
        self.resource_check()
        started = time.perf_counter()
        cpu_rng, gpu_rng, python_rng = (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
            random.getstate(),
        )
        warm_started = time.perf_counter()
        for _ in range(warmup):
            self.reset(sources)
            with torch.cuda.stream(self.stream):
                warm_outputs = self.operation(self.buffers)
            self.stream.synchronize()
            del warm_outputs
        warm_ms = (time.perf_counter() - warm_started) * 1000
        self.reset(sources)
        self.stream.synchronize()
        self.resource_check()
        self.graph = torch.cuda.CUDAGraph()
        capture_started = time.perf_counter()
        with torch.cuda.graph(
            self.graph, stream=self.stream, capture_error_mode="global"
        ):
            self.outputs = self.operation(self.buffers)
        self.stream.synchronize()
        capture_ms = (time.perf_counter() - capture_started) * 1000
        if set(self.outputs) != set(self.buffers):
            raise RuntimeError("Captured callable returned unexpected outputs")
        if any(value.dtype != torch.bfloat16 for value in self.outputs.values()):
            raise RuntimeError("Captured output stopped being BF16")
        self.output_token = {
            key: tensor_token(value) for key, value in self.outputs.items()
        }
        self.reset(sources)
        self.resource_check()
        prime_started = time.perf_counter()
        self.replay()
        self.stream.synchronize()
        prime_ms = (time.perf_counter() - prime_started) * 1000
        if not torch.equal(cpu_rng, torch.get_rng_state()) or not torch.equal(
            gpu_rng, torch.cuda.get_rng_state()
        ):
            raise RuntimeError("Deterministic graph build consumed Torch RNG state")
        if python_rng != random.getstate():
            raise RuntimeError("Deterministic graph build consumed Python RNG state")
        self.validate()
        return {
            "warmup_iterations": warmup,
            "warmup_ms": warm_ms,
            "capture_ms": capture_ms,
            "first_replay_ms": prime_ms,
            "total_ms": (time.perf_counter() - started) * 1000,
            "stream_handle": int(self.stream.cuda_stream),
            "scope": "separate from steady-state timing",
        }

    def replay(self) -> Values:
        # Resource/token validation belongs outside timing in the harness.
        if self.closed or self.graph is None or not self.ready:
            raise RuntimeError("Build and reset inputs before each replay")
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            self.graph.replay()
        caller.wait_stream(self.stream)
        self.ready = False
        return self.outputs

    def close(self) -> None:
        """Destroy capture BEFORE the owning outer autocast context exits."""
        if self.closed:
            return
        self.stream.synchronize()
        if self.graph is not None:
            self.graph.reset()
        self.outputs.clear()
        self.graph = None
        self.closed = True
        self.ready = False
