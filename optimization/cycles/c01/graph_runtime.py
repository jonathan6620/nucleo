"""Fixed-buffer CUDA graph candidate for deterministic native inference only.

The operation receives owned tensors and the actual non-default CUDA stream
handle. It must enqueue all work on that stream, mutate only owned buffers,
return None, and use fixed shapes, precision, weights, and control flow. Native
initialization and scratch allocation belong before capture. Sampling, input
copies, the Nucleo fused LayerNorm reference, and diagnostics stay outside it.

No GPU correctness or performance result is implied by this runtime.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType
from typing import TypeAlias

import torch

TensorBuffers: TypeAlias = Mapping[str, torch.Tensor]
GraphOperation: TypeAlias = Callable[[TensorBuffers, int], None]
ResourceProbe: TypeAlias = Callable[[], Hashable]

_BUILD_LOCK = Lock()


@dataclass(frozen=True)
class GraphBuildTiming:
    """Host times; warmup/total include resets, capture/priming exclude them."""

    warmup_ms: float
    capture_ms: float
    first_replay_ms: float
    total_ms: float
    warmup_iterations: int


@dataclass(frozen=True)
class ReplayTiming:
    """One replay, excluding input copies, validation, and prior stream work."""

    gpu_ms: float
    synchronized_wall_ms: float


@dataclass(frozen=True)
class _BufferSpec:
    pointer: int
    storage_pointer: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def of(cls, value: torch.Tensor) -> _BufferSpec:
        return cls(
            value.data_ptr(),
            value.untyped_storage().data_ptr(),
            tuple(value.shape),
            tuple(value.stride()),
            value.dtype,
            value.device,
        )


def compose_native_stack(operations: Sequence[GraphOperation]) -> GraphOperation:
    """Retain and run preinitialized operations in a fixed, serial order.

    Each operation must satisfy GraphOperation's contract. Repeated Native
    instances loaded from one shared object do not provide independent weights:
    the existing ABI has process-global weights, cuBLAS state, and scratch.
    """
    steps = tuple(operations)
    if not steps:
        raise ValueError("A native stack needs at least one operation")

    def stack(buffers: TensorBuffers, stream_handle: int) -> None:
        for operation in steps:
            operation(buffers, stream_handle)

    return stack


class CudaGraphRuntime:
    """Own one graph for a fixed deterministic operation and tensor layout.

    Call build with pristine CUDA input tensors, then reset_inputs before each
    replay (build leaves one reset ready). Sources must not alias owned storage.
    New values are copied without dtype conversion. Returned tensors are views
    of the runtime's persistent buffers and are overwritten by the next reset
    or replay; clone any output that must survive that point.

    Calls are serial and not thread-safe. The caller's current stream must have
    waited for any other input producers and output consumers. Dependencies in
    both directions are added automatically. Retain this runtime until all work
    completes and call close before releasing or reinitializing native owners.
    resources retains native modules/libraries/weights that tensors cannot own.

    resource_probe optionally returns immutable CPU metadata (for example native
    scratch bytes plus a configuration revision). It is checked outside capture
    and timing. It cannot replace the caller's obligation to keep all native
    addresses, weights, settings, and scratch pools unchanged for graph life.
    """

    def __init__(
        self,
        operation: GraphOperation,
        buffers: TensorBuffers,
        *,
        input_names: Sequence[str],
        resources: Sequence[object] = (),
        resource_probe: ResourceProbe | None = None,
    ) -> None:
        owned = dict(buffers)
        names = tuple(input_names)
        if not owned or not names or len(set(names)) != len(names):
            raise ValueError("Provide owned buffers and unique, nonempty input names")
        if not set(names) <= owned.keys():
            raise ValueError("Every input name must identify an owned buffer")
        self.device = next(iter(owned.values())).device
        for name, value in owned.items():
            if (
                value.device.type != "cuda"
                or value.device != self.device
                or value.layout != torch.strided
                or value.numel() == 0
                or value.requires_grad
            ):
                raise ValueError(f"{name}: expected a nonempty inference CUDA buffer")
        self._buffers: TensorBuffers = MappingProxyType(owned)
        self._specs = {name: _BufferSpec.of(value) for name, value in owned.items()}
        self._input_names = names
        self._operation = operation
        self._resources = tuple(resources)
        self._probe = resource_probe
        self._resource_token: Hashable | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._closed = False
        self._build_attempted = False
        self._inputs_ready = False
        self.build_timing: GraphBuildTiming | None = None
        self._stream = torch.cuda.Stream(device=self.device)
        if int(self._stream.cuda_stream) in (0, 1, 2):
            raise RuntimeError("Capture requires an actual non-default stream handle")
        self._begin = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        for value in owned.values():
            value.record_stream(self._stream)

    @property
    def buffers(self) -> TensorBuffers:
        """Persistent outputs/inputs; do not replace or resize their storage."""
        return self._buffers

    @property
    def stream_handle(self) -> int:
        return int(self._stream.cuda_stream)

    def _check_buffers(self) -> None:
        if self._closed:
            raise RuntimeError("This runtime is closed")
        for name, value in self._buffers.items():
            if _BufferSpec.of(value) != self._specs[name]:
                raise RuntimeError(f"{name}: owned storage or layout changed; rebuild")
        if self._graph is not None and self._probe is not None:
            if self._probe() != self._resource_token:
                raise RuntimeError(
                    "Native resources changed; discard and rebuild the graph"
                )

    def _check_inputs(self, inputs: TensorBuffers) -> None:
        if set(inputs) != set(self._input_names):
            raise ValueError(f"Expected exactly these input keys: {self._input_names}")
        owned_storage = {spec.storage_pointer for spec in self._specs.values()}
        for name in self._input_names:
            source, target = inputs[name], self._buffers[name]
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
                or source.layout != torch.strided
            ):
                raise ValueError(
                    f"{name}: input shape, dtype, device, or layout differs"
                )
            if source.untyped_storage().data_ptr() in owned_storage:
                raise ValueError(f"{name}: reset source aliases graph-owned storage")

    def _copy_inputs(self, inputs: TensorBuffers) -> None:
        # Caller has already established producer -> graph-stream dependencies.
        with torch.cuda.stream(self._stream), torch.inference_mode():
            for name in self._input_names:
                self._buffers[name].copy_(inputs[name], non_blocking=True)
                inputs[name].record_stream(self._stream)

    def _handoff(self, caller: torch.cuda.Stream) -> None:
        caller.wait_stream(self._stream)
        for value in self._buffers.values():
            value.record_stream(caller)

    def build(self, inputs: TensorBuffers, *, warmup: int = 3) -> GraphBuildTiming:
        """Warm the complete operation, capture once, then prime one replay.

        No other CUDA work may run in this process during capture. Default CPU
        and device CUDA torch RNGs plus Python random are checked around build;
        changed state is an error, never restored. Other RNGs are prohibited by
        the callable contract. Preparation must not call native_init in capture.
        A failed build cannot be retried on this runtime and never falls back.
        """
        self._check_buffers()
        self._check_inputs(inputs)
        if self._build_attempted:
            raise RuntimeError("Build once per runtime; create a new one to rebuild")
        if warmup < 2:
            raise ValueError("At least two complete warmup iterations are required")
        if not _BUILD_LOCK.acquire(blocking=False):
            raise RuntimeError("Another graph build is already in progress")
        self._build_attempted = True
        try:
            return self._build(inputs, warmup)
        finally:
            _BUILD_LOCK.release()

    def _build(self, inputs: TensorBuffers, warmup: int) -> GraphBuildTiming:
        started = time.perf_counter()
        caller = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(caller)
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device)
        python_rng = random.getstate()
        previous_token: Hashable | None = None
        warmup_started = time.perf_counter()
        with torch.inference_mode(), torch.cuda.stream(self._stream):
            for iteration in range(warmup):
                self._copy_inputs(inputs)
                self._operation(self._buffers, self.stream_handle)
                self._stream.synchronize()
                self._check_buffers()
                if self._probe is not None:
                    token = self._probe()
                    if iteration == warmup - 1 and token != previous_token:
                        raise RuntimeError("Native resources still change after warmup")
                    previous_token = token
            warmup_ms = (time.perf_counter() - warmup_started) * 1000
            self._resource_token = previous_token
            self._check_buffers()
            # Materialize timing events and reset inputs before capture/timing.
            self._begin.record(self._stream)
            self._end.record(self._stream)
            self._copy_inputs(inputs)
            self._stream.synchronize()
            capture_started = time.perf_counter()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph, stream=self._stream, capture_error_mode="global"
            ):
                self._operation(self._buffers, self.stream_handle)
            capture_ms = (time.perf_counter() - capture_started) * 1000
            self._check_buffers()
            if self._probe is not None and self._probe() != self._resource_token:
                graph.reset()
                raise RuntimeError("Native resources changed during capture")
            self._copy_inputs(inputs)
            self._stream.synchronize()
            first_started = time.perf_counter()
            graph.replay()
            self._stream.synchronize()
            first_replay_ms = (time.perf_counter() - first_started) * 1000
            self._copy_inputs(inputs)
            self._stream.synchronize()
        if (
            not torch.equal(cpu_rng, torch.get_rng_state())
            or not torch.equal(cuda_rng, torch.cuda.get_rng_state(self.device))
            or python_rng != random.getstate()
        ):
            graph.reset()
            raise RuntimeError(
                "Operation consumed RNG; capture only the deterministic block"
            )
        self._check_buffers()
        if self._probe is not None and self._probe() != self._resource_token:
            graph.reset()
            raise RuntimeError(
                "Native resources changed during capture or first replay"
            )
        self._graph = graph
        self._inputs_ready = True
        self._handoff(caller)
        result = GraphBuildTiming(
            warmup_ms=warmup_ms,
            capture_ms=capture_ms,
            first_replay_ms=first_replay_ms,
            total_ms=(time.perf_counter() - started) * 1000,
            warmup_iterations=warmup,
        )
        self.build_timing = result
        return result

    def reset_inputs(self, inputs: TensorBuffers) -> None:
        """Copy new values outside the graph; current-stream producers are waited."""
        self._check_buffers()
        if self._graph is None:
            raise RuntimeError("Build the graph before resetting replay inputs")
        self._check_inputs(inputs)
        caller = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(caller)
        self._copy_inputs(inputs)
        self._handoff(caller)
        self._inputs_ready = True

    def _prepare_replay(self) -> tuple[torch.cuda.CUDAGraph, torch.cuda.Stream]:
        self._check_buffers()
        if self._graph is None or not self._inputs_ready:
            raise RuntimeError("Build and reset_inputs before every replay")
        caller = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(caller)
        self._inputs_ready = False
        return self._graph, caller

    def replay(self) -> TensorBuffers:
        """Replay asynchronously; downstream work on the caller stream waits."""
        graph, caller = self._prepare_replay()
        with torch.cuda.stream(self._stream):
            graph.replay()
        self._handoff(caller)
        return self._buffers

    def timed_replay(self, inputs: TensorBuffers) -> ReplayTiming:
        """Reset, finish copies/prior work, then time one already-primed replay."""
        self.reset_inputs(inputs)
        graph, caller = self._prepare_replay()
        self._stream.synchronize()
        with torch.cuda.stream(self._stream):
            started = time.perf_counter()
            self._begin.record(self._stream)
            graph.replay()
            self._end.record(self._stream)
            self._end.synchronize()
            wall_ms = (time.perf_counter() - started) * 1000
        self._handoff(caller)
        return ReplayTiming(
            gpu_ms=self._begin.elapsed_time(self._end),
            synchronized_wall_ms=wall_ms,
        )

    def close(self) -> None:
        """Finish graph-stream work and destroy the graph before native teardown."""
        if self._closed:
            return
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._stream.synchronize()
        if self._graph is not None:
            self._graph.reset()
            self._graph = None
        self._inputs_ready = False
        self._closed = True

    def __enter__(self) -> CudaGraphRuntime:
        return self

    def __exit__(
        self, exception_type: object, exception: object, traceback: object
    ) -> None:
        self.close()
