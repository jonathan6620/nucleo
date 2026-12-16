# Cycle c01: deterministic native CUDA graph candidate

`graph_runtime.py` is a runtime candidate, not a GPU validation result. It does
not change trained weights, arithmetic precision, native stage order, model
settings, or tolerances. No speed or equivalence claim follows from its static
checks. The matched runner owns all GPU execution and scientific comparisons.

## Interface and callable contract

`CudaGraphRuntime(operation, buffers, input_names=..., resources=...,
resource_probe=...)` strongly retains its operation, named tensors, optional
native owners, stream, events, and graph. `buffers` is a read-only mapping of
tensor objects, not a copy of their storage. The callable has this signature:

```python
def operation(buffers: Mapping[str, torch.Tensor], stream_handle: int) -> None:
    ...
```

The caller supplies the full deterministic block or fixed stack. Every native
launch must receive `stream_handle` unchanged; PyTorch calls inside the callable
see that same stream as current. The callable must use fixed control flow,
shapes, layouts, weights, settings, and precision, and write into retained
buffers. Preallocate its scratch and outputs. Run `native_init`, weight loading,
device transfers, and any other initialization before `build`. Do not allocate
or free native device storage, synchronize, inspect GPU values on the CPU,
switch streams, sample randomness, or perform required Python side effects
inside the callable. Graph replay does not rerun that Python code.

The public methods are:

| Method | Effect |
| --- | --- |
| `build(inputs, warmup=3)` | Reset before each complete warmup, capture only the operation, prime one replay, then reset again; return separate build timings. |
| `reset_inputs(inputs)` | Validate exact input keys, shapes, dtype, and device; copy fresh values outside capture without casting. |
| `replay()` | Consume one prepared reset and enqueue the graph; return the owned buffers. |
| `timed_replay(inputs)` | Reset and finish copies/dependencies first; return GPU event time and synchronized host time for one already primed replay. |
| `close()` | Finish graph-stream work and destroy the graph before native-owner teardown. |

`build` leaves one prepared reset. Every later replay requires `reset_inputs`,
or use `timed_replay` with a new mapping. Sources cannot alias any graph-owned
storage. This prevents a reset from silently copying the previous output back
onto itself. Only input values may change; the graph's addresses and layouts
must remain fixed. Returned tensors are overwritten by subsequent resets or
replays. Clone outputs on the caller stream before retaining comparisons.

The wrapper adds caller-to-graph and graph-to-caller stream waits and records
tensor use on those streams. The caller must first join any additional producer
or consumer streams to its current stream. Keep calls serial. During capture,
the process must perform no unrelated CUDA work. Keep the runtime alive until
all output consumers finish; use its context manager or call `close` explicitly.

## Native integration

The existing C ABI already forwards its stream argument to both `STREAM` and
cuBLAS in [native_stage.cu](../../native_stage.cu). The
[resident wrapper](../../fp32_resident/stages.py) uses the current stream handle;
the [Dell probe](../../dell_xps/native_probe.py) shows the argument order. Use
the pinned library SHA-256
`89a420e95284c0ae4d8b676a1ad3358c2401a5f23ef10016fab708cab450b95c`.

The Nucleo reference fused LayerNorm launches on the legacy default stream.
Keep all reference execution on that stream and completely outside this
wrapper. This candidate captures only the native path on an actual dedicated
non-default stream. It never substitutes handle `1` for the capture handle.

Example integration with an already initialized native owner and preloaded,
matched input tensors (all setup is outside capture and replay timing):

```python
from graph_runtime import CudaGraphRuntime, TensorBuffers

# native, n, stop, fast, and tf32 are fixed by the matched runner.
# single0/pair0 are pristine CUDA tensors in the selected original precision.
# single storage is FP32 for this ABI; pair dtype follows the fixed native mode.
# Native ctypes signatures and native_init have already been configured.
owned = {
    "single": torch.empty_like(single0),
    "pair": torch.empty_like(pair0),
    "mask": mask,
    "seq": seq,
}

def operation(buffers: TensorBuffers, stream_handle: int) -> None:
    native.lib.native_run(
        buffers["pair"].data_ptr(),
        buffers["single"].data_ptr(),
        buffers["mask"].data_ptr(),
        buffers["seq"].data_ptr(),
        n, stop, int(fast), int(tf32), stream_handle,
    )

with CudaGraphRuntime(
    operation,
    owned,
    input_names=("single", "pair"),
    resources=(native,),
    resource_probe=lambda: int(native.lib.native_scratch_bytes()),
) as runtime:
    build_timing = runtime.build({"single": single0, "pair": pair0})
    runtime.replay()
    output0 = {name: runtime.buffers[name].clone() for name in ("single", "pair")}
    # single1/pair1 are a different valid input pair, with identical metadata.
    runtime.reset_inputs({"single": single1, "pair": pair1})
    runtime.replay()
    output1 = {name: runtime.buffers[name].clone() for name in ("single", "pair")}
    timing = runtime.timed_replay({"single": single0, "pair": pair0})
```

`compose_native_stack(operations)` retains a sequence of compatible callables
and invokes them in order on the same buffers and stream. Initialize and warm
the entire chosen depth before capture. The current native ABI has global
weights (`M`), cuBLAS state (`H`), scratch (`SCRATCH`), and precision flags.
Repeated `ctypes.CDLL` or `Native` instances using the same shared object do not
create distinct block weights. A real heterogeneous stack needs an appropriate
native owner/entrypoint with each original trained block's weights resident.
Composing repeated calls with one loaded block is not evidence of full-stack
model equivalence.

## Invalidation and limitations

Destroy every graph using a native owner **before** a change of token shape,
precision, checkpoint, block count, settings, or native scratch-pool growth.
Then initialize/warm/build a new runtime. Native scratch addresses must stay
stable for the entire graph lifetime. Do not run another shape or reinitialize
the same library while an old graph remains usable, even if owned tensor
metadata is unchanged. Do not run concurrent operations through the global
native library or share its scratch between concurrent graphs.

The optional resource probe runs outside capture and replay timing. Its final
two warmup observations must agree, and it must remain unchanged through
capture, priming, and replay preparation. A byte count detects growth but cannot
prove address stability, catch same-size reallocations, or detect replaced
weights. The owner must enforce those invariants; a probe can include its own
configuration revision. Buffer storage/layout changes raise errors. A failed
build cannot be retried on the same runtime, and there is no silent eager
fallback.

Build checks default torch CPU/device CUDA and Python random states, rejecting
consumption without restoring or freezing RNG. Custom generators, NumPy RNGs,
native RNGs, and data-dependent branches remain prohibited by contract. Keep the
sampler outside the deterministic callable and supply each newly sampled input
through `reset_inputs`. Build-time checks alone do not prove the contract.

`GraphBuildTiming` separates warmup, capture/instantiation, first replay, and
total setup host times. Warmup and total include resets. Capture and first
replay exclude resets. Replay timing excludes input resets, validation, prior
stream work, and graph construction; it includes event/launch/synchronization
overhead in the reported host time. Report setup cost independently and compare
against eager timings with the same boundaries. The runner must verify the
allocation/transfer trace and memory headroom; warmup is not a trace audit.

Before any claim, the matched runner should compare eager native and graphed
outputs from the same original real inputs and unchanged precision/tolerances,
then repeat with changed input values and with the original inputs again.
Compare to the uncaptured legacy-default-stream reference separately. Check
every requested fixed `(tokens, precision, depth)` configuration and retain
negative outcomes. No such GPU execution occurred while implementing this file.

## Sources and static checks

PyTorch 2.8 documents non-default capture, side-stream warmup, fixed addresses,
stream dependencies, and retained graph storage in its
[CUDA semantics](https://docs.pytorch.org/docs/2.8/notes/cuda.html#cuda-graphs).
The explicit stream and global capture error mode follow the
[`torch.cuda.graph` API](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.graph.html).
`CUDAGraph`'s default behavior instantiates the executable at capture end; the
separate first replay primes launch overhead before timing, as described in the
[`CUDAGraph` API](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.CUDAGraph.html).

2026-12-16; working directory `/Users/jward/code/geneweaver-protein-dna`.
Use the existing uv-created `.venv`; no environment or GPU setup is required:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/graph_runtime.py
.venv/bin/ruff format --check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/graph_runtime.py
.venv/bin/mypy --cache-dir=/private/tmp/nucleo-c01-graph-mypy --follow-imports=skip --ignore-missing-imports --strict plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/graph_runtime.py
```

These commands read `graph_runtime.py` and print diagnostics; mypy writes only
its disposable `/private/tmp` cache. The local environment lacks torch, so this
is Python/static checking with torch imports skipped, not validation of CUDA
APIs or execution. Run GPU checks only through the matched authorized runner.
