# C10 CuEq triangle lifetime candidate

`triangle_memory.py` adds exactly two lifetime statements to a private copy of
CuEq 0.9.1 `_tri_mul_update`: `del ab, a, b` immediately after the outgoing/incoming
contraction branches, and `del x` after the contraction's output normalization.
All kernels, tensor operations, arguments, precision decisions, residuals, and
operation order are unchanged. The first comparison excludes the C08 parameter
cache. This is an implementation candidate; no GPU or numerical/performance
test was run during development.

```python
from triangle_memory import TriangleMemory

# Load distinct trained original blocks, move them, and call eval() first.
with torch.no_grad(), TriangleMemory(candidate_blocks) as adapter:
    adapter.validate()
    token = adapter.snapshot()
    # Use the existing original caller, outer BF16 autocast, and chunk_size=256.
    outputs = run_original_stack(candidate_blocks, inputs)
    adapter.validate()                       # outside measured execution
    assert adapter.snapshot() == token
# The exact previous instance forward attributes have been restored.
```

There is no `prepare()` step, parameter conversion, activation cache, device
allocation, custom allocator, stream change, synchronization, or host paging in
the adapter. `validate()` checks installed forwards and all parameter identities,
versions, devices, dtypes, shapes and strides. `snapshot()` is JSON-compatible
and reports stable generation/routing/pins/parameter metadata and zero owned
device bytes. Construct/load/move ordinary versioned parameters before entering
`torch.no_grad()`; inference-mode-created parameters cannot provide version
counters for the audit.

## Scoped integration

The context accepts actual pinned `PairformerBlock` instances and adapts only
their two triangle modules. Shared submodules and existing forward adapters are
rejected. Three private functions retain their **identical original code
objects**, with only the next callable changed in a private globals dictionary:

`Nucleo triangle.forward → Nucleo kernel wrapper → CuEq public facade → ops public entry → dispatch → _tri_mul_update`.

The Nucleo kernel wrapper and public facade contain local imports. Their private
copies replace those import statements with bindings to the next private
function. This keeps the complete facade and every argument/default/validation
step. It does not substitute a lower-level call with a different interface. The
[public CuEq facade](https://github.com/NVIDIA/cuEquivariance/blob/v0.9.1/cuequivariance_torch/cuequivariance_torch/primitives/triangle.py)
delegates to the ops entry with the original named arguments.

The final private function changes only the two `del` statements. Runtime AST
checks remove those approved deletions, or reverse each approved import binding,
and require equality with the entire original function AST. Four complete module
hashes and six function hashes are checked before installation. Original import
aliases and dispatch bindings must match the pinned functions. All original
globals, class methods, and installed source files remain untouched. Original
filenames and function names are retained so `BackendAudit` still observes real
CuEq public dispatch.

Training, grad-enabled execution, scripting, compilation, and export call the
original bound triangle methods. The memory intervention applies only to
eval/no-grad eager execution. Original short-sequence and explicit Torch fallback
branches are preserved; crop audits must confirm the intended CuEq path. This
context is deliberately separate from C08 and rejects nested C08 adaptations.

The exact public-facade source was extracted locally from the already pinned
`cuequivariance_torch-0.9.1-py3-none-any.whl`, SHA256
`68777dff6a339a938d74ce77a506dbf12750966f99e29a7723482eb65a5b434f`
([existing lock](../c03/uv.lock)); no installation was performed. Its file hash is
`23cab9b50a655f79472def74b2c07e76ca72b8e5d980b876aa4444e1f4b56b9c`.
The ops triangle file hash is
`3ab67c528533852a3026f8b3110c1d8960642e5760aaf363e500d2be94e04def`.
All function hashes and approved source edits are recorded in the adapter.

## Source memory estimate and required gates

Let `P = 1434 × 1434 × 128 × 2 = 526,427,136` bytes (0.490273 GiB).
The original ops function keeps input normalization (`P`), gated projections
(`2P`), contraction (`P`), output normalization (`P`), and newly allocated final
output (`P`) alive together: **6P internal**. The projection views keep the same
`ab` storage alive, so all three names must be deleted. Output normalization
allocates separate storage, making the later contraction deletion safe.

The candidate's internal maximum becomes **4P**, when contraction output first
overlaps normalization plus projections. Later normalization and output gating
each need approximately `3P`, with small normalization statistics. Expected
source-visible saving is **2P = 1,052,854,272 bytes (0.980547 GiB)**. Ordered
PyTorch/CuEq operations on the caller's stream make ordinary allocator reuse
possible; there is no manual free or forced reuse.

For the compact original N1434 harness, including the block argument retained by
normal module calls and the current residual, triangle liveness is approximately
`6P` rather than `8P`. One actual FP32 48-block weight set is 589,602,816 bytes;
the original eligible `Linear` BF16 AMP casts total approximately 259,756,032
bytes. Including one single representation and the temporary mask gives about
**3.737524 GiB** of visible tensor payload. A separate immutable GPU reset pair
would raise that to **4.227797 GiB**. These are source estimates, not exact CUDA
resident peaks: context, workspaces, allocator fragmentation, retained caller
references, and other stages must be measured. C08's separate caches are absent.

Before any N1434 allocation, run the existing C08-style full 48-layer N128/N256
original/changed/original parity panels with C10 alone, preserving strict
1e-4 RMS / 1e-3 scaled-max gates and reporting bitwise equality. Use matched
caller argument lifetimes and measure each arm's peak separately. Then a
separately authorized compact full-size probe may keep one weight set resident,
store gold outputs on CPU outside timing, and check real free memory/headroom and
allocator stability after warming. Do not infer a 6 GiB fit from the formula or
relax the existing 1 GiB headroom requirement. Full-stack timing follows these
checks; this remains a Pairformer stack experiment, not a complete fold.

## CPU verification

Working directory `/Users/jward/code/geneweaver-protein-dna`, 2026-12-16:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/triangle_memory.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/triangle_memory.py
.venv/bin/mypy --cache-dir /private/tmp/c10-triangle-memory-mypy --follow-imports=skip plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/triangle_memory.py
```

Pure CPU checks call `rewrite_source(name, raw_source)` for all six pinned
functions, verify the complete allowed AST diff, and compile the resulting
bodies. Runtime Torch is unavailable locally. No Dell CPU process was started
while the separately controlled timings were running.
