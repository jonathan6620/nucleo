# C09 original BF16 LayerNorm stream fix and CUDA graph pilot

Prepared 2026-12-16. This cycle preserves the pinned original Pairformer math,
BF16 single/pair boundaries, FP32 trained parameters, CuEq 0.9.1, TF32 setting,
mask behavior and chunk size. It does not use the native mixed stack, C04
attention, C06 residual changes, or C10 lifetime changes. Root owns serial
compilation, GPU dispatch and audit decisions. GPU compatibility and speed are
not established by source preparation.

## Exact source intervention and isolated build

`build.py` pins all five original LayerNorm source/helper files, the C01 header
and compiler receipts, and the C03 environment. In `cuda_layer_norm` only, it
adds `at::cuda::getCurrentCUDAStream().stream()` before forward type dispatch
and changes all 11 forward launches from `<<<grid, block>>>` to
`<<<grid, block, 0, stream>>>`. The existing input-device guard and CUDAContext
include suffice. No kernel body, dtype cast, arithmetic, launch geometry or
backward source changes. This fix is inference-only; backward still has legacy
stream launches.

The exact patched CUDA SHA256 is
`edc6859cf039a9fdaa3bb9a1121ddfddf8cbe2df42765ed286f4d597a84e263e`.
The original compile helper remains byte-identical, preserving its flags
(including the original `--use_fast_math` and register limit), explicit sm89
target and compiler/header environment. This preserves original math policy;
it does not introduce a new strict-FP32 implementation.

The unique module name is `fast_layer_norm_cuda_v2_c09_stream`. Build output is
confined to a new C09 directory, which must not exist beforehand. The original
C03 cache is inventoried before and after compilation and must stay unchanged.
Compilation requires `CUDA_VISIBLE_DEVICES=''`, uses one build job, and checks
that Torch never initializes CUDA. The root controller reported a successful
86.347-second CPU-only build with binary SHA256
`f3aa823b33557374a130bd92cf71a109837518943a08ab6ec4e64fa48c4c8f0e`.

The harness imports both extension binaries explicitly and injects their module
objects through original `layer_norm._KERNEL`. It never invokes the original
lazy loader/build path. Both modules remain owned until graph destruction, and
the original module is restored on exit. No C03 cache mutation is needed.

## Controls before timing

The harness loads the actual pinned BF16 capture and 48 distinct ordered state
dictionaries using the frozen C08/C03 validators. The parent strict limits stay
relative RMS <= 1e-4 and scaled maximum <= 1e-3. Bitwise equality is recorded
for every full-stack comparison; LayerNorm controls require bitwise equality.

1. Real single/pair tensors, trained affine values and all four affine options
   compare original/default against fixed/default for output, mean and inverse
   variance. A second fixed call uses asynchronous producer -> LayerNorm ->
   consumer stream dependencies and compares the consumer's output copies.
2. Original / changed / original-again full-block controls run an unmodified
   original model with the original legacy-stream extension, then the candidate
   on default and nondefault streams. Only candidate instances receive an
   optional C08 cache. Each control checks the actual CuEq call counts and
   rejects explicit Torch fallbacks. Depth 48 is the default and the final gate;
   depths 1/2 are diagnostic capture pilots, explicitly marked as not passing
   the final 48-block gate.
3. Capture follows at least three exact-shape warmups on its own nondefault
   stream. CuEq tuning configuration is initialized first; new tuning is
   prohibited (`CUEQ_TRITON_TUNING` must be unset, not merely empty). Python and
   Torch RNG states must remain unchanged.
4. Original / changed / original-again graph replays compare with the original
   model outputs. Both static input buffers are checked against their fresh
   sources outside timing. Changed inputs must affect outputs and the repeat
   must satisfy the same strict limits. A failed capture or numerical control
   stops the pilot; there is no silent eager fallback or tolerance relaxation.

`--cache-result` selects composition with C08 only when a passing same-token,
48-block C08 result uses the pinned harness/cache source and strict limits.
The primary timed comparison is then cache-only eager versus cache+graph, both
using the fixed extension. Without that argument it is original eager versus
graph, both using the fixed extension. The unmodified original control remains
present in either case.

## Lifetime, memory and timing contract

One uninterrupted `torch.no_grad()` plus BF16 autocast context with
`cache_enabled=True` spans controls, warmups, capture, replay, timings and trace.
Warm AMP casts can be external graph inputs. The harness synchronizes and
destroys the graph **before this autocast context exits**, so those addresses
cannot disappear while the graph is usable. Do not export the graph for replay
after context exit, clear the AMP cache, or replace this scope with
`make_graphed_callables`.

`ScopedGraph` owns input/output buffers, graph-private storage and explicit
module/cache/weight owners. It returns captured output tensors directly,
without extra output-copy kernels. Output contents are overwritten by later
reset/replay; callers must copy any output they need to keep. Inputs, outputs,
parameter versions/addresses, forward bindings and C08 cache snapshots remain
stable. Validation happens outside timing, including immediately before
capture and its priming replay. Shape, dtype, checkpoint, depth, parameter-cache
prepare/invalidation or AMP-scope changes require graph destruction/rebuild.

Original and changed input sources are resident GPU tensors. Both eager and
graph working buffers receive equivalent input copies **outside** capture and
timing. Six alternating timing pairs use caller/default-stream CUDA events and
synchronized wall time. Graph stream handoff is inside the measured graph
operation. Cache validation, input reset, CPU reductions, saving and NVML
boundary checks are excluded. Warmup, capture, priming and total graph-build
wall times are reported separately.

The reused C03 NVML guard requires at least 1 GiB free and no other compute
process at 50 ms samples and synchronized boundaries. The frozen C08 allocator
and trace helpers require unchanged device-allocation/free, segment,
retry/OOM counters through timing and trace, and reject visible host/device
transfers, allocation/free, VMM mapping, unified-memory and page-fault events
within the two measured windows. Driver-event count is reported: a clean trace
does not establish visibility into every internal API. Graph-private memory
can still make a shape infeasible; N128 is first and N256 is optional.

## Root-controlled commands

Working directory: study root on Dell. Use a fresh output directory and the
passing C08 result approved by the root controller. Do not run CPU imports,
compilation or other diagnostics on Dell during another benchmark.

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
cd "$study"
source cycles/c01/toolchain/env.sh
source cycles/c01/headers/env.sh
CUDA_VISIBLE_DEVICES='' MAX_JOBS=1 cycles/c03/.venv/bin/python -B \
  cycles/c09/build.py --compile
```

The existing successful build must not be rebuilt in place. For an authorized
new build, add `--output cycles/c09/build_attempt02` and preserve the old result.

```sh
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c03/layernorm_cache"
unset CUEQ_TRITON_TUNING
PYTHONDONTWRITEBYTECODE=1 cycles/c03/.venv/bin/python -B \
  cycles/c09/compare_original.py \
  --states cycles/c02/prepared/stack_states.pt \
  --capture cycles/c01/prepared/capture.pt \
  --build cycles/c09/build/build.json \
  --tokens 128 --depth 48 \
  --cache-result cycles/c08/export_attempt01/n128_d48/result.json \
  --output cycles/c09/export_attempt01/n128_d48
```

Ruff, mypy and an exact source-anchor/hash check passed locally. The agent did
not compile or execute CUDA. CuEq's current-stream Python facade and warmed
Torch/Triton paths support attempting capture; the actual binary path remains
a measured compatibility gate. No full-model throughput claim follows from
this cropped deterministic-block pilot.
