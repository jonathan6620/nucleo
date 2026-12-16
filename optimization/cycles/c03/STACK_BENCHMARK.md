# Actual trained-stack FP32 benchmark

`stack_benchmark.py` compares the original sequential `PairformerBlock.forward`
calls with one native `run(first=0, count=depth)` call. It uses consecutive,
distinct checkpoint blocks at depths 2, 4 or 48 and token crops of 128 or 256.
Inputs are the saved first-block activations. A successful depth-48 result tests
the trained 48-block stack on that cropped input; it does not establish full-model
equivalence or deployed BF16/CuEq performance. This file records the protocol
prepared on 2026-12-16; it contains no GPU result.

The strict panel uses resident FP32 parameters and activations, disables TF32 and
autocast, and uses the original fused LayerNorm. Reference calls retain
`pair_mask=None`, `inplace_safe=True`, `triangle_multiplicative="torch"`,
`triangle_attention="torch"`, and `chunk_size=256`. The native all-ones pair and
sequence masks represent the real-token crop. PyTorch uses its legacy default
stream (reported handle 0); the native ABI receives explicit handle 1, which
selects the same legacy stream in the per-thread-default-stream DSO.

The C02 prepared state list must have SHA256
`ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693`.
All 48 state dictionaries must be distinct, finite, dense FP32 tensors with all
57 keys. The benchmark recomputes each canonical state hash, verifies the native
export prefixes and selected state hashes, verifies native file sizes/hashes,
and requires the pinned checkpoint and mapping receipts. Captured block 0 must
equal the trained state in all 57 tensors. The prepared C01 capture is pinned to
SHA256 `355cd5c57edcdaa8e81da24d3d21e1a4c889f3280d21320e8c5c3eb636548edf`.
Repeated-block execution-test exports are rejected.

For each of original input, both inputs scaled by 0.97, and original input again,
the benchmark compares reference/native cumulative outputs after every layer.
It then resets native inputs and compares one batched call against both final
reference output and the cumulative native result. Both single and pair outputs
must have relative RMS error at most `1e-4` and maximum absolute error divided by
the reference maximum absolute value at most `1e-3`. It also checks that changed
inputs change both outputs and that restoring the original inputs restores the
outputs within the same tolerances. Numerical failures preserve diagnostics and
stop before timed measurements.

All selected reference weights and native weights remain on the GPU. No offload
or low-memory fallback is attempted. Checks require at least 1 GiB free GPU memory
after cumulative layers, validation panels, warmups and timed operations. They
also require no other compute PID, inactive native VMM, no short-pair path,
unchanged native scratch bytes/allocation generation/release counters throughout
warmed timings, unchanged reference parameter addresses, and no Torch allocator
retry/OOM increments during timing. Headroom is sampled; Torch allocator peaks
provide additional evidence, not a continuous device-wide memory trace.

After three full warmups per implementation, depths 2/4 use 12 interleaved timing
pairs and depth 48 uses 6. Order alternates reference/native and native/reference.
Each operation starts from freshly reset captured inputs; reset and its
synchronization occur outside both GPU event timing and wall timing. Loading,
initialization, validation and warmup are excluded. One native C call covers the
whole timed stack. Ratios are paired `reference_gpu_ms / native_gpu_ms`, so values
above 1 favor native. Each raw sample, median and ratio is retained.

`--profile` adds one separate post-timing invocation per implementation. Its trace
audit attributes GPU work using runtime/driver correlation IDs and checks the
measured ranges for host/device copies, allocation/release, VMM and paging events.
Driver API visibility can be incomplete; the receipt states that limitation and
retains native/Torch memory controls. Profiling is optional and never contributes
to timing samples.

## Dell invocation

The root agent owns audited dispatch and serial GPU execution. Run each case in a
fresh process and fresh output directory. The following is the concrete depth-48,
token-256 baseline command using the C03 immutable build receipt; the dispatcher
must pin these inputs before execution.

```bash
cd /home/jward/code/geneweaver-protein-dna
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c01/headers/kernel_cache"
"$study/cycles/c03/.venv/bin/python" -B "$study/cycles/c03/stack_benchmark.py" \
  --library "$study/cycles/c03/build_receipts/20261216T151822Z/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights48" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" \
  --tokens 256 --depth 48 --candidate-flags 0 \
  --output "$study/cycles/c03/stack_attempt01/n256_d48"
```

Change `--depth` and the matching `weights2`, `weights4` or `weights48` directory
together. `--tokens` accepts 128/256. `--candidate-flags` defaults to 0; the C03
DSO also accepts 4 for the triangle candidate. This script does not promote that
candidate. The preserved environment must report Torch `2.8.0+cu128`; C03 uses
CuEq 0.9.1 packages and the original fused LayerNorm. The example DSO SHA256 is
`b164dfdbba9e90fd553ad414791251caf96c07f397d5caa6e3a63a9643fb317d`.

The output directory is reserved exclusively. `started.json` records the command,
script hash and protocol, `progress.jsonl` appends phase/cumulative checks, and
`result.json` records completion or a caught failure. `trace.json` is produced
only with `--profile`. Existing output directories are rejected. Insufficient
headroom and Torch OOMs are explicit failure statuses. A native process abort or
external termination can leave only started/progress files; the root dispatcher
must treat a missing final receipt as failure. No environment installation,
source mutation, GPU compilation or GPU execution is performed by the preparation
of this benchmark.

## Local preparation checks

From `/Users/jward/code/geneweaver-protein-dna`, use the existing repository tools:

```bash
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/stack_benchmark.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/stack_benchmark.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip --cache-dir /private/tmp/nucleo-stack-mypy-c03 plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/stack_benchmark.py
```

These checks do not verify CUDA execution. Runtime imports are delayed so the CLI
help and receipt/schema inspection work on the local CPU-only environment.
