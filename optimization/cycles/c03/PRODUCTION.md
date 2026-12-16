# C03 production boundary probe

`production_probe.py` prepares a paired comparison of the actual production
Pairformer arithmetic against the established native mixed path. Preparation and
validation of this helper used CPU work only. GPU execution requires the root
study audit and its serial Dell launcher.

The original arm calls the unmodified pinned `PairformerBlock.forward` with
captured BF16 single and pair activations, original FP32 parameters, CUDA BF16
autocast, CuEquivariance 0.9.1 multiplication and attention, TF32 enabled,
evaluation/inference mode, `pair_mask=None`, `inplace_safe=True`, and chunk size
256. Original fused LayerNorm is mandatory. Torch uses its legacy default stream
and the native API receives CUDA legacy-default handle 1.

The native arm uses selector flags 0, ABI `fast=1, tf32=1`, a BF16 pair, and an
FP32 single initialized exactly from the captured BF16 single. Its final single
is converted into a preallocated BF16 output **inside measured work**. This is
mixed arithmetic: FP16 internals, a different LayerNorm, and FP32 intermediate
single residuals. It is not identical BF16 arithmetic. Neither arm uses FP8.

## Frozen data and numerical gate

The helper verifies the C02 ordered 48-state file SHA256
`ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693`, all 48
distinct canonical state hashes, the native export file hashes, consecutive
prefixes and per-block source hashes, and exact capture/block-0 parameter
identity. Native prefixes are read from `stack.json`; depth 1 can use `weights2`,
loading both prefixes but executing only block 0. Depth 48 requires `weights48`.
There is no repetition of block 0. The checkpoint identity is
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.

The threshold source is the parent study `manifest.json`, SHA256
`25e7ed0c7784998ce31c64b80fe7c154777a9652f8f0c05fdb36a594eb696a8d`,
`tolerances.fast`: relative RMS <= 0.01 and scaled maximum <= 0.05, separately
for single and pair. The formulas match the parent `stages.py` diagnostics;
bounded CPU chunks use FP32 differences with double scalar accumulation to
avoid allocating another full FP32 pair on the GPU. Both reference and observed
values must be finite. Thresholds cannot be overridden on the command line.

Diagnostics run original / changed / original again. Changed inputs are the
actual BF16 captures multiplied by 0.97 in FP32 and rounded back to BF16.
Both implementations must respond to the change. Cumulative errors are recorded
after every genuine block; repeated-original outputs use the same fixed error
limits. A final check uses the exact whole-stack dispatch used for timing.
Every comparison must pass before any timing is collected.

The original first diagnostic pass records post-residual finite/range/RMS
statistics for triangle out/in, attention start/end, pair transition, single
attention, and single transition. Hooks observe original operations and do not
replace them. Ending-node pair statistics are invariant to its transposed axes.
Native internal stage boundaries are unavailable through the current ABI;
paired cumulative block errors are the localization available here.

An untimed Python dispatch observer requires the CuEq APIs to be called and
rejects their explicit Torch fallback functions. The production defaults are
CuEq attention/multiplication fallback threshold 100 and Nucleo forced-Torch
multiplication threshold 4096. Unsupported environment overrides stop the probe.
An optional separate GPU trace provides kernel-level evidence.

## Residency and timing

NVML samples free memory and compute PIDs every 50 ms; synchronized boundaries
also check CUDA free memory. Free memory must remain at least 1 GiB at every
observation, with no other compute process. This is sampled evidence, not proof
of every instantaneous allocation. VMM must be inactive and the native short-pair
fallback must be off. After three warmups per arm, native scratch bytes, memory
generation, scratch releases, and VMM state must stay unchanged throughout
timing and the separate trace.

Six alternating reference/native pairs record CUDA-event and synchronized wall
time. Input reset and validation are outside timing. Both arms and their weights
remain resident. This is a technical pilot, not a full prediction speedup claim
or a cross-framework comparison with archived Torch 2.7.1 timings.

The output directory must be new. `result.json` preserves argv, script/library/
source/data pins, dispatch counts, diagnostics, all timing rows, memory evidence,
and failures. Non-finite output, missing original kernels, memory/process issues,
or dependency/source drift produce `blocked`; finite tolerance failures produce
`numerical_failure` with no timing. Successful execution returns zero; other
statuses return 2. No fallback timing or relaxed threshold is substituted.

## Audited launch template

Run from `/home/jward` on Dell after the parent audit. Use a unique output name.

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
source "$study/cycles/c01/toolchain/env.sh"
source "$study/cycles/c01/headers/env.sh"
export PYTHONPATH="$study/cycles/c01/nucleo_source"
export NUCLEO_KERNEL_CACHE="$study/cycles/c01/headers/kernel_cache"
PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B \
  "$study/cycles/c03/production_probe.py" \
  --library "$study/cycles/c03/stack_stage.so" \
  --weights "$study/cycles/c02/prepared/weights2" \
  --states "$study/cycles/c02/prepared/stack_states.pt" \
  --capture "$study/cycles/c01/prepared/capture.pt" \
  --tokens 128 --depth 1 \
  --output "$study/cycles/c03/production_attempt01/n128_d1" --trace
```

The next initial cell changes `--tokens` to 256 and the unique output directory.
The 1,434-token option requires a verified full capture with at least that many
tokens. The C01 crop contains only 256 and is rejected for that request. No
padding, repetition, or implied 6 GiB full-model/FP32 fit is provided. Depth and
token expansion remain separately audited decisions.

## CPU validation

On 2026-12-16, local Ruff and mypy checks passed. A GPU-hidden C03 Python process
loaded and verified the real C02 states and `weights2`, checked capture BF16
dtypes, and tested exact-zero, near-threshold, scaled-maximum and non-finite
metric cases. CUDA remained uninitialized. The execution command used
`CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 <C03>/.venv/bin/python -B -`
with the helper imported by its exact path and `read_inputs` called at N128,
depth 1. GPU visibility is not changed by the helper or reusable environment.

Local static commands, run from `/Users/jward/code/geneweaver-protein-dna`:

```sh
.venv/bin/ruff check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/production_probe.py
.venv/bin/mypy --ignore-missing-imports --follow-imports=skip \
  --cache-dir /private/tmp/nucleo-production-mypy \
  plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/production_probe.py
```

Validated probe SHA256:
`8117065491d703e7533c44b83a329f857a59e9a5729bd43aecdf88842eca46aa`.
The CPU check hashed the current C03 library as
`b164dfdbba9e90fd553ad414791251caf96c07f397d5caa6e3a63a9643fb317d`;
it did not load or execute the library. The first check stopped because the
parent manifest had not been staged on Dell. The root agent copied that unchanged
file, after which the complete CPU provenance and metric checks passed.

Environment versions and receipts are in [ENVIRONMENT.md](ENVIRONMENT.md).
The original production source/profile evidence and data exports are in
[C02 preparation](../c02/PREPARATION.md) and its `preparation.json`.
