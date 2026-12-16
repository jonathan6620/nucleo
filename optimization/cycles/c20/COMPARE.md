# C20: complete prediction parity for CPU bond-mask residency

Prepared locally; no GPU execution or model output exists for this test yet.
Root owns the audit, serialized Dell lock, hard timeout and dispatch. Admit N128
first; N256 requires a passing N128 result and a separate root decision. This is
a complete prediction on an actual-derived RNA prefix crop, not full CP11 parity
or a speed benchmark.

[compare_transfer.py](compare_transfer.py) compares the original RNA runner
against [KeepBondMaskCPU](../../native_port/bond_mask_transfer.py), which keeps
only `input_feature_dict.bond_mask` on CPU. The original prediction code object,
model, sampler, CuEq operations and LayerNorm are unchanged. `token_bonds` and
every other feature transfer normally. The adapter/source argument is documented
in [BOND_MASK_TRANSFER.md](../../native_port/BOND_MASK_TRANSFER.md); its four CPU
contract tests and independent source review are complete.

The input is the verified [CPU preflight](../../native_port/capture_env/attempts/preflight03/cpu_features/cpu_preflight.json),
SHA256 `d6c5da6d4afc6e465efe5bfc68a45e59ec084d4f7b3c61157ed9a2a6fd4e1b7e`.
Its Dell-only raw payload is SHA256
`ce45b9bfadf33d0a3018390527467d7d30282403c1d150b85dbe1ad599e6f079`.
The complete CPU tree is verified before the frozen C19 helper applies its
explicit 52-field token/atom/MSA/template/contact crop and frame/index remaps.
All MSA rows, template slots and categories remain. No dimension heuristic or
new feature construction is introduced.

The original resolved N1434 configuration is copied, changing only `dump_dir`.
There are **10 recycles, 200 diffusion steps and one sample**, with original
schedule/noise settings, shared cache and efficient fusion enabled. The trunk
is BF16 with CuEq 0.9.1; diffusion/cache preparation and confidence remain FP32.
The smaller crop does not trigger a recalculation of the parent's precision
policy. The full checkpoint is verified and the original runner is loaded once.
There are no denoiser-entry hooks, stopped forwards or shortened trajectories.

For each of original input, changed input, and original reset, both arms receive
a fresh deep CPU copy and exactly the same complete Python/NumPy/Torch CPU/all
CUDA RNG state immediately before prediction. The state is established with
original `seed_everything(101)` after model loading; this is a declared derived
protocol, not replay of a saved parent post-featurization RNG. The changed input
multiplies only `ref_pos` by 0.97 in its original dtype and must change the
original returned output. All six full predictions must finish.

Each panel requires:

- Every returned value, container type/key order and tensor bit pattern matches;
  output object/storage alias metadata also matches. Signed zeros and NaN bit
  patterns are compared exactly; non-finite Torch results are rejected.
- All final RNG states match, including bitwise scalar/tensor comparison.
- All input mutations, key order, tensor hashes and object/storage alias metadata
  match, allowing only the declared bond-mask device difference. The candidate's
  bond mask must remain the same CPU object with unchanged content/storage.
- Original reset output and RNG reproduce the first panel exactly in both arms.

The candidate is installed/restored outside each call on one runner instance.
CPU gold outputs and input resets stay outside GPU computation. Complete CPU
predictions/final RNG are saved per arm; result.json records each payload hash,
complete output/input inventories and per-arm allocator peaks. No obsolete GPU
outputs remain alive for the next arm. These peaks are diagnostics, not a
full-size memory admission or speed claim.

The C03 DeviceGuard enforces no foreign compute process and at least 1 GiB free
throughout. Default Torch/legacy stream is required, and allocator retry/OOM
counters may not increase during a prediction. The harness checks its deadline
between calls; root must impose a hard external process timeout for a stuck
forward. No reduced-step retry is automatic. A bounded diagnostic change would
need a separately declared protocol and could not claim original production
parity.

## Root dispatch command

Reuse the isolated original source tree and adjacent pinned prebuilt LayerNorm
from [C19's setup](../../native_port/COMPARE_DENOISER.md). The frozen helper
`compare_denoiser.py` SHA256 is
`7bde815002228b7bd693e546528b8a194cbb64ec7d829bbda5b168caae7783dd`;
the adapter SHA256 is
`fd43eace205a35f112ab42fe2f72de52ebc1906040dd3f926171ce060b1eb957`.
The loader verifies the adjacent original binary
`425ce5e8ca8970ebaa363a13525daa692e60c3a1dfbdc02da916200f7209f78a`,
loads it directly, and fills the original `_KERNEL` before any forward. C03 is
read-only and cannot become a JIT destination.

From the Dell study root, after audit and under the shared lock:

```sh
source native_port/capture_env/env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export NUCLEO_KERNEL_CACHE="$PWD/native_port/denoiser_sources/unused_layernorm_cache"
export TORCH_EXTENSIONS_DIR="$PWD/native_port/denoiser_sources/unused_torch_extensions"
timeout 960s native_port/capture_env/.venv/bin/python -B cycles/c20/compare_transfer.py \
  --source "$PWD/native_port/denoiser_sources/attempt01" \
  --preflight "$PWD/native_port/capture_env/attempts/preflight03/cpu_features/cpu_preflight.json" \
  --preflight-sha256 d6c5da6d4afc6e465efe5bfc68a45e59ec084d4f7b3c61157ed9a2a6fd4e1b7e \
  --tokens 128 --max-seconds 900 \
  --output "$PWD/cycles/c20/export_attempt01/n128"
```

Use a new output directory and process for each admitted cell. Successful status
is `complete_prediction_bitwise_parity_passed`. Any failure retains result.json
and completed payloads and permits no full-size memory or performance claim.

Local checks: Ruff formatting/lint, strict mypy, CLI parsing, and two NumPy-only
tree tests covering deep type/bit changes, signed zero/NaN payloads and repeated
container/array references. The adapter has separate tests against pinned
original transfer/predict bodies. No local Torch runtime or GPU work was used.
