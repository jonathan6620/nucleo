# C02 genuine trained-stack preparation

CPU preparation completed on Dell at 2026-12-16T15:05:50Z.
All 48 consecutive main Pairformer blocks are distinct. Block 0 matches all
57 tensors in the existing C01 captured state exactly, including dtype,
shape, and value. No GPU operation was run during preparation.

The official `nucleo_post_casp.pt` checkpoint is 1,600,317,487 bytes and matches
SHA256 `88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`. Release `v1.0.1` resolves to Hugging Face
commit `eba79155dbc6ba2e9923ac7112e42dfaeeaf1d2b`. No named local/Dell cache copy
was found; the same official checkpoint was recovered with resumable transfer
and verified before loading. Discovery began at 14:57:02 UTC; transfer took
174.729 seconds and the CPU inventory/exports took 5.478 seconds, completing
within the 15-minute preparation bound.

## Artifacts on Dell

The base path is
`/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02`.

- `checkpoint/nucleo_post_casp.pt`: the verified original full checkpoint.
- `prepared/stack_states.pt`: a plain ordered list of 48 original FP32 block
  state dictionaries, 590,453,159 bytes, SHA256
  `ad543521edce1f83cd689d99eecaf8bffb9b39f101cc909dadad4776b4dc4693`.
- `prepared/weights2`, `weights4`, and `weights48`: consecutive layers starting
  at block 0, using exact prefixes `block0` through `blockN-1` and the pinned
  C01 exporter with `execution_test=False`. No layer is repeated.
- `prepared/inventory.json`: all 2,736 tensor hashes, original dtypes/shapes,
  and the 48 distinct canonical state hashes.
- `prepared/receipt.json`: immutable input pins, exact block-0 comparison,
  export and state-file hashes, source labels, and CPU execution details.

| Layers | Native parameter bytes | model.bin SHA256 |
| --- | ---: | --- |
| 2 | 24,566,784 | `228162211025f547083da0b9c0bc32d2f198921c150649abd702082041043646` |
| 4 | 49,133,568 | `f41f0f96b0edaec855c5fc87bcea44be0d73b8d37f9f11f0a75de8f66ff2a326` |
| 48 | 589,602,816 | `4992b906249d14bc7dee02c648306069324f6a6fc38c20e6d62571070d0c0285` |

The owned preparation artifacts occupy 2,856,186,428 bytes, below the 4 GB cap.
Large files remain on Dell. [preparation.json](preparation.json) retains their
pins and the complete per-tensor inventory locally. C01 sources, captures,
and environment were reused read-only. The original 256-token capture remains
at `cycles/c01/prepared/capture.pt`; both `s` and `z` are BF16, with shapes
`[256,384]` and `[256,256,128]`.

## Original production configuration

Pinned source and archived original-run logs agree on BF16 CUDA autocast,
FP32 model parameters, CuEquivariance for triangle multiplication and attention,
TF32 enabled, evaluation mode, and inference dropout disabled. The main
Pairformer is 48 blocks with `c_s=384`, `c_z=128`, and 16 single-attention heads.
The original inference call uses `pair_mask=None`, `inplace_safe=True` under
no-grad/eval, and configured chunk size 256. Diffusion and confidence used
FP32 in the archived run; these are separate from this block preparation.

Pinned original attention chooses Torch for Q length <=16, and the CuEq
library can fall back for unsupported configurations. Backend selection still
needs the separately audited GPU trace. Source evidence and hashes are in
`preparation.json`.

C01 lacks CuEq. The separate C03 environment adds the four CuEq packages
at 0.9.1 and their small missing dependencies while preserving all C01 installed
versions. See [C03 environment](../c03/ENVIRONMENT.md). The archived full model
used Torch 2.7.1+cu128/Triton 3.3.1; current paired tests use
Torch 2.8.0+cu128/Triton 3.4.0. Historical timings are not a matched baseline.

CPU export establishes parameter identity and order, not numerical equivalence
or speed. The archived 1,434-token full prediction peaked at 20,136,233,472
allocated GPU bytes. This preparation makes no claim that full-size FP32 or
full-model inference fits the Dell's 6 GiB GPU. Cropped and full-size validation
remain distinct audit scopes.

## Exact commands

Working directory on Dell: `/home/jward`. Outputs are exclusively C02 artifacts.

```sh
cycle02=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02
cycle01=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01
python3 "$cycle02/prepare_stack_checkpoint.py" --cycle "$cycle02" --max-seconds 480
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 "$cycle01/.venv/bin/python" -B \
  "$cycle02/prepare_stack_exports.py" --cycle "$cycle02" --c01 "$cycle01" --max-seconds 240
```

The helpers refuse to overwrite existing completed exports. The download helper
can reuse a matching final checkpoint or resume a partial transfer. Its executed
source is retained in `checkpoint/prepare_stack_checkpoint.20261216T150026Z.py`;
the reusable copy has formatting-only cleanup. Ruff and mypy passed for both
local helpers. No new Make targets were added.
