# C13 inference integration scope

Source review, 2026-12-16; no integration code was changed. C13 now supports the
selected storage transformation for the audited checkpoint at N128/N256: both
48-block stacks were bitwise equal on original/changed/original-again panels;
GPU operand equality, trace and resource gates passed. Paired speed ratios were
1.000651 / 0.998448, so the crops show no useful speed gain. Stored parameter
payload fell by exactly 169,869,312 bytes (162 MiB). The avoided AMP-mirror
payload is a separate logical estimate, not a standalone live-memory measurement.
See [N128](export_attempt01/n128_d48/result.json) and
[N256](export_attempt01/n256_d48/result.json).

## Smallest inference-only insertion point

Target only `model.pairformer_stack.blocks`, the main trunk created at
`nucleo/model/nucleo.py:230` and populated at `modules/pairformer.py:296–307`.
Other stacks exist in conditioning and prediction heads; recursively converting
every Pairformer block would expand the tested intervention.

The lightweight production runner is `runner/predict_rna.py:NucleoInferenceRunner`.
Its present sequence constructs and immediately moves the full model to CUDA
(`init_model`, lines 411–412), then loads the checkpoint on that device
(`load_checkpoint`, line 420). An insertion after the current load cannot use
the CPU-only helper directly. The minimum honest route is an explicit
inference-only loading option with this order:

1. Construct the original model on CPU and read the original FP32 checkpoint
   with CPU placement. Preserve prefix removal, key/shape filtering, strictness,
   and both existing release/load guards (lines 421–464).
2. After successful loading and `model.eval()` (line 466), verify the eligible
   configuration and call `prepare_single_transition_weights` on the main
   stack's 48 blocks. Keep the original checkpoint/state intact and record the
   exact conversion receipt. The helper changes only the 144 selected weights.
3. Move the prepared model to the original device once. Capture a fresh
   validation token after placement. All other model parameters remain FP32.
4. In `predict`, validate inside its existing `@torch.no_grad()` and CUDA BF16
   autocast scope, immediately before execution (lines 500–519), and validate
   after execution. No forward replacement, activation cast or wider AMP scope
   is required.

Eligibility must remain explicit: CUDA BF16 inference, cache enabled, original
source/architecture, 48 main blocks with `c_s=384,c_z=128`, eval mode and unchanged
parameters. Exclude FP32/FP16/CPU execution, inference dropout (lines 467–476),
training and `train_confidence_only`. The latter has a separate trunk-mode path
that restores modules to train mode (`nucleo.py:301–311,517–523`). The three
selected `Linear` modules must retain `precision=None`, so their original
`F.linear` calls stay under the same autocast (`primitives.py:98–109`).

## Checkpoint, training and lifetime limits

Do not place conversion in `Nucleo`, `PairformerStack` or `Linear` constructors,
shared `load_state_dict`, training or EMA code. The prediction runner has no
model-checkpoint save path; training separately saves `self.model.state_dict()`
and optimizer/scheduler state (`runner/train_rna.py:323–332`). Those paths can
remain unchanged by limiting preparation to a disposable inference instance.

A prepared instance's `state_dict()` contains BF16 selected tensors. It is
therefore **not** an unchanged FP32 checkpoint representation. Never export it
as the original checkpoint or pass it to training/EMA. Moving rounded weights
back to FP32 does not restore the originals; reload the untouched FP32 checkpoint
into a fresh model. A checkpoint change or dtype-policy change must also rebuild
the instance before preparation. The existing evaluation/checkpoint-sweep runner
is a separate integration target, not covered by this insertion.

The prepared weights can remain resident across predictions: they are ordinary
parameters, unlike C09 graphs tied to an AMP context. `predict` opens a fresh
autocast scope for each call; the stored BF16 weights survive while ordinary AMP
cache entries follow the existing lifetime. Revalidate after configuration
updates (`predict_rna.py:673–674`). Dynamic target settings affect diffusion and
confidence AMP/chunking (`711–730`), which must remain unchanged. The same main
weights are reused at every recycle (`nucleo.py:372,507–515`; default `N_cycle=10`).

## Evidence still needed before production use

- Preserve exact checkpoint and feature identity; verify conversion against all
  original main-block states and actual GPU BF16 casts, and verify every other
  whole-model parameter remains unchanged. Confirm ordinary loading guards,
  default unprepared behavior and checkpoint serialization/training paths are
  unaffected.
- Complete full-size boundary admission/parity with unchanged memory limits.
  C14 uses C13 storage in **both** arms and isolates C10 lifetime cleanup; it does
  not itself compare a full-size prepared model against FP32 master storage.
  An unavailable unconverted full-size reference remains an evidence gap.
- Compare complete predictions from identical fresh feature copies, checkpoint,
  settings and RNG states. Preserve all recycles, model seeds, diffusion samples
  and steps, templates/conditioning, confidence/ranking and output processing.
  Check each recycle's single/pair boundaries and final coordinates/confidence
  outputs; retain strict limits and bitwise controls, investigating any divergence
  without relaxing gates. C13's single captured boundary is not this test.
- Measure cold loading/preparation, warm prediction wall time and actual free,
  allocated/requested/reserved memory in separate matched processes. Include
  repeated predictions and changed target shapes/features with normal AMP-cache
  teardown. Report whole-prediction results, not crop timing extrapolations.

## Source and evidence pins

Original Nucleo revision: `030a0045a32b4961a38cdaddc690b4726255287a`.
Source paths above are relative to that pinned checkout. SHA256:

| Source | SHA256 |
| --- | --- |
| `runner/predict_rna.py` | `e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8` |
| `nucleo/model/nucleo.py` | `7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d` |
| `nucleo/model/modules/pairformer.py` | `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544` |
| `runner/train_rna.py` | `f210fd4af1b49570f6922ae3ba366be6abdf2db4f8eb6569e3cd504b76917f6c` |
| `configs/configs_base.py` | `7424382c529db3a037be38e9592c207596682fc80df69d7b7ee325b03b92e029` |

[Preparation](prepare_weights.py) SHA256:
`4cffb30df5fda282fed057258f91b9690a6cb23ef4c2ccd4895a1060fafa066f`.
[Comparison](compare_weights.py) SHA256:
`7a5c474c80a3e1401b6bdc64c614a7ecc0ab24d93fb55aabfa8c0f92a9c4595b`.
C13 result SHA256s: N128
`bfe7b38fe8a14eb2e139bb49eae0bcd4731232c286a5b286c379eb91736001d6`;
N256 `bd18193e42c7ebf37f564401d26c0226551337c5762af8fe8ee51a4ebf2280bb`.
