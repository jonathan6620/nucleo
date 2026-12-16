# Complete Nucleo execution boundary

Source review, 16 December 2026. This is an implementation plan, not evidence of
complete native-forward equivalence or performance. No build, remote command,
tensor execution, or GPU experiment was performed for this note. Keep the
original Nucleo runner and introduce native calls at its existing module
boundaries; the pinned Protenix2 command-line runner is not a compatible
replacement merely by loading different weights.

The source pins are Nucleo `030a0045a32b4961a38cdaddc690b4726255287a`,
colabfold-cuda `65305ff4581d8ce48e159741ff84da24a31ff04d`, and colabfold-cpp
`91cd02173fc13bca227ce3a5d749396fd86a508b`. The checkpoint SHA256 is
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.
[The metadata receipt](checkpoint_metadata_receipt.json) establishes 4,712
observed tensor keys/shapes/strides without loading values; the extracted
[checkpoint configuration](checkpoint_config.json) is authoritative for its
embedded flags. Tensor mappings and coverage belong in [WEIGHT_MAP.md](WEIGHT_MAP.md)
and [module_map.json](module_map.json).

## Actual CP11 invocation and return contract

The [capture launcher](../pipeline.py) lines 100–123 explicitly requests seed 101,
`sample_diffusion.N_sample=1`, and `data.template.enable_3D=True` for
`toggle117_cp11_plus1A_unforced.json`. The preceding
[complete-forward benchmark launcher](../../nucleo_cuda_20261216/benchmark.py)
lines 76–100 and CP11 [delta](../../toggle117_cp11_delta_20261215/control.py),
[swap](../../toggle117_cp11_delta_swap_20261216/control.py), and
[prior-ablation](../../toggle117_cp11_prior_ablation_20261216/control.py) launchers
lines 171–194 also explicitly use one sample and pLDDT ranking. The repository
[pipeline generator](../../../../scripts/nucleo_intron_pipeline.py) line 974 uses
one sample for its installation canary. These are one sample per listed seed,
not the generic five-sample default. The recovered
[runner_flags.json](../export/operations/runner_flags.json) records native
`MASK_ALL_ONES`/`SHORT_PAIR_TIMES`; it does not specify Nucleo's sample count.

The embedded checkpoint specifies 10 recycle passes, one model seed and 200
diffusion steps. The inspected CP11 launchers do not override them. Freeze the
fully resolved runner config for a new comparison: checkpoint flags alone do
not determine every runtime option. Include target/atom identities, input and
MSA hashes, template/contact flags, all seeds, dtype/TF32, both triangle
backends, chunk sizes, shared diffusion-cache/fusion flags, dropout, output
options and actual `N_token`/`N_atom`.

There are two distinct output contracts:

| Boundary | Actual consumers |
| --- | --- |
| `Nucleo.forward(..., mode="inference")` | Returns prediction, label and log dictionaries. Prediction includes sample-ordered coordinates; raw pLDDT/PAE/PDE/resolved logits; summary confidence and full-data lists; enabled chemical-mapping profiles. |
| Production runner/dumper | Writes coordinates as CIF and best-effort PDB, using `full_data.atom_plddt` for B factors; writes summary-confidence JSON and ranking links. Full-data JSON is optional (`need_atom_confidence=False` by default). Raw logits/resolved are not written by this dumper. Optional `dump_chemmap` writes `profile_1D`; `profile_2D` remains internal here. |

[DataDumper][dumper] lines 159–195, 239–284 and
[save_chemmap][runner] lines 685–702 establish those consumers. Preserve the
full-return contract for initial native parity. A later explicit output-lifetime
optimization could target the narrower runner contract, but must preserve every
derived score, B factor, sample/ranking identity and requested optional output;
it cannot silently discard logits while claiming unchanged `forward` output.

## Reference execution to preserve

1. **Featurization and entry.** Keep the original dataset/CCD, protein and RNA
   MSA, atom-template, RNA-template and contact construction. The runner reseeds
   before each target's data-loader work, moves the feature dictionary to the
   device, and calls `model(..., mode="inference")` inside its outer autocast.
   `eval()` plus `no_grad()` makes `inplace_safe=True`; the normal attention
   chunk is 256. Initially reject training, inference dropout and unsupported
   batches/configurations before mutating any state. [Runner][runner] lines
   501–521, 710–745; [Nucleo][model] lines 1076–1164.
2. **Feature preparation.** Nucleo creates relative-position features and
   atom-local query/key layouts (32/128), displacement/same-reference-space
   tensors, padding metadata, and optional atom-template pair tensors. Retain
   their integer indices, masks, ordering and dtype. Existing `capture.pt`
   contains only first-block `s`, `z` and its weights: [capture.py](../capture.py)
   lines 24–34. It is insufficient to run diffusion, confidence or a complete
   forward. A new immutable full feature capture must occur before `forward`
   adds or deletes dictionary entries. [Nucleo][model] lines 99–164, 1095–1118.
3. **Initial representations.** The original input embedder returns
   `s_inputs[N,449] = [atom384 | restype32 | profile32 | deletion_mean1]`,
   including its atom-template injection. `s_init` is 384 channels; pair
   initialization projects **s_init**, then adds relative-position and bond
   embeddings. Keep the BF16 cast/add boundaries. [Embedders][embed] lines
   109–181; [Nucleo][model] lines 315–346.
4. **Every recycle.** Starting from zero recycled single/pair states, run the
   original recycle LayerNorm/projections and additions; RNA template update;
   MSA; contact conditioning of both `s` and `z`; then all 48 distinct main
   Pairformer blocks. Main MSA and Pairformer receive `pair_mask=None`. Template
   code receives its original feature mask. The checkpoint enables contact
   conditioning and `empty_returns_zero=True`; whether conditioning has content
   remains input-dependent. Preserve no-content behavior. `N_cycle` counts
   total passes. [Nucleo][model] lines 348–517; [checkpoint flags](checkpoint_config.json).
5. **Diffusion setup and sampling.** After the final recycle, the original
   code may delete template/MSA features but retains atom-template features.
   It constructs the noise schedule in `s_inputs.dtype`; optional shared
   preparation supplies `pair_z`, `p_lm`, `c_l`. The sampler invokes
   `diffusion_module(x_noisy, t_hat, features, s_inputs, s_trunk, ...)`, which
   applies EDM input scaling, conditioning, atom encoder, 24 token-transformer
   blocks, atom decoder and EDM output scaling. Cache validity ends when the
   target, trunk output, precision, atom layout or weights change. Preserve
   effective shared-cache settings; the base config defaults to disabled.
   [Nucleo][model] lines 724–805; [DiffusionModule][diffusion] lines 319–598.
6. **Final heads and side effects.** Compute distogram contact probabilities,
   confidence and then ChemicalMappingHead; keep the original RNA-aware
   confidence aggregation and dumper. Under `inplace_safe`, confidence performs
   `z_trunk += z_init` once, then clones that base per sample. ChemicalMappingHead
   subsequently receives the same modified `z`. This observable aliasing is
   part of the reference. Native `consumeTrunkPair=True` is not an equivalent
   shortcut: it also consumes the confidence stack's state. [Confidence][confidence]
   lines 196–224; [Nucleo][model] lines 807–881.

For N1434, `update_inference_configs` sets **both** diffusion and confidence
`skip_amp=True`. Its decorator disables autocast and converts direct floating
tensor arguments to FP32; it does not recursively cast the feature dictionary.
The trunk still follows outer BF16 autocast. Sample chunking becomes one above
20,000 atoms even at this token count. Preserve the actual atom count and
resolved TF32 flag, rather than inferring a whole-model precision from the
Pairformer capture. [Runner][runner] lines 710–730;
[decorator][torch_utils] lines 75–103; [base defaults][base] lines 181–228.

## Native interfaces and concrete adaptations

| Existing native facility | Required Nucleo integration |
| --- | --- |
| `pairformerBlockAt` / existing stack ABI | Accept the actual post-contact tensors on every recycle; preserve returned storage, dtype and residual rounding. Existing mixed full-stack failures preclude treating the native path as already equivalent. A separately validated triangle replacement can be introduced while the remaining operations stay original. |
| `makeTrunk` / `runTrunk` | These also perform embedding, template and MSA work. Do not call them around an already-conditioned Nucleo pair. A later Nucleo dialect needs `pairInitFromSingle=true` and explicit final-MSA-block skipping: Nucleo's block 3 has OPM/pair updates but no MSA attention/transition. Native `msaBlock` currently calls both unconditionally. Keep original RNA/template/contact modules until independently ported. |
| `buildTargetFeat`, atom gather machinery | Native default construction is 447 columns `[restype31 | profile31 | deletion1 | atom384]`. Initially pass original 449-column `s_inputs` with correctly mapped weights. Native atom input/output is dense `[N,dense,...]`; Nucleo uses a flat atom list. Build reversible gather/scatter maps from original `atom_to_token_idx`, `atom_to_tokatom_idx`, reference-space IDs and masks. Validate every atom name/identity and local query/key index; copying a generic native featurizer's output is insufficient. |
| `prepareDiffusion` → `denoiseStep` | These provide an existing denoiser seam. Expose it as a callable from the original Python sampler. `denoiseStep` accepts a scalar noise level (optional device pointer); admit a batch only when its noise levels satisfy that contract. Native preparation currently builds its own conditioning/encoder caches; it does not directly accept original `pair_z/p_lm/c_l`. Support the declared uncached reference first or add explicit cache-input plumbing—do not silently ignore a requested cache mode. |
| `confidenceHead` | Reuse its block/linear pieces, then expose raw pLDDT/PAE/PDE logits and implement the missing resolved head. Preserve representative-atom selection, atom-slot head indices, clamping/LN, PDE pre-symmetrization, distance bins, and the shared-`z` side effect above. Current `ConfidenceOut` returns reduced host expectations/TM summaries, not Nucleo's return contract. Keep original RNA-aware scoring initially. |

Source seams: [native trunk][native_trunk] lines 385–414, 614, 935–944,
2048–2106, 2749–2857; [native atoms][native_atom] lines 1297–1375,
1598–1610, 1735–1739; [native diffusion][native_diffusion] lines 1718–1729,
1754–1812, 1900–2035; [native confidence][native_confidence] lines 465–468,
563–613, 669–753. The weight map must cover Nucleo's widths and category axes;
discarding two input columns or substituting dummy final-MSA weights is invalid.

The native CLI also changes execution policy. Its Protenix2 default of nine
recycles means ten passes; Nucleo's ten cycles already means ten passes.
Native fast mode enables FP16 atom/diffusion/confidence internals and TF32
together, whereas Nucleo's precision boundaries differ. Native denoising enables
graphs automatically and may precompute conditioning across steps. Keep these
off in the first adapter and expose stage-specific precision, stream and cache
lifetimes explicitly. Reuse one loaded model/context and caller-owned buffers;
return pointers with documented ownership or copy into caller output on the
same stream before scratch reuse. The existing TLS/global model/scratch machinery
requires one active model/execution thread initially, not a claim of general
concurrent context isolation. [Native driver][driver] lines 137–154, 598–647;
[run defaults][defaults] lines 1–9, 28–34; [native diffusion][native_diffusion]
lines 1817–1868, 1981–2030.

## Sampler compatibility

Keep `generator.sample_diffusion` unchanged first. It uses the original
sigma-data-scaled Karras schedule, sets its final level to zero, centres and
randomly rotates/translates coordinates each step, tests churn against the
**next** schedule level, adds noise, calls the denoiser, then applies its Euler
update. Sample chunks execute complete trajectories sequentially. Rotation uses
SciPy/NumPy RNG; initial/step/translation noise uses Torch RNG. Preserve Python,
NumPy, CPU-Torch and CUDA-Torch RNG states after featurization, or replay recorded
actual random tensors for numerical localization. [Generator][generator] lines
73–246; [augmentation][augmentation] lines 43–146.

Native sampler defaults to geometric scheduling and exponential updates; its
host MT19937 and device counter-based normals/rotation path do not reproduce
those Torch/SciPy draws. Selecting Karras/Euler alone does not equalize RNG,
schedule rounding or arithmetic order. A later native sampler needs explicit
caller-supplied schedule and random-input replay before seed-to-seed trajectory
validation. No motif/inpainting option is part of the reference.
[Native sampler][sampler] lines 320–346, 389–508.

## Smallest implementation sequence

1. Add an inference-only, instance-scoped adapter and complete-feature exporter.
   An all-original route must call the untouched `Nucleo.forward` and reproduce
   the original outputs. Serialize resolved config, feature identities and RNG
   states; validate dimensions, atom maps and full weight coverage on CPU.
   Save immutable artifacts and refuse unsupported modes before dispatch.
2. Connect the original `pairformer_stack.forward` boundary to a selected native
   stage or stack, independently selectable per experiment. Leave embedding,
   recycle updates, RNA templates, MSA and contacts in Python. Validate every
   recycle; a saved cycle-zero tensor is not a substitute for this integration.
3. Export/map diffusion weights and add an explicit-stream denoiser ABI around
   `prepareDiffusion`/`denoiseStep`. Test fixed original noisy coordinates and
   noise levels, then call it from the unchanged sampler. If full-denoiser
   localization is needed, replace only the token transformer while retaining
   original conditioning/atom encoder/decoder; do not expand sampler scope.
4. Add the confidence logits/resolved API and reproduce the base-`z` mutation.
   Keep original distogram, ChemicalMappingHead, RNA scoring and file writers.
   Only after complete-forward parity consider native embedding/MSA/recycling,
   RNA-specific modules, sampling, graphs or reduced-output lifetimes as
   separate interventions. A complete forward may use this hybrid composition;
   it must not be described as an entirely native model.

## Completion checks and full-size limits

Use one unchanged checkpoint, effective config and feature bundle for both
arms. Require exact integer/mask/identity maps and exact stored-weight
conversions. Preserve the existing strict numerical gates (relative RMS
`1e-4`, scaled maximum `1e-3`); report bitwise equality where exact operations
are retained. Do not replace a failing production comparison with an FP32-only
result or relax gates. Check original/changed/original inputs, all recycle
outputs, denoiser conditioning/encoder/transformer/decoder seams, and final
coordinates in the same atom frame and sample order. Alignment-based structure
scores are additional diagnostics, not substitutes for coordinate parity.
Compare raw confidence heads, contact probabilities, both chemical profiles,
summary/full-data fields, B factors, emitted identities and ranking. Exercise
conditioned and no-content paths, including RNA/protein/DNA/ligand cases where
the proposed adapter claims support. Record exact backend calls and any original
fallbacks; they are part of the resulting implementation's scope.

Full-forward admission must include **all** weights, feature buffers, cached
atom/pair activations, diffusion samples and confidence outputs. C14's main
Pairformer allocation does not establish this fit. At N1434, each FP32
`[N,N,64]` PAE or PDE head is `526,427,136` bytes. Confidence keeps per-sample
lists and then stacks them; its CPU-offload branch triggers only above 2000
tokens. The raw-head stacking lower bound is `3 * N_sample * 526,427,136`
bytes: **1,579,281,408 bytes (1.47 GiB) for CP11's one sample**, versus
7,896,407,040 bytes (7.35 GiB) for the unrelated generic five-sample default.
This excludes the pair stack, full model, summary softmax/probabilities and
chemical-mapping outputs; it is not an exact peak estimate. CP11's one-sample
forward therefore needs measured admission, not the five-sample impossibility
claim. [Confidence][confidence] lines 224–241, 309–341;
[score construction][scores] lines 125–158, 820–875.

Keep the adopted memory floor/allowance, no paging/VMM, exclusive-device,
allocation-counter and trace rules for any resident claim. Distinguish a
stage/stack time from full model time and from the pipeline time that includes
feature preparation, transfers and writing. Compare complete matched original
and adapted forwards before claiming a complete-fold speedup. Any proposed
runner-only output-lifetime optimization requires an explicit contract and
separate parity/memory evidence; none is implemented or authorized by this note.

[runner]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/runner/predict_rna.py
[dumper]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/runner/dumper.py
[model]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/nucleo.py
[embed]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/embedders.py
[diffusion]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/diffusion.py
[confidence]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/confidence.py
[torch_utils]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/utils/torch_utils.py
[base]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/configs/configs_base.py
[generator]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/generator.py
[augmentation]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/utils.py
[scores]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/sample_confidence.py
[native_trunk]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/trunk.cuh
[native_atom]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/atom.cuh
[native_diffusion]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/diffusion.cuh
[native_confidence]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/confidence.cuh
[driver]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/af3.cu
[defaults]: https://github.com/sokrypton/colabfold-cpp/blob/91cd02173fc13bca227ce3a5d749396fd86a508b/featurise/run_defaults.h
[sampler]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/sampler.cuh
