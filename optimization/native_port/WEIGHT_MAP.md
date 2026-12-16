# Full-model weight map and next export

The next bounded implementation is a **CPU-only diffusion weight exporter**:
769 observed FP32 tensors, 203,257,937 elements, 813,031,748 payload bytes. It can
proceed independently of the Pairformer BF16 kernel experiments. Keep the
original Nucleo feature builder and sampler, then expose one fixed-input native
denoising call. The stock Protenix2 runner is not a complete Nucleo adapter.

This inventory is source and metadata work only, dated 16 December 2026. No
tensor values, Torch runtime, Dell command, build or GPU execution were used.
[module_map.json](module_map.json) classifies all 4,712 observed checkpoint
tensors exactly once into 16 families, records 605 key patterns and 266 mapping
rules, and pins the inspected files. Classification is not an executable export
or a claim of numerical equivalence. [EXECUTION.md](EXECUTION.md) owns runner,
recycling, RNG, output and memory contracts.

## Evidence and observed architecture

The checkpoint is
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`
(1,600,317,487 bytes), step 2999. The parent extracted only the 750,385-byte
`archive/data.pkl`; [the receipt](checkpoint_metadata_receipt.json) records the
allowlisted metadata reader and member hash. All observed tensors are FP32:
399,666,928 elements, 1,598,667,712 payload bytes. Shapes below are measured
metadata, not inferred from names. The 129 embedded
[configuration flags](checkpoint_config.json) equal the pinned release sidecar.
Numerical values outside the prior Pairformer export remain uninspected.

Source revisions are Nucleo `030a0045a32b4961a38cdaddc690b4726255287a`,
colabfold-cuda `65305ff4581d8ce48e159741ff84da24a31ff04d`, and its cpp dependency
`91cd02173fc13bca227ce3a5d749396fd86a508b`. The checkpoint has single/pair widths
384/128, input width 449, MSA width 64, atom/pair widths 128/16 and 24 atom slots.
The input atom aggregation width is 384; the diffusion transformer width is
768. Protenix-v2's reference pair/MSA widths are 256/128. Native metadata-driven
widths offer reuse, but the model name is not a compatible configuration preset.

| Observed family | Tensors | FP32 elements | Native reuse and unresolved work |
| --- | ---: | ---: | --- |
| Input atom encoder plus atom-template injection | 97 | 1,108,544 | Three atom blocks and reference projections map structurally; four template-injection weights need new orchestration. |
| Initial embeddings and recycling | 11 | 453,504 | Existing linear/LN paths; enable pair initialization from `s_init`, retain original feature axes and BF16 additions. |
| RNA template and chemical-profile inputs | 130 | 6,313,984 | Two full Pairformer blocks have the same 57-key layout; RNA feature construction and per-template reduction are missing. |
| Contact module | 242 | 12,581,248 | Four full blocks plus five-feature contact embedding and both single/pair residual outputs; missing module orchestration. |
| MSA embedding and four blocks | 229 | 3,001,024 | OPM, weighted averaging, transitions and pair-only tracks map; last block has no MSA update weights. |
| Main 48-block Pairformer | 2,736 | 147,400,704 | Existing C02 exact weight export; complete native arithmetic equivalence remains separate. |
| Diffusion conditioning/encoder/token stack/decoder/bridge | 769 | 203,257,937 | Main next export target; detailed mapping below. |
| Distogram | 2 | 8,256 | Transposed linear plus bias; preserve logits plus transpose. |
| Confidence | 248 | 12,901,966 | Four full blocks and compatible head layouts; raw outputs, bins, atom slots and shared-pair side effect need an adapter. |
| Chemical-mapping prediction | 248 | 12,639,761 | Four full blocks plus pooling and 1D/2D heads; new native head required. |

The 14 auxiliary full Pairformer blocks have exactly the main block's 57 key
suffixes and shapes. Reuse the existing [exporter](../export_block.py), including
incoming triangle a/b swap and interleave, grid-attention layouts, concatenated
transition inputs and single-attention transposes. This establishes a layout
recipe only; it neither establishes auxiliary weight values nor validates their
execution. The four MSA pair tracks have 41 keys each and no single track.

## Exact diffusion export scope

Propose `native_port/export_diffusion.py`, emitting a new immutable FP32
binary/index plus a per-source-tensor ledger. All 769 source keys are covered
once by the JSON mapping rules: conditioning 29, atom encoder 101, token stack
552, atom decoder 84, bridge/output norms 3. Reject missing, extra or duplicated
keys and check the checkpoint hash and observed shapes before conversion.
For every tensor record source and output content hashes, byte offsets, shape,
transform and an inverse-layout equality result. Preserve canonical arrays
even if a separately labelled derived native representation folds weights.

The exact layout operations are:

- Transpose PyTorch linear weights `[out,in]` into native `[in,out]`; leave
  LayerNorm scales, offsets, biases and checkpoint Fourier constants unchanged.
- Split each reference-feature matrix `[128,385]` into mask `[128,1]`, element
  `[128,128]`, and atom-name `[128,256]` columns, then transpose. Input and
  diffusion reference weights are independently trained and must remain separate.
- Concatenate SwiGLU a/b matrices along output rows, then transpose. Atom
  transformer hidden width is 256; token-transformer hidden width is 1,536.
- Map actual token block `b` into `superBlocks[b//4].blocks[b%4]`: six groups,
  four blocks each, 16 heads of width 48. Atom encoder/decoder each use three
  blocks, four heads of width 32, with separate query/key adaptive norms and
  chained query-then-key normalization.
- Retain all three trained diffusion atom-template pair projections, totaling
  1,408 bytes. The pinned `atom_template_inject_mode=input` leaves these unused;
  mode `both` would require their missing pair injection.

Representative native destinations are `diffusion.conditioning.*`,
`atomReference.*`, `diffusion.encoder.*`, `diffusion.transformer.*` and
`diffusion.decoder.*`. The existing loader's field names and metadata are in
[af3_weights.h][weights], lines 437–684; individual source patterns, shapes,
destination names and transforms are in the JSON.

**The 449/447 boundary is explicit.** Nucleo's original `s_inputs` is
`[atom384 | restype32 | profile32 | deletion_mean1]`; native `buildTargetFeat`
constructs `[restype31 | profile31 | deletion_mean1 | atom384]`.
Pass original 449 columns directly and set `targetFeatWidth=449`,
`padSingleCondUnknownDna=false`. The diffusion single-conditioning LayerNorm
and projection then consume the observed 833 columns `[s_trunk384 | s_inputs449]`.
There is no permutation in this first adapter, and no category is dropped or
assumed zero. A future native feature builder needs an explicit vocabulary map.
The original 139 relative-position columns similarly remain authoritative;
the checkpoint projects them to 128 before concatenating with the trunk pair.
See [embedders.py][embed], lines 169–182; [atom.cuh][atom], lines 1598–1610 and
1735–1739; [diffusion.cuh][diffnative], lines 219–239 and 309–321.

**Normalization folds are not lossless layout conversion.** Native atom
`atomPairLogits` already accepts each block's original scale and transposed
projection separately (`pairNormPerBlock=true`, [atom.cuh][atom], 1205–1223).
Use that path first. The token transformer instead expects per-block scales
folded into packed `[128,4,16]` projections; `prepareTransformer` also folds
conditional LayerNorm scales and batches projections ([diffusion.cuh][diffnative],
915–960). Preserve unfused source tensors and label any folded copy as an
arithmetic intervention. Exact export can finish before deciding whether that
runtime path passes parity or needs an unfolded implementation. FP16 mirrors,
quantization and changed reductions are likewise outside exact conversion.

## Smallest denoiser adapter

After export, propose a prepared target context and
`denoise_step(context, x_noisy[A,3], sigma, out[A,3], stream)`, one sample
initially. Native `prepareDiffusion`/`denoiseStep`/`denoise` already expose this
concept ([diffusion.cuh][diffnative], 1754 onward and 2032–2036). The adapter must
accept original `s_inputs`, trunk states, relative features and reference atom
fields. It must preserve a bijection between the original flattened atom order
and native dense slots/gathers, the 32-query/128-key windows, valid-atom masks,
reference-space equality and output order. Similar dimensions do not prove
those indices equal.

Keep original BF16 trunk values when widening them, and use the archived
FP32 diffusion policy with explicit TF32 settings. Disable graphs initially.
Cache invalidation must include target, trunk output, weights, precision and
atom layout. Keep the Python sampler's explicit noise, rotations, schedule and
updates; matching seeds does not establish matching RNG. Compare fixed-input
conditioning, atom encoder, all 24 token blocks, atom decoder and EDM output,
including changed/reset contexts, before sampler integration. Existing
`capture.pt` contains only Pairformer inputs, so new immutable full-feature
and denoiser-input capture is needed for runtime parity, not for CPU export.

## Remaining complete-forward work

1. **Initialization/MSA.** Nucleo projects `s_inputs449 → s_init384`, then
   initializes pair features from `s_init`. Native `pairInitFromSingle=true`
   already supplies that branch, unlike its Protenix2 preset. Nucleo MSA block
   3 omits attention and transition but still performs OPM and pair updates;
   add a loader/loop skip, never dummy trained weights. Sources:
   [nucleo.py][model], 318–333; [pairformer.py][pairformer], 614–625 and 748–760;
   [trunk.cuh][trunk], 930–943 and 2048–2106.
2. **Active Nucleo conditioning.** Implement input atom-template coordinates,
   masks and atom-to-token aggregation; RNA template raw/binned/masked 1D/2D
   profiles, distance features, two-block processing and template averaging;
   and the dedicated contact module's five input features, four blocks and
   single/pair outputs. Stock AF3 templates and helico/Boltz contacts do not
   replace them. Respect `empty_returns_zero=true` and inactive legacy contact
   weights. Parameter reuse alone cannot omit an enabled branch.
3. **Output heads.** Confidence pLDDT/resolved tensors `[24,384,50/2]` become
   `[384,24*50/2]` after permutation; PAE/PDE linears transpose. Preserve actual
   39-bin boundaries, representative atoms, clamp-then-LN, PDE symmetrization
   before projection, and raw 50/64/64/2 logits. Original confidence mutates
   base `z_trunk += z_init` before per-sample clones; the chemical head later
   consumes that same updated base. Neither the native default clone nor
   its full consume mode reproduces that side effect directly.
4. **Chemical prediction.** Add four actual blocks, normalized single plus
   mean-pooled pair `[384+128]`, the 512→256 combiner, 10-channel sigmoid 1D
   head and 7-channel `5*tanh` 2D head. Preserve checkpoint parameters unused
   by the pinned forward rather than inventing consumers. Distogram also
   retains bias and `logits + logits.transpose`, not an average.

These branches and full-return lifetimes remain necessary for complete
forward equivalence. A fitting 1,434-token trunk does not establish that full
diffusion/confidence/output residency fits the 6 GiB Dell; the observed CP11
sample count and memory policy are detailed in [EXECUTION.md](EXECUTION.md).

[weights]: https://github.com/sokrypton/colabfold-cpp/blob/91cd02173fc13bca227ce3a5d749396fd86a508b/featurise/af3_weights.h
[atom]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/atom.cuh
[diffnative]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/diffusion.cuh
[trunk]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/trunk.cuh
[embed]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/embedders.py
[model]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/nucleo.py
[pairformer]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/pairformer.py
