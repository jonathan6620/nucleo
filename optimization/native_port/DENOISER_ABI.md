# Single-denoiser ABI proposal

Implement a separate FP32 denoiser adapter around native `prepareDiffusion` and
`denoiseStep`, keeping Nucleo's feature construction and sampler. The first
admitted mode should be one sample with the original **uncached** diffusion
contract, on captured N128/N256 inputs. This is a source-supported implementation
proposal, not an executable ABI or a parity/speed result. No build or GPU work
was performed for this note (16 December 2026).

[EXECUTION.md](EXECUTION.md) owns the complete-forward contract and CP11 policy;
[WEIGHT_MAP.md](WEIGHT_MAP.md), [module_map.json](module_map.json) and the frozen
[identity exporter](EXPORT_DIFFUSION.md) own the canonical weights. The exporter
preserves all 769 FP32 source tensors as 737 reversible records (813,031,748
bytes). It intentionally does not produce a stock runnable native model.

## Entry, ownership and arithmetic policy

The proposed entry replaces only `DiffusionModule.forward` for an admitted
call. Leave original `generator.sample_diffusion`, noise schedule, initial noise,
rigid augmentation, churn, Euler updates, sample ordering and RNG consumption
unchanged. Preserve all original output heads and returned dictionaries.

At CP11 N1434, `update_inference_configs` sets diffusion `skip_amp=True`
([runner][runner], 711–729). The decorator disables AMP and widens direct floating
tensor arguments to FP32; it does **not** recursively cast the feature dictionary
([torch_utils][torch_utils], 75–102). Thus inputs retain the values of the original
BF16 trunk when widened. Also retain the actual schedule values: Nucleo builds
the schedule in `s_inputs.dtype` before this widening ([model][model], 754–795).
Do not regenerate a nominally equivalent FP32 schedule. Capture the resolved
TF32/backend policy and use it in both arms; `skip_amp` alone does not establish
TF32-off. No FP16/BF16 scratch, weight mirrors, FP8 or quantization is admitted in
this FP32 prototype.

A minimal C ABI can use five operations, with versioned view/config structs:

```c
int nucleo_denoiser_create(const WeightIndex *, const Config *, void *stream,
                          Denoiser **out);
int nucleo_denoiser_bind(Denoiser *, const FeatureView *, const TrunkView *,
                        const CacheView *, uint64_t generation, void *stream);
int nucleo_denoiser_step(Denoiser *, const float *x_flat, const float *sigma_device,
                        float *out_flat, void *stream);
int nucleo_denoiser_stats(Denoiser *, Stats *out);
int nucleo_denoiser_destroy(Denoiser *);
```

`step` enqueues one `[A,3] → [A,3]` FP32 call with a device FP32 sigma scalar.
Use the existing `deviceLevel` path, disable precomputed conditioning, and do
not synchronize merely to read sigma on the host. `sigma_data=16` is fixed by
the checkpoint. The caller supplies distinct output storage and retains every
borrowed pointer until completion. Native `dn.out` is scratch: scatter it into
the caller's flat output before returning, on the same explicit stream.

Initially admit one loaded model, one active target and one execution thread.
Native `M`, stream, weight and scratch caches do not establish independent
concurrent contexts. Bind the same stream used at creation; use legacy stream
handle 1 for the first original-module comparison. Producers and consumers on
other streams require caller events. Pin source/config/weights and track pointer,
shape, dtype, device and generation tokens. Any target, trunk value, weight,
layout, precision or cache-mode change invalidates prepared state. Keep owners
alive, reject stale views, and perform teardown outside measurement.

## Required views and exact layout

| View | Required content |
| --- | --- |
| Trunk | Original `s_inputs[N,449]`, `s_trunk[N,384]`, `z_trunk[N,N,128]`, widened as the original skip-AMP call does; actual token validity. |
| Relative features | Original `relp[N,N,139]` in its captured dtype/order; bind its rows directly before the trained 139→128 projection. Native ID-based `pairFeaturesK` is not the initial source of these features. |
| Atom features | Original `ref_pos[A,3]`, `ref_charge[A]`, `ref_mask[A]`, `ref_element[A,128]`, `ref_atom_name_chars[A,4,64]`, `ref_space_uid[A]`, `atom_to_token_idx[A]`, `atom_to_tokatom_idx[A]`. Preserve feature dtypes or reject unsupported ones before execution. |
| Local windows | Original `d_lm[B,32,128,3]`, `v_lm[B,32,128,1]`, and `pad_info`, where `B=ceil(A/32)`; retain template fields/config even when inactive in this branch. |
| Per call | Original noisy coordinates in flat atom order and current sigma; caller-owned flat output with the identical order. |

Pass all 449 input columns directly in
`[atom384 | restype32 | profile32 | deletion_mean1]` order. Native
`buildTargetFeat` builds a different 447-column layout and must not run here.
Single conditioning is `[s_trunk384 | s_inputs449]`, width 833, with
`padSingleCondUnknownDna=false`. No category or feature-axis removal is allowed
([diffusion.cuh][native_diffusion], 219–321).

Define `dense[a] = 24*atom_to_token_idx[a] + atom_to_tokatom_idx[a]`. Validate
bounds, uniqueness and a complete inverse for every one of the A flat atoms;
fill only the remaining dense slots as padding. Query row `(b,q)` represents
flat atom `32*b+q`; key row `(b,k)` represents `32*b+k-48`. Invalid rows have
zero gather masks. Populate token-atoms→queries, queries→keys,
queries→token-atoms and token→query/key gathers from these exact indices. The
queries→keys indices refer to query layout, so
`keysUidFromQueriesLayout=true`. These rules follow the original rearrangement
([primitives][primitives], 305–408), not a native atom vocabulary convention.

Keep **physical presence** and **reference availability** separate. Presence is
one for every original flat atom, including atoms with `ref_mask=0`.
`ref_mask` masks the original reference embedding only. Native preparation
currently uses it again for query/key masks, trunk-conditioned activations,
aggregation counts and final outputs ([atom.cuh][atom], 1304–1337, 1562–1585;
[diffusion.cuh][native_diffusion], 1705–1714). Route those roles to physical
presence while retaining the original reference mask in its embedding. Original
aggregation counts all flat atoms ([transformer][transformer], 913–966;
[model utils][utils], 259–281). Do not assume the masks coincide.

Bind original `d_lm`, `v_lm` and padding masks in a small atom-pair preparation
hook. Original pair construction separately masks the offset term, then adds
the distance and validity terms, trunk pair, row/column terms and MLP
([transformer][transformer], 768–824, 940–957). Native `atomPairK` reconstructs
positions/UID equality and changes this ordering. Direct binding also avoids
silently losing UID equality through native int→float conversion. If compact
one-hot lookup inputs are used, prove element/name features are exactly one-hot
or all-zero, and round-trip every category; never replace arbitrary features
with `argmax`.

For local attention, physical query/key padding—not `ref_mask`—is authoritative.
Original padding uses `-1e10` ([primitives][primitives], 482–497), while native
`keyMaskedAtomAttention` uses `-1e9` with its mask expression ([atom.cuh][atom],
550–551). Carry the original padding-bias semantics explicitly in the bridge;
do not infer equality from the flag name. `maskAtomActPerBlock=true` applies
only to padded query rows; valid flat atoms remain active.

## Configuration and weight binding

Reject unresolved or incompatible metadata rather than borrowing a Protenix2
preset. Required native metadata/flags are:

| Family | Exact Nucleo configuration |
| --- | --- |
| `diffusion.conditioning` | pair/trunk-pair 128, sequence/trunk-single 384, target 449, relative 139; projected relative features true, split pair conditioning false; pair norm input 256, single norm input 833; two pair and two single transitions, factor 2; checkpoint Fourier constants. |
| `diffusion.transformer` | channels 768, heads 16, dimension 48, conditioning 384, pair 128; six superblocks × four actual blocks, transition factor 2, per-block pair norm; residual enabled, `chaiAdaLn=false`. |
| Encoder/decoder | channels 128, pair channels 16, four heads × 32, three blocks each, transition factor 2, per-token width 768; separate per-block pair norm/projection and chained query-then-key adaptive LN. |
| Atom/reference | `atomReference.channels=128`; dense 24; query/key 32/128; actual N and `ceil(A/32)` subsets; `rawRefCharge=false` (arcsinh); `preTrunkQuery=false`, `chainedAtomLayerNorm=true`, `keyMaskedAtomAttention=true`, `diffusionNoResidual=false`, `chaiAtomStack=false`. |
| Runtime | `NS=1`, `DIFF_HALF=false`, `ATOM_HALF=false`, `DIFF_PAIR16=false`, explicit `pair16=false`, `GRAPHS=false`, adaptive raw mode false; no precomputed noise conditioning, sharding, host parking or paging. |

Use the exported `diffusion.conditioning.*`, `atomReference.*`,
`diffusion.encoder.*`, `diffusion.decoder.*`, and
`diffusion.transformer.superBlocks.{b//4}.blocks.{b%4}.*` names, plus the three
bridge/output weights. Their exact shapes/transforms are in the export ledger;
loader field definitions are [af3_weights.h][weights], 437–684. Diffusion reference
weights are distinct from input-encoder reference weights. Preserve all three
inactive atom-template weights. The pinned `atom_template_inject_mode=input`
keeps their diffusion branch inactive; a request for `both` must remain on the
original implementation until that branch is implemented and validated.

## Cache semantics and the smallest arithmetic intervention

Original uncached mode supplies no `pair_z`, `p_lm` or `c_l`; it computes them
inside every forward. Shared mode prepares them before sampling and clones
borrowed caches when required for in-place operations ([model][model], 754–795;
[diffusion.py][diffusion], 189–206; [transformer][transformer], 885–908).
Native `prepareDiffusion` always prepares retained encoder/decoder/transformer
state ([native diffusion][native_diffusion], 1754–1811).

Therefore `bind` may allocate/layout-bind in the first uncached adapter, but
**each timed step must include `prepareDiffusion` and `denoiseStep`**. Hoisting
preparation out of an uncached comparison would be a separate cache intervention.
Weight-only derived buffers may persist with recorded construction cost. Exact
shape warmup reserves scratch before timing; per-call preparation still executes
its neural work. Shared mode needs explicit immutable `pair_z`, `p_lm`, `c_l`
views with captured ranks and values; reject it initially and leave the original
call active. Never silently reinterpret native retained state as original shared
caches. Report setup, preparation, step and total costs separately.

Keep canonical token pair-LN scales/projections separate. For the first strict
seam test, permit separately labelled FP32 derived packed projections with
scale folding, and the existing adaptive-LN weight folding in
`prepareTransformer` ([native diffusion][native_diffusion], 915–965). Preserve
canonical bytes and record derived hashes, shapes and allocation counters.
These are arithmetic transformations, not reversible export operations. Do not
require a complete unfolded rewrite before testing; unfold a localized boundary
only if the unchanged strict gate fails there. Atom pair LN already has an
unfolded per-block path ([atom.cuh][atom], 1205–1223).

Other explicit FP32 differences needing seam evidence are native two-pass LN
versus original fused LN reductions, concatenated projections and fused residual
adds, native sigmoid/softmax/reduction order, reference embedding lookup/add
order, ordered dense-slot aggregation versus original scatter mean, and EDM
`rsqrt`/reassociation ([native diffusion][native_diffusion], 1689–1714 versus
[original diffusion][diffusion], 559–596). None justifies a tolerance change or
silent low-precision materialization. Diagnostic taps must not switch the
encoder/bridge arithmetic path: native `dtap` presence currently does so around
`denoiseCore` lines 1930–1937. Compare and time one fixed executable path.

## Admission, validation and concrete implementation

Stock FP32 preparation cannot be admitted at N1434 on a 6 GiB card. Its 24×16
retained FP32 pair-logit planes use **3,158,562,816 bytes**. Trunk pair, conditioned
pair and normalized pair each use **1,052,854,272 bytes**. Including the exported
FP32 diffusion weight payload gives a source lower bound of **7,130,157,380 bytes
(6.64 GiB)** before atom work, `dt.flat`, derived weights, features or other model
storage. The existing bounded-bias branch is FP16-only
([native diffusion][native_diffusion], 982–1066). Test crops first; before full
size, implement bounded FP32 block/superblock bias lifetime and account for any
recomputation. Do not silently enable the FP16 branch to fit.

Proposed implementation files, after this design review:

1. `denoiser_bridge.cuh`: original relp/local-pair bindings, presence/reference
   separation, exact flat↔dense gathers and source-anchored native hooks.
2. `denoiser_api.cu`: the explicit-stream C ABI, canonical/derived weight loading,
   fixed metadata, retained ownership, invalidation, error/status and stats.
3. `build_denoiser.py`: isolated staged sources and DSO with full source/output
   hashes and the pinned C03 CUDA/GCC environment. Include native `plm` headers:
   `atom.cuh` includes `../../plm/esm2.cuh` and `export.cuh`; the C05 include
   closure alone is insufficient. No environment installation or native sampler.
4. `denoiser_adapter.py`: scoped replacement of one actual original diffusion
   instance, validation and no-op fallback for unsupported modes; sampler intact.
5. `compare_denoiser.py`: later fixed-input capture and comparison harness, kept
   separate from the implementation and dispatched only by the root controller.

Before timing, require canonical export proof and exact cast/layout/inverse
controls; compare conditioning, atom encoder, each of 24 token blocks, decoder
and final EDM output to original FP32 on identical noisy coordinates and sigma.
Use unchanged parent strict gates **1e-4/1e-3**, report bitwise equality too, and
exercise original/changed/reset inputs, sigma changes, atom holes/ref-mask zeros,
window tails and a new target generation. First N128/N256 seams, then full-size
admission and complete original sampler/output validation. Preserve source,
feature/config and RNG captures. Require stable native/driver/Torch allocation
counters after warmup, at least 1 GiB free headroom, and a separate resident trace
before paired timing. No per-fold speedup follows from a denoiser-only result.

## Source pins

Inspected Nucleo revision `030a0045a32b4961a38cdaddc690b4726255287a`, native revision
`65305ff4581d8ce48e159741ff84da24a31ff04d`, cpp revision
`91cd02173fc13bca227ce3a5d749396fd86a508b`; checkpoint
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.

| File | SHA256 |
| --- | --- |
| `EXECUTION.md` | `1041415689570e273fdd48c3b46579ac3a7be9bb9f89c9dc3d09d4709c5764de` |
| `WEIGHT_MAP.md` | `21b3aef1bb7926789e4cfea0e7e0ca4e828feb3295eb88e648a3ee743317b866` |
| `module_map.json` | `6e3886f7085ae558ad27959aa0edf4c971a15c0f1f49e670fbf37b878e33606a` |
| `export_diffusion.py` | `53b61cd6440f31c5da11f7984eb24e1da8f1c3e52553e4931222a4ea825adad4` |
| Native `diffusion.cuh` | `c99ba2acea89fdb83d69de0c843d56bb23758bde960e6699378d860323e1f988` |
| Native `atom.cuh` | `b0603ebd6a8b214cfa520b9df0b1d3306d2d98eb8fe644cae80af2006fbc09db` |
| Original `diffusion.py` | `7f38674c63880affb59b6743e44285ef4729af7d28e56d0d1e432ec0551b2aad` |
| Original `transformer.py` | `32adb0c09b5fdb06654ea451eecff26761900acbe5a7f2cde038d56e35ba8eb0` |
| Original `primitives.py` | `1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef` |
| Original `generator.py` | `3aece2814476e50fc8532bb93e3399710b1905bfab729f9c18bbb040e8d7f99f` |
| Original `nucleo.py` | `7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d` |

[weights]: https://github.com/sokrypton/colabfold-cpp/blob/91cd02173fc13bca227ce3a5d749396fd86a508b/featurise/af3_weights.h
[atom]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/atom.cuh
[native_diffusion]: https://github.com/sokrypton/colabfold-cuda/blob/65305ff4581d8ce48e159741ff84da24a31ff04d/af3/src/diffusion.cuh
[diffusion]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/diffusion.py
[transformer]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/transformer.py
[primitives]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/modules/primitives.py
[model]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/nucleo.py
[utils]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/model/utils.py
[runner]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/runner/predict_rna.py
[torch_utils]: https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/030a0045a32b4961a38cdaddc690b4726255287a/nucleo/utils/torch_utils.py
