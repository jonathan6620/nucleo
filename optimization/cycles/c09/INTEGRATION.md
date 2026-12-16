# C09 integration and amortization review

2026-12-16; source/result inspection only, no Dell work or implementation.
**The cropped steady-state result does not justify production promotion or a
per-fold speedup claim.** Use the clean v2 retry (`export_attempt02`), whose
strict numerical, changed-input, stream and allocator gates passed both cases.

| Full 48-block crop | Median paired eager/graph ratio | Median paired saving, ms | Graph preparation, ms | Conservative break-even |
| --- | ---: | ---: | ---: | --- |
| N128 | 1.136754 | 23.671791 | 1160.643760 | 50 subsequent stack calls |
| N256 | 0.995950 | -3.793945 | 4283.245754 | None at the observed saving |

Saving is `median_i(eager_ms[i] - graph_ms[i])`, calculated within each of six
alternating pairs. It is not the difference of independent arm medians
(N128: 195.740654 - 173.707718 = 22.032936 ms). The simple conditional model is
`setup + R * graph_time` versus `R * eager_time`: N128 needs
`ceil(1160.643760 / 23.671791) = 50` post-setup invocations. Its preparation
includes 603.016342 ms warmup, 315.360541 ms capture and 176.443215 ms priming,
plus resets/checks/other overhead. Even capture alone represents 13.32 paired
savings, requiring 14 calls if the other preparation were free. These are
pilot-based planning estimates, not measured prediction latency. Input copies,
pipeline integration, other stages and different activation distributions can
change the balance. N256 is neutral/slower and has no positive measured
amortization point.

## Actual reuse scope

`runner/predict_rna.py:500–519` opens one `no_grad`/autocast model call per
`predict`. The runner/model persist across the external seed/target loop
(`:770–773,844,988`), but that autocast context exits after each prediction.
PyTorch 2.8 clears cached parameter casts when the outermost context exits.
Retaining the model's FP32 weights and the C08 parameter cache does **not** retain
all AMP-generated BF16 weight tensors referenced by the current graph.
Re-entering autocast later does not make those old addresses safe. The C09
wrapper therefore cannot be carried across current `predict` calls unchanged.
[PyTorch context exit](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/amp/autocast_mode.py#L368),
[cast-cache implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/autocast_mode.cpp#L110).

Within one prediction, `main_inference_loop` iterates `N_model_seed`
(`nucleo.py:654`); each calls the recycle loop (`:372`) and its main Pairformer
stack once per cycle (`:507`). Defaults are `N_model_seed=1`, `N_cycle=10`
(`configs_base.py:232–234`): ten compatible stack calls, below the N128 estimate.
The five diffusion samples and 200 diffusion steps begin after the trunk
(`nucleo.py:722–795`) and do not multiply its graph reuse count. Do not increase
seeds or recycles merely to amortize this optimization. The separate evaluation
runner also enters autocast per sample (`inference_rna.py:1119`) and can choose
FP32 or BF16 by target size; it is not an existing persistent BF16 session.

## Smallest honest integration route

The narrow hook is the main `pairformer_stack(s, z, ...)` call after recycling,
template/MSA and conditioning updates. Keep those updates, random diffusion,
confidence and output processing outside capture. Copy each invocation's live
`s/z` into stable graph inputs, establish stream dependencies and preserve
consumers before overwriting outputs. A graph can serve later recycles within
the current prediction's AMP scope; destroy it before that scope ends. This
requires integration and end-to-end measurement, and current setup costs do
not support enabling it by default for ten recycles.

Amortization across predictions requires a **new bounded inference-session
lifetime**: one continuous AMP cache scope, unchanged model/parameter owners,
and a retained graph for compatible calls. Preserve the original autocast
policy for nonmodel work rather than unintentionally widening BF16 arithmetic.
Destroy graphs before ending/clearing that scope or changing weights. This is
the smallest ownership change that could reuse the measured graph; it is not
implemented or validated. Capturing with AMP caching disabled is a separate
possible design that captures repeated casts, with new costs and validation;
it cannot inherit C09's current timings.

Feature **values** may change because the graph consumes refreshed `s/z`, not
cached activations. Shape/stride, BF16 boundary, device, checkpoint, block count,
CuEq/backend settings, chunk size (256 here), mask behavior (`None` here), and
training/dropout mode must remain compatible. A different token shape needs a
new capture and setup cost; multiple resident graphs need bounded ownership
and the same memory-headroom audit. Recycling count changes the number of calls,
not the captured one-stack program. Variable upstream features, large-target
memory policy and full N1434 behavior remain outside these crop measurements.

`inference_dropout=True` explicitly puts the Pairformer stack in training mode
(`predict_rna.py:467–476`), and its in-place path then samples dropout
(`pairformer.py:151–166`). C09's deterministic/RNG-unchanged contract excludes
that mode. Retain eager execution for it; never freeze masks or disable requested
dropout to obtain reuse. A future stochastic graph needs its own RNG/seed tests.

## Pinned evidence

Nucleo commit: `030a0045a32b4961a38cdaddc690b4726255287a`.
Source paths below are relative to the pinned C01 `nucleo_source/` checkout
(locally `/private/tmp/nucleo-cuda-review-20261216/nucleo/`).

| Source | SHA256 |
| --- | --- |
| `runner/predict_rna.py` | `e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8` |
| `runner/inference_rna.py` | `27a73805637fe8b95abc7c6e2e3946bc8fb6acedfaea41cdbaf0359f84e931e9` |
| `nucleo/model/nucleo.py` | `7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d` |
| `nucleo/model/modules/pairformer.py` | `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544` |
| `configs/configs_base.py` | `7424382c529db3a037be38e9592c207596682fc80df69d7b7ee325b03b92e029` |
| `configs/configs_inference_rna.py` | `e988fce384172affb25afce27d130bbe9626c2797e8371840337dfac31af8162` |

C09-relative artifact pins:

| Artifact | SHA256 |
| --- | --- |
| `graph_runtime.py` | `d4d73c718833a5d74ec6d8c9a550f3a71e4f565aee1b8aa6dbde969e4e20cdde` |
| `compare_original_v2.py` | `124de950edec6aaf60b54d3d3d92aa5b305a52e57718466c610c556a2db149c5` |
| `export_attempt02/n128_d48/result.json` | `864b4619fbbe852a68f56144d1c31850cdb13e8b16707b8f50ec1800d4209413` |
| `export_attempt02/n256_d48/result.json` | `589820a7122a8dec7fca32d9bd7d05409d87eefd6baca15bea0c0b2aa7a15623` |
