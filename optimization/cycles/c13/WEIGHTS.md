# C13 single-transition weight storage

This is a new inference storage candidate, separate from the blocked C11 run.
It preserves the original BF16 autocast policy and warm AMP cache. Neither the
512 MiB free-memory floor nor the 256 MiB allowance changes. Full-size admission
remains blocked until the separately owned strict crop comparison passes and a
fresh process measures sufficient free memory under the unchanged admission rule.

`prepare_weights.py` converts only these parameters, on CPU immediately after
loading the unchanged FP32 checkpoint into eval modules:

| Exact parameter name | Shape | Original → prepared dtype |
| --- | --- | --- |
| `single_transition.linear_no_bias_a.weight` | `[1536,384]` | FP32 → BF16 |
| `single_transition.linear_no_bias_b.weight` | `[1536,384]` | FP32 → BF16 |
| `single_transition.linear_no_bias.weight` | `[384,1536]` | FP32 → BF16 |

The other 54 parameters per block stay FP32, including every LayerNorm affine,
CuEq parameter, pair-transition weight, and attention weight. No module/class
forward, activation, residual, chunk policy or global dtype changes. Preparation
constructs replacement `Parameter` objects with unchanged `requires_grad` flags;
it never modifies the retained original CPU checkpoint or an original model arm.
Use newly constructed candidate modules without optimizers or external parameter
aliases. All casts are staged before assignment; assignment failure restores the
original parameters. Repeating preparation on already converted modules fails.

## Source and numerical contract

The pinned Nucleo source revision is
`030a0045a32b4961a38cdaddc690b4726255287a`. Repository search found
`single_transition` only at its constructor and the two residual branches in
`PairformerBlock.forward` (`pairformer.py:114,255,262`). The target `Transition`
calls its three `Linear` modules; each has `precision=None`, no bias, and calls
`F.linear(input,self.weight,self.bias)` (`primitives.py:98–111,176–241`). No direct
read or alternative use of the three weights was found in the pinned model tree.
The eval operation order, in-place SwiGLU operations and residual remain original.

Torch 2.8 autocast converts eligible FP32 leaf weights with `.to(BF16)` and caches
the result; BF16 weights already match the requested dtype. C13 stores that BF16
operand ahead of CUDA placement, avoiding the redundant GPU FP32 master and AMP
mirror. CPU and CUDA conversion equality is a required empirical control, not
assumed from storage arithmetic. See [Torch 2.8 autocast implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/autocast_mode.cpp#L110-L133).

Exact file guards in `SOURCE_PINS`:

| Source | SHA256 |
| --- | --- |
| `nucleo/model/modules/pairformer.py` | `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544` |
| `nucleo/model/modules/primitives.py` | `1445d760753f4eb58d68344980d6fefd467c081bbbaa665e3a1293c1f75452ef` |

`FUNCTION_PINS` additionally checks exact `inspect.getsource()` hashes for
`PairformerBlock.forward`, `Transition.forward` and `Linear.forward`. Preparation
rejects changed classes/source, instance adapters/hooks, shared parameter storage,
noncanonical widths, non-FP32 inputs, nonfinite selected weights or BF16 overflow.

This specialization is supported only for eval/no-grad inference under CUDA BF16
autocast with its cache enabled. For training, FP32 execution or another precision
policy, reload the retained FP32 checkpoint into fresh modules; converting these
rounded weights back to FP32 cannot recover the originals. No automatic forward
guard or fallback is installed: the caller validates the required execution
context outside measured work and must preserve it throughout execution.

## Interface and accounting

```python
from prepare_weights import prepare_single_transition_weights, validate_prepared_weights

# Keep states loaded on CPU. Load each state into its distinct eval candidate.
receipt = prepare_single_transition_weights(candidate_blocks)  # CPU, before AMP/CUDA
validate_prepared_weights(candidate_blocks, receipt)
for block in candidate_blocks:
    block.cuda()
token = validate_prepared_weights(candidate_blocks, receipt)  # new device token
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
    assert validate_prepared_weights(candidate_blocks, receipt, require_runtime=True) == token
    # Warm, validate, measure and trace original forwards in the separate harness.
    assert validate_prepared_weights(candidate_blocks, receipt, require_runtime=True) == token
```

The JSON receipt records source pins, whitelist, layout, original/cast CPU byte
hashes and byte inventory. Validation returns a compact hash of all parameter
identities, pointers, versions, devices, dtypes, shapes and strides without tensor
reads/copies/casts. CPU→CUDA placement changes the token by design; capture it
after placement and compare around later work. Validation does not detect raw
`.data` writes bypassing version counters or prove checkpoint identity. The
comparison harness independently checks all values against the original states,
including bitwise equality to CUDA FP32→BF16 casts for all 144 selected weights.

| Logical storage across 48 actual blocks | Original bytes | C13 bytes |
| --- | ---: | ---: |
| Selected parameter storage | 339,738,624 | 169,869,312 |
| All parameter storage | 589,602,816 | 419,733,504 |
| Eligible persistent AMP casts | 259,756,032 | 89,886,720 |
| Parameters + eligible casts | 849,358,848 | 509,620,224 |

Expected reduction is **339,738,624 bytes (324 MiB)**: 162 MiB from parameter
storage and 162 MiB from avoided AMP mirrors. This is logical storage, excluding
allocator rounding/slack, workspaces and context. The previous unexplained 50 MiB
allocation is neither assumed removable nor subtracted. Actual free memory and
stable allocation counters must be observed before any full-size allocation.

## Local checks

Working directory `/Users/jward/code/geneweaver-protein-dna`, 2026-12-16:

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/prepare_weights.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/prepare_weights.py
.venv/bin/mypy --cache-dir /private/tmp/c13-prepare-weights-mypy --follow-imports=skip plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/prepare_weights.py
```

Bounded CPU checks verify source/function pins, syntax, exact whitelist and byte
arithmetic against the saved 57-key shapes. Local Torch is unavailable; no GPU,
Dell commands, conversion-parity or output-parity tests were run during helper
development. Required next evidence is unchanged strict/bitwise all-48 crop
comparison at N128 and N256 before a new full-size admission attempt.
