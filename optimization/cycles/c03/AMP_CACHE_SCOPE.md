# AMP weight-cache scope review

Read-only review on 2026-12-16. No GPU kernels or repository changes were made
during the review. The CPU check below did not initialize CUDA.

## Caller and benchmark scope

Original Nucleo `runner/predict_rna.py:500–519` decorates `predict` with
`torch.no_grad()` and opens one CUDA autocast context around the complete model
call. That context covers `nucleo/model/nucleo.py:654–663` internal model-seed
iterations, `:372–515` recycles, and each Pairformer stack call at `:507`.
`nucleo/model/modules/pairformer.py:362–378` and `nucleo/model/utils.py:857–859`
run the distinct blocks without ending that outer context. External seed/sample
calls at `runner/predict_rna.py:770–773,844` receive a new context per prediction.

C03 `production_probe.py:573–581` creates and exits autocast per reference
operation. Its warmups at `:672–676` therefore do not retain cacheable weight
casts into the timed operations at `:684–693`. This measures resident parameters
with a fresh AMP cache per stack invocation. Later recycles within an original
prediction can reuse eligible BF16 parameter casts. The original caller still
starts a new cache for each external prediction.

PyTorch 2.8 caches eligible FP32 leaf parameters that require gradients when
casting to the autocast dtype; model `.eval()` and `no_grad()` do not change a
parameter's `requires_grad` flag. Outermost autocast exit clears that cache.
See pinned [cached_cast implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/autocast_mode.cpp#L110)
and [autocast context exit](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/amp/autocast_mode.py#L368).

The native implementation returns persistent FP16 weight mirrors from
`colabfold-cuda/af3/src/common.cuh:2582–2606`. This is a cache-lifetime difference,
not evidence of host paging. The identified Torch operations convert resident
GPU tensors' dtypes. The explicit Nucleo CPU spill at `nucleo.py:350–398` concerns
`z_init` for more than 4096 tokens, outside these cropped cases.

Some original work remains per call even with an outer context: fused LayerNorm
uses explicit `weight.to(d)`/`bias.to(d)` at `layer_norm.py:135–162`; triangle
multiplication constructs its FP32 projection/gate concatenations at
`triangular.py:513–514`. An outer autocast context does not itself cache these
explicit operations. No speedup correction can be inferred without measurement.

## Smallest matched control

Keep one outer `torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True)`
open across both arms' warmup and all paired timing rounds. Existing inner
contexts can remain nested. Retain original FP32 parameters, original numerical
operations and strict numerical gates, input resets outside timing, and the
memory/residency checks. This controls later-recycle cache behavior; existing
per-invocation measurements remain separate historical evidence. Do not replace
the model with a blanket BF16 parameter copy, which would change other math.

## Source pins

Nucleo checkout: `030a0045a32b4961a38cdaddc690b4726255287a`.
Local prefix: `/private/tmp/nucleo-cuda-review-20261216/nucleo/`.
The same pinned tree is Dell C01 `nucleo_source/`.

| Relative source | SHA256 |
| --- | --- |
| `runner/predict_rna.py` | `e4596f5379535c3ad12e7e700cfafbe3442b11baafab5b8bc64cc00c295894c8` |
| `nucleo/model/nucleo.py` | `7d4e1bfc4c16337e95366a1e8a6d70238aa1a78a7a8224fe78ebf7711702af7d` |
| `nucleo/model/modules/pairformer.py` | `e29d78e40d624488a266cecdb896aa7d01a8f414cafbaac6e27ba4455abdf544` |
| `nucleo/model/utils.py` | `2206bac4d9e0cc2c3d0b45aae237b887d0e072e9bce3ebc46fe855b82bece480` |
| `nucleo/model/layer_norm/layer_norm.py` | `ec749e68f172d196c2bf0e79e61f58b6dc08632e85241176daf708b956cc2e13` |
| `nucleo/model/triangular/triangular.py` | `2744d0beec418c3fc65891773e461250b9c698211d870acd20e936fb2e3c5486` |

C03 probe SHA256: `c63ceec1afb592922e7135aea69a3e616fe60cfe7c84e0e8a4cb6fc0fbafc916`.
Native checkout: `65305ff4581d8ce48e159741ff84da24a31ff04d`; `common.cuh` SHA256:
`a0fb31ba1b8b68f63ba139ca4bc135a92f66895c8b0bcf535144a95fb6134b65`.
Framework source version: PyTorch `v2.8.0`; installed wheel: `2.8.0+cu128`.

## Exact CPU mechanism check

Executed on Dell from `/home/jward` with C03 Python. This checks cast counts,
not GPU performance. Three calls made three `aten::_to_copy` operations with
separate contexts and one with a shared context, under both `no_grad` and
`inference_mode`; outputs were identical. CUDA remained uninitialized. A prior
Python-dispatch observer missed inference-mode internal casts; the profiler
check below supplies the reported counts. The profiler attempted a device-count
query while GPUs were hidden and reported code 100; no CUDA context or kernel ran.

```sh
study=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 "$study/cycles/c03/.venv/bin/python" -B - <<'PY'
import json, torch
x = torch.ones(4, 8, dtype=torch.bfloat16)
w = torch.nn.Parameter(torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64)
results = {}
for mode in ('no_grad', 'inference_mode'):
    for lifetime in ('per_call', 'shared'):
        with torch.autograd.profiler.profile(use_cuda=False, use_kineto=False) as prof:
            with getattr(torch, mode)():
                if lifetime == 'shared':
                    with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=True):
                        outputs = [torch.nn.functional.linear(x, w) for _ in range(3)]
                else:
                    outputs = []
                    for _ in range(3):
                        with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=True):
                            outputs.append(torch.nn.functional.linear(x, w))
        assert all(torch.equal(outputs[0], o) for o in outputs)
        results[mode + ':' + lifetime] = {
            e.key: e.count for e in prof.key_averages()
            if e.key in ('aten::_to_copy', 'aten::to', 'aten::linear')
        }
assert not torch.cuda.is_initialized()
print(json.dumps({'torch': torch.__version__, 'cases': results, 'cuda_initialized': False}))
PY
```
