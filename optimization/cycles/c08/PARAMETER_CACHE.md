# C08 invariant parameter cache

`parameter_cache.py` adapts only the supplied original `PairformerBlock`
instances during an explicit context. It preserves the original FP32 parameters,
BF16 activations, fused LayerNorm and CuEq kernels, operation order, masking,
residuals, chunking, and Torch fallback branches. Numerical parity and performance
remain to be measured by the separately owned C08 harness; no GPU was used to
develop this adapter.

```python
from parameter_cache import ParameterCache

# Construct, load, move, and eval() the distinct checkpoint blocks first.
# Parameters must be ordinary versioned tensors, not inference-mode tensors.
with torch.no_grad(), ParameterCache(candidate_blocks) as cache:
    cache.prepare()                         # outside measured execution
    cache.validate()
    token = cache.snapshot()                # JSON-compatible metadata
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
        # Warm both arms, then run the separately specified comparisons/timing.
        output = run_original_stack(candidate_blocks, inputs)
        cache.validate()                    # outside timing; no device reads
        assert cache.snapshot() == token
# Original instance forward attributes are restored, including on exceptions.
```

The default affine cache dtypes are `(torch.bfloat16, torch.float32)`; the optional
`dtypes=` argument accepts a nonempty subset. The API supports one or more actual
distinct blocks, including all 48; it rejects shared submodules, existing forward
adapters, missing fused LayerNorms, and blocks without two triangle modules.
Training or grad-enabled forwards call their original bound methods directly.
Only eval/no-grad execution uses the cache. No activation tensors are cached.

## Exact changes and source guards

The adapter verifies full source-file SHA256 values in `SOURCE_PINS` and raw
`inspect.getsource()` hashes in `FUNCTION_PINS` before installing any methods.
The source is Nucleo revision `030a0045a32b4961a38cdaddc690b4726255287a`, already
pinned by the preceding study. Two private function clones use copies of the
original globals dictionary; no original module globals or class methods change.

| Original function | SHA256 | Changed expression |
| --- | --- | --- |
| `FusedLayerNorm.forward` | `d2c052e3d9a7a965d30e4a4c69004de327d9b3b0ac2e9294adda8b19a653a703` | Its CUDA `.apply` call receives cached `weight.to(input.dtype)` and `bias.to(input.dtype)` results. CPU fallback is unchanged. |
| `FusedLayerNormAffineFunction.forward` | `c28d01ff49bb13ead833fb9d8272634478d0c7d4c363a29756d625cb446b1c93` | None; checked and called unchanged. Its internal same-dtype `.to` returns the cached tensor. |
| `TriangleMultiplicativeUpdate.forward` | `351bb28078ca8930b207d11a24e85d6217add6cb22dd28fd88bbac6621836e3b` | Only the two expressions `torch.cat([linear_a_p.weight, linear_b_p.weight], 0)` and the corresponding `a_g/b_g` concatenation are replaced. |

`prepare()` runs those exact `.to(dtype)` and `torch.cat(..., 0)` operations.
Triangle concatenations remain FP32 in this benchmark; there is no blanket BF16
parameter conversion. Direct CuEq normalization, projection-output, and
output-gate weight arguments are unchanged. The pinned Nucleo triangle method has
no other constructed projection weights. CuEq 0.9.1's internal explicit
`maybe_to` conversions remain per-call; this candidate does not cache every cast.
The C03 `BackendAudit` observes actual function calls with `sys.setprofile`, which
continues to see CuEq calls from the private forward clone. An instrumentation
change that replaces original module globals after context entry is outside this
adapter's contract.

At the actual 128-channel width, four FP32 `[256,128]` concatenations per block
add 524,288 bytes, or 24 MiB for 48 blocks. BF16 affine caches add a small amount
reported exactly by `snapshot()["allocated_bytes"]`; FP32 identity aliases are
excluded from that byte count. The cache intentionally prepares all targeted
norms, including triangle norms bypassed by the CuEq fused path.

## Lifetime and invalidation

Each source key includes tensor identity, data pointer, version counter, device,
dtype, shape and stride. Every cached lookup checks current source metadata.
A changed/missing key or an unsupported activation dtype raises
`CacheInvalidated`; it never launches a lazy allocation or conversion. Call
`prepare()` explicitly outside timing to refresh ordinary parameter changes.
Calling `prepare()` with unchanged entries preserves their pointers and generation.
`validate()` also checks cached-value versions and installed instance forwards.
`snapshot()` records generation, keys, source/cache signatures, pointers and bytes;
it contains no tensor values and performs no CUDA synchronization.

Raw storage or `.data` writes can bypass PyTorch version counters. After such a
write call `invalidate()` followed by `prepare()` outside timing. Concurrent
parameter mutation is unsupported. Prepare and use on the same ordered stream,
or establish the required stream dependency before use. Keep the context alive
while outputs or CUDA graphs require its cached tensors. Graph replay bypasses
Python invalidation checks: validate outside replay and recapture after any cache
rebuild. Parameter changes inside an outer autocast context also require the
caller to refresh that independent PyTorch AMP cache.

## Local verification

Working directory: `/Users/jward/code/geneweaver-protein-dna`, 2026-12-16.

```sh
.venv/bin/ruff check --no-cache plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/parameter_cache.py
.venv/bin/ruff format --no-cache --check plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/parameter_cache.py
.venv/bin/mypy --cache-dir /private/tmp/c08-parameter-cache-mypy --follow-imports=skip plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/parameter_cache.py
```

CPU-only source/AST checks compare all pins with the local immutable source,
verify the exact replacement sites, and compile the transformed function bodies
without loading Torch. The local environment has no Torch; no runtime numerical,
allocator, or performance claim follows from these checks.
