# C08 original arithmetic parameter cache

All48-layer comparisons pass strict gates at N128/N256; exact-equality status and paired speed ratios are recorded below. Both arms use original BF16/CuEq arithmetic and one outer warm autocast context. This is a cropped stack benchmark, not a whole-fold speed result.

| Tokens | Status | Exact output | Paired speed ratio | Minimum free GiB |
| --- | --- | --- | --- | --- |
| 128 | passed | True | 1.0063 | 3.74 |
| 256 | passed | True | 1.0003 | 3.61 |

Ratios are original/candidate; above1 is faster. Six paired technical repeats on one Dell RTX4050. Input resets and cache preparation are outside measurements. Timing and the separate trace use resident working tensors and weights. All 14 recovered files passed SHA256 and size verification.

The measured gains are negligible (0.63% and0.03%); do not select this as a standalone speed improvement. It is numerically eligible for the separate graph test. The first attempt is retained but excluded from speed claims because a brief CPU check may have overlapped timing. Both attempts passed all numerical and residency gates. No whole-model promotion follows from these cropped results.
