# C13 selected BF16 weight storage

All48 layers and three input panels are bitwise equal at both crops. Every selected GPU weight equals the original GPU FP32-to-BF16 cast; all unselected weights and forward methods are unchanged.

| Tokens | Paired original/candidate speed | Bitwise output |
| --- | --- | --- |
| 128 | 1.000651 | All three panels |
| 256 | 0.998448 | All three panels |

Stored parameters fall from589,602,816 to419,733,504bytes:162MiB. Avoided AMP copies add another expected162MiB. The crop harness holds both models, so its shared memory snapshots do not measure standalone free-memory gain. Full-size admission is tested separately with unchanged limits. No speed gain or whole-fold promotion is claimed. All 14 recovered files passed SHA256 and size verification.
