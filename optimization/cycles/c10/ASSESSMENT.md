# C10 triangle intermediate lifetime

All outputs are bitwise equal across48 trained layers and three input panels at both crops. The candidate changes only when dead intermediate references are released.

| Tokens | Paired original/candidate speed | Whole-stack peak reduction | Minimum free memory |
| --- | --- | --- | --- |
| 128 | 1.0101 | 0 bytes | 3.78 GiB |
| 256 | 0.9985 | 0 bytes | 3.65 GiB |

No consistent speed or whole-stack peak-memory improvement was measured at these crop sizes. The source predicts a smaller triangle peak at full size, but that remains unmeasured. Keep a separate admission-controlled full-size comparison; do not promote based on the estimate. All 14 recovered files passed SHA256 and size verification.
