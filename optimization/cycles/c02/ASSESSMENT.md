# Cycle 02 assessment

All seven cells completed and all 34 recovered files passed SHA-256 and size verification. All three candidates satisfy the original FP32 equivalence gates and resident-memory controls.

Baseline/candidate median ratios (above 1 means faster):

| Candidate | N128 | N256 |
|---|---:|---:|
| attention | 0.9679 | 0.9380 |
| transition | 0.9952 | 0.9947 |
| combined | 0.9429 | 0.9294 |

Keep the native baseline. These candidates are retained for reproducibility but are not promoted. The transition result is approximately neutral; attention and combination regress. Individual paired observations and traces remain in export_attempt01.

Next: test triangle projection/gate fusion, the actual distinct trained stack, and production arithmetic. C04 targets the measured attention bottleneck with bounded strict FP32 cuBLAS. Full-size/full-model validation remains open.
