# C03: triangle projection/gate fusion

The C02 attention and transition candidates passed equivalence but added no speed. This separate cycle uses the unchanged C01 native implementation as baseline and changes only outgoing/incoming triangle projection and gating. See TRIANGLE.md for exact layout and arithmetic.

Two cells use the actual first trained block at N128/N256, FP32 with TF32 off. Each cell compares original fused-LayerNorm Nucleo, native baseline and candidate4. Inputs/weights, masks, original/changed/original checks, 18 rotating paired timings, memory counters and separate profiler controls match C02. The widened transition and C02 attention changes are excluded. Pass gates: RMS1e-4/scaledmax1e-3 vs original, tighter native comparison, >=1GiB free, no native VMM, stable counters, no allocator retries/OOM, no observed host transfers or runtime/driver allocations. Incomplete profiler driver coverage is disclosed.

Scope is one block and two crops. Genuine trained-stack and production mixed-precision tests are prepared independently and will use separately frozen manifests/audits. No full-fold speed or production promotion is inferred. Retain all failures.

## Commands

Working directory: /Users/jward/code/geneweaver-protein-dna. Date: 2026-12-16. Exact source/checkpoint/environment pins are in manifest.v1.json and build.json. Remote cycle path is /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03.

CPU build on Dell: `. ../c01/toolchain/env.sh && . ../c01/headers/env.sh && CUDA_VISIBLE_DEVICES='' .venv/bin/python build.py`. Outputs: build_receipts/<UTC>/ and stack_stage.so.

Audited GPU dispatch: `UV_CACHE_DIR=/private/tmp/nucleo-c02-uv-cache uv run --frozen --no-sync python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/run.v1.json`. Output: export_attempt01. One Dell GPU lock; <=240s per cell, <=1500s cycle, <=1800s external. No cloud allocation.
