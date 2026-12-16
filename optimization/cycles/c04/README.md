# C04: bounded strict FP32 attention

C02 cooperative attention was correct but slower. C04 tests packed QKV, strict FP32 cuBLAS products, fused bias/mask/softmax and gated scatter with bounded device scratch. It changes only D32 pair attention. See ATTENTION.md for arithmetic, memory and integration details.

The semantic probe has 24 cases, adding a chunk boundary that splits a head group. It gates two actual one-block cells at128/256tokens. Each cell compares the original fused-LayerNorm Nucleo, unchanged native baseline and C04 attention in one DSO. All packing/GEMM/softmax/gating costs are timed; setup is separate. Same original/changed/original controls, FP32TF32off, RMS1e-4/scaledmax1e-3,18rotating pairedrounds,>=1GiB headroom, VMMoff, stable counters and separate trace. No precision relaxation or candidate promotion before evidence.

C03's separate frozen environment and isolated layernorm_cache are used. A prior shared-cache rebuild is retained in C03/LAYERNORM_CACHE.md; the actual cache binary is pinned before dispatch.

## Commands

Date2026-12-16; local working directory /Users/jward/code/geneweaver-protein-dna. Remote cycle /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04.

CPU build: `. ../c01/toolchain/env.sh && . ../c01/headers/env.sh && CUDA_VISIBLE_DEVICES='' ../c03/.venv/bin/python build.py`. Outputs build_receipts/<UTC>, build.json and stack_stage.so.

GPU entry: `uv run --frozen --no-sync python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/run.v1.json`. Output export_attempt01; source/input pins manifest.v1.json. One shared Dell lock, bounded controller, no cloud.
