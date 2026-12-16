# Dell cycle commands — 16 December 2026

Working directory: `/Users/jward/code/geneweaver-protein-dna`. Remote study root: `/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216`. Hardware and environment are pinned in each result; later cycles use the C03 frozen Torch/CuEq environment and isolated original LayerNorm cache. No cloud allocation is involved.

Each command below is the audited local entry point. The referenced plan/review pins the exact dispatcher, controller, source, checkpoint and inputs. The controller manifest specifies the precise remote Python argv and immutable output directory. The run receipt records the actual dispatcher invocation and start/finish times. Reproducing a closed run requires a new output directory and new audit receipts; do not overwrite a completed export.

## c01 — review.v1.json, run.v1.json

Started: 2026-12-16T14:37:46.033103+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/run.v1.json
```

## c01 — review.v2.json, run.v2.json

Started: 2026-12-16T14:47:11.079251+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/run.v2.json
```

## c02 — review.v1.json, run.v1.json

Started: 2026-12-16T15:11:34.766821+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c02/run.v1.json
```

## c03 — review.v2.json, run.v1.json

Started: 2026-12-16T15:22:15.790287+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/run.v1.json
```

## c03 — review.stack.v1.json, run.stack.v1.json

Started: 2026-12-16T15:29:37.260614+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/research_plan.stack.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/review.stack.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/run.stack.v1.json
```

## c03 — review.stack.v2.json, run.stack.v2.json

Started: 2026-12-16T15:35:40.647146+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/research_plan.stack.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/review.stack.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/run.stack.v2.json
```

## c03 — review.production.v1.json, run.production.v1.json

Started: 2026-12-16T15:40:18.693708+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/research_plan.production.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/review.production.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c03/run.production.v1.json
```

## c04 — review.v1.json, run.v1.json

Started: 2026-12-16T15:43:45.473434+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/run.v1.json
```

## c04 — review.stack.v1.json, run.stack.v1.json

Started: 2026-12-16T15:52:20.263964+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/research_plan.stack.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/review.stack.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c04/run.stack.v1.json
```

## c05 — review.v1.json, run.v1.json

Started: 2026-12-16T15:56:37.059022+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c05/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c05/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c05/run.v1.json
```

## c06 — review.v1.json, run.v1.json

Started: 2026-12-16T16:03:41.173529+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c06/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c06/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c06/run.v1.json
```

## c08 — review.v2.json, run.v1.json

Started: 2026-12-16T16:23:37.791105+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/run.v1.json
```

## c08 — review.v3.json, run.v2.json

Started: 2026-12-16T16:27:40.913763+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/research_plan.v3.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/review.v3.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c08/run.v2.json
```

## c09 — review.v2.json, run.v1.json

Started: 2026-12-16T16:34:18.890640+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/run.v1.json
```

## c10 — review.v1.json, run.v1.json

Started: 2026-12-16T16:38:28.873486+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c10/run.v1.json
```

## c09 — review.v3.json, run.v2.json

Started: 2026-12-16T16:43:01.554178+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/research_plan.v3.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/review.v3.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c09/run.v2.json
```

## c11 — review.v1.json, run.v1.json

Started: 2026-12-16T16:58:51.543347+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c11/run.v1.json
```

## c12 — review.v1.json, run.v1.json

Started: 2026-12-16T17:21:56.397365+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c12/run.v1.json
```

## c13 — review.v1.json, run.v1.json

Started: 2026-12-16T17:24:49.277104+00:00. Run status: `completed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c13/run.v1.json
```

## c14 — review.v1.json, run.v1.json

Started: 2026-12-16T17:30:00.308897+00:00. Run status: `failed`. Registry status at this log entry: `closed`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/run.v1.json
```

## c14 — review.v2.json, run.v2.json

Started: 2026-12-16T17:31:45.666428+00:00. Run status: `started`. Registry status at this log entry: `planned`.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/run.v2.json
```

## Validation

```sh
.venv/bin/python scripts/research_audit.py check-all
.venv/bin/python docs/reports/scientific_pipeline/validate.py
```

The latest scoped audit check had no issues for this study. Other repositories/studies may have unrelated open audit issues. Numerical and timing conclusions are indexed in [OPTIMIZATION_STATUS.md](../OPTIMIZATION_STATUS.md); local static commands for each candidate are in its COMPARE.md. Each terminal manifest is checked for SHA256 and byte size before closeout.

## C14 resumed full stack and C15 continuation — 2026-12-16

Working directory: `/Users/jward/code/geneweaver-protein-dna`.
C14 run.v2 was interrupted by user pause after a passing depth-2 pilot and is closed in closeout.v2. The explicit resume reused that pilot and ran only full48 in export_attempt02; run.v3/closeout.v3 are complete. Inputs and source are pinned by manifest.v2.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/review.v3.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/run.v3.json
.venv/bin/python scripts/research_audit.py close plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/run.v3.json --record plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/research_results_20261216.json --finding rna_scaffold_prediction --out plans/full-intron-folding/nucleo_native_path_20261216/cycles/c14/closeout.v3.json
```

C15's queued dispatch was rejected before launch when scientific state changed. queue.v1 retains that failure; there was no GPU attempt. Plan.v2/review.v3 explicitly review the new C14 result with unchanged C15 manifest/controls.

```sh
.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/review.v3.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c15/run.v1.json
```

C15 output is cycles/c15/export_attempt01; manifest.v1 pins four cells. Diffusion identity export commands and exhaustive verification are in ../native_port/exports/diffusion_identity_20261216T181434Z/RUN.md.


## 16 December 2026: C15–C17 closeout and denoiser preparation

C15 and C16 pilot runs are closed in their cycle-local research_results_20261216.json and closeout.v1.json. C17 input manifests pin316 sources; both failed relative-output compilation attempt01 and successful absolute-output attempt02 are retained. Build command from remote study root under gpu_cycle.lock, C01 toolchain/header environment and CUDA_VISIBLE_DEVICES='': `cycles/c03/.venv/bin/python -B cycles/c17/build.py --output "$PWD/cycles/c17/build_receipts/attempt02"` (see build.json argv for exact recorded compiler invocation).

Audited run from local repository: `.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/run.v1.json`. The pinned dispatch.py executes Dell cycle_driver.py and recovers export_attempt01. All13 terminal-listed files verified. Closure: `.venv/bin/python scripts/research_audit.py close plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/run.v1.json --record plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/research_results_20261216.json --finding rna_scaffold_prediction --out plans/full-intron-folding/nucleo_native_path_20261216/cycles/c17/closeout.v1.json`.

Native denoiser compilation and CPU ABI checks: native_port/denoiser_builds/attempt01/build.json, RECOVERY.json and abi_layout_check.json; exact commands/logs in native_port/denoiser_builds/dispatch_records. Full-runner CPU input reconstruction and six feature-bundle regressions: native_port/capture_env/attempts/preflight03 and capture_env/README.md; all52 raw feature hashes match the parent. No GPU denoiser equivalence test has run.


## 16 December 2026, C18 repair and C19 original capture

C18 remote build command from study root, under the shared lock with C01 toolchain/header environment: `CUDA_VISIBLE_DEVICES='' cycles/c03/.venv/bin/python -B cycles/c18/build.py --output "$PWD/cycles/c18/build_receipts/attempt01"`. Exact launch wrapper and output are preserved in `cycles/c18/build_receipts/attempt01.launch.py` and `attempt01.dispatch.log`; build compiler argv and all inputs in `attempt01/build.json`. Build took86.34s;135 files verified by `attempt01.recovery.json`.

C18 audited local run: `.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c18/research_plan.v1.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c18/review.v1.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c18/run.v1.json`. Output `cycles/c18/export_attempt01`,12 terminal-listed files verified. Result and closeout.v1 retain the32/36 strict endpoint result and exact LayerNorm repair.

C19 capture used `.venv/bin/python scripts/research_audit.py run plans/full-intron-folding/nucleo_native_path_20261216/cycles/c19/research_plan.v2.json plans/full-intron-folding/nucleo_native_path_20261216/cycles/c19/review.v2.json --stage pilot --receipt plans/full-intron-folding/nucleo_native_path_20261216/cycles/c19/run.v2.json`. The prior run.v1 stopped beforeGPU because the parent inventory was missing remotely; exact pinned file was staged without source changes. Both receipts are closed. Local output `cycles/c19/export_capture_attempt01`;128,107,679 recovered bytes,10 files verified. Original capture retained10 recycles and real firstFP32diffusion entry. See CAPTURE_ASSESSMENT.md and research_results.capture_20261216.json. Capture wall time is not an optimization benchmark.

C19 source staging preserves107 original source hashes in `native_port/denoiser_sources/attempt01` and adds only the pinned prebuilt LayerNorm binary; staging receipt SHA77e8573d58d90446e24c0e0a8ae589bbed28d6a8d44d53dc3876eb6d0b752902. Original C03 cache is read only. Controller cleanup test source/receipt is retained in cycles/c19 and covers actual child/grandchild cleanup on timeout, NVML failure and outerSIGTERM.
