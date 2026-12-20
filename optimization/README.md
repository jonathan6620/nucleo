# Nucleo optimization snapshot

**Dell XPS, 20 December 2026.** The [opt-in cache](RUNBOOK.md#dell-sampler-cache)
reduced median warm prediction time by 13.6% on the 128-token benchmark.
The production code lives in [the model package](../nucleo/model/dell_cache.py).
The experiments and their controls are preserved here.

Read [PROGRESS.md](PROGRESS.md) for results, blockers and the ordered completion
plan, [RELATED_WORK.md](RELATED_WORK.md) before selecting the next implementation,
and [ARTIFACTS.md](ARTIFACTS.md) before attempting reproduction.

| Path | Contents |
|---|---|
| `cycles/c01`–`cycles/c21` | CUDA candidates, equivalence harnesses, benchmark controllers and historical design notes |
| `cycles/c22`–`cycles/c28` | [Triangle timing, tiled CUDA kernel and repeatability controls](DELL_20261220.md) |
| `cycles/c29`–`cycles/c30` | [Fused BF16 input and output projections, gates and residual](DELL_20261220.md#projection-and-gate-fusion) |
| `cycles/c31` | [Packed normalization for BF16 triangles](DELL_20261220.md#packed-normalization) |
| `cycles/c32`–`cycles/c33` | [Full-depth BF16 routing and attention layout checks](DELL_20261220.md#bf16-across-48-blocks) |
| `cycles/c34` | [Cached, uncached and native denoiser comparison](DELL_20261220.md#native-denoiser-check) |
| `cycles/c35`–`cycles/c36` | [Pair transition and attention output copies](DELL_20261220.md#pair-transition) |
| `cycles/c37`–`cycles/c39` | [Native activation probes, TF32 controls and deterministic GPU scatter](DELL_20261220.md#denoiser-precision) |
| `cycles/c40` | [Native cache lifetime, invalidation and paired step timing](DELL_20261220.md#warm-native-denoiser) |
| `cycles/c41`–`cycles/c44` | [Full prediction controls, timing and package replay](DELL_20261220.md#complete-prediction-cache) |
| `test_dell_cache.py` | CPU checks of device and memory admission, scope cleanup and timing harness |
| `verify_dell.py`, `test_dell_routes.py` | Check recovered receipts, GPU traces, exact outputs and generated worker routes |
| `native_port/` | Nucleo weight mapping, reversible FP32 export, atom-layout oracle, denoiser ABI/adapter, capture and comparison code |
| `native_port/capture_env/` | Original-runner capture helpers and frozen Python dependencies |
| `dell_xps/` | Local development environment, frozen dependencies and historical setup helpers |
| `fp32_replay/`, `fp32_resident/`, `resident_replay/`, `repairs/` | Earlier replay implementations and diagnostic source |
| `SOURCE_MANIFEST.json` | Size/SHA-256 provenance for every copied file |
| `RESULTS.json` | Compact result index and hashes of the retained original evidence |
| `RUNBOOK.md` | Enable the sampler cache, verify the snapshot and reproduce the study |

The copied source and historical notes are byte-for-byte snapshots. Their paths,
instructions and claims of pending work refer to the original study at the time
they were written. See **PROGRESS.md** for current status. The local `PAUSED`
file belongs to the archived December 16 source manifest. Historical launch scripts
are not a portable installation interface. The original evidence remains in the
study archive; large fixtures, weights and binaries are not tracked here.
