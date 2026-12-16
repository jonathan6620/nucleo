# Nucleo optimization snapshot

**Paused at the user's request on 16 December 2026.** This directory preserves
experimental code; it does not install or select an accelerated Nucleo backend.
No full-prediction speedup has been validated.

Read [PROGRESS.md](PROGRESS.md) for results, blockers and the ordered completion
plan, [RELATED_WORK.md](RELATED_WORK.md) before selecting the next implementation,
and [ARTIFACTS.md](ARTIFACTS.md) before attempting reproduction.

| Path | Contents |
|---|---|
| `cycles/c01`–`cycles/c21` | CUDA candidates, equivalence harnesses, benchmark controllers and historical design notes |
| `native_port/` | Nucleo weight mapping, reversible FP32 export, atom-layout oracle, denoiser ABI/adapter, capture and comparison code |
| `native_port/capture_env/` | Original-runner capture helpers and frozen Python dependencies |
| `dell_xps/` | Local development environment, frozen dependencies and historical setup helpers |
| `fp32_replay/`, `fp32_resident/`, `resident_replay/`, `repairs/` | Earlier replay implementations and diagnostic source |
| `SOURCE_MANIFEST.json` | Size/SHA-256 provenance for every copied file |
| `RESULTS.json` | Compact result index and hashes of the retained original evidence |
| `RUNBOOK.md` | Snapshot verification and resumption prerequisites |

The copied source and historical notes are byte-for-byte snapshots. Their paths,
instructions and claims of pending work refer to the original study at the time
they were written. **PROGRESS.md is the current status authority**; for example,
C21 has since compiled, but has not been GPU-tested. Historical launch scripts
are not a portable installation interface. The original evidence remains in the
study archive; large fixtures, weights and binaries are not tracked here.
