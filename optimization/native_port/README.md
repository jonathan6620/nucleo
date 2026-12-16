# Complete Nucleo native-port work

This directory contains the work needed beyond the main Pairformer stack. The complete native fold is not yet validated. See the study's [active handoff](../ACTIVE.md) and [measured results](../OPTIMIZATION_STATUS.md).

- [Weight map](WEIGHT_MAP.md) and `module_map.json` cover the actual checkpoint's4,712 tensors, including Nucleo-specific RNA/contact/template/chemical modules.
- [Execution contract](EXECUTION.md) records original feature order, recycling, diffusion precision/sampler, confidence side effects and output requirements.
- [Identity export](EXPORT_DIFFUSION.md) preserves all769 diffusion tensors as737 reversible FP32 records. The [real checkpoint receipt](exports/diffusion_identity_20261216T181434Z/RUN.md) verifies every record and inverse; the813MB payload remains on Dell.
- [Full-data/RNG bundle](FEATURE_BUNDLE.md) preserves original runner input structure and random states. Six synthetic CPU serialization tests pass; actual runner capture/replay is pending.
- [Atom-layout oracle](FLAT_LAYOUT.md) independently checks dense24 and32/128 atom windows. Five CPU tests and source review pass; native gather verification is pending.
- [Cache and precision policy](CACHE_POLICY.md) prevents uncached or automatically BF16 crop tests from being presented as matched production speed.
- [Denoiser ABI](DENOISER_ABI.md) defines the initial uncached, single-sample FP32 crop adapter. `denoiser_adapter.py` is its Python ownership wrapper, preserving the original sampler by leaving integration separate. [Build and CPU interface checks](DENOISER_BUILD.md) pass; numerical validation is pending.

All benchmarks require source/config/input identity, unchanged numerical gates and stable resident memory before timing. An isolated module result is not a complete-fold speed result. Work uses the authorized Dell only; CPU builds/installations and GPU timings share one serial lock.
