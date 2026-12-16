# C11 full-size admission result

Stopped before full-size allocation. Actual free CUDA memory after all48 N128 warmup was **5,006,229,504 bytes**, versus the predeclared original-arm requirement **5,021,937,480 bytes**: a **15,707,976-byte (14.98 MiB)** shortfall. The512MiB floor and256MiB allowance were retained.

No full-size outputs or timings were produced; the48-layer cell was not dispatched. This is a conservative admission result, not an observed OOM or proof that every possible full-size implementation fails. C10 passed its source-based admission threshold, but was not executed without the matched original control.

All 9 recovered files passed SHA256 and size verification. Any continuation must remove actual resident memory or use more memory; it must not lower the declared limits to obtain a pass.
