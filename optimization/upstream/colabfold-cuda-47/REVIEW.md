# Review notes for the CUDA Nucleo port

The [four commits](https://github.com/jonathan6620/colabfold-cuda/compare/c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e...a7f89bba789f2253fe94c6c62d4ea469a11970a7)
apply to `c1ee895` with its own `4f98b39` C++ pin. I repeated the
kernel and output checks on this rebase. The timings below identify
the original revisions used for each comparison.

I tested [PR 47 at e854b25](https://github.com/sokrypton/colabfold-cuda/pull/47)
with the released post-CASP weights. With the original C++ pin, 18 comparisons
matched across 255 files. The same outputs also matched after integrating
both main branches. I would split the changes into three reviews so that
the profiling fix can land independently.

## Profiling changes a fold

In `denoiseStep`, the eager branch checks `STAGES` before incrementing
`f.calls`. With `--stages`, the deferred conditioning therefore never runs.
The original normal run was repeatable on 9CFN, but all three output files
changed when I enabled profiling. Moving the first-call test before `STAGES`
keeps the eager measurement path and makes the files identical again. I also
checked 165 tokens at one sample and 59 tokens at five. This is patch 01.

## Two layouts for 48-wide attention

Patches 02 and 04 can be taken together without patch 03. On the 20-SM RTX
4050 Laptop GPU, a single K/V stage per warp lets three split-attention
blocks fit per SM, up from one. Reuse is guarded by `__syncwarp()`. For the
unmasked grid kernel, dropping the unused mask and K/V padding increases
active blocks from two to three. Both preserve the reduction order. The two
standalone CUDA programs compare 1,536 and 1,090 cases against the old layouts.

## Optional four-step conditioning

Patch 03 uses the existing per-fold single conditioning to project four
steps at a time. Keeping one graph per offset avoids copying the projected
matrices for every denoising step. This is the most hardware-specific
change. It checks the device, cuBLAS version, model, dimensions, batch,
schedule and memory availability. At 59 tokens and one sample it took
134 MiB more observed GPU memory. I would keep its narrow dispatch until
the supplied projection comparison passes on any proposed additional target.

## Scope of the timing result

Directly on this PR, with C++ `228bd85` unchanged, the patches reduced
median paired wall time by 2.987% for one sample and 1.066% for five.
All six pairs per sample count improved. I also repeated the 16–193 token
sweep on the PR and the integration. The files agreed across both trees
at all 178 lengths and both sample counts.

For the longer timing run, both binaries used CUDA main `d872f8d` plus this PR and the
same [C++ integration](../colabfold-cpp-24/README.md). The input set was
9CFN, 9NAM and 9E75 without alignments, in one `--batch` per process,
ten trunk passes, 200 steps and seed 404. With twelve alternating pairs per
sample count, the median paired wall time fell 2.527% for one sample and
1.115% for five. Every pair matched byte for byte. These are local Dell
results. A run of the project's full cross-model gate and tests on more
GPU architectures would be useful before widening the dispatch.

The accompanying [runbook](RUNBOOK.md) includes standalone checks,
a conversion path that needs only NumPy and zstd beyond Python, and
commands to reproduce the comparisons without obtaining prediction files
from another machine.
