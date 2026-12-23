# Nucleo contributions to ColabFold

The native CUDA port uses the shared C++ featurizer. These directories
contain the patch series and their reproducible checks.

| Package | Purpose |
|---|---|
| [C++ PR 24](colabfold-cpp-24/README.md) | Reject unsupported templates before search, preserve Nucleo's input width and reconcile the shared dialect table with main. |
| [CUDA PR 47](colabfold-cuda-47/README.md) | Correct the profiling path, tune two attention kernels, group conditioning projections on a tested laptop GPU and convert the released weights without PyTorch. |

The [native CUDA branch](https://github.com/jonathan6620/colabfold-cuda/tree/nucleo1-dell-optimizations)
uses PR 47's rebased C++ pin directly. [The CUDA runbook](colabfold-cuda-47/RUNBOOK.md)
also reproduces the original PR and the earlier integration with both
main branches. Only that integration uses the C++ patches. The CUDA
patches leave the submodule pointer alone.

The [earlier Dell work](../README.md) benchmarks a different runner.
Its time savings and the native CUDA results use different baselines.
