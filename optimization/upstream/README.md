# Nucleo contributions to ColabFold

The native CUDA port uses the shared C++ featurizer. These directories
contain the patch series and their reproducible checks.

| Package | Purpose |
|---|---|
| [C++ PR 24](colabfold-cpp-24/README.md) | Reject unsupported templates before search, preserve Nucleo's input width and reconcile the shared dialect table with main. |
| [CUDA PR 47](colabfold-cuda-47/README.md) | Correct the profiling path, tune two attention kernels, group conditioning projections on a tested laptop GPU and convert the released weights without PyTorch. |
| [Native Nucleo inference](nucleo-parity/README.md) | Run unconditioned RNA predictions without PyTorch, reproduce the release's seeded sampling and check FP32 agreement draw by draw. |

For the [rebased PR at `35b3a59`](nucleo-parity/contribution/README.md#apply-changes-to-the-rebased-nucleo-pr),
the [reproducibility patch](nucleo-parity/contribution/pr47/parity.patch) and
[performance patch](nucleo-parity/contribution/pr47/performance.patch)
apply independently and keep the PR's C++ pointer unchanged.

The C++ revision used by `35b3a59` already includes the [review fixes](https://github.com/sokrypton/colabfold-cpp/pull/24#issuecomment-7985709829)
for template refusal, the 447-column input and chain grouping. Only the
older integration needs the C++ review patches.

See the [handoff for collaborating agents](nucleo-parity/README.md#for-collaborating-agents).
For a quick change check, use the [two-target CASP17 evaluation](nucleo-parity/casp17/README.md).
On the Dell it takes about 20 seconds with cached weights. The original
FP32 implementation check and agreement with historical submissions are
reported separately. [The extended checks](nucleo-parity/casp17/README.md#additional-public-cases)
add five longer targets and three archive-only cases.
[The upstream seed fix](nucleo-parity/contribution/README.md)
has an independent CPU test that needs no weights.

The [native CUDA branch](https://github.com/jonathan6620/colabfold-cuda/tree/nucleo1-dell-optimizations)
uses the earlier C++ pin `4f98b39`. [The CUDA runbook](colabfold-cuda-47/RUNBOOK.md)
also reproduces the original PR and the earlier integration with both
main branches. Only that integration uses the C++ patches. The CUDA
patches leave the submodule pointer alone.

The [earlier Dell work](../README.md) benchmarks a different runner.
Its time savings and the native CUDA results use different baselines.
