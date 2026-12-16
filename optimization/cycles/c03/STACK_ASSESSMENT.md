# Actual trained-stack assessment

All six FP32 cases passed. These use48distinct checkpoint layers rather than repeatedblock0. At48layers: N128 reference774.79ms vsnative539.57ms (pairedmedian1.440x); N256 reference4508.17ms vsnative2795.49ms (1.618x). All original/changed/original and cumulative/batched checks passed. Minimum sampledfree memory 2.041GiB, stable native counters, VMM/shortPair off and no allocator retries/OOM. Both48layer profiles had no observed measuredhosttransfer/allocation, with drivercoverage limitations disclosed.

Fullsize does notfit thisstrict residentcomparison onDell; see FULL_SIZE_FEASIBILITY.md. ProductionBF16/CuEq needs its owntest. Theoriginalproductionbackend remainsselected.

Retry provenance: run.stack.v1 wasblockedbeforeGPU; version2uses theisolatedoriginalLayerNormcache. Bothattemptsremainretained.
