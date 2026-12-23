# Candidate contribution to ColabFold CUDA

Start with [the standalone seed change](process-seed.patch). It applies to
[CUDA main at f02dd10](https://github.com/sokrypton/colabfold-cuda/commit/f02dd10e7d1ea645b6a6637db4668ea4dde3dac6).
It needs no change in the C++ submodule, no Nucleo weights and no
hardware-specific tuning. The draft below has not been posted.

## Draft PR text

**af3: honor a process-level --seed in batch and served jobs**

A batch line without its own seed resets the scalar flag even when the
process was started with `--seed`. The model's JSON `modelSeeds` then
silently wins. Running a sweep at several process seeds can therefore
repeat the same diffusion draws.

Save whether the process specified a scalar seed. Each job starts with
that setting and can override it. Keep the existing rule from
[PR 108](https://github.com/sokrypton/colabfold-cuda/pull/108) for a job
scalar overriding the server's seed list. Zero is a valid explicit seed.

The added `af3/test_sample_args.py` case starts with process seed 0, uses
a fixture with JSON seed 1, overrides the middle job with 7 and expects
CSV seeds 0, 7, 0, two samples each. It also compares the chosen files
before and after the override.

The CPU replay gave 16/18 cases on f02dd10 and 18/18 with the patch.
The combined build with the Nucleo PRs passed the native job-interface
tests and all 12 full FP32 comparisons on 9CFN and MOL9 using process seed
0 and JSON seed 404, with six samples per target. The upstream AF3 bundle
test still needs a run with AF3 weights. The Dell here had Nucleo weights.

## Local reproduction

Use a disposable checkout at the commit above. From the Nucleo root set
`review=$PWD/optimization/upstream/nucleo-parity/contribution`. The first
check below should fail on the unchanged commit. The review patch includes
the two-line code change and the upstream integration test.

```bash
cd "$cuda_review"
git apply --check "$review/process-seed.patch"
python3 -BIS "$review/check_seed_host.py" .
```

```bash
cd "$cuda_review"
git apply "$review/process-seed.patch"
git diff --check
python3 -BIS "$review/check_seed_host.py" .
bash build.sh af3
python3 -BIS af3/test_sample_args.py "$af3_bundle"
```

The CPU diagnostic compiles the seed expressions from the trusted checkout
with a small fake metadata provider. It does not test argument parsing,
CUDA, featurisation or the server transport. It stops if the driver layout
it expects changes. It is local review tooling, outside the upstream patch.

## Follow-on reviews

- Review the RNA-specific random draws and reference conformers against
  [the two-target check](../casp17/README.md) and the longer
  [validation panel](../VALIDATION.md). Keep those changes separate
  from the generic seed change. The full `af3.patch` already includes it.
- Review the offline converter independently with the known raw digest.
- Keep [the four performance changes](../../colabfold-cuda-47/REVIEW.md)
  independent. Their applicability depends on device and precision.

The combined source tree is a test assembly. [C++ PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24)
and [CUDA PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47) were
both open at the time of the check. CUDA main's C++ pin differs from the
temporary PR pin. Follow the upstream submodule procedure once the C++
changes land. No upstream repository or PR was changed.
