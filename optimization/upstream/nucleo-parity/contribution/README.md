# Contributing to ColabFold CUDA

## Apply changes to the rebased Nucleo PR

The [coordination comment](https://github.com/sokrypton/colabfold-cuda/pull/47#issuecomment-8002031554)
links the [CASP17 check](../casp17/README.md). On 23 December 2026, the
author rebased [CUDA PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47)
onto `f02dd10` and [C++ PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24)
onto `8ac497b`. The CUDA port at
[`35b3a59`](https://github.com/sokrypton/colabfold-cuda/commit/35b3a5955aec056e04c5740c1f5dd07aaaf0997f)
uses the C++ pin
[`9b1a7b0`](https://github.com/sokrypton/colabfold-cpp/commit/9b1a7b05baa8e2419dfb9888db8b627d9eb264e9).
The fork changes below are separate. Both patches apply independently
to that CUDA revision and preserve its C++ pin.

| Patch | Review scope |
|---|---|
| [parity.patch](pr47/parity.patch) | PyTorch-free offline converter, native RNA conformers and seeded sampling, Nucleo defaults, ranking and regression tests |
| [performance.patch](pr47/performance.patch) | Four [profiling and kernel changes](../../colabfold-cuda-47/REVIEW.md) with their own tests |

The [Dell check with only the parity patch](../measurements/casp17-pr47-parity.json)
reproduced all ten original FP32 ranks on R2454 and R2452. Minimum TM
was 1.00000. The historical submissions still differ. The [evaluation
guide](../casp17/README.md) explains both checks.

Start at the Nucleo repo root. Set `cuda` to an existing ColabFold CUDA
clone. The commands create a disposable checkout for testing. To try
just the sampler and converter, stop before the optional second patch.

```bash
set -euo pipefail
review="$PWD/optimization/upstream/nucleo-parity/contribution"
work=$(mktemp -d)
pr=35b3a5955aec056e04c5740c1f5dd07aaaf0997f
git -C "$cuda" fetch --no-tags https://github.com/sokrypton/colabfold-cuda.git "$pr"
git -C "$cuda" worktree add --detach "$work/pr47" "$pr"
cd "$work/pr47"
git submodule update --init cpp
test "$(git -C cpp rev-parse HEAD)" = 9b1a7b05baa8e2419dfb9888db8b627d9eb264e9
git apply --check --index "$review/pr47/parity.patch"
git apply --index "$review/pr47/parity.patch"
git diff --cached --check
python3 -BIS "$review/check_seed_host.py" .
python3 -BIS af3/test_prepare_nucleo.py
c++ -std=c++17 -O2 -ffp-contract=off af3/test_nucleo_rng.cpp -o "$work/rng"
"$work/rng"
c++ -std=c++17 -O2 -ffp-contract=off -pthread cpp/featurise/mse_bond_endpoints_test.cpp -o "$work/mse"
"$work/mse"
bash build.sh af3
```

Optionally, in the same disposable checkout, apply the second patch and
rerun the [same cases](../casp17/README.md) with the rebuilt executable.

```bash
git apply --check --index "$review/pr47/performance.patch"
git apply --index "$review/pr47/performance.patch"
git diff --cached --check
bash build.sh af3
```

### Check the source history and patch bytes

Starting with the [fork clone and upstream commits](../RUNBOOK.md#apply-the-tested-upstream-updates),
use a fresh output path. The [export script](against_pr47.sh) recreates the
two patches from Git objects and checks both against the distributed bytes.
It verifies the patched sources against the 318 files in the Dell build.
The only difference is the updated C++ test for seven dialects. That test
passed 93 cases plus controls. No numerical kernel or featuriser changed
between the combined assembly and the two patches applied together.

```bash
pr=35b3a5955aec056e04c5740c1f5dd07aaaf0997f
git -C "$work/cuda" fetch --no-tags https://github.com/sokrypton/colabfold-cuda.git "$pr"
git -C "$work/cuda/cpp" fetch --no-tags https://github.com/sokrypton/colabfold-cpp.git 9b1a7b05baa8e2419dfb9888db8b627d9eb264e9
bash "$kit/contribution/against_pr47.sh" "$work/cuda" "$work/against47"
for rev in c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e "$pr"; do
  git -C "$work/cuda" diff "$rev^" "$rev" -- . ':!cpp' | git patch-id --stable
done
```

Both patch IDs are `ae8a3ed97b3f0e4763838f89fb91fe85588b7b22`.
Excluding the submodule pin, the rebase preserves the existing CUDA change.

## Independent fix for main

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

The CPU replay gave 16/18 cases on both `f02dd10` and `35b3a59`, then
18/18 with the standalone patch on each. The parity patch already includes
the process seed fix. Use the standalone patch separately on an unmodified tree.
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
changes land. The public comment shares the test. No upstream source branch was modified.
