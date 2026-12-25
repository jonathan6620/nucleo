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
The [C++ author’s reply](https://github.com/sokrypton/colabfold-cpp/pull/24#issuecomment-7985709829)
explains how the port incorporated [our earlier review](https://github.com/sokrypton/colabfold-cpp/pull/24#issuecomment-7984134248).
That pin already [rejects unsupported templates before search](https://github.com/sokrypton/colabfold-cpp/blob/9b1a7b05baa8e2419dfb9888db8b627d9eb264e9/featurise/af3_export.h#L976)
and [tests the 447-column layout and distinct chain policies](https://github.com/sokrypton/colabfold-cpp/blob/9b1a7b05baa8e2419dfb9888db8b627d9eb264e9/featurise/nucleo1_msa_test.cpp#L155-L169).
Skip the historical C++ patches when building this revision.
The two CUDA patches below apply independently and preserve its C++ pin.

| Patch | Review scope |
|---|---|
| [parity.patch](pr47/parity.patch) | PyTorch-free offline converter, native RNA conformers and seeded sampling, Nucleo defaults, ranking and regression tests |
| [performance.patch](pr47/performance.patch) | Four [profiling and kernel changes](../../colabfold-cuda-47/REVIEW.md) with their own tests |

With the same weights, seed and cached release outputs, the
[unmodified PR](../measurements/casp17-pr47-stock.json) reproduced one
of ten original FP32 ranks on R2454 and R2452. With [only the parity
patch](../measurements/casp17-pr47-parity.json), all ten matched and
minimum TM was 1.00000. The historical submissions still differ. The
[evaluation guide](../casp17/README.md) explains both checks. We shared
the [direct comparison on PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47#issuecomment-8003767151)
and asked for a repeat on another GPU.

| CUDA build | R2454 matched ranks | R2452 matched ranks | Maximum C1′ RMSD to the original, Å |
|---|---:|---:|---:|
| `35b3a59` | 0/5 | 1/5 | 4.502609 |
| `35b3a59` with `parity.patch` | 5/5 | 5/5 | 0.000525 |

The test uses the same bare inputs, post-CASP checkpoint, seed 101,
five samples, ten trunk passes and 200 diffusion steps. It checks each
draw before ranking. The rank count records how often the same draw
gets the same rank. The pair of results is a check of seeded sampling
and ranking. It cannot establish accuracy against experimental structures.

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

### Fit the longer FP32 cases on the laptop

For the four [longer CASP17 cases](../casp17/README.md#additional-public-cases)
on the 6 GiB Dell, use the [small-memory patch](pr47/small-memory.patch)
after `parity.patch`. Start from the parity-only checkout above.

```bash
cd "$work/pr47"
git apply --check --index "$review/pr47/small-memory.patch"
git apply --index "$review/pr47/small-memory.patch"
git diff --cached --check
bash build.sh af3
```

This optional change is limited to the native RNA sampler with FP32
diffusion on cards reporting at most 8 GiB. It gives back unused memory
at the stage boundaries and uses the port’s existing per-step conditioning
path. The five samples still run together. On the 394-nucleotide R2353,
the standalone test kept at least 1,726 MiB free and matched all five
release ranks. Only the RTX 4050 Laptop was tested with this patch.
See the [memory trials](../casp17/COMMANDS.md#native-memory-trials).

For the [long fleet panel](../casp17/fleet/LONG.md), apply
[`deep-msa.patch`](pr47/deep-msa.patch) after `small-memory.patch`.
On small FP32 Nucleo devices it reduces the MSA tile budget from
67,108,864 to 8,388,608 elements for pools deeper than 1,024 rows.
It also releases confidence buffers before the next five-draw batch.
The row pool, sampled indices and diffusion chunk size stay fixed.
The [R2429 controls](../casp17/fleet/LONG.md#did-the-smaller-msa-tiles-cause-the-swap)
show which numerical differences persisted with the original tile budget.
The [build commands](../casp17/fleet/COMMANDS.md#build-and-input-plan)
use CUDA `f9e9868` and its matching C++ pin. The historical PR check
below verifies patch application separately.

### Verify the C++ review changes

In the disposable checkout above, the following four checks passed on
23 December 2026 with the unmodified C++ pin `9b1a7b0`. The template
test binds a local HTTP stub and asserts that it receives zero requests.
The C++ test also checks the input width and the entity policies.

```bash
(
  cd "$work/pr47/cpp/featurise"
  export TMPDIR
  TMPDIR=$(mktemp -d)
  export LOCALFOLD_TEST_NATIVE="$TMPDIR/featurise"
  c++ -std=c++17 -O2 -ffp-contract=off -pthread nucleo1_msa_test.cpp -o "$TMPDIR/nucleo1_msa_test"
  "$TMPDIR/nucleo1_msa_test"
  c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise.cpp -ldl -o "$LOCALFOLD_TEST_NATIVE"
  python3 -B -S -m unittest -v \
    nucleo1_test.Nucleo1Test.test_no_template_slot_and_a_template_is_refused \
    nucleo1_test.Nucleo1Test.test_every_chain_is_its_own_entity \
    nucleo1_test.Nucleo1Test.test_dna_unknown_msa_slot_31_and_helico_entity_isolation
)
```

### Check the source history and patch bytes

Starting with the [fork clone and upstream commits](../RUNBOOK.md#apply-the-tested-upstream-updates),
use a fresh output path. The [export script](against_pr47.sh) recreates the
two patches from Git objects and checks both against the distributed bytes.
It also applies the optional small-memory patch to a separate copy of
the parity build and verifies its 315 inputs against the Dell manifest.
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
