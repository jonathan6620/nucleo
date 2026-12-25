# CASP17 fleet commands

For a new checkout, start with the [seven short cases](#seven-selections-on-24-december-2026)
or the [15 long pools](#long-rna-panel). The earlier Distilled-2
commands reproduce the two original cases. To audit the existing
Dell runs, use the [saved files](#re-score-the-full-dell-study).

## Distilled-2 run log, 23 December 2026

All commands run in Bash on a Linux GPU host. Start at the root of
Nucleo. The [one-command Dell check](README.md#run-on-dell-xps) already
has its environments, weights and original captures. Use that wrapper
on the shared laptop so all live runs take its GPU lock and power guard.
The direct native commands below assume a dedicated device.

## Prepare a new working directory

Use the [CUDA build instructions](../../contribution/README.md#apply-changes-to-the-rebased-nucleo-pr)
for CUDA `35b3a59`, C++ `9b1a7b0`, and `parity.patch`. The small-memory
patch was also applied to the primary build. Set `binary` to the absolute
path of the resulting `cf-af3`. Set `NUCLEO_USALIGN` to the benchmark's
USalign 20241108 executable. Use Python 3.12, uv and zstd.

```bash
set -euo pipefail
repo=$PWD
kit=$repo/optimization/upstream/nucleo-parity
check=$kit/casp17
fleet=$check/fleet
work=$(mktemp -d "$HOME/nucleo-fleet.XXXXXXXX")
printf 'Study directory %s\n' "$work"
test -x "$binary"
test -x "$NUCLEO_USALIGN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --frozen --project "$check" --python 3.12
py="$check/.venv/bin/python"
"$py" -IB "$fleet/test_fleet.py"
python3 -BIS "$kit/native/af3/test_prepare_nucleo.py"
python3 -BIS "$kit/test_predict.py"
python3 -BIS "$check/test_panel.py"
python3 -BIS "$kit/validation/test_measurements.py"
```

The [Distilled-2 release](https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/blob/v1.0.1/casp_fleet/Distilled-2.pt)
is pinned by the repository's `release_data/checkpoints/SHA256SUMS`.
Reuse a verified copy if present. Use the converter in this Nucleo kit.
The standalone upstream patch contains the earlier post-CASP converter.

```bash
pt="$repo/release_data/checkpoints/casp_fleet/Distilled-2.pt"
if [[ ! -f "$pt" ]]; then
  pt="$work/Distilled-2.pt"
  curl --fail --location --retry 3 -o "$pt" \
    https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/resolve/v1.0.1/casp_fleet/Distilled-2.pt
fi
printf '%s  %s\n' 9fc38e1383b57a2589cfbfedbc76c14db54307cee744f56bcc6fe7cb4ca079d1 "$pt" | sha256sum -c -
python3 -BIS "$kit/native/af3/prepare_nucleo.py" --distilled2-no-templates "$pt" "$work/d2"
```

The converter reads four verified storage regions without unpickling the
checkpoint. Two conversions reproduced the same 361 records and the same
uncompressed digest, `7d382c7ca5a04000bfae64bfa75ae325028ba566356f98ff8ab1d53eed9563be`.
The evaluator checks that digest when the compressed bytes differ across
zstd versions. Keep the generated `distilled2.json` next to the blob.
The profile assumes all template switches are off. The embedded
`empty_returns_zero` is false, so enabling templates with empty inputs
is a different calculation. The general prediction adapter rejects this
profile.

## Run the portable check

```bash
run=("$py" -IB "$fleet/check.py" --repo "$repo")
native=(--binary "$binary" --weights "$work/d2")
for t in R2454 R2452; do
  "${run[@]}" --target "$t" --gate smoke "${native[@]}" --out "$work/smoke/$t"
done
```

This is the complete path without PyTorch or original coordinates.
The [R2454](R2454.json) and [R2452](R2452.json) fixtures contain only
scores, ranks, confidence and input identifiers. Each score compares an
original FP32 draw with its own fixed server submission. Compare the
new observations to the existing files. Do not regenerate the controls
as part of an evaluation.

## Capture independent references once

Only this step uses PyTorch. In the original Nucleo environment follow
[the capture setup](../../VALIDATION.md#capture-the-original-runner)
for `base`, `lock`, `pause` and the `capture_release` Bash function.
Use the function definition alone. It writes to `$work/diagnostics`.
The verified source is [Nucleo v1.0.4](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e).
Keep the variables from the setup above. The helper requires the release
data, original runtime and device guard described in the capture setup.

```bash
rev=c48a9cb3f3f8977841b53160efa7352deb462c3e
mkdir "$work/pristine" "$work/diagnostics"
git -C "$repo" archive "$rev" -- nucleo runner | tar -xf - -C "$work/pristine"
(cd "$work/pristine" && find nucleo runner -type f | LC_ALL=C sort | xargs sha256sum > sources.sha256)
for spec in 'R2454 101 8' 'R2452 202 10'; do
  read -r t seed draws <<< "$spec"
  for dtype in fp32 bf16; do
    for n in a b; do
      source_root="$work/pristine" capture_release "$dtype-${t,,}$n" "$seed" "$t" "$draws" "$dtype" \
        --distilled2 "$pt" --inputs "$repo/casp17" --source-v104 "$work/pristine"
    done
  done
done
```

The original production runner loads the checkpoint config. The archived
recipes used four passes. The capture explicitly sets `--model.N_cycle 4`
with `--override_ckpt_config true` and verifies the effective model settings.
The sampler runs 200 steps with chunks of five draws. Dropout stays off.
FP32 uses the torch triangle implementations with TF32 off. BF16 uses
release defaults and serves only as an archive control. The fixed ranking
index identifies a filename. The historic pre-ranking draw was not logged.

## Verify raw and final structures

Return to the scoring environment. Keep the OpenMM worker in a separate
environment because it needs a different Gemmi version. The worker runs
OpenMM 8.5.1 on one CPU thread, uses the release's unrestrained
amber14-all and GBn2 protocol and restores pLDDT and the first phosphate
with the original finalizers. The historical seed for hydrogen placement
was unavailable. This comparison fixes Python's random seed to 101 in
both arms. All outputs go under `$work`.

```bash
uv sync --frozen --project "$fleet" --python 3.12
relax=(--relax-python "$fleet/.venv/bin/python")
# Collect a complete numerical failure for review. Stop on an invalid run.
compare_final() {
  local rc=0
  "${run[@]}" "${relax[@]}" "$@" || rc=$?
  if (( rc > 1 )); then return "$rc"; fi
  printf 'Comparison exit %d\n' "$rc"
}
for t in R2454 R2452; do
  ref="$work/diagnostics/fp32-${t,,}a"
  other="$work/diagnostics/fp32-${t,,}b"
  "${run[@]}" --target "$t" --gate capture --original "$ref" --out "$work/control/$t"
  if ! cmp "$work/control/$t/scores.json" "$fleet/$t.json"; then
    printf 'Inspect the original score differences for %s before using smoke results.\n' "$t" >&2
  fi
  "${run[@]}" --target "$t" "${native[@]}" --oracle "$ref" --out "$work/live/$t"
  for gate in relaxed archive; do
    compare_final --target "$t" --gate "$gate" --replay "$work/live/$t/native" \
      --oracle "$ref" --out "$work/$gate/$t"
  done
  compare_final --target "$t" --gate relaxed --original "$other" \
    --oracle "$ref" --out "$work/repeat/$t"
  for n in a b; do
    "${run[@]}" --target "$t" --gate capture --precision bf16 "${relax[@]}" \
      --original "$work/diagnostics/bf16-${t,,}$n" --out "$work/bf16-$n/$t"
  done
done
"$py" -IB "$fleet/audit.py" --live "$work/live" --replay "$work/relaxed" \
  --repeat "$work/repeat" --out "$work/casp17-fleet.json"
```

The byte comparison above checks regeneration on the same machine and
stack. Different devices or even independent original runs can change
last digits. On a fresh host inspect any differences, keep the checked
fixtures intact and use the paired gate with that host's original
outputs. The audit checks profile, score, draw, rank, executable, reference
and replay consistency. It records failed numerical comparisons alongside
passes. Use `check.py` directly for pass/fail exit codes.

## Dell evidence

The working directory was
`~/code/colabfold-cuda-nucleo-20261223/parity/fleet2454`. Captures are
directly under that directory, for example `fp32-r2454a/101`. The Dell
used the source tree in `../casp1/pristine`, public records and scoring
modules in `replay-repo`, weights in `d2` and the locked environments in
`../casp1/casp-scorer` and `relax01`. The [audited numbers](../../measurements/casp17-fleet.json)
use these runs, all on 23 December 2026.

| Operation | Command from the Dell study directory | Output |
|---|---|---|
| Paired FP32 | `bash check.sh` | `runs/20261223T203214Z-HhQAFLXV` |
| Portable, parity patch only | `bash check.sh --gate smoke --binary "$PWD/../pr47-accuracy/cf-af3"` | `runs/20261223T203249Z-YRgKucZj` |
| Paired final | `bash check.sh --replay "$PWD/runs/20261223T203214Z-HhQAFLXV" --gate relaxed` | `runs/20261223T203321Z-gRb6tiEl` |
| Archive | `bash check.sh --replay "$PWD/runs/20261223T203214Z-HhQAFLXV" --gate archive` | `runs/20261223T203345Z-dK4z0n66` |
| Portable replay | `bash check.sh --replay "$PWD/runs/20261223T203214Z-HhQAFLXV" --gate smoke` | `runs/20261223T203410Z-ndWklJvC` |

The original repeats are under `audit01/repeat`. The aggregate in
`audit01/casp17-fleet.json` has SHA-256
`3a790c58e9edc8cb6aa28562fe8685a288c842381586c40f67d018676628f19a`.
The secondary build passed the paired check under
`runs/20261223T202956Z-sYJ55XDG`. The original post-CASP quick test
also passed all ten ranks under `quality02/postcasp`.

The two relaxed BF16 originals in `quality01/bf-R2454{a,b}` scored
TM 0.91611 and 0.96275 against the submission. For R2452 the corresponding
scores were 0.64520 and 0.64697. The recorded campaigns used development
revisions on H200 and A100 respectively. These controls measure how close
the released runner gets on this Dell.

In the initial R2454 trial (`eval01/native`), the native command used
`--defaults --f32 --recycles=3 --steps=200 --samples=8 --batch=batch.txt`
with the same seed, weights and binary as the paired test. It omitted
`--max-msa=1`. Comparing that trial to `fp32-r2454a` with the same
scorer gave TM 0.99304 at worst, maximum C1′ RMSD 0.050875 Å, and
maximum pLDDT difference 0.068146. All ranks matched. The first mismatch
in an intermediate trace occurred in the MSA outer product. The original
MSA-off path used one dummy row on every pass. Setting the one-row cap
only on R2454 restored the [paired results](README.md#earlier-distilled-2-controls).

## Seven selections on 24 December 2026

Use Bash in a Nucleo checkout with the kit under
`optimization/upstream/nucleo-parity`. For an existing Dell installation
use the [locked launcher](README.md#run-on-dell-xps). The commands below
are for a fresh directory on a dedicated Linux host. They leave the
tracked control files untouched.

### Native executable and weights

Build `tippar/cf-af3` and its companion featuriser following the
[CUDA f9e9868 instructions](../conditioning/COMMANDS.md#cuda-update-at-f9e9868).
Use the published Nucleo v1.0.4 records and USalign 20241108.
Set `binary` and `NUCLEO_USALIGN` to the absolute paths. The Dell used
`b1c27d83d1d4683f98528efdb168a84167eee9a594d422af65119521997b2366`
for the executable.

```bash
set -euo pipefail
repo=$PWD
kit="$repo/optimization/upstream/nucleo-parity"
check="$kit/casp17"
fleet="$check/fleet"
work=$(mktemp -d "$HOME/nucleo-fleet-panel.XXXXXXXX")
printf 'New results directory %s\n' "$work"
mkdir "$work/ckpt" "$work/diagnostics"
test -x "$binary"
test -x "$(dirname "$binary")/cpp/featurise/featurise"
test -x "$NUCLEO_USALIGN"
export NUCLEO_USALIGN OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --frozen --project "$check" --python 3.12
uv sync --frozen --project "$fleet" --python 3.12
py="$check/.venv/bin/python"
relax_py="$fleet/.venv/bin/python"
"$py" -IB "$fleet/test_fleet.py"
python3 -BIS "$kit/native/af3/test_prepare_nucleo.py"
for member in PDB-1 PDB-2 Distilled-2; do
  src="$repo/release_data/checkpoints/casp_fleet/$member.pt"
  if [[ ! -f $src ]]; then
    src="$work/ckpt/$member.pt"
    curl -fsSL --retry 3 -o "$src" \
      "https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/resolve/v1.0.1/casp_fleet/$member.pt"
  fi
  digest=$(awk -v name="casp_fleet/$member.pt" '$2 == name {print $1}' \
    "$repo/release_data/checkpoints/SHA256SUMS")
  printf '%s  %s\n' "$digest" "$src" | sha256sum -c -
  case "$member" in
    PDB-1) flag=--pdb1 ;;
    PDB-2) flag=--pdb2-templates ;;
    Distilled-2) flag=--distilled2-no-templates ;;
  esac
  python3 -BIS "$kit/native/af3/prepare_nucleo.py" "$flag" "$src" "$work/$member"
done
```

The two PDB archives have 4,470 tensor descriptors in common with the
post-CASP release, without its 242 contact-module tensors. The verified
copy plan shifts the corresponding source offsets by 9,840 and
12,598,832 four-byte words in two regions. PDB-1 uses 361 core records.
PDB-2 also uses 58 RNA template records. Do not use the PDB-2 conversion
for jobs with empty templates. The checkpoint's empty-template behavior
differs from the CUDA implementation. Each conversion verifies the
uncompressed model before writing a receipt.

### Run without original predictions

The following loop uses only the seven compact score fixtures and the
public submissions. The case names and settings are checked against the
[selection tables](../campaigns.py). Use a new output directory on each run.

```bash
cases=(R2454 R2452 R2454RegA R2452Core R2452Ext R2454Base R2452Base)
profile_for() {
  case "$1" in
    R2454)     member=Distilled-2; flag=--distilled2; seed=101; draws=8 ;;
    R2452)     member=Distilled-2; flag=--distilled2; seed=202; draws=10 ;;
    R2452Ext)  member=PDB-2; flag=--pdb2; seed=202; draws=10 ;;
    R2452Base) member=PDB-1; flag=--pdb1; seed=303; draws=15 ;;
    R2454RegA|R2452Core|R2454Base) member=PDB-2; flag=--pdb2; seed=101; draws=15 ;;
    *) return 2 ;;
  esac
}
run=("$py" -IB "$fleet/check.py" --repo "$repo")
for name in "${cases[@]}"; do
  profile_for "$name"
  "${run[@]}" --target "$name" --gate smoke --binary "$binary" \
    --weights "$work/$member" --out "$work/smoke/$name"
done
```

### Create independent original references

This step alone requires the original PyTorch environment. Use the
[reference setup](../../VALIDATION.md#capture-the-original-runner) for
`base`, `lock`, `pause` and the `capture_release` function definition.
Keep the variables from above. Use the pristine source and the embedded
checkpoint settings. The capture explicitly restores the recorded four
passes, keeps dropout off and checks MSA depth. It only accepts a
nonempty verified template on PDB-2.

```bash
rev=c48a9cb3f3f8977841b53160efa7352deb462c3e
mkdir "$work/pristine"
git -C "$repo" archive "$rev" -- nucleo runner | tar -xf - -C "$work/pristine"
(cd "$work/pristine" && find nucleo runner -type f | LC_ALL=C sort | xargs sha256sum > sources.sha256)
for name in "${cases[@]}"; do
  profile_for "$name"
  pt="$repo/release_data/checkpoints/casp_fleet/$member.pt"
  if [[ ! -f $pt ]]; then pt="$work/ckpt/$member.pt"; fi
  for tag in primary repeat bf16a; do
    dtype=fp32
    if [[ $tag = bf16a ]]; then dtype=bf16; fi
    source_root="$work/pristine" capture_release "$tag-$name" "$seed" "$name" "$draws" "$dtype" \
      "$flag" "$pt" --inputs "$repo/casp17" --source-v104 "$work/pristine"
  done
done
```

The original Dell runs used the same commands in stages, with previously
verified Distilled-2 captures. During setup an incorrect profile passed
PDB-1 for the R2454RegA BF16 control. The checkpoint check aborted
before prediction. The corrected run used PDB-2 for all four template
cases. The first three PDB-2 server captures and the earlier
Distilled-2 runs retain their original capture-script hashes.

### Compare and audit

The comparison function accepts a complete numerical failure so the
other cases can run. A missing report or an execution error stops the
loop. Capture the original control in a fresh directory. Newly generated
scores do not replace the checked score fixtures.

```bash
live="$work/live"
prod="$work/production"
compare_selection() {
  local dest=$1 rc=0
  shift
  "${run[@]}" --target "$name" --out "$dest" "$@" || rc=$?
  printf '%s exit %d\n' "$dest" "$rc"
  if (( rc > 1 )) || [[ ! -s $dest/report.json ]]; then return 2; fi
}
for name in "${cases[@]}"; do
  profile_for "$name"
  ref="$work/diagnostics/primary-$name"
  other="$work/diagnostics/repeat-$name"
  replay=(--replay "$live/$name/native")
  final=(--gate relaxed --relax-python "$relax_py")
  compare_selection "$work/control/$name" --gate capture --original "$ref"
  compare_selection "$live/$name" --gate raw --oracle "$ref" --binary "$binary" --weights "$work/$member"
  compare_selection "$work/screen/$name" --gate smoke "${replay[@]}"
  compare_selection "$work/replay/$name" "${final[@]}" "${replay[@]}" --oracle "$ref"
  compare_selection "$work/repeated/$name" "${final[@]}" --original "$other" --oracle "$ref"
  compare_selection "$work/alternate/$name" "${final[@]}" "${replay[@]}" --oracle "$other"
  compare_selection "$prod/$name" --gate archive --relax-python "$relax_py" \
    --original "$work/diagnostics/bf16a-$name" --precision bf16
done
"$py" -IB "$fleet/audit.py" --expanded --live "$live" --replay "$work/replay" \
  --repeat "$work/repeated" --alternate "$work/alternate" --production "$prod" \
  --out "$work/casp17-fleet-expanded.json"
```

The audit checks the same native executable, replayed scores, selected
draws and identical finalizations on repeated inputs. It recomputes the
raw and relaxed verdicts and records the number of changed atoms before
OpenMM. An audit success means the reports agree internally. Inspect the
individual results for the acceptance decision. All comparison scores use
the pinned benchmark. The optional BF16 control scores an original model
against the CASP submission, independently of the FP32 checks.

### Isolate the file rank on R2452Core

Run the [shared pool check](shared_pool.py) after the preceding comparison.
It reuses the 15 draws for R2452Core, takes rank 0 as specified by the
base submission and checks both original precisions independently
against that file. It also verifies the duplicate R2454 submission by
comparing all ATOM records.

```bash
"$py" -IB "$fleet/shared_pool.py" --repo "$repo" \
  --replay "$live/R2452Core/native" \
  --oracle "$work/diagnostics/primary-R2452Core" \
  --repeat "$work/diagnostics/repeat-R2452Core" \
  --production "$work/diagnostics/bf16a-R2452Core" \
  --relax-python "$relax_py" --out "$work/shared"
```

The command verifies the native receipt and three distinct original
captures. It writes `shared-pools.json` with the rank-0 comparisons and
any R2452 base sensitivity result. For each selection where changing
precision changes the draw, it also relaxes the BF16 draw from both
FP32 pools. The extra rank-9 diagnostic goes in `fixed-draw.json`.
Both fixed-draw comparisons are post hoc. The seven primary checks keep
their recorded ranks. A successful diagnostic command means it produced
measurements. Check `archive_match` for the acceptance decision.

To check the R2454Base sensitivity independently, repeat each original
relaxation from the exact same CIF and compare the three emitted PDBs.

```bash
for pair in primary:reference repeat:selected; do
  tag=${pair%:*}
  side=${pair#*:}
  src="$work/diagnostics/$tag-R2454Base/output/R2454/seed_101/predictions/R2454_seed_101_sample_0.cif"
  "$relax_py" -IB "$fleet/relax.py" "$repo" R2454Base "$src" "$work/$tag-rerelax"
  for item in raw relax100 final; do
    cmp "$work/$tag-rerelax/$item.pdb" "$work/repeated/R2454Base/$side/$item.pdb"
  done
done
```

### Expanded panel on the Dell

From `~/code/colabfold-cuda-nucleo-20261223/parity/fleet-panel-20261224`,
the working directories were as follows. The original checkpoints,
traces and prediction files stay local.

| Evidence | Path relative to the working directory |
|---|---|
| Scoring and input files | `capture/` |
| PDB-1 and PDB-2 release files and converted weights | `ckpt/`, `pdb1/`, `pdb2/` |
| Earlier Distilled-2 weights and captures | `../fleet2454/d2/`, `../fleet2454/{fp32,bf16}-r245{2,4}{a,b}/` |
| PDB-1 and PDB-2 captures | `primary-*`, `repeat-*`, `bf16a-*` |
| Native executable | `../condition-976bfe4-20261224/tippar/cf-af3` |
| Live paired predictions | `runs/20261224T101929Z-CbFb4rYs` |
| Portable smoke replay | `runs/20261224T102215Z-nPfaetcA` |
| Paired replay with relaxation | `runs/20261224T102213Z-LP3od5DB` |
| Second reference, replay against the second reference, BF16 original | `repeated/`, `alternate/`, `bf16_archive/` |
| Precision and relaxation checks | `fixed-draw/fixed-draw.json`, `primary-rerelax/`, `repeat-rerelax/` |
| Other selections from the same pools | `shared01-evidence/shared-pools.json`, `shared01-evidence/fixed-draw.json` |

The reference capture, native live run and replay used the wrappers
above with these site paths. The Dell command `bash check.sh --target all`
runs seven separate jobs. Sum each per-case `elapsed_s` for the reported
time, excluding the wrapper's environment check. The portable smoke
timing is a CPU replay of saved outputs. A fresh portable prediction
also runs the native binary.

To rerun the shared-pool diagnostic on the Dell from a login shell, use
the reference run below or substitute a new full run for `live`.

```bash
set -euo pipefail
cd "$HOME/code/colabfold-cuda-nucleo-20261223/parity/fleet-panel-20261224"
live="$PWD/runs/20261224T101929Z-CbFb4rYs"
fleet=$(dirname "$(readlink -f check.sh)")
dest=$(mktemp -d "$PWD/runs/shared-XXXXXXXX")
export NUCLEO_USALIGN="$PWD/../../rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME LD_PRELOAD
../casp1/casp-scorer/.venv/bin/python -IB "$fleet/shared_pool.py" \
  --repo "$PWD/capture" --replay "$live/R2452Core/native" \
  --oracle "$PWD/primary-R2452Core" --repeat "$PWD/repeat-R2452Core" \
  --production "$PWD/bf16a-R2452Core" \
  --relax-python "$PWD/../fleet2454/relax01/.venv/bin/python" \
  --out "$dest/result"
```

## Long RNA panel

Run from the Nucleo checkout root on Linux. The long panel uses only
PDB-1 and PDB-2. See [the case table](LONG.md#recorded-selections) for
the 15 jobs and 19 files. The short panel and its fixtures are unchanged.

### Build and input plan

Start at the Nucleo checkout root. The following is the CPU portion of
the [integration recipe](../conditioning/COMMANDS.md#cuda-update-at-f9e9868).
It needs Git, Bash, sha256sum, Python and a C++17 compiler. The shallow
fetches include both PRs and their base revisions. A fresh temporary
directory keeps the input checkouts intact.

```bash
set -euo pipefail
repo="$PWD"
kit="$repo/optimization/upstream/nucleo-parity"
check="$kit/casp17"
fleet="$check/fleet"
work=$(mktemp -d "${TMPDIR:-/tmp}/nucleo-long.XXXXXXXX")
src="$work/tippar"
printf 'Study directory %s\n' "$work"
git init -q "$work/cuda"
git init -q "$work/cpp"
git -C "$work/cuda" fetch -q --depth=2 https://github.com/ramithuh/colabfold-cuda.git \
  976bfe4fdee157dfdb4b51368722b9ba7e530db7
git -C "$work/cpp" fetch -q --depth=2 https://github.com/ramithuh/colabfold-cpp.git \
  fccdf8ba28702ed7ba9d815e5e57ae456aafe082
git -C "$work/cuda" fetch -q --depth=2 https://github.com/sokrypton/colabfold-cuda.git \
  35b3a5955aec056e04c5740c1f5dd07aaaf0997f f9e9868a6c211ab871e7e7f7dc689b147d0b81bf
git -C "$work/cpp" fetch -q --depth=1 https://github.com/sokrypton/colabfold-cpp.git \
  8ac497b135794fb0b860f2336f30fd1f2cbb3a20 9b1a7b05baa8e2419dfb9888db8b627d9eb264e9 \
  f31cac8f150515801a4e392961ef977f48f5b66d
bash "$check/conditioning/assemble.sh" "$work/cuda" "$work/cpp" "$src" main-parity f9e9868
```

For [CPU checks only](LONG.md#quick-cpu-check), keep `src` and skip
the rest of this section. For the 6 GiB Dell build, apply both memory
patches before compiling. Omit `--archs=89` on a different GPU to
use automatic architecture detection.

```bash
(
  cd "$src"
  git apply "$kit/contribution/pr47/small-memory.patch"
  git apply "$kit/contribution/pr47/deep-msa.patch"
  bash build-local.sh --archs=89 af3
  cd cpp/featurise
  python3 -B nucleo1_test.py
  python3 -B nucleo_cond_test.py
)
binary="$src/cf-af3"
```

Run [the conversion and frozen setup](#native-executable-and-weights)
with the new `binary` and `for member in PDB-1 PDB-2`. Keep its fresh
`work`, `py` and `relax_py` paths. This works without a PyTorch install.
Generate the pool plan directly from the registry. Substitute a target
or a single pool name for `long` to run a subset.

```bash
"$py" -IB "$fleet/test_long.py"
python3 -EsSB "$check/long_cases.py" long > "$work/plan.tsv"
run=("$py" -IB "$fleet/check.py" --repo "$repo")
run_gate() {
  local dest=$1 rc=0
  shift
  "${run[@]}" --out "$dest" "$@" || rc=$?
  if (( rc == 1 )) && [[ -s "$dest/report.json" ]]; then
    printf 'Numerical mismatch in %s\n' "$dest" >&2
  elif (( rc != 0 )); then
    return 2
  fi
}
while read -r key member seed samples; do
  run_gate "$work/smoke/$key" --target "$key" --gate smoke \
    --binary "$binary" --weights "$work/$member"
done < "$work/plan.tsv"
```

These direct live commands assume a dedicated GPU. On the Dell, use
[the guarded wrapper](LONG.md#run-on-dell-xps) for live checks. It
passes the shared lock and all pause files to the same runner.

### Original long controls

Only the reference captures use PyTorch. Follow
[the reference setup](#create-independent-original-references) to
define `capture_release` and create the pristine v1.0.4 source tree.
Skip its short-case loop. Use a new directory per invocation. The
allocator bound below is for the laptop. It leaves the device guard
active. The four trunk passes use chunk size 64 throughout. Diffusion
retains five samples per chunk.

```bash
captures="$work/diagnostics"
release_timeout=2400
while read -r key member seed samples; do
  flag="--pdb${member#PDB-}"
  pt="$repo/release_data/checkpoints/casp_fleet/$member.pt"
  if [[ ! -f "$pt" ]]; then pt="$work/ckpt/$member.pt"; fi
  for arm in primary repeat bf16; do
    dtype=fp32
    if [[ $arm = bf16 ]]; then dtype=bf16; fi
    source_root="$work/pristine" capture_release "$arm-$key" "$seed" "$key" \
      "$samples" "$dtype" "$flag" "$pt" --inputs "$repo/casp17" \
      --chunk-size 64 --allocator-mib 4432 --source-v104 "$work/pristine"
  done
done < "$work/plan.tsv"
```

Use the first capture to derive the score-only controls. A new run
can differ slightly from the original reference. Compare it with the
existing fixtures and preserve both records.

```bash
while read -r key member seed samples; do
  "${run[@]}" --target "$key" --gate capture --original "$captures/primary-$key" \
    --out "$work/controls/$key"
done < "$work/plan.tsv"
```

### Long file checks and audit

A raw comparison uses the first capture. Each completed run writes
a native receipt, even if it fails a numerical threshold. The next
commands verify every ranked file and run each distinct finalization
once per implementation. The optional second CPU run checks repeated
finalization of identical inputs on all three FP32 paths. The Dell
study used `repeat_finish=1`. Set it to 0 for a shorter audit. To
re-score a previous live run, set `live` to its root and skip the first
loop.

```bash
live="$work/live"
while read -r key member seed samples; do
  run_gate "$live/$key" --target "$key" --gate raw --oracle "$captures/primary-$key" \
    --binary "$binary" --weights "$work/$member"
done < "$work/plan.tsv"

export CUDA_VISIBLE_DEVICES=-1 OPENMM_CPU_THREADS=1 OPENMM_DEFAULT_PLATFORM=CPU
repeat_finish=1
rerun=()
if (( repeat_finish )); then rerun=(--refinished "$work/refinished"); fi
finish_pool() {
  local priority=$1 dest=$2 rc=0
  nice -n "$priority" "$py" -IB "$fleet/long_finalize.py" --repo "$repo" --target "$key" \
    "${opts[@]}" --relax-python "$relax_py" --out "$dest" || rc=$?
  if (( rc == 1 )) && grep -q openmm_coordinate_nan "$dest/report.json"; then
    printf 'OpenMM failed on a selected rank in %s\n' "$dest" >&2
  elif (( rc != 0 )); then
    return 2
  fi
}
while read -r key member seed samples; do
  for arm in native primary repeat bf16; do
    case "$arm" in
      native) opts=(--replay "$live/$key/native") ;;
      primary|repeat) opts=(--original "$captures/$arm-$key") ;;
      bf16) opts=(--original "$captures/$arm-$key" --precision bf16) ;;
    esac
    finish_pool 10 "$work/finished/$arm/$key"
    if (( repeat_finish )) && [[ $arm != bf16 ]]; then
      finish_pool 16 "$work/refinished/$arm/$key"
    fi
  done
done < "$work/plan.tsv"
"$py" -IB "$fleet/long_msa.py" --repo "$repo" --checkout "$(dirname "$binary")" \
  --captures "$captures" --out "$work/msa.json"
"$py" -IB "$fleet/long_audit.py" --repo "$repo" --native "$live" \
  --captures "$captures" --finished "$work/finished" --msa "$work/msa.json" \
  "${rerun[@]}" --out "$work/long-results.json"
```

For a single pool, pass the same `--target POOL` to both final scripts.
The finalizer exits with status 1 for a recorded non-finite OpenMM
coordinate. In that case the report preserves the matched raw score
and omits the unavailable final score. Only that specific exception
can continue through the loop. Invalid inputs, missing receipts and
other simulation errors stop the run.
The audit checks receipt hashes, re-scores the original files and
records numerical failures in its output. Its successful completion
means the evidence passed verification. Read the `summary` field for
the actual gate results.

### Rebuild the portable controls

After running the entire panel, combine only original FP32 scores
from the first capture and row hashes from the second. The command
writes new files to the study directory. It uses the archived first
selection for each pool and does not pick a new rank from the scores.
Native results never supply expected values.

```bash
"$py" -IB - "$fleet" "$repo" "$work/controls" "$work/msa.json" "$work" <<'PY'
from pathlib import Path
import sys
fleet, repo, scores, msa, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(fleet))
from long_finalize import selected_files
from long_cases import POOLS, long_case
from metrics import validate_scores
from panel import TARGETS, require, sha, write
from receipts import read

traces = read(msa)["pools"]
controls, rows = {}, {}
for key in POOLS:
    case = long_case(key, repo / "casp17")
    held = selected_files(case, repo)[case.name][1]
    controls[key] = read(scores / key / "scores.json")
    validate_scores(case, controls[key], sha(held))
    trace = traces[key]["reference"]
    require(traces[key]["reference_receipt"], "Require original FP32 capture")
    require(trace["shape"] == [case.msa_rows, TARGETS[case.target]], "Wrong MSA")
    require(len(trace["draws"]) == 4, "Wrong pass count")
    rows[key] = dict(seed=case.seed, msa_sha256=case.msa_sha,
                     checkpoint_sha256=case.checkpoint_sha, trace=trace)
for name, records in [("long-smoke.json", controls), ("long-rows.json", rows)]:
    write(out / name, records)
    print(name, sha(out / name))
PY
```

The shipped fixtures are pinned in [receipts.py](receipts.py) and
[long_msa.py](long_msa.py). A new capture may differ numerically.
Inspect the audit's `primary_smoke` and `row_fixture_exact` per pool
before interpreting any change.

### Dell run record, 24 December 2026

All paths in this section are local to `dell-xps`. The study directory
is `$HOME/code/colabfold-cuda-nucleo-20261223/parity/long-pools-20261224`.
The environment and USalign version match the seven-pool check above.
The integrated checkout uses CUDA `f9e9868`, C++ `f31cac8` and the
conditioning revisions in the build commands. The v1.0.4 runner and
benchmark scoring sources are unchanged. The CUDA run used a 6 GiB
RTX 4050 Laptop GPU with a single device lock, AC power check, pause
files and a 1 GiB free-memory floor. The lowest sampled free memory
was 1,060 MiB for a completed `deep02` run and 1,210 MiB across the
45 original captures. The first complete CPU audit took 11 min 59 s.

| Item | SHA-256 |
|---|---|
| Small-memory patch | `73954d9033f0c65ca40855de724c9262645c35c2b6223014a6791d8c440ebfad` |
| Deep MSA patch | `65fe7cc76e48b2764324e6aa151eb199924352736b9b92db0927f8929748b993` |
| Manifest of 361 build inputs | `e39fc59ec0f08ca956460971d427a5049507b1a9cc06356c495c7b8704868b76` |
| Native executable | `dc398f00668c847b15158c46fb87dc88874529814a240ec896f9c949ede1f558` |
| C++ featurizer | `9555fefb2214cfe19e888f9e1c378c68e5913a7935e89ef7b755407a2c85d10e` |
| First FP32 capture script | `c598d8d5f03a9265eb8b1efa92e26b481828ec37358d347001742e3f288828b8` |
| Repeat FP32 and BF16 capture script | `f2f23b1be50a12e2edeb88032d51aae885e0826885c02a65280776b736e9ace4` |

The original build with only the small-memory patch dropped below the
guard on R2350A1. The first deep-MSA build (`deep01`) blocked more of
the MSA computation and released temporaries. On R2429A4, about 1.36 GB
of confidence scratch space remained live at the second diffusion
chunk. The guard stopped this run too. Build `deep02` releases that
space between chunks. We retained the earlier attempts separately.
The five completed pools R2350A1, R2350A4, R2350Off, R2353A4 and
R2352Off produced 75 identical sample files across the two deep builds.
The 15 files from the first completed R2429A4 chunk also matched.
The reported panel uses `deep02` throughout.

The first FP32 capture ran before the row observer was added. All
second FP32 and BF16 captures recorded the row hashes. The observer
reads each returned index array without drawing random numbers.
Repeating the commands with this checkout uses the current observer
on all three captures. The raw gate compares the original draws directly.
The release environment used PyTorch 2.8.0+cu128. In the BF16 logs,
`cuequivariance_ops.triton.cache_manager` could not query NVML tuning
properties and used A6000 defaults. `nvidia-smi` identified the device
as the RTX 4050 Laptop with 6,141 MiB and driver 595.112.07.

#### Check repeatability of CPU minimization

Run from the long study directory. The R2350Off control used the first
native build under `live02`. Verify the rank files against the second
build under `finished03` too. The `cmp` commands check the input
and output for a fixed arm. Comparing the two different arms is a
separate measurement in the main audit.

```bash
root="$HOME/code/colabfold-cuda-nucleo-20261223"
par="$root/parity"
cd "$par/long-pools-20261224"
repo="$PWD/capture"
fleet="$PWD/trial06/optimization/upstream/nucleo-parity/casp17/fleet"
py="$par/casp1/casp-scorer/.venv/bin/python"
relax_py="$par/fleet2454/relax01/.venv/bin/python"
export CUDA_VISIBLE_DEVICES=-1 OPENMM_CPU_THREADS=1 OPENMM_DEFAULT_PLATFORM=CPU
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
again=$(mktemp -d "$PWD/identical-input.XXXXXXXX")
for arm in primary native; do
  opts=(--original "$PWD/primary-R2350Off")
  if [[ $arm = native ]]; then opts=(--replay "$PWD/live02/R2350Off/native"); fi
  nice -n 12 "$py" -IB "$fleet/long_finalize.py" --repo "$repo" --target R2350Off \
    "${opts[@]}" --relax-python "$relax_py" --out "$again/$arm"
  cmp "$again/$arm/report.json" "finished/$arm/R2350Off/report.json"
  for file in raw.pdb relax100.pdb final.pdb receipt.json; do
    for path in finished finished03; do
      cmp "$again/$arm/rank-1/$file" "$path/$arm/R2350Off/rank-1/$file"
    done
  done
done
```

#### Trace the failed R2429A1 rank

Rank 1 of the repeated FP32 run is draw 0 and corresponds to
`R2429TS488_5`. The original `finished/repeat/R2429A1` attempt
retained the failed input. The direct repeat below used
`nan-rank1-repro` and the same checked inputs as the first attempt.
The following commands use a fresh output path. Keep the preceding
shell variables in the long study directory.

```bash
raw=$("$py" -IB - "$fleet" "$repo" "$PWD/repeat-R2429A1" <<'PY'
from pathlib import Path
import sys
fleet, repo, folder = map(Path, sys.argv[1:])
sys.path.insert(0, str(fleet))
from long_finalize import inputs
from long_cases import long_case
records = repo / "casp17"
p, _ = inputs(long_case("R2429A1", records), records, folder, "fp32")
assert p[1].draw == 0
print(p[1].path)
PY
)
probe=$(mktemp -d "$PWD/openmm-check.XXXXXXXX")
rc=0
timeout 900 nice -n 14 "$relax_py" -IB "$fleet/relax.py" \
  "$repo" R2429A1 "$raw" "$probe/rank-1" > "$probe/run.log" 2>&1 || rc=$?
cmp "$probe/rank-1/raw.pdb" finished/repeat/R2429A1/rank-1/raw.pdb
test "$rc" -ne 0
grep -F 'Particle coordinate is NaN' "$probe/run.log"
test ! -e "$probe/rank-1/final.pdb"
```

The new finalizer in `nan01` records this specific OpenMM exception
and its input hashes. We preserved the first attempt and ran the full
pool again under `finished04/repeat/R2429A1`. The other 14 repeat
directories link to the completed runs. `refinish01` contains the
second finalizations from the same inputs. The comparison keeps the
missing result in the denominator. Unavailable pairs have no TM or
RMSD. The raw score remains available separately.

#### Reproduce the input checks

On the Mac, the pinned source recipe used local Git mirrors of the
same seven revisions. Both memory patches reproduced the Dell's
361 source hashes. The [CPU check](LONG.md#quick-cpu-check) used
Apple Clang, Python 3.12.14 and a frozen environment containing
only the four dependencies of `casp17/pyproject.toml`. The C++
featurizer took 31.25 seconds to compile and its SHA-256 is
`36b246331845654c493f1fd92620bfd8431abbb7b89d26ad66deb2a96b3a8456`.
The test took 3.38 seconds on this Mac and 7.03 seconds on the
Dell during GPU validation. Both times include compiling the
sampler probe. The two runs agreed on every input and template
field. The original Dell traces are in `verified-long-rows.json`.

On the Mac we also ran these CPU tests from a fresh working directory
with `src` pointing to the integrated checkout after both memory
patches. All 18 seed checks and all four C++ programs passed.

```bash
cx="$kit/casp17/conditioning"
features="$src/cpp/featurise"
(
  cd "$(mktemp -d)"
  python3 -BIS "$kit/contribution/check_seed_host.py" "$src"
  c++ -std=c++17 -O1 -ffp-contract=off -pthread -I "$features" \
    "$cx/test_main_features.cpp" -o test_main_features
  ./test_main_features
  for name in template_reader nucleo1_msa template_merge_and_ccd; do
    c++ -std=c++17 -O1 -ffp-contract=off -pthread "$features/${name}_test.cpp" -o "$name"
    "./$name"
  done
)
```

For the corresponding input check on the Dell, run from the long
study directory using the [same environment](#check-repeatability-of-cpu-minimization).

```bash
fleet="$PWD/nan01/optimization/upstream/nucleo-parity/casp17/fleet"
dest=$(mktemp -d "$PWD/portable-check.XXXXXXXX")
time "$py" -IB "$fleet/long_msa.py" --repo "$repo" --checkout "$PWD/deep02" \
  --out "$dest/input-check.json"
```

As a negative control, return the sampled rows in reverse order
without changing their counts. Run this on the Mac or a second host
after the [portable check](LONG.md#quick-cpu-check), with `src` set
to the absolute source path. A temporary copy of the sampler should
fail all four ordering checks while the alignment and four templates
still match.

```bash
py="$check/.venv/bin/python"
alt=$(mktemp -d)
mkdir -p "$alt/af3/src" "$alt/cpp/featurise"
ln -s "$src/af3/src/nucleo_rna.inc" "$alt/af3/src/nucleo_rna.inc"
ln -s "$src/cpp/featurise/featurise" "$alt/cpp/featurise/featurise"
sed 's/return order;/std::reverse(order.begin(), order.end()); return order;/' \
  "$src/af3/src/nucleo_rng.h" > "$alt/af3/src/nucleo_rng.h"
rc=0
"$py" -IB "$check/fleet/long_msa.py" --checkout "$alt" --target R2350A4 \
  --out "$alt/reversed.json" || rc=$?
test "$rc" -eq 1
"$py" -IBS - "$alt/reversed.json" <<'PY'
import json, sys
from pathlib import Path
p = json.loads(Path(sys.argv[1]).read_text())["pools"]["R2350A4"]
assert p["features"]["passed"] and not p["passed"]
assert [k for k, v in p["checks"].items() if not v] == ["draws"]
for a, b in zip(p["native"]["draws"], p["reference"]["draws"], strict=True):
    assert a["count"] == b["count"] and a["sha256"] != b["sha256"]
PY
```

#### Trace the actual Dell runs

The native build `deep02` ran the seven earlier pools in
`fleet-panel-20261224/runs/20261224T144357Z-dRWj5gvH`. It passed the
raw FP32 checks for all 88 draws, with 88 matching ranks and maximum
C1′ RMSD of 0.000577 Å. The earlier build at
`20261224T101929Z-CbFb4rYs` passed with maximum C1′ RMSD of
0.000734 Å. The two builds produced 40 byte-identical sample files out of
264. Both sets of small numerical differences fit the raw tolerances.

The long study used `live03` for the first native predictions and
`live04` for independent R2429 repeats. Replays of `live03` are under
`runs/20261224T144734Z-yYUFIrH6` for the raw gate and
`runs/20261224T144532Z-osl5VH7k` for the score-only check.
The file ranks, selected draws, native receipts and archive scores
agreed across all three. Every per-draw FP32 comparison in the raw
replay matched the live report. The score-only control flagged both
pools with a raw failure.

The sum of the 15 `elapsed_s` values was 2,300.706 s for the live runs,
197.512 s for CPU replay with direct comparisons and 99.125 s for
score-only replay. Only the live measurements include new inference.
Use the same mode and inputs when comparing timings.

The first two blocks below check the saved results. The last one
repeats the three GPU runs and produces a fresh output directory.
Keep the Dell environment from the previous section.

```bash
cd "$par/long-pools-20261224"
fleet="$PWD/trial10/optimization/upstream/nucleo-parity/casp17/fleet"
raw_replay="$PWD/runs/20261224T144734Z-yYUFIrH6"
smoke_replay="$PWD/runs/20261224T144532Z-osl5VH7k"
"$py" -IBS - "$PWD/live03" "$raw_replay" "$smoke_replay" <<'PY'
import json, sys
from pathlib import Path
def reports(root):
    return {p.parent.name: json.loads(p.read_bytes()) for p in Path(root).glob("*/report.json")}
live, raw, smoke = map(reports, sys.argv[1:])
assert live.keys() == raw.keys() == smoke.keys() and len(live) == 15
for key, r in raw.items():
    for field in ("scores", "file_rank", "draw", "process", "raw_to_archive"):
        assert r[field] == live[key][field] == smoke[key][field]
    assert r["raw_parity"] == live[key]["raw_parity"]
for runs in live, raw, smoke:
    print(sum(r["passed"] for r in runs.values()), sum(r["elapsed_s"] for r in runs.values()))
PY
```

```bash
compare_samples() {
  "$py" -IBS - "$@" <<'PY'
from pathlib import Path
import hashlib, json, sys
first, second = map(Path, sys.argv[1:3])
def digest(p):
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").digest()
def hashes(run):
    tree = run / "native/_native"
    return {f.relative_to(tree): digest(f) for f in tree.rglob("fold_sample*") if f.is_file()}
keys = sys.argv[3:] or sorted(p.parent.name for p in second.glob("*/report.json"))
assert keys
count = matches = 0
for key in keys:
    a, b = [json.loads((p / key / "report.json").read_text()) for p in (first, second)]
    old, new = hashes(first / key), hashes(second / key)
    assert old.keys() == new.keys() and len(new) == 3 * len(b["scores"]["rows"])
    equal = sum(old[t] == v for t, v in new.items())
    print(key, equal, len(new), a["scores"] == b["scores"], a["raw_parity"] == b["raw_parity"])
    count += len(new)
    matches += equal
print(matches, "of", count, "sample files identical")
PY
}
compare_samples "$PWD/live03" "$PWD/live04" R2429Expand R2429A4 R2429A1
short="$par/fleet-panel-20261224/runs"
compare_samples "$short/20261224T101929Z-CbFb4rYs" "$short/20261224T144357Z-dRWj5gvH"
```

```bash
rc=0
bash "$fleet/dell.sh" --target R2429 --binary "$PWD/deep02/cf-af3" || rc=$?
test "$rc" -le 1
```

The three repeated R2429 runs reproduced all 135 sample files, ranking
and geometry comparisons. Keep raw files and checkpoints in the study
directory. The compact audit stores hashes and scores only.

### Memory controls on R2429

To separate the MSA changes from the cleanup between diffusion
batches, build a fresh [pinned source directory](#build-and-input-plan)
for each control. The first one (`cleanup01`) applies only the cleanup
hunk on top of the original small-memory patch. Its native binary was
`6290f3fd352b316d22e5c68d03d446548277d963182b04d048fcd7267e5fd285`.
The GPU guard stopped R2429Expand at 1,008 MiB free. This attempt
produced no valid score. The second one (`lifetime01`) adds three
earlier releases of temporary storage. It keeps the original 64 × 2²⁰
element budget for MSA operations. The 8 × 2²⁰ setting belongs to
`deep02` only.

```bash
cd "$src"
git apply --whitespace=error "$kit/contribution/pr47/small-memory.patch"
# Keep only the between-batch scratch release from the deep MSA patch.
awk '/^diff --git / { if (++file > 1) exit }
     /^@@ / { ++hunk }
     hunk != 1 { print }' "$kit/contribution/pr47/deep-msa.patch" \
  | git apply --whitespace=error -
```

Apply this next block only in the second source directory, before
compilation. It acts on the pinned driver from the preceding block.

```bash
python3 -BIS - <<'PY'
from pathlib import Path
p = Path("af3/src/trunk.cuh")
lines = p.read_text().splitlines(keepends=True)
edits = [
    ("scaleRows<T>(L, t.msaMask, rows, O, R);", "opm.ln", ""),
    ('if (!updateFirst) { outerProductMean<T>(t, B + ".outerProductMean", lnOpm); stage("msa.opm"); }', "opm.", "!updateFirst && "),
    ('msaAttention<T>(t, B + ".msaAttention1", "", lnAtt); stage("msa.attention");', "msaatt.", ""),
]
for marker, key, extra in edits:
    i, = (i for i, line in enumerate(lines) if line.strip() == marker)
    lines.insert(i+1, '  if (' + extra + 't.native && t.Smax > 1024) { releaseScratch({ "' + key + '" }); trimPool(); }\n')
p.write_text("".join(lines))
PY
```

The build and CPU tests were the same for both controls. Each passed
18 seed checks and 39 featurizer tests. The second executable was
`ba15c885ad093df61b5e54110de0060d5764b4807831e5dd9d06b3acfe74c37d`.
Both builds reproduced the `deep02` featurizer digest.

```bash
python3 -BIS "$kit/contribution/check_seed_host.py" "$src"
CUDA_VISIBLE_DEVICES=-1 nice -n 12 bash build-local.sh --archs=89 af3
(cd cpp/featurise && python3 -B nucleo1_test.py && python3 -B nucleo_cond_test.py)
sha256sum cf-af3 cpp/featurise/featurise
```

To compare the second build on the Dell, use the same power, device
and pause checks. Preserve the test order since the case that failed
on the first build should run first.

```bash
study="$HOME/code/colabfold-cuda-nucleo-20261223/parity/long-pools-20261224"
for pool in R2429Expand R2429A4 R2429A1; do
  rc=0
  bash "$study/check.sh" --target "$pool" --binary "$study/lifetime01/cf-af3" || rc=$?
  test "$rc" -le 1
done
```

The third control (`tile16`) changes only the MSA tile budget in
`deep02` from 8,388,608 to 16,777,216 elements. Use a new source
directory as in [the build instructions](#build-and-input-plan)
and apply both memory patches before this edit. Run from that
directory.

```bash
python3 -BIS - <<'PY'
from pathlib import Path
f = Path("af3/src/trunk.cuh")
text = f.read_text()
expr = "compactRnaMsa ? ((size_t)8 << 20) : CHUNK"
assert text.count(expr) == 1
f.write_text(text.replace(expr, expr.replace(")8 ", ")16 ")))
PY
python3 -BIS "$kit/contribution/check_seed_host.py" "$src"
CUDA_VISIBLE_DEVICES=-1 nice -n 12 bash build-local.sh --archs=89 af3
(cd cpp/featurise && python3 -B nucleo1_test.py && python3 -B nucleo_cond_test.py)
sha256sum cf-af3 cpp/featurise/featurise
```

This build passed the same 18 seed and 39 featurizer tests. Its
executable SHA-256 was
`4a2a8c3c9440766aa817febedad78340557426afe2128b5fe7d9ca90b1034733`.
The featurizer matched `deep02`. As before, stop if a guard rejects
the run. The following commands use the Dell study directory.

```bash
cd "$study"
for pool in R2429Expand R2429A4 R2429A1; do
  rc=0
  bash check.sh --target "$pool" --binary "$study/tile16/cf-af3" || rc=$?
  test "$rc" -le 1
done
```

### Re-score the full Dell study

The [compact results](../../measurements/casp17-fleet-long.json) include
the original, repeated and native FP32 comparisons, BF16 selections,
archive scores, identical-input controls and timing metadata. The
original run wrote `long-results.json` in the study directory and its
progress to `long-results.log`. The independent CPU replay below
took 10 min 47 s and reproduced all 166,925 bytes of the report
from the same files on the Dell. Each run uses a fresh directory.

```bash
set -euo pipefail
root="$HOME/code/colabfold-cuda-nucleo-20261223"
cd "$root/parity/long-pools-20261224"
fleet="$PWD/trial10/optimization/upstream/nucleo-parity/casp17/fleet"
py="$root/parity/casp1/casp-scorer/.venv/bin/python"
export NUCLEO_USALIGN="$root/rebased/quality/bin/USalign"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
unset PYTHONPATH PYTHONHOME LD_PRELOAD
dest=$(mktemp -d "$PWD/audit.XXXXXXXX")
time nice -n 8 "$py" -IB "$fleet/long_audit.py" --target long \
  --repo "$PWD/capture" --native "$PWD/live03" --captures "$PWD" \
  --finished "$PWD/finished04" --refinished "$PWD/refinish01" \
  --msa "$PWD/verified-long-rows.json" --out "$dest/long-results.json" \
  > "$dest/long-results.log" 2>&1
cmp "$dest/long-results.json" "$PWD/long-results.json"
printf '%s  %s\n' 2b2a255c6eb9955ca03e3dfc2eb52c1a467a0daeec6c9229d10765f43b0390c4 \
  "$dest/long-results.json" | sha256sum -c -
```

### Compare the saved memory controls

The guarded runs above print new output locations. The study saved
the earlier buffer release results in `control02` and the doubled tile
results in `control03`, one directory per pool. To recheck these
files against each FP32 capture, use the environment from the
[full audit](#re-score-the-full-dell-study) and the
[`compare_samples` function](#trace-the-actual-dell-runs).

```bash
repo="$PWD/capture"
dest=$(mktemp -d "$PWD/paired-checks.XXXXXXXX")
for control in "$PWD/control02" "$PWD/control03"; do
  compare_samples "$PWD/live03" "$control" R2429Expand R2429A4 R2429A1
  nice -n 12 "$py" -IB - "$fleet" "$repo" "$control" "$dest" <<'PY'
import json, sys
from pathlib import Path
fleet, repo, run, dest = map(Path, sys.argv[1:])
sys.path.insert(0, str(fleet))
from long_audit import PAIRS, check_scorer, compare_inputs, direct, inputs, raw_summary, read
from long_cases import long_case
from cases import campaign_case
from panel import sha
check_scorer(repo)
sys.path.insert(0, str(repo / "benchmark"))
from scoring import tools
tools.assert_usalign()
checks = {}
for key in ("R2429Expand", "R2429A4", "R2429A1"):
    case = long_case(key, repo / "casp17")
    case.verify_record(repo / "casp17")
    live = run / key
    report = read(live / "report.json")
    process = report["process"]
    assert process["guard"]["min_free_mib"] >= 1024
    preds = {}
    for label in ("native", "primary", "repeat"):
        native = label == "native"
        source = live / "native" if native else Path(label + "-" + key)
        p, receipt = inputs(case, repo / "casp17", source, "native" if native else "fp32")
        if label == "primary":
            assert receipt == report["oracle_receipt"]
        if case.template and not native:
            recipe = campaign_case(case, repo / "casp17")
            assert compare_inputs(recipe, live / "native", source) == report["features"]
        preds[label] = list(p.values())
    row = dict(binary=process["binary_sha256"], report=sha(live / "report.json"),
               min_free_mib=process["guard"]["min_free_mib"])
    for pair, (left, right) in PAIRS.items():
        result = direct(case, preds[left], preds[right])
        if pair == "native_primary":
            assert result == report["raw_parity"]
        row[pair] = raw_summary(result)
    checks[key] = row
    print(key, row["min_free_mib"], [(r["matched_ranks"], r["failed_draws"],
          r["max_c1p_rmsd"]) for r in (row[pair] for pair in PAIRS)], flush=True)
assert len({r["binary"] for r in checks.values()}) == 1
with (dest / (run.name + ".json")).open("x") as f:
    json.dump(checks, f, allow_nan=False, sort_keys=True)
PY
  sha256sum "$dest/${control##*/}.json"
done
```

The table in [the results](LONG.md#did-the-smaller-msa-tiles-cause-the-swap)
uses the first original for the RMSD values. Both controls had
the same four failing draws against each original. The minimum
observed free memory was 1,174 MiB on `lifetime01` and 1,706 MiB
on `tile16`. Every one of the 135 sample files in each control differed
from the corresponding `deep02` file. The earlier repeat with the
same `deep02` executable matched 135 of 135 byte for byte.

| Local check | SHA-256 |
|---|---|
| `paired-checks/control02.json` | `de88fc256ad00c130d3e59a3c0803d14049c8c70318414ecfaf01dba4183fe4c` |
| `paired-checks/control03.json` | `f00b2a1b88453492cdbc5b26622a1701a4e23138d7b81bdc77fe77290e89bd1d` |
