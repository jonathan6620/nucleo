# CASP17 fleet commands

For the [seven-case panel](#seven-selections-on-24-december-2026),
start with the full panel instructions below. The earlier Distilled-2
commands reproduce the two original cases.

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
