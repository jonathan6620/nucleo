# Distilled-2 run log, 23 December 2026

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
only on R2454 restored the [paired results](README.md#what-the-measurements-say).
