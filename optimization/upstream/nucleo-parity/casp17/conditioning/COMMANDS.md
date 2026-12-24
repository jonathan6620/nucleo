# Conditioning run log, 24 December 2026

The prepared [Dell shortcut](README.md#run-on-dell-xps) is the shortest
route. The following commands reproduce the experiment in a fresh
directory on Linux. Start in Nucleo with the public v1.0.4 source,
its CASP17 records and the released post-CASP checkpoint available.
Use Bash, Git, Python 3.12, uv, zstd, a CUDA toolchain and the benchmark's
USalign 20241108. Set `NUCLEO_USALIGN` to its absolute path. The Dell
used GCC 14.3.0, CUDA 12.9.86 and a 6 GiB RTX 4050 Laptop GPU, sm_89.

## Prepare and build

```bash
set -euo pipefail
repo=$PWD
kit=$repo/optimization/upstream/nucleo-parity
cx=$kit/casp17/conditioning
work=$(mktemp -d "$HOME/nucleo-conditioning.XXXXXXXX")
printf 'Study directory %s\n' "$work"
pt="$repo/release_data/checkpoints/nucleo_post_casp.pt"
test -x "$NUCLEO_USALIGN"
printf '%s  %s\n' 88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51 "$pt" | sha256sum -c -
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --frozen --project "$kit/casp17" --python 3.12
py="$kit/casp17/.venv/bin/python"
"$py" -IB "$cx/test_conditioning.py"
"$py" -IB "$kit/casp17/fleet/test_fleet.py"
python3 -BIS "$kit/native/af3/test_prepare_nucleo.py"
cd "$work"
git init -q cuda
git -C cuda fetch --depth=1 https://github.com/ramithuh/colabfold-cuda.git 976bfe4fdee157dfdb4b51368722b9ba7e530db7
git init -q cpp
git -C cpp fetch --depth=1 https://github.com/ramithuh/colabfold-cpp.git fccdf8ba28702ed7ba9d815e5e57ae456aafe082
export CUDA_HOME=/usr/local/cuda-12.9 CUDA_VISIBLE_DEVICES=0
export PATH="$CUDA_HOME/bin:$PATH" NVCC_CCBIN="$(command -v g++)"
for mode in stock parity; do
  bash "$cx/assemble.sh" cuda cpp "$work/$mode" "$mode"
  (
    cd "$work/$mode"
    bash build-local.sh af3
    ldd cf-af3 > libraries.txt
    if grep -Ei 'torch|python|not found' libraries.txt; then exit 1; fi
    sha256sum cf-af3 cpp/featurise/featurise
    cd cpp/featurise
    python3 -B nucleo1_test.py
    python3 -B nucleo_cond_test.py
  )
done
cmp stock/af3/src/trunk.cuh parity/af3/src/trunk.cuh
cmp stock/cpp/featurise/featurise parity/cpp/featurise/featurise
```

[assemble.sh](assemble.sh) exports the two pinned Git trees without
editing either checkout. Both builds passed the 18 Nucleo and 21
conditioning CPU tests. The adapted build passed the 18 host seed
checks. Both used the same compiler and an isolated build log.

## Convert the released checkpoint

The converter reads verified byte offsets using the Python standard
library. The 123 additional records contain 65 contact and 58 RNA template
records. The uncompressed checksum is authoritative across zstd versions.

```bash
python3 -BIS "$kit/native/af3/prepare_nucleo.py" --conditioning "$pt" "$work/expanded"
zstd -qdc "$work/expanded/nucleo1.bin.zst" | sha256sum
```

The verified raw SHA-256 is
`7d4ee2817bdc3a8c1a5d27584fabc50c913d2e9b124a8e7398d0a7e3433b0fbe`.
The Dell compressed SHA-256 was
`92f9ddc959cf1a3526ca70bb504232924e63121af9f1df55cdc7b5da80b71e3d`.
The reduced post-CASP weights are rejected before GPU work.

The following developer check is optional. It regenerates only a copy
plan in the study directory. It verifies the 361 base records before
writing the added offsets. The independent
[reference converter](https://github.com/ramithuh/colabfold-js/blob/dabe903b48199b23989679c0e08fac7ccdd2bc54/tools/convert_nucleo_blob.py)
accounted for 4,446 mapped and 266 skipped checkpoint tensors. No tensor
was unaccounted for. Conversion of the optional reference binary uses
the original PyTorch environment with its safe loader on CPU.

```bash
curl -fsSL https://raw.githubusercontent.com/ramithuh/colabfold-js/dabe903b48199b23989679c0e08fac7ccdd2bc54/tools/convert_nucleo_blob.py \
  -o "$work/convert_nucleo_blob.py"
printf '%s  %s\n' 8254382384a8e7d183ff71bd0ca4e4eec3a26a506b047171d5db89c0dc685096 "$work/convert_nucleo_blob.py" | sha256sum -c -
"$py" -IB "$kit/validation/layout_plan.py" --conditioning "$pt" "$work/convert_nucleo_blob.py" "$work/additional.json"
cmp "$work/additional.json" "$kit/native/af3/nucleo_conditioning.json"
# The last two commands use the original environment for the independent check.
CUDA_VISIBLE_DEVICES="" python -IB "$work/convert_nucleo_blob.py" --checkpoint "$pt" \
  --out "$work/original.bin" --shapes-out "$work/original.shapes.json"
zstd -qdc "$work/expanded/nucleo1.bin.zst" | cmp - "$work/original.bin"
```

## Capture two independent references

Use the original Nucleo runtime with the verified release data. Follow
[the reference setup](../../VALIDATION.md#capture-the-original-runner)
for `base`, `lock`, `pause` and the `capture_release` Bash function.
Use the function definition only. The v1.0.4 source tree below replaces
the older pristine tree for these calls. The reference wrapper verifies
the source files, embedded settings, checkpoint, seed, device headroom,
draw count and trace digests. Replays use cached release predictions without PyTorch.

```bash
rev=c48a9cb3f3f8977841b53160efa7352deb462c3e
mkdir "$work/pristine" "$work/diagnostics"
git -C "$repo" archive "$rev" -- nucleo runner | tar -xf - -C "$work/pristine"
(cd "$work/pristine" && find nucleo runner -type f | LC_ALL=C sort | xargs sha256sum > sources.sha256)
targets=R2454,R2454T,R2452,R2452T,R2452M,R2452MT,Hairpin,HairpinSS,Knot,KnotSS,Short,Signed,Priority
for tag in primary repeat; do
  source_root="$work/pristine" capture_release "$tag" 101 "$targets" 5 fp32 \
    --conditioning --inputs "$repo/casp17" --source-v104 "$work/pristine"
done
```

The original production runner uses `nucleo_post_casp.pt`, five raw
draws per job and the embedded ten-pass configuration. Both TF32 modes
are off. Captures include pre-ranking draw traces, features, model
coordinates and confidence files. Keep them on the evaluation host.

## Compare the builds and archives

Run these commands on a dedicated GPU. On the shared Dell use the
[wrapper](dell.sh), which also supplies the lock and pause markers.
Return to the scoring environment and keep the absolute `py` path
created above. A separate `--records` directory is useful when the
archived input files and the pinned scoring checkout are staged separately.

```bash
cd "$work"
unset PYTHONPATH PYTHONHOME LD_PRELOAD
runs="$work/results"
mkdir "$runs"
common=(--repo "$repo" --records "$repo/casp17" --reference "$work/diagnostics/primary")
check_conditioning_run() {
  local name=$1 rc=0
  shift
  "$py" -IB "$cx/check_conditioning.py" "${common[@]}" --out "$runs/$name" "$@" || rc=$?
  printf '%s exit %s\n' "$name" "$rc"
  if (( rc > 1 )) || [[ ! -s "$runs/$name/report.json" ]]; then return 2; fi
}
live=(--binary "$work/parity/cf-af3" --weights "$work/expanded")
replay=(--replay "$runs/matched/native" --featurise "$work/parity/cpp/featurise/featurise")
check_conditioning_run repeat --repeat "$work/diagnostics/repeat"
check_conditioning_run matched "${live[@]}"
check_conditioning_run reverse "${live[@]}" --reverse
check_conditioning_run stock --binary "$work/stock/cf-af3" --weights "$work/expanded"
check_conditioning_run replay "${replay[@]}"
"$py" -IB "$cx/archive.py" "${common[@]}" --out "$runs/original.json"
"$py" -IB "$cx/archive.py" "${common[@]}" "${replay[@]}" --out "$runs/native.json"
"$py" -IB "$cx/audit_conditioning.py" --records "$repo/casp17" --runs "$runs" --out "$work/measurements.json"
```

The run function continues after a complete numerical failure so all
controls get measured. Check `passed` and `failed_checks` in each report.
An audit exit of zero means the evidence is consistent. It leaves the
numerical verdicts unchanged. The audit checks run settings, input and
output digests, rank permutations, gate calculations, replay equality
and reverse-order sample hashes. Archive comparisons use all 25 pairs
per case and group. The decimal diagnostic repeats each server matrix
with the same USalign executable and recomputes its optimal assignment.
It runs separately from the short regression command.

## Integrate the two open PRs on the tested CUDA main

This is a local build of specific revisions. The upstream pull requests
remain separate. Start with the build setup above and the same two
working Git repositories. Fetch the parents of the two conditioning
commits to apply only their changes. The integration uses the C++ pin
of [CUDA main at 0460617](https://github.com/sokrypton/colabfold-cuda/commit/0460617579ea4c7fcfaf7436e9c177478e65cbea),
[fee27fe](https://github.com/sokrypton/colabfold-cpp/commit/fee27fea282a88159f9dcc08751a2a0431b7764d).
It applies the AF3 source changes from [CUDA PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47)
and the C++ changes from [PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24)
before adding conditioning. It keeps main's own process-seed fix and
duplicate-seed rejection. Both variants use the same
[C++ compatibility changes](main-templates.patch).

```bash
cd "$work"
git -C cuda fetch --depth=2 https://github.com/ramithuh/colabfold-cuda.git 976bfe4fdee157dfdb4b51368722b9ba7e530db7
git -C cpp fetch --depth=2 https://github.com/ramithuh/colabfold-cpp.git fccdf8ba28702ed7ba9d815e5e57ae456aafe082
git -C cuda fetch --depth=2 https://github.com/sokrypton/colabfold-cuda.git \
  0460617579ea4c7fcfaf7436e9c177478e65cbea 35b3a5955aec056e04c5740c1f5dd07aaaf0997f
git -C cpp fetch --depth=1 https://github.com/sokrypton/colabfold-cpp.git \
  fee27fea282a88159f9dcc08751a2a0431b7764d 8ac497b135794fb0b860f2336f30fd1f2cbb3a20 \
  9b1a7b05baa8e2419dfb9888db8b627d9eb264e9
for mode in main main-parity; do
  bash "$cx/assemble.sh" cuda cpp "$work/$mode" "$mode"
  (
    cd "$work/$mode"
    bash build-local.sh af3
    sha256sum cf-af3 cpp/featurise/featurise
    cd cpp/featurise
    python3 -B nucleo1_test.py
    python3 -B nucleo_cond_test.py
  )
done
cmp main/af3/src/trunk.cuh main-parity/af3/src/trunk.cuh
cmp main/cpp/featurise/featurise main-parity/cpp/featurise/featurise
features="$work/main/cpp/featurise"
c++ -std=c++17 -O1 -ffp-contract=off -pthread -I "$features" "$cx/test_main_features.cpp" -o test_main_features
./test_main_features
for name in template_reader nucleo1_msa template_merge_and_ccd; do
  c++ -std=c++17 -O1 -ffp-contract=off -pthread "$features/${name}_test.cpp" -o "$name"
  "./$name"
done
```

The compatibility test checks mmCIF model and author numbering,
quoted and unquoted C1′ names, masked polymer atoms and the exact
ligand atom ID. The source trees are disposable test builds. The flags
`main` and `main-parity` both include the two PRs, conditioning and
these C++ changes. Only `main-parity` adds the release sampler.

Run the following after the reference captures and the first comparison
above, keeping the same Bash function and directory variables. The name
`stock` below denotes the integrated control without the sampler.

```bash
runs="$work/integration"
mkdir "$runs"
live=(--binary "$work/main-parity/cf-af3" --weights "$work/expanded")
replay=(--replay "$runs/matched/native" --featurise "$work/main-parity/cpp/featurise/featurise")
check_conditioning_run repeat --repeat "$work/diagnostics/repeat"
check_conditioning_run matched "${live[@]}"
check_conditioning_run replay "${replay[@]}"
check_conditioning_run reverse "${live[@]}" --reverse
check_conditioning_run stock --binary "$work/main/cf-af3" --weights "$work/expanded"
"$py" -IB "$cx/archive.py" "${common[@]}" --out "$runs/original.json"
"$py" -IB "$cx/archive.py" "${common[@]}" "${replay[@]}" --out "$runs/native.json"
"$py" -IB "$cx/audit_conditioning.py" --records "$repo/casp17" --runs "$runs" \
  --out "$work/measurements-main.json"
```

After both audits have checked the actual files against their receipts,
compare the per-draw hashes across the two integrations. The command
below assumes the two fresh result directories above.

```bash
"$py" -IB - "$work/results" "$work/integration" <<'PY'
import json, sys
from pathlib import Path
def samples(directory):
    receipt = json.loads((directory / "native/receipt.json").read_bytes())
    return {k: v for k, v in receipt["files"].items() if Path(k).name.startswith("fold_sample")}
for run in ("matched", "stock"):
    before, after = (samples(Path(base) / run) for base in sys.argv[1:])
    assert len(before) == len(after) == 195
    print(run, sum(after.get(name) == digest for name, digest in before.items()), "of 195 identical")
PY
```

The first combined build failed. Applying the conditioning diff directly
conflicted with the newer quote reader. Retaining that reader alone left
references to the old eight-argument `constraintTokens`, `t.names`,
`CifAtom.resSeq` and `CifAtom.iCode`. The failed build is in
`mainstock` on the Dell. Reproduce the resolved version with `main`
or `main-parity`, both of which apply the compatibility patch.

### CUDA update at f9e9868

The four-argument commands above retain `0460617`. To build the
[24 December update](https://github.com/sokrypton/colabfold-cuda/commit/f9e9868a6c211ab871e7e7f7dc689b147d0b81bf)
with its [C++ pin](https://github.com/sokrypton/colabfold-cpp/commit/f31cac8f150515801a4e392961ef977f48f5b66d),
use the same clones with the PR and conditioning revisions fetched above.
The optional last argument works for `main` and `main-parity`. These
commands use the sampler variant on a dedicated Linux GPU.

```bash
cd "$work"
git -C cuda fetch --depth=1 https://github.com/sokrypton/colabfold-cuda.git f9e9868a6c211ab871e7e7f7dc689b147d0b81bf
git -C cpp fetch --depth=1 https://github.com/sokrypton/colabfold-cpp.git f31cac8f150515801a4e392961ef977f48f5b66d
bash "$cx/assemble.sh" cuda cpp "$work/tippar" main-parity f9e9868
(cd tippar && bash build-local.sh af3)
(cd tippar/cpp/featurise && python3 -B nucleo1_test.py && python3 -B nucleo_cond_test.py)
python3 -BIS "$cx/check_alignment.py" "$work/tippar"
runs="$work/tip-eval"
mkdir "$runs"
check_conditioning_run matched --binary "$work/tippar/cf-af3" --weights "$work/expanded"
check_conditioning_run replay --replay "$runs/matched/native" --featurise "$work/tippar/cpp/featurise/featurise"
```

The first integration attempt stopped at the PR 24 alignment hunk in
`featurise/af3_export.h`. The assembly script now keeps the upstream
`readAlignment` call where the PR moves query validation. On the older
`main-parity` binary the saved paired search changed `batch.pairedRows`
and `batch.profile` with Windows line endings. The new build reproduced
all 65 fields on both test fixtures. This is a CPU test with no weights.

The Dell run on 24 December used `tippar/cf-af3` in the same study
directory as the earlier build. The 39 upstream Nucleo tests and the
seed, batch, chunking and explicit sampler checks passed. The 85.652 s
live run and 4.738 s CPU replay agreed on all target metrics. Comparing
the `matched` sample hashes under `tip-eval` and `integrated01` gave
195/195 identical files. Both runs retained the single R2452T failure.
The original measurement files still describe their original binaries.

| Local file under the Dell study directory | SHA-256 |
|---|---|
| `tippar/cf-af3` | `b1c27d83d1d4683f98528efdb168a84167eee9a594d422af65119521997b2366` |
| `tippar/cpp/featurise/featurise` | `9555fefb2214cfe19e888f9e1c378c68e5913a7935e89ef7b755407a2c85d10e` |
| `tip-eval/matched/report.json` | `c30037dce2f1415e8c90a25b099c224e1d529405f7b9e5b0c47d6d34ff54a384` |
| `tip-eval/replay/report.json` | `ac11dbc3ff71657be3e894667e4bfd647212ee1d07b1f0b5845102f2f61c0238` |

To verify the updated Dell run on CPU, use this command. Exit 1 is
expected for the recorded TM failure.

```bash
ssh dell-xps 'cd ~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224 && bash check.sh --replay tip-eval/matched/native --featurise tippar/cpp/featurise/featurise'
```

## Dell records

On dell-xps the study directory is
`~/code/colabfold-cuda-nucleo-20261223/parity/condition-976bfe4-20261224`.
The two source trees are `unmodified` and `adapter`, the captures are
`primary` and `repeat` and the new weights are in `expanded`.
`pair01` contains the first comparison. `release01/matched` is the
second forward run. Both gave identical per-draw files. The final audit
uses that second run, its CPU replay and the two original captures.
The reverse and stock controls are CPU replays of `pair01` linked to
their original native receipts under `audit02/study`. The installed
`release02` checker uses a distinct Python module name so it can run
alongside the fleet suite. The installed command reproduced the same
report apart from elapsed time. To rebuild the compact report from these local records
without using a GPU, start on the Dell.

```bash
root="$HOME/code/colabfold-cuda-nucleo-20261223"
study="$root/parity/condition-976bfe4-20261224"
py="$root/parity/casp1/casp-scorer/.venv/bin/python"
out=$(mktemp -d "$study/audit-recheck.XXXXXXXX")
"$py" -IB "$study/release02/nucleo-parity/casp17/conditioning/audit_conditioning.py" \
  --records "$study/inputs/casp17" --runs "$study/audit02/study" --out "$out/measurements.json"
cmp "$out/measurements.json" "$study/audit02/measurements.json"
```

The [compact report](../../measurements/casp17-conditioning.json)
has SHA-256 `479d0293a913d270033570ee151148635e3d8c267fedd72361a92b5b0572e7a4`.

The integrated builds are `mainctl` and `mainpar`. Their
[combined report](../../measurements/casp17-conditioning-main.json)
has SHA-256 `c1669acaae00d23b7a15f9def796d5187982e9183ae7a860e8412601d1f817d0`.
The integrated runs and their checked receipts live under `integrated01`.
Their elapsed times include scoring. Dell's GPU guard recorded at least
3,194 MiB free during all three integrated live runs. Both branches used
the same release weights and original captures.

The following two checks exercise the batch interface on short synthetic
jobs, then the two historical Distilled-2 raw comparisons. The first
command uses the existing guard in the Dell's `cli01` directory.
For a dedicated machine the equivalent interface test is
`python3 -BIS "$work/main-parity/af3/test_nucleo_jobs.py" "$work/expanded" "$work/interface-tests"`.
Use a fresh directory on every run.

```bash
root="$HOME/code/colabfold-cuda-nucleo-20261223"
study="$root/parity/condition-976bfe4-20261224"
base="$HOME/code/nucleo-native-validation-20261220"
guard="$HOME/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216"
cd "$study/cli01"
job=$(mktemp -d "$study/cli01/recheck.XXXXXXXX")
export CUDA_HOME=/usr/local/cuda-12.9 CUDA_VISIBLE_DEVICES=0
unset PYTHONPATH PYTHONHOME LD_PRELOAD
pause=()
for d in "$guard" "$base" "$base/impl135" "$root" "$root/parity" "$root/parity/casp1" "$root/parity/fleet2454" "$study"; do
  test ! -e "$d/PAUSED"
  pause+=("$d/PAUSED")
done
/usr/bin/python3 -BIS guard_cli.py "$guard/dell_xps/gpu_cycle.lock" "${pause[@]}" -- \
  "$study/mainpar/af3/test_nucleo_jobs.py" "$study/expanded" "$job/tests"
bash "$study/release02/nucleo-parity/casp17/fleet/dell.sh" --binary "$study/mainpar/cf-af3"
```

The integrated interface test passed. The raw fleet reports in
`parity/fleet2454/runs/20261224T090821Z-mOkKYvab` recorded 8/8 matching
ranks for R2454 and 10/10 for R2452, both with minimum TM 1.00000.
Their maximum C1′ RMSDs were 0.000507 and 0.000511 Å, respectively.
The earlier branch check gave the same results in
`parity/fleet2454/runs/20261224T083702Z-8YiX6G5d`. These regressions
cover raw predictions only.
