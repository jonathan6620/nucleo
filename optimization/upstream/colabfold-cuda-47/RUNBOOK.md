# Reproduce the native CUDA checks

These commands start in the Nucleo checkout. Use a fresh working directory on
Linux. The source assembly also works on macOS. The Dell run on 2026-12-23 used
Git 2.54, GCC 14.3, CUDA 12.9.86, cuBLAS 120902, driver 595.112.07, Python 3.14.4,
NumPy 2.3.5 and zstd 1.5.7. The native tests target the 20-SM GeForce RTX 4050
Laptop GPU with 6,141 MiB. The Python harness uses Linux pidfds, NVML and the
laptop's AC power status. It leaves output on the test machine.

## Assemble the two native trees

The four public fixtures match Nucleo `d1cb15542b29`. The CUDA and C++
objects are pinned in [assemble.sh](assemble.sh). Both PRs were rebased
after the first measurements. Fetch the exact commits below so a later
change to either PR leaves the comparison reproducible. The assembly
script only reads from the input clones.

```bash
set -euo pipefail
repo=$PWD
pkg=$repo/optimization/upstream/colabfold-cuda-47
work=$(mktemp -d)
run=$work/native
git clone --no-checkout https://github.com/sokrypton/colabfold-cuda.git "$work/cuda"
git -C "$work/cuda" fetch --no-recurse-submodules origin e854b25c9a31cac23ea9fe21a65f0e9698b2b96e:refs/remotes/origin/pr47-tested
git clone --no-checkout https://github.com/sokrypton/colabfold-cpp.git "$work/cpp"
git -C "$work/cpp" fetch origin 228bd85fe01a8f751d4ce1b9e4410210f4f0d898:refs/remotes/origin/pr24-tested
curl --fail --location --output "$work/convert_nucleo_blob.py" \
  https://raw.githubusercontent.com/ramithuh/colabfold-js/3592e6a3b31991e9430c6649957161e797c5312d/tools/convert_nucleo_blob.py
bash "$pkg/assemble.sh" "$work/cuda" "$work/cpp" "$work/convert_nucleo_blob.py" "$run"
python3 -I "$pkg/public_jobs.py" "$repo" "$run/inputs" --prefixes
cp "$pkg"/*.py "$pkg"/*.sh "$run/tools/"
```

The assembly checks the one expected CUDA submodule conflict and uses the same
[reviewed C++ code](../colabfold-cpp-24/README.md) for both builds. It validates
the full patch series and the smaller 02 + 04 combination against all three
CUDA trees. The resulting `base/` and `candidate/` are the source subsets
needed for the local AF3 build. The separate C++ export replaces the gitlink
for compilation. The pinned source manifests have SHA-256 values

```text
ff8521e67980ef48307dba0f162594c9b8a9d936ee22c06f66c8add945bcaed8  manifest.sha256
100d4e7aff530741a6eaba60e5befcce9cb0492764b10d6d869cb2dabaff694d  candidate.sha256
```

### Reproduce the native branch

After the assembly above, use these commands to build the exact
[four commits](https://github.com/jonathan6620/colabfold-cuda/tree/nucleo1-dell-optimizations)
on the rebased PR. Both sides keep the author's updated C++ commit.
The script verifies the submodule pin, patched tree and both source
manifests. Continue with the weight conversion and build steps below.
Use a fresh directory for each version.

```bash
git -C "$work/cuda" fetch --no-recurse-submodules origin c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e:refs/remotes/origin/pr47-rebased
git -C "$work/cpp" fetch origin 4f98b39fff119ecf6d929cee69d6d3b665650a39:refs/remotes/origin/pr24-rebased
run=$work/rebased
bash "$pkg/assemble.sh" "$work/cuda" "$work/cpp" "$work/convert_nucleo_blob.py" "$run" rebased
python3 -I "$pkg/public_jobs.py" "$repo" "$run/inputs" --prefixes
cp "$pkg"/*.py "$pkg"/*.sh "$run/tools/"
```

For a full checkout of this branch, run `git submodule update --init -- cpp`.
The upstream `dev/check_cpp.sh` also requires the pin to equal C++ main.
Until PR 24 lands, this separate check flags PR 47's own dependency.

To verify the branch itself against the independent patch assembly,
fetch the published commit and compare Git trees, including the C++ pin.

```bash
git -C "$work/cuda" fetch --no-recurse-submodules https://github.com/jonathan6620/colabfold-cuda.git a7f89bba789f2253fe94c6c62d4ea469a11970a7
test "$(git -C "$work/cuda" rev-parse 'FETCH_HEAD^{tree}')" = "$(git -C "$run/objects" write-tree)"
test "$(git -C "$work/cuda" rev-parse FETCH_HEAD:cpp)" = 4f98b39fff119ecf6d929cee69d6d3b665650a39
```

### Review the staged patch series in a complete checkout

This optional step uses the CUDA clone prepared above. It creates a new
detached worktree, leaves the C++ gitlink at its original revision and
verifies the CUDA tree including all three tests. For an attention-only
review, use patches 02 and 04 in order in a separate worktree and omit the
full-series tree assertion.

```bash
git -C "$work/cuda" worktree add --detach "$work/review" e854b25c9a31cac23ea9fe21a65f0e9698b2b96e
for patch in "$pkg"/0[1-4]-*.patch; do git -C "$work/review" apply --index "$patch"; done
git -C "$work/review" diff --cached --check
git -C "$work/review" diff --cached --stat
test "$(git -C "$work/review" write-tree)" = 63173d22a466e6a1381ca59d9c65c12521a5f76f
```

### Test the author's original PR in isolation

For this comparison run the additional commands below. Both sides keep the
PR's original `cpp` pin `228bd85`. The local C++ changes are absent from both.
Use `run=$author` with the build and control commands further down. Keep
`run=$work/native` for the timed comparison. The two builds can share the
one already converted checkpoint directory with a symlink.

```bash
author=$work/author
bash "$pkg/assemble.sh" "$work/cuda" "$work/cpp" "$work/convert_nucleo_blob.py" "$author" pr
cp -R "$run/inputs" "$author/inputs"
cp "$pkg"/*.py "$pkg"/*.sh "$author/tools/"
mkdir "$author/weights"
ln -s "$run/weights/converted" "$author/weights/converted"
```

## Convert the release once

Use the released `nucleo_post_casp.pt` as described in the
[installation instructions](../../../docs/install.md). The converter rejects
other checkpoint and mapping digests before deserialization or execution.
Its restricted reader accepts the three globals and contiguous CPU float
storages used by this one archive. It uses the pinned converter's tensor
mapping and embedded checkpoint configuration. Leave the reader pinned.

```bash
ckpt=$repo/release_data/checkpoints/nucleo_post_casp.pt
export UV_PROJECT_ENVIRONMENT="$work/converter-env"
(cd "$pkg" && uv run --frozen python -B -m unittest -v)
uv run --project "$pkg" --frozen python -I "$pkg/prepare_weights.py" \
  "$ckpt" "$run/tools/convert_nucleo_blob.py" "$run/weights/converted"
```

The conversion checks the raw reference digest, runs `zstd -3 -T2`, tests the
compressed stream and writes `nucleo1.bin.zst` and `conversion.json` in a new
directory. The original Dell run used `/usr/bin/python3 -I` with the same NumPy
version and no Torch installation. The first fold extracts numbered shards under
`nucleo1.bin.zst.raw/`. Later processes reuse them. The measurements below use
that warm disk cache.

### Independent reference used once for the conversion check

The following optional check is the only step in this runbook that uses PyTorch.
The reference interpreter on the Dell had Torch 2.8.0+cu128. Set `REF_PY` to
that interpreter in an existing environment and run this after the first fold.
Compare the decompressed bytes and the complete set of shards.

```bash
cd "$run"
mkdir weights/reference
CUDA_VISIBLE_DEVICES="" TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=1 \
  "$REF_PY" -I -B tools/convert_nucleo_blob.py --checkpoint "$ckpt" \
  --out weights/reference/nucleo1.bin --shapes-out weights/reference/account.json
zstd -dc weights/converted/nucleo1.bin.zst | cmp - weights/reference/nucleo1.bin
cat weights/converted/nucleo1.bin.zst.raw/[0-9]* | cmp - weights/reference/nucleo1.bin
sha256sum weights/reference/nucleo1.bin
python3 -I - <<'PY'
import json, pathlib
reference, actual = (json.loads(pathlib.Path("weights", p).read_bytes())
                     for p in ("reference/account.json", "converted/conversion.json"))
if not all(actual[k] == v for k, v in reference.items()):
    raise SystemExit("Tensor accounting changed")
print(len(reference), "matching accounting fields")
PY
```

## Build and check on the Dell

Use a CUDA-compatible compiler and its corresponding `gcc` on `PATH`. The Dell
used the study's existing GCC 14 wrappers. The build reuses the same host and
FP8 pair objects in both executables. Its link check rejects missing libraries,
Python, Torch and site-packages. On the original machine `STUDY` and
`VALIDATION` are the active study and validation directories. Keep the existing
shared lock and pause paths when running there.

```bash
cd "$run"
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export CXX=$(command -v g++)
: "${STUDY:?set to the active study directory}"
: "${VALIDATION:?set to the active validation directory}"
export STUDY VALIDATION
test -d "$STUDY/dell_xps"
test -d "$VALIDATION"
for p in "$STUDY" "$VALIDATION" "$VALIDATION/impl135" "$PWD"; do test ! -e "$p/PAUSED"; done
bash tools/build_dell.sh
/usr/bin/python3 -I tools/check_kernels.py patched kernels
for tool in memcheck racecheck synccheck; do
  /usr/bin/python3 -I tools/check_kernels.py patched kernels --tool "$tool"
done
```

The standalone tests need no weights. The two sanitizer selections target
the split kernel at 130 tokens and the five-row grid at 129, including
the old and new launches. Test counts refer to the complete comparison
loops. Sanitizer timings are excluded from all performance claims.
The initial sanitizer attempt stopped at process exit. NVML still listed
the child in two checks after its Linux executable link disappeared. The
guard now records this only for the same child PID after verifying its
process group and executable. A new PID or a different program still
terminates the run. The six fresh checks passed.

The separate compilation check below targets T4 and A100. It uses the same
host object and toolkit as the Dell build. It requires no T4 or A100 to run.

```bash
cd "$run"
mkdir compat
flags=(-ccbin "$CXX" --generate-code arch=compute_75,code=sm_75 --generate-code arch=compute_80,code=sm_80)
for src in af3 fp8pair; do
  (cd candidate/af3 && nice -n 16 nvcc "${flags[@]}" -std=c++17 -O1 --split-compile 2 --threads 2 \
    --default-stream per-thread --use_fast_math -c "src/$src.cu" -o "$run/compat/$src.o")
done
nvcc "${flags[@]}" compat/af3.o compat/fp8pair.o baseline/standalone.o -lcublas -lcublasLt -ldl -o compat/cf-af3
cuobjdump -lelf compat/cf-af3
```

## Compare outputs and time the native commands

Each invocation requires an unused result prefix. The first script includes
267 tokens, which came within 242 MiB of the 1 GiB stop threshold on this
laptop. The guard requires AC power, no other compute process and at least
3 GiB free before launch. It checks the pause markers, compute PIDs, memory
and time limit approximately every 50 ms. It samples process maps during the
run. The original test directory called the patched binary `grid01`. A fresh
build calls it `patched`.

### Optional comparison of the original study's two builds

The original study also rebuilt both executables under `replay/`. Skip this
step for a new run. To compare two such builds, first save the raw hashes.
Verify that masking only the
compiler's generated source filenames in memory accounts for any difference.
This command reads the original Dell folder layout.

```bash
cd "$run"
sha256sum baseline/cf-af3 grid01/cf-af3 replay/{baseline,patched}/cf-af3
python3 -I - <<'PY'
from pathlib import Path
import hashlib, re
for first, second in (("baseline", "replay/baseline"), ("grid01", "replay/patched")):
    raw = [Path(folder, "cf-af3").read_bytes() for folder in (first, second)]
    pattern = rb"tmpxft_[0-9a-f]{8}(?=_00000000-6_(?:af3|fp8pair)\.cudafe1\.cpp\0)"
    masked = [re.sub(pattern, b"tmpxft_00000000", content) for content in raw]
    if masked[0] != masked[1]:
        raise SystemExit("Unexpected executable differences")
    print(first, sum(a != b for a, b in zip(*raw, strict=True)), hashlib.sha256(masked[0]).hexdigest())
PY
```

### New control and timing runs

```bash
cd "$run"
set -C
bash tools/check_controls.sh baseline patched controls
for s in 1 5; do
  bash tools/check_prefixes.sh baseline patched native-span02 "$s"
done
/usr/bin/python3 -I tools/prefix_report.py . baseline patched native-span02 > results/native-span02.json
for s in 1 5; do
  bash tools/check_pairs.sh baseline patched "native-checked-x$s" "$s" 12
done
for s in 1 5; do
  bash tools/check_pairs.sh baseline patched "short-check-x$s" "$s" 6 short
done
for s in 1 5; do
  /usr/bin/python3 -I tools/check_resident.py patched "resident-check-x$s" "$s" --run \
    > "results/resident-check-x$s.json"
done
```

The controls compare 59, 129, 165 and 267 tokens at one and five samples,
saved intermediate files for 129 × 1 and 59 × 5, FP32, a 25-step schedule,
two samples, seed 17 with five samples and 32 steps, and a 59 → 165 → 59
sequence in one process. The patched `--stages` runs at 59 × 1, 59 × 5 and
165 × 1 are compared with the ordinary baseline. The prefix test uses lengths
16 through 193 of the public 9KGG fixture in one-pass, eight-step mode.
All timed comparisons use ten trunk passes and 200 steps. No live search,
external alignment or custom conditioning is used.

### Additional checks against the exact PR pin

After building in the optional `$author` directory, run the same controls
and compare the PR's ordinary output with the original profiled run. The
deliberate negative control is checked separately from the required matches.

```bash
cd "$author"
bash tools/check_controls.sh baseline patched controls-v1
/usr/bin/python3 -I tools/bench.py --lock "$STUDY/dell_xps/gpu_cycle.lock" \
  --pause "$STUDY/PAUSED" --pause "$VALIDATION/PAUSED" --pause "$VALIDATION/impl135/PAUSED" \
  original-stages-v1 baseline 9CFN --flag=--stages
if diff -qr results/controls-v1-stages-baseline/00-9CFN results/original-stages-v1/00-9CFN; then
  echo "The original profiling discrepancy did not reproduce"
else
  test "$?" = 1
fi
for s in 1 5; do
  bash tools/check_prefixes.sh baseline patched pr-span01 "$s"
done
/usr/bin/python3 -I tools/prefix_report.py . baseline patched pr-span01 > results/pr-span01.json
for s in 1 5; do
  bash tools/check_pairs.sh baseline patched "pr-checked-x$s" "$s" 6
done
```

### Audit saved runs

Each `results/<tag>/` contains the native log, command and hashes in
`receipt.json`, plus local output directories. Re-audit without running
the GPU by repeating the prefix report command or using

```bash
cd "$run"
for s in 1 5; do
  /usr/bin/python3 -I tools/paired_report.py . "native-checked-x$s" 12 baseline patched \
    | cmp - "results/native-checked-x$s.json"
  /usr/bin/python3 -I tools/paired_report.py . "short-check-x$s" 6 baseline patched \
    | cmp - "results/short-check-x$s.json"
  /usr/bin/python3 -I tools/check_resident.py patched "resident-check-x$s" "$s" \
    | cmp - "results/resident-check-x$s.json"
done
```

From the Nucleo checkout, the stored summary checks run on CPU alone. They
recreate public input files in a temporary directory and recompute every
paired median and win count from the saved times.

```bash
cd "$pkg"
uv run --frozen python -B verify_measurements.py
```

## Existing native interface for three jobs

For the regular Dell tests, use the guarded commands above. This shows the
equivalent native invocation on an available compatible GPU. Each line names
one output and one job. The executable keeps its weights resident and the host
prepares subsequent jobs concurrently. The paths below use a new output
directory and the inputs prepared above.

```bash
cd "$run"
mkdir single-batch
printf '%s\n' 'single-batch/9CFN.pdb --job=inputs/9CFN.json' \
  'single-batch/9NAM.pdb --job=inputs/9NAM.json' \
  'single-batch/9E75.pdb --job=inputs/9E75.json' > single-batch/jobs.txt
patched/cf-af3 --model=nucleo1 --weights="$PWD/weights/converted" --defaults \
  --seed=404 --recycles=9 --steps=200 --samples=5 --batch=single-batch/jobs.txt
```
