# Additional CASP17 validation on 23 December 2026

## Inputs and results

The Nucleo source, ten public records and scoring code are pinned to
[v1.0.4](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e).
The scorer and the ten record directories in this checkout were compared
directly with that Git revision. The [model download and verification](../RUNBOOK.md#build-and-convert)
use the public post-CASP checkpoint. All measurements use the repository
scorer and USalign 20241108, reference-normalised TM and aligned C1′ RMSD.
The references for the historical comparison are predictions from the
campaign. There is no experimental structure in that comparison.

Run the [quick and extended commands](README.md#additional-public-cases)
to use the existing Dell setup. The rest of this log covers reproduction
from a Nucleo checkout. Keep all output directories local and use a fresh
path for each run. Set `NUCLEO_USALIGN` to the checked executable and
start at the checkout root.

```bash
set -euo pipefail
repo=$PWD
kit=$repo/optimization/upstream/nucleo-parity
check=$kit/casp17
uv sync --frozen --project "$check" --python 3.12
py="$check/.venv/bin/python"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -BIS "$check/test_panel.py"
python3 -BIS "$kit/validation/test_measurements.py"
for panel in quick r2429 ribozymes holo; do
  "$py" -IB "$check/selftest.py" --repo "$repo" --panel "$panel"
done
```

The self-check covers 29 archived sets of five structures across four panels.
The holo check uses the TS entries, preserving the published ligands in
the input JSONs. LG entries and ligand coordinates contribute no scores.
An unsupported native holo request exits with status 2 before launching
a process. The original two-target `check.sh` remains available on the Dell.

## Capture the extra release outputs once

Use the [validation shell and capture_release function](../VALIDATION.md#capture-the-original-runner)
with the original runtime, verified model and [v1.0.4 source tree](../VALIDATION.md#two-target-casp17-cache).
The source tree is separate from the working Nucleo checkout. The function
uses the Dell lock and checks available memory. A failed capture is excluded
from all comparisons. For new checkout locations, define `repo`, `kit`,
`work`, `base`, `lock` and `pause` as described there.

```bash
cd "$work"
inputs="$work/extra-public"
mkdir "$inputs"
for target in R2429 R2350 R2351 R2352 R2353; do
  mkdir "$inputs/$target"
  cp "$repo/casp17/$target/inputs/bare_input.json" "$inputs/$target/input.json"
done
source_root="$work/casp1/pristine" capture_release oracle2429a 101 R2429 5 fp32 \
  --inputs "$inputs" --source-v104 "$work/casp1/pristine"
source_root="$work/casp1/pristine" release_timeout=2400 \
  capture_release oracleRibo5 101 R2350,R2351,R2352,R2353 5 fp32 \
  --allocator-mib 4432 --chunk-size 64 --inputs "$inputs" --source-v104 "$work/casp1/pristine"
```

The release uses its embedded checkpoint config, seed 101, five samples
together, ten trunk passes, FP32 and 200 diffusion steps. The optional
`--chunk-size` sets the release's `infer_setting.chunk_size`, which changes
how many rows are processed together. The helper also checks that
`infer_setting.sample_diffusion_chunk_size` remains five. The allocator
limit applies only to the one-time reference job. Both captures use
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

| Attempt | Rows per chunk | Allocator limit | Observation |
|---|---:|---:|---|
| `oracleRibo1` | 256 | Default | Free GPU memory fell to 794 MiB on R2350, below the 1 GiB floor. |
| `oracleRibo2` | 256 | 4,096 MiB | R2350 could not allocate a 592 MiB softmax buffer. |
| `oracleRibo3` | 256 | 4,352 MiB | The later 592 MiB allocation still failed. |
| `oracleRibo4` | 128 | 4,352 MiB | R2350 completed. A 296 MiB allocation failed on R2351. The incomplete batch was discarded. |
| `oracleRibo5` | 64 | 4,432 MiB | All 20 reference draws passed verification. The lowest observed free memory was 1,262 MiB. |

### Check the smaller reference settings

R2429 fits in memory with the defaults. Capture a second reference using
the smaller settings to measure how much the combined change affects the
five draws. The comparator verifies both caches, recovers the draw order
from the two pre-ranking traces and applies the same FP32 tolerances as
the native check. Only the reference capture uses the original Torch
environment. Run the comparison in the scoring environment.

```bash
cd "$work"
source_root="$work/casp1/pristine" release_timeout=2400 \
  capture_release oracle2429rows64 101 R2429 5 fp32 \
  --allocator-mib 4432 --chunk-size 64 --inputs "$inputs" --source-v104 "$work/casp1/pristine"
"$py" -IB "$kit/validation/compare_chunks.py" --repo "$repo" \
  --default "$work/diagnostics/oracle2429a/101" \
  --reduced "$work/diagnostics/oracle2429rows64/101" \
  --out "$work/casp17-r2429-chunks.json"
```

The [five comparisons](../measurements/casp17-r2429-chunks.json) measure
sensitivity to both settings on one target. The default configuration
exceeded the memory guard on R2350. As a negative control we supplied
`oracle2429a/101` for both paths. The check rejected the second cache
and produced no output.

## Compare and replay

Start in a fresh output directory with the isolated scorer defined above.
Use the [integrated native build](../RUNBOOK.md#apply-the-tested-upstream-updates)
as `binary` for R2429. The Dell launcher supplies its own AC, pause, library and
GPU checks. In the following commands set `guard` to the equivalent
arguments on the Dell. For a separate machine without the Dell guard,
`guard=()` runs the evaluation but the compact Dell audit requires a
guarded run.

```bash
cd "$work"
binary="$work/mainA/cf-af3"
guard=(--lock "$lock" --pause "$pause")
mkdir extra-results
cd extra-results
compare_panel() (
  set -euo pipefail
  panel=$1
  oracle=$2
  dest=$3
  expected=${4:-0}
  reference=${5:-$dest-original}
  root="$work/diagnostics/$oracle"
  export NUCLEO_USALIGN
  run_checked() {
    local status=0
    "$py" -IB "$check/evaluate.py" --repo "$repo" --panel "$panel" \
      --oracle "$root/101" "$@" || status=$?
    test "$status" -eq "$expected"
  }
  run_checked --binary "$binary" --weights "$work/weights" \
    --out "$dest" "${guard[@]}"
  run_checked --replay "$dest/native" --out "$dest-replay"
  if [ "$#" -lt 5 ]; then
    "$py" -IB "$check/evaluate.py" --repo "$repo" --panel "$panel" \
      --predictions "$root/output" --out "$reference"
  fi
  "$py" -BIS "$check/compact.py" --report "$dest/report.json" \
    --replay "$dest-replay/report.json" --original "$reference/report.json" \
    --oracle "$root/101" --out "$dest.json"
)
compare_panel r2429 oracle2429a casp17-r2429
```

### Native memory trials

The GPU guard stopped these attempts. The partial outputs are excluded
from the panel results. All attempts used the same five-sample batch,
ten trunk passes and 200 steps. The minimum allowed free memory stayed
at 1,024 MiB.

| Run | Change | Observation |
|---|---|---|
| `cudaRiboMain1` | Integrated native build | Stopped on R2350 with 992 MiB free. |
| `cudaRiboTrim1` | PR with parity patch, early release of scratch buffers and unused pool memory | Three cases finished. Stopped on R2353 with 958 MiB free. |
| `cudaRiboStep1` | PR with parity patch and per-step conditioning alone | Stopped on R2350 with 992 MiB free. |
| `trimMem53a` | Repeat R2353 alone with early release and `--mem` | Stopped at 1,022 MiB free after the program selected the 0.484 GB schedule cache. |

For the next test we combined early release with per-step conditioning
on top of the PR with just the parity patch. The
[small-memory build instructions](../contribution/README.md#fit-the-longer-fp32-cases-on-the-laptop)
produce the executable used below. The build manifest for 315 files
has SHA-256 `5484ffa58f4bd0ed73cd578b84efb37a3e1216f4340b46ef8c8a35d3a7b36516`.
A separate run of R2353 with `--mem` kept 1,726 MiB free at its lowest
point. The five draws matched all five ranks with minimum TM 1.00000
and maximum C1′ RMSD 0.000604 Å.

To repeat the one-case memory measurement in the scoring environment,
set `small` to the absolute path of that executable. The following
commands run from the same Dell study with the existing guard and
the public inputs above. Use a new output directory.

```bash
cd "$work/extra-results"
export CUDA_HOME=/usr/local/cuda-12.9
"$py" -IB - "$check" "$repo" "$small" "$work/weights" "$lock" "$pause" <<'PY'
import fcntl, json, os, sys
from pathlib import Path
check, repo, exe, weights, lock, pause = map(Path, sys.argv[1:])
sys.path[:0] = [str(check), str(check.parent), str(check.parents[1] / "colabfold-cuda-47")]
import bench, predict
from panel import load_panel
dest = Path("combinedMem53a").resolve()
jobs, _ = load_panel(repo, ("R2353",))
predict.prepare(dest, predict.jobs(json.dumps(jobs).encode(), [101]))
cmd = ["/usr/bin/stdbuf", "-oL", str(exe), "--model=nucleo1", f"--weights={weights}",
       "--defaults", "--f32", "--recycles=9", "--steps=200", "--samples=5",
       "--batch=batch.txt", "--mem"]
with lock.open("a") as f:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard = bench.Guard([pause])
    os.chdir(dest)
    try:
        print(bench.run(cmd, dest, guard, 350))
    finally:
        print(guard.report())
        guard.nv.nvmlShutdown()
PY
```

To run all four cases, use the function above. It requires status 1
from the original check and its replay because of the
[R2351 formatting discrepancy](#check-coordinate-formatting-on-cpu).
The exporter requires both reports and verifies each draw. Missing
data, a process failure or a replay mismatch will fail the export.

```bash
cd "$work/extra-results"
binary="$small"
compare_panel ribozymes oracleRibo5 casp17-ribozymes 1
```

R2353 was the last job in the native batch and the only job in the
memory trial. The selected model, five samples, ranking table and their
confidence files were byte-identical across the two runs, 19 files in
total. Compare both sets in the same working directory.

```bash
cd "$work/extra-results"
python3 -BIS - combinedMem53a casp17-ribozymes/native <<'PY'
from pathlib import Path
from hashlib import sha256
import sys
def inventory(root):
    folder = Path(root) / "_native/R2353/101"
    return {f.name: sha256(f.read_bytes()).hexdigest()
            for f in sorted(folder.glob("fold*")) if f.is_file()}
standalone, batch = map(inventory, sys.argv[1:])
assert len(standalone) == 19 and standalone == batch
PY
```

### Compare the two short cases directly on the PR

For the patched PR itself, build `35b3a59` at C++ pin `9b1a7b0` using
[the parity patch](../contribution/README.md#apply-changes-to-the-rebased-nucleo-pr).
The unmodified build used 304 files and the patched build used 315.
Both input manifests matched fresh Git archives after applying the
indicated changes. The builds use the same converted weights. To check
either source tree, set `tree` to its directory before building or
running tests. Set `variant` to `stock` or `accuracy` respectively.

```bash
(
  cd "$tree"
  { find ./af3 ./cpp ./plm ./ef2/src -type f ! -name .git
    echo ./build.sh
  } | LC_ALL=C sort | xargs sha256sum
) > "$work/pr47-$variant.sha256"
sha256sum "$work/pr47-$variant.sha256"
```

| Build | SHA-256 of build input manifest |
|---|---|
| Unmodified PR | `e49c9525ea9439dfbfac6fdf3b529ebb2c4871ca3ca8eb040f28ad5f620bbcce` |
| PR and parity patch | `f12b6d84b8bed1a6b64d3b0472806ba12d27b9754c87f484a80d9c5edfc91422` |

Set `patched` to that executable and `stock` to the build from the same
source without either patch. The original-release comparison writes the
negative control's report before exiting with status 1. Require the same
failure on replay. Use the previously verified weights for both builds.

```bash
cd "$work/extra-results"
binary="$patched"
compare_panel quick oracleV104 casp17-pr47-parity
binary="$stock"
compare_panel quick oracleV104 casp17-pr47-stock 1 casp17-pr47-parity-original
binary="$small"
compare_panel quick oracleV104 casp17-pr47-small 0 casp17-pr47-parity-original
compare_panel r2429 oracle2429a casp17-r2429-small 0 casp17-r2429-original
```

The small-memory runs on `quick`, `r2429` and `ribozymes` share the
executable digest `a103580449627289713eb7d1641987eb4c6ac5419389bef12b4340aec1437f91`.
The R2429 run used the default reference settings. The four longer
cases used the 64-row reference described above.

## Check coordinate formatting on CPU

This [public example](../measurements/casp17-decimal-example.json) only
needs the scorer and a Nucleo checkout. Run it from a fresh directory
with the variables from [the setup](#inputs-and-results).

```bash
"$py" -IB "$check/decimal_control.py" --repo "$repo" --example \
  --out casp17-decimal-example.json
```

The example reads the first R2351 server submission. It uses the
benchmark writer to create a temporary mmCIF, then rewrites one C1′
x-coordinate in exponent notation in a second copy. It verifies exact
decimal equality and reloads every atom with Gemmi. The two copies have
identical coordinates. USalign 20241108 through
`benchmark.scoring.tools.usalign_onregister` gave TM 1.00000 on both
self-comparisons, 0.99790 between the copies in either direction and
1.00000 after expansion back to decimal. The experiment writes no
changes to the submission, benchmark code or runner.

For an actual native run, replace `--example` with the two directories
below. This replays the original comparison, checks the saved rank and
file digests, and scores separate temporary copies in the same two modes.
It expands exponent notation in the three mmCIF coordinate columns only.
The check fails if any numerical coordinate or unrelated token changes.
The primary score and its exit status are retained. The extra result
is a diagnostic for implementation comparisons only.

```bash
"$py" -IB "$check/decimal_control.py" --repo "$repo" \
  --run "$work/extra-results/casp17-ribozymes" \
  --oracle "$work/diagnostics/oracleRibo5/101" \
  --out casp17-ribozymes-decimal.json
```

The R2429 control replayed all five original comparisons with no
exponent-form coordinates and no score change.

## Archive-only control

From the same output directory, compare the server sets against every
submitted group. To check file handling independently, convert copies of
those same submissions to the ranked Nucleo mmCIF layout in a new folder.
This step neither samples structures nor changes the submitted files.

```bash
"$py" -IB "$check/evaluate.py" --repo "$repo" --panel holo --submitted server \
  --require-submission server --out holo-archive
"$py" -IB - "$repo" <<'PY'
from pathlib import Path
import sys
import gemmi
for name in ("R2365", "R2387", "R2390"):
    dest = Path("holo-cif") / name / "seed_101/predictions"
    dest.mkdir(parents=True)
    for i in range(5):
        src = Path(sys.argv[1]) / "casp17" / name / "server/submission" / f"{name}TS859_{i+1}"
        mol = gemmi.read_structure(str(src), format=gemmi.CoorFormat.Pdb)
        mol.setup_entities()
        mol.make_mmcif_document().write_file(str(dest / f"{name}_seed_101_sample_{i}.cif"))
PY
"$py" -IB "$check/evaluate.py" --repo "$repo" --panel holo --predictions holo-cif \
  --require-submission server --out holo-existing
"$py" -BIS "$check/compact.py" --report holo-archive/report.json \
  --replay holo-existing/report.json --out casp17-holo.json
```

The [compact control](../measurements/casp17-holo.json) sets `seed` to
`null` because the numbered directory is a file-layout convention here.
The comparison matched all 225 entries. The files with ligands remain
outside the native sampling and original-release agreement counts.
