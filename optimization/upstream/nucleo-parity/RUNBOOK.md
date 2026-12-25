# Local reproduction

The working directory for the first block is the Nucleo checkout. Use a fresh
scratch directory and an NVIDIA host with the CUDA toolkit, a compatible C++17
compiler, cuBLAS, libzstd, `zstd`, `patch`, Git, and Python 3.11 or newer. The
Python helpers use only the standard library. The binary runs without Python.
The Dell used CUDA 12.9.86, GCC 14.3.0 and an RTX 4050 Laptop (sm_89).

## Build and convert

These commands use the pinned CUDA fork and its existing C++ submodule. If
both are already available, pass the CUDA checkout as the first argument to
`assemble.sh`, with an optional separate C++ checkout as the third. Assembly
reads Git objects and refuses to reuse the output directory.

The [publisher's checkpoint](https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/blob/eba79155dbc6ba2e9923ac7112e42dfaeeaf1d2b/nucleo_post_casp.pt)
is the public [Apache 2.0 release](https://huggingface.co/RNA-Structure-AI-HHMI/nucleo).
If the checkpoint is missing locally, the commands below download only this
file (1.60 GB) to the fresh scratch directory. The checksum comes from
[the release manifest](../../../release_data/checkpoints/SHA256SUMS).

```bash
set -euo pipefail
repo=$PWD
kit=$repo/optimization/upstream/nucleo-parity
work=$(mktemp -d)
checkpoint="$repo/release_data/checkpoints/nucleo_post_casp.pt"
if [ ! -s "$checkpoint" ]; then
  checkpoint="$work/nucleo_post_casp.pt"
  revision=eba79155dbc6ba2e9923ac7112e42dfaeeaf1d2b
  curl --fail --location --output "$checkpoint" \
    "https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/resolve/$revision/nucleo_post_casp.pt"
fi
expected=$(awk '$2 == "nucleo_post_casp.pt" {print $1}' "$repo/release_data/checkpoints/SHA256SUMS")
printf '%s  %s\n' "$expected" "$checkpoint" | sha256sum --check
git clone --branch nucleo1-dell-optimizations --recursive \
  https://github.com/jonathan6620/colabfold-cuda "$work/cuda"
bash "$kit/assemble.sh" "$work/cuda" "$work/native"
cd "$work/native"
bash build.sh af3
bash build.sh af3
ldd ./cf-af3
python3 -BIS af3/prepare_nucleo.py "$checkpoint" "$work/weights"
```

The second build checks the incremental build stamp. The manifest in
`af3/nucleo_layout.json` specifies strided copies and interleaving. Conversion
verifies the source archive and the layout before any data copies, then verifies
the entire uncompressed model before compression. It never unpickles the
checkpoint. The native loader caches raw segments next to the compressed blob
on first use, so the weights directory must be writable for that step.
Keep a few GB free for conversion and cache files.

| File | SHA-256 |
|---|---|
| Released `nucleo_post_casp.pt` | `88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51` |
| Layout | `49f2e225135c30355885ace8cd705bb41d0fc19d9c6b134b703b57394a1d9f60` |
| Uncompressed `nucleo1.bin` | `3e71169b93b6e6ee83ccc17e898c1897abfe37928a2f0c118c3af537ac69e0e1` |
| Dell `nucleo1.bin.zst` | `5c5f4f3db2f2c30a38619b85c3bb968a4b6396d05ea805e3bc4e04ad4740c3e7` |

The uncompressed hash is authoritative. Compression can vary with the version
of zstd.

## Run the release-style input

The example uses the public 9CFN fixture, one seed and five samples. The
optional adapter accepts a list of targets with `name` and one or two
explicit `rnaSequence` entries. Each entry contains only `sequence` and
`count` equal to one. Two entries preserve the original chain order. It checks
the seed reported by the running binary and reorders draws by the full
confidence score. The directory must be new.

```bash
cd "$work/native"
python3 -BIS "$kit/predict.py" --binary ./cf-af3 --weights "$work/weights" \
  --input_json_path "$repo/agentic/benchmark/inputs_public/9CFN/input.json" \
  --dump_dir "$work/example" --seeds 404 --samples 5
```

Read `$work/example/9CFN/seed_404/predictions/` for ranked mmCIF files and
summary JSON. Rank zero is the top prediction. `manifest.json` records the
binary, input digests, command and draw-to-rank mapping. The native files under
`_native/` retain draw order, the confidence arrays and every unrounded score.
The native output schema covers the common confidence fields. No relaxation,
MSA search, external scoring, or communication with a service is performed.

## Run the binary directly

Supply an AlphaFold 3 JSON job with one canonical RNA, `unpairedMsa` set to
the empty string and a single `modelSeeds` value. The fixtures command writes
the study inputs, experimental references and a checksum manifest in a new
`study` folder. It only reads public files from this repository.

```bash
cd "$work"
python3 -BIS "$kit/validation/fixtures.py" "$repo"
cmp study/fixtures.sha256 "$kit/validation/fixtures.sha256"
(cd study && sha256sum -c fixtures.sha256)
native/cf-af3 --model=nucleo1 --weights="$work/weights" \
  --job=study/inputs/9CFN.json --seed=404 --defaults --f32 --out=fold.cif
```

The main `fold.cif` is the highest ranked sample. In this interface
`fold_sample0.cif` is the first draw. Check `fold_ranking_scores.csv` for
the mapping. A different sample count changes the random stream.

## Standalone tests

The CPU tests need no model. Compile the CUDA test with ordinary CUDA math.
Its exact test words were captured on sm_89. The last command exercises actual
native folds with four denoising steps to test control flow only.

```bash
cd "$work/native"
python3 -BIS af3/test_prepare_nucleo.py
python3 -BIS "$kit/test_predict.py"
c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pedantic \
  af3/test_nucleo_rng.cpp -o test_rng
./test_rng
nvcc -O1 -std=c++17 -arch=sm_89 --default-stream per-thread \
  af3/test_nucleo_draw.cu af3/src/nucleo_draw.cu -o test_draw
./test_draw
python3 -BIS af3/test_nucleo_jobs.py "$work/weights" "$work/interface-tests"
```

## Regenerate the conversion tables for review

The files in `native/af3` already contain these tables. This step is optional
and separate from end-user conversion. The developer tool replaces the
verified checkpoint's tensor values with their offsets, runs the pinned
mapping, and encodes the resulting copies. It checks that all 4,083 source
tensors are accounted for. The four base conformers come from the 20240608
CCD subset used by the Dell release checks.

```bash
cd "$work"
review=$repo/optimization/upstream/colabfold-cuda-47
curl --fail --location --output convert_nucleo_blob.py \
  https://raw.githubusercontent.com/ramithuh/colabfold-js/3592e6a3b31991e9430c6649957161e797c5312d/tools/convert_nucleo_blob.py
UV_PROJECT_ENVIRONMENT="$work/review-env" uv run --project "$review" --frozen \
  python -IB "$kit/validation/layout_plan.py" \
  "$repo/release_data/checkpoints/nucleo_post_casp.pt" "$work/convert_nucleo_blob.py" "$work/layout.json"
cmp layout.json native/af3/nucleo_layout.json
# With the standard-ccd.json from optimization/prepare_dell_ccd.py
python3 -BIS "$kit/validation/nucleo_conformers.py" standard-ccd.json > conformers.inc
cmp conformers.inc native/af3/src/nucleo_rna.inc
```

On 23 December 2026 both files regenerated identically on the Dell. The
expected reader input digests are pinned in `prepare_weights.py` and
`nucleo_conformers.py`. The generated tables contain no checkpoint weights.

## Apply the tested upstream updates

The [CUDA comparison](https://github.com/sokrypton/colabfold-cuda/compare/d872f8d...f02dd10)
includes 21 commits after the parent of the earlier Nucleo PR at
`c1ee895`. This section reproduces that historical assembly. For the
rebased PR at `35b3a59`, use the [direct patches](contribution/README.md#apply-changes-to-the-rebased-nucleo-pr). Keep the two Nucleo PRs
in the local assembly until they are available upstream. This procedure
does not change either branch or create a new submodule commit.

From the initial build above, use the same `repo`, `work` and `kit` variables
and a new destination. These explicit fetches make the tested public commits
available in the respective clones. `assemble_main.sh` first assembles
the fork, then applies the upstream changes. To reproduce the historical
manifest it takes the converter and its test from `c036ae5` on the
cloned fork. The default `assemble.sh` still installs the current fleet
converter. The historical build includes the seed override
of [PR 108](https://github.com/sokrypton/colabfold-cuda/pull/108) once,
keeps the process seed when a batch line omits it, and uses the upstream
compiler setting even in the RNG translation unit. All 318 files used in
the Dell source bundle are checked before the build.

```bash
cd "$work"
git -C cuda fetch --no-tags --no-recurse-submodules https://github.com/sokrypton/colabfold-cuda.git \
  f02dd10e7d1ea645b6a6637db4668ea4dde3dac6
git -C cuda/cpp fetch --no-tags https://github.com/sokrypton/colabfold-cpp.git \
  8ac497b135794fb0b860f2336f30fd1f2cbb3a20
bash "$kit/assemble_main.sh" "$work/cuda" "$work/mainA"
cd "$work/mainA"
bash build.sh af3
bash build.sh af3
ldd ./cf-af3
python3 -BIS "$kit/contribution/check_seed_host.py" .
python3 -BIS af3/test_nucleo_jobs.py "$work/weights" "$work/main-interface"
```

| Component | Version in the 23 December test |
|---|---|
| CUDA main | [f02dd10](https://github.com/sokrypton/colabfold-cuda/commit/f02dd10e7d1ea645b6a6637db4668ea4dde3dac6) |
| C++ main | [8ac497b](https://github.com/sokrypton/colabfold-cpp/commit/8ac497b135794fb0b860f2336f30fd1f2cbb3a20) |
| CUDA Nucleo | [PR 47 at c1ee895](https://github.com/sokrypton/colabfold-cuda/pull/47) |
| C++ Nucleo | [PR 24 at 4f98b39](https://github.com/sokrypton/colabfold-cpp/pull/24) |
| Bundle manifest SHA-256 | `d9773922327582b8536ee722f657308a321563fcd34f7dc458e109dd1a841b6d` |
| Original pinned fork plus accuracy patch, binary SHA-256 | `3bfda178b82d2010e8a54989997446dc26e3c4cb244b5b2750075c468feee89b` |
| Combined main plus accuracy patch, binary SHA-256 | `8f262e5c52e3b6e050cba647a6e2972093362a5f69677d4f510c16c3b5555190` |

The source manifest is a reproducibility check. A compiler or build path
change can alter a binary digest. Use the [CASP17 check](casp17/README.md)
for a functional comparison.
