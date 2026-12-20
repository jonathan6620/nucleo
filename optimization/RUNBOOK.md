# Snapshot commands and resumption prerequisites

Snapshot date: 16 December 2026. Upstream Nucleo revision:
`030a0045a32b4961a38cdaddc690b4726255287a`.

Inspect the source without running an experiment:

```sh
git clone --branch native-optimization --recurse-submodules https://github.com/jonathan6620/nucleo.git
cd nucleo
python3 optimization/verify_snapshot.py
```

Working directory: repository root. Input: `optimization/SOURCE_MANIFEST.json`.
Output: a count of verified source files on stdout; no generated files or GPU
work. This checks archived bytes and Python syntax only, not CUDA correctness.

## Dell sampler cache

For the fork, set `NUCLEO_DELL_CACHE=1` on the existing prediction command.
Leave it unset or use `0` for the original computation. Use the same
checkpoint, configuration, precision and input flags in both cases.

The Dell has a separate copy of the Python package under the study root.
From a fresh Dell shell, select it for that shell only with

```sh
cd /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216
. native_port/capture_env/env.sh
export PYTHONPATH="$PWD/dell_xps/nucleo_cache_20261220:$PWD/native_port/denoiser_sources/attempt01:$PWD/native_port"
export NUCLEO_DELL_CACHE=1 LAYERNORM_TYPE=fast_layernorm
native_port/capture_env/.venv/bin/python -B -c 'from nucleo.model import dell_cache; print(dell_cache.__file__)'
```

Keep that working directory and use the same interpreter for the normal
`-m runner.predict_rna` invocation. The import check should print a path
inside `dell_xps/nucleo_cache_20261220`. A new shell leaves the original
installation in effect. The native CUDA experiment has no role in this switch.

The cache is local to a single sampler call. It requires inference without
gradients, the tested 24-block token and 3+3-block atom architecture, one
sample, 128 tokens, at most 2,816 atoms, shared conditioning, efficient
fusion, disabled sampler autocast, in-place inference and an RTX 4050.
Atom templates bypass it. The admission check requires 1,280 MiB free at
sampler entry. If unused PyTorch blocks could cover a shortfall, it releases
them and checks again. Otherwise the runner uses its existing path.
Only the [recorded crop and its changed control](DELL_20261220.md#complete-prediction-cache)
were measured. The flag leaves the existing atom reduction policy alone.

## Reproducing the archived studies

The following steps apply to the historical experiments.

1. Obtain an explicit resume instruction, then read `PROGRESS.md` and the specific
   cycle's `COMPARE.md` / implementation note. Do not auto-run historical commands.
2. Restore and verify required artifacts from `ARTIFACTS.md`. Inspect the selected
   script's paths, CLI, source pins and study-local imports. Use its frozen uv
   lock and historical receipt; do not silently update dependencies or pins.
3. Review/register a new attempt in the original audit workflow, preserving
   existing failures and the original gates. Record exact cwd, command, manifest,
   source/config/input hashes and unique output directory in that attempt.
4. Under the single GPU-cycle lock, check available memory and run the smallest
   admitted equivalence/control panel. Stop at failed controls. Time only after
   acceptance, with resident memory and matched production caching.

The user resumed work on 20 December. The original Mac and Dell study markers
were preserved as `PAUSED.20261216`. The fork's historical `PAUSED` file remains
part of the verified snapshot. Always honor new live pause markers. See the
[December 20 run log](DELL_20261220.md) for the new attempts and verification.
