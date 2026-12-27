# Replaying the public RNA panel

27 December 2026. Work from `optimization/upstream/nucleo-parity/experimental`.
The compact table stores only public target IDs, lengths, slot counts and
metrics. Run `python3 -IBS summary.py --metric best_tm` to check coverage
and print each paired mean. Python 3.11 or 3.12 suffices.

## Run the paired native build

Start with the two high-impact cases. Use absolute paths for `W` (a fresh
scratch directory), `CKPT` (the post-CASP checkpoint below) and `DATA`
(a feature cache). The build requires a compatible CUDA toolkit. For
scoring, set `NUCLEO_USALIGN` and `NUCLEO_OST` to the executables and use
a Python environment with the [benchmark dependencies](../../../../docs/install.md).
The native model, converter and input preparation have no PyTorch dependency.

~~~sh
set -eu
python3 -IBS test_panel.py
python3 -IBS panel.py fetch --features "$DATA" 9LEC 9LEL
git clone --depth 1 --single-branch --branch nucleo1-templates-paired \
  --recurse-submodules --shallow-submodules \
  https://github.com/jonathan6620/colabfold-cuda.git "$W/cuda"
test "$(git -C "$W/cuda" rev-parse HEAD)" = 54c27701df1d66d908e7afab65cf7f506c475cfa
(cd "$W/cuda" && bash build.sh af3)
python3 -IBS ../native/af3/prepare_nucleo.py --conditioning "$CKPT" "$W/expanded"
for mode in msa matched; do
  python3 -IBS panel.py prepare --features "$DATA" --mode "$mode" \
    --out "$W/$mode" 9LEC 9LEL
  (cd "$W/$mode" && "$W/cuda/cf-af3" --model=nucleo1 --weights="$W/expanded" \
    --defaults --steps=200 --recycles=9 --samples=5 --batch=batch.txt)
  python3 -IBS panel.py select "$W/$mode"
  python -IB score_panel.py "$W/$mode" --out "$W/$mode.csv"
done
~~~

Omit the two IDs in both commands to run all 15 in one process per mode.
For the timed comparison, run each triple in `summary.py` separately in
a fresh directory per mode and group. Count the eight identical controls
only once in `faster.csv`. The `matched` mode uses templates only where
the release accepted them. `panel.json` records the accepted slot indices,
coverage and SHA-256 checks for the released files. `panel.py sources` lists
their URLs. Selection writes `selected.json` without opening a reference.
Scoring checks the inputs, selection and reference again before evaluating
the selected and default models. Pass `--nucleo "$N"` to `score_panel.py`
to use a separate checkout of the release.

The [paired revision](https://github.com/jonathan6620/colabfold-cuda/commit/54c27701df1d66d908e7afab65cf7f506c475cfa)
combines [CUDA](https://github.com/jonathan6620/colabfold-cuda/commit/01c8a8bb846f2254f040418a093e727435cbd9c4)
with the [C++ reader](https://github.com/jonathan6620/colabfold-cpp/commit/7268f74e0124bab6463e5348c0336cb25d15e8e4).
The unmodified control used [CUDA a633a5ae](https://github.com/sokrypton/colabfold-cuda/commit/a633a5ae62579659ef22cc12029ff2268ea3f694)
and [C++ 9f15f3f](https://github.com/sokrypton/colabfold-cpp/commit/9f15f3f51e75c9a26bdc95c4920c0644e783e009)
with the base export. The paired build also ran without templates using
the base export (83.2 s). This comparison keeps the standard CUDA precision
and sampler throughout.

## Inputs and model

Use [Nucleo v1.0.4](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e)
for the checkpoint configuration, `runner/predict_rna.py`, the input
for each target in `agentic/benchmark/inputs_public` and the matching
resolved reference in `benchmark/data/gt`. The 15 targets in
[summary.py](summary.py) have one unmodified RNA chain and a matching
experimental reference. Use the full sequence. The benchmark matched
237 of 241 resolved residues on 9G4J. Only 68 of 129 positions on 9NAM
were resolved.

Use the [public feature release](https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval/tree/v1.0.1/data)
with the tagged Nucleo checksums. Read the query-matched `rnacentral.a3m`
and the target's `templates_mmseqs` CSV. Apply `EVAL_TEMPLATE_GATE`
through `read_template_csv` in inference mode, keeping the first four
accepted slots or fewer. Map each accepted slot's C1′ coordinates onto
the query, preserving missing positions. Use the same input files for
both runners. No reference coordinates enter the input or selection rule.

The post-CASP checkpoint has SHA-256
`88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51`.
From this directory, set `CKPT` to its local path and `W` to an empty
directory. The [converter](../native/af3/prepare_nucleo.py) uses Python
and zstd without PyTorch.

~~~sh
python3 -IBS ../native/af3/prepare_nucleo.py "$CKPT" "$W/base"
python3 -IBS ../native/af3/prepare_nucleo.py --conditioning "$CKPT" "$W/expanded"
~~~

The expanded export adds 123 records, with the same shapes and values
for all 361 shared tensors. The original comparison used these revisions.

| Runner | CUDA | C++ |
|---|---|---|
| Standard | [e0875b2d](https://github.com/sokrypton/colabfold-cuda/commit/e0875b2d4b02326fa5d5f2e725b0ca725a7c4de4) | [a506307b](https://github.com/sokrypton/colabfold-cpp/commit/a506307bc306841f67fbbbcab72dfb823b917287) |
| Experimental | [d81f6d14](https://github.com/jonathan6620/colabfold-cuda/commit/d81f6d1473557337057820cf8870516f64181d63) | local `02c16a2b223ed50aee0e151293307d67c6f03ce4` |

The experimental runner used the [proposed C++ coordinate exporter](https://github.com/ramithuh/colabfold-cpp/pull/1)
rebased with conditioning on `92f649a9`. This local fixture differs from
the C++ pin of [CUDA PR 555](https://github.com/sokrypton/colabfold-cuda/pull/555).
It used `--nucleo-bf16 --nucleo-rng-blocks=1024`, base weights without
templates and expanded weights with them. The historical comparison is
provided for interpretation. It requires this extra C++ fixture to rerun.

## Sampling and scoring

The timing unit is one process per group in `summary.py`. Within a group,
iterate over seeds 101–105 and then over targets. The seven template cases
use the same groups filtered to eligible targets. Skip the empty group.
The common effort is ten network passes, 200 diffusion steps and five
samples per seed. The random streams differ. Time process launch to exit,
including feature construction and writing files, after building the
executables and decoding weights. Exclude conversion, scoring and cleanup.
Use one GPU. The measurement used the 5090 with CUDA 12.9 and Torch 2.11
for the original implementation.

For a standard run in a fresh group directory, put one line per job in
`batch.txt` with `<dir>/fold.cif --job=<dir>/input.json --seed=<seed>`.
Supply that seed and the same RNA sequence and unpaired alignment in
the job. The release consumes one JSON list per group. Set `N` to
the v1.0.4 checkout and `CUDA` to the built CUDA checkout.

~~~sh
"$CUDA/cf-af3" --model=nucleo1 --weights="$W/base" --defaults \
  --steps=200 --recycles=9 --samples=5 --batch=batch.txt
PYTHONPATH="$N" python -BP "$N/runner/predict_rna.py" \
  --model_name nucleo_post_casp --load_checkpoint_dir "$(dirname "$CKPT")" \
  --input_json_path input.json --dump_dir output --use_wandb False \
  --load_strict True --num_workers 0 --seeds 101,102,103,104,105 \
  --sample_diffusion.N_sample 5 --ranking.top_n 0 --postprocess.recipe none
~~~

With the v1.0.4 benchmark tools configured, score a choice against its
reference from `$N/benchmark`.

~~~sh
python -m scoring.score pair --model "$MODEL" --reference "$REFERENCE"
~~~

Use `tm` from US-align (20241108) on matched C1′ atoms after rigid
superposition, reference normalised, and `lddt_ost` from OpenStructure
2.11.1. Rank by descending mean predicted lDDT, then ascending seed and
output file index. Retain five of the 25 candidates.

| Column | Per-target calculation |
|---|---|
| `default_tm` | Average TM of each seed's default output, the release's first file or the native winner |
| `first_tm` | TM of the first pooled confidence choice |
| `best_tm` | Highest TM among the five choices |
| `best_lddt` | Highest stereochemistry-checked lDDT among those same five choices |
