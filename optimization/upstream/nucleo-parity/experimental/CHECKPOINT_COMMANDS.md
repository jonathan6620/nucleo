# Checking the post-CASP checkpoint on the five public CASP17 RNAs

29 December 2026. Run in `optimization/upstream/nucleo-parity/experimental`.
This test compares two implementations of the released post-CASP model.
It uses the same [public references](casp17_server.json) and 75 predictions
per RNA as the [five-member fleet](CASP17_COMMANDS.md). The post-CASP
model uses one checkpoint, a different source of templates and a
different rule for selecting five structures.

## Check the recorded scores offline

~~~bash
python3 -IBS test_checkpoint_server.py
python3 -IBS checkpoint_summary.py
~~~

The [compact results](checkpoint_results.csv) contain all ten combinations
of target and runner. The program prints the paired differences and the
corresponding rows from the [published evaluation](../../../../evals/paper_results/per_target.tsv).
The published model used the evaluation runner. The comparison here
uses the original production runner and the native executable.
The `post_casp` row in [the timings](paper_times.csv) records one
model process per runner on the same RTX 5090. It includes loading
and output writing. It excludes conversion, selection, relaxation
and scoring. In the recorded run the CPU scored the native models
on separate cores while the PyTorch process ran. The commands below
run those steps sequentially to simplify the replay.

## Set up a fresh production comparison

Use Bash on Linux. Set `N` to the [Nucleo v1.0.4 checkout](FLEET_COMMANDS.md#weights-and-features)
and install the [post-CASP checkpoint](../../../../release_data/checkpoints/nucleo_post_casp.MODEL_CARD.md)
with its config copy. Use absolute paths for the scratch directory
`W`, feature cache `DATA` and CUDA checkout `CUDA`. Follow the
[pinned native build](FLEET_COMMANDS.md#native-inference) through the
build command and use the standard C++ reader for all five targets.
Install the [scorer dependencies](FLEET_COMMANDS.md#structural-accuracy).
Only regenerating the original control requires the
[PyTorch environment](FLEET_COMMANDS.md#optional-matched-pytorch-control).

~~~bash
set -euo pipefail
: "${N:?Nucleo v1.0.4}" "${W:?fresh scratch directory}" "${DATA:?feature cache}"
: "${CUDA:?native checkout}" "${REFPY:?production Nucleo Python executable}"
: "${NUCLEO_USALIGN:?US-align executable}" "${NUCLEO_OST:?OpenStructure executable}"
export NUCLEO_OST NUCLEO_USALIGN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --frozen --python 3.11 --extra relax
study="$W/checkpoint"
mkdir "$study"
ckpt="$N/release_data/checkpoints"
(cd "$ckpt" && grep '  nucleo_post_casp.pt$' SHA256SUMS | sha256sum -c -)
python3 -IBS ../native/af3/prepare_nucleo.py --conditioning \
  "$ckpt/nucleo_post_casp.pt" "$study/expanded"
python3 -IBS checkpoint_server.py fetch --features "$DATA"
for arm in native release; do
  python3 -IBS checkpoint_server.py prepare --features "$DATA" \
    --runner "$arm" --out "$study/$arm"
done
~~~

The [manifest](checkpoint_inputs.sha256) pins five RNA alignments and
six MMseqs2 template files. Only R2456 has accepted templates, with
107 and 85 aligned bases. R2305 retains both copies of the RNA.

## Run the two predictors and freeze the selections

The native executable reads the converted weights. The original production
runner applies the checkpoint config with its ordinary GPU cache policy.
Both use ten passes, 200 diffusion steps and five draws per seed for
seeds 101 through 115. They use different random streams.

~~~bash
(
  cd "$study/native"
  "$CUDA/cf-af3" --model=nucleo1 --weights="$study/expanded" --defaults \
    --steps=200 --recycles=9 --samples=5 --batch=batch.txt
)
python3 -IBS checkpoint_server.py select --runner native --features "$DATA" \
  --out "$study/native"
(
  cd "$study/release"
  export PYTHONPATH="$N" WANDB_MODE=disabled PYTHONNOUSERSITE=1
  export NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$REFPY" -BP "$N/runner/predict_rna.py" --model_name nucleo_post_casp \
    --load_checkpoint_dir "$ckpt" --input_json_path input.json --dump_dir output \
    --use_wandb False --load_strict True --num_workers 0 \
    --seeds 101,102,103,104,105,106,107,108,109,110,111,112,113,114,115 \
    --sample_diffusion.N_sample 5 --ranking.top_n 0 --postprocess.recipe none
)
python3 -IBS checkpoint_server.py select --runner release --features "$DATA" \
  --out "$study/release"
~~~

Selection takes the five highest mean predicted local distance difference
test scores (pLDDT) across all 75 draws, breaking ties by seed and sample
index. It reads no experimental coordinates. The scoring step checks
the input and prediction hashes, recomputes the ranking, runs CPU OpenMM
on the five selected structures and retains the raw structure if
relaxation fails.

~~~bash
for arm in native release; do
  .venv/bin/python -IB checkpoint_score.py --nucleo "$N" --features "$DATA" \
    --runner "$arm" --run "$study/$arm" --out "$study/metrics/$arm" --workers 4
done
python3 -IBS checkpoint_summary.py --collect "$study/metrics" \
  --results "$study/checkpoint_results.csv"
~~~

Use the [Nucleo scorer](../../../../benchmark/scoring) for aligned C1′
TM-score and stereochecked OpenStructure lDDT. Each best-of-five
metric takes its own optimum. The best raw TM-score across all 75
requires the experimental reference and serves only to evaluate
selection after the run.
