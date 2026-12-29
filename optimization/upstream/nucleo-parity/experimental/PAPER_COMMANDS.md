# Comparing both Nucleo runners on all public paper references

29 December 2026. Start in `optimization/upstream/nucleo-parity/experimental`.
The [paper](https://daslab.stanford.edu/assets/pdfs/Nucleo.pdf) reports
60 RNAs. Nucleo publishes experimental coordinates for
[27 external](../../../../evals/structure_external/targets.tsv) and
[five internal](../../../../evals/structure_internal/targets.tsv) targets.
We compare both implementations of the same five released checkpoints
on those 32. These scores describe the public subset. The other 28
internal targets have no public reference in this release.

## Check the results without a GPU

Each paired observation covers one target, with 75 raw draws per runner.
The program checks the 32 reference file hashes, the official paper
table and the selection counts. It uses Nucleo's
[target bootstrap](../../../../evals/lib/stats.py) on the paired
differences, 10,000 resamples with seed 0. All three views run offline
after installing the locked dependencies. No PyTorch is needed.

~~~bash
uv sync --frozen --python 3.12
.venv/bin/python -IBS test_paper.py
.venv/bin/python -IB paper_summary.py
.venv/bin/python -IB paper_summary.py --view targets
.venv/bin/python -IB paper_summary.py --view controls
~~~

The comparison uses the first complete, usual-cache batch pair for
each target, in every case with seeds 101, 102 and 103. It includes
the [original 15](fleet_default.csv), the first R2305 pair from the
[CASP17 repeats](casp17_results.csv) and [16 new pairs](paper_extra.csv).
It never substitutes a better repeat. Three
[additional native runs](paper_controls.csv) and the first shared
R2305 run are separate controls. The [paper table](../../../../evals/paper_results/per_target.tsv)
includes the published CASP fleet and the newer post-CASP model.
The latter has different weights, conditioning and selection.
The two published columns use exactly the same 32 target identifiers.
Blank cells mean that statistic is absent from the paper table.

Score each RNA with the [official scorer](../../../../benchmark/scoring).
Best-of-five optimizes each metric independently over the five delivered
structures. For top one use the structure with the highest confidence
before relaxation. Scores ending in `_raw` precede relaxation. Only
a retrospective check against the reference can identify the most
accurate of 75. For complexes the scores assess RNA folding and RNA chain placement.
The [reference reader](../../../../benchmark/scoring/prep.py) retains
4,910 of 5,661 input RNA residues across all 32 targets. For example,
the 9NBH reference has coordinates for 88 of 160 bases on each of four
chains. Reference-normalised scores cover only the resolved region.

In 23VW, 9LIQ, 9JFO and 9K2Z, the official scorer retains DNA among
the model chains before mapping the RNA. The replay checks the full
nucleotide count expected for each checkpoint and the RNA chain
assignment to the reference. It passes the original structure to the
scorer unchanged. No claim about DNA, protein or ligand accuracy follows
from the RNA scores.

## Read the inference timings

The [batch timings](paper_times.csv) sum elapsed time inside each
group’s model processes on an RTX 5090. Each process loads one
checkpoint. Counts of draws and processes are per runner. Divide
`release_s` by `native_s` for the speed ratio. Feature preparation,
weight conversion, relaxation and scoring are separate. The
`previous` row uses the original 15-target batch and its
[usual-cache control](fleet_stage_times.csv). The next five groups
cover the 16 additional pairs. The R2305 dimer ran in the CASP17 group
with four RNAs already in the original 15, so summing the rows would
count some RNAs more than once. The final `post_casp` row covers a
[separate single-checkpoint comparison](CHECKPOINT_COMMANDS.md)
on the same five CASP17 targets.

## Rebuild the inputs

Use Bash on Linux and fresh work directories. Follow the [fleet setup](FLEET_COMMANDS.md#weights-and-features)
and [native build](FLEET_COMMANDS.md#native-inference) through the build.
Use `--incremental` so the [isolated reader](CASP17_COMMANDS.md#isolate-the-r2305-input-difference)
can link the same objects. Follow the [comparison setup](CASP17_COMMANDS.md#set-up-two-matched-runners)
for the scoring tools and optional original PyTorch installation.
Build the isolated control and retain `diag`. Keep `N`, `W`, `members`,
`REFPY`, `CCD`, `CUDA`, `DATA`, `NUCLEO_USALIGN` and `NUCLEO_OST` from
those steps. The actual native runs used the same pinned CUDA and C++
revisions as the earlier panel.

The following downloads use [the released evaluation data](https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval/tree/v1.0.1/data).
The [72 input checksums](paper_inputs.sha256) cover only the original
fleet jobs and their alignments and templates. The 2024 chemical
component dictionary lacks I7U, a ligand in 9M6D. Verify all three
files of the 2026 supplement against the official manifest. The
original loader reads the supplement from `NUCLEO_DATA_ROOT`.
Native reads a fresh dictionary with I7U appended. Both base caches
remain unchanged.

~~~bash
set -euo pipefail
uv sync --frozen --python 3.11 --extra relax
export NUCLEO_USALIGN NUCLEO_OST
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
paper="$W/paper"
mkdir "$paper" "$paper/extra" "$paper/extra/ccd_cache"
export NUCLEO_DATA_ROOT="$paper/extra"
(
  cd "$NUCLEO_DATA_ROOT"
  grep '  ccd_cache/supplement_components_20261001\.' \
    "$N/release_data/eval_inputs.SHA256SUMS" > inputs.sha256
  test "$(wc -l < inputs.sha256)" -eq 3
  while read -r digest file; do
    curl --fail --silent --show-error --location --proto '=https' \
      --proto-redir '=https' --retry 2 -o "$file" \
      "https://huggingface.co/datasets/RNA-Structure-AI-HHMI/nucleo-eval/resolve/v1.0.1/data/$file"
  done < inputs.sha256
  sha256sum -c inputs.sha256
)
paperccd="$paper/combined.cif"
.venv/bin/python -IBS merge_ccd.py "$CCD" \
  "$NUCLEO_DATA_ROOT/ccd_cache/supplement_components_20261001.cif" "$paperccd"
echo "dbe121012fc281f836ca6b118647707da5184b35b93b8dd0564a2105b9278552  $paperccd" | sha256sum -c -
small=(9G4QMONO 9G4R 9EBP 9G4P 9HRDMONO 9M6CMONO 9M6DMONO)
repeat=(9NA1 9NBH)
paired=(9RVP 9NLN)
protein=(23VW 9LIQ 9JFO)
large=(9Y4J 9K2Z)
python3 -IBS fleet.py fetch --features "$DATA" "${small[@]}" "${repeat[@]}" \
  "${paired[@]}" "${protein[@]}" "${large[@]}"
~~~

PDB-2 and Distilled-1 take RNA alone. The three other checkpoints
retain the available proteins, DNA, ions and ligands. All four
template-enabled members use four slots across the RNA chains.
The suffix `MONO` marks Nucleo's four monomer evaluations. Identical
RNA copies keep distinct chain IDs. For one protein the fleet loader
skips the extra paired alignment because `merge_single_protein_paired_msa`
is false. Omitting those rows from the native input reproduces that
behaviour. Two proteins retain both types of alignment.

## Generate, select and score the additional targets

Run one group at a time. Use a fresh process for each checkpoint and
group. Original Nucleo keeps its usual cache policy. The two runners
use the same sampling budget and different random number generators.
The original run froze each group before scoring it. Its CPU scoring
overlapped subsequent GPU jobs. The sequential replay below uses the
same input order and ranking. The comparison excludes timing for
job preparation, relaxation and scoring.

~~~bash
paper_group() {
  local group="$1" mode="$2" arm="$2" binary="$CUDA/cf-af3" m
  local dir="$paper/$1/$2"
  local flags=() batch=()
  local py=(python3 -IBS)
  shift 2
  if [[ "$mode" == shared ]]; then
    arm=native
    binary="$diag/cf-af3"
  elif [[ "$mode" == ordered ]]; then
    arm=native
    flags=(--paired-control)
    py=(.venv/bin/python -IB)
  fi
  if [[ "$arm" == native ]]; then
    batch=(--batch)
    "${py[@]}" fleet.py prepare --features "$DATA" --out "$dir" \
      --first-seed 101 --batch "${flags[@]}" "$@"
    for m in "${members[@]}"; do
      (cd "$dir" && "$binary" --model=nucleo1 --weights="$W/$m" \
        --defaults --steps=200 --recycles=9 --samples=5 \
        --ccd="$paperccd" --batch="batch-$m.txt")
    done
  else
    "$REFPY" -IB batch_release.py --nucleo "$N" --features "$DATA" \
      --out "$dir" --keep-cache --first-seed 101 "$@"
  fi
  "${py[@]}" fleet.py select --runner "$arm" --features "$DATA" \
    --first-seed 101 --out "$dir" "${batch[@]}" "${flags[@]}" "$@"
  local args=(--nucleo "$N" --features "$DATA" --run "$dir" --runner "$arm"
              --first-seed 101 --out "$paper/metrics/$mode" "${flags[@]}")
  .venv/bin/python -IB fleet_pool.py "${args[@]}" "$@"
  .venv/bin/python -IB score_fleet.py "${args[@]}" --workers 4 "$@"
}
for a in native release; do paper_group small "$a" "${small[@]}"; done
for a in release native; do paper_group repeat "$a" "${repeat[@]}"; done
for a in native release; do paper_group paired "$a" "${paired[@]}"; done
for a in release native; do paper_group protein "$a" "${protein[@]}"; done
for a in native release; do paper_group large "$a" "${large[@]}"; done
paper_group copies shared "${repeat[@]}"
paper_group order ordered 9NLN
.venv/bin/python -IB paper_summary.py --collect "$paper/metrics" --results "$paper/results"
.venv/bin/python -IB paper_summary.py --results "$paper/results" --view controls
~~~

For a new 32-target replay, regenerate the original
[batch control](FLEET_COMMANDS.md#optional-matched-pytorch-control)
with `--keep-cache`. Collect it with `fleet_summary.py --collect` as
`fleet_default.csv` in a fresh folder. Also regenerate the
[server pairs](CASP17_COMMANDS.md#generate-select-and-score) and use
`--results` to write `casp17_results.csv` in a fresh folder. Pass
the two folders to `paper_summary.py` with `--initial` and `--server`.
By default it reads the two checked-in tables.

## Isolate two input differences

The standard CUDA reader splits repeated RNA chains into distinct
entities. The released fleet shares the entity and gives each chain
a separate symmetry ID. The isolated reader handles the R2305 and
9NA1 dimers and the 9NBH tetramer. Before inference, only entity and
symmetry IDs and their copies changed among exported input tensors.
Keep the original reader for every main comparison.

The 9NLN RNA alignment matched throughout. With the two proteins present,
2,978 of 10,793 rows matched as a multiset in the standard reader.
The `--paired-control` diagnostic pairs the two protein alignments
before the native reader, restoring all 10,793 rows in order. It uses
only the pinned alignments. The input contains 6,668 paired hits plus
the query. The six adjacent swaps in [prepair.py](prepair.py) record how
the released Linux float32 sort ordered nearly equal products of row
indices. A hash checks the exact paired text. This diagnostic supports
only this input and has no effect on other runs.
