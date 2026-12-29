# Checking Nucleo on public CASP17 RNA structures

28 December 2026. Use Bash on Linux. Work in
`optimization/upstream/nucleo-parity/experimental`. All destinations must
be fresh. The comparison uses Nucleo v1.0.4 after the competition.
It measures the two implementations of the released five-checkpoint
fleet. The archived competition entries used other selection and
conditioning procedures. Their scores are outside this comparison.

## Read the compact results offline

The following steps use only the standard library and this checkout.
The [compact table](casp17_results.csv) has 30 paired runner rows and
three additional R2305 controls. Each row describes 75 draws, including
the five choices. The [mapping](casp17_server.json) gives the corresponding
PDB entry, bases in the query, bases resolved in the Nucleo benchmark,
bases in the experimental deposit and uncompressed mmCIF SHA-256.
Counts in that file are per copy. Length in the table counts all copies.

~~~bash
python3 -IBS test_casp_server.py
python3 -IBS casp_server.py
~~~

The [independent register](https://github.com/PrinceWang2018/RCV/blob/master/benchmark/casp17/targets.json)
and the [Nucleo reference manifest](../../../../evals/structure_internal/targets.tsv)
identify five server targets with released experimental structures.
Check the query sequence, copy count and observed residues. All five
PDB polymers include long inserts absent from the competition query.
An exact whole-chain search misses all five. R2306 has two fewer resolved
bases in Nucleo's benchmark than in the PDB. Use the benchmark consistently
for the primary scores. All observed benchmark atom coordinates were
verified against the deposits. Some phosphate oxygen names are exchanged.

## Set up two matched runners

Follow [weights and features](FLEET_COMMANDS.md#weights-and-features)
and the [native build](FLEET_COMMANDS.md#native-inference) through the
build command. Keep `N`, `W`, `members`, `CCD`, `DATA` and `CUDA`. Include
`--incremental` in the build so the dimer control can link the same CUDA
objects. Install [scoring dependencies](FLEET_COMMANDS.md#structural-accuracy)
and the [PyTorch control](FLEET_COMMANDS.md#optional-matched-pytorch-control)
in separate environments. Use the production PyTorch runner with its
usual cache policy. PyTorch is only required to regenerate that control.
Set `CUDALIB` to the toolkit directory containing `libcudart_static.a`.

~~~bash
set -euo pipefail
: "${REFPY:?absolute path to the original Nucleo Python executable}"
: "${NUCLEO_USALIGN:?US-align executable}"
: "${NUCLEO_OST:?OpenStructure executable}"
: "${CUDALIB:?path to the CUDA library directory}"
export NUCLEO_OST NUCLEO_USALIGN
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --frozen --python 3.11 --extra relax
targets=(MOL13 MOL11BAMHIDIMER MOL14 MOL9 TC19Z)
study="$W/casp17"
mkdir "$study"
python3 -IBS fleet.py fetch --features "$DATA" "${targets[@]}"
~~~

## Isolate the R2305 input difference

The original fleet treats identical RNA chains as the same entity.
The pinned native reader assigns separate entities. The control shares
the entity ID and assigns different symmetry IDs, preserving the two
chains. It loads the same two templates for each copy in the order
A1, B1, A2, B2. Each template retains its own coordinate frame.
The patch applies in a separate build for R2305 and the [two other
repeated-chain controls](PAPER_COMMANDS.md#isolate-two-input-differences).
Only the source comments changed when adding those controls. Both
builds produced the same executable on the test workstation.
Keep the usual binary for every primary run and for the post-CASP model,
which has a different checkpoint setting.

~~~bash
diag="$study/r2305"
mkdir "$diag" "$diag/cpp"
test "$(git -C "$CUDA/cpp" rev-parse HEAD)" = 164f7b4ce19007a394399109663d69788c2092d6
git -C "$CUDA/cpp" archive HEAD | tar -xf - -C "$diag/cpp"
patchfile="$PWD/shared_reader.patch"
(
  cd "$diag/cpp"
  git apply --check "$patchfile"
  git apply "$patchfile"
  echo 'ce721c4d27a1902263fcb1e3de53e0876fb6d8a081f15bd273fb8a454dfc1a55  featurise/af3_export.h' | sha256sum -c -
)
test -s "$CUDALIB/libcudart_static.a"
g++ -std=c++17 -O2 -ffp-contract=off -pthread -c \
  "$diag/cpp/featurise/standalone.cpp" -o "$diag/standalone.o"
g++ -Wl,--start-group "$CUDA"/cf-af3.o "$CUDA"/cf-af3.*.o "$diag/standalone.o" \
  -L"$CUDALIB" -lcublas -lcublasLt -lcudart_static -lrt -lpthread -ldl \
  -Wl,--end-group -o "$diag/cf-af3"
~~~

## Generate, select and score

Run all commands in the same shell. Batch each checkpoint across the
targets, in seed order. Ten passes include the initial pass and nine
recycles. Generate five draws per seed over 200 diffusion steps. The
same numbered seeds define the sampling budget for both implementations.
The random streams differ. Use one high-confidence choice per checkpoint,
ranked by raw mean predicted local distance difference test score (pLDDT).
Verify all 75 draws and freeze the five before scoring any of them.

~~~bash
predict_group() {
  local arm="$1" first="$2" data="$3" output="$4" binary="$5" m
  shift 5
  local batch=()
  if [[ "$arm" == native ]]; then
    batch=(--batch)
    python3 -IBS fleet.py prepare --features "$data" --out "$output" \
      --first-seed "$first" --batch "$@"
    for m in "${members[@]}"; do
      (cd "$output" && "$binary" --model=nucleo1 --weights="$W/$m" \
        --defaults --steps=200 --recycles=9 --samples=5 --ccd="$CCD" \
        --batch="batch-$m.txt")
    done
  else
    "$REFPY" -IB batch_release.py --nucleo "$N" --features "$data" \
      --out "$output" --keep-cache --first-seed "$first" "$@"
  fi
  python3 -IBS fleet.py select --runner "$arm" --features "$data" \
    --out "$output" --first-seed "$first" "${batch[@]}" "$@"
}
for first in 101 201 301; do
  base="$study/$first"
  order=(native release)
  if [[ "$first" == 201 ]]; then order=(release native); fi
  for arm in "${order[@]}"; do
    predict_group "$arm" "$first" "$DATA" "$base/$arm" "$CUDA/cf-af3" "${targets[@]}"
  done
  predict_group native "$first" "$DATA" "$base/shared" "$diag/cf-af3" MOL11BAMHIDIMER
  for group in native release shared; do
    arm="$group"
    ids=("${targets[@]}")
    if [[ "$group" == shared ]]; then arm=native; ids=(MOL11BAMHIDIMER); fi
    args=(--nucleo "$N" --features "$DATA" --first-seed "$first" --runner "$arm"
          --run "$base/$group" --out "$base/metrics/$group")
    .venv/bin/python -IB fleet_pool.py "${args[@]}" "${ids[@]}"
    .venv/bin/python -IB score_fleet.py "${args[@]}" --workers 4 "${ids[@]}"
  done
done
python3 -IBS casp_server.py --collect "$study" --results "$study/results.csv"
~~~

The evaluator checks the raw ranking again, relaxes the five choices
with 100 CPU OpenMM iterations and preserves the original fallback
on failure. [Nucleo's scorer](../../../../benchmark/scoring) measures
C1′ TM-score after alignment with reference-length normalization and
OpenStructure lDDT with stereochemical checks. Best of five takes the
optimum separately for each metric. Average the three repetitions within
each target, then weight the five targets equally. Compare `best5_tm_raw`
with `best75_tm_raw` to isolate the effect of selection before relaxation.
Only a scorer with the reference can identify the best of all 75 draws.

## Freeze the seven historical targets separately

The public [input manifest](casp17_inputs.sha256) covers only query,
alignment and template files. No archived prediction is a reference.
Use the same `predict_group` function. These runs use seeds 101 to 103.
The archive has partial template coverage on R2429, R2452 and R2454.
Missing positions stay in their original sequence register.

~~~bash
pending=(R2350 R2351 R2352 R2353 R2429 R2452 R2454)
archive="$study/archived"
python3 -IBS fleet.py fetch --features "$N" "${pending[@]}"
for arm in native release; do
  predict_group "$arm" 101 "$N" "$archive/$arm" "$CUDA/cf-af3" "${pending[@]}"
  .venv/bin/python -IB finalize_casp.py --nucleo "$N" --features "$N" \
    --runner "$arm" --run "$archive/$arm" --out "$archive/frozen/$arm" \
    --workers 4 "${pending[@]}"
done
~~~

Keep the frozen lists and structures together. A later experiment can
use the hashes to verify the selected models. Only score a target after
checking its public experimental identity and coverage.
