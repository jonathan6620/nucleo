#!/usr/bin/env bash
# Reproduce the CPU review from local Git objects, local dictionary data and the pinned converter.
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
  echo "usage: bash verify.sh CPP_REPO CUDA_REPO COMPONENTS_CIF CONVERTER_TOOLS [0cd0bc4|372897a]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$1" && pwd)
cuda=$(cd "$2" && pwd)
export LOCALFOLD_TEST_CCD="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
test -s "$LOCALFOLD_TEST_CCD"
tools=$(cd "$4" && pwd)
pr=228bd85fe01a8f751d4ce1b9e4410210f4f0d898
# The default reproduces the exact revision cited in the public review.
revision=${5:-0cd0bc4}
case "$revision" in
  0cd0bc4)
    tip=0cd0bc49f5ee054e1e1a264f2147a5c546c0c096
    intermediate=bd5c9a39f8ecdcd7142a82e69931beacce37dfdf
    resolution=02-reconcile-with-main.patch
    expected=6e37a9c6faeb3b0a0ff9ebb31502792654abe17a
    ;;
  372897a)
    tip=372897ae936cc2afc84e55b816b739db752e8dc5
    intermediate=ed979ecf6a11540f91eee215539658533a8d1df1
    resolution=02-reconcile-with-372897a.patch
    expected=cb1d5850eaf5ad1e13398606572c81b8dfc9827f
    ;;
  *) echo "Unsupported C++ revision $revision" >&2; exit 2 ;;
esac
jobs=84f860274bba51ec2e4bd62cd8fbed246cddbf25
root=$(mktemp -d "${TMPDIR:-/tmp}/cpp24.XXXXXXXX")
echo "Review files in $root"
cd "$root"
git init -q
git fetch -q --no-tags --no-recurse-submodules "$src" "$pr" "$tip"
# Favor the PR only to create the pinned intermediate tree. Patch 02 reconciles its conflicts.
tree=$(git merge-tree --write-tree -Xours "$pr" "$tip")
test "$tree" = "$intermediate"
git read-tree "$pr"
git apply --cached "$here/01-reject-templates-before-search.patch"
direct=$(git write-tree)
test "$direct" = 0c51eca268e6268df750dc820571965b50a8c78e
git read-tree "$tree"
git apply --cached "$here/01-reject-templates-before-search.patch"
git apply --cached "$here/$resolution"
git diff --cached --check "$tip"
candidate=$(git write-tree)
test "$candidate" = "$expected"
echo "Testing C++ main $tip with candidate tree $candidate"
git -C "$cuda" archive "$jobs" fixtures/af3-jobs | tar -xf -
mkdir main pr direct candidate offline home
git archive "$tip" | tar -xf - -C main
git archive "$pr" | tar -xf - -C pr
git archive "$direct" | tar -xf - -C direct
git archive "$candidate" | tar -xf - -C candidate
export HOME="$root/home" PATH="$root/offline:$PATH" CURL_MARKER="$root/curl.called"
printf '%s\n' '#!/bin/sh' ': > "$CURL_MARKER"' 'printf 400' > offline/curl
chmod +x offline/curl
cxx=("${CXX:-c++}" -std=c++17 -O0 -ffp-contract=off -pthread)
for variant in pr main direct candidate; do
  "${cxx[@]}" "$variant/featurise/featurise.cpp" -ldl -o "$variant/featurise/featurise"
done
export LOCALFOLD_TEST_NATIVE="$root/direct/featurise/featurise"
python3 -B direct/featurise/nucleo1_test.py
export LOCALFOLD_TEST_NATIVE="$root/candidate/featurise/featurise"
python3 -B -m unittest discover -s candidate/featurise -p '*_test.py' -v
"${cxx[@]}" -c candidate/featurise/standalone.cpp -o standalone.o
for name in nucleo1_msa helico_entities a3m_chain_boundary af3_query_row protenix_restype \
            opendde_v2_restype af3_empty_polymer job_chain_ids intellifold_template \
            rf3_template_centers mol1_cap_bonds; do
  "${cxx[@]}" "candidate/featurise/${name}_test.cpp" -ldl -lz -o "${name}_test"
  case "$name" in
    protenix_restype|opendde_v2_restype) "./${name}_test" "$LOCALFOLD_TEST_CCD" ;;
    *) "./${name}_test" ;;
  esac
  echo "Passed ${name}_test"
done
python3 -B "$here/compare_examples.py" main/featurise/featurise pr/featurise/featurise \
  "$LOCALFOLD_TEST_NATIVE" fixtures/af3-jobs "$revision"
"${NUMPY_PYTHON:-python3}" -I -B - "$tools" > shapes.tsv <<'PY'
import hashlib
import importlib.util
from pathlib import Path
import sys

tools = Path(sys.argv[1])
for suffix, expected in [
    ("", "bdabd5357b30150fd343540c9ee0487f209ba364339e6e19beac19575a837bf8"),
    ("_test", "82b93bb4af5774b87ace2b382cbe5852d1860024f59cf42b9a5d473c1d6f3bfb"),
]:
    path = tools / f"convert_nucleo_blob{suffix}.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Unexpected source revision for {path}")
if importlib.util.find_spec("torch") is not None:
    raise SystemExit("Use a NumPy-only interpreter for NUMPY_PYTHON to check independence from PyTorch")
sys.path.insert(0, str(tools))
import convert_nucleo_blob_test as fixture

records, stats = fixture.conv.convert_state_dict(
    fixture._make_synthetic_state_dict(),
    nucleo_config={"flags": {"model.template_embedder.empty_returns_zero": True}},
)
if stats["unaccounted_tensors"] or len(records) != 361:
    raise SystemExit("Unexpected converter coverage")
for group, key, data in records:
    print(f"{group}/{key}", *data.shape)
PY
for variant in pr candidate; do
  "${cxx[@]}" -I"$variant/featurise" "$here/shape_walk.cpp" -o "$variant/walk"
  "$variant/walk" < shapes.tsv > "$variant.map"
done
test "$(grep -cx 'm trunk.dialect.targetDnClass 0' candidate.map)" = 1
grep -vx 'm trunk.dialect.targetDnClass 0' candidate.map | cmp - pr.map
test ! -e "$CURL_MARKER"
echo "Matched the PR weight map and all examples. No curl calls reached the outer guard."
