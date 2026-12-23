#!/usr/bin/env bash
# Assemble the tested native source from local clones without altering either checkout.
set -euo pipefail
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ] || { [ "$#" = 5 ] && [ "$5" != pr ] && [ "$5" != rebased ]; }; then
  echo "usage: bash assemble.sh CUDA_CLONE CPP_CLONE CONVERTER_PY NEW_DIRECTORY [pr|rebased]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
host=$here/../colabfold-cpp-24
cuda=$(cd "$1" && pwd)
cpp=$(cd "$2" && pwd)
converter=$(cd "$(dirname "$3")" && pwd)/$(basename "$3")
mkdir "$4"
root=$(cd "$4" && pwd)
cd "$root"
mkdir -p base/cpp tools
cuda_tip=d872f8d3ad313fdace53d6fec3b1132754aaed62
cuda_pr=e854b25c9a31cac23ea9fe21a65f0e9698b2b96e
cpp_tip=372897ae936cc2afc84e55b816b739db752e8dc5
cpp_pr=228bd85fe01a8f751d4ce1b9e4410210f4f0d898
if [ "${5:-}" = rebased ]; then
  cuda_pr=c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e
  cpp_pr=4f98b39fff119ecf6d929cee69d6d3b665650a39
fi
git init -q objects
git -C objects fetch -q --no-tags --no-recurse-submodules "$cuda" "$cuda_tip" "$cuda_pr"
git -C objects fetch -q --no-tags --no-recurse-submodules "$cpp" "$cpp_tip" "$cpp_pr"
cd objects
if [ "${5:-}" = pr ] || [ "${5:-}" = rebased ]; then
  # Direct PR comparison keeps the exact host commit pinned by its author.
  tree=$cuda_pr
  cpp_tree=$(git rev-parse "${cuda_pr}:cpp")
  test "$cpp_tree" = "$cpp_pr"
  expected=63173d22a466e6a1381ca59d9c65c12521a5f76f
  reference_sha=4a586f32af996f6a742f7624fd89ab1d3b114dda6cfca84ac3c4e02bae5a2db4
  candidate_sha=8f5a73b547c2842591a278ac3ebcbf80b1fe7305334f91328d35520bd4561157
  if [ "$5" = rebased ]; then
    expected=ef8eac52ee027a750d59d9db4ad1fa84d96c2283
    reference_sha=4c95a155a7cf4de2db40b9467ea8ac8d78f3866b86f18a907d8a8952a66fcfa6
    candidate_sha=8de92c80982d9d69d2502b7f3790bb112dcab880f24f62515fe1647705e60415
  fi
  revisions=("$tree")
else
  # The only conflict must be the cpp gitlink. Export the reviewed host tree separately.
  status=0
  merge=$(git merge-tree --write-tree --name-only --no-messages "$cuda_tip" "$cuda_pr") || status=$?
  tree=8bb753696be764efa24a80517dee5e643629e6b7
  test "$status" = 1
  test "$merge" = "$(printf '%s\ncpp' "$tree")"
  intermediate=$(git merge-tree --write-tree -Xours "$cpp_pr" "$cpp_tip")
  test "$intermediate" = ed979ecf6a11540f91eee215539658533a8d1df1
  git read-tree "$intermediate"
  git apply --cached "$host/01-reject-templates-before-search.patch"
  git apply --cached "$host/02-reconcile-with-372897a.patch"
  cpp_tree=$(git write-tree)
  test "$cpp_tree" = cb1d5850eaf5ad1e13398606572c81b8dfc9827f
  expected=a656fa9f966a90a016f3c7e732ef9906505f584e
  reference_sha=ff8521e67980ef48307dba0f162594c9b8a9d936ee22c06f66c8add945bcaed8
  candidate_sha=100d4e7aff530741a6eaba60e5befcce9cb0492764b10d6d869cb2dabaff694d
  revisions=("$cuda_pr" "$cuda_tip" "$tree")
fi
git archive "$tree" LICENSE af3/src plm build.sh | tar -xf - -C ../base
git archive "$cpp_tree" | tar -xf - -C ../base/cpp
cd ..
cp "$converter" tools/convert_nucleo_blob.py
# The projection patch builds on the profiler and split-attention patches.
for revision in "${revisions[@]}"; do
  # The two attention patches also stand on their own.
  git -C objects read-tree "$revision"
  git -C objects apply --cached "$here"/02-*.patch
  git -C objects apply --cached "$here"/04-*.patch
  git -C objects diff --cached --check "$revision"
  git -C objects read-tree "$revision"
  for patch in "$here"/0[1-4]-*.patch; do
    git -C objects apply --cached "$patch"
  done
  git -C objects diff --cached --check "$revision"
  patched=$(git -C objects write-tree)
  echo "$revision with native patches -> $patched"
done
test "$patched" = "$expected"
mkdir candidate
git -C objects archive "$patched" LICENSE af3/src af3/test_split_attention.cu \
  af3/test_compact_attention.cu af3/test_conditioning.cu plm build.sh | tar -xf - -C candidate
cp -R base/cpp candidate/cpp
python3 -I - "$reference_sha" "$candidate_sha" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path
for dirs, name, expected in [(("base","tools"), "manifest.sha256", sys.argv[1]),
                             (("candidate",), "candidate.sha256", sys.argv[2])]:
    files = sorted(p for d in dirs for p in Path(d).rglob("*") if p.is_file())
    lines = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in files)
    if sha256(lines.encode()).hexdigest() != expected:
        raise SystemExit(f"Unexpected source or converter checksum for {name}")
    Path(name).write_text(lines)
    print(f"Verified {len(files)} source files in {name}")
PY
