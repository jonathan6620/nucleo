#!/usr/bin/env bash
# Build a reviewable delta against the rebased Nucleo PR. No changes to either clone.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: bash against_pr47.sh CUDA_CLONE NEW_DIRECTORY [CPP_CLONE]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cuda=$(cd "$1" && pwd)
cpp=$(cd "${3:-$cuda/cpp}" && pwd)
old=c1ee8959655e0fb8b62eeb3c187b1f1b6ef8f85e
perf=a7f89bba789f2253fe94c6c62d4ea469a11970a7
pr=35b3a5955aec056e04c5740c1f5dd07aaaf0997f
pin=9b1a7b05baa8e2419dfb9888db8b627d9eb264e9
test "$(git -C "$cuda" rev-parse "$pr:cpp")" = "$pin"
git -C "$cpp" cat-file -e "$pin^{commit}"
mkdir -- "$2"
out=$(cd "$2" && pwd)
bash "$here/../assemble_main.sh" "$cuda" "$out/tested" "$cpp"
mkdir "$out/pr47" "$out/delta"
git -C "$cuda" archive "$pr" | tar -xf - -C "$out/pr47"
git -C "$cpp" archive "$pin" | tar -xf - -C "$out/pr47/cpp"
# Generate the patch from two source trees in a private index. The port's
# submodule, the PR's development notes and all other ports stay untouched.
cd "$out/delta"
git init --quiet
git -C "$cuda" archive "$pr" -- af3 build.sh | tar -xf -
git add -f -- af3 build.sh
before=$(git write-tree)
# Separate the four performance commits so reviewers can take the FP32
# changes with no laptop-specific kernel edits.
git -C "$cuda" diff --no-ext-diff "$old" "$perf" | git apply --cached
tuned=$(git write-tree)
git diff --cached --full-index --binary "$before" > "$out/performance.patch"
cp -R "$out/tested/af3/." af3/
cp "$out/tested/build.sh" build.sh
git add -f -- af3 build.sh
git diff --cached --check "$before"
git diff --cached --full-index --binary "$tuned" > "$out/parity.patch"
git diff --cached --full-index --binary "$before" > "$out/nucleo-pr47.patch"
git diff --cached --stat "$before"
for patch in parity performance; do
  cmp "$out/$patch.patch" "$here/pr47/$patch.patch"
done
cd "$out/pr47"
git apply --no-index --check "$out/performance.patch"
git apply --no-index --check "$out/parity.patch"
git apply --no-index --check "$out/nucleo-pr47.patch"
# Recreate the separate small-card build without the performance changes.
cp -R "$out/pr47" "$out/pr47-small"
(
  cd "$out/pr47-small"
  git apply --no-index "$out/parity.patch"
  git apply --no-index "$here/pr47/small-memory.patch"
  git apply --no-index --check --whitespace=error "$here/pr47/deep-msa.patch"
  git apply --no-index --check "$out/performance.patch"
  python3 -BIS - <<'PY'
from hashlib import sha256
from pathlib import Path

paths = ["build.sh"]
for name in ("af3", "cpp", "plm", "ef2/src"):
    paths.extend(p.as_posix() for p in Path(name).rglob("*") if p.is_file())
rows = [f"{sha256(Path(p).read_bytes()).hexdigest()}  ./{p}\n" for p in sorted(paths)]
if sha256("".join(rows).encode()).hexdigest() != "5484ffa58f4bd0ed73cd578b84efb37a3e1216f4340b46ef8c8a35d3a7b36516":
    raise SystemExit("Unexpected small-memory build inputs")
print(f"Verified {len(rows)} inputs for the small-memory build")
PY
)
git apply --no-index "$out/nucleo-pr47.patch"
git apply --no-index --check "$here/pr47/small-memory.patch"
bash -n build.sh
# The new C++ pin updates one standalone test to expect seven dialects.
# Keep that assertion, and verify every other build input against the Dell tree.
python3 -BIS - "$out/tested" <<'PY'
import sys
from pathlib import Path

def inputs(root):
    files = [Path("build.sh")]
    for name in ("af3", "cpp", "plm", "ef2/src"):
        files.extend(p.relative_to(root) for p in (root / name).rglob("*") if p.is_file())
    return {p: (root / p).read_bytes() for p in files}

tested, current = inputs(Path(sys.argv[1])), inputs(Path.cwd())
test = Path("cpp/featurise/mse_bond_endpoints_test.cpp")
if tested[test].count(b"checkedDialects == 6") != 1:
    raise SystemExit("Unexpected original dialect test")
tested[test] = tested[test].replace(b"checkedDialects == 6", b"checkedDialects == 7")
if tested != current:
    raise SystemExit("Unexpected differences from verified build inputs")
print(f"Verified {len(current)} inputs including the updated C++ test")
PY
printf 'Separate patches in %s for parity and performance\n' "$out"
printf 'Combined patch: %s\nPatched source: %s\n' "$out/nucleo-pr47.patch" "$out/pr47"
