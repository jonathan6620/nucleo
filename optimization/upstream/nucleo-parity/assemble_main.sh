#!/usr/bin/env bash
# Overlay the main branches of 23 December on an isolated Nucleo assembly.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: bash assemble_main.sh CUDA_CLONE NEW_DIRECTORY [CPP_CLONE]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cuda=$(cd "$1" && pwd)
cpp=$(cd "${3:-$cuda/cpp}" && pwd)
cuda_base=d872f8d3ad313fdace53d6fec3b1132754aaed62
cuda_main=f02dd10e7d1ea645b6a6637db4668ea4dde3dac6
cpp_base=372897ae936cc2afc84e55b816b739db752e8dc5
cpp_main=8ac497b135794fb0b860f2336f30fd1f2cbb3a20
seed_change=0a0eeb88137bbcd1c550d8aa166a66cbe23757c2
test "$(git -C "$cuda" rev-parse "$cuda_main:cpp")" = "$cpp_main"
git -C "$cpp" cat-file -e "$cpp_main^{commit}"
bash "$here/assemble.sh" --pr47-tools "$cuda" "$2" "$cpp"
cd "$2"
# All edits below are to this new folder. Neither input checkout is modified.
git -C "$cuda" diff --no-ext-diff "$cuda_base" "$cuda_main" -- . ':!cpp' ':!af3/src/af3.cu' ':!build.sh' | git apply --no-index
# Upstream #108 implements the job-scalar versus process-list case already
# in the Nucleo patch. Keep that case once, and retain the process scalar.
file=af3/src/af3.cu
git -C "$cuda" diff --no-ext-diff "$cuda_base" "$seed_change^" -- "$file" | git apply --no-index
git -C "$cuda" diff --no-ext-diff "$seed_change" "$cuda_main" -- "$file" | git apply --no-index
git -C "$cuda" show "$cuda_main:$file" > "$file.main"
python3 -BIS - "$file" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
latest = Path(str(p) + ".main")
def override(file):
    (line,) = [row for row in file.read_text().splitlines() if "if (jobSeed && !jobSeeds)" in row]
    return line
p.write_text(p.read_text().replace(override(p), override(latest)))
latest.unlink()
PY
# Retain #110's split setting for every unit, including the precise RNG.
git -C "$cuda" show "$cuda_base:build.sh" > build.sh.base
git -C "$cuda" show "$cuda_main:build.sh" > build.sh.main
for f in build.sh.base build.sh; do
  sed 's/--split-compile 0 --default-stream/--split-compile $nvccsplit --default-stream/g' "$f" > "$f.split"
done
git merge-file -p build.sh.split build.sh.base.split build.sh.main > build.sh
# Only af3_export.h needs a three-way merge in the featuriser.
cd cpp
file=featurise/af3_export.h
git -C "$cpp" diff --no-ext-diff "$cpp_base" "$cpp_main" -- . ":!$file" | git apply --no-index
git -C "$cpp" show "$cpp_base:$file" > "$file.base"
git -C "$cpp" show "$cpp_main:$file" > "$file.main"
git merge-file "$file" "$file.base" "$file.main"
cd ..
python3 -BIS - <<'PY'
from pathlib import Path
import hashlib
for suffix in ("build.sh.base", "build.sh.main", "build.sh.split", "build.sh.base.split",
               "cpp/featurise/af3_export.h.base", "cpp/featurise/af3_export.h.main"):
    Path(suffix).unlink()
files = [Path("build.sh")]
for root in ("af3","cpp","plm","ef2/src"):
    files.extend(p for p in Path(root).rglob("*") if p.is_file())
manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p}\n" for p in sorted(files, key=str))
if hashlib.sha256(manifest.encode()).hexdigest() != "d9773922327582b8536ee722f657308a321563fcd34f7dc458e109dd1a841b6d":
    raise SystemExit("Unexpected combined source tree")
print(f"Verified {len(files)} build inputs")
PY
bash -n build.sh
