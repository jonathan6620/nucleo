#!/usr/bin/env bash
# Create a clean source tree from pinned git objects. Both clones stay untouched.
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: bash assemble.sh CUDA_CLONE NEW_DIRECTORY [CPP_CLONE]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cuda=$(cd "$1" && pwd)
cpp=$(cd "${3:-$cuda/cpp}" && pwd)
base=a7f89bba789f2253fe94c6c62d4ea469a11970a7
pin=4f98b39fff119ecf6d929cee69d6d3b665650a39
test "$(git -C "$cuda" rev-parse "$base:cpp")" = "$pin"
git -C "$cpp" cat-file -e "$pin^{commit}"
mkdir -- "$2"
dest=$(cd "$2" && pwd)
git -C "$cuda" archive "$base" | tar -xf - -C "$dest"
mkdir -p "$dest/cpp"
git -C "$cpp" archive "$pin" | tar -xf - -C "$dest/cpp"
cd "$dest"
patch -s -p1 -F 0 < "$here/af3.patch"
for file in "$here"/native/af3/{prepare_nucleo.py,nucleo_layout.json,nucleo_conditioning.json,test_prepare_nucleo.py,test_nucleo_draw.cu,test_nucleo_rng.cpp,test_nucleo_jobs.py,src/nucleo*}; do
  relative=${file#"$here/native/"}
  test ! -e "$relative"
  cp "$file" "$relative"
done
bash -n build.sh
printf 'Native sources ready in %s\n' "$dest"
