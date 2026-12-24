#!/usr/bin/env bash
# Export the pinned branch or integrate it with the two PRs on CUDA main.
set -euo pipefail
if (( $# < 4 || $# > 5 )) || [[ ! $4 =~ ^(stock|parity|main|main-parity)$ ]] ||
   [[ $# = 5 && ( $4 != main* || ! $5 =~ ^(0460617|f9e9868)$ ) ]]; then
  echo "usage: bash assemble.sh CUDA_CLONE CPP_CLONE NEW_DIRECTORY stock|parity|main|main-parity [0460617|f9e9868]" >&2
  exit 2
fi
cuda=$(cd "$1" && pwd)
cpp=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
kit=$(cd "$here/../.." && pwd)
condition=976bfe4fdee157dfdb4b51368722b9ba7e530db7
features=fccdf8ba28702ed7ba9d815e5e57ae456aafe082
test "$(git -C "$cuda" rev-parse "$condition:cpp")" = "$features"
commit=$condition
pin=$features
trunk=7cddcb313392594bc6686f2dfaa3f1b5d6640446e26ba070ee46d7b7570a8cf2
if [[ $4 = main* ]]; then
  # Preserve the four-argument build used for the original measurements.
  case ${5:-0460617} in
    0460617)
      commit=0460617579ea4c7fcfaf7436e9c177478e65cbea
      pin=fee27fea282a88159f9dcc08751a2a0431b7764d
      reader=readFile ;;
    f9e9868)
      commit=f9e9868a6c211ab871e7e7f7dc689b147d0b81bf
      pin=f31cac8f150515801a4e392961ef977f48f5b66d
      reader=readAlignment ;;
  esac
  cuda_pr=35b3a5955aec056e04c5740c1f5dd07aaaf0997f
  cpp_pr=9b1a7b05baa8e2419dfb9888db8b627d9eb264e9
  cpp_base=8ac497b135794fb0b860f2336f30fd1f2cbb3a20
  test "$(git -C "$cuda" rev-parse "$cuda_pr:cpp")" = "$cpp_pr"
  trunk=91b43722035fdd27105ca0be356d155481ee228ff3ffc70e29985c1f07d373f9
fi
test "$(git -C "$cuda" rev-parse "$commit:cpp")" = "$pin"
git -C "$cpp" cat-file -e "$pin^{commit}"
mkdir -- "$3"
dest=$(cd "$3" && pwd)
git -C "$cuda" archive "$commit" -- build.sh af3 ef2/src plm | tar -xf - -C "$dest"
mkdir "$dest/cpp"
git -C "$cpp" archive "$pin" | tar -xf - -C "$dest/cpp"
cd "$dest"
if [[ $4 = main* ]]; then
  # Keep CUDA main's C++ pin and apply both sets of code changes to it.
  git -C "$cuda" diff "$cuda_pr^" "$cuda_pr" -- af3/src | git apply -
  git -C "$cuda" diff "$condition^" "$condition" -- af3/src | git apply -
  # PR 24 moves query validation. Keep the pinned C++ alignment reader
  # in the one unchanged context line of that hunk (CRLF support in f31cac8).
  git -C "$cpp" diff "$cpp_base" "$cpp_pr" \
    | sed "/^ .*list\.push_back(readFile(trimWs(path)));$/s/readFile(/$reader(/" \
    | git apply --directory=cpp -
  git -C "$cpp" diff "$features^" "$features" -- featurise \
    | git apply --directory=cpp --exclude=cpp/featurise/templates.h -
  # Use the newer atom lookup, preserve stripQuotes and separate auth
  # numbers from insertion codes in the Nucleo template reader.
  git apply --directory=cpp "$here/main-templates.patch"
  if [[ $reader = readAlignment ]]; then
    printf '%s  %s\n' cd92ec6f88a6187be38e301c6c14fed3c8a807a0d7056423bc6d49f3a7acd4f3 cpp/featurise/af3_export.h | sha256sum -c -
  fi
  printf '%s  %s\n' bd0421e3dbfbdf179192b60657d79893a6c0fd14b1763a99d61d9c44c2f08edd cpp/featurise/templates.h \
    942b4ffbe2288953d9e1ec946adfd8644f348bcac7ed34a7fbe642e3bcb43ee1 cpp/featurise/nucleo_cond.h | sha256sum -c -
  if [[ $4 = main-parity ]]; then
    # Main already saves seedGiven0. Omit the two superseded seed hunks.
    awk '/^diff --git / {skip=0} /^@@ -1450,6 \+1477,9 @@ / {skip=1} !skip' "$kit/contribution/pr47/parity.patch" \
      | git apply --exclude=af3/README.md -
    printf '%s  %s\n' bfa1e43f09852829b83fd43ca84f514d4f0428cd7e4836b2d5b6abee52b6f83b af3/src/af3.cu \
      254dd9c0feef198844a670ad8d92e489c82e20b1b0ca9c0dbf849c5fd1862635 build.sh | sha256sum -c -
  fi
  python3 -BIS "$kit/contribution/check_seed_host.py" .
fi
if [[ $4 = parity ]]; then
  # The conditioning branch predates the three lines in PR 47 that restore
  # per-job seeds. Its nvcc command still spells --split-compile 0 literally.
  git apply "$here/seed-prelude.patch"
  sed 's/--split-compile \$nvccsplit/--split-compile 0/g' "$kit/contribution/pr47/parity.patch" \
    | git apply --exclude=af3/README.md -
  python3 -BIS "$kit/contribution/check_seed_host.py" .
  printf '%s  %s\n' 6db63a4fa48537071cfb62c59e390450e951209f0bbaf0116f367da510057075 af3/src/af3.cu \
    dec1ba3854b8176c773f0faa17217115029e105bcac0c85d94c9096bdd611625 build.sh | sha256sum -c -
fi
printf '%s  %s\n' "$trunk" af3/src/trunk.cuh | sha256sum -c -
# Keep the stock build's log and process marker inside this study directory.
sed 's@/tmp/localfold-cuda-build@\$here/log-cuda-build@g' build.sh > build-local.sh
bash -n build-local.sh
printf 'Ready to run bash build-local.sh af3 in %s\n' "$dest"
