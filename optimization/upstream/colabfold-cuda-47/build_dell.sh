#!/usr/bin/env bash
# Run in the new directory populated by assemble.sh. Use matching flags throughout.
set -euo pipefail
: "${CUDA_HOME:?CUDA_HOME must point to the CUDA toolkit}"
: "${CXX:?CXX must name the CUDA-compatible host compiler}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
sha256sum --quiet -c manifest.sha256
sha256sum --quiet -c candidate.sha256
mkdir baseline patched
mkdir -p logs results
set -C
host=(-std=c++17 -O2 -ffp-contract=off -pthread)
device=(-ccbin "$CXX" -O1 -std=c++17 -arch=sm_89 --split-compile 2 --default-stream per-thread --use_fast_math)
nice -n 8 "$CXX" "${host[@]}" -c base/cpp/featurise/standalone.cpp -o baseline/standalone.o
# Both variants use the same host and FP8 pair objects.
for dir in base candidate; do
  dest=$PWD/baseline
  if [ "$dir" = candidate ]; then dest=$PWD/patched; fi
  (
    cd "$dir/af3"
    nice -n 8 nvcc "${device[@]}" -c src/af3.cu -o "$dest/af3.o"
    if [ "$dir" = base ]; then
      nice -n 8 nvcc "${device[@]}" -c src/fp8pair.cu -o "$dest/fp8pair.o"
    fi
  )
  nvcc -ccbin "$CXX" -arch=sm_89 "$dest/af3.o" baseline/fp8pair.o baseline/standalone.o \
    -lcublas -lcublasLt -ldl -o "$dest/cf-af3"
  ldd "$dest/cf-af3" > "$dest/ldd.txt"
  if grep -iE 'torch|python|site-packages|not found' "$dest/ldd.txt"; then exit 1; fi
  (cd "$dest" && sha256sum cf-af3 ./*.o > SHA256SUMS)
done
nvcc -ccbin "$CXX" -O2 -std=c++17 -arch=sm_89 --default-stream per-thread --use_fast_math \
  candidate/af3/test_conditioning.cu -lcublas -o patched/test-conditioning
for kernel in split compact; do
  nvcc -ccbin "$CXX" -O2 -std=c++17 -arch=sm_89 --default-stream per-thread --use_fast_math \
    "candidate/af3/test_${kernel}_attention.cu" -lcublas -lcublasLt -ldl -o "patched/test-$kernel"
done
