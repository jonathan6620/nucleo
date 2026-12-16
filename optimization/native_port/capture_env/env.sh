# Separate full-runner environment; keep CUDA visibility controlled by the caller.
CAPTURE_ENV_ROOT=/home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/native_port/capture_env
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/toolchain/env.sh
source /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/cycles/c01/headers/env.sh
export PATH="$CAPTURE_ENV_ROOT/.venv/bin:$PATH"
export PYTHONPATH="$CAPTURE_ENV_ROOT/nucleo_source:$CAPTURE_ENV_ROOT/.."
export NUCLEO_KERNEL_CACHE="$CAPTURE_ENV_ROOT/layernorm_cache"
export TORCH_EXTENSIONS_DIR="$CAPTURE_ENV_ROOT/torch_extensions"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
unset NUCLEO_DATA_ROOT
