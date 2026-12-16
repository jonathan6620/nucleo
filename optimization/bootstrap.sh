#!/usr/bin/env bash
set -euo pipefail
cd /workspace/nucleo-native-stages
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export UV_CACHE_DIR=/opt/nucleo-runtime/uv-cache UV_LINK_MODE=hardlink
export TMPDIR=/opt/nucleo-runtime/tmp
mkdir -p "$TMPDIR" export/operations /opt/nucleo-runtime
mkdir -p /workspace/toggle117-cp11-delta
ln -sfn /workspace/nucleo-native-stages/inputs /workspace/toggle117-cp11-delta/inputs
for part in env upstream; do ln -sfn "/opt/nucleo-runtime/$part" "$part"; done
command -v uv >/dev/null || python3 -m pip install uv==0.9.17
test -d env || uv venv --python 3.11 /opt/nucleo-runtime/env
test -d upstream/.git || git clone https://github.com/RNA-Structure-AI-HHMI/nucleo.git /opt/nucleo-runtime/upstream
revision=$(python3 -c 'import json; print(json.load(open("upstream.json"))["commit"])')
git -C upstream checkout "$revision"
uv pip install --python env/bin/python torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 setuptools wheel packaging ninja --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python env/bin/python Cython==3.0.12 numpy==1.26.4
uv pip install --python env/bin/python --no-build-isolation -r runtime_requirements.txt
uv pip install --python env/bin/python --no-deps -e upstream
uv pip freeze --python env/bin/python > export/environment.txt
cd upstream
export NUCLEO_WEIGHTS_FILES=nucleo_post_casp.pt
if ! echo "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51  release_data/checkpoints/nucleo_post_casp.pt" | sha256sum -c -; then
  bash scripts/fetch_weights.sh
fi
echo "88a1d8ff7ba7e40632434067745e6cd0446fb154c6deaeb09895a99870d57d51  release_data/checkpoints/nucleo_post_casp.pt" | sha256sum -c -
mkdir -p release_data/ccd_cache
for asset in components.v20240608.cif components.v20240608.cif.rdkit_mol.pkl; do
  test -s "release_data/ccd_cache/$asset" || curl -L --fail --retry 3 --retry-delay 3 "https://af3-dev.tos-cn-beijing.volces.com/release_data/$asset" -o "release_data/ccd_cache/$asset"
done
../env/bin/python tests/test_installation.py
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > /workspace/nucleo-native-stages/export/gpu.csv

cd /workspace/nucleo-native-stages
git clone https://github.com/sokrypton/colabfold-cuda.git native_source
git -C native_source checkout 65305ff4581d8ce48e159741ff84da24a31ff04d
git -C native_source submodule update --init cpp
test "$(git -C native_source/cpp rev-parse HEAD)" = 91cd02173fc13bca227ce3a5d749396fd86a508b
cp manifest.json upstream.json export/
mkdir -p export/operations
cp *.py *.cu bootstrap.sh runtime_requirements.txt manifest.json export/operations/
env/bin/python pipeline.py run
