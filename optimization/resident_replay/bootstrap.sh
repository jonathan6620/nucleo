#!/usr/bin/env bash
set -euo pipefail
cd /workspace/nucleo-native-stages
export UV_CACHE_DIR=/opt/replay-uv UV_LINK_MODE=hardlink
if ! command -v uv >/dev/null; then
  python3 -m venv /opt/replay-tools
  /opt/replay-tools/bin/python -m pip install uv==0.9.17
  export PATH=/opt/replay-tools/bin:$PATH
fi
uv venv --system-site-packages --python 3.11 env
uv pip install --python env/bin/python torch==2.7.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python env/bin/python numpy==1.26.4 scipy==1.16.1 optree==0.17.0 cuequivariance==0.9.1 cuequivariance-torch==0.9.1 cuequivariance-ops-cu12==0.9.1 nvidia-ml-py==13.615.71 ninja==1.13.2 packaging==24.1 einops==0.8.1 ml-collections==1.1.0
git clone https://github.com/RNA-Structure-AI-HHMI/nucleo.git upstream
git -C upstream checkout 030a0045a32b4961a38cdaddc690b4726255287a
uv pip freeze --python env/bin/python > export/environment.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > export/gpu.csv
