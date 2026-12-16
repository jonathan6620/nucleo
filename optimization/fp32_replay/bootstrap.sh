#!/usr/bin/env bash
set -euo pipefail
cd /workspace/nucleo-native-stages
command -v uv >/dev/null
torch_python=""
for candidate in /venv/main/bin/python /opt/venv/bin/python /usr/local/bin/python3 /usr/bin/python3; do
    if [ -x "$candidate" ] && "$candidate" -c 'import torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
        torch_python="$candidate"
        break
    fi
done
[ -n "$torch_python" ] || { echo 'No installed GPU PyTorch interpreter found'; exit 1; }
uv venv --system-site-packages --python "$torch_python" env
env/bin/python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
uv pip install --python env/bin/python scipy==1.16.1 optree==0.17.0 nvidia-ml-py==13.615.71 ninja==1.13.2 packaging==24.1 einops==0.8.1 ml-collections==1.1.0
git clone https://github.com/RNA-Structure-AI-HHMI/nucleo.git upstream
git -C upstream checkout 030a0045a32b4961a38cdaddc690b4726255287a
uv pip freeze --python env/bin/python > export/environment.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > export/gpu.csv
