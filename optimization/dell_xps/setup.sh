#!/usr/bin/env bash
set -euo pipefail
cd /home/jward/code/geneweaver-protein-dna/plans/full-intron-folding/nucleo_native_path_20261216/dell_xps
/usr/bin/python3.12 -m venv .bootstrap
.bootstrap/bin/python -m pip install uv > bootstrap.log 2>&1
.bootstrap/bin/uv --version
.bootstrap/bin/uv lock --python /usr/bin/python3.12
.bootstrap/bin/uv sync --frozen --python /usr/bin/python3.12
.bootstrap/bin/uv pip freeze --python .venv/bin/python > environment.txt
timeout 45s .bootstrap/bin/uv run --frozen --no-sync python smoke.py
