#!/bin/bash
# One-time setup. Run in a CPU-only Jupyter session (partition 'interactive'), from the code folder:
#   bash hpc/setup.sh
# Creates /scratch/$USER/dl-p3/venv, then downloads and tokenizes IMDb (both splits) and saves DistilBERT.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-/scratch/$USER/dl-p3}
mkdir -p "$WORK"
export UV_CACHE_DIR="$WORK/.uv-cache" UV_PYTHON_INSTALL_DIR="$WORK/.uv-python" HF_HOME="$WORK/.hf"
if ! "$WORK/venv/bin/python" -c "import torch, transformers, datasets, scipy, matplotlib" 2>/dev/null; then
  command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
  rm -rf "$WORK/venv"
  uv venv --python 3.12 "$WORK/venv"
  uv pip install --python "$WORK/venv/bin/python" torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
  uv pip install --python "$WORK/venv/bin/python" -r requirements.txt
fi
"$WORK/venv/bin/python" tests/test_precision.py
[ -f data/imdb/info.json ] || "$WORK/venv/bin/python" prepare_data.py
[ -f data/tutorial/info.json ] || "$WORK/venv/bin/python" prepare_tutorial_data.py
echo "setup done"
