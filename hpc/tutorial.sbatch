#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
# Arguments are passed straight to tutorial.py. Finished runs are skipped.
set -euo pipefail
WORK=${WORK:-/scratch/$USER/dl-p3}
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
"$WORK/venv/bin/python" -u tutorial.py "$@"
