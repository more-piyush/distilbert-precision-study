#!/bin/bash
# Submit the tutorial replication and its extension (51 runs, 18 A100 jobs of at most ~40 minutes), most important first.
# Each job gets RETRIES standby jobs, which start only if the earlier ones fail and skip whatever already finished.
#   bash hpc/submit_tutorial.sh            DRY_RUN=1 bash hpc/submit_tutorial.sh   # only print
set -euo pipefail
cd "$(dirname "$0")/.."
SCRIPT=hpc/tutorial.sbatch NEEDS=data/tutorial/info.json
source hpc/submit_lib.sh

SEEDS="123 0 1 2 3"   # 123 is the tutorial's own seed
# 1. Replication: the tutorial's precision settings, its exact data and training loop
for s in $SEEDS; do submit t-fp32-s$s --modes fp32 --seeds $s; done
for s in $SEEDS; do submit t-mix-s$s --modes fp16-mixed bf16-mixed bf16-naive fp16-naive --seeds $s; done
# 2. Extension: pure 16-bit weights with float32 Adam, and our two fixes for lost updates
for s in $SEEDS; do submit t-ext-s$s --modes bf16-true bf16-sr bf16-master fp16-true --seeds $s; done
# 3. The tutorial's other high-precision runs: float32 with TF32 matrix multiplies, and float64
for s in 123 0 1; do submit t-hi-s$s --modes fp32-tf32 fp64 --seeds $s; done
