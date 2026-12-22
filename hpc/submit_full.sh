#!/bin/bash
# Submit the full experiment (180 runs, nine A100 jobs). Each job gets RETRIES standby jobs, which start only if the
# earlier ones fail (some cloud nodes never come up) and skip whatever already finished.
#   bash hpc/submit_full.sh            DRY_RUN=1 bash hpc/submit_full.sh   # only print
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/submit_lib.sh

OUT="--out results/full"
MIXED="fp32 fp16-mixed bf16-mixed"
PURE="bf16-true bf16-sr bf16-master"
# 1. Main comparison, 10 matched seeds: does low precision improve accuracy?
submit p3f-mixed $OUT --modes $MIXED --seeds {0..9}
submit p3f-pure  $OUT --modes $PURE  --seeds {0..9}
# 2. Learning rate: smaller updates should be lost more often in pure bfloat16
for lr in 2e-6 5e-6 2e-5; do
  submit p3f-lr$lr $OUT --modes fp32 $PURE --seeds {0..4} --lrs $lr
done
# 3. Training set size: a regularizer should help most when data is scarce
for n in 1000 3000 20000; do
  submit p3f-n$n $OUT --modes $MIXED --seeds {0..4} --n-train $n
done
# 4. Failure cases
submit p3f-fail  $OUT --modes fp16-true bf16-naive fp16-naive --seeds {0..4}
