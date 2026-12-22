#!/bin/bash
# Submit the pilot (15 runs, three A100 jobs). Each job gets RETRIES standby jobs, which start only if the
# earlier ones fail (some cloud nodes never come up) and skip whatever already finished.
#   bash hpc/submit_pilot.sh            DRY_RUN=1 bash hpc/submit_pilot.sh   # only print
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/submit_lib.sh
submit p3-mixed --modes fp32 fp16-mixed bf16-mixed --seeds 0 1
submit p3-pure  --modes bf16-true bf16-sr bf16-master --seeds 0 1
submit p3-fail  --modes fp16-true bf16-naive fp16-naive --seeds 0
