#!/usr/bin/env bash
# Once the Pythia queue is done: the OLMo checkpoints, beside the OLMo-2 7B main run (billed by
# the hour, so the GPU should not idle); then a second pass over everything, which skips what is
# done and redoes what failed.
#   nohup bash experiments/gpu/run_queue_olmo2.sh > experiments/out/queue_olmo2.log 2>&1 &
set -uo pipefail
. .venv/bin/activate
for spec in "allenai/OLMo-2-0425-1B --checkpoints" "allenai/OLMo-2-1124-7B --checkpoints"; do
  echo "=== $(date '+%F %H:%M') start $spec"; bash experiments/gpu/run_model.sh $spec || echo "!!! failed: $spec"
done
while pgrep -u "$USER" -f "run_model.sh allenai/OLMo-2-1124-7B$" >/dev/null; do sleep 60; done
for spec in "allenai/OLMo-2-0425-1B" "allenai/OLMo-2-1124-7B" "allenai/OLMo-2-0425-1B --checkpoints" "allenai/OLMo-2-1124-7B --checkpoints"; do
  echo "=== $(date '+%F %H:%M') pass 2 $spec"; bash experiments/gpu/run_model.sh $spec || echo "!!! failed: $spec"
done
echo "=== $(date '+%F %H:%M') olmo queue done"
