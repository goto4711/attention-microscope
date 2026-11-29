#!/usr/bin/env bash
# OLMo-2 runs, alongside the Pythia queue (the GPU has room for both; billed by the hour).
# Each model is tried twice: a step that failed (e.g. out of GPU memory while the other queue
# peaks) is redone on the second pass, finished steps are skipped.
#   nohup bash experiments/gpu/run_queue_olmo.sh > experiments/out/queue_olmo.log 2>&1 &
set -uo pipefail
. .venv/bin/activate
for pass in 1 2; do
  for spec in "EleutherAI/pythia-2.8b" "allenai/OLMo-2-0425-1B" "allenai/OLMo-2-1124-7B" "allenai/OLMo-2-0425-1B --checkpoints" "allenai/OLMo-2-1124-7B --checkpoints"; do
    echo "=== $(date '+%F %H:%M') pass $pass start $spec"
    bash experiments/gpu/run_model.sh $spec || echo "!!! failed: $spec"
    df -h /mnt/scratch | tail -1
  done
done
echo "=== $(date '+%F %H:%M') olmo queue done"
