#!/usr/bin/env bash
# Run several models one after another, unattended (start with nohup; survives logout).
# Waits for a run_model.sh already in progress, then works through the list. Each model's
# progress is in experiments/out/<tag>/run.log; the queue's own log in experiments/out/queue.log.
#   nohup bash experiments/gpu/run_queue.sh > experiments/out/queue.log 2>&1 &
set -uo pipefail
. .venv/bin/activate
while pgrep -u "$USER" -f "run_model.sh" >/dev/null; do sleep 60; done
for spec in "EleutherAI/pythia-410m" "EleutherAI/pythia-1.4b" "EleutherAI/pythia-2.8b" "EleutherAI/pythia-6.9b" "EleutherAI/pythia-1.4b --checkpoints" "EleutherAI/pythia-6.9b --checkpoints"; do
  echo "=== $(date '+%F %H:%M') start $spec"
  bash experiments/gpu/run_model.sh $spec || echo "!!! failed: $spec (continuing)"
  df -h /mnt/scratch | tail -1
done
echo "=== $(date '+%F %H:%M') queue done"
