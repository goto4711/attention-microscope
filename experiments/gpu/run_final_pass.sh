#!/usr/bin/env bash
# Waits until no run_model.sh and no checkpoints.py of ours is running, then a last pass over all
# models: finished steps are skipped, failed ones redone. Then the GPU is free for cleanup.
#   nohup bash experiments/gpu/run_final_pass.sh > experiments/out/final_pass.log 2>&1 &
set -uo pipefail
. .venv/bin/activate
busy() { pgrep -u "$USER" -f "run_model\.sh" >/dev/null || pgrep -u "$USER" -f "bible/checkpoints\.py" >/dev/null; }
while busy; do sleep 60; done
for spec in "EleutherAI/pythia-410m" "EleutherAI/pythia-1.4b --checkpoints" "EleutherAI/pythia-2.8b" "EleutherAI/pythia-6.9b --checkpoints" \
            "allenai/OLMo-2-0425-1B --checkpoints" "allenai/OLMo-2-1124-7B --checkpoints"; do
  echo "=== $(date '+%F %H:%M') final pass $spec"; bash experiments/gpu/run_model.sh $spec || echo "!!! failed: $spec"
done
echo "=== $(date '+%F %H:%M') all done"
