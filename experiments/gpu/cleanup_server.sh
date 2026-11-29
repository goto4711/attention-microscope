#!/usr/bin/env bash
# Remove everything this project put on the GPU server: the work folder (code, data samples,
# activations, results, Python environment, model downloads, caches; setup_server.sh keeps
# all of these inside it). Nothing outside the work folder is touched: the account has
# other projects' environments and caches (~/.cache, cda-*), which stay. Run from your home
# folder on the server after the results have been copied back:
#   bash /mnt/scratch/$USER-am/experiments/gpu/cleanup_server.sh
set -euo pipefail
W="/mnt/scratch/$USER-am"
echo "before:"; du -sh "$W" 2>/dev/null || true; df -h / /mnt/scratch | tail -2
cd ~ && rm -rf "$W"
echo "after:"; ls -ld "$W" 2>/dev/null || echo "work folder gone"; df -h / /mnt/scratch | tail -2
