#!/usr/bin/env bash
# Run the whole analysis for one model on a GPU server (all steps that need only the derived
# samples in data/derived, not the raw corpora). Resumable: a step whose output exists is
# skipped, so after an interruption just run the same command again.
#
#   bash experiments/gpu/run_model.sh EleutherAI/pythia-1.4b [--checkpoints]
#   bash experiments/gpu/run_model.sh allenai/OLMo-2-0425-1B [--checkpoints]   (OLMo-2 via bible/arch.py)
#
# Run from the repository root, inside the environment made by setup_server.sh.
# Outputs: experiments/out/<tag>/ (activations, large) and specimens/*_<tag>_*.json (numbers).
set -euo pipefail
MODEL="$1"; shift || true
CKPT=0; [[ "${1:-}" == "--checkpoints" ]] && CKPT=1
TAG="${MODEL##*/}"
export PYTHONUNBUFFERED=1
# few threads: the probes fit many small models, where more threads only add overhead; also leaves the server to other services (the marking app)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
# keep every cache inside the work folder, so cleanup_server.sh removes it all
export HF_HOME="$PWD/data/hf_cache" XDG_CACHE_HOME="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache/triton" TORCH_HOME="$PWD/.cache/torch"
LOG="experiments/out/${TAG}/run.log"; mkdir -p "experiments/out/${TAG}"
B=experiments/bible; C=experiments/corpora
step() {  # step <output that marks it done> <command...>
  local done="$1"; shift
  if [[ -e "$done" ]]; then echo "skip: $*" | tee -a "$LOG"; return; fi
  echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG"
  "$@" 2>&1 | grep -v -i -E "warning|omp:" | tee -a "$LOG"
}
O="experiments/out/${TAG}"; S="specimens"
step "$O/acts_web.npz"            python3 $B/extract.py --model "$MODEL"
step "$O/acts_web_first.npz"      python3 $B/extract.py --model "$MODEL" --word-pos first
step "$O/acts_web_mean.npz"       python3 $B/extract.py --model "$MODEL" --word-pos mean
step "$O/acts_jntr.npz"           python3 $B/extract.py --model "$MODEL" --varieties jntr
for k in ice-ja-written aapb-howard aapb-eotp ice-in-written ice-in-spoken ice-ja-spoken wpa coraal lince; do
  step "$O/acts_${k}.npz"         python3 $B/extract.py --model "$MODEL" --varieties "$k"
done
step "$S/bible-pair_${TAG}_probes.json"       python3 $B/probe.py --model "$TAG"
step "$S/bible-pair_${TAG}_heads.json"        python3 $B/heads.py --model "$MODEL"
step "$S/bible-pair_${TAG}_controls.json"     python3 $B/controls.py --model "$TAG" --dynamic
step "$S/bible-pair_${TAG}_orthography.json"  python3 $B/orthography.py --model "$TAG"
step "$S/corpora_${TAG}.json"                 python3 $C/compare.py --model "$TAG"
step "$S/corpora_heads_${TAG}.json"           python3 $C/heads_collections.py --model "$MODEL"
step "$S/bible-pair_${TAG}_separation.json"   python3 $B/separation.py --model "$MODEL"
step "$S/bible-pair_${TAG}_separation_english.json"     python3 $B/separation_english.py --model "$MODEL"
step "$S/bible-pair_${TAG}_separation_english_did.json" python3 $B/separation_english.py --model "$MODEL" --construction did
step "$S/bible-pair_${TAG}_patching.json"     python3 $B/patching.py --model "$MODEL" --n 200
step "$S/speech_${TAG}_patching.json"         python3 $B/patching.py --model "$MODEL" --n 100 --sets speech_ja_past speech_ja_progressive speech_aae_habitual_be
step "$S/bible-pair_${TAG}_behaviour.json"    python3 $B/behaviour.py --model "$MODEL" --n 300
step "$S/bible-pair_${TAG}_article.json"      python3 $B/article.py --model "$MODEL" --n 200
if [[ $CKPT == 1 ]]; then
  python3 $B/checkpoints.py --model "$MODEL" --skip-done 2>&1 | grep -v -i -E "warning|omp:" | tee -a "$LOG"
fi
echo "=== $(date +%H:%M:%S) done: $MODEL" | tee -a "$LOG"
