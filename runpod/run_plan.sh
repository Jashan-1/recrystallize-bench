#!/usr/bin/env bash
# The full 95-run matrix (CLAUDE.md §3) on one Runpod GPU. Resumable: finished runs are skipped and a run
# cut off mid-way resumes from its last complete save, so after a pod restart just start it again.
# Runs in the background so closing the browser or SSH session doesn't stop it:
#   nohup bash runpod/run_plan.sh > results/logs/plan.log 2>&1 &
#   tail -f results/logs/plan.log
# Options (environment variables):
#   MICRO_BATCH=8   override every run's micro-batch (default: configs/experiments.yaml); results unchanged
#   FAST_EVAL=0     GSM8K/MMLU at every checkpoint instead of the fast-eval subset (slower)
#   LIST_ONLY=1     print the planned runs and exit
#   ONLY="B3_ B5_ B6_llama"   run only the runs whose id starts with one of these (default: all 95)
#   HF_RESULTS_REPO=user/name  after each run, upload its results to this private HF dataset repo
#   PRUNE_AFTER_UPLOAD=1       then delete that run's local raw_states (the HF copy stays) to fit a small volume
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Pods see every host core (e.g. 64) but get a few vCPUs: numpy/torch would start one thread per host core
# and spin, stalling the CPU-side geometry for minutes. A few threads is plenty for 200 x d matrices.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p results/logs
MICRO_BATCH="${MICRO_BATCH:-}"
EVAL_FLAG=$([ "${FAST_EVAL:-1}" = 1 ] && echo --fast_eval)
ONLY="${ONLY:-}"
want() {  # is $1 selected by ONLY? Either may be the longer prefix, so ONLY=B6_ selects B6_llama too
  [ -z "$ONLY" ] && return 0
  for p in $ONLY; do [[ "$1" == "$p"* || "$p" == "$1"* ]] && return 0; done
  return 1
}
upload() {  # the pod's disk is the only copy until this succeeds; a failed upload warns, it never stops the plan
  [ -n "${HF_RESULTS_REPO:-}" ] || return 0
  hf upload "$HF_RESULTS_REPO" results . --repo-type dataset --private --commit-message "$1" \
    --include "raw_states/$1/*" --include "responses/$1/*" --include "logs/$1.log" \
    --include metrics.csv --include runs.jsonl --include logs/plan.log \
    > /dev/null 2>> results/logs/upload.log || { echo "$(date '+%m-%d %H:%M') WARNING upload failed: $1 (see results/logs/upload.log)"; return; }
  [ "${PRUNE_AFTER_UPLOAD:-0}" = 1 ] && rm -rf "results/raw_states/$1"
}
# Runs only this GPU does come first (if the money runs out, those results are already uploaded); the
# Qwen2.5 blocks Colab also covers in fp16 come last. @key builds that model's on-policy data, which its B6
# half needs; the B4 sweep must precede B4 (it picks B4's learning rates).
PLAN=(D1_ B3_ B5_ @llama B6_llama B1_ B2_ D2_ B4_sweep_ B4_qwen @qwen B6_qwen)

if [ "${LIST_ONLY:-0}" = 1 ]; then
  for p in "${PLAN[@]}"; do
    [[ "$p" == @* ]] && continue
    for r in $(python -m src.train --list "$p"); do want "$r" && echo "$r"; done
  done | tee /dev/stderr | wc -l
  exit
fi

FAILED=()
run() {  # two attempts: a transient failure resumes from the last complete save
  # A broken GPU host fails every run in seconds; stop instead of marking the whole plan FAILED.
  python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null \
    || { echo "$(date '+%m-%d %H:%M') CUDA unavailable before $1: stopping (broken GPU host? recreate the pod)"; exit 3; }
  for attempt in 1 2; do
    if python -m src.train --run "$1" $EVAL_FLAG ${MICRO_BATCH:+--micro_batch_size $MICRO_BATCH} \
         >> "results/logs/$1.log" 2>&1; then
      grep -q 'already finished' "results/logs/$1.log" && return
      echo "$(date '+%m-%d %H:%M') finished $1"
      upload "$1"
      return
    fi
    echo "$(date '+%m-%d %H:%M') attempt $attempt failed: $1"
  done
  # Unattended: log it and move on rather than leave the GPU idle (and billing) until someone looks.
  echo "FAILED $1"; tail -25 "results/logs/$1.log"; FAILED+=("$1")
}

for p in "${PLAN[@]}"; do
  if [[ "$p" == @* ]]; then  # on-policy data: resumes a partial file; a complete one is left as is
    key=${p#@}
    want "B6_$key" || continue
    python -m src.prepare_data --on_policy "$key" > "results/logs/on_policy_$key.log" 2>&1 \
      && echo "$(date '+%m-%d %H:%M') on-policy data ready: $key" \
      || { echo "FAILED on-policy data ($key)"; tail -25 "results/logs/on_policy_$key.log"; }
    continue
  fi
  for r in $(python -m src.train --list "$p"); do want "$r" && run "$r"; done
done
echo "ALL SELECTED RUNS DONE${ONLY:+ (ONLY=$ONLY)}; failed: ${#FAILED[@]} ${FAILED[*]:-}"
