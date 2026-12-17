#!/usr/bin/env bash
# The 63-run budget plan. Run from the repo root (the Colab notebook calls it after setup).
# Kept in the repo, not the notebook, so `git pull` in the setup cell delivers every fix.
# The plan. Stops at the first run that fails twice and prints the end of its log.
mkdir -p results/logs
trap 'bash colab/sync.sh push' EXIT  # mirror the latest state however the plan ends
# Micro-batch 2 fits full SFT in a T4's 15 GB (4 ran out of memory on the longest batches); the effective batch stays 16.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() {  # two attempts: a transient failure (e.g. a Drive hiccup) resumes from the last save
  for attempt in 1 2; do
    if python -m src.train --run "$1" --fast_eval --micro_batch_size 2 >> "results/logs/$1.log" 2>&1; then
      grep -q 'already finished' "results/logs/$1.log" || echo "$(date +%H:%M) finished $1"
      return
    fi
    echo "$(date +%H:%M) attempt $attempt failed: $1"
  done
  echo "FAILED $1"; tail -25 "results/logs/$1.log"; exit 1
}
for prefix in B1_ B2_ B4_sweep_ B4_qwen; do
  for r in $(python -m src.train --list $prefix); do run "$r"; done
done
python -m src.prepare_data --on_policy qwen > results/logs/on_policy_qwen.log 2>&1 || { echo 'FAILED on-policy data'; tail -25 results/logs/on_policy_qwen.log; exit 1; }
echo "$(date +%H:%M) on-policy data ready"
for r in $(python -m src.train --list B6_qwen2.5); do run "$r"; done
echo 'ALL 63 RUNS DONE'