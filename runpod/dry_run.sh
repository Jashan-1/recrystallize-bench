#!/usr/bin/env bash
# Calibrate the full plan on this GPU: 15 training steps of the heaviest configurations, with checkpoints
# at steps 0/6/12 (--fast_eval, as in the real plan). Reports seconds per step, checkpoint eval time,
# peak GPU memory and the micro-batch that fit. On out-of-memory it retries with a smaller micro-batch.
# The effective batch is always 16, so the micro-batch only trades memory for speed, never results.
#   bash runpod/dry_run.sh            # ~30-45 min on an RTX 4090
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Pods see every host core (e.g. 64) but get a few vCPUs: numpy/torch would start one thread per host core
# and spin, stalling the CPU-side geometry for minutes. A few threads is plenty for 200 x d matrices.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p results/logs results/dry_run
RUNS=(
  B1_qwen2.5-0.5b_s0                   # full SFT: most of the plan (B1, B2, half of B6)
  B3_llama3.2-1b_constant_s0           # largest full SFT (gated Llama, 8-bit AdamW)
  B5_qwen3.5-2b_rank64_midblock_s0     # largest QLoRA; also exercises Qwen3.5 multimodal loading
)
before=$(cat results/dry_run/runs.jsonl 2>/dev/null | wc -l)

for r in "${RUNS[@]}"; do
  for mb in "" 8 4 2; do  # "" = the micro-batch from configs/experiments.yaml
    log="results/logs/dry_${r}${mb:+_mb$mb}.log"
    echo "$(date +%H:%M) $r micro-batch ${mb:-config default}"
    if python -m src.train --run "$r" --dry_run --fast_eval ${mb:+--micro_batch_size $mb} > "$log" 2>&1; then
      break
    elif grep -q "OutOfMemoryError\|CUDA out of memory" "$log"; then
      echo "  out of memory, trying a smaller micro-batch"
    else
      echo "  FAILED (not memory):"; tail -15 "$log"; break
    fi
  done
done

echo; echo "== results (this session)"
tail -n +$((before + 1)) results/dry_run/runs.jsonl 2>/dev/null | python -c "$(cat <<'EOF'
import json, sys
for line in sys.stdin:
    r = json.loads(line)
    e = {int(k): v for k, v in r["eval_seconds"].items()}
    print(f"{r['run_id']}: micro-batch {r['config']['micro_batch_size']}, {r['train_seconds_per_step']} s/step, "
          f"eval s at steps 0/6/12: {e.get(0)}/{e.get(6)}/{e.get(12)}, peak {r['peak_vram_gb']} GB on {r['device']}")
EOF
)"
