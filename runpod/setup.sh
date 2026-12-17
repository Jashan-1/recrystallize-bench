#!/usr/bin/env bash
# One-time setup on a Runpod GPU pod (Runpod PyTorch template, volume mounted at /workspace).
#   cd /workspace && git clone https://github.com/Jashan-1/recrystallize-bench.git
#   cd recrystallize-bench && export HF_TOKEN=hf_...   # or set HF_TOKEN in the pod's environment variables
#   bash runpod/setup.sh
# Safe to re-run: it pulls the latest code and skips what is already in place.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf}"  # model cache on the volume, so a pod restart doesn't re-download

: "${HF_TOKEN:?HF_TOKEN is not set: export it (or add it to the pod environment variables) and re-run}"

git pull -q --ff-only || echo "git pull skipped (local changes or detached head)"
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

pip install -q -r requirements.txt

# The gated Llama model fails late and confusingly if the token lacks access, so check it up front.
python - <<'EOF'
from transformers import AutoConfig
for m in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "meta-llama/Llama-3.2-1B-Instruct"]:
    AutoConfig.from_pretrained(m)
print("model access OK (incl. gated Llama-3.2-1B-Instruct)")
EOF

python -m pytest -q 2>&1 | tail -1
python -m src.prepare_data > /dev/null && git diff --stat -- data/probes data/eval && echo "probes and eval sets match the frozen copies"
echo "setup done. Next: bash runpod/dry_run.sh"
