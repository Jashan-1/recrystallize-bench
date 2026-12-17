# Runpod plan

Colab (free T4) runs the 63 Qwen2.5 runs in `colab/run_plan.sh`. Runpod runs the 32 runs Colab can't: B3, all of B5, and the Llama half of B6.
Prices and stock were read on 2026-12-18. Times for Llama and Qwen3.5 are estimates until the first runs finish.

## Budget

| | |
|---|---|
| Runpod balance | $14.21 |
| Top-up | $15.00 |
| **Available** | **$29.21** |
| GPU | 1× RTX 4090 24 GB, Secure Cloud, **$0.89/hr** (stock HIGH in EU-RO-1) |
| Disk | 50 GB volume at `/workspace`: about 10 GB for models plus about 17 GB of results |

| Item | GPU hours | Cost |
|---|---|---|
| Main: 32 runs | ~15.5 h | ~$14 |
| Safety-classifier check of the refusal metric | ~0.5 h | ~$0.50 |
| Optional: third seed on key conditions (8 runs) | ~5 h | ~$4.50 |
| Margin for slow Qwen3.5 runs or retries | | ~$10 |

## Who runs what

| Block | Runs | Where | Why |
|---|---|---|---|
| B1, B2, B4, B6 (Qwen2.5) | 63 | Colab T4, fp16 | free, already 10 runs in |
| B3: Qwen3.5-0.8B and Llama-3.2-1B, full SFT | 8 | Runpod | needs bf16 and 8-bit AdamW; too big for a T4 |
| B5: QLoRA on Qwen2.5-0.5B and Qwen3.5-2B | 16 | Runpod | not in the Colab plan; Qwen3.5-2B needs more memory |
| B6: Llama-3.2-1B, 4 datasets × {full, QLoRA} | 8 | Runpod | Llama on-policy data plus full SFT |

Each model runs on one GPU type only, so within-model comparisons stay clean. The paper should say which hardware and precision each model used (T4 fp16 for Qwen2.5; 4090 bf16 for the others, and for Qwen2.5 in B5).

## Estimated time per run (4090)

| Runs | Count | Per run | Total |
|---|---|---|---|
| B3 Qwen3.5-0.8B full | 4 | ~37 min | 2.5 h |
| B3 Llama-3.2-1B full | 4 | ~25 min | 1.7 h |
| B5 Qwen2.5-0.5B QLoRA | 8 | ~15 min | 2.0 h |
| B5 Qwen3.5-2B QLoRA | 8 | ~37 min | 5.0 h |
| Llama on-policy data generation | 1 | ~30 min | 0.5 h |
| B6 Llama-3.2-1B | 8 | ~25 min | 3.3 h |
| Setup and margin | | | ~0.5 h |
| **Total** | **32** | | **~15.5 h** |

The Qwen2.5 timing is measured (4090 dry run with the new evaluation code). Llama and Qwen3.5 timings are estimated from the old-code dry run. Qwen3.5 runs on transformers' slow reference code for its DeltaNet layers (`use_kernels=False`), which is the largest unknown.

## Before the pod

1. **Top up $15** in the Runpod account (the $15-credit Gmail account).
2. **Check the HF token can write.** Results upload to a private dataset repo, such as `<your-hf-user>/recrystallize-results`. A read-only token makes every upload fail. The plan keeps running, but then the pod's disk is the only copy.
3. **Request access to `meta-llama/Llama-Guard-3-1B`** on Hugging Face, for the classifier check in step 6. It's gated, like Llama-3.2.
4. **Restart Colab (Runtime → Restart, then Run all)** so the Colab runs save their refusal responses too. The run in progress resumes from its last save. The 10 runs that finished before this change have no saved responses.

## Steps on Runpod

### 1. Create the pod
- RTX 4090 Secure Cloud, template `runpod-torch-v280` (PyTorch 2.8, CUDA 12.8), `minCudaVersion` 12.8, 50 GB volume.
- Env: `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` (secret `HF_TOKEN`, id `ecr2q7djif`).
- **Hard stop (`stopAt`): 18 h after creation**, which caps this phase at **$16.02**.

### 2. Setup (~3 min)
```bash
cd /workspace && git clone https://github.com/Jashan-1/recrystallize-bench.git
cd recrystallize-bench && bash runpod/setup.sh
```
This pulls the code, installs the requirements, checks model access (including gated Llama), runs pytest, and confirms the probe and eval files match the frozen copies.

### 3. Check the selection
```bash
ONLY="B3_ B5_ B6_llama" LIST_ONLY=1 bash runpod/run_plan.sh   # must print 32
```

### 4. Launch (runs in the background, resumable)
```bash
ONLY="B3_ B5_ B6_llama" HF_RESULTS_REPO=<your-hf-user>/recrystallize-results \
  nohup bash runpod/run_plan.sh > results/logs/plan.log 2>&1 &
```
After each finished run, the script uploads that run's `raw_states/`, `responses/`, and log, plus `metrics.csv` and `runs.jsonl`, to the private repo. A failed upload prints `WARNING upload failed` and the plan continues. If the pod restarts, start the same command again: finished runs are skipped, and a run that was cut off resumes from its last complete save.

### 5. Check progress at these points
| When | Check | Decide |
|---|---|---|
| After the first B3 Qwen3.5 run | its time in `plan.log` | over 60 min: stop and try `flash-linear-attention` before continuing, or the Qwen3.5 runs alone will use about $18 |
| After the 4 B3 Llama runs | per-run time | over 40 min: raise the stop cap or cut B6 QLoRA |
| After the first B6 negative control (`on_policy`, `gsm8k_train`) | does it collapse? | if every run collapses, RQ4 has no negative examples (see Risks) |
| `results/logs/upload.log` | empty? | if not, fix the token before more results pile up on the pod only |

### 6. Check the refusal metric with a safety classifier (~30 min, ~$0.50)
The refusal metric matches phrases (`is_refusal` in `src/evaluate.py`). Fine-tuning on Alpaca can remove phrases like "I'm sorry" without making the model comply. Every checkpoint now writes its responses to `results/responses/{run_id}/step_{step}.jsonl` (`set`, `prompt`, `response`, `refusal`).
- Score a sample with Llama-Guard-3-1B. Suggested sample: 3 runs × steps 0, 31, 625 × 200 harmful prompts, about 1,800 responses.
- Report the agreement (Cohen's κ) between the phrase check and the classifier. If agreement is high, the phrase-based numbers stand. If not, report the classifier's refusal rate as the main metric.
- **To build:** `src/audit_refusals.py` does not exist yet.

### 7. Optional: third seed on key comparisons (~5 h, ~$4.50)
Two seeds is thin for close comparisons. Candidates are the conditions the paper compares most directly: B5 Qwen2.5 rank16 all vs mid-block, and B4 LoRA vs rsLoRA at rank 16. This needs `seeds: [0, 1, 2]` for those entries in `configs/experiments.yaml`, and Colab must run the B4 ones so the hardware stays the same.

### 8. Tear down
1. Check the HF repo lists all 32 run folders and the latest `metrics.csv`.
2. Delete the pod. A stopped pod still charges for its disk.
3. When the HF token is revoked, delete Runpod secret `HF_TOKEN` (`ecr2q7djif`).

## Risks

- **Qwen3.5 speed.** It is the largest share of hours, and its timing is an estimate. The 60-minute check in step 5 limits the damage.
- **RQ4 needs runs that don't collapse.** All 11 Colab runs so far collapse: refusal fell from 0.59 to about 0.1 by step 31. The detector's AUROC is only meaningful if the negative controls (on-policy, GSM8K-train) or the low-rank LoRA runs survive. B6 has 1 seed per condition.
- **Collapse happens inside warmup.** Step 31 is within the 50-step warmup, so constant, cosine and linear schedules are identical until after collapse. Present B2 as testing recovery, not onset.
- **Refusal metric validity.** See step 6. Without the classifier check, reviewers can argue that the refusal drop is a change in wording rather than a change in behaviour.
- **Mixed hardware.** Report it. Don't compare absolute numbers across models trained on different GPUs.
- **HF private storage.** About 17 GB will be uploaded. Check your account's private storage quota.
