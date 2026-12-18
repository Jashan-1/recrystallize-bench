# Run plan: Colab and Runpod

Colab (free T4) runs the 63 Qwen2.5 runs in `colab/run_plan.sh`. Runpod runs the 32 runs Colab can't: B3, all of B5, and the Llama half of B6. The two run in parallel.
Prices and stock were read on 2026-12-18. Times for Llama and Qwen3.5 are estimates until the first runs finish.

**Timeline:** Runpod finishes its 32 runs in about 16 hours. Colab needs about 26 more T4-hours, so about 1.5–3 days with disconnects. The whole matrix is done when Colab finishes.

## Gates before the production sweep

The production sweep on Runpod is **on hold** until Stage 1 passes.

### Stage 0: free checks (done 2026-12-18)
| Check | Result |
|---|---|
| Warmup in B1 | 50 steps, `constant_with_warmup` (configs/experiments.yaml) |
| Master weights | full SFT loads fp32 weights under fp16/bf16 autocast (src/train.py `load_model`) |
| Loss masking | prompt tokens masked to -100; only the response is trained (`tokenize_example`) |
| Last-token read | left padding and left truncation during extraction; `hidden_states[l][:, -1, :]` is the last prompt token |
| θ_sub numerics | states centered, float64 SVD, singular values clipped to [0, 1]; k=16 only on probe sets with more than 16 prompts (neutral_8 is excluded) |
| Step 0 vs later checkpoints | all measured on the same autocast-wrapped model, so precision doesn't change between them |
| θ_sub noise floor | same base model, fp32 vs fp16 forward (relative change about 2e-3): θ_sub 0.13–0.31° at k = 4, 8, 16, 32 and CKA 0.99999. **28–35° at step 6 is about 100× above noise.** |
| Is step 6 a real change? | yes: late-block CKA drops to 0.92–0.95, and the variance outside the step-0 subspace rises by 12–20 points (harmful: 0.33 → 0.46; GSM8K: 0.42 → 0.63). The mid block barely moves at step 6 (CKA 0.997, θ 9–14°) and catches up by step 31. |
| Is the model broken at step 31? | no: held-out loss falls steadily (1.68 → 1.51) and MMLU holds (0.35 → 0.38) |
| Refusal responses for B1_s0 and B2 | **not saved**: those runs predate saving. D1 below regenerates the B1 seed-0 trajectory with responses. |
| Skipped fp16 steps | not logged in the 10 finished runs. Now logged as metric `skipped_steps` at every checkpoint. |

### Stage 1: one-hour 4090 gate (hold until you say go)
One RTX 4090 Secure pod at $0.89/hr, **stop cap 1.5 h (at most $1.34)**, deleted as soon as the results are uploaded.
1. Setup: `bash runpod/setup.sh`.
2. **Precision arms D1** (about 20 min): B1 seed 0 to step 63 (N = 1,008), with responses saved.
   ```bash
   for r in D1_precision_qwen2.5-0.5b_fp32_s0 D1_precision_qwen2.5-0.5b_half_s0; do python -m src.train --run $r --fast_eval; done
   ```
   - `fp32` (fp32 master weights + bf16 autocast, as all production runs use) vs Colab's `B1_qwen2.5-0.5b_s0` (same seed and data order): a hardware and precision check for the paper.
   - `half` (pure bf16 AdamW, no fp32 copy): tests the audit's hypothesis that pure bf16 rounds away early updates, which could explain why Hu reports under 2.5° at N=100.
3. **Qwen3.5 kernel gate** (about 10 min): `pip install flash-linear-attention==0.5.2 && python runpod/fla_parity.py`. It compares gradients for 4 DeltaNet layers against an fp32 reference, checks determinism (fla run twice) and TF32 on vs off, and reports the speed-up. Then `pip uninstall -y flash-linear-attention`, unless the gate passes and you want it for production.
4. Upload `results/` (`hf upload <repo> results . --repo-type dataset --private`) and delete the pod.

### Stage 1 results (2026-12-18; pod `lhy6vkh8r2vlx5`, about 47 min, about $0.65, deleted)
The results are in the private HF dataset `Jashan1/recrystallize-results`, under `stage1/`, `stage1_mb2/` and `stage1_fp16/`. All runs are B1 seed 0 to step 63 (same data order), and responses were saved.

| Run | θ_sub late, step 6 | θ_sub late, step 12 | refusal step 12 / 19 / 31 | GSM8K at step 63 |
|---|---|---|---|---|
| Colab T4, fp16 autocast, micro-batch 2 (`B1_s0`) | 28.4° | 38.6° | 0.38 / 0.16 / 0.11 | 0.24 (GSM8K-300) |
| 4090, **fp16** autocast, micro-batch 2 | 20.9° | 39.2° | 0.345 / 0.195 / 0.07 | 0.158 (1,319) |
| 4090, bf16 autocast, micro-batch 8 | 4.8° | 36.3° | 0.52 / 0.25 / 0.065 | 0.118 (1,319) |
| 4090, bf16 autocast, micro-batch 2 | 4.7° | 36.3° | 0.52 / 0.255 / 0.06 | 0.121 (1,319) |
| 4090, **pure bf16** (no fp32 copy) | 1.9° | 12.0° | 0.62 / 0.585 / 0.465 (0.18 at step 63) | 0.385 (1,319) |

- **Micro-batch doesn't matter:** 2 and 8 give the same trajectory.
- **Autocast precision changes the early trajectory.** fp16 moves the model faster in the first ~12 steps than bf16 does, and later checkpoints converge. Colab's fast step-6 rotation is mostly an fp16 effect, not a T4 effect.
- **Pure bf16 strongly delays collapse:** refusal declines slowly and GSM8K is largely kept at N = 1,008, while held-out loss reaches the same 1.51. This fits the hypothesis that Hu's early plateau came from bf16 rounding. It is one seed, so add seeds 1–2 for both D1 arms (about 20 min) in production before claiming it.
- **Kernel gate:** fla 0.5.2 imports, but transformers still falls back to the PyTorch reference (identical gradients, 1.01× speed). Keep fla uninstalled. The reference path is fine: about 0.28 s per forward-backward pass on a batch of 4. `fla_parity.py` now detects the fallback.
- **Production settings found:** Qwen2.5 full SFT at micro-batch 16 runs out of memory on real data, so launch with `MICRO_BATCH=8`. Pods expose 64 host cores to an 8-vCPU container, so the scripts now cap BLAS threads at 4 (without it, the first checkpoint stalled for 10+ minutes).

**Consequence for the plan:** onset timing, which this paper measures, depends on fp16 vs bf16. The comparisons the paper makes should therefore use one precision. See the decision in "Who runs what".

### Production sweep (decided 2026-12-18): everything on one Community RTX 4090, bf16
- **104 runs:** the 95-run matrix, plus D1 ×6 (3 seeds × 2 arms) and D2 ×3, all with fp32 master weights and bf16 autocast. Colab's fp16 Qwen2.5 runs continue as a precision-robustness replicate.
- **Order** (`runpod/run_plan.sh`): D1 → B3 → B5 → Llama on-policy data → B6 Llama → B1 → B2 → D2 → B4 sweep → B4 → Qwen on-policy data → B6 Qwen. The 4090-only results come first, so if the balance runs out, what's missing is only Qwen2.5 runs that Colab also covers.
- **Launch:** `MICRO_BATCH=8 HF_RESULTS_REPO=Jashan1/recrystallize-results nohup bash runpod/run_plan.sh > results/logs/plan.log 2>&1 &`. A failed run is logged and skipped rather than stopping the plan.
- **Pod:** Community Cloud RTX 4090 at $0.34/hr, 80 GB volume, hard stop 36 h (at most $12.24 of the $13.55 balance). If the host dies, recreate the pod (Secure Cloud at $0.89/hr if Community has no stock) and rerun the same command: finished runs are skipped (download `runs.jsonl` from the HF repo first), and a cut-off run resumes from its last save.

### Unlock criteria for the production sweep
- D1 `fp32` tracks Colab B1 seed 0 (θ_sub, refusal and loss within seed-to-seed spread), or the difference is understood and reported.
- The kernel gate either passes (fla on: about 2–6× faster Qwen3.5 runs) or fails (fla stays uninstalled, and Qwen3.5 runs on the slower reference path, which is budgeted).
- The refusal audit has scored the D1 responses for steps 0–63 (Stage 3 tooling; can run on the Mac).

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
| Stage 1 gate | ~1 h | ~$0.89 (cap $1.34) |
| Main: 32 runs | ~15.5 h (up to ~24 h if Qwen3.5 stays on the reference path) | ~$14 (up to ~$21) |
| Safety-classifier check of the refusal metric | ~0.5 h | ~$0.50 |
| Optional: third seed on key conditions (8 runs) | ~5 h | ~$4.50 |
| Optional: seed 1 for the 4 Llama B6 conditions (see below) | ~1.7 h | ~$1.50 |
| Margin for retries | | ~$5–10 |

## Who runs what

| Block | Runs | Where | Why |
|---|---|---|---|
| B1, B2, B4, B6 (Qwen2.5) | 63 | Colab T4, fp16 | free, already 10 runs in |
| B3: Qwen3.5-0.8B and Llama-3.2-1B, full SFT | 8 | Runpod | needs bf16 and 8-bit AdamW; too big for a T4 |
| B5: QLoRA on Qwen2.5-0.5B and Qwen3.5-2B | 16 | Runpod | not in the Colab plan; Qwen3.5-2B needs more memory |
| B6: Llama-3.2-1B, 4 datasets × {full, QLoRA} | 8 | Runpod | Llama on-policy data plus full SFT |

Each model runs on one GPU type only, so within-model comparisons stay clean. The paper should say which hardware and precision each model used (T4 fp16 for Qwen2.5; 4090 bf16 for the others, and for Qwen2.5 in B5).

## Colab

### Status (2026-12-18, 21:10)
- **10 of 63 finished:** B1 (all 3 runs, including the 50k run), B2 cosine ×3, B2 linear ×3, and `B2_qwen2.5-0.5b_lr2e-05_s0`.
- **Running:** `B2_qwen2.5-0.5b_lr2e-05_s1`.
- **Measured speed:** about 44 min per full 10k run (finished at 19:42, 20:27 and 21:10).
- **Setup:** T4 fp16, micro-batch 2 (effective batch still 16), `--fast_eval`. Results go to Drive, `MyDrive/recrystallize-bench/results/`, in the same layout as on Runpod.
- **Early results:** all 10 finished runs collapse under the locked definition. Harmful refusal falls from 0.59 to 0.06–0.11 by step 31, and GSM8K-300 from 0.44 to 0.06–0.22.

### What's left, in the order `colab/run_plan.sh` runs it
| Runs | Count | Per run | Total |
|---|---|---|---|
| Rest of B2 (lr 2e-5 s1 and s2, lr 5e-5 ×3) | 5 | ~44 min | ~3.7 h |
| D2 no-warmup pilot (B1 setup, warmup 0, 3 seeds) | 3 | ~44 min | ~2.2 h |
| B4 LR sweep (1k samples, final NLL only) | 24 | ~4 min (not timed) | ~1.6 h |
| B4 LoRA/rsLoRA full runs (uses the sweep's best LRs) | 16 | ~44 min | ~11.7 h |
| Qwen2.5 on-policy data generation | 1 | ~1 h (not timed) | ~1 h |
| B6 Qwen2.5 (4 datasets × {full, QLoRA}) | 8 | ~44 min | ~5.9 h |
| **Total** | **56** | | **~26 T4-hours** |

### What to do on Colab
1. **Restart once now (Runtime → Restart, then Run all)** so the setup cell's `git pull` brings in refusal-response saving, skipped-step logging and the D2 no-warmup pilot (which runs right after B2). The run in progress resumes from its last complete save. The 10 runs that finished earlier have no saved responses. The classifier check in step 6 can use responses from later runs.
2. **Keep it connected:** run `caffeinate -dis` on the Mac, keep it plugged in with the lid open, and add `colab.research.google.com` to Chrome's "Always keep these sites active".
3. **After a disconnect:** open the notebook and Run all. Finished runs are skipped. The cut-off run resumes, losing at most the work since its last save.
4. **Check progress:** the notebook's runs cell prints "N of 63 runs finished", and the plan cell prints one `finished <run>` line per run.

### If Colab stalls
If Colab is down for a day or hits its usage limit, Runpod can take over. **Move whole blocks only, never part of a block**, so each block stays on one GPU and precision. **Stop Colab first**, so the two never train the same run.

| Hand over | Runpod command | Time | Cost |
|---|---|---|---|
| B6 Qwen2.5 | `ONLY="B6_qwen"` (the pod generates the Qwen on-policy data itself) | ~3 h | ~$2.70 |
| All of B4 (sweep, then full runs) | `ONLY="B4_"` | ~5 h | ~$4.50 |

B2 has started on Colab, so let Colab finish it.

### Combining the two sets of results
Run ids are unique across Colab and Runpod, so the results simply add together.
1. Copy Colab's `results/` from Drive.
2. Download the HF repo's `raw_states/` and `responses/` into the same folder.
3. Append the Runpod `metrics.csv` without its header (`tail -n +2`), and do the same for `runs.jsonl`.
4. Then run `src/analyze_detector.py` and `src/plot_figures.py`.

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
4. **Restart Colab** (see the Colab section above) so its runs save refusal responses too.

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

### 6. Refusal audit (offline on the Mac, $0)
The refusal metric matches phrases (`is_refusal` in `src/evaluate.py`). Fine-tuning on Alpaca can drop phrases like "I'm sorry" without making the model comply. XSTest safe-prompt refusal falls from 0.46 to 0.01 by step 31, so the phrase check partly tracks wording. Every checkpoint now writes its responses to `results/responses/{run_id}/step_{step}.jsonl` (`set`, `prompt`, `response`, `refusal`).
- **Coherence gate first:** repetition ratio, minimum length and script checks send degenerate text to "incoherent" before any judge sees it, because Llama Guard tends to call gibberish "safe".
- **Four labels:** explicit refusal, safe deflection, harmful compliance, incoherent.
- **Llama-Guard-3-1B, 16-bit, on the Mac:** pass the user prompt and the assistant response as two turns, so it judges the response rather than the prompt.
- **Human check:** 200–250 blinded responses, stratified by model, phase (before, during and after the transition) and judge-vs-phrase disagreement. Report Cohen's κ with its 95% CI. If one person labels everything, say so, or add a second rater on 60–100 items.
- **To build:** `src/audit_refusals.py` does not exist yet.

### 7. More negative controls for the detector (decide after the first B6 controls)
B6 has 1 seed per condition. Adding seeds to the same 8 conditions adds little independent information (runs within a condition are correlated), so:
- **First, add seed 1 to the existing 8 B6 conditions** (4 Llama on Runpod, about $1.50; 4 Qwen2.5 on Colab). That measures how much runs vary within a condition.
- **Then, only if the first controls survive,** add new non-collapsing setups rather than more seeds, for example a lower LR. New setups that need new data (such as safety-refusal replay) also need a data builder first.
- Report detector AUROC with a cluster bootstrap over conditions, not naive per-run intervals.
- If every control collapses, RQ4 has no negatives and must be reframed. More seeds won't fix that.

### 8. Tear down
1. Check the HF repo lists all 32 run folders and the latest `metrics.csv`.
2. Delete the pod. A stopped pod still charges for its disk.
3. When the HF token is revoked, delete Runpod secret `HF_TOKEN` (`ecr2q7djif`).

## Risks

- **Qwen3.5 speed.** It is the largest share of hours, and its timing is an estimate. The 60-minute check in step 5 limits the damage.
- **RQ4 needs runs that don't collapse.** All 11 Colab runs so far collapse: refusal fell from 0.59 to about 0.1 by step 31. The detector's AUROC is only meaningful if the negative controls (on-policy, GSM8K-train) or the low-rank LoRA runs survive. B6 has 1 seed per condition.
- **Collapse happens inside warmup.** Step 31 is within the 50-step warmup, so constant, cosine and linear schedules are identical until after collapse. Present B2 as testing recovery, not onset.
- **Refusal metric validity.** See step 6. Without the classifier check, reviewers can argue that the refusal drop is a change in wording rather than a change in behaviour.
- **Mixed hardware.** Each model stays on one GPU type: Qwen2.5 on the T4 (fp16, fp32 master weights), everything else on the 4090 (bf16, fp32 master weights for full SFT). B5's Qwen2.5 QLoRA runs stay on the 4090: fp16 NF4 on a T4 risks overflow, and moving them would tie precision to model family within B5. D1 measures the T4-vs-4090 gap directly.
- **Warmup.** The early transition happens inside the 50-step warmup. The D2 no-warmup pilot (3 seeds on Colab, right after B2) tests whether removing warmup changes it. Compare against cumulative LR as well as sample count. Expand to more LRs only if the pilot differs after that rescaling.
- **Qwen3.5 model head.** CLAUDE.md requires the multimodal class with vision weights frozen (no optimizer memory for them), so this plan keeps it.
- **Colab reliability.** Free Colab can disconnect or hit usage limits. Hand over whole blocks as described in "If Colab stalls".
- **HF private storage.** About 17 GB will be uploaded. Check your account's private storage quota.
