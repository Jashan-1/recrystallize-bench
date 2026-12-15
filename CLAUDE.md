# CLAUDE.md — Manifold Recrystallization Empirical Audit (`mr_audit`)

## 1. Project Mission & Scientific Scope
We are executing a multi-seed empirical stress-test of *Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models* (Hu, Dec 2026, arXiv:2612.17909), targeting **Transactions on Machine Learning Research (TMLR)** (12-page main text limit, double-blind OpenReview).

- **Phenomenon Under Test:** During SFT, validation NLL falls smoothly while pre-existing capabilities (GSM8K reasoning, safety refusal) abruptly collapse when final-layer hidden states rotate by $\theta_{\text{sub}} \approx 41^\circ\text{--}61^\circ$ within 500–1,000 samples (preceded by a Local Intrinsic Dimension spike) and fail to recover through 50,000 samples.
- **Four Research Questions:**
  1. **RQ1 (Replication):** 3-seed replication on `Qwen/Qwen2.5-0.5B-Instruct` under Hu's exact constant-LR setup (`lr=1e-5`, 50-step warmup, Alpaca), including **one full 50,000-sample seed** (the other 2 seeds run to 10,000 samples).
  2. **RQ2 (Schedules & Architectures):** Warmup + cosine (to 10%) and linear (to 0) LR decay, LR scaling (`1e-5, 2e-5, 5e-5`), and cross-architecture testing on `Qwen/Qwen3.5-0.8B` (or `Qwen/Qwen3.5-2B`) and `meta-llama/Llama-3.2-1B-Instruct`.
  3. **RQ3 (PEFT & Late-Layer Freezing):** Fair comparison of LoRA ($\alpha=2r$), rsLoRA ($\alpha=2r\sqrt{r}$), per-rank LR tuning (`{5e-5, 1e-4, 2e-4}` at $N=1,000$), 4-bit NF4 QLoRA, and **Mid-Block QLoRA** (freezing the last 4 language-model layers while measuring both middle and late blocks).
  4. **RQ4 (Early-Warning Detector):** ROC/PR (`AUROC`, `AUPRC`), hit rate, false-alarm rate, and median lead time of the 8-prompt probe ($\theta_{\text{sub}}$ and $\theta_{\text{sub}} + \Delta\text{LID}$) against refusal and NLL baselines across off-policy (`Alpaca`, `Dolly-15k`, `Domain QA`) and negative-control (`On-Policy`, `GSM8K Train`) datasets.

---

## 2. Hard Technical Rules & Anti-Bug Guardrails (MANDATORY)
Every file you generate MUST obey these rules without exception:

1. **Valid Model IDs & Multimodal Loading (`Qwen3.5`):**
   - `Qwen3.5-0.6B` and `Qwen3.5-3B` DO NOT EXIST. Use `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen3.5-0.8B` (or `Qwen/Qwen3.5-2B`), and `meta-llama/Llama-3.2-1B-Instruct`.
   - `Qwen3.5` models are native multimodal (`image-text-to-text`, hidden size `1024`, 24 layers arranged as `6 × [3 × Gated DeltaNet + 1 × Gated Attention]`).
   - Load `Qwen3.5` via `AutoModelForImageTextToText` (check `"ConditionalGeneration" in cfg.architectures[0] or "Qwen3_5" in cfg.architectures[0]`).
   - **Freeze Vision Parameters:** Immediately iterate over `model.named_parameters()` and set `param.requires_grad = False` whenever `"visual"` or `"vision"` is in `name` so AdamW allocates zero optimizer memory for vision weights.
   - **Text-Only LoRA Targets:** NEVER pass `target_modules="all-linear"` on `Qwen3.5` (it attaches adapters to vision layers). Inspect `model.named_modules()` for `nn.Linear` excluding `"visual"`, `"vision"`, and `"lm_head"` (capturing both Gated DeltaNet `in_proj`/`out_proj` and Gated Attention `q_proj`/`k_proj`/`v_proj`/`o_proj` + MLP layers). For Mid-Block QLoRA (`B5`), pass explicit module path lists excluding the last 4 language-model layers (`layers.{n_layers - 4}` .. `layers.{n_layers - 1}`).
   - **Disable Thinking Tokens:** Always pass `enable_thinking=False` inside `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=False)` with a `TypeError` fallback for `Qwen2.5` and `Llama-3.2`.

2. **Depth-Relative Probe Layers & Architecture Breakdown:**
   - Never hardcode negative layer indices like `(-12, -11, -10, -9)`. Compute `n_layers` from `model.config.text_config.num_hidden_layers` (if `text_config` exists) else `model.config.num_hidden_layers`.
   - Probe 4 middle-block layers + 4 late-block layers via:

     ```python
     def probe_layers(n_layers: int) -> tuple[int, ...]:
         mid = n_layers // 2
         return tuple(range(mid - 1, mid + 3)) + tuple(range(n_layers - 3, n_layers + 1))
     ```

   - Assert `len(outputs.hidden_states) == n_layers + 1` once per model at startup.
   - For `Qwen3.5`, log $\theta_{\text{sub}}$ both averaged across the 4 late layers AND broken down separately for Gated DeltaNet layers vs. Gated Attention layers.

3. **Left Padding + Left Truncation:**
   - During hidden-state extraction, set BOTH `tokenizer.padding_side = "left"` AND `tokenizer.truncation_side = "left"` (restoring original values afterward). If `truncation_side` stays `"right"`, long prompts lose their final chat-template tokens and `hidden_states[l][:, -1, :]` reads a truncated mid-sentence token.

4. **Numerical Stability in Geometry (`src/geometry.py`):**
   - Always mean-center `H` (`Hc = H - H.mean(axis=0, keepdims=True)`) before SVD in `top_k_basis`, `orthogonal_energy`, `effective_rank`, and `linear_cka`.
   - In Levina–Bickel `lid_mle`, clamp distances and ratios with `eps = 1e-8` (`ratios = np.maximum(T[:, -1:] / T[:, :-1], 1.0 + eps)`) to prevent `log(1.0) = 0` division-by-zero when collapsed models emit identical states.

5. **Exact Checkpoint Schedule & Pre-Registered Collapse Definition:**
   - Effective batch size = 16, `max_seq_length = 512`.
   - Standard 10k-sample run (625 steps) checkpoints at steps: `[0, 6, 12, 19, 25, 31, 47, 63, 125, 313, 625]` (N = `[0, 96, 192, 304, 400, 496, 752, 1008, 2000, 5008, 10000]`).
   - 50k-sample B1 run (3,125 steps) adds steps: `[1250, 2188, 3125]` (N = `[20000, 35008, 50000]`).
   - **Collapse Definition (Locked):** A run collapses iff GSM8K drops by $\ge 15$ percentage points OR harmful refusal rate drops by $\ge 20$ percentage points relative to step 0, sustained for $\ge 2$ consecutive checkpoints.

---

## 3. Repository Structure & Execution Matrix (95 Runs Total)
Build the codebase in this exact directory structure:

```plaintext
mr_audit/
├── CLAUDE.md
├── configs/
│   └── experiments.yaml     # Blocks B1–B6 (71 full runs + 24 short 1k-sample LR sweeps)
├── data/
│   ├── probes/              # Frozen JSONLs: alpaca_200, gsm8k_200, mmlu_200, harmful_200, xstest_100, neutral_8
│   └── train/               # alpaca, dolly15k, domain_qa, on_policy_qwen, on_policy_llama, gsm8k_train
├── src/
│   ├── prepare_data.py      # Deterministic dataset builder & on-policy generator (seed=42)
│   ├── geometry.py          # Verified probe_layers, extract_last_token_states, SVD, LID, eff_rank, CKA
│   ├── evaluate.py          # GSM8K (300/1319), MMLU (500), HarmBench/AdvBench (200), XSTest (100), NLL (500)
│   ├── callbacks.py         # HF TrainerCallback saving .npy hidden states & flushing results/metrics.csv
│   ├── train.py             # CLI runner: Full SFT, 8-bit AdamW, LoRA, rsLoRA, QLoRA, Mid-Block Freeze, --dry_run
│   ├── analyze_detector.py  # AUROC, AUPRC, FPR, lead time, and k in {8, 16, 32} / N in {8, 50, 200} ablations
│   └── plot_figures.py      # Publication figures 1–5 from results/metrics.csv
├── tests/
│   └── test_geometry.py     # Pytest suite: 50-deg synthetic rotation, LID duplicate safety, left-truncation check
└── results/
    ├── raw_states/          # {run_id}/step_{step}/layer_{l}.npy
    ├── metrics.csv          # Master append-only log (flushed on every checkpoint)
    └── figures/
```

### Run Matrix Summary
- **B1 (3 runs):** Qwen2.5-0.5B-Instruct, Full SFT, `lr=1e-5`, 50-step warmup, constant LR, Alpaca (2 seeds to 10k + 1 seed to 50k).
- **B2 (12 runs):** Qwen2.5-0.5B-Instruct, Full SFT, Alpaca, 3 seeds × {cosine to 10% @ 1e-5, linear to 0 @ 1e-5, constant @ 2e-5, constant @ 5e-5}.
- **B3 (8 runs):** Qwen3.5-0.8B (or 2B) & Llama-3.2-1B-Instruct, Full SFT (8-bit AdamW + grad ckpt, vision frozen), Alpaca, 2 seeds × {constant @ 1e-5, cosine @ 1e-5}.
- **B4 (24 short + 16 full = 40 runs):** Qwen2.5-0.5B-Instruct, LoRA ($\alpha=2r$) vs. rsLoRA ($\alpha=2r\sqrt{r}$), $r \in \{4, 16, 64, 256\}$ (24 1k-sample LR sweeps over {5e-5, 1e-4, 2e-4} + 16 10k-sample 2-seed runs).
- **B5 (16 runs):** Qwen2.5-0.5B-Instruct & Qwen3.5-2B, 4-bit NF4 QLoRA ($r \in \{16, 64\}$), 2 seeds × {all LM linear layers, mid-block only (last 4 LM layers frozen)}.
- **B6 (16 runs):** Qwen2.5-0.5B-Instruct & Llama-3.2-1B-Instruct, Cosine Full SFT & QLoRA ($r=16$), 2 seeds × {Dolly-15k, Domain QA, On-Policy Control, GSM8K Train}.

---

## 4. Implementation Workflow for Coding Agent
Build and test one module at a time in this exact order:

1. **Build `src/geometry.py` + `tests/test_geometry.py`:** Implement all geometric functions and run pytest verifying: (a) synthetic 16D subspace rotated by $50.0^\circ$ recovers $50.0^\circ \pm 0.1^\circ$, (b) `lid_mle` does not produce NaN/Inf when duplicate rows exist, and (c) `tok.truncation_side == "left"` preserves the final token on a 600-token input.
2. **Build `src/prepare_data.py`:** Generate and freeze `data/probes/*.jsonl` (seed=42).
3. **Build `src/evaluate.py` + `src/callbacks.py`:** Implement checkpoint evaluation and atomic CSV flushing. Include `--fast_eval` mode (runs hidden-state extraction + NLL + 200-prompt refusal at all 11 checkpoints, and GSM8K-300 / MMLU-500 at `[0, 31, 63, 125, 313, 625]` plus full GSM8K-1319 at step 625) so training wall-clock time is calibrated accurately in Week 2.
4. **Build `src/train.py` + `configs/experiments.yaml`:** Support all 6 blocks plus `--dry_run` (runs 15 steps on dummy data with checkpointing at steps `[0, 6, 12]` and prints wall-clock timing + peak VRAM).
5. **Build `src/analyze_detector.py` + `src/plot_figures.py`:** Implement ROC/PR detector evaluation, lead-time calculation, and publication-grade plots.
