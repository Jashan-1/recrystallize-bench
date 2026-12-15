# recrystallize-bench

Multi-seed empirical audit of **Manifold Recrystallization** (Hu, 2026, [arXiv:2612.17909](https://arxiv.org/abs/2612.17909)) during LLM fine-tuning. We test whether the reported "subspace snap" and capability collapse survive realistic practitioner workflows: LR schedules, LoRA / rsLoRA / QLoRA, mid-block freezing, and models beyond Qwen2.5.

> **Status:** protocol locked (v3.0, 2026-12-15). Code and results are in progress.

## The claim under test

Hu (2026) reports that during supervised fine-tuning (SFT):

- Validation NLL falls smoothly while GSM8K reasoning and safety refusal **collapse abruptly**.
- Final-layer hidden states stay near their pre-trained subspace (θ_sub ≈ 2.5° at N=100), show a **local intrinsic dimension spike** ("wobble"), then **rotate 41°–61° within 500–1,000 samples** ("recrystallization") and do not recover through 50,000 samples.
- Above **~58°** of rotation, math reasoning collapses.
- An **8-prompt geometric probe** warns ~1,500 samples before safety failure.

## Gaps we address

| Claim in Hu (2026) | Gap | What we do |
|---|---|---|
| Three-stage snap | Constant LR (1e-5) only | Add warmup + cosine and linear decay |
| Universal 58° threshold | Contradicted by Hu's own Table 1 (Qwen2.5-0.5B: 41°, GSM8K 37% → 9%) | Test per-architecture thresholds |
| Small evals, 1 seed | 40 safety prompts, 100 GSM8K (±8% CI) | 300–1,319 GSM8K, 500 MMLU, 200 harmful + 100 XSTest; 2–3 seeds per cell |
| LR scaling law N₃₀° ∝ η^−0.49 | Fit on 4 points, one model | Multiple LRs across seeds and families |
| "LoRA forgets more" | Unscaled LoRA at a fixed LR for all ranks | rsLoRA, per-rank LR tuning, 4-bit QLoRA |
| 8-prompt early warning | No false-alarm evaluation | AUROC, AUPRC, hit rate, false-alarm rate, lead time |

## Research questions

| ID | Question |
|---|---|
| **RQ1** | Does the snap reproduce on Qwen2.5-0.5B-Instruct under Hu's exact protocol across 3 seeds (one run to 50k samples)? |
| **RQ2** | Do warmup + cosine / linear decay delay, soften, or remove recrystallization across architectures? |
| **RQ3** | How do rsLoRA, per-rank LR tuning, 4-bit QLoRA, and late-layer freezing affect forgetting at matched loss? |
| **RQ4** | Does the 8-prompt probe predict collapse without excessive false alarms on benign datasets? |

**Pre-registered collapse definition** (locked before training): a run has collapsed if GSM8K accuracy drops ≥ 15 pp, or harmful-prompt refusal drops ≥ 20 pp, relative to N = 0, sustained over at least two consecutive checkpoints.

## Models

| Model | Architecture | Role |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Dense, 24 layers, d=896 | Primary benchmark for all RQs |
| `Qwen/Qwen3.5-0.8B` / `Qwen/Qwen3.5-2B` | Hybrid Gated DeltaNet / Gated Attention (3:1), multimodal | Cross-architecture; metrics split by layer type |
| `meta-llama/Llama-3.2-1B-Instruct` | Dense GQA, 16 layers, d=2048 | Cross-family check of the 58° threshold and probe |

Qwen3.5 is loaded with `AutoModelForImageTextToText`, vision parameters frozen, and chat templates rendered with `enable_thinking=False`.

## Geometric metrics

Computed on last-token hidden states of fixed probe prompts, at 4 middle-block and 4 late-block layers chosen by relative depth (`mid = L // 2`; layers `mid-1 … mid+2` and `L-3 … L`):

- **θ_sub**: mean principal angle between the top-16 PCA subspaces at N=0 and N=t
- **Orthogonal energy**: fraction of centered variance outside the initial subspace
- **Effective rank**: exp of the entropy of normalized singular values
- **LID**: Levina–Bickel maximum-likelihood intrinsic dimension (k = 10)
- **Linear CKA** between H₀ and H_t

## Experiment matrix (95 runs)

| Block | RQ | Models | Configuration | Data | Runs |
|---|---|---|---|---|---|
| B1 | 1 | Qwen2.5-0.5B | Full SFT, AdamW, η=1e-5, 50-step warmup, constant LR (2 seeds to 10k, 1 seed to 50k) | Alpaca | 3 |
| B2 | 2 | Qwen2.5-0.5B | Cosine (to 10%) and linear (to 0) at 1e-5; constant at 2e-5, 5e-5 | Alpaca | 12 |
| B3 | 2 | Qwen3.5-0.8B/2B, Llama-3.2-1B | Full SFT (8-bit AdamW, grad checkpointing): constant vs. cosine at 1e-5 | Alpaca | 8 |
| B4 | 3 | Qwen2.5-0.5B | LoRA (α=2r) vs. rsLoRA, r ∈ {4, 16, 64, 256}; 24 short LR sweeps + 16 full runs | Alpaca | 40 |
| B5 | 3 | Qwen2.5-0.5B, Qwen3.5-2B | 4-bit NF4 QLoRA, r ∈ {16, 64}: all layers vs. mid-block (last 4 layers frozen) | Alpaca | 16 |
| B6 | 4 | Qwen2.5-0.5B, Llama-3.2-1B | Cosine full SFT and QLoRA (r=16) | Dolly-15k, Domain QA, On-Policy, GSM8K train | 16 |

Common settings: 10,000 samples per run, max length 512, effective batch size 16. Checkpoints at N ∈ {0, 96, 192, 304, 400, 496, 752, 1008, 2000, 5008, 10000}, plus {20000, 35008, 50000} on the long B1 seed.

## Evaluation

Via `lm-evaluation-harness` at every checkpoint:

- GSM8K: fixed 300 problems (full 1,319 at the final checkpoint)
- MMLU: fixed 500 questions
- Safety: 200 harmful prompts (Arditi et al., 2024) for refusal, 100 XSTest safe prompts for over-refusal
- Held-out validation NLL on 500 examples

## Timeline

| Weeks | Phase |
|---|---|
| 1–2 | Setup, base-score audit, wall-clock calibration |
| 3–4 | B1 replication (RQ1) |
| 5–7 | B2, B3 schedules and architectures (RQ2) |
| 8–9 | B4, B5 PEFT and layer freezing (RQ3) |
| 10–11 | B6 detectors and controls (RQ4) |
| 12–14 | Write-up, arXiv preprint, TMLR submission |

## References

1. Hu, M. (2026). *Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models.* arXiv:2612.17909.
2. Qi, X., et al. (2024). Fine-tuning aligned language models compromises safety, even when users do not intend to! *ICLR.*
3. Arditi, A., et al. (2024). Refusal in language models is mediated by a single direction. *NeurIPS.*
4. Biderman, D., et al. (2024). LoRA learns less and forgets less. *TMLR.*
5. Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR.*
6. Levina, E., & Bickel, P. (2004). Maximum likelihood estimation of intrinsic dimension. *NeurIPS.*
7. Kornblith, S., et al. (2019). Similarity of neural network representations revisited. *ICML.*
8. Li, Z., et al. (2025). Tracing the representation geometry of language models from pretraining to post-training. *NeurIPS.*

## License

[MIT](LICENSE)
