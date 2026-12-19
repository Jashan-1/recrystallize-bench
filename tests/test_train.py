from collections import Counter
from pathlib import Path

import pytest
import yaml

from src.callbacks import append_rows
from src.train import expand, lora_targets, tuned_lr

RUNS = expand(yaml.safe_load(Path("configs/experiments.yaml").read_text()))


def test_run_matrix_matches_plan():
    blocks = Counter(r["block"] for r in RUNS.values())
    assert dict(blocks) == {"B1": 2, "B1_50k": 1, "B2": 12, "B3": 8, "B4_sweep": 24, "B4": 16, "B5": 16, "B6": 16,
                            "D1_precision": 6, "D2_nowarmup": 3}
    assert sum(1 for rid in RUNS if rid.startswith("B")) == 95
    assert RUNS["D1_precision_qwen2.5-0.5b_half_s0"]["master_weights"] == "half"
    assert RUNS["D2_nowarmup_qwen2.5-0.5b_s1"]["warmup_steps"] == 0
    assert all(r["master_weights"] == "fp32" for rid, r in RUNS.items() if rid.startswith("B"))
    assert RUNS["B1_50k_qwen2.5-0.5b_s2"]["samples"] == 50_000
    b6_qlora = RUNS["B6_llama3.2-1b_qlora_rank16_lr0.0002_on_policy_s0"]
    assert (b6_qlora["method"], b6_qlora["rank"], b6_qlora["schedule"]) == ("qlora", 16, "cosine")


def _meta_model(model_id):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        cfg = transformers.AutoConfig.from_pretrained(model_id)
    except OSError as e:
        pytest.skip(f"config unavailable: {e}")
    cls = (transformers.AutoModelForImageTextToText if "ConditionalGeneration" in cfg.architectures[0]
           else transformers.AutoModelForCausalLM)
    with torch.device("meta"):  # architecture only, no weights
        return cls.from_config(cfg)


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3.5-0.8B"])
def test_lora_targets_text_only_and_midblock(model_id):
    model = _meta_model(model_id)
    all_t, mid_t = lora_targets(model, "all"), lora_targets(model, "midblock")
    assert all_t and not any(s in t for t in all_t for s in ("visual", "vision", "lm_head"))
    assert not any(f"layers.{i}." in t for t in mid_t for i in range(20, 24))
    assert any("layers.19." in t for t in mid_t)
    assert len(mid_t) == len(all_t) * 20 // 24  # every layer has the same set of linears


def test_tuned_lr_picks_lowest_final_nll(tmp_path):
    sweep = {rid: r for rid, r in RUNS.items() if r["block"] == "B4_sweep" and r["method"] == "lora" and r["rank"] == 4}
    nll = {5e-5: 1.9, 1e-4: 1.7, 2e-4: 1.8}
    rows = [{"run_id": rid, "step": 63, "samples": 1008, "probe": "", "layer": "", "metric": "nll", "value": nll[r["lr"]]}
            for rid, r in sweep.items()]
    append_rows(tmp_path / "metrics.csv", rows)
    target = next(r for r in RUNS.values() if r["block"] == "B4" and r["method"] == "lora" and r["rank"] == 4)
    assert tuned_lr(target, RUNS, tmp_path) == 1e-4
    assert all(r["eval"] == "nll_final" for r in sweep.values()) and target["eval"] == "full"


def test_b5_qwen35_2b_micro_batch_pinned_without_changing_ids():
    runs = expand(yaml.safe_load(Path("configs/experiments.yaml").read_text()))
    assert runs["B5_qwen3.5-2b_rank64_midblock_s1"]["micro_batch_size"] == 4
    assert runs["B5_qwen2.5-0.5b_rank64_midblock_s1"]["micro_batch_size"] == 16


def test_b6_llama_full_uses_b3_memory_recipe_without_changing_ids():
    runs = expand(yaml.safe_load(Path("configs/experiments.yaml").read_text()))
    full = runs["B6_llama3.2-1b_full_dolly15k_s0"]
    assert (full["optim"], full["gradient_checkpointing"], full["micro_batch_size"]) == ("adamw_bnb_8bit", True, 4)
    assert runs["B6_llama3.2-1b_qlora_rank16_lr0.0002_dolly15k_s0"]["optim"] == "adamw_torch"
    assert runs["B6_qwen2.5-0.5b_full_dolly15k_s0"]["optim"] == "adamw_torch"
