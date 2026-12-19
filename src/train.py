"""Run one experiment from configs/experiments.yaml.

    python -m src.train --list B2                  # run IDs with this prefix
    python -m src.train --run B1_qwen2.5-0.5b_s0   # full run; skipped if already in results/runs.jsonl
    python -m src.train --run B3_qwen3.5-0.8b_constant_s0 --dry_run   # 15 steps, timing + peak VRAM
"""

import argparse
import csv
import itertools
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from dotenv import load_dotenv
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

from src.callbacks import GeometryEvalCallback, append_rows, checkpoint_steps, last_complete_save
from src.evaluate import heldout_nll, tokenize_example
from src.geometry import get_num_hidden_layers
from src.prepare_data import TRAIN, read_jsonl

SCHEDULES = {"constant": ("constant_with_warmup", {}),
             "cosine": ("cosine_with_min_lr", {"min_lr_rate": 0.1}),
             "linear": ("linear", {})}
DRY_RUN_STEPS = 15
# T4/P100 (compute capability < 8) have no native bf16: train with fp16 autocast + loss scaling there.
NATIVE_BF16 = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8
HALF = torch.bfloat16 if NATIVE_BF16 else torch.float16


def _token(key, value) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    return value if isinstance(value, str) else f"{key}{value:g}"


def expand(cfg: dict) -> dict[str, dict]:
    """All runs as {run_id: resolved config}. IDs read block_model_<grid choices>_s<seed>."""
    runs = {}
    for block, spec in cfg["blocks"].items():
        grid = spec.get("grid", {})
        for combo in itertools.product(*grid.values()):
            run, tokens = {**cfg["defaults"], **spec.get("base", {})}, []
            for key, value in zip(grid, combo):
                items = value if isinstance(value, dict) else {key: value}
                run.update(items)
                tokens += [_token(k, v) for k, v in items.items() if k not in ("model", "micro_batch_size")]
            for o in spec.get("overrides", []):  # settings for matching runs, kept out of the run id
                if all(run.get(k) == v for k, v in o["match"].items()):
                    run.update(o["set"])
            for seed in spec.get("seeds", [0]):
                run_id = "_".join([block, run["model"], *filter(None, tokens), f"s{seed}"])
                assert run_id not in runs, f"duplicate run id {run_id}"
                runs[run_id] = {**run, "seed": seed, "model_id": cfg["models"][run["model"]], "block": block}
    return runs


def dataset_name(run: dict) -> str:
    if run["dataset"] == "on_policy":
        return "on_policy_llama" if "llama" in run["model"] else "on_policy_qwen"
    return run["dataset"]


def tuned_lr(run: dict, runs: dict, results: Path) -> float:
    """LR of the sweep run (same method and rank) with the lowest held-out NLL at its last checkpoint."""
    sweep = {rid: r for rid, r in runs.items() if r["block"] == run["lr"]["tuned_from"]
             and r["method"] == run["method"] and r["rank"] == run["rank"]}
    final = {}
    with (results / "metrics.csv").open() as f:
        for row in csv.DictReader(f):
            if row["run_id"] in sweep and row["metric"] == "nll":
                final[row["run_id"]] = max(final.get(row["run_id"], (-1, 0.0)), (int(row["step"]), float(row["value"])))
    missing = sorted(set(sweep) - set(final))
    if missing:
        raise SystemExit(f"Run the LR sweep first; missing: {missing}")
    return sweep[min(final, key=lambda rid: final[rid][1])]["lr"]


def lora_targets(model, layers: str) -> list[str]:
    """Text-only nn.Linear module names (never vision or lm_head); midblock drops the last 4 LM layers."""
    n = get_num_hidden_layers(model)
    frozen = tuple(f"layers.{i}." for i in range(n - 4, n))
    return [name for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear)
            and not any(s in name for s in ("visual", "vision", "lm_head"))
            and not (layers == "midblock" and any(f in name + "." for f in frozen))]


def load_model(run: dict):
    mid = run["model_id"]
    arch = AutoConfig.from_pretrained(mid).architectures[0]
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in arch or "Qwen3_5" in arch else AutoModelForCausalLM
    # Full SFT keeps fp32 master weights under half-precision autocast: pure-bf16 weights would round
    # away most 1e-5-sized updates. Adapter methods train fp32 adapters on a frozen half/4-bit base.
    # use_kernels=False: the hub "fla" kernel for Qwen3.5 DeltaNet needs a newer triton than torch 2.8 ships.
    fp32_master = run["method"] == "full" and run["master_weights"] == "fp32"
    assert run["master_weights"] == "fp32" or NATIVE_BF16, "pure-half training needs a bf16 GPU (fp16 can't unscale)"
    kw = {"dtype": torch.float32 if fp32_master else HALF, "use_kernels": False}
    if run["method"] == "qlora":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=HALF,
                                                       bnb_4bit_use_double_quant=True)
    model = cls.from_pretrained(mid, **kw)
    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "right"  # training batches; encode_prompts switches to left for generation and probes
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for name, p in model.named_parameters():
        if "visual" in name or "vision" in name:
            p.requires_grad = False
    if run["method"] != "full":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if run["method"] == "qlora":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=run["gradient_checkpointing"],
                                                    gradient_checkpointing_kwargs={"use_reentrant": False})
        r = run["rank"]
        model = get_peft_model(model, LoraConfig(
            r=r, lora_alpha=run["alpha_per_rank"] * r, use_rslora=run["method"] == "rslora", lora_dropout=0.0,
            target_modules=lora_targets(model, run["layers"]), task_type="CAUSAL_LM"))
    return model, tok


def train(run_id: str, run: dict, runs: dict, dry_run: bool, fast_eval: bool) -> None:
    results = Path("results/dry_run" if dry_run else "results")
    if dry_run:
        run_id += "_dry"
    elif (results / "runs.jsonl").exists() and any(
            json.loads(line)["run_id"] == run_id for line in (results / "runs.jsonl").open()):
        print(f"{run_id}: already finished, skipping")
        return
    if isinstance(run["lr"], dict):
        run["lr"] = tuned_lr(run, runs, Path("results"))
    max_steps = DRY_RUN_STEPS if dry_run else math.ceil(run["samples"] / run["batch_size"])
    accum, rem = divmod(run["batch_size"], run["micro_batch_size"])
    assert rem == 0, "batch_size must be a multiple of micro_batch_size"

    set_seed(run["seed"])  # before model load so LoRA init is seeded too
    model, tok = load_model(run)
    # A pool smaller than max_steps * batch_size (GSM8K train) is cycled for extra epochs by the Trainer.
    rows = read_jsonl(TRAIN / f"{dataset_name(run)}.jsonl")[:max_steps * run["batch_size"]]
    data = [dict(zip(("input_ids", "labels"), tokenize_example(tok, r["prompt"], r["response"], run["max_length"])))
            for r in rows]
    out_dir = results / "trainer" / run_id
    resume = None if dry_run else last_complete_save(out_dir)
    if resume:
        print(f"{run_id}: resuming from {resume}")
    cb = GeometryEvalCallback(tok, run_id, dataset_name(run), run["batch_size"], fast_eval, results,
                              resume=resume is not None)
    nll_only = run["eval"] == "nll_final"  # LR-sweep runs: only the final held-out NLL is used, to pick the LR
    schedule, schedule_kw = SCHEDULES[run["schedule"]]
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(out_dir), max_steps=max_steps,
        per_device_train_batch_size=run["micro_batch_size"], gradient_accumulation_steps=accum,
        learning_rate=run["lr"], lr_scheduler_type=schedule, lr_scheduler_kwargs=schedule_kw,
        warmup_steps=run["warmup_steps"], optim=run["optim"], weight_decay=0.0,
        bf16=cuda and NATIVE_BF16, fp16=cuda and not NATIVE_BF16,
        gradient_checkpointing=run["gradient_checkpointing"] and run["method"] != "qlora",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=run["seed"], data_seed=run["seed"], logging_steps=25, report_to=[],
        save_strategy="no")  # mid-run saves are requested by the callback at SAVE_STEPS

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    Trainer(model=model, args=args, train_dataset=data, callbacks=[] if nll_only else [cb],
            data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train(
        resume_from_checkpoint=resume)
    if nll_only:
        t1 = time.time()
        model.eval()
        nll = heldout_nll(model, tok, cb.data["val"])
        cb.eval_seconds[max_steps] = time.time() - t1
        append_rows(results / "metrics.csv", [{"run_id": run_id, "step": max_steps,
                                               "samples": max_steps * run["batch_size"], "probe": "",
                                               "layer": "", "metric": "nll", "value": nll}])
    wall = time.time() - t0
    eval_total = sum(cb.eval_seconds.values())
    summary = {"run_id": run_id, "config": run, "max_steps": max_steps, "wall_seconds": round(wall, 1),
               "train_seconds_per_step": round((wall - eval_total) / max_steps, 3),
               "eval_seconds": {s: round(v, 1) for s, v in cb.eval_seconds.items()},
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
               "device": torch.cuda.get_device_name() if torch.cuda.is_available() else str(model.device)}
    if dry_run and not fast_eval and 6 in cb.eval_seconds:
        # Every checkpoint is heavy without --fast_eval; the last one adds full GSM8K-1319.
        e = cb.eval_seconds
        steps = math.ceil(run["samples"] / run["batch_size"])
        summary["estimated_full_run_minutes"] = round(
            (summary["train_seconds_per_step"] * steps + e[6] * (len(checkpoint_steps(steps)) - 1) + e[12]) / 60, 1)
    shutil.rmtree(out_dir, ignore_errors=True)  # saves only exist to survive a disconnect
    with (results / "runs.jsonl").open("a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    load_dotenv()  # HF_TOKEN for gated Llama
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--list", nargs="?", const="", metavar="PREFIX")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--fast_eval", action="store_true")
    ap.add_argument("--micro_batch_size", type=int, help="cap to fit memory; effective batch stays 16")
    ap.add_argument("--config", default="configs/experiments.yaml")
    args = ap.parse_args()
    runs = expand(yaml.safe_load(Path(args.config).read_text()))
    if args.list is not None:
        print("\n".join(r for r in runs if r.startswith(args.list)))
        return
    if args.run not in runs:
        ap.error(f"unknown --run {args.run!r}; see --list")
    run = dict(runs[args.run])
    if args.micro_batch_size:
        run["micro_batch_size"] = min(run["micro_batch_size"], args.micro_batch_size)  # a cap: never above the config
    train(args.run, run, runs, args.dry_run, args.fast_eval)


if __name__ == "__main__":
    main()
