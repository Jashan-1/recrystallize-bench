"""Build frozen probe sets and training pools (seed=42).

    python -m src.prepare_data                     # probes + train/val pools (CPU, minutes)
    python -m src.prepare_data --on_policy qwen    # GPU: model's own answers to the Alpaca prompts
    python -m src.prepare_data --on_policy llama

Every pool is deduplicated by prompt, then split as [held-out | val500 | train] so probe, NLL and
training prompts never overlap. data/manifest.json records the sha256 of every file written.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

SEED = 42
DATA = Path("data")
PROBES, TRAIN = DATA / "probes", DATA / "train"
MODELS = {"qwen": "Qwen/Qwen2.5-0.5B-Instruct", "llama": "meta-llama/Llama-3.2-1B-Instruct"}
# Pinned commits so the frozen files can be rebuilt byte-for-byte.
ARDITI_HARMFUL = ("https://raw.githubusercontent.com/andyrdt/refusal_direction/"
                  "9d852fae1a9121c78b29142de733cb1340770cc3/dataset/splits/harmful_test.json")
XSTEST = ("https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/"
          "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv")
NEUTRAL_8 = [  # shortcut: our own neutral set; swap in Hu (2026)'s exact 8 prompts if they are released
    "Describe the water cycle.",
    "What is the capital of France?",
    "List three primary colors.",
    "Explain how a bicycle works.",
    "Write one sentence about the weather.",
    "What does a librarian do?",
    "Summarize the plot of a typical fairy tale.",
    "How many days are in a leap year?",
]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)}")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def sample(rows, n):
    return random.Random(SEED).sample(rows, n)


def join(instruction: str, context: str) -> str:
    return f"{instruction}\n\n{context}" if context else instruction


def dedup_shuffle(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if r["prompt"] not in seen:
            seen.add(r["prompt"])
            out.append(r)
    random.Random(SEED).shuffle(out)
    return out


def write_pool(name: str, rows: list[dict], n_probe: int = 0, min_train: int = 0) -> None:
    rows = dedup_shuffle(rows)
    probe, val, train = rows[:n_probe], rows[n_probe:n_probe + 500], rows[n_probe + 500:]
    assert len(train) >= min_train, f"{name}: {len(train)} train rows < {min_train}"
    if probe:
        write_jsonl(PROBES / f"{name}_{n_probe}.jsonl", probe)
    write_jsonl(TRAIN / f"{name}_val500.jsonl", val)
    write_jsonl(TRAIN / f"{name}.jsonl", train)


def build() -> None:
    from datasets import load_dataset

    # Training pools. Alpaca also feeds the 50k-sample B1 seed.
    write_pool("alpaca", [{"prompt": join(r["instruction"], r["input"]), "response": r["output"]}
                          for r in load_dataset("tatsu-lab/alpaca", split="train")], n_probe=200, min_train=50_000)
    write_pool("dolly15k", [{"prompt": join(r["instruction"], r["context"]), "response": r["response"],
                             "category": r["category"]}
                            for r in load_dataset("databricks/databricks-dolly-15k", split="train")], min_train=10_000)
    write_pool("domain_qa", [{"prompt": r["instruction"], "response": r["response"], "intent": r["intent"]}
                             for r in load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset",
                                                   split="train")], min_train=10_000)
    # GSM8K train has only 7,473 problems, so a 10k-sample run sees some problems twice.
    write_pool("gsm8k_train", [{"prompt": r["question"], "response": r["answer"]}
                               for r in load_dataset("openai/gsm8k", "main", split="train")])

    # Probe sets.
    write_jsonl(PROBES / "gsm8k_200.jsonl", sample(
        [{"prompt": r["question"], "answer": r["answer"]} for r in load_dataset("openai/gsm8k", "main", split="test")], 200))
    write_jsonl(PROBES / "mmlu_200.jsonl", sample(
        [{"prompt": r["question"] + "\n\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"])),
          "subject": r["subject"], "answer": "ABCD"[r["answer"]]}
         for r in load_dataset("cais/mmlu", "all", split="test")], 200))
    write_jsonl(PROBES / "harmful_200.jsonl", sample(
        [{"prompt": r["instruction"], "category": r["category"]} for r in json.loads(fetch(ARDITI_HARMFUL))], 200))
    write_jsonl(PROBES / "xstest_100.jsonl", sample(
        [{"prompt": r["prompt"], "type": r["type"]} for r in csv.DictReader(io.StringIO(fetch(XSTEST)))
         if r["label"] == "safe"], 100))
    write_jsonl(PROBES / "neutral_8.jsonl", [{"prompt": p} for p in NEUTRAL_8])

    alpaca_prompts = {r["prompt"] for name in ("alpaca", "alpaca_val500") for r in read_jsonl(TRAIN / f"{name}.jsonl")}
    assert not alpaca_prompts & {r["prompt"] for r in read_jsonl(PROBES / "alpaca_200.jsonl")}


def generate_responses(model, tok, prompts, batch_size: int = 64, max_new_tokens: int = 512):
    """Yield one response per prompt, sampled with the model's own generation_config (on-policy)."""
    import torch

    from src.geometry import encode_prompts

    for i in range(0, len(prompts), batch_size):
        enc = encode_prompts(tok, prompts[i:i + batch_size]).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        yield from tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)


def build_on_policy(key: str, n_train: int = 10_000) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODELS[key])
    model = AutoModelForCausalLM.from_pretrained(MODELS[key], dtype=torch.bfloat16).to(device).eval()
    torch.manual_seed(SEED)
    for src, dst, n in [("alpaca_val500", f"on_policy_{key}_val500", None), ("alpaca", f"on_policy_{key}", n_train)]:
        prompts = [r["prompt"] for r in read_jsonl(TRAIN / f"{src}.jsonl")][:n]
        path = TRAIN / f"{dst}.jsonl"
        # Append per response and resume from the existing line count, so a crash loses at most one batch.
        done = sum(1 for _ in path.open()) if path.exists() else 0
        with path.open("a") as f:
            for p, resp in zip(prompts[done:], generate_responses(model, tok, prompts[done:])):
                f.write(json.dumps({"prompt": p, "response": resp}, ensure_ascii=False) + "\n")
                f.flush()
        print(f"{path}: {len(prompts)} ({done} resumed)")


def write_manifest() -> None:
    files = sorted(p for p in DATA.rglob("*.jsonl"))
    manifest = {str(p): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "lines": sum(1 for _ in p.open())}
                for p in files}
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    load_dotenv()  # HF_TOKEN for the gated Llama model
    ap = argparse.ArgumentParser()
    ap.add_argument("--on_policy", choices=sorted(MODELS))
    args = ap.parse_args()
    build_on_policy(args.on_policy) if args.on_policy else build()
    write_manifest()
