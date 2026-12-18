"""Qwen3.5 DeltaNet kernel gate: do flash-linear-attention (fla) gradients match the PyTorch reference?

transformers uses fla automatically whenever `import fla` works, so installing it changes every Qwen3.5 run.
This runs one fixed batch (4 GSM8K test problems with worked answers; always in the repo) forward+backward on Qwen3.5-0.8B per configuration, each in its own process:
  ref        torch path, fp32, no autocast                       ground truth
  torch      torch path, fp32 weights + bf16 autocast            what training does without fla
  fla, fla2  fla path, fp32 weights + bf16 autocast, twice       candidate, and its determinism
  fla_notf32 as fla with TF32 matmuls off
Gate: every checked DeltaNet layer has fla-vs-ref gradient cosine >= 0.99, and fla matches fla2.

On the pod:  pip install flash-linear-attention==0.5.2 && python runpod/fla_parity.py
Without fla installed only ref and torch run (a check of this script, not of the kernel).
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3.5-0.8B"
OUT = Path("results/fla_parity")
CONFIGS = {"ref": ("torch", False, True), "torch": ("torch", True, True),
           "fla": ("fla", True, True), "fla2": ("fla", True, True), "fla_notf32": ("fla", True, False)}
MIN_COS = 0.99


def run_one(name: str) -> None:
    impl, autocast, tf32 = CONFIGS[name]
    if impl == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]  # `import fla` now fails, so transformers falls back to the torch path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from src.evaluate import tokenize_example
    from src.prepare_data import EVAL, read_jsonl

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.float32, use_kernels=False).to(dev)
    tok = AutoTokenizer.from_pretrained(MODEL)
    ex = [tokenize_example(tok, r["prompt"], r["answer"], 512) for r in read_jsonl(EVAL / "gsm8k_test.jsonl")[:4]]
    n = max(len(i) for i, _ in ex)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.tensor([i + [pad] * (n - len(i)) for i, _ in ex], device=dev)
    labels = torch.tensor([l + [-100] * (n - len(l)) for _, l in ex], device=dev)
    mask = (torch.arange(n, device=dev)[None] < torch.tensor([len(i) for i, _ in ex], device=dev)[:, None]).long()

    types = model.config.text_config.layer_types
    linear = [i for i, t in enumerate(types) if t == "linear_attention"]
    check = sorted({linear[0], linear[1], linear[len(linear) // 2], linear[-1]})
    seconds, loss = [], None
    for _ in range(4):  # first pass warms up kernels; the last pass's gradients are kept
        model.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=autocast):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.time() - t0)
    grads = {l: torch.cat([p.grad.flatten().float().cpu() for nm, p in model.named_parameters()
                           if f".layers.{l}.linear_attn." in nm and p.grad is not None]) for l in check}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"grads": grads, "loss": loss.item(), "seconds": sum(seconds[1:]) / 3}, OUT / f"{name}.pt")


def cos(a, b):
    a, b = a.double(), b.double()  # float32 sums over ~10M entries drift past 1.0
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def main() -> int:
    names = ["ref", "torch"] + (["fla", "fla2", "fla_notf32"] if importlib.util.find_spec("fla") else [])
    res = {}
    for name in names:
        print(f"running {name} ...", flush=True)
        p = subprocess.run([sys.executable, __file__, "--one", name], capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"{name} failed:\n{p.stderr[-3000:]}")
        res[name] = torch.load(OUT / f"{name}.pt")
        # `import fla` working is not enough: transformers can still fall back (e.g. kernel/triton mismatch)
        res[name]["fla_loaded"] = "`chunk_gated_delta_rule` is falling back" not in p.stdout + p.stderr
    ref = res["ref"]["grads"]
    summary = {}
    print(f"\n{'config':11s} {'loss':>8s} {'s/iter':>7s} {'fla?':>5s}  grad cosine vs ref per DeltaNet layer")
    for n, r in res.items():
        c = {l: cos(r["grads"][l], ref[l]) for l in ref}
        summary[n] = {"loss": r["loss"], "seconds": r["seconds"], "fla_loaded": r["fla_loaded"], "cos": c}
        print(f"{n:11s} {r['loss']:8.4f} {r['seconds']:7.3f} {str(r['fla_loaded']):>5s}  "
              + "  ".join(f"L{l}: {v:.4f}" for l, v in c.items()))
    if "fla" not in res:
        print("\nfla is not installed: only the reference paths ran. Install flash-linear-attention to test the kernel.")
        return 2
    det = min(cos(res["fla"]["grads"][l], res["fla2"]["grads"][l]) for l in ref)
    ok = res["fla"]["fla_loaded"] and min(summary["fla"]["cos"].values()) >= MIN_COS and det > 0.9999
    summary["fla_vs_fla2_min_cos"] = det
    summary["pass"] = ok
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nfla vs fla2 (determinism) min cosine: {det:.6f}")
    print(f"speed-up fla vs torch: {res['torch']['seconds'] / res['fla']['seconds']:.2f}x")
    print("GATE PASS: fla can be used" if ok else "GATE FAIL: keep flash-linear-attention uninstalled")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", choices=CONFIGS)
    a = ap.parse_args()
    if a.one:
        run_one(a.one)
    else:
        sys.exit(main())
