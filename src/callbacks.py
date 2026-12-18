"""TrainerCallback: at each scheduled step, save probe hidden states, compute geometry vs. step 0,
run capability evals, and append everything to results/metrics.csv in long format."""

import csv
import io
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from transformers import TrainerCallback

from src.evaluate import evaluate_checkpoint
from src.geometry import (effective_rank, extract_last_token_states, layer_type_groups, lid_mle, linear_cka,
                          mean_principal_angle, orthogonal_energy, probe_layers, get_num_hidden_layers, top_k_basis)
from src.prepare_data import EVAL, PROBES, TRAIN, read_jsonl, write_jsonl

STEPS = [0, 6, 12, 19, 25, 31, 47, 63, 125, 313, 625, 1250, 2188, 3125]
FAST_HEAVY_STEPS = {0, 31, 63, 125, 313, 625, 1250, 2188, 3125}
# Mid-run saves (model + optimizer + scheduler + RNG) so a disconnect resumes instead of restarting.
# Few saves: a full-SFT save is ~6 GB and every one is written to Google Drive.
SAVE_STEPS = {125, 313, 1250, 2188}
COMPLETE = "COMPLETE"
PROBE_SETS = ["alpaca_200", "gsm8k_200", "mmlu_200", "harmful_200", "neutral_8"]
SUBSPACE_K, LID_K = 16, 10
FIELDS = ["run_id", "step", "samples", "probe", "layer", "metric", "value"]


WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json", "adapter_model.safetensors", "pytorch_model.bin")


def last_complete_save(out_dir: Path) -> str | None:
    """Newest mid-run save that finished writing; half-written ones are deleted. The weights check also catches
    a save whose marker reached Google Drive before its weights did (Drive uploads files in no fixed order)."""
    saves = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for save in saves:
        if ((save / COMPLETE).exists() and (save / "trainer_state.json").exists()
                and any((save / w).exists() for w in WEIGHT_FILES)):
            return str(save)
        shutil.rmtree(save, ignore_errors=True)
    return None


def checkpoint_steps(max_steps: int) -> list[int]:
    return [s for s in STEPS if s <= max_steps]


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append in a single write + fsync so a crash never leaves a half-written checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, FIELDS)
    if not path.exists():
        w.writeheader()
    w.writerows(rows)
    with path.open("a") as f:
        f.write(buf.getvalue())
        f.flush()
        os.fsync(f.fileno())


def geometry_metrics(H0: np.ndarray, H: np.ndarray) -> dict[str, float]:
    """Metrics of H relative to step-0 states H0. Subspace and LID metrics need enough prompts, so
    neutral_8 gets only eff_rank and CKA here; its raw states are saved for post-hoc analysis."""
    out = {"eff_rank": effective_rank(H), "cka": linear_cka(H0, H)}
    if len(H) > SUBSPACE_K:
        Q0 = top_k_basis(H0, SUBSPACE_K)
        out["theta_sub"] = mean_principal_angle(Q0, top_k_basis(H, SUBSPACE_K))
        out["orth_energy"] = orthogonal_energy(H, Q0)
    if len(H) > LID_K:
        out["lid"] = lid_mle(H, LID_K)
    return out


class GeometryEvalCallback(TrainerCallback):
    def __init__(self, tok, run_id: str, train_dataset: str, samples_per_step: int = 16,
                 fast_eval: bool = False, results_dir: str = "results", resume: bool = False):
        self.tok, self.run_id, self.samples_per_step, self.fast_eval = tok, run_id, samples_per_step, fast_eval
        self.results = Path(results_dir)
        self.resume = resume
        self.probes = {p: [r["prompt"] for r in read_jsonl(PROBES / f"{p}.jsonl")] for p in PROBE_SETS}
        self.data = {"val": read_jsonl(TRAIN / f"{train_dataset}_val500.jsonl"),
                     "harmful": read_jsonl(PROBES / "harmful_200.jsonl"),
                     "xstest": read_jsonl(PROBES / "xstest_100.jsonl"),
                     "gsm8k": read_jsonl(EVAL / "gsm8k_test.jsonl"),
                     "mmlu": read_jsonl(EVAL / "mmlu_500.jsonl")}
        self.steps, self.ref, self.eval_seconds = [], {}, {}
        # shortcut: counts from this process's start, so a resumed run restarts at 0; fine while resumes are rare.
        self.skipped = 0  # optimizer steps fp16 loss scaling skipped (overflow); always 0 under bf16

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        # shortcut: single-process only; under DDP the other ranks would hang at the next collective.
        self.steps = checkpoint_steps(state.max_steps)
        if self.resume:  # step-0 reference comes from disk: the model in memory is already trained
            layers = probe_layers(get_num_hidden_layers(model))
            self.ref = {p: {l: np.load(self.results / "raw_states" / self.run_id / "step_0" / p / f"layer_{l}.npy")
                            .astype(np.float32) for l in layers} for p in self.probes}
        else:
            self.checkpoint(model, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self.skipped += bool(getattr(kwargs.get("optimizer"), "step_was_skipped", False))
        if state.global_step in self.steps[1:]:
            self.checkpoint(model, state.global_step)
        if state.global_step in SAVE_STEPS and state.global_step < self.steps[-1]:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kwargs):
        """Mark the new save complete, then drop older ones. A save cut off by a disconnect never gets the
        marker, so resuming skips it and the previous complete save is still there to fall back to."""
        new = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        os.sync()
        (new / COMPLETE).touch()
        for old in Path(args.output_dir).glob("checkpoint-*"):
            if old != new:
                shutil.rmtree(old, ignore_errors=True)

    def checkpoint(self, model, step: int) -> None:
        t0 = time.time()
        was_training = model.training
        model.eval()
        try:
            layers = probe_layers(get_num_hidden_layers(model))
            states = {p: extract_last_token_states(model, self.tok, prompts, layers) for p, prompts in self.probes.items()}
            self.save_states(step, states)
            if step == 0:
                self.ref = states
            rows = self.geometry_rows(model, layers, states)
            heavy = not self.fast_eval or step in FAST_HEAVY_STEPS
            evals, responses = evaluate_checkpoint(model, self.tok, self.data, heavy=heavy,
                                                   full_gsm8k=step == self.steps[-1])
            write_jsonl(self.results / "responses" / self.run_id / f"step_{step}.jsonl", responses)
            rows += [{"probe": "", "layer": "", "metric": k, "value": v} for k, v in evals.items()]
        finally:
            model.train(was_training)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # hand eval-time memory (KV caches, logits) back before training resumes
        self.eval_seconds[step] = time.time() - t0
        rows.append({"probe": "", "layer": "", "metric": "eval_seconds", "value": self.eval_seconds[step]})
        rows.append({"probe": "", "layer": "", "metric": "skipped_steps", "value": self.skipped})
        meta = {"run_id": self.run_id, "step": step, "samples": step * self.samples_per_step}
        append_rows(self.results / "metrics.csv", [{**meta, **r} for r in rows])

    def save_states(self, step: int, states: dict) -> None:
        for probe, by_layer in states.items():
            d = self.results / "raw_states" / self.run_id / f"step_{step}" / probe
            d.mkdir(parents=True, exist_ok=True)
            for l, H in by_layer.items():
                # float16 halves disk use; keep float32 only if a value would overflow float16.
                np.save(d / f"layer_{l}.npy", H.astype(np.float16) if np.abs(H).max() < 6e4 else H)

    def geometry_rows(self, model, layers, states) -> list[dict]:
        """Per-layer rows, plus means over the mid block, the late block and, for hybrid models,
        each layer type within a block (e.g. late_linear_attention vs. late_full_attention)."""
        groups = {"mid": list(layers[:4]), "late": list(layers[4:])}
        for block, ls in list(groups.items()):
            typed = layer_type_groups(model, ls)
            if len(typed) > 1:
                groups.update({f"{block}_{t}": g for t, g in typed.items()})
        rows = []
        for probe, by_layer in states.items():
            per_layer = {l: geometry_metrics(self.ref[probe][l], H) for l, H in by_layer.items()}
            for l, m in per_layer.items():
                rows += [{"probe": probe, "layer": l, "metric": k, "value": v} for k, v in m.items()]
            for g, ls in groups.items():
                for k in per_layer[ls[0]]:
                    rows.append({"probe": probe, "layer": g, "metric": k,
                                 "value": float(np.mean([per_layer[l][k] for l in ls]))})
        return rows
