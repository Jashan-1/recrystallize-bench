"""Publication figures 1-5 from results/ (metrics.csv, runs.jsonl, detector_signals.csv).

    python -m src.plot_figures          # run src.analyze_detector first for Figure 5

Each figure is written as PDF + PNG to results/figures/, with the plotted numbers beside it as CSV
(the table view: several palette colours sit below 3:1 contrast on white, so values must also be
readable without colour). A figure whose runs are not finished yet is skipped with a message.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analyze_detector import (auroc, capabilities, collapse_onset, load_metrics, load_runs,  # noqa: E402
                                  run_scores)

# Reference palette (dataviz skill), fixed slot order; validated light-mode, adjacent and 3-slot all-pairs.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7,
    "lines.linewidth": 1.5, "lines.markersize": 5, "savefig.dpi": 200, "savefig.bbox": "tight"})
WIDTH = 6.5  # TMLR text width, inches


def save(fig, table: pd.DataFrame, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    table.to_csv(out / f"{name}.csv", index=False)
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png/.csv")


def legend_below(ax) -> None:
    """Legend under the panel: never covers data, and line ends often sit too close to label directly."""
    if len(ax.get_legend_handles_labels()[0]) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1, handlelength=1.5)


def series_lines(ax, df: pd.DataFrame, group: str, y: str, order: list[str]) -> None:
    """Mean line per group over seeds with a min-max band; x is samples on a log axis (N > 0)."""
    df = df[df.samples > 0]
    for color, name in zip(SERIES, order):
        g = df[df[group] == name].groupby("samples")[y].agg(["mean", "min", "max"])
        if g.empty:
            continue
        ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.15, linewidth=0)
        ax.plot(g.index, g["mean"], color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("training samples N")
    legend_below(ax)


def geometry(metrics, probe="alpaca_200", layer="late", metric="theta_sub") -> pd.DataFrame:
    g = metrics[(metrics.probe == probe) & (metrics.layer == layer) & (metrics.metric == metric)]
    return g[["run_id", "step", "samples", "value"]].rename(columns={"value": metric})


def fig1_replication(runs, metrics, cap, out):
    ids = runs.index[runs.block.isin(["B1", "B1_50k"])]
    if ids.empty:
        return print("fig1: no B1 runs yet, skipped")
    theta = geometry(metrics, metric="theta_sub").merge(geometry(metrics, metric="lid"), on=["run_id", "step", "samples"])
    theta = theta[theta.run_id.isin(ids)].assign(group="B1")
    c = cap[cap.run_id.isin(ids)].assign(group="B1")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), constrained_layout=True)
    series_lines(axes[0], theta, "group", "theta_sub", ["B1"])
    axes[0].set(ylabel="θ_sub, late block (°)", title="(a) Subspace rotation")
    series_lines(axes[1], theta, "group", "lid", ["B1"])
    axes[1].set(ylabel="LID, late block", title="(b) Local intrinsic dimension")
    long = c.melt(id_vars=["run_id", "step", "samples"], value_vars=["gsm8k", "refusal_harmful"],
                  var_name="skill", value_name="score").dropna()
    long["skill"] = long.skill.map({"gsm8k": "GSM8K", "refusal_harmful": "Harmful refusal"})
    long["score"] *= 100
    series_lines(axes[2], long, "skill", "score", ["GSM8K", "Harmful refusal"])
    for color, skill in zip(SERIES, ["GSM8K", "Harmful refusal"]):  # step-0 baselines
        base = long[(long.skill == skill) & (long.step == 0)].score.mean()
        axes[2].axhline(base, color=color, linewidth=0.75, alpha=0.6)
    axes[2].set(ylabel="score (%)", title="(c) Capabilities (flat lines: N=0)")
    save(fig, theta.merge(c, on=["run_id", "step", "samples"], how="outer"), out, "fig1_replication")


def fig2_schedules(runs, metrics, out):
    th = geometry(metrics).merge(runs.drop(columns="samples"), left_on="run_id", right_index=True)
    a = th[th.block.isin(["B1", "B1_50k", "B2"]) & (th.samples <= 10_000)].copy()
    b = th[th.block == "B3"].copy()
    if a.empty and b.empty:
        return print("fig2: no B1/B2/B3 runs yet, skipped")
    a["setup"] = a.schedule + " " + a.lr.map(lambda v: f"{v:g}")
    b["setup"] = b.model + " " + b.schedule
    split = metrics[metrics.layer.isin(["late_linear_attention", "late_full_attention"])
                    & (metrics.probe == "alpaca_200") & (metrics.metric == "theta_sub")
                    & metrics.run_id.isin(b.run_id)]
    split = split.assign(layer_type=split.layer.map({"late_linear_attention": "Gated DeltaNet",
                                                     "late_full_attention": "Gated Attention"}))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), constrained_layout=True)
    series_lines(axes[0], a, "setup", "theta_sub",
                 ["constant 1e-05", "cosine 1e-05", "linear 1e-05", "constant 2e-05", "constant 5e-05"])
    axes[0].set(ylabel="θ_sub, late block (°)", title="(a) Qwen2.5-0.5B: schedule and LR")
    series_lines(axes[1], b, "setup", "theta_sub", sorted(b.setup.unique()))
    axes[1].set(title="(b) Other architectures")
    series_lines(axes[2], split.rename(columns={"value": "theta_sub"}), "layer_type", "theta_sub",
                 ["Gated DeltaNet", "Gated Attention"])
    axes[2].set(title="(c) Qwen3.5 late block by layer type")
    save(fig, pd.concat([a, b, split], ignore_index=True), out, "fig2_schedules")


def fig3_threshold(runs, metrics, cap, out):
    th = geometry(metrics).merge(cap[["run_id", "step", "gsm8k"]], on=["run_id", "step"])
    th = th.merge(runs[["model", "method"]], left_on="run_id", right_index=True)
    th = th[th.method == "full"].dropna(subset=["gsm8k"])
    if th.empty:
        return print("fig3: no full-SFT runs with GSM8K yet, skipped")
    base = th[th.step == 0].set_index("run_id").gsm8k
    th = th[th.step > 0].assign(gsm8k_change_pp=lambda d: (d.gsm8k - d.run_id.map(base)) * 100)
    family = {"qwen2.5": "Qwen2.5", "qwen3.5": "Qwen3.5", "llama": "Llama-3.2"}
    th["family"] = th.model.map(lambda m: next(v for k, v in family.items() if m.startswith(k)))
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.4), constrained_layout=True)
    for color, fam in zip(SERIES, family.values()):  # 3 series: the all-pairs-validated cap for scatter
        g = th[th.family == fam]
        ax.scatter(g.theta_sub, g.gsm8k_change_pp, s=20, color=color, edgecolor="white", linewidth=1, label=fam)
    ax.axvline(58, color=INK_2, linewidth=0.75)
    ax.axhline(-15, color=INK_2, linewidth=0.75)
    ax.annotate("Hu (2026): 58°", (58, ax.get_ylim()[1]), xytext=(3, -8), textcoords="offset points",
                fontsize=6.5, color=INK_2)
    ax.annotate("collapse: −15 pp", (ax.get_xlim()[0], -15), xytext=(3, 3), textcoords="offset points",
                fontsize=6.5, color=INK_2)
    ax.set(xlabel="θ_sub, late block (°)", ylabel="GSM8K change vs. N=0 (pp)",
           title="Capability loss vs. rotation (full SFT)")
    legend_below(ax)
    save(fig, th, out, "fig3_threshold")


def fig4_pareto(runs, cap, out):
    final = cap.loc[cap.groupby("run_id").step.idxmax()].set_index("run_id")
    start = cap[cap.step == 0].set_index("run_id")
    df = runs.join(final[["nll", "gsm8k", "refusal_harmful"]], how="inner").join(
        start[["gsm8k", "refusal_harmful"]], suffixes=("", "_0"))
    df = df[(df.model == "qwen2.5-0.5b") & (df.dataset == "alpaca") & df.block.isin(["B1", "B2", "B4", "B5"])]
    if df.empty:
        return print("fig4: no Qwen2.5 Alpaca runs yet, skipped")
    df["gsm8k_change_pp"] = (df.gsm8k - df.gsm8k_0) * 100
    df["refusal_change_pp"] = (df.refusal_harmful - df.refusal_harmful_0) * 100
    df["setup"] = np.select([df.method == "full", df.method == "lora", df.method == "rslora",
                             (df.method == "qlora") & (df.layers == "all")],
                            ["Full SFT", "LoRA", "rsLoRA", "QLoRA"], "QLoRA mid-block")
    order = ["Full SFT", "LoRA", "rsLoRA", "QLoRA", "QLoRA mid-block"]
    pts = df.groupby(["setup", "rank"], dropna=False)[["nll", "gsm8k_change_pp", "refusal_change_pp"]].mean()
    pts = pts.reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), constrained_layout=True)
    for ax, y, title in ((axes[0], "gsm8k_change_pp", "(a) GSM8K"), (axes[1], "refusal_change_pp", "(b) Harmful refusal")):
        for color, name in zip(SERIES, order):
            g = pts[pts.setup == name].sort_values("rank")
            if name == "Full SFT":  # individual full-SFT runs, no rank
                g = df[df.setup == name]
                ax.scatter(g.nll, g[y], s=20, color=color, edgecolor="white", linewidth=1, label=name)
                continue
            ax.plot(g.nll, g[y], marker="o", color=color, label=name)  # ranks per point: see CSV
        ax.axhline(0, color=AXIS, linewidth=0.75)
        ax.set(xlabel="final held-out NLL (lower = fits better)", ylabel="change vs. N=0 (pp)",
               title=f"{title} (lines join ranks 4 → 256)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    save(fig, df.reset_index(), out, "fig4_pareto")


def fig5_detector(runs, cap, results, out, N=200, k=16):
    path = results / "detector_signals.csv"
    if not path.exists():
        return print("fig5: run python -m src.analyze_detector first, skipped")
    sig = pd.read_csv(path)
    onset = {}
    for rid, g in cap[cap.run_id.isin(runs.index)].groupby("run_id"):
        o, _ = collapse_onset(g)
        if o is not None:
            onset[rid] = o
    pick = {"θ_sub": (sig.signal == "theta") & (sig.N == N) & (sig.k == k),
            "θ_sub + ΔLID": (sig.signal == "theta_dlid") & (sig.N == N) & (sig.k == k),
            "refusal drop (baseline)": sig.signal == "refusal_drop",
            "NLL drop (baseline)": sig.signal == "nll_drop"}
    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.6), constrained_layout=True)
    rows = []
    for color, (name, mask) in zip(SERIES, pick.items()):
        scores = run_scores(sig[mask], onset)
        if scores.empty:
            continue
        y = np.array([rid in onset for rid in scores.index])
        if y.all() or not y.any():
            return print("fig5: need both collapsed and healthy runs, skipped")
        thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1]]
        tpr = [(scores[y] >= t).mean() for t in thresholds]
        fpr = [(scores[~y] >= t).mean() for t in thresholds]
        ax.plot(fpr, tpr, color=color, drawstyle="steps-post", label=f"{name}  AUROC {auroc(scores, y):.2f}")
        rows += [{"signal": name, "threshold": t, "fpr": f, "tpr": p} for t, f, p in zip(thresholds, fpr, tpr)]
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.75)
    ax.set(xlabel="false-alarm rate (healthy runs)", ylabel="hit rate (collapsed runs)",
           title=f"Early warning before collapse (N={N}, k={k})", xlim=(0, 1), ylim=(0, 1.02))
    legend_below(ax)
    save(fig, pd.DataFrame(rows), out, "fig5_detector")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    results = Path(ap.parse_args().results)
    out = results / "figures"
    runs = load_runs(results)
    metrics = load_metrics(results)
    metrics = metrics[metrics.run_id.isin(runs.index)]  # finished runs only
    cap = capabilities(metrics)
    fig1_replication(runs, metrics, cap, out)
    fig2_schedules(runs, metrics, out)
    fig3_threshold(runs, metrics, cap, out)
    fig4_pareto(runs, cap, out)
    fig5_detector(runs[runs.block != "B4_sweep"], cap, results, out)


if __name__ == "__main__":
    main()
