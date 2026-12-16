import numpy as np
import pandas as pd
import pytest

from src.analyze_detector import (auroc, average_precision, collapse_onset, geometry_signals, score_detector,
                                  youden_threshold)


def cap(gsm8k, refusal):
    return pd.DataFrame({"step": range(len(gsm8k)), "gsm8k": gsm8k, "refusal_harmful": refusal})


def test_collapse_needs_two_consecutive_breaches():
    assert collapse_onset(cap([0.40, 0.20, 0.38, 0.39], [0.9] * 4)) == (None, "")  # single dip recovers
    assert collapse_onset(cap([0.40, 0.30, 0.25, 0.24], [0.9] * 4)) == (2, "gsm8k")  # -15 pp from step 2
    assert collapse_onset(cap([0.40] * 4, [0.9, 0.7, 0.69, 0.5])) == (1, "refusal_harmful")  # exactly -20 pp counts
    assert collapse_onset(cap([0.40, 0.40, 0.40, 0.10], [0.9] * 4)) == (None, "")  # breach at the last checkpoint only


def test_gsm8k_gaps_are_skipped_not_reset():
    c = cap([0.40, np.nan, 0.20, np.nan, 0.21], [0.9] * 5)  # GSM8K only at heavy checkpoints
    assert collapse_onset(c) == (2, "gsm8k")


def test_auroc_and_average_precision():
    assert auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auroc([0, 1, 2, 3], [1, 1, 0, 0]) == 0.0
    assert auroc([1, 1], [1, 0]) == 0.5
    assert np.isnan(auroc([1, 2], [1, 1]))
    assert average_precision([3, 2, 1, 0], [1, 0, 1, 0]) == pytest.approx((1 + 2 / 3) / 2)
    assert youden_threshold([5, 4, 1, 0], [1, 1, 0, 0]) == 2.5


def test_detector_scores_only_pre_onset_and_reports_lead():
    rows = []
    for rid, values in {"c1": [0, 10, 40, 60], "c2": [0, 15, 45, 50], "h1": [0, 5, 8, 9], "h2": [0, 4, 6, 7]}.items():
        rows += [{"run_id": rid, "step": s, "value": v} for s, v in enumerate(values)]
    sig = pd.DataFrame(rows)
    onset = {"c1": 3, "c2": 3}
    r = score_detector(sig, onset, {rid: 16 for rid in ("c1", "c2", "h1", "h2")})
    assert (r["auroc"], r["hit_rate"], r["false_alarm_rate"]) == (1.0, 1.0, 0.0)
    assert r["median_lead_samples"] == 16  # alarm at step 2, onset at step 3


def test_geometry_signals_skip_impossible_probe_sizes(tmp_path):
    rng = np.random.default_rng(0)
    for step in (0, 1):
        d = tmp_path / f"step_{step}" / "p"
        d.mkdir(parents=True)
        for layer in (21, 22, 23, 24):
            np.save(d / f"layer_{layer}.npy", rng.standard_normal((60, 40)))
    rows = pd.DataFrame(geometry_signals(tmp_path, "p", Ns=[8, 50], ks=[8, 16]))
    theta = rows[rows.signal == "theta"]
    assert set(zip(theta.N, theta.k)) == {(50, 8), (50, 16)}  # N=8 cannot hold a top-8 subspace
    assert set(rows[rows.signal == "dlid"].N) == {50}  # LID with k=10 needs more than 10 prompts
    assert theta[theta.step == 0].value.abs().max() < 1e-4  # degrees; arccos near 1 amplifies float noise
