"""Unit tests for Phase 4 metrics, Model B selection, bootstrap CIs, and syntax checks."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import (
    compute_model_b_scores,
    evaluate_model_a_val,
    paired_patient_bootstrap_auroc_diff,
    select_best_key,
    sigmoid_np,
    summarize_seed_metrics,
)


def test_sigmoid_and_model_b_scores() -> None:
    probs = sigmoid_np(np.array([-100.0, 0.0, 100.0]))
    assert np.isclose(probs[0], 0.0, atol=1e-6)
    assert np.isclose(probs[1], 0.5, atol=1e-6)
    assert np.isclose(probs[2], 1.0, atol=1e-6)

    b = compute_model_b_scores(np.array([0.2, 0.9]), np.array([0.8, 0.1]))
    assert np.allclose(b["mean"], [0.5, 0.5])
    assert np.allclose(b["max"], [0.8, 0.9])


def test_evaluate_model_a_and_seed_summary() -> None:
    # Lateral view catches fracture that AP misses -> max should beat AP alone
    df = pd.DataFrame(
        {
            "label": [0, 0, 1, 1],
            "ap_prob": [0.1, 0.2, 0.15, 0.9],
            "lat_prob": [0.1, 0.2, 0.85, 0.9],
        }
    )
    m = evaluate_model_a_val(df)
    assert m["B_max"] > m["A_ap"]
    assert m["A_lat"] == 1.0

    summary = summarize_seed_metrics(
        {
            "A_ap": {1: 0.80, 2: 0.82, 3: 0.84},
            "A_lat": {1: 0.88, 2: 0.89, 3: 0.90},
        }
    )
    assert np.isclose(summary["A_ap"]["mean"], 0.82)
    assert select_best_key(summary, ["A_ap", "A_lat"]) == "A_lat"


def test_paired_patient_bootstrap_detects_clear_improvement() -> None:
    rng = np.random.default_rng(0)
    n_p = 40
    pids = np.repeat(np.arange(n_p), 2)
    y = np.tile([0, 1], n_p)
    # Strong model C vs noisy ref
    score_c = y * 0.8 + rng.normal(0, 0.15, size=len(y))
    score_ref = y * 0.2 + rng.normal(0, 0.35, size=len(y))

    res = paired_patient_bootstrap_auroc_diff(pids, y, score_c, score_ref, n_resamples=300, seed=42)
    assert res["diff"] > 0.2
    assert res["ci_low"] > 0.0
    assert res["improves_above_zero"] is True


def test_models_and_train_compile_cleanly() -> None:
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "src" / "models.py"), doraise=True)
    py_compile.compile(str(root / "src" / "train.py"), doraise=True)
