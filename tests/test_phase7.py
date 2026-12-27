"""Unit tests for Phase 7 frozen one-shot test evaluation."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval_test import evaluate_frozen_test_predictions


def test_evaluate_frozen_test_predictions_full() -> None:
    rng = np.random.default_rng(7)
    n = 40
    studies = pd.DataFrame(
        {
            "patient_id": np.repeat(np.arange(20), 2).astype(str),
            "study_number": "1",
            "laterality": "L",
            "label": np.tile([0, 1], 20),
            "ap_fracture": np.tile([0, 1], 20),
            "lat_fracture": np.tile([0, 1], 20),
            "age": np.linspace(2.0, 15.0, n),
            "gender": np.tile(["F", "M"], 20),
            "metal": np.tile([0, 0, 0, 1], 10),
        }
    )
    preds_a = {}
    preds_c = {}
    y = studies["label"].to_numpy()
    for s in (1, 2, 3):
        la = np.where(y == 1, 2.0, -2.0) + rng.normal(0, 0.5, size=n)
        ll = np.where(y == 1, 2.5, -2.5) + rng.normal(0, 0.4, size=n)
        lc = np.where(y == 1, 2.6, -2.6) + rng.normal(0, 0.4, size=n)
        preds_a[s] = pd.DataFrame(
            {
                "ap_logit": la,
                "lat_logit": ll,
                "ap_prob": 1 / (1 + np.exp(-la)),
                "lat_prob": 1 / (1 + np.exp(-ll)),
            }
        )
        preds_c[s] = pd.DataFrame({"logit": lc, "prob": 1 / (1 + np.exp(-lc))})

    frozen_cal = {
        "selected_on_val": {"best_A": "A_lat", "best_B": "B_mean"},
        "models": {
            "A_lat": {"temperature": 1.0, "threshold_sens95": {"threshold": 0.3}, "needs_review_band": {"band_low": 0.3, "band_high": 0.6}},
            "B_mean": {"temperature": 0.8, "threshold_sens95": {"threshold": 0.25}, "needs_review_band": {"band_low": 0.25, "band_high": 0.4}},
            "C": {"temperature": 0.7, "threshold_sens95": {"threshold": 0.2}, "needs_review_band": {"band_low": 0.2, "band_high": 0.45}},
        },
    }

    report, subgroups = evaluate_frozen_test_predictions(
        studies, preds_a, preds_c, frozen_cal, n_bootstrap=100, bootstrap_seed=42
    )
    assert report["n_test_studies"] == n
    assert set(report["paired_differences"].keys()) >= {"C_minus_A_selected", "C_minus_B_selected"}
    assert "age_band" in set(subgroups["factor"])
    assert "sex" in set(subgroups["factor"])
    assert "metal_grp" in set(subgroups["factor"])
    assert report["models"]["C"]["seed_averaged_bootstrap"]["auroc"] > 0.9


def test_eval_test_compiles() -> None:
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "src" / "eval_test.py"), doraise=True)
