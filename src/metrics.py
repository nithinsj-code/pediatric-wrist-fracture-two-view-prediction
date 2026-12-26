"""Pure numpy/pandas/sklearn metrics, Model B fixed combination, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUROC, returning NaN if only one class is present."""
    y_t = np.asarray(y_true, dtype=int)
    if np.unique(y_t).size < 2:
        return float("nan")
    return float(roc_auc_score(y_t, np.asarray(y_score, dtype=np.float64)))


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid for numpy arrays."""
    x = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def compute_model_b_scores(
    ap_prob: np.ndarray,
    lat_prob: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fixed two-view combinations (Model B) from Model A per-view probabilities."""
    ap = np.asarray(ap_prob, dtype=np.float64)
    lat = np.asarray(lat_prob, dtype=np.float64)
    return {
        "mean": 0.5 * (ap + lat),
        "max": np.maximum(ap, lat),
    }


def evaluate_model_a_val(preds_df: pd.DataFrame) -> dict[str, float]:
    """Evaluate Model A single-view and Model B fixed-combination study-level AUROCs."""
    y = preds_df["label"].to_numpy(dtype=int)
    b_scores = compute_model_b_scores(preds_df["ap_prob"].to_numpy(), preds_df["lat_prob"].to_numpy())
    return {
        "A_ap": safe_auroc(y, preds_df["ap_prob"].to_numpy()),
        "A_lat": safe_auroc(y, preds_df["lat_prob"].to_numpy()),
        "B_mean": safe_auroc(y, b_scores["mean"]),
        "B_max": safe_auroc(y, b_scores["max"]),
    }


def summarize_seed_metrics(per_seed: dict[str, dict[int, float]]) -> dict[str, dict[str, float | int | None]]:
    """Aggregate per-seed AUROC dict {model_name: {seed: auroc}} into mean/std/min/max."""
    summary: dict[str, dict[str, float | int | None]] = {}
    for name, seed_map in per_seed.items():
        vals = [float(v) for v in seed_map.values() if not np.isnan(v)]
        if not vals:
            summary[name] = {"n_seeds": 0, "mean": None, "std": None, "min": None, "max": None}
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[name] = {
            "n_seeds": int(len(arr)),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return summary


def select_best_key(summary: dict[str, dict[str, Any]], candidates: list[str]) -> str | None:
    """Return candidate key with highest mean AUROC."""
    best_key: str | None = None
    best_val = -1.0
    for k in candidates:
        mean_v = summary.get(k, {}).get("mean")
        if mean_v is not None and mean_v > best_val:
            best_val = float(mean_v)
            best_key = k
    return best_key


def paired_patient_bootstrap_auroc_diff(
    patient_ids: np.ndarray,
    y_true: np.ndarray,
    score_c: np.ndarray,
    score_ref: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | bool]:
    """Patient-level paired bootstrap 95% CI for AUROC(score_c) - AUROC(score_ref)."""
    pids = np.asarray(patient_ids).astype(str)
    y = np.asarray(y_true, dtype=int)
    sc = np.asarray(score_c, dtype=np.float64)
    sr = np.asarray(score_ref, dtype=np.float64)

    point_c = safe_auroc(y, sc)
    point_r = safe_auroc(y, sr)
    point_diff = point_c - point_r

    unique_pids = np.unique(pids)
    pid_to_idx = [np.where(pids == p)[0] for p in unique_pids]
    n_p = len(unique_pids)

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    valid_count = 0
    for b in range(n_resamples):
        sampled = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pid_to_idx[i] for i in sampled])
        yb = y[idx]
        if np.unique(yb).size < 2:
            diffs[b] = np.nan
            continue
        diffs[b] = roc_auc_score(yb, sc[idx]) - roc_auc_score(yb, sr[idx])
        valid_count += 1

    valid_diffs = diffs[~np.isnan(diffs)]
    ci_low = float(np.percentile(valid_diffs, 2.5))
    ci_high = float(np.percentile(valid_diffs, 97.5))
    return {
        "auroc_c": float(point_c),
        "auroc_ref": float(point_r),
        "diff": float(point_diff),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "valid_resamples": int(valid_count),
        "improves_above_zero": bool(ci_low > 0.0),
    }
