"""Pure NumPy/SciPy calibration, threshold selection, needs-review band, and YOLO box mapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss

from src.metrics import sigmoid_np


def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities to logits safely."""
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing binary cross-entropy (NLL) on val logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    def nll(temp: float) -> float:
        scaled = z / temp
        # Stable BCE from logits
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def apply_temperature(logits: np.ndarray, temp: float) -> np.ndarray:
    """Apply temperature scaling and return calibrated probabilities."""
    return sigmoid_np(np.asarray(logits, dtype=np.float64) / float(temp))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin stats."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = max(len(y), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "mean_prob": conf, "emp_rate": acc})
    return float(ece), bins


def save_reliability_diagram(
    entries: dict[str, dict[str, Any]],
    out_path: str | Path,
    n_bins: int = 10,
) -> Path:
    """Plot before vs after temperature scaling reliability curves for one or more models."""
    names = list(entries.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6), squeeze=False)
    for i, name in enumerate(names):
        ax = axes[0, i]
        y = entries[name]["y_true"]
        p_raw = entries[name]["prob_raw"]
        p_cal = entries[name]["prob_cal"]
        temp = entries[name]["temperature"]
        b_raw = entries[name]["brier_raw"]
        b_cal = entries[name]["brier_cal"]

        _, bins_raw = compute_ece(y, p_raw, n_bins=n_bins)
        _, bins_cal = compute_ece(y, p_cal, n_bins=n_bins)

        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")
        if bins_raw:
            ax.plot(
                [b["mean_prob"] for b in bins_raw],
                [b["emp_rate"] for b in bins_raw],
                marker="o",
                label=f"Raw (Brier={b_raw:.4f})",
            )
        if bins_cal:
            ax.plot(
                [b["mean_prob"] for b in bins_cal],
                [b["emp_rate"] for b in bins_cal],
                marker="s",
                label=f"Cal T={temp:.2f} (Brier={b_cal:.4f})",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed fracture rate")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=140)
    plt.close(fig)
    return out_p


def confusion_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float | int]:
    """Compute TP, FP, TN, FN, sensitivity, and specificity at threshold thr."""
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(y_prob, dtype=np.float64) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    return {"threshold": float(thr), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": sens, "specificity": spec}


def select_threshold_for_sensitivity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_sens: float = 0.95,
) -> dict[str, float | int]:
    """Select the highest threshold achieving sensitivity >= target_sens."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    pos_scores = np.sort(np.unique(p[y == 1]))
    # Search candidate thresholds from highest to lowest
    candidates = np.sort(np.unique(np.concatenate([[0.0], p])))[::-1]
    best = confusion_at_threshold(y, p, 0.0)
    for thr in candidates:
        cm = confusion_at_threshold(y, p, float(thr))
        if cm["sensitivity"] >= target_sens:
            best = cm
            break
    return best


def select_threshold_for_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_spec: float = 0.95,
) -> dict[str, float | int]:
    """Select the lowest threshold achieving specificity >= target_spec."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    candidates = np.sort(np.unique(np.concatenate([p, [1.0]])))
    best = confusion_at_threshold(y, p, 1.0)
    for thr in candidates:
        cm = confusion_at_threshold(y, p, float(thr))
        if cm["specificity"] >= target_spec:
            best = cm
            break
    return best


def evaluate_needs_review_band(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    band_low: float,
    band_high: float,
    decision_thr: float,
) -> dict[str, Any]:
    """Report size of needs-review band (band_low < p < band_high) and share of errors captured."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    n = len(y)
    in_band = (p > band_low) & (p < band_high)
    band_count = int(in_band.sum())

    pred = (p >= decision_thr).astype(int)
    errors = pred != y
    n_errors = int(errors.sum())
    captured = int((errors & in_band).sum())

    pred_05 = (p >= 0.5).astype(int)
    errors_05 = pred_05 != y
    n_errors_05 = int(errors_05.sum())
    captured_05 = int((errors_05 & in_band).sum())

    return {
        "band_low": float(band_low),
        "band_high": float(band_high),
        "n_total": int(n),
        "n_in_band": band_count,
        "band_fraction": float(band_count / max(n, 1)),
        "decision_thr": float(decision_thr),
        "errors_at_decision_thr": n_errors,
        "errors_captured_in_band": captured,
        "error_capture_rate": float(captured / max(n_errors, 1)) if n_errors > 0 else 0.0,
        "errors_at_0_5": n_errors_05,
        "errors_0_5_captured_in_band": captured_05,
        "error_0_5_capture_rate": float(captured_05 / max(n_errors_05, 1)) if n_errors_05 > 0 else 0.0,
    }


def yolo_box_to_letterbox_xyxy(
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    orig_w: int,
    orig_h: int,
    img_size: int = 384,
) -> tuple[int, int, int, int]:
    """Map normalized YOLO box (xc, yc, bw, bh) from original image into letterboxed square canvas."""
    scale = img_size / float(max(orig_h, orig_w))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    x0_pad = (img_size - new_w) // 2
    y0_pad = (img_size - new_h) // 2

    x1 = int(round((xc - bw / 2.0) * new_w + x0_pad))
    y1 = int(round((yc - bh / 2.0) * new_h + y0_pad))
    x2 = int(round((xc + bw / 2.0) * new_w + x0_pad))
    y2 = int(round((yc + bh / 2.0) * new_h + y0_pad))

    x1 = max(0, min(img_size - 1, x1))
    y1 = max(0, min(img_size - 1, y1))
    x2 = max(x1 + 1, min(img_size, x2))
    y2 = max(y1 + 1, min(img_size, y2))
    return x1, y1, x2, y2


def calibrate_and_threshold(
    y_true: np.ndarray,
    logits: np.ndarray,
    target_sens: float = 0.95,
    target_spec: float = 0.95,
) -> dict[str, Any]:
    """Fit temperature on val, compute Brier/ECE, >=0.95 sens threshold, and needs-review band."""
    y = np.asarray(y_true, dtype=int)
    z = np.asarray(logits, dtype=np.float64)
    p_raw = sigmoid_np(z)
    temp = fit_temperature(z, y)
    p_cal = apply_temperature(z, temp)

    brier_raw = float(brier_score_loss(y, p_raw))
    brier_cal = float(brier_score_loss(y, p_cal))
    ece_raw, _ = compute_ece(y, p_raw)
    ece_cal, _ = compute_ece(y, p_cal)

    op_sens = select_threshold_for_sensitivity(y, p_cal, target_sens=target_sens)
    op_spec = select_threshold_for_specificity(y, p_cal, target_spec=target_spec)
    band_low = float(min(op_sens["threshold"], op_spec["threshold"]))
    band_high = float(max(op_sens["threshold"], op_spec["threshold"]))
    band = evaluate_needs_review_band(y, p_cal, band_low, band_high, decision_thr=float(op_sens["threshold"]))

    return {
        "temperature": float(temp),
        "brier_raw": brier_raw,
        "brier_cal": brier_cal,
        "ece_raw": ece_raw,
        "ece_cal": ece_cal,
        "threshold_sens95": op_sens,
        "threshold_spec95": op_spec,
        "needs_review_band": band,
        "_prob_raw": p_raw,
        "_prob_cal": p_cal,
    }
