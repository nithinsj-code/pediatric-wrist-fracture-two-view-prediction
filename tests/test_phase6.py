"""Unit tests for Phase 6 calibration, thresholds, needs-review band, and YOLO box mapping."""

from __future__ import annotations

import py_compile
from pathlib import Path

import numpy as np

from src.calibration import (
    calibrate_and_threshold,
    evaluate_needs_review_band,
    fit_temperature,
    select_threshold_for_sensitivity,
    yolo_box_to_letterbox_xyxy,
)
from src.checks_val import _parse_yaml_names


def test_temperature_scaling_improves_overconfident_logits() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 150 + [1] * 150)
    # True log-odds scale with ~20% overlap, then deliberately made 5x overconfident
    true_signal = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 1.2, size=300)
    overconf_logits = true_signal * 5.0
    temp = fit_temperature(overconf_logits, y)
    assert temp > 1.5, f"Expected T > 1.5 for overconfident logits, got {temp}"

    res = calibrate_and_threshold(y, overconf_logits, target_sens=0.95, target_spec=0.95)
    assert res["brier_cal"] < res["brier_raw"]
    assert res["threshold_sens95"]["sensitivity"] >= 0.95


def test_needs_review_band_captures_errors() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.45, 0.55, 0.48, 0.85, 0.95])
    cm = select_threshold_for_sensitivity(y, p, target_sens=0.95)
    assert cm["sensitivity"] >= 0.95
    band = evaluate_needs_review_band(y, p, band_low=0.30, band_high=0.70, decision_thr=0.50)
    assert band["n_in_band"] == 3
    assert band["errors_at_0_5"] == 2
    assert band["error_0_5_capture_rate"] == 1.0


def test_yolo_box_letterbox_mapping() -> None:
    # Tall image 200w x 400h -> scaled to 192w x 384h inside 384x384 (x pad = 96 each side)
    x1, y1, x2, y2 = yolo_box_to_letterbox_xyxy(0.5, 0.5, 0.5, 0.5, orig_w=200, orig_h=400, img_size=384)
    assert x1 >= 96 and x2 <= 288
    assert abs((x1 + x2) / 2 - 192) <= 2
    assert abs((y1 + y2) / 2 - 192) <= 2


def test_parse_yaml_names_and_compile(tmp_path: Path) -> None:
    yml = tmp_path / "data.yaml"
    yml.write_text("nc: 3\nnames: ['boneanomaly', 'fracture', 'text']\n", encoding="utf-8")
    names = _parse_yaml_names(yml)
    assert names == {0: "boneanomaly", 1: "fracture", 2: "text"}

    yml2 = tmp_path / "meta.yaml"
    yml2.write_text("names:\n  0: boneanomaly\n  1: fracture\n  2: text\n", encoding="utf-8")
    assert _parse_yaml_names(yml2) == {0: "boneanomaly", 1: "fracture", 2: "text"}

    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "src" / "checks_val.py"), doraise=True)
