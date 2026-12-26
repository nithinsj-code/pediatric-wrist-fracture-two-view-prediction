"""Unit tests for Phase 5 all-exam train builder (no val/test leak)."""

from __future__ import annotations

import py_compile
from pathlib import Path

import pandas as pd

from src.train_all_exams import build_all_train_exams


def test_build_all_train_exams_excludes_val_test_and_keeps_followups_casts() -> None:
    splits = pd.DataFrame(
        [
            {"patient_id": "P1", "split": "train"},
            {"patient_id": "P2", "split": "val"},
            {"patient_id": "P3", "split": "test"},
        ]
    )
    raw = pd.DataFrame(
        [
            # P1 initial (normal)
            {"filestem": "P1_1_ap", "patient_id": "P1", "study_number": "1", "laterality": "L", "projection": "1", "initial_exam": "1", "cast": "", "diagnosis_uncertain": "", "fracture_visible": ""},
            {"filestem": "P1_1_lat", "patient_id": "P1", "study_number": "1", "laterality": "L", "projection": "2", "initial_exam": "1", "cast": "", "diagnosis_uncertain": "", "fracture_visible": ""},
            # P1 follow-up with cast (fracture)
            {"filestem": "P1_2_ap", "patient_id": "P1", "study_number": "2", "laterality": "L", "projection": "1", "initial_exam": "", "cast": "1", "diagnosis_uncertain": "", "fracture_visible": "1"},
            {"filestem": "P1_2_lat", "patient_id": "P1", "study_number": "2", "laterality": "L", "projection": "2", "initial_exam": "", "cast": "1", "diagnosis_uncertain": "", "fracture_visible": "1"},
            # P1 oblique view (included in A views, not paired in C)
            {"filestem": "P1_2_obl", "patient_id": "P1", "study_number": "2", "laterality": "L", "projection": "3", "initial_exam": "", "cast": "1", "diagnosis_uncertain": "", "fracture_visible": "1"},
            # Val and test patients must NEVER appear
            {"filestem": "P2_1_ap", "patient_id": "P2", "study_number": "1", "laterality": "R", "projection": "1", "initial_exam": "1", "cast": "", "diagnosis_uncertain": "", "fracture_visible": "1"},
            {"filestem": "P3_1_ap", "patient_id": "P3", "study_number": "1", "laterality": "R", "projection": "1", "initial_exam": "1", "cast": "", "diagnosis_uncertain": "", "fracture_visible": ""},
        ]
    )

    views_df, pairs_df, stats = build_all_train_exams(raw, splits)
    assert set(views_df["patient_id"].unique()) == {"P1"}
    assert set(pairs_df["patient_id"].unique()) == {"P1"}
    assert len(views_df) == 5  # includes follow-up, cast, oblique
    assert len(pairs_df) == 2  # initial pair + cast follow-up pair
    assert stats["train_pairs_cast"] == 1
    assert stats["train_pairs_fracture_pos"] == 1


def test_phase5_script_compiles() -> None:
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "src" / "train_all_exams.py"), doraise=True)
