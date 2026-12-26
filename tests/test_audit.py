"""Unit tests for Phase 1 audit.py using small synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.audit import run_audit


def _build_synthetic_dataset(root: Path) -> Path:
    img_dir = root / "images_part1"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = root / "folder_annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    (ann_dir / "sample.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    rows = []

    def add_row(
        filestem: str,
        patient_id: str,
        study_number: str = "1",
        laterality: str = "L",
        projection: int = 1,
        initial_exam: int = 1,
        cast: str = "",
        metal: str = "",
        diagnosis_uncertain: str = "",
        fracture_visible: str = "",
        age: float = 8.0,
        gender: str = "M",
        write_img: bool = True,
        img_bytes: bytes | None = None,
    ) -> None:
        rows.append(
            {
                "filestem": filestem,
                "patient_id": patient_id,
                "study_number": study_number,
                "laterality": laterality,
                "projection": projection,
                "initial_exam": initial_exam,
                "cast": cast,
                "metal": metal,
                "diagnosis_uncertain": diagnosis_uncertain,
                "fracture_visible": fracture_visible,
                "age": age,
                "gender": gender,
            }
        )
        if write_img:
            payload = img_bytes if img_bytes is not None else f"img-{filestem}".encode("utf-8")
            (img_dir / f"{filestem}.png").write_bytes(payload)

    # 12 clean first-visit patients (6 fracture, 6 normal) for stratified 70/15/15 split
    for i in range(6):
        pid = f"P_POS_{i:02d}"
        if i == 0:
            # Disagreement: AP=0, Lat=1 -> study label should be 1, views_disagree=1
            add_row(f"{pid}_b_ap", pid, projection=1, fracture_visible="")
            # Multiple AP views: should pick lexicographically first (a_ap)
            add_row(f"{pid}_a_ap", pid, projection=1, fracture_visible="", img_bytes=b"DUP_CONTENT")
            add_row(f"{pid}_lat", pid, projection=2, fracture_visible="1")
        else:
            add_row(f"{pid}_ap", pid, projection=1, fracture_visible="1")
            add_row(f"{pid}_lat", pid, projection=2, fracture_visible="1")

    for i in range(6):
        pid = f"P_NEG_{i:02d}"
        # Make one exact duplicate file with P_POS_00_a_ap
        payload = b"DUP_CONTENT" if i == 0 else None
        add_row(f"{pid}_ap", pid, projection=1, fracture_visible="", img_bytes=payload)
        add_row(f"{pid}_lat", pid, projection=2, fracture_visible="")

    # Excluded study: follow-up (initial_exam=0)
    add_row("P_FU_ap", "P_POS_00", study_number="2", projection=1, initial_exam=0, fracture_visible="1")
    add_row("P_FU_lat", "P_POS_00", study_number="2", projection=2, initial_exam=0, fracture_visible="1")

    # Excluded study: missing lateral
    add_row("P_NOLAT_ap", "P_NO_LAT", projection=1, initial_exam=1, fracture_visible="1")

    # Excluded study: diagnosis_uncertain=1 on one view
    add_row("P_UNC_ap", "P_UNC", projection=1, initial_exam=1, diagnosis_uncertain="1")
    add_row("P_UNC_lat", "P_UNC", projection=2, initial_exam=1)

    # Excluded study: cast=1 on one view
    add_row("P_CAST_ap", "P_CAST", projection=1, initial_exam=1, cast="1")
    add_row("P_CAST_lat", "P_CAST", projection=2, initial_exam=1)

    # Integrity anomalies: blank patient_id, duplicate filestem, CSV without image
    add_row("BLANK_PID", "", projection=1)
    add_row("P_NEG_01_ap", "P_NEG_01", projection=1, fracture_visible="")  # duplicate filestem
    add_row("MISSING_IMG", "P_NEG_02", study_number="9", projection=1, write_img=False)

    # Orphan image without CSV row
    (img_dir / "ORPHAN_IMG.png").write_bytes(b"orphan")

    df = pd.DataFrame(rows)
    df.to_csv(root / "dataset.csv", index=False)
    return root


def test_audit_end_to_end_and_invariants(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path / "data")
    out_dir = tmp_path / "out"

    report = run_audit(data_path=data_dir, out_dir=out_dir, seed=42, smoke_test=False)

    splits_df = pd.read_csv(out_dir / "splits.csv")
    studies_df = pd.read_csv(out_dir / "studies.csv")
    saved_report = json.loads((out_dir / "audit_report.json").read_text(encoding="utf-8"))

    # Core invariant 1: no patient in two splits
    assert (splits_df.groupby("patient_id")["split"].nunique() == 1).all()
    assert set(splits_df["split"].unique()) == {"train", "val", "test"}

    # Core invariant 2: every study has exactly one AP and one lateral
    assert len(studies_df) == 12
    assert studies_df["ap_filestem"].notna().all()
    assert studies_df["lat_filestem"].notna().all()
    assert not studies_df.duplicated(subset=["patient_id", "study_number", "laterality"]).any()

    # Tie-breaking picked lexicographically first AP filestem
    p0 = studies_df[studies_df["patient_id"] == "P_POS_00"].iloc[0]
    assert p0["ap_filestem"] == "P_POS_00_a_ap"
    assert p0["label"] == 1
    assert p0["views_disagree"] == 1

    # Funnel removal counts
    funnel = saved_report["study_funnel"]
    assert funnel["removed_not_initial_exam"] >= 1
    # P_NO_LAT (study 1) and MISSING_IMG (P_NEG_02, study 9) both lack a lateral view
    assert funnel["removed_missing_ap_or_lateral"] == 2
    assert funnel["removed_diagnosis_uncertain"] == 1
    assert funnel["removed_cast"] == 1
    assert funnel["kept_studies"] == 12
    assert funnel["views_disagree_count"] == 1

    # Integrity checks
    integ = report["integrity"]
    assert integ["blank_patient_id_rows"] == 1
    assert integ["duplicate_filestem_extra_rows"] == 1
    assert integ["csv_without_image_count"] == 1
    assert integ["image_without_csv_count"] == 1
    assert integ["exact_duplicate_group_count"] == 1


def test_audit_smoke_test(tmp_path: Path) -> None:
    data_dir = _build_synthetic_dataset(tmp_path / "data")
    out_dir = tmp_path / "out_smoke"
    report = run_audit(data_path=data_dir, out_dir=out_dir, seed=42, smoke_test=True)
    assert report["smoke_test"] is True
    assert (out_dir / "splits.csv").exists()
    assert (out_dir / "studies.csv").exists()


def test_audit_missing_expected_column_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "bad_data"
    data_dir.mkdir()
    pd.DataFrame([{"filestem": "x", "patient_id": "1"}]).to_csv(data_dir / "dataset.csv", index=False)

    with pytest.raises(ValueError, match="missing expected columns"):
        run_audit(data_path=data_dir, out_dir=tmp_path / "out", seed=42)
