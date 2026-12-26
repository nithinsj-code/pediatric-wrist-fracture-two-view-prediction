"""Phase 1: Data audit, patient-level stratified split, and first-visit study builder.

Usage (Kaggle):
    python -m src.audit --data /kaggle/input --out /kaggle/working/audit --seed 42

Usage (smoke test):
    python -m src.audit --data /path/to/data --out /tmp/audit_smoke --seed 42 --smoke-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import discover_kaggle_paths, load_config


def _is_flag_one(series: pd.Series) -> pd.Series:
    """Return boolean Series where value represents numeric 1 (handles strings/floats/blanks)."""
    num = pd.to_numeric(series, errors="coerce")
    return num.eq(1)


def _is_blank(series: pd.Series) -> pd.Series:
    """Return boolean Series where value is NaN/None or whitespace-only string."""
    as_str = series.astype("string").str.strip()
    return series.isna() | as_str.isna() | as_str.eq("")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_data_paths(data_arg: str | Path, image_extensions: tuple[str, ...]) -> tuple[Path, list[Path]]:
    """Locate dataset.csv and image files under --data, printing discovered paths."""
    data_path = Path(data_arg)
    if not data_path.exists():
        raise FileNotFoundError(f"--data path does not exist: {data_path}")

    if data_path.is_file() and data_path.name.lower().endswith(".csv"):
        csv_path = data_path
        search_root = data_path.parent
    else:
        csv_matches = sorted(data_path.rglob("dataset.csv"))
        if not csv_matches:
            raise FileNotFoundError(
                f"Could not find dataset.csv under {data_path}. "
                "Please verify the Kaggle dataset is attached."
            )
        csv_path = csv_matches[0]
        search_root = data_path

    ext_set = {e.lower() for e in image_extensions}
    image_files = sorted(
        p for p in search_root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set
    )

    discovery = discover_kaggle_paths(search_root, image_extensions=image_extensions)
    print("=== Discovered Data Paths ===")
    print(f"dataset.csv: {csv_path}")
    print(f"Total image files found: {len(image_files)}")
    if discovery["image_dirs"]:
        for entry in discovery["image_dirs"][:10]:
            print(f"  image dir: {entry['path']} ({entry['count']} files)")
    if discovery["annotation_dirs"]:
        for ann in discovery["annotation_dirs"][:10]:
            print(f"  annotation dir: {ann}")
    print()

    return csv_path, image_files


def inspect_schema(df: pd.DataFrame, expected_columns: list[str]) -> dict[str, Any]:
    """Print all columns, dtypes, missing counts, and example values first."""
    print("=== dataset.csv Schema & Example Values ===")
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    col_info: list[dict[str, Any]] = []
    for col in df.columns:
        non_null = df[col].dropna()
        examples = non_null.unique()[:5].tolist()
        n_missing = int(_is_blank(df[col]).sum())
        info = {
            "column": str(col),
            "dtype": str(df[col].dtype),
            "missing_or_blank": n_missing,
            "n_unique": int(df[col].nunique(dropna=True)),
            "examples": [str(x) for x in examples],
        }
        col_info.append(info)
        print(
            f"  - {col} ({info['dtype']}): missing/blank={n_missing}, "
            f"unique={info['n_unique']}, examples={info['examples']}"
        )

    missing_expected = [c for c in expected_columns if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in expected_columns]
    if missing_expected:
        print(f"\nERROR: Missing expected columns: {missing_expected}")
    if extra_cols:
        print(f"Note: Extra columns not in prompt list: {extra_cols}")
    print()

    return {
        "row_count": int(len(df)),
        "columns": col_info,
        "missing_expected_columns": missing_expected,
        "extra_columns": extra_cols,
    }


def check_integrity(
    df: pd.DataFrame,
    image_files: list[Path],
    hash_images: bool = True,
) -> dict[str, Any]:
    """Check blank patient_id, duplicate filestem, CSV-vs-image mismatches, exact duplicate files."""
    print("=== Integrity Checks ===")
    blank_patient_mask = _is_blank(df["patient_id"])
    blank_patient_count = int(blank_patient_mask.sum())

    blank_filestem_mask = _is_blank(df["filestem"])
    blank_filestem_count = int(blank_filestem_mask.sum())

    filestems_clean = df.loc[~blank_filestem_mask, "filestem"].astype(str).str.strip()
    dup_filestems = filestems_clean[filestems_clean.duplicated(keep=False)]
    dup_filestem_count = int(filestems_clean.duplicated(keep="first").sum())
    dup_filestem_examples = sorted(dup_filestems.unique().tolist())[:10]

    csv_stem_set = set(filestems_clean.tolist())

    stem_to_paths: dict[str, list[Path]] = defaultdict(list)
    for p in image_files:
        stem_to_paths[p.stem].append(p)
    img_stem_set = set(stem_to_paths.keys())

    csv_without_image = sorted(csv_stem_set - img_stem_set)
    image_without_csv = sorted(img_stem_set - csv_stem_set)
    multi_ext_stems = sorted(k for k, v in stem_to_paths.items() if len(v) > 1)

    print(f"Blank patient_id rows: {blank_patient_count}")
    print(f"Blank filestem rows: {blank_filestem_count}")
    print(f"Duplicate filestem rows (beyond first): {dup_filestem_count}")
    if dup_filestem_examples:
        print(f"  Examples: {dup_filestem_examples}")
    print(f"CSV filestems without an image file: {len(csv_without_image)}")
    if csv_without_image:
        print(f"  Examples: {csv_without_image[:10]}")
    print(f"Image filestems without a CSV row: {len(image_without_csv)}")
    if image_without_csv:
        print(f"  Examples: {image_without_csv[:10]}")
    if multi_ext_stems:
        print(f"Stems with multiple image files on disk: {len(multi_ext_stems)} (e.g. {multi_ext_stems[:5]})")

    duplicate_file_groups: list[list[str]] = []
    if hash_images and image_files:
        print(f"Computing SHA-256 hashes for {len(image_files)} image files to detect exact duplicates...")
        hash_to_files: dict[str, list[str]] = defaultdict(list)
        for p in image_files:
            digest = _sha256_file(p)
            hash_to_files[digest].append(str(p))
        duplicate_file_groups = [
            sorted(paths) for paths in hash_to_files.values() if len(paths) > 1
        ]
        n_dup_files = sum(len(g) - 1 for g in duplicate_file_groups)
        print(
            f"Exact duplicate file groups: {len(duplicate_file_groups)} "
            f"({n_dup_files} redundant files)"
        )
        for g in duplicate_file_groups[:5]:
            print(f"  dup group ({len(g)} files): {g}")
    else:
        print("Exact duplicate file hashing skipped.")
    print()

    return {
        "blank_patient_id_rows": blank_patient_count,
        "blank_filestem_rows": blank_filestem_count,
        "duplicate_filestem_extra_rows": dup_filestem_count,
        "duplicate_filestem_examples": dup_filestem_examples,
        "csv_without_image_count": len(csv_without_image),
        "csv_without_image_examples": csv_without_image[:20],
        "image_without_csv_count": len(image_without_csv),
        "image_without_csv_examples": image_without_csv[:20],
        "multi_extension_stem_count": len(multi_ext_stems),
        "exact_duplicate_group_count": len(duplicate_file_groups),
        "exact_duplicate_groups_sample": duplicate_file_groups[:20],
    }


def compute_crosstables(df: pd.DataFrame) -> dict[str, Any]:
    """Report counts and cross-tables against fracture_visible."""
    print("=== Counts and Cross-Tables vs fracture_visible ===")
    fv = _is_flag_one(df["fracture_visible"]).astype(int)
    fv_label = fv.map({0: "blank/0", 1: "1"})

    cols = ["cast", "metal", "initial_exam", "projection", "diagnosis_uncertain"]
    tables: dict[str, Any] = {}
    for col in cols:
        series = df[col].astype("string").str.strip().fillna("blank")
        series = series.replace("", "blank")
        ct = pd.crosstab(series, fv_label, margins=True, margins_name="total")
        print(f"\n--- {col} vs fracture_visible ---")
        print(ct.to_string())
        tables[col] = {
            str(idx): {str(k): int(v) for k, v in row.items()}
            for idx, row in ct.to_dict(orient="index").items()
        }
    print()
    return tables


def make_patient_splits(
    df: pd.DataFrame,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> pd.DataFrame:
    """Split ALL patients with non-blank patient_id into train/val/test (stratified by ever-fracture)."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    valid = df.loc[~_is_blank(df["patient_id"])].copy()
    valid["patient_id"] = valid["patient_id"].astype(str).str.strip()
    valid["_frac"] = _is_flag_one(valid["fracture_visible"]).astype(int)

    patients = (
        valid.groupby("patient_id", sort=True)["_frac"]
        .max()
        .reset_index()
        .rename(columns={"_frac": "any_fracture"})
    )

    n_patients = len(patients)
    if n_patients < 3:
        raise ValueError(f"Need at least 3 patients to split 70/15/15, got {n_patients}")

    y = patients["any_fracture"].to_numpy()
    class_counts = pd.Series(y).value_counts()
    can_stratify = len(class_counts) > 1 and int(class_counts.min()) >= 3
    if not can_stratify:
        print(
            "WARNING: Cannot stratify patient split across 3 folds because a class has <3 patients "
            f"(counts={class_counts.to_dict()}). Proceeding without stratification."
        )

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        patients,
        test_size=temp_ratio,
        random_state=seed,
        stratify=y if can_stratify else None,
    )

    temp_y = temp_df["any_fracture"].to_numpy()
    temp_counts = pd.Series(temp_y).value_counts()
    can_stratify_temp = can_stratify and len(temp_counts) > 1 and int(temp_counts.min()) >= 2
    if can_stratify and not can_stratify_temp:
        print(
            "WARNING: Cannot stratify val/test split because a class has <2 patients in held-out pool "
            f"(counts={temp_counts.to_dict()}). Proceeding without stratification for val/test."
        )

    relative_test = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_y if can_stratify_temp else None,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits_df = splits_df.sort_values(["split", "patient_id"]).reset_index(drop=True)

    print("=== Patient Split Summary (ALL patients) ===")
    for split_name in ["train", "val", "test"]:
        sub = splits_df[splits_df["split"] == split_name]
        pos = int(sub["any_fracture"].sum())
        pct = 100.0 * len(sub) / len(splits_df)
        pos_pct = 100.0 * pos / max(len(sub), 1)
        print(f"  {split_name:5s}: {len(sub):5d} patients ({pct:5.1f}%), any_fracture={pos} ({pos_pct:5.1f}%)")
    print()

    return splits_df


def build_studies(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    ap_code: int = 1,
    lat_code: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build first-visit AP+lateral studies.csv and report removal counts & view disagreement."""
    work = df.loc[~_is_blank(df["patient_id"]) & ~_is_blank(df["filestem"])].copy()
    work["patient_id"] = work["patient_id"].astype(str).str.strip()
    work["filestem"] = work["filestem"].astype(str).str.strip()
    work["study_number"] = work["study_number"].astype(str).str.strip()
    work["laterality"] = work["laterality"].astype(str).str.strip()
    work["_proj"] = pd.to_numeric(work["projection"], errors="coerce")
    work["_initial"] = _is_flag_one(work["initial_exam"])
    work["_cast"] = _is_flag_one(work["cast"])
    work["_uncertain"] = _is_flag_one(work["diagnosis_uncertain"])
    work["_metal"] = _is_flag_one(work["metal"]) if "metal" in work.columns else False
    work["_fracture"] = _is_flag_one(work["fracture_visible"]).astype(int)

    # Deduplicate exact duplicate filestem rows if present, keeping first
    n_before_dedup = len(work)
    work = work.drop_duplicates(subset=["filestem"], keep="first")
    n_dup_dropped = n_before_dedup - len(work)

    key_cols = ["patient_id", "study_number", "laterality"]
    total_studies = int(work.groupby(key_cols, sort=False).ngroups)

    # Aggregate study-level flags for sequential filtering
    study_flags = (
        work.groupby(key_cols, sort=True)
        .agg(
            has_initial=("_initial", "any"),
            has_ap=("_proj", lambda s: (s == ap_code).any()),
            has_lat=("_proj", lambda s: (s == lat_code).any()),
            any_uncertain=("_uncertain", "any"),
            any_cast=("_cast", "any"),
            any_metal=("_metal", "any"),
        )
        .reset_index()
    )

    stats: dict[str, Any] = {
        "duplicate_filestem_rows_dropped": int(n_dup_dropped),
        "total_unique_studies": total_studies,
    }

    s = study_flags
    s_init = s[s["has_initial"]]
    stats["removed_not_initial_exam"] = int(len(s) - len(s_init))

    s_pair = s_init[s_init["has_ap"] & s_init["has_lat"]]
    stats["removed_missing_ap_or_lateral"] = int(len(s_init) - len(s_pair))

    s_cert = s_pair[~s_pair["any_uncertain"]]
    stats["removed_diagnosis_uncertain"] = int(len(s_pair) - len(s_cert))

    s_nocast = s_cert[~s_cert["any_cast"]]
    stats["removed_cast"] = int(len(s_cert) - len(s_nocast))

    kept_keys = s_nocast[key_cols + ["any_metal"]].copy()
    stats["kept_studies"] = int(len(kept_keys))

    # Join back to rows for kept studies only (and ensure initial_exam=1 views are prioritized)
    kept_rows = work.merge(kept_keys[key_cols], on=key_cols, how="inner")

    def _pick_first(view_df: pd.DataFrame) -> pd.DataFrame:
        # Prefer rows with initial_exam==1, then earliest filestem lexicographically
        return (
            view_df.sort_values(["_initial", "filestem"], ascending=[False, True])
            .groupby(key_cols, sort=True, as_index=False)
            .first()
        )

    ap_rows = _pick_first(kept_rows[kept_rows["_proj"] == ap_code])
    lat_rows = _pick_first(kept_rows[kept_rows["_proj"] == lat_code])

    ap_sel = ap_rows[key_cols + ["filestem", "_fracture", "age", "gender"]].rename(
        columns={"filestem": "ap_filestem", "_fracture": "ap_fracture"}
    )
    lat_sel = lat_rows[key_cols + ["filestem", "_fracture"]].rename(
        columns={"filestem": "lat_filestem", "_fracture": "lat_fracture"}
    )

    studies_df = ap_sel.merge(lat_sel, on=key_cols, how="inner")
    studies_df = studies_df.merge(kept_keys[key_cols + ["any_metal"]], on=key_cols, how="left")
    studies_df["metal"] = studies_df.pop("any_metal").astype(int)
    studies_df["label"] = ((studies_df["ap_fracture"] == 1) | (studies_df["lat_fracture"] == 1)).astype(int)
    studies_df["views_disagree"] = (studies_df["ap_fracture"] != studies_df["lat_fracture"]).astype(int)

    split_map = splits_df.set_index("patient_id")["split"]
    studies_df["split"] = studies_df["patient_id"].map(split_map)

    ordered_cols = [
        "patient_id",
        "study_number",
        "laterality",
        "split",
        "ap_filestem",
        "lat_filestem",
        "ap_fracture",
        "lat_fracture",
        "label",
        "views_disagree",
        "age",
        "gender",
        "metal",
    ]
    studies_df = studies_df[ordered_cols].sort_values(key_cols).reset_index(drop=True)

    # Disagreement stats
    n_disagree = int(studies_df["views_disagree"].sum())
    n_ap_only = int(((studies_df["ap_fracture"] == 1) & (studies_df["lat_fracture"] == 0)).sum())
    n_lat_only = int(((studies_df["ap_fracture"] == 0) & (studies_df["lat_fracture"] == 1)).sum())
    n_both = int(((studies_df["ap_fracture"] == 1) & (studies_df["lat_fracture"] == 1)).sum())
    stats["label_positive_studies"] = int(studies_df["label"].sum())
    stats["views_disagree_count"] = n_disagree
    stats["views_disagree_rate"] = float(n_disagree / max(len(studies_df), 1))
    stats["ap_only_fracture"] = n_ap_only
    stats["lat_only_fracture"] = n_lat_only
    stats["both_views_fracture"] = n_both

    # Count studies with >1 image for AP or lateral among kept studies
    ap_counts = kept_rows[kept_rows["_proj"] == ap_code].groupby(key_cols).size()
    lat_counts = kept_rows[kept_rows["_proj"] == lat_code].groupby(key_cols).size()
    stats["studies_with_multiple_ap"] = int((ap_counts > 1).sum())
    stats["studies_with_multiple_lat"] = int((lat_counts > 1).sum())

    print("=== Study Filtering Funnel ===")
    print(f"Total unique (patient_id, study_number, laterality): {stats['total_unique_studies']}")
    print(f"  Removed (not initial_exam=1):        {stats['removed_not_initial_exam']}")
    print(f"  Removed (missing AP or lateral):     {stats['removed_missing_ap_or_lateral']}")
    print(f"  Removed (diagnosis_uncertain=1):     {stats['removed_diagnosis_uncertain']}")
    print(f"  Removed (cast=1):                    {stats['removed_cast']}")
    print(f"  Kept first-visit AP+lateral studies: {stats['kept_studies']}")
    print(
        f"  Multi-image tie-breaks: AP={stats['studies_with_multiple_ap']}, "
        f"lateral={stats['studies_with_multiple_lat']}"
    )
    print(f"  Study-level fracture=1: {stats['label_positive_studies']} / {stats['kept_studies']}")
    print(
        f"  AP vs lateral disagreement: {n_disagree} ({100.0 * stats['views_disagree_rate']:.2f}%) "
        f"[AP-only={n_ap_only}, lat-only={n_lat_only}, both={n_both}]"
    )

    print("\n=== Kept Studies by Split ===")
    for split_name in ["train", "val", "test"]:
        sub = studies_df[studies_df["split"] == split_name]
        pos = int(sub["label"].sum())
        print(f"  {split_name:5s}: {len(sub):5d} studies, fracture=1: {pos} ({100.0 * pos / max(len(sub), 1):.1f}%)")
    print()

    return studies_df, stats


def validate_outputs(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    studies_df: pd.DataFrame,
    ap_code: int = 1,
    lat_code: int = 2,
) -> None:
    """Assert core invariants: no patient leak across splits; 1 AP + 1 lateral per study."""
    # 1. No patient in two splits
    patient_split_counts = splits_df.groupby("patient_id")["split"].nunique()
    leaked = patient_split_counts[patient_split_counts > 1]
    if not leaked.empty:
        raise AssertionError(f"Patients assigned to multiple splits: {leaked.index.tolist()[:10]}")

    # 2. All studies have valid split matching splits.csv
    if studies_df["split"].isna().any():
        raise AssertionError("Found studies with missing split assignment.")

    split_lookup = splits_df.set_index("patient_id")["split"].to_dict()
    for pid, sp in zip(studies_df["patient_id"], studies_df["split"]):
        if split_lookup.get(pid) != sp:
            raise AssertionError(f"Split mismatch for patient {pid}: {sp} != {split_lookup.get(pid)}")

    # 3. Every study row is unique and has exactly one AP filestem and one lateral filestem
    key_cols = ["patient_id", "study_number", "laterality"]
    if studies_df.duplicated(subset=key_cols).any():
        raise AssertionError("Duplicate (patient_id, study_number, laterality) rows in studies.csv.")

    if _is_blank(studies_df["ap_filestem"]).any() or _is_blank(studies_df["lat_filestem"]).any():
        raise AssertionError("Found study with missing AP or lateral filestem.")

    if (studies_df["ap_filestem"] == studies_df["lat_filestem"]).any():
        raise AssertionError("Found study where ap_filestem equals lat_filestem.")

    # Verify projection codes against source CSV
    stem_to_proj = (
        df.loc[~_is_blank(df["filestem"])]
        .drop_duplicates(subset=["filestem"], keep="first")
        .set_index(df.loc[~_is_blank(df["filestem"])].drop_duplicates(subset=["filestem"], keep="first")["filestem"].astype(str).str.strip())["projection"]
    )
    stem_to_proj = pd.to_numeric(stem_to_proj, errors="coerce").to_dict()

    for ap_s in studies_df["ap_filestem"]:
        if stem_to_proj.get(ap_s) != ap_code:
            raise AssertionError(f"ap_filestem {ap_s} has projection {stem_to_proj.get(ap_s)}, expected {ap_code}")
    for lat_s in studies_df["lat_filestem"]:
        if stem_to_proj.get(lat_s) != lat_code:
            raise AssertionError(f"lat_filestem {lat_s} has projection {stem_to_proj.get(lat_s)}, expected {lat_code}")

    print("PASS: All validation assertions passed (no patient leak; 1 AP + 1 lateral per study).")


def run_audit(
    data_path: str | Path,
    out_dir: str | Path,
    seed: int,
    config_path: str | Path | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run complete Phase 1 audit and save splits.csv, studies.csv, and audit_report.json."""
    cfg = load_config(config_path)
    expected_cols = list(cfg["data"]["expected_columns"])
    proj_codes = cfg["data"]["projection_codes"]
    ap_code = int(proj_codes["ap"])
    lat_code = int(proj_codes["lateral"])
    ratios = cfg["data"]["split_ratios"]
    img_exts = tuple(cfg["data"]["image_extensions"])

    csv_path, image_files = _resolve_data_paths(data_path, img_exts)
    df = pd.read_csv(csv_path, dtype=object)

    if smoke_test:
        print(f"*** SMOKE TEST MODE: limiting to first {cfg['training']['smoke_test_samples']} patients ***\n")
        unique_pids = df["patient_id"].dropna().astype(str).unique()[: cfg["training"]["smoke_test_samples"]]
        df = df[df["patient_id"].astype(str).isin(unique_pids)].reset_index(drop=True)
        allowed_stems = set(df["filestem"].dropna().astype(str).str.strip().tolist())
        image_files = [p for p in image_files if p.stem in allowed_stems]

    schema_report = inspect_schema(df, expected_cols)
    if schema_report["missing_expected_columns"]:
        raise ValueError(
            "dataset.csv is missing expected columns: "
            f"{schema_report['missing_expected_columns']}. "
            "Stopping per instructions — please share the printed schema."
        )

    integrity_report = check_integrity(df, image_files, hash_images=True)
    crosstables = compute_crosstables(df)

    splits_df = make_patient_splits(
        df,
        seed=seed,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
    )
    studies_df, study_stats = build_studies(df, splits_df, ap_code=ap_code, lat_code=lat_code)
    validate_outputs(df, splits_df, studies_df, ap_code=ap_code, lat_code=lat_code)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    splits_path = out_path / "splits.csv"
    studies_path = out_path / "studies.csv"
    report_path = out_path / "audit_report.json"

    splits_df.to_csv(splits_path, index=False)
    studies_df.to_csv(studies_path, index=False)

    report = {
        "seed": seed,
        "smoke_test": smoke_test,
        "dataset_csv": str(csv_path),
        "schema": schema_report,
        "integrity": integrity_report,
        "crosstables": crosstables,
        "study_funnel": study_stats,
        "outputs": {
            "splits_csv": str(splits_path),
            "studies_csv": str(studies_path),
            "audit_report_json": str(report_path),
        },
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved:\n  - {splits_path}\n  - {studies_path}\n  - {report_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1: GRAZPEDWRI-DX audit & split")
    parser.add_argument("--data", required=True, help="Path to data root (e.g. /kaggle/input) or dataset.csv")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/audit)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for patient split")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--smoke-test", action="store_true", help="Run on a tiny subset of patients")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_audit(
        data_path=args.data,
        out_dir=args.out,
        seed=args.seed,
        config_path=args.config,
        smoke_test=args.smoke_test,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
