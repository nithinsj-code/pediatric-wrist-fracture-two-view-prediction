"""Phase 5: Training-data comparison (all train-patient exams incl. follow-ups & casts).

Reuses the exact same Phase 4 model architectures, hyperparameters, seeds,
checkpoint/resume logic, and evaluates on the SAME 720 first-visit val studies.

Usage (Kaggle):
    python -m src.train_all_exams \
        --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --out /kaggle/working/phase5 \
        --cache /kaggle/temp/img_cache \
        --seeds 1,2,3 \
        --model all \
        --phase4-dir /kaggle/working/phase4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit import _is_blank, _is_flag_one, _resolve_data_paths
from src.config import load_config
from src.data import build_cache_for_filestems, index_image_files


def build_all_train_exams(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    ap_code: int = 1,
    lat_code: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build all-exam train views (for A) and AP+lateral pairs (for C) using train patients ONLY."""
    split_clean = splits_df.copy()
    split_clean["patient_id"] = split_clean["patient_id"].astype(str).str.strip()
    train_pids = set(split_clean.loc[split_clean["split"] == "train", "patient_id"].tolist())
    heldout_pids = set(split_clean.loc[split_clean["split"].isin(["val", "test"]), "patient_id"].tolist())
    assert train_pids.isdisjoint(heldout_pids), "Patient leakage detected between train and val/test!"

    work = df.loc[~_is_blank(df["patient_id"]) & ~_is_blank(df["filestem"])].copy()
    work["patient_id"] = work["patient_id"].astype(str).str.strip()
    work["filestem"] = work["filestem"].astype(str).str.strip()
    work["study_number"] = work["study_number"].astype(str).str.strip()
    work["laterality"] = work["laterality"].astype(str).str.strip()
    work["_proj"] = pd.to_numeric(work["projection"], errors="coerce")
    work["_initial"] = _is_flag_one(work["initial_exam"]).astype(int)
    work["_cast"] = _is_flag_one(work["cast"]).astype(int)
    work["_uncertain"] = _is_flag_one(work["diagnosis_uncertain"]).astype(int)
    work["_fracture"] = _is_flag_one(work["fracture_visible"]).astype(int)

    # Strictly filter to train patients only
    work = work[work["patient_id"].isin(train_pids)].drop_duplicates(subset=["filestem"], keep="first").reset_index(drop=True)
    assert set(work["patient_id"].unique()).isdisjoint(heldout_pids)

    # All views for Model A (includes follow-ups, casts, and all projections)
    train_views = work[["patient_id", "study_number", "laterality", "filestem", "_fracture", "_proj", "_initial", "_cast", "_uncertain"]].rename(
        columns={"_fracture": "label", "_proj": "projection", "_initial": "initial_exam", "_cast": "cast", "_uncertain": "diagnosis_uncertain"}
    )
    train_views["split"] = "train"

    # All AP+lateral pairs for Model C (includes follow-ups and casts)
    key_cols = ["patient_id", "study_number", "laterality"]
    ap_rows = (
        work[work["_proj"] == ap_code]
        .sort_values("filestem")
        .groupby(key_cols, sort=True, as_index=False)
        .first()
    )
    lat_rows = (
        work[work["_proj"] == lat_code]
        .sort_values("filestem")
        .groupby(key_cols, sort=True, as_index=False)
        .first()
    )
    ap_sel = ap_rows[key_cols + ["filestem", "_fracture", "_initial", "_cast"]].rename(
        columns={"filestem": "ap_filestem", "_fracture": "ap_fracture", "_initial": "ap_initial", "_cast": "ap_cast"}
    )
    lat_sel = lat_rows[key_cols + ["filestem", "_fracture", "_initial", "_cast"]].rename(
        columns={"filestem": "lat_filestem", "_fracture": "lat_fracture", "_initial": "lat_initial", "_cast": "lat_cast"}
    )
    train_pairs = ap_sel.merge(lat_sel, on=key_cols, how="inner")
    train_pairs["label"] = ((train_pairs["ap_fracture"] == 1) | (train_pairs["lat_fracture"] == 1)).astype(int)
    train_pairs["views_disagree"] = (train_pairs["ap_fracture"] != train_pairs["lat_fracture"]).astype(int)
    train_pairs["any_initial"] = ((train_pairs["ap_initial"] == 1) | (train_pairs["lat_initial"] == 1)).astype(int)
    train_pairs["any_cast"] = ((train_pairs["ap_cast"] == 1) | (train_pairs["lat_cast"] == 1)).astype(int)
    train_pairs["split"] = "train"
    train_pairs = train_pairs.sort_values(key_cols).reset_index(drop=True)

    stats = {
        "train_patients_in_split": int(len(train_pids)),
        "train_views_total": int(len(train_views)),
        "train_views_fracture_pos": int(train_views["label"].sum()),
        "train_views_initial_exam": int(train_views["initial_exam"].sum()),
        "train_views_cast": int(train_views["cast"].sum()),
        "train_pairs_total": int(len(train_pairs)),
        "train_pairs_fracture_pos": int(train_pairs["label"].sum()),
        "train_pairs_initial_exam": int(train_pairs["any_initial"].sum()),
        "train_pairs_cast": int(train_pairs["any_cast"].sum()),
    }
    return train_views, train_pairs, stats


def _ensure_all_stems_cached(
    filestems: list[str],
    data_root: str | Path,
    cache_dir: Path,
    img_size: int,
    image_extensions: tuple[str, ...],
) -> None:
    unique_stems = sorted(set(filestems))
    missing = [s for s in unique_stems if not (cache_dir / f"{s}.npy").exists()]
    if not missing:
        print(f"Cache OK: all {len(unique_stems)} images present in {cache_dir}")
        return
    print(f"Cache missing {len(missing)}/{len(unique_stems)} images in {cache_dir}; building from {data_root} ...")
    stem_to_path = index_image_files(data_root, image_extensions=image_extensions)
    summary = build_cache_for_filestems(missing, stem_to_path, cache_dir, img_size=img_size)
    print(f"Cache updated: +{summary['newly_built']} files, subset size={summary['total_cache_mb']} MB")


def _compare_phase5_vs_phase4(phase5_report: dict[str, Any], phase4_dir: Path | None, out_dir: Path) -> None:
    if phase4_dir is None:
        return
    p4_json = phase4_dir / "phase4_val_comparison.json"
    if not p4_json.exists():
        print(f"Note: {p4_json} not found; skipping Phase 5 vs Phase 4 table.")
        return
    p4 = json.loads(p4_json.read_text(encoding="utf-8"))
    print("\n=== Phase 5 (all train exams) vs Phase 4 (first-visit train only) on SAME val studies ===")
    comparison: dict[str, Any] = {}
    for k in ("A_ap", "A_lat", "B_mean", "B_max", "C"):
        m4 = p4["summary_auroc"].get(k, {}).get("mean")
        m5 = phase5_report["summary_auroc"].get(k, {}).get("mean")
        if m4 is not None and m5 is not None:
            diff = float(m5) - float(m4)
            print(f"  {k:7s}: P4={m4:.4f} -> P5={m5:.4f} (delta={diff:+.4f})")
            comparison[k] = {"phase4_mean": float(m4), "phase5_mean": float(m5), "delta": diff}
    comp_path = out_dir / "phase5_vs_phase4.json"
    with comp_path.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    print(f"Saved: {comp_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5: Retrain A & C on all train-patient exams")
    parser.add_argument("--data", required=True, help="GRAZPEDWRI-DX root path")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/phase5)")
    parser.add_argument("--seed", type=int, default=1, help="Single seed (for --smoke-test)")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds, e.g. 1,2,3")
    parser.add_argument("--model", choices=["A", "C", "all"], default="all", help="Which model(s) to train")
    parser.add_argument("--cache", default=None, help="16-bit cache directory (default: /kaggle/temp/img_cache)")
    parser.add_argument("--splits", default=None, help="Path to frozen splits.csv (default: data/splits.csv)")
    parser.add_argument("--studies", default=None, help="Path to frozen studies.csv (default: data/studies.csv)")
    parser.add_argument("--phase4-dir", default=None, help="Optional Phase 4 output dir for delta comparison")
    parser.add_argument("--resume-from", default=None, help="Previous Kaggle notebook version output dir to resume from")
    parser.add_argument("--max-hours", type=float, default=None, help="Clean stop limit in hours (default: 11.0)")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny subset, 1 epoch sanity run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch
    from src.train import _pick_balanced_subset, compare_phase4_on_val, train_single_run

    start_time = time.time()
    args = parse_args(argv)
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    splits_path = Path(args.splits) if args.splits else Path(cfg["paths"]["splits_csv"])
    studies_path = Path(args.studies) if args.studies else Path(cfg["paths"]["studies_csv"])
    splits_df = pd.read_csv(splits_path)
    studies_df = pd.read_csv(studies_path)
    val_studies = studies_df[studies_df["split"] == "val"].reset_index(drop=True)

    img_exts = tuple(cfg["data"]["image_extensions"])
    csv_path, _ = _resolve_data_paths(args.data, img_exts)
    raw_df = pd.read_csv(csv_path, dtype=object)

    train_views, train_pairs, data_stats = build_all_train_exams(
        raw_df,
        splits_df,
        ap_code=int(cfg["data"]["projection_codes"]["ap"]),
        lat_code=int(cfg["data"]["projection_codes"]["lateral"]),
    )
    print("=== Phase 5 All-Exams Train Data Summary ===")
    print(json.dumps(data_stats, indent=2))

    if args.smoke_test:
        print("*** SMOKE TEST MODE: tiny subset, 1 epoch ***")
        train_views = _pick_balanced_subset(train_views, 32, seed=args.seed)
        train_pairs = _pick_balanced_subset(train_pairs, 32, seed=args.seed)
        val_studies = _pick_balanced_subset(val_studies, 16, seed=args.seed)

    cache_dir = Path(args.cache) if args.cache else Path(cfg["paths"]["kaggle_temp_cache"])
    needed_stems = (
        train_views["filestem"].astype(str).tolist()
        + train_pairs["ap_filestem"].astype(str).tolist()
        + train_pairs["lat_filestem"].astype(str).tolist()
        + val_studies["ap_filestem"].astype(str).tolist()
        + val_studies["lat_filestem"].astype(str).tolist()
    )
    _ensure_all_stems_cached(needed_stems, args.data, cache_dir, int(cfg["training"]["img_size"]), img_exts)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "phase5_data_stats.json").open("w", encoding="utf-8") as f:
        json.dump(data_stats, f, indent=2)

    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else ([args.seed] if args.smoke_test else [int(s) for s in cfg["seeds"]["models"]])
    )
    max_hours = float(args.max_hours) if args.max_hours is not None else float(cfg["training"]["max_session_hours"])
    resume_root = Path(args.resume_from) if args.resume_from else None
    model_types = ["A", "C"] if args.model == "all" else [args.model]

    for m_type in model_types:
        for s in seeds:
            run_dir = out_dir / f"model_{m_type}_seed{s}"
            res = train_single_run(
                model_type=m_type,
                seed=s,
                train_studies=train_pairs,
                val_studies=val_studies,
                cache_dir=cache_dir,
                run_dir=run_dir,
                cfg=cfg,
                device=device,
                start_time=start_time,
                max_hours=max_hours,
                resume_root=resume_root,
                smoke_test=args.smoke_test,
                train_views_override=train_views if m_type == "A" else None,
            )
            if res.get("status") == "stopped_before_time_limit":
                print("Exiting cleanly before time limit. Re-run with --resume-from to continue.")
                return 0

    if not args.smoke_test:
        p5_report = compare_phase4_on_val(out_dir, seeds=seeds, n_bootstrap=int(cfg["phase4"]["bootstrap_resamples"]))
        _compare_phase5_vs_phase4(p5_report, Path(args.phase4_dir) if args.phase4_dir else None, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
