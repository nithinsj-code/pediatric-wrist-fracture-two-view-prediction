"""Phase 7: One-shot final test evaluation with frozen models, temperatures, and thresholds.

Strictly adheres to ANALYSIS_PLAN.md:
- Never refits temperature, combiner choice, or decision thresholds on test.
- Reports per-seed mean/std/min/max and seed-averaged patient-level bootstrap 95% CIs.
- Computes paired AUROC differences C - A and C - B (claim improvement iff CI_low > 0).
- Evaluates pre-specified subgroups: age band (<5, 5-10, >10), sex, metal (+ view disagreement).
- Writes PHASE7_LOCKED.json after running once.

Usage (Kaggle):
    python -m src.eval_test \
        --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --models-dir /kaggle/working/phase5 \
        --calibration /kaggle/working/phase6/frozen_val_calibration.json \
        --out /kaggle/working/phase7 \
        --cache /kaggle/temp/img_cache \
        --seeds 1,2,3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.calibration import apply_temperature, confusion_at_threshold, evaluate_needs_review_band, prob_to_logit
from src.config import load_config
from src.metrics import paired_patient_bootstrap_auroc_diff, safe_auroc, sigmoid_np


def _age_band(age_val: Any) -> str:
    try:
        a = float(age_val)
    except (TypeError, ValueError):
        return "unknown"
    if np.isnan(a):
        return "unknown"
    if a < 5.0:
        return "<5"
    if a <= 10.0:
        return "5-10"
    return ">10"


def _disagreement_group(row: pd.Series) -> str:
    ap = int(row.get("ap_fracture", 0))
    lat = int(row.get("lat_fracture", 0))
    if ap == 1 and lat == 0:
        return "AP_only"
    if ap == 0 and lat == 1:
        return "LAT_only"
    return "concordant"


def patient_bootstrap_metrics(
    patient_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr: float,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimates and patient-level bootstrap 95% CIs for AUROC, sens, spec, Brier."""
    pids = np.asarray(patient_ids).astype(str)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)

    cm_point = confusion_at_threshold(y, p, thr)
    point = {
        "auroc": safe_auroc(y, p),
        "sensitivity": float(cm_point["sensitivity"]),
        "specificity": float(cm_point["specificity"]),
        "brier": float(brier_score_loss(y, p)),
        "confusion": cm_point,
    }

    unique_pids = np.unique(pids)
    pid_to_idx = [np.where(pids == pid)[0] for pid in unique_pids]
    n_p = len(unique_pids)

    rng = np.random.default_rng(seed)
    aurocs, senss, specs, briers = [], [], [], []
    for _ in range(n_resamples):
        sampled = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pid_to_idx[i] for i in sampled])
        yb = y[idx]
        pb = p[idx]
        if np.unique(yb).size < 2:
            continue
        cmb = confusion_at_threshold(yb, pb, thr)
        aurocs.append(safe_auroc(yb, pb))
        senss.append(cmb["sensitivity"])
        specs.append(cmb["specificity"])
        briers.append(float(brier_score_loss(yb, pb)))

    def _ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    return {
        **point,
        "ci_95": {
            "auroc": _ci(aurocs),
            "sensitivity": _ci(senss),
            "specificity": _ci(specs),
            "brier": _ci(briers),
        },
        "valid_resamples": int(len(aurocs)),
    }


def _summarize_seed_list(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_seeds": len(seed_rows)}
    for metric in ("auroc", "sensitivity", "specificity", "brier"):
        vals = np.asarray([float(r[metric]) for r in seed_rows], dtype=np.float64)
        out[metric] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out


def evaluate_frozen_test_predictions(
    test_studies: pd.DataFrame,
    preds_a_by_seed: dict[int, pd.DataFrame],
    preds_c_by_seed: dict[int, pd.DataFrame],
    frozen_cal: dict[str, Any],
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pure NumPy/Pandas Phase 7 evaluation using frozen val temperatures and thresholds."""
    seeds = sorted(set(preds_a_by_seed.keys()) & set(preds_c_by_seed.keys()))
    if not seeds:
        raise ValueError("No common seeds between Model A and Model C test predictions.")

    y = test_studies["label"].to_numpy(dtype=int)
    pids = test_studies["patient_id"].to_numpy()
    best_a = frozen_cal["selected_on_val"]["best_A"]
    best_b = frozen_cal["selected_on_val"]["best_B"]

    def _get_frozen_params(name: str) -> tuple[float, float, float, float]:
        if name in frozen_cal["models"]:
            m = frozen_cal["models"][name]
            return (
                float(m["temperature"]),
                float(m["threshold_sens95"]["threshold"]),
                float(m["needs_review_band"]["band_low"]),
                float(m["needs_review_band"]["band_high"]),
            )
        return 1.0, 0.5, 0.3, 0.7

    # Per-seed evaluation
    per_seed_metrics: dict[str, list[dict[str, Any]]] = {
        "A_ap": [],
        "A_lat": [],
        "B_mean": [],
        "B_max": [],
        "C": [],
    }
    ap_logits_seeds, lat_logits_seeds, c_logits_seeds = [], [], []
    ap_probs_seeds, lat_probs_seeds = [], []

    for s in seeds:
        dfa = preds_a_by_seed[s].reset_index(drop=True)
        dfc = preds_c_by_seed[s].reset_index(drop=True)
        la = dfa["ap_logit"].to_numpy(dtype=np.float64)
        ll = dfa["lat_logit"].to_numpy(dtype=np.float64)
        pa = dfa["ap_prob"].to_numpy(dtype=np.float64)
        pl = dfa["lat_prob"].to_numpy(dtype=np.float64)
        lc = dfc["logit"].to_numpy(dtype=np.float64)

        ap_logits_seeds.append(la)
        lat_logits_seeds.append(ll)
        ap_probs_seeds.append(pa)
        lat_probs_seeds.append(pl)
        c_logits_seeds.append(lc)

        raw_map = {
            "A_ap": la,
            "A_lat": ll,
            "B_mean": prob_to_logit(0.5 * (pa + pl)),
            "B_max": prob_to_logit(np.maximum(pa, pl)),
            "C": lc,
        }
        for name, logits in raw_map.items():
            temp, thr, _, _ = _get_frozen_params(name)
            p_cal = apply_temperature(logits, temp) if name in frozen_cal["models"] else sigmoid_np(logits)
            cm = confusion_at_threshold(y, p_cal, thr)
            per_seed_metrics[name].append(
                {
                    "seed": int(s),
                    "auroc": safe_auroc(y, p_cal),
                    "sensitivity": float(cm["sensitivity"]),
                    "specificity": float(cm["specificity"]),
                    "brier": float(brier_score_loss(y, p_cal)),
                    "confusion": cm,
                }
            )

    # Seed-averaged logits -> apply frozen val temperatures & thresholds
    ap_logit_avg = np.mean(ap_logits_seeds, axis=0)
    lat_logit_avg = np.mean(lat_logits_seeds, axis=0)
    ap_prob_avg = np.mean(ap_probs_seeds, axis=0)
    lat_prob_avg = np.mean(lat_probs_seeds, axis=0)
    c_logit_avg = np.mean(c_logits_seeds, axis=0)

    ensemble_logits = {
        "A_ap": ap_logit_avg,
        "A_lat": lat_logit_avg,
        "B_mean": prob_to_logit(0.5 * (ap_prob_avg + lat_prob_avg)),
        "B_max": prob_to_logit(np.maximum(ap_prob_avg, lat_prob_avg)),
        "C": c_logit_avg,
    }

    models_report: dict[str, Any] = {}
    ensemble_probs: dict[str, np.ndarray] = {}
    for name, logits in ensemble_logits.items():
        temp, thr, b_lo, b_hi = _get_frozen_params(name)
        is_frozen = name in frozen_cal["models"]
        p_cal = apply_temperature(logits, temp) if is_frozen else sigmoid_np(logits)
        ensemble_probs[name] = p_cal
        boot = patient_bootstrap_metrics(pids, y, p_cal, thr=thr, n_resamples=n_bootstrap, seed=bootstrap_seed)
        band = evaluate_needs_review_band(y, p_cal, b_lo, b_hi, decision_thr=thr) if is_frozen else None
        models_report[name] = {
            "frozen_calibration_applied": is_frozen,
            "temperature": temp,
            "threshold_sens95": thr,
            "per_seed": per_seed_metrics[name],
            "seed_summary": _summarize_seed_list(per_seed_metrics[name]),
            "seed_averaged_bootstrap": boot,
            "needs_review_band_test": band,
        }

    # Pre-specified paired bootstrap differences
    paired_diffs = {
        "C_minus_A_selected": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs[best_a], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
        "C_minus_B_selected": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs[best_b], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
        "C_minus_A_ap": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs["A_ap"], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
        "C_minus_A_lat": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs["A_lat"], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
        "C_minus_B_mean": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs["B_mean"], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
        "C_minus_B_max": paired_patient_bootstrap_auroc_diff(
            pids, y, ensemble_probs["C"], ensemble_probs["B_max"], n_resamples=n_bootstrap, seed=bootstrap_seed
        ),
    }

    # Subgroups: age band, sex, metal, plus exploratory view disagreement
    sub_df = test_studies.copy().reset_index(drop=True)
    sub_df["age_band"] = sub_df["age"].apply(_age_band)
    sub_df["sex"] = sub_df["gender"].astype(str).str.strip()
    sub_df["metal_grp"] = sub_df["metal"].apply(lambda v: "metal=1" if str(v).strip() in ("1", "1.0", "True") else "metal=0")
    sub_df["view_group"] = sub_df.apply(_disagreement_group, axis=1)

    subgroup_rows: list[dict[str, Any]] = []
    for factor in ("age_band", "sex", "metal_grp", "view_group"):
        for val in sorted(sub_df[factor].unique()):
            mask = (sub_df[factor] == val).to_numpy()
            y_sub = y[mask]
            n_sub = int(mask.sum())
            n_pos = int(y_sub.sum())
            row: dict[str, Any] = {"factor": factor, "subgroup": val, "n": n_sub, "n_pos": n_pos}
            for m_name in (best_a, best_b, "C"):
                row[f"auroc_{m_name}"] = safe_auroc(y_sub, ensemble_probs[m_name][mask])
            subgroup_rows.append(row)

    report = {
        "n_test_studies": int(len(test_studies)),
        "n_test_patients": int(len(np.unique(pids))),
        "n_test_fracture_pos": int(y.sum()),
        "seeds": seeds,
        "selected_on_val": {"best_A": best_a, "best_B": best_b},
        "models": models_report,
        "paired_differences": paired_diffs,
    }
    return report, pd.DataFrame(subgroup_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 7: One-shot final test evaluation")
    parser.add_argument("--data", required=True, help="GRAZPEDWRI-DX root path")
    parser.add_argument("--models-dir", required=True, help="Frozen trained models dir (e.g. /kaggle/working/phase5)")
    parser.add_argument("--calibration", required=True, help="Frozen Phase 6 calibration JSON path")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/phase7)")
    parser.add_argument("--cache", default="/kaggle/temp/img_cache", help="16-bit cache directory")
    parser.add_argument("--studies", default=None, help="Path to frozen studies.csv")
    parser.add_argument("--seeds", default="1,2,3", help="Comma-separated seeds")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import torch
    from src.models import SingleViewNet, TwoViewFusionNet
    from src.train import _ensure_cache_ready, _predict_model_a_on_studies, _predict_model_c_on_studies

    args = parse_args(argv)
    out_dir = Path(args.out)
    lock_path = out_dir / "PHASE7_LOCKED.json"
    if lock_path.exists():
        raise RuntimeError(
            f"Phase 7 has already been run and locked ({lock_path}). "
            "Per ANALYSIS_PLAN.md, the final test set is evaluated ONCE."
        )

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["mixed_precision"]) and device.type == "cuda"
    models_dir = Path(args.models_dir)
    frozen_cal = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    studies_path = Path(args.studies) if args.studies else Path(cfg["paths"]["studies_csv"])
    test_studies = pd.read_csv(studies_path)
    test_studies = test_studies[test_studies["split"] == "test"].reset_index(drop=True)
    print(f"Loaded {len(test_studies)} frozen TEST studies across {test_studies['patient_id'].nunique()} patients.")

    cache_dir = Path(args.cache)
    _ensure_cache_ready(
        test_studies,
        data_root=args.data,
        cache_dir=cache_dir,
        img_size=int(cfg["training"]["img_size"]),
        image_extensions=tuple(cfg["data"]["image_extensions"]),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    preds_a_by_seed: dict[int, pd.DataFrame] = {}
    preds_c_by_seed: dict[int, pd.DataFrame] = {}

    for s in seeds:
        ckpt_a = models_dir / f"model_A_seed{s}" / "best_model.pt"
        model_a = SingleViewNet(pretrained=False, dropout=float(cfg["phase4"]["dropout_single"])).to(device)
        model_a.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
        df_a = _predict_model_a_on_studies(
            model_a, test_studies, cache_dir, int(cfg["training"]["batch_size_single"]), 2, device, use_amp
        )
        df_a.to_csv(out_dir / f"test_preds_A_seed{s}.csv", index=False)
        preds_a_by_seed[s] = df_a

        ckpt_c = models_dir / f"model_C_seed{s}" / "best_model.pt"
        model_c = TwoViewFusionNet(
            pretrained=False,
            hidden_dim=int(cfg["phase4"]["fusion_hidden"]),
            dropout=float(cfg["phase4"]["dropout_fusion"]),
        ).to(device)
        model_c.load_state_dict(torch.load(ckpt_c, map_location=device, weights_only=True))
        df_c = _predict_model_c_on_studies(
            model_c, test_studies, cache_dir, int(cfg["training"]["batch_size_pair"]), 2, device, use_amp
        )
        df_c.to_csv(out_dir / f"test_preds_C_seed{s}.csv", index=False)
        preds_c_by_seed[s] = df_c
        print(f"Predicted test set for seed {s}.")

    report, subgroups_df = evaluate_frozen_test_predictions(
        test_studies=test_studies,
        preds_a_by_seed=preds_a_by_seed,
        preds_c_by_seed=preds_c_by_seed,
        frozen_cal=frozen_cal,
        n_bootstrap=int(cfg["phase4"]["bootstrap_resamples"]),
        bootstrap_seed=42,
    )

    res_path = out_dir / "phase7_test_results.json"
    sub_path = out_dir / "phase7_subgroups.csv"
    with res_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    subgroups_df.to_csv(sub_path, index=False)
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump({"locked": True, "n_test_studies": report["n_test_studies"], "seeds": seeds}, f, indent=2)

    print("\n=== PHASE 7 FINAL TEST RESULTS (ONCE, FROZEN) ===")
    for name in ("A_ap", "A_lat", "B_mean", "B_max", "C"):
        m = report["models"][name]
        ss = m["seed_summary"]
        bt = m["seed_averaged_bootstrap"]
        ci = bt["ci_95"]
        cm = bt["confusion"]
        print(
            f"\n{name} (T={m['temperature']:.3f}, thr95={m['threshold_sens95']:.3f}, frozen_cal={m['frozen_calibration_applied']}):\n"
            f"  Seeds AUROC : {ss['auroc']['mean']:.4f} ± {ss['auroc']['std']:.4f} [{ss['auroc']['min']:.4f}, {ss['auroc']['max']:.4f}]\n"
            f"  Seeds Sens  : {ss['sensitivity']['mean']:.4f} ± {ss['sensitivity']['std']:.4f} | Spec: {ss['specificity']['mean']:.4f} ± {ss['specificity']['std']:.4f} | Brier: {ss['brier']['mean']:.4f} ± {ss['brier']['std']:.4f}\n"
            f"  Ens AUROC   : {bt['auroc']:.4f} 95% CI {ci['auroc']}\n"
            f"  Ens Sens    : {bt['sensitivity']:.4f} 95% CI {ci['sensitivity']}\n"
            f"  Ens Spec    : {bt['specificity']:.4f} 95% CI {ci['specificity']}\n"
            f"  Ens Brier   : {bt['brier']:.4f} 95% CI {ci['brier']}\n"
            f"  Ens CM      : TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}"
        )
        if m["needs_review_band_test"] is not None:
            bd = m["needs_review_band_test"]
            print(
                f"  Review band : [{bd['band_low']:.3f}, {bd['band_high']:.3f}] "
                f"size={bd['n_in_band']}/{bd['n_total']} ({100*bd['band_fraction']:.1f}%) "
                f"err_cap={bd['errors_captured_in_band']}/{bd['errors_at_decision_thr']} ({100*bd['error_capture_rate']:.1f}%)"
            )

    print("\n=== Paired Differences (Patient-Level Bootstrap 95% CI) ===")
    for k, d in report["paired_differences"].items():
        print(
            f"  {k:20s}: diff={d['diff']:+.4f} 95% CI [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
            f"| improves_above_zero={d['improves_above_zero']}"
        )

    print("\n=== Subgroups (Seed-Averaged AUROC) ===")
    print(subgroups_df.to_string(index=False))
    print(f"\nSaved & locked:\n  - {res_path}\n  - {sub_path}\n  - {lock_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
