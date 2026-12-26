"""Phase 4 training & evaluation: Models A (single-view), B (fixed comb), C (learned fusion).

Features:
- Mixed precision (AMP) on T4 GPU
- Resumable per-epoch checkpoints (last_ckpt.pt + best_model.pt + history.json + done.json)
- Skips already-finished runs
- Supports --resume-from pointing to a previous Kaggle notebook version's output directory
- Clean stop before --max-hours (default 11.0 h)
- 32-sample overfit sanity test (--overfit-test)
- --smoke-test mode (tiny subset, 1 epoch)

Usage (Kaggle overfit check):
    python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --out /kaggle/working/phase4_overfit --seed 1 --overfit-test

Usage (Kaggle full run):
    python -m src.train --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --out /kaggle/working/phase4 --cache /kaggle/temp/img_cache --seeds 1,2,3 --model all
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import (
    PairedStudyDataset,
    SingleViewDataset,
    build_cache_for_filestems,
    expand_studies_to_views,
    index_image_files,
)
from src.metrics import (
    evaluate_model_a_val,
    paired_patient_bootstrap_auroc_diff,
    safe_auroc,
    select_best_key,
    sigmoid_np,
    summarize_seed_metrics,
)
from src.models import SingleViewNet, TwoViewFusionNet, set_seed


def _copy_if_resuming(resume_root: Path | None, run_name: str, run_dir: Path) -> None:
    """Copy checkpoint/state files from --resume-from if not already present in run_dir."""
    if resume_root is None:
        return
    src_dir = resume_root / run_name
    if not src_dir.exists():
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("last_ckpt.pt", "best_model.pt", "history.json", "val_preds.csv", "done.json"):
        src_f = src_dir / fname
        dst_f = run_dir / fname
        if src_f.exists() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)
            print(f"[resume] Copied {src_f} -> {dst_f}")


def _ensure_cache_ready(
    studies_df: pd.DataFrame,
    data_root: str | Path,
    cache_dir: str | Path,
    img_size: int,
    image_extensions: tuple[str, ...],
) -> None:
    """Ensure all required .npy files exist in cache_dir; rebuild only missing ones."""
    cache_p = Path(cache_dir)
    needed = sorted(
        set(studies_df["ap_filestem"].astype(str).tolist())
        | set(studies_df["lat_filestem"].astype(str).tolist())
    )
    missing = [s for s in needed if not (cache_p / f"{s}.npy").exists()]
    if not missing:
        print(f"Cache OK: all {len(needed)} images present in {cache_p}")
        return
    print(f"Cache missing {len(missing)}/{len(needed)} images in {cache_p}; rebuilding from {data_root} ...")
    stem_to_path = index_image_files(data_root, image_extensions=image_extensions)
    summary = build_cache_for_filestems(missing, stem_to_path, cache_p, img_size=img_size)
    print(f"Cache rebuilt: {summary['newly_built']} files, {summary['total_cache_mb']} MB")


@torch.no_grad()
def _predict_model_a_on_studies(
    model: nn.Module,
    val_studies: pd.DataFrame,
    cache_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> pd.DataFrame:
    """Predict AP and lateral probabilities on study pairs using Model A."""
    model.eval()
    ds = PairedStudyDataset(val_studies, cache_dir=cache_dir, is_train=False)
    loader = DataLoader(ds, batch_size=max(1, batch_size // 2), shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    ap_logits_list: list[np.ndarray] = []
    lat_logits_list: list[np.ndarray] = []
    for x_ap, x_lat, _ in loader:
        x_ap = x_ap.to(device, non_blocking=True)
        x_lat = x_lat.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            la = model(x_ap)
            ll = model(x_lat)
        ap_logits_list.append(la.float().cpu().numpy())
        lat_logits_list.append(ll.float().cpu().numpy())

    ap_logits = np.concatenate(ap_logits_list, axis=0)
    lat_logits = np.concatenate(lat_logits_list, axis=0)
    out = val_studies[["patient_id", "study_number", "laterality", "label", "ap_fracture", "lat_fracture", "views_disagree"]].copy().reset_index(drop=True)
    out["ap_logit"] = ap_logits
    out["lat_logit"] = lat_logits
    out["ap_prob"] = sigmoid_np(ap_logits)
    out["lat_prob"] = sigmoid_np(lat_logits)
    return out


@torch.no_grad()
def _predict_model_c_on_studies(
    model: nn.Module,
    val_studies: pd.DataFrame,
    cache_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> pd.DataFrame:
    """Predict study probabilities using Model C."""
    model.eval()
    ds = PairedStudyDataset(val_studies, cache_dir=cache_dir, is_train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    logits_list: list[np.ndarray] = []
    for x_ap, x_lat, _ in loader:
        x_ap = x_ap.to(device, non_blocking=True)
        x_lat = x_lat.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x_ap, x_lat)
        logits_list.append(logits.float().cpu().numpy())

    logits_all = np.concatenate(logits_list, axis=0)
    out = val_studies[["patient_id", "study_number", "laterality", "label", "ap_fracture", "lat_fracture", "views_disagree"]].copy().reset_index(drop=True)
    out["logit"] = logits_all
    out["prob"] = sigmoid_np(logits_all)
    return out


def _pick_balanced_subset(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick n balanced rows (half positive, half negative) for the overfit sanity check."""
    pos = df[df["label"] == 1].sample(n=min(n // 2, int((df["label"] == 1).sum())), random_state=seed)
    neg = df[df["label"] == 0].sample(n=min(n - len(pos), int((df["label"] == 0).sum())), random_state=seed)
    return pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_overfit_test(
    train_studies: pd.DataFrame,
    cache_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Verify both Model A and Model C can overfit 32 train samples."""
    p4 = cfg["phase4"]
    n_samples = int(p4["overfit_samples"])
    n_epochs = int(p4["overfit_epochs"])
    lr = float(p4["overfit_lr"])
    use_amp = bool(cfg["training"]["mixed_precision"]) and device.type == "cuda"

    results: dict[str, Any] = {}
    criterion = nn.BCEWithLogitsLoss()

    # --- Model A overfit (32 individual images) ---
    set_seed(seed)
    views_all = expand_studies_to_views(train_studies)
    views_32 = _pick_balanced_subset(views_all, n_samples, seed=seed)
    ds_a = SingleViewDataset(views_32, cache_dir=cache_dir, is_train=False)
    dl_a = DataLoader(ds_a, batch_size=min(16, len(ds_a)), shuffle=True, num_workers=0)
    model_a = SingleViewNet(pretrained=True, dropout=0.0).to(device)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=lr, weight_decay=0.0)
    scaler_a = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n=== Overfit Check: Model A ({len(views_32)} images, {n_epochs} epochs, lr={lr}) ===")
    hist_a = []
    for ep in range(1, n_epochs + 1):
        model_a.train()
        total_loss = 0.0
        for x, y in dl_a:
            x, y = x.to(device), y.to(device)
            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model_a(x)
                loss = criterion(logits, y)
            scaler_a.scale(loss).backward()
            scaler_a.step(opt_a)
            scaler_a.update()
            total_loss += float(loss.item()) * len(y)
        avg_loss = total_loss / len(views_32)
        if ep == 1 or ep % 5 == 0 or ep == n_epochs:
            model_a.eval()
            with torch.no_grad():
                probs, ys = [], []
                for x, y in DataLoader(ds_a, batch_size=32, shuffle=False):
                    probs.append(torch.sigmoid(model_a(x.to(device))).cpu().numpy())
                    ys.append(y.numpy())
                probs_np = np.concatenate(probs)
                ys_np = np.concatenate(ys)
                auroc = safe_auroc(ys_np, probs_np)
                acc = float(((probs_np >= 0.5) == ys_np).mean())
            print(f"  [A] epoch {ep:02d}/{n_epochs} | loss={avg_loss:.4f} | acc={acc:.3f} | auroc={auroc:.4f}")
            hist_a.append({"epoch": ep, "loss": avg_loss, "acc": acc, "auroc": auroc})
    passed_a = bool(hist_a[-1]["loss"] < 0.05 and hist_a[-1]["auroc"] >= 0.99)
    results["A"] = {"passed": passed_a, "final": hist_a[-1], "history": hist_a}

    # --- Model C overfit (32 study pairs) ---
    set_seed(seed)
    studies_32 = _pick_balanced_subset(train_studies, n_samples, seed=seed)
    ds_c = PairedStudyDataset(studies_32, cache_dir=cache_dir, is_train=False)
    dl_c = DataLoader(ds_c, batch_size=min(8, len(ds_c)), shuffle=True, num_workers=0)
    model_c = TwoViewFusionNet(pretrained=True, hidden_dim=int(p4["fusion_hidden"]), dropout=0.0).to(device)
    opt_c = torch.optim.AdamW(model_c.parameters(), lr=lr, weight_decay=0.0)
    scaler_c = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n=== Overfit Check: Model C ({len(studies_32)} studies, {n_epochs} epochs, lr={lr}) ===")
    hist_c = []
    for ep in range(1, n_epochs + 1):
        model_c.train()
        total_loss = 0.0
        for x_ap, x_lat, y in dl_c:
            x_ap, x_lat, y = x_ap.to(device), x_lat.to(device), y.to(device)
            opt_c.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model_c(x_ap, x_lat)
                loss = criterion(logits, y)
            scaler_c.scale(loss).backward()
            scaler_c.step(opt_c)
            scaler_c.update()
            total_loss += float(loss.item()) * len(y)
        avg_loss = total_loss / len(studies_32)
        if ep == 1 or ep % 5 == 0 or ep == n_epochs:
            model_c.eval()
            with torch.no_grad():
                probs, ys = [], []
                for x_ap, x_lat, y in DataLoader(ds_c, batch_size=16, shuffle=False):
                    probs.append(torch.sigmoid(model_c(x_ap.to(device), x_lat.to(device))).cpu().numpy())
                    ys.append(y.numpy())
                probs_np = np.concatenate(probs)
                ys_np = np.concatenate(ys)
                auroc = safe_auroc(ys_np, probs_np)
                acc = float(((probs_np >= 0.5) == ys_np).mean())
            print(f"  [C] epoch {ep:02d}/{n_epochs} | loss={avg_loss:.4f} | acc={acc:.3f} | auroc={auroc:.4f}")
            hist_c.append({"epoch": ep, "loss": avg_loss, "acc": acc, "auroc": auroc})
    passed_c = bool(hist_c[-1]["loss"] < 0.05 and hist_c[-1]["auroc"] >= 0.99)
    results["C"] = {"passed": passed_c, "final": hist_c[-1], "history": hist_c}

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "overfit_check.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nOverfit check summary: A={'PASS' if passed_a else 'FAIL'} | C={'PASS' if passed_c else 'FAIL'}")
    print(f"Saved: {report_path}")
    return results


def train_single_run(
    model_type: str,
    seed: int,
    train_studies: pd.DataFrame,
    val_studies: pd.DataFrame,
    cache_dir: Path,
    run_dir: Path,
    cfg: dict[str, Any],
    device: torch.device,
    start_time: float,
    max_hours: float,
    resume_root: Path | None = None,
    smoke_test: bool = False,
    train_views_override: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train one (model_type, seed) run with per-epoch resumable checkpointing & early stopping."""
    run_name = run_dir.name
    _copy_if_resuming(resume_root, run_name, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    done_path = run_dir / "done.json"
    if done_path.exists() and not smoke_test:
        print(f"[skip] {run_name} already finished ({done_path}).")
        return json.loads(done_path.read_text(encoding="utf-8"))

    p4 = cfg["phase4"]
    aug_cfg = dict(cfg["data_loader"]["augmentation"])
    max_epochs = 1 if smoke_test else int(p4["max_epochs"])
    patience = int(p4["patience"])
    lr = float(p4["lr"])
    wd = float(p4["weight_decay"])
    num_workers = 0 if smoke_test else int(p4["num_workers"])
    use_amp = bool(cfg["training"]["mixed_precision"]) and device.type == "cuda"
    batch_size = int(cfg["training"]["batch_size_single"] if model_type == "A" else cfg["training"]["batch_size_pair"])

    set_seed(seed)
    if model_type == "A":
        train_views = train_views_override if train_views_override is not None else expand_studies_to_views(train_studies)
        train_ds = SingleViewDataset(train_views, cache_dir=cache_dir, is_train=True, seed=seed, aug_cfg=aug_cfg)
        model: nn.Module = SingleViewNet(pretrained=True, dropout=float(p4["dropout_single"])).to(device)
    elif model_type == "C":
        train_ds = PairedStudyDataset(train_studies, cache_dir=cache_dir, is_train=True, seed=seed, aug_cfg=aug_cfg)
        model = TwoViewFusionNet(
            pretrained=True,
            hidden_dim=int(p4["fusion_hidden"]),
            dropout=float(p4["dropout_fusion"]),
        ).to(device)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = run_dir / "last_ckpt.pt"
    best_path = run_dir / "best_model.pt"
    hist_path = run_dir / "history.json"
    preds_path = run_dir / "val_preds.csv"

    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if ckpt_path.exists() and not smoke_test:
        print(f"[resume] Loading checkpoint {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt["best_score"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_no_improve = int(ckpt["epochs_no_improve"])
        history = list(ckpt["history"])
        print(f"[resume] Continuing from epoch {start_epoch} (best_score={best_score:.4f} at ep {best_epoch})")

    print(f"\n=== Training {run_name} | device={device} | amp={use_amp} | bs={batch_size} | n_train={len(train_ds)} | n_val={len(val_studies)} ===")
    stopped_early_time = False

    for epoch in range(start_epoch, max_epochs + 1):
        elapsed_h = (time.time() - start_time) / 3600.0
        if elapsed_h >= max_hours:
            print(f"STOPPED_BEFORE_TIME_LIMIT: elapsed {elapsed_h:.2f}h >= {max_hours:.2f}h before epoch {epoch}.")
            stopped_early_time = True
            break

        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if model_type == "A":
                x, y = batch
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                    loss = criterion(logits, y)
            else:
                x_ap, x_lat, y = batch
                x_ap = x_ap.to(device, non_blocking=True)
                x_lat = x_lat.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x_ap, x_lat)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        if model_type == "A":
            val_preds = _predict_model_a_on_studies(model, val_studies, cache_dir, batch_size, num_workers, device, use_amp)
            m = evaluate_model_a_val(val_preds)
            # Early stop Model A on average single-view AUROC (without peeking at Model B choice)
            val_metric = 0.5 * (m["A_ap"] + m["A_lat"])
            ep_record = {"epoch": epoch, "train_loss": train_loss, "val_metric": val_metric, **m, "sec": round(time.time() - ep_t0, 1)}
            log_str = (
                f"  ep {epoch:02d}/{max_epochs} | loss={train_loss:.4f} | "
                f"A_ap={m['A_ap']:.4f} A_lat={m['A_lat']:.4f} | B_mean={m['B_mean']:.4f} B_max={m['B_max']:.4f} | {ep_record['sec']}s"
            )
        else:
            val_preds = _predict_model_c_on_studies(model, val_studies, cache_dir, batch_size, num_workers, device, use_amp)
            val_metric = safe_auroc(val_preds["label"].to_numpy(), val_preds["prob"].to_numpy())
            ep_record = {"epoch": epoch, "train_loss": train_loss, "val_metric": val_metric, "C": val_metric, "sec": round(time.time() - ep_t0, 1)}
            log_str = f"  ep {epoch:02d}/{max_epochs} | loss={train_loss:.4f} | val_auroc_C={val_metric:.4f} | {ep_record['sec']}s"

        improved = (not np.isnan(val_metric)) and (val_metric > best_score)
        if improved or (best_epoch == 0):
            best_score = float(val_metric) if not np.isnan(val_metric) else best_score
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
            val_preds.to_csv(preds_path, index=False)
            log_str += " *"
        else:
            epochs_no_improve += 1

        history.append(ep_record)
        print(log_str)

        # Save resumable checkpoint every epoch
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_score": best_score,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
            },
            ckpt_path,
        )
        with hist_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if not smoke_test and epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
            break

    if stopped_early_time:
        return {"run_name": run_name, "status": "stopped_before_time_limit", "best_epoch": best_epoch, "best_score": best_score}

    best_preds = pd.read_csv(preds_path)
    if model_type == "A":
        best_metrics = evaluate_model_a_val(best_preds)
    else:
        best_metrics = {"C": safe_auroc(best_preds["label"].to_numpy(), best_preds["prob"].to_numpy())}

    done_info = {
        "run_name": run_name,
        "model_type": model_type,
        "seed": seed,
        "status": "done",
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "best_metrics": best_metrics,
        "val_preds_csv": str(preds_path),
        "best_model_pt": str(best_path),
    }
    if not smoke_test:
        with done_path.open("w", encoding="utf-8") as f:
            json.dump(done_info, f, indent=2)
    return done_info


def compare_phase4_on_val(out_dir: Path, seeds: list[int], n_bootstrap: int = 2000) -> dict[str, Any]:
    """Compare Models A, B, and C on val studies across seeds and write summary files."""
    per_seed: dict[str, dict[int, float]] = {"A_ap": {}, "A_lat": {}, "B_mean": {}, "B_max": {}, "C": {}}
    preds_a_by_seed: dict[int, pd.DataFrame] = {}
    preds_c_by_seed: dict[int, pd.DataFrame] = {}

    for s in seeds:
        da = out_dir / f"model_A_seed{s}" / "val_preds.csv"
        dc = out_dir / f"model_C_seed{s}" / "val_preds.csv"
        if da.exists():
            df_a = pd.read_csv(da)
            preds_a_by_seed[s] = df_a
            m = evaluate_model_a_val(df_a)
            for k, v in m.items():
                per_seed[k][s] = v
        if dc.exists():
            df_c = pd.read_csv(dc)
            preds_c_by_seed[s] = df_c
            per_seed["C"][s] = safe_auroc(df_c["label"].to_numpy(), df_c["prob"].to_numpy())

    summary = summarize_seed_metrics(per_seed)
    best_a_key = select_best_key(summary, ["A_ap", "A_lat"])
    best_b_key = select_best_key(summary, ["B_mean", "B_max"])

    report: dict[str, Any] = {
        "seeds": seeds,
        "per_seed_auroc": {k: {str(s): v for s, v in sm.items()} for k, sm in per_seed.items()},
        "summary_auroc": summary,
        "selected_on_val": {
            "best_single_view_A": best_a_key,
            "best_fixed_combo_B": best_b_key,
        },
        "paired_val_bootstrap": {},
    }

    common_seeds = sorted(set(preds_a_by_seed.keys()) & set(preds_c_by_seed.keys()))
    if common_seeds and best_a_key and best_b_key:
        ref_df = preds_a_by_seed[common_seeds[0]]
        y = ref_df["label"].to_numpy(dtype=int)
        pids = ref_df["patient_id"].to_numpy()
        c_avg = np.mean([preds_c_by_seed[s]["prob"].to_numpy() for s in common_seeds], axis=0)
        ap_avg = np.mean([preds_a_by_seed[s]["ap_prob"].to_numpy() for s in common_seeds], axis=0)
        lat_avg = np.mean([preds_a_by_seed[s]["lat_prob"].to_numpy() for s in common_seeds], axis=0)
        a_best_avg = ap_avg if best_a_key == "A_ap" else lat_avg
        b_best_avg = 0.5 * (ap_avg + lat_avg) if best_b_key == "B_mean" else np.maximum(ap_avg, lat_avg)

        report["paired_val_bootstrap"] = {
            "C_minus_A": paired_patient_bootstrap_auroc_diff(pids, y, c_avg, a_best_avg, n_resamples=n_bootstrap, seed=42),
            "C_minus_B": paired_patient_bootstrap_auroc_diff(pids, y, c_avg, b_best_avg, n_resamples=n_bootstrap, seed=42),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phase4_val_comparison.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows = []
    for k, st in summary.items():
        rows.append({"model": k, **st})
    csv_path = out_dir / "phase4_val_comparison.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("\n=== Phase 4 Val Comparison (Study-Level AUROC) ===")
    for k, st in summary.items():
        if st["mean"] is not None:
            print(f"  {k:7s}: mean={st['mean']:.4f} std={st['std']:.4f} [{st['min']:.4f}, {st['max']:.4f}] (n={st['n_seeds']})")
    print(f"Selected on val -> best A: {best_a_key} | best B: {best_b_key}")
    for comp, res in report["paired_val_bootstrap"].items():
        print(
            f"  {comp:10s}: diff={res['diff']:+.4f} "
            f"95% CI [{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]"
        )
    print(f"Saved:\n  - {json_path}\n  - {csv_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4: Train Models A, B (derived), and C")
    parser.add_argument("--data", required=True, help="GRAZPEDWRI-DX root path")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/phase4)")
    parser.add_argument("--seed", type=int, default=1, help="Single seed (used for --overfit-test or --smoke-test)")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds, e.g. 1,2,3 (default from config.json)")
    parser.add_argument("--model", choices=["A", "C", "all"], default="all", help="Which model(s) to train")
    parser.add_argument("--cache", default=None, help="16-bit cache directory (default: /kaggle/temp/img_cache)")
    parser.add_argument("--studies", default=None, help="Path to frozen studies.csv (default: data/studies.csv)")
    parser.add_argument("--resume-from", default=None, help="Previous Kaggle notebook version output dir to resume from")
    parser.add_argument("--max-hours", type=float, default=None, help="Clean stop limit in hours (default: 11.0)")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--overfit-test", action="store_true", help="Run 32-sample overfit check for A and C")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny subset, 1 epoch sanity run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_time = time.time()
    args = parse_args(argv)
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    studies_path = Path(args.studies) if args.studies else Path(cfg["paths"]["studies_csv"])
    studies_df = pd.read_csv(studies_path)
    train_studies = studies_df[studies_df["split"] == "train"].reset_index(drop=True)
    val_studies = studies_df[studies_df["split"] == "val"].reset_index(drop=True)

    if args.smoke_test:
        print("*** SMOKE TEST MODE: tiny subset, 1 epoch ***")
        train_studies = _pick_balanced_subset(train_studies, 32, seed=args.seed)
        val_studies = _pick_balanced_subset(val_studies, 16, seed=args.seed)

    cache_dir = Path(args.cache) if args.cache else Path(cfg["paths"]["kaggle_temp_cache"])
    subset_for_cache = pd.concat([train_studies, val_studies], ignore_index=True)
    _ensure_cache_ready(
        subset_for_cache,
        data_root=args.data,
        cache_dir=cache_dir,
        img_size=int(cfg["training"]["img_size"]),
        image_extensions=tuple(cfg["data"]["image_extensions"]),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.overfit_test:
        run_overfit_test(train_studies, cache_dir, out_dir, cfg, seed=args.seed, device=device)
        return 0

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
                train_studies=train_studies,
                val_studies=val_studies,
                cache_dir=cache_dir,
                run_dir=run_dir,
                cfg=cfg,
                device=device,
                start_time=start_time,
                max_hours=max_hours,
                resume_root=resume_root,
                smoke_test=args.smoke_test,
            )
            if res.get("status") == "stopped_before_time_limit":
                print("Exiting cleanly before time limit. Re-run with --resume-from to continue.")
                return 0

    if not args.smoke_test:
        compare_phase4_on_val(out_dir, seeds=seeds, n_bootstrap=int(cfg["phase4"]["bootstrap_resamples"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
