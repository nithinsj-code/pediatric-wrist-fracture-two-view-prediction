"""Phase 6 validation checks:
1. Confirm YOLO annotation format & class mapping (never guess IDs!).
2. Grad-CAM for both AP and lateral views + share of heatmap peaks inside fracture boxes.
3. Side markers ("text" boxes) masking check vs equal-area random masks.
4. Temperature scaling on val: reliability plot, Brier score, ECE.
5. Threshold for >=0.95 sensitivity + "needs review" band (size & error capture).

Usage (Kaggle - inspect annotations + run all checks on val):
    python -m src.checks_val \
        --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --models-dir /kaggle/working/phase5 \
        --out /kaggle/working/phase6 \
        --cache /kaggle/temp/img_cache \
        --seed 1

Usage (inspect annotation format only):
    python -m src.checks_val \
        --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --models-dir /kaggle/working/phase5 \
        --out /kaggle/working/phase6 \
        --inspect-only
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.calibration import (
    calibrate_and_threshold,
    prob_to_logit,
    save_reliability_diagram,
    yolo_box_to_letterbox_xyxy,
)
from src.config import load_config
from src.data import index_image_files, load_cached_float01, to_model_input_chw


def _parse_yaml_names(yaml_path: Path) -> dict[int, str]:
    """Parse minimal YOLO data.yaml/meta.yaml `names:` block without requiring PyYAML."""
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    names: dict[int, str] = {}
    in_names = False
    for raw in lines:
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            rest = stripped[len("names:") :].strip()
            if rest.startswith("[") and rest.endswith("]"):
                items = [x.strip().strip("'\"") for x in rest[1:-1].split(",") if x.strip()]
                return {i: name for i, name in enumerate(items)}
            continue
        if in_names:
            if not raw.startswith((" ", "\t", "-")):
                break
            if stripped.startswith("-"):
                item = stripped[1:].strip().strip("'\"")
                names[len(names)] = item
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                if k.strip().isdigit():
                    names[int(k.strip())] = v.strip().strip("'\"")
    return names


def inspect_annotations(data_root: Path) -> dict[str, Any]:
    """Discover and print YOLO label directory, class mapping, and example files."""
    label_dirs = sorted(
        {p.parent for p in data_root.rglob("*.txt") if "label" in p.parent.name.lower() or "annot" in p.parent.name.lower()}
    )
    yaml_candidates = sorted(
        p for p in data_root.rglob("*.yaml") if any(k in p.name.lower() for k in ("data", "meta", "class", "yolo"))
    )
    yaml_candidates += sorted(
        p for p in data_root.rglob("*.yml") if any(k in p.name.lower() for k in ("data", "meta", "class", "yolo"))
    )
    classes_txt = sorted(p for p in data_root.rglob("classes.txt"))

    print("=== Annotation Format Inspection ===")
    print(f"Label directories found: {[str(d) for d in label_dirs]}")
    print(f"YAML candidates found:   {[str(y) for y in yaml_candidates]}")
    print(f"classes.txt found:       {[str(c) for c in classes_txt]}")

    class_names: dict[int, str] = {}
    name_source: str | None = None
    for yp in yaml_candidates:
        parsed = _parse_yaml_names(yp)
        if parsed:
            class_names = parsed
            name_source = str(yp)
            print(f"\nParsed class names from {yp}:")
            for k, v in sorted(class_names.items()):
                print(f"  {k}: {v}")
            break
    if not class_names and classes_txt:
        lines = [ln.strip() for ln in classes_txt[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        class_names = {i: n for i, n in enumerate(lines)}
        name_source = str(classes_txt[0])
        print(f"\nParsed class names from {name_source}: {class_names}")

    examples: list[dict[str, Any]] = []
    class_counts: Counter[int] = Counter()
    label_dir = label_dirs[0] if label_dirs else None
    if label_dir:
        txts = sorted(label_dir.glob("*.txt"))
        print(f"\nTotal .txt label files in {label_dir}: {len(txts)}")
        for tp in txts[:3]:
            content = tp.read_text(encoding="utf-8", errors="replace").strip().splitlines()[:5]
            print(f"  Example {tp.name}: {content}")
            examples.append({"file": tp.name, "lines": content})
        for tp in txts[:2000]:
            for line in tp.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5 and parts[0].isdigit():
                    class_counts[int(parts[0])] += 1
        print(f"Class ID counts (first 2000 label files): {dict(sorted(class_counts.items()))}")
    print()

    return {
        "label_dir": str(label_dir) if label_dir else None,
        "class_names_source": name_source,
        "class_names": {str(k): v for k, v in sorted(class_names.items())},
        "class_counts_sample": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "examples": examples,
    }


def _load_yolo_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                boxes.append((cls_id, xc, yc, bw, bh))
            except ValueError:
                continue
    return boxes


def _get_image_size(img_path: Path) -> tuple[int, int]:
    with Image.open(img_path) as im:
        return im.size  # (w, h)


def run_calibration_on_val(models_dir: Path, out_dir: Path, seeds: list[int]) -> dict[str, Any]:
    """Run temperature scaling, Brier, ECE, >=0.95 sens threshold, and needs-review band on val."""
    preds_a = [pd.read_csv(models_dir / f"model_A_seed{s}" / "val_preds.csv") for s in seeds if (models_dir / f"model_A_seed{s}" / "val_preds.csv").exists()]
    preds_c = [pd.read_csv(models_dir / f"model_C_seed{s}" / "val_preds.csv") for s in seeds if (models_dir / f"model_C_seed{s}" / "val_preds.csv").exists()]
    if not preds_a or not preds_c:
        raise FileNotFoundError(f"Missing val_preds.csv files under {models_dir} for seeds {seeds}")

    y = preds_a[0]["label"].to_numpy(dtype=int)
    ap_logits = np.mean([df["ap_logit"].to_numpy(dtype=np.float64) for df in preds_a], axis=0)
    lat_logits = np.mean([df["lat_logit"].to_numpy(dtype=np.float64) for df in preds_a], axis=0)
    ap_probs = np.mean([df["ap_prob"].to_numpy(dtype=np.float64) for df in preds_a], axis=0)
    lat_probs = np.mean([df["lat_prob"].to_numpy(dtype=np.float64) for df in preds_a], axis=0)
    c_logits = np.mean([df["logit"].to_numpy(dtype=np.float64) for df in preds_c], axis=0)

    b_mean_logits = prob_to_logit(0.5 * (ap_probs + lat_probs))
    b_max_logits = prob_to_logit(np.maximum(ap_probs, lat_probs))

    comp_path = models_dir / "phase4_val_comparison.json"
    best_a = "A_lat"
    best_b = "B_mean"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        best_a = comp.get("selected_on_val", {}).get("best_single_view_A") or "A_lat"
        best_b = comp.get("selected_on_val", {}).get("best_fixed_combo_B") or "B_mean"

    model_logits = {
        best_a: ap_logits if best_a == "A_ap" else lat_logits,
        best_b: b_mean_logits if best_b == "B_mean" else b_max_logits,
        "C": c_logits,
    }

    frozen: dict[str, Any] = {"selected_on_val": {"best_A": best_a, "best_B": best_b}, "models": {}}
    plot_entries: dict[str, dict[str, Any]] = {}
    print("=== Calibration & Thresholds on Val (Seed-Averaged) ===")
    for name, logits in model_logits.items():
        res = calibrate_and_threshold(y, logits, target_sens=0.95, target_spec=0.95)
        plot_entries[name] = {
            "y_true": y,
            "prob_raw": res.pop("_prob_raw"),
            "prob_cal": res.pop("_prob_cal"),
            "temperature": res["temperature"],
            "brier_raw": res["brier_raw"],
            "brier_cal": res["brier_cal"],
        }
        frozen["models"][name] = res
        b = res["needs_review_band"]
        print(
            f"  {name:7s}: T={res['temperature']:.3f} | Brier {res['brier_raw']:.4f}->{res['brier_cal']:.4f} "
            f"| ECE {res['ece_raw']:.4f}->{res['ece_cal']:.4f} | thr95={res['threshold_sens95']['threshold']:.3f} "
            f"(sens={res['threshold_sens95']['sensitivity']:.3f}, spec={res['threshold_sens95']['specificity']:.3f}) "
            f"| band=[{b['band_low']:.3f}, {b['band_high']:.3f}] size={b['n_in_band']}/{b['n_total']} "
            f"({100*b['band_fraction']:.1f}%) err_capture={b['errors_captured_in_band']}/{b['errors_at_decision_thr']} "
            f"({100*b['error_capture_rate']:.1f}%)"
        )

    rel_path = save_reliability_diagram(plot_entries, out_dir / "reliability_diagram.png")
    frozen_path = out_dir / "frozen_val_calibration.json"
    with frozen_path.open("w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"Saved:\n  - {rel_path}\n  - {frozen_path}\n")
    return frozen


def run_gradcam_and_text_masking(
    data_root: Path,
    models_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    val_studies: pd.DataFrame,
    ann_info: dict[str, Any],
    seed: int,
    cfg: dict[str, Any],
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Run Grad-CAM peak-in-fracture-box check and side-marker 'text' masking check on val."""
    import torch
    import torch.nn.functional as F
    from src.models import SingleViewNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = int(cfg["training"]["img_size"])
    class_names = {int(k): v.lower() for k, v in ann_info["class_names"].items()}
    label_dir = Path(ann_info["label_dir"]) if ann_info["label_dir"] else None

    if not label_dir or not class_names:
        raise ValueError(
            "Could not confirm YOLO class names / label directory automatically. "
            "Please share the printed Annotation Format Inspection output before running box checks."
        )

    frac_ids = {k for k, v in class_names.items() if "fracture" in v}
    text_ids = {k for k, v in class_names.items() if "text" in v}
    print(f"Confirmed fracture class IDs: {sorted(frac_ids)} -> {[class_names[i] for i in sorted(frac_ids)]}")
    print(f"Confirmed text class IDs:     {sorted(text_ids)} -> {[class_names[i] for i in sorted(text_ids)]}")
    if not frac_ids:
        raise ValueError(f"No 'fracture' class found in {class_names}.")

    ckpt_a = models_dir / f"model_A_seed{seed}" / "best_model.pt"
    if not ckpt_a.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_a}")
    model = SingleViewNet(pretrained=False, dropout=0.0).to(device)
    model.load_state_dict(torch.load(ckpt_a, map_location=device, weights_only=True))
    model.eval()

    # Hook last conv feature map of DenseNet121
    captured: dict[str, torch.Tensor] = {}

    def fwd_hook(_module, _inp, out):
        captured["fmap"] = out
        if out.requires_grad:
            out.retain_grad()

    handle = model.features.register_forward_hook(fwd_hook)

    stem_to_path = index_image_files(data_root, image_extensions=tuple(cfg["data"]["image_extensions"]))
    subset = val_studies.head(24) if smoke_test else val_studies

    def _compute_cam(arr_01: np.ndarray) -> tuple[np.ndarray, float]:
        x = torch.from_numpy(to_model_input_chw(arr_01)).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logit = model(x)
        prob = float(torch.sigmoid(logit).item())
        logit.backward()
        fmap = captured["fmap"]  # (1, C, h, w)
        grad = fmap.grad
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(img_size, img_size), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        cmax = cam_np.max()
        if cmax > 0:
            cam_np = cam_np / cmax
        return cam_np, prob

    # --- 1. Grad-CAM peak inside fracture box ---
    cam_stats = {"AP": {"total": 0, "hit": 0}, "LAT": {"total": 0, "hit": 0}}
    vis_examples: list[dict[str, Any]] = []

    # --- 2. Side-marker "text" masking vs random equal-area masking ---
    rng = np.random.default_rng(42)
    mask_records: list[dict[str, float | str]] = []

    for _, row in subset.iterrows():
        for view_name, stem_col in (("AP", "ap_filestem"), ("LAT", "lat_filestem")):
            stem = str(row[stem_col])
            cache_p = cache_dir / f"{stem}.npy"
            if not cache_p.exists() or stem not in stem_to_path:
                continue
            boxes_raw = _load_yolo_boxes(label_dir / f"{stem}.txt")
            if not boxes_raw:
                continue
            orig_w, orig_h = _get_image_size(stem_to_path[stem])
            arr_01 = load_cached_float01(cache_p)

            frac_boxes = [
                yolo_box_to_letterbox_xyxy(xc, yc, bw, bh, orig_w, orig_h, img_size)
                for cid, xc, yc, bw, bh in boxes_raw
                if cid in frac_ids
            ]
            text_boxes = [
                yolo_box_to_letterbox_xyxy(xc, yc, bw, bh, orig_w, orig_h, img_size)
                for cid, xc, yc, bw, bh in boxes_raw
                if cid in text_ids
            ]

            if frac_boxes:
                cam, prob = _compute_cam(arr_01)
                py, px = np.unravel_index(int(np.argmax(cam)), cam.shape)
                hit = any(x1 <= px < x2 and y1 <= py < y2 for (x1, y1, x2, y2) in frac_boxes)
                cam_stats[view_name]["total"] += 1
                cam_stats[view_name]["hit"] += int(hit)
                if len(vis_examples) < 8:
                    vis_examples.append(
                        {"stem": stem, "view": view_name, "img": arr_01, "cam": cam, "boxes": frac_boxes, "peak": (px, py), "hit": hit, "prob": prob}
                    )

            if text_boxes:
                with torch.no_grad():
                    x_orig = torch.from_numpy(to_model_input_chw(arr_01)).unsqueeze(0).to(device)
                    p_orig = float(torch.sigmoid(model(x_orig)).item())

                    arr_text = arr_01.copy()
                    for x1, y1, x2, y2 in text_boxes:
                        arr_text[y1:y2, x1:x2] = 0.0
                    p_text = float(torch.sigmoid(model(torch.from_numpy(to_model_input_chw(arr_text)).unsqueeze(0).to(device))).item())

                    # Equal-area random rectangles placed inside image bounds
                    arr_rand = arr_01.copy()
                    scale = img_size / float(max(orig_h, orig_w))
                    new_w = max(1, int(round(orig_w * scale)))
                    new_h = max(1, int(round(orig_h * scale)))
                    x0_pad = (img_size - new_w) // 2
                    y0_pad = (img_size - new_h) // 2
                    for x1, y1, x2, y2 in text_boxes:
                        bw_px = max(1, min(x2 - x1, new_w))
                        bh_px = max(1, min(y2 - y1, new_h))
                        rx1 = int(rng.integers(x0_pad, x0_pad + max(1, new_w - bw_px + 1)))
                        ry1 = int(rng.integers(y0_pad, y0_pad + max(1, new_h - bh_px + 1)))
                        arr_rand[ry1 : ry1 + bh_px, rx1 : rx1 + bw_px] = 0.0
                    p_rand = float(torch.sigmoid(model(torch.from_numpy(to_model_input_chw(arr_rand)).unsqueeze(0).to(device))).item())

                mask_records.append(
                    {
                        "stem": stem,
                        "view": view_name,
                        "p_orig": p_orig,
                        "p_text_masked": p_text,
                        "p_rand_masked": p_rand,
                        "delta_text": p_text - p_orig,
                        "abs_delta_text": abs(p_text - p_orig),
                        "delta_rand": p_rand - p_orig,
                        "abs_delta_rand": abs(p_rand - p_orig),
                    }
                )

    handle.remove()

    # Save Grad-CAM grid
    if vis_examples:
        n = len(vis_examples)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.0 * rows), squeeze=False)
        for idx, ex in enumerate(vis_examples):
            ax = axes[idx // cols, idx % cols]
            ax.imshow(ex["img"], cmap="gray", vmin=0, vmax=1)
            ax.imshow(ex["cam"], cmap="jet", alpha=0.35, vmin=0, vmax=1)
            for x1, y1, x2, y2 in ex["boxes"]:
                rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=1.8)
                ax.add_patch(rect)
            px, py = ex["peak"]
            ax.scatter([px], [py], c="cyan" if ex["hit"] else "red", s=50, marker="x", linewidths=2)
            ax.set_title(f"{ex['view']} p={ex['prob']:.2f} {'HIT' if ex['hit'] else 'MISS'}", fontsize=9)
            ax.axis("off")
        for idx in range(n, rows * cols):
            axes[idx // cols, idx % cols].axis("off")
        plt.suptitle("Grad-CAM Peaks vs Fracture Boxes (lime=box, cyan X=hit, red X=miss)", fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        grid_path = out_dir / "gradcam_val_grid.png"
        fig.savefig(grid_path, dpi=140)
        plt.close(fig)
    else:
        grid_path = None

    total_boxes = cam_stats["AP"]["total"] + cam_stats["LAT"]["total"]
    total_hits = cam_stats["AP"]["hit"] + cam_stats["LAT"]["hit"]
    gradcam_summary = {
        "AP": {**cam_stats["AP"], "rate": float(cam_stats["AP"]["hit"] / max(cam_stats["AP"]["total"], 1))},
        "LAT": {**cam_stats["LAT"], "rate": float(cam_stats["LAT"]["hit"] / max(cam_stats["LAT"]["total"], 1))},
        "overall": {"total": total_boxes, "hit": total_hits, "rate": float(total_hits / max(total_boxes, 1))},
    }

    mdf = pd.DataFrame(mask_records)
    if len(mdf):
        mdf.to_csv(out_dir / "text_masking_results.csv", index=False)
        mask_summary = {
            "n_images_with_text_box": int(len(mdf)),
            "mean_delta_text": float(mdf["delta_text"].mean()),
            "mean_abs_delta_text": float(mdf["abs_delta_text"].mean()),
            "median_abs_delta_text": float(mdf["abs_delta_text"].median()),
            "mean_delta_rand": float(mdf["delta_rand"].mean()),
            "mean_abs_delta_rand": float(mdf["abs_delta_rand"].mean()),
            "median_abs_delta_rand": float(mdf["abs_delta_rand"].median()),
        }
    else:
        mask_summary = {"n_images_with_text_box": 0}

    print("=== Grad-CAM Peak Inside Fracture Box (Model A) ===")
    for k, st in gradcam_summary.items():
        print(f"  {k:7s}: {st['hit']}/{st['total']} ({100*st['rate']:.1f}%)")
    print("\n=== Side-Marker 'text' Masking vs Equal-Area Random Mask ===")
    print(json.dumps(mask_summary, indent=2))
    if grid_path:
        print(f"Saved: {grid_path}")

    return {"gradcam": gradcam_summary, "text_masking": mask_summary}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 6: Val checks (Grad-CAM, text masking, calibration, thresholds)")
    parser.add_argument("--data", required=True, help="GRAZPEDWRI-DX root path")
    parser.add_argument("--models-dir", required=True, help="Trained model directory (e.g. /kaggle/working/phase5)")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/phase6)")
    parser.add_argument("--cache", default="/kaggle/temp/img_cache", help="16-bit cache directory")
    parser.add_argument("--studies", default=None, help="Path to frozen studies.csv")
    parser.add_argument("--seed", type=int, default=1, help="Checkpoint seed to use for Grad-CAM & masking")
    parser.add_argument("--seeds", default="1,2,3", help="Seeds to average for calibration & thresholds")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect YOLO annotation format & stop")
    parser.add_argument("--smoke-test", action="store_true", help="Run Grad-CAM & masking on first 24 val studies")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    data_root = Path(args.data)
    models_dir = Path(args.models_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_info = inspect_annotations(data_root)
    with (out_dir / "annotation_inspection.json").open("w", encoding="utf-8") as f:
        json.dump(ann_info, f, indent=2)
    if args.inspect_only:
        return 0

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    frozen_cal = run_calibration_on_val(models_dir, out_dir, seeds=seeds)

    studies_path = Path(args.studies) if args.studies else Path(cfg["paths"]["studies_csv"])
    val_studies = pd.read_csv(studies_path)
    val_studies = val_studies[val_studies["split"] == "val"].reset_index(drop=True)

    vis_report = run_gradcam_and_text_masking(
        data_root=data_root,
        models_dir=models_dir,
        cache_dir=Path(args.cache),
        out_dir=out_dir,
        val_studies=val_studies,
        ann_info=ann_info,
        seed=args.seed,
        cfg=cfg,
        smoke_test=args.smoke_test,
    )

    full_report = {"annotations": ann_info, "calibration": frozen_cal, **vis_report}
    with (out_dir / "phase6_val_report.json").open("w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nSaved Phase 6 report: {out_dir / 'phase6_val_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
