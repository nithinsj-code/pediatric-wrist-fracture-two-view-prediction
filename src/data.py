"""Phase 2: 16-bit preserving data loader, aspect-ratio padding, cache, augmentations, and sample grid.

Usage (Kaggle):
    python -m src.data --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --out /kaggle/working/phase2 --seed 42 --cache /kaggle/temp/img_cache

Usage (smoke test):
    python -m src.data --data /kaggle/input/datasets/jasonroggy/grazpedwri-dx \
        --out /kaggle/working/phase2_smoke --seed 42 --cache /kaggle/temp/img_cache_smoke --smoke-test
"""

from __future__ import annotations

import argparse
import json
import math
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

from src.config import load_config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def index_image_files(
    data_root: str | Path,
    image_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
) -> dict[str, Path]:
    """Build mapping from filestem -> image Path under data_root."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"--data path does not exist: {root}")
    ext_set = {e.lower() for e in image_extensions}
    mapping: dict[str, Path] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in ext_set:
            # First match wins deterministically (audit verified 0 multi-ext stems in GRAZPEDWRI-DX)
            mapping.setdefault(p.stem, p)
    return mapping


def load_image_as_float01(path: str | Path) -> tuple[np.ndarray, str]:
    """Load an image as float32 in [0, 1] without clipping 16-bit values to 8-bit.

    Returns (array_2d_float32, mode_dtype_tag).
    """
    with Image.open(path) as img:
        mode = img.mode
        arr = np.asarray(img)

    raw_dtype = str(arr.dtype)
    tag = f"{mode}/{raw_dtype}"

    if arr.ndim == 3:
        # Collapse multi-channel images while preserving dtype precision
        if arr.shape[2] >= 3 and np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]):
            arr = arr[..., 0]
        else:
            arr = 0.299 * arr[..., 0].astype(np.float32) + 0.587 * arr[..., 1].astype(np.float32) + 0.114 * arr[..., 2].astype(np.float32)
            max_val = 65535.0 if raw_dtype == "uint16" else (255.0 if raw_dtype == "uint8" else float(max(arr.max(), 1.0)))
            return np.clip(arr / max_val, 0.0, 1.0).astype(np.float32), tag

    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.int32 or arr.dtype == np.uint32:
        # Pillow mode "I" (32-bit signed int) often holds 16-bit medical PNGs
        max_seen = float(arr.max()) if arr.size else 1.0
        denom = 65535.0 if max_seen > 255.0 else 255.0
        if max_seen > 65535.0:
            denom = max_seen
        out = arr.astype(np.float32) / denom
    elif arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    elif np.issubdtype(arr.dtype, np.floating):
        arr_f = arr.astype(np.float32)
        max_seen = float(arr_f.max()) if arr_f.size else 1.0
        if max_seen > 1.0:
            denom = 65535.0 if max_seen > 255.0 else 255.0
            out = arr_f / max(denom, max_seen)
        else:
            out = arr_f
    else:
        raise ValueError(f"Unsupported image dtype {arr.dtype} (mode={mode}) at {path}")

    return np.clip(out, 0.0, 1.0).astype(np.float32), tag


def letterbox_resize_to_u16(arr_01: np.ndarray, img_size: int = 384) -> np.ndarray:
    """Resize float32 [0, 1] 2D image keeping aspect ratio, zero-pad to square, store as uint16."""
    if arr_01.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr_01.shape}")
    h, w = arr_01.shape
    if h == 0 or w == 0:
        raise ValueError(f"Invalid empty image shape: {arr_01.shape}")

    scale = img_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    # Resize in 32-bit float mode ("F") so 16-bit precision is never truncated to 8-bit
    pil_f = Image.fromarray(arr_01.astype(np.float32), mode="F")
    resized_f = pil_f.resize((new_w, new_h), resample=Image.BILINEAR)
    resized_arr = np.clip(np.asarray(resized_f, dtype=np.float32), 0.0, 1.0)

    canvas = np.zeros((img_size, img_size), dtype=np.float32)
    y0 = (img_size - new_h) // 2
    x0 = (img_size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized_arr

    return np.round(canvas * 65535.0).astype(np.uint16)


def ensure_cached_image(
    filestem: str,
    src_path: Path,
    cache_dir: Path,
    img_size: int = 384,
) -> tuple[Path, bool, str | None, int]:
    """Ensure preprocessed 16-bit .npy exists in cache_dir; rebuild if missing.

    Returns (cache_path, was_built, mode_dtype_tag_if_built, unique_levels_if_built).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{filestem}.npy"
    if cache_path.exists():
        return cache_path, False, None, 0

    arr_01, tag = load_image_as_float01(src_path)
    arr_u16 = letterbox_resize_to_u16(arr_01, img_size=img_size)
    n_unique = int(np.unique(arr_u16).size)
    tmp_path = cache_path.with_suffix(".tmp.npy")
    np.save(tmp_path, arr_u16)
    tmp_path.replace(cache_path)
    return cache_path, True, tag, n_unique


def load_cached_float01(cache_path: str | Path) -> np.ndarray:
    """Load uint16 cached .npy as float32 in [0, 1]."""
    arr_u16 = np.load(cache_path)
    if arr_u16.dtype != np.uint16:
        raise ValueError(f"Expected uint16 cached array at {cache_path}, got {arr_u16.dtype}")
    return arr_u16.astype(np.float32) / 65535.0


def augment_train_image(
    arr_01: np.ndarray,
    rng: np.random.Generator,
    rotation_deg: float = 10.0,
    shift_frac: float = 0.05,
    brightness: float = 0.10,
    contrast: float = 0.10,
) -> np.ndarray:
    """Train-only augmentation in float32 space: small rotation, shift, brightness, contrast.

    NO flips (left/right/vertical flips are intentionally excluded).
    """
    h, w = arr_01.shape
    angle_deg = float(rng.uniform(-rotation_deg, rotation_deg))
    angle_rad = math.radians(angle_deg)
    tx = float(rng.uniform(-shift_frac, shift_frac)) * w
    ty = float(rng.uniform(-shift_frac, shift_frac)) * h

    # Inverse affine matrix mapping output coords (x, y) -> input coords (x', y')
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    a = cos_a
    b = sin_a
    c = cx - cos_a * (cx + tx) - sin_a * (cy + ty)
    d = -sin_a
    e = cos_a
    f = cy + sin_a * (cx + tx) - cos_a * (cy + ty)

    pil_f = Image.fromarray(arr_01.astype(np.float32), mode="F")
    warped = pil_f.transform(
        (w, h),
        Image.AFFINE,
        data=(a, b, c, d, e, f),
        resample=Image.BILINEAR,
        fillcolor=0.0,
    )
    out = np.asarray(warped, dtype=np.float32)

    # Contrast around image mean, then brightness shift
    contrast_factor = float(rng.uniform(1.0 - contrast, 1.0 + contrast))
    bright_delta = float(rng.uniform(-brightness, brightness))
    mean_val = float(out.mean())
    out = (out - mean_val) * contrast_factor + mean_val + bright_delta
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def to_model_input_chw(
    arr_01: np.ndarray,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> np.ndarray:
    """Repeat 2D float32 [0, 1] image to 3 channels (CHW) and apply ImageNet normalization."""
    chw = np.repeat(arr_01[None, :, :], repeats=3, axis=0).astype(np.float32)
    return (chw - mean[:, None, None]) / std[:, None, None]


def build_cache_for_filestems(
    filestems: list[str],
    stem_to_path: dict[str, Path],
    cache_dir: str | Path,
    img_size: int = 384,
) -> dict[str, Any]:
    """Build or verify 16-bit cache for a list of filestems and summarize bit-depth stats."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    unique_stems = sorted(set(filestems))
    missing_src = [s for s in unique_stems if s not in stem_to_path]
    if missing_src:
        raise FileNotFoundError(
            f"{len(missing_src)} filestems not found under --data (e.g. {missing_src[:5]})."
        )

    built_count = 0
    hit_count = 0
    mode_counts: Counter[str] = Counter()
    max_unique_levels = 0
    gt_256_levels_count = 0

    for stem in unique_stems:
        _, was_built, tag, n_unique = ensure_cached_image(
            filestem=stem,
            src_path=stem_to_path[stem],
            cache_dir=cache_path,
            img_size=img_size,
        )
        if was_built:
            built_count += 1
            if tag:
                mode_counts[tag] += 1
            max_unique_levels = max(max_unique_levels, n_unique)
            if n_unique > 256:
                gt_256_levels_count += 1
        else:
            hit_count += 1

    total_bytes = sum((cache_path / f"{s}.npy").stat().st_size for s in unique_stems)
    summary = {
        "cache_dir": str(cache_path),
        "img_size": img_size,
        "requested_filestems": len(unique_stems),
        "newly_built": built_count,
        "cache_hits": hit_count,
        "total_cache_mb": round(total_bytes / (1024 * 1024), 2),
        "source_mode_dtype_counts": dict(mode_counts),
        "built_images_with_gt_256_levels": gt_256_levels_count,
        "max_unique_u16_levels_seen": max_unique_levels,
    }
    return summary


def save_paired_grid(
    studies_df: pd.DataFrame,
    cache_dir: str | Path,
    out_path: str | Path,
    num_studies: int = 8,
    augment: bool = False,
    seed: int = 42,
    aug_cfg: dict[str, Any] | None = None,
    title: str = "Paired First-Visit Wrist Studies (AP | Lateral)",
) -> Path:
    """Save a grid of paired AP and lateral images with study labels."""
    cache_p = Path(cache_dir)
    rng = np.random.default_rng(seed)

    # Pick balanced mix (fracture=1 and fracture=0), including view-disagreement cases if present
    pos = studies_df[studies_df["label"] == 1].sort_values(
        ["views_disagree", "patient_id"], ascending=[False, True]
    )
    neg = studies_df[studies_df["label"] == 0].sort_values("patient_id")
    n_pos = min(len(pos), max(1, num_studies // 2))
    n_neg = min(len(neg), max(0, num_studies - n_pos))
    chosen = pd.concat([pos.head(n_pos), neg.head(n_neg)], ignore_index=True)
    if len(chosen) == 0:
        raise ValueError("No studies available to plot paired sample grid.")

    n = len(chosen)
    fig, axes = plt.subplots(n, 2, figsize=(7, 3.3 * n), squeeze=False)
    aug = aug_cfg or {}

    for i, row in chosen.iterrows():
        ap_img = load_cached_float01(cache_p / f"{row['ap_filestem']}.npy")
        lat_img = load_cached_float01(cache_p / f"{row['lat_filestem']}.npy")
        if augment:
            ap_img = augment_train_image(
                ap_img,
                rng,
                rotation_deg=float(aug.get("rotation_deg", 10.0)),
                shift_frac=float(aug.get("shift_frac", 0.05)),
                brightness=float(aug.get("brightness", 0.10)),
                contrast=float(aug.get("contrast", 0.10)),
            )
            lat_img = augment_train_image(
                lat_img,
                rng,
                rotation_deg=float(aug.get("rotation_deg", 10.0)),
                shift_frac=float(aug.get("shift_frac", 0.05)),
                brightness=float(aug.get("brightness", 0.10)),
                contrast=float(aug.get("contrast", 0.10)),
            )

        study_lbl = "FRAC" if int(row["label"]) == 1 else "NORM"
        dis_tag = " [DISAGREE]" if int(row.get("views_disagree", 0)) == 1 else ""

        axes[i, 0].imshow(ap_img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[i, 0].set_title(
            f"AP | P{row['patient_id']} {row['laterality']} | y_ap={int(row['ap_fracture'])} | study={study_lbl}{dis_tag}",
            fontsize=8,
        )
        axes[i, 0].axis("off")

        axes[i, 1].imshow(lat_img, cmap="gray", vmin=0.0, vmax=1.0)
        axes[i, 1].set_title(
            f"LAT | P{row['patient_id']} {row['laterality']} | y_lat={int(row['lat_fracture'])} | study={study_lbl}{dis_tag}",
            fontsize=8,
        )
        axes[i, 1].axis("off")

    fig.suptitle(title, fontsize=11, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.99))
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=140)
    plt.close(fig)
    return out_file


# ---------------------------------------------------------------------------
# Optional PyTorch Dataset wrappers (used on Kaggle where PyTorch is installed)
# ---------------------------------------------------------------------------
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - local environment may not have torch
    torch = None
    _TorchDataset = object


class SingleViewDataset(_TorchDataset):
    """PyTorch Dataset returning (3xHxW normalized tensor, image-level label, metadata dict)."""

    def __init__(
        self,
        records: pd.DataFrame,
        cache_dir: str | Path,
        is_train: bool = False,
        seed: int = 42,
        aug_cfg: dict[str, Any] | None = None,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required to instantiate SingleViewDataset.")
        self.records = records.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.is_train = is_train
        self.base_seed = seed
        self.aug_cfg = aug_cfg or {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row = self.records.iloc[idx]
        arr = load_cached_float01(self.cache_dir / f"{row['filestem']}.npy")
        if self.is_train:
            rng = np.random.default_rng()
            arr = augment_train_image(
                arr,
                rng,
                rotation_deg=float(self.aug_cfg.get("rotation_deg", 10.0)),
                shift_frac=float(self.aug_cfg.get("shift_frac", 0.05)),
                brightness=float(self.aug_cfg.get("brightness", 0.10)),
                contrast=float(self.aug_cfg.get("contrast", 0.10)),
            )
        x = torch.from_numpy(to_model_input_chw(arr))
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y


class PairedStudyDataset(_TorchDataset):
    """PyTorch Dataset returning (ap_tensor, lat_tensor, study_label) for two-view models."""

    def __init__(
        self,
        studies_df: pd.DataFrame,
        cache_dir: str | Path,
        is_train: bool = False,
        seed: int = 42,
        aug_cfg: dict[str, Any] | None = None,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required to instantiate PairedStudyDataset.")
        self.studies = studies_df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.is_train = is_train
        self.base_seed = seed
        self.aug_cfg = aug_cfg or {}

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, idx: int):
        row = self.studies.iloc[idx]
        ap_arr = load_cached_float01(self.cache_dir / f"{row['ap_filestem']}.npy")
        lat_arr = load_cached_float01(self.cache_dir / f"{row['lat_filestem']}.npy")
        if self.is_train:
            rng = np.random.default_rng()
            kwargs = dict(
                rotation_deg=float(self.aug_cfg.get("rotation_deg", 10.0)),
                shift_frac=float(self.aug_cfg.get("shift_frac", 0.05)),
                brightness=float(self.aug_cfg.get("brightness", 0.10)),
                contrast=float(self.aug_cfg.get("contrast", 0.10)),
            )
            ap_arr = augment_train_image(ap_arr, rng, **kwargs)
            lat_arr = augment_train_image(lat_arr, rng, **kwargs)
        x_ap = torch.from_numpy(to_model_input_chw(ap_arr))
        x_lat = torch.from_numpy(to_model_input_chw(lat_arr))
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x_ap, x_lat, y


def expand_studies_to_views(studies_df: pd.DataFrame) -> pd.DataFrame:
    """Expand studies.csv into individual AP and lateral rows with each image's own label."""
    ap = studies_df[["patient_id", "study_number", "laterality", "split", "ap_filestem", "ap_fracture", "age", "gender", "metal"]].copy()
    ap = ap.rename(columns={"ap_filestem": "filestem", "ap_fracture": "label"})
    ap["view"] = "AP"

    lat = studies_df[["patient_id", "study_number", "laterality", "split", "lat_filestem", "lat_fracture", "age", "gender", "metal"]].copy()
    lat = lat.rename(columns={"lat_filestem": "filestem", "lat_fracture": "label"})
    lat["view"] = "LAT"

    return pd.concat([ap, lat], ignore_index=True)


def run_data_prep(
    data_path: str | Path,
    out_dir: str | Path,
    seed: int,
    cache_dir: str | Path | None = None,
    studies_csv: str | Path | None = None,
    config_path: str | Path | None = None,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Build 16-bit cache for frozen studies.csv and render paired sample grids."""
    cfg = load_config(config_path)
    img_size = int(cfg["training"]["img_size"])
    img_exts = tuple(cfg["data"]["image_extensions"])
    dl_cfg = cfg["data_loader"]
    aug_cfg = dict(dl_cfg["augmentation"])
    if aug_cfg.get("flip", False):
        raise ValueError("Flips are forbidden by project specification.")

    studies_path = Path(studies_csv) if studies_csv else Path(cfg["paths"]["studies_csv"])
    if not studies_path.exists():
        raise FileNotFoundError(f"Frozen studies.csv not found at {studies_path}. Run Phase 1 first.")
    studies_df = pd.read_csv(studies_path)

    if smoke_test:
        n_smoke = min(len(studies_df), int(cfg["training"]["smoke_test_samples"]))
        print(f"*** SMOKE TEST MODE: caching first {n_smoke} studies ***")
        studies_subset = studies_df.head(n_smoke).copy()
    else:
        studies_subset = studies_df.copy()

    cache_path = Path(cache_dir) if cache_dir else Path(cfg["paths"]["kaggle_temp_cache"])
    print(f"Indexing images under {data_path} ...")
    stem_to_path = index_image_files(data_path, image_extensions=img_exts)
    print(f"Found {len(stem_to_path)} images.")

    needed_stems = (
        studies_subset["ap_filestem"].astype(str).tolist()
        + studies_subset["lat_filestem"].astype(str).tolist()
    )
    print(f"Building/verifying 16-bit {img_size}x{img_size} cache at {cache_path} ...")
    cache_summary = build_cache_for_filestems(
        filestems=needed_stems,
        stem_to_path=stem_to_path,
        cache_dir=cache_path,
        img_size=img_size,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_studies = studies_subset[studies_subset["split"] == "train"]
    grid_source = train_studies if len(train_studies) >= 2 else studies_subset
    n_grid = min(int(dl_cfg["grid_num_studies"]), len(grid_source))

    clean_grid = save_paired_grid(
        grid_source,
        cache_dir=cache_path,
        out_path=out_path / "paired_samples_grid.png",
        num_studies=n_grid,
        augment=False,
        seed=seed,
        title="Paired First-Visit Train Studies (Unaugmented, 16-bit -> [0,1])",
    )
    aug_grid = save_paired_grid(
        grid_source,
        cache_dir=cache_path,
        out_path=out_path / "paired_augmented_grid.png",
        num_studies=n_grid,
        augment=True,
        seed=seed,
        aug_cfg=aug_cfg,
        title="Paired First-Visit Train Studies (Augmented: rot/shift/bright/contrast, NO flips)",
    )

    report = {
        "seed": seed,
        "smoke_test": smoke_test,
        "studies_csv": str(studies_path),
        "n_studies_processed": int(len(studies_subset)),
        "cache": cache_summary,
        "augmentation": aug_cfg,
        "outputs": {
            "paired_samples_grid": str(clean_grid),
            "paired_augmented_grid": str(aug_grid),
        },
    }
    report_path = out_path / "data_prep_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Phase 2 Cache Summary ===")
    print(json.dumps(cache_summary, indent=2))
    print(f"\nSaved:\n  - {clean_grid}\n  - {aug_grid}\n  - {report_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2: 16-bit image cache & paired sample grid")
    parser.add_argument("--data", required=True, help="Path to data root (e.g. /kaggle/input/datasets/jasonroggy/grazpedwri-dx)")
    parser.add_argument("--out", required=True, help="Output directory (e.g. /kaggle/working/phase2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--cache", default=None, help="Cache directory (default: /kaggle/temp/img_cache)")
    parser.add_argument("--studies", default=None, help="Optional path to studies.csv (default: data/studies.csv)")
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--smoke-test", action="store_true", help="Run on a tiny subset of studies")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_data_prep(
        data_path=args.data,
        out_dir=args.out,
        seed=args.seed,
        cache_dir=args.cache,
        studies_csv=args.studies,
        config_path=args.config,
        smoke_test=args.smoke_test,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
