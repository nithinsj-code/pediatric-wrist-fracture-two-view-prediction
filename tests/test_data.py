"""Unit tests for Phase 2 data loader using synthetic 16-bit PNGs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    augment_train_image,
    ensure_cached_image,
    expand_studies_to_views,
    letterbox_resize_to_u16,
    load_cached_float01,
    load_image_as_float01,
    run_data_prep,
    to_model_input_chw,
)


def _write_16bit_png(path: Path, arr_u16: np.ndarray) -> None:
    Image.fromarray(arr_u16.astype(np.uint16), mode="I;16").save(path)


def _make_synthetic_phase2(root: Path) -> tuple[Path, Path]:
    img_dir = root / "images_part1"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # Rectangular 16-bit images with >256 distinct intensity levels to verify no 8-bit clipping
    for i in range(6):
        pid = f"{i+1}"
        ap_stem = f"000{i+1}_ap"
        lat_stem = f"000{i+1}_lat"
        ap_grad = np.linspace(0, 65535, 240 * 120, dtype=np.uint16).reshape(240, 120)
        lat_grad = np.linspace(1000, 60000, 120 * 240, dtype=np.uint16).reshape(120, 240)
        _write_16bit_png(img_dir / f"{ap_stem}.png", ap_grad)
        _write_16bit_png(img_dir / f"{lat_stem}.png", lat_grad)
        lbl = 1 if i < 3 else 0
        rows.append(
            {
                "patient_id": pid,
                "study_number": "1",
                "laterality": "L",
                "split": "train" if i < 4 else "val",
                "ap_filestem": ap_stem,
                "lat_filestem": lat_stem,
                "ap_fracture": 0 if i == 0 else lbl,
                "lat_fracture": lbl,
                "label": lbl,
                "views_disagree": 1 if i == 0 else 0,
                "age": 10.0,
                "gender": "M",
                "metal": 0,
            }
        )
    studies_csv = root / "studies.csv"
    pd.DataFrame(rows).to_csv(studies_csv, index=False)
    return img_dir.parent, studies_csv


def test_16bit_preserved_without_8bit_clipping(tmp_path: Path) -> None:
    src = tmp_path / "grad16.png"
    arr_u16 = np.linspace(0, 65535, 4096, dtype=np.uint16).reshape(64, 64)
    _write_16bit_png(src, arr_u16)

    arr_01, tag = load_image_as_float01(src)
    assert arr_01.dtype == np.float32
    assert arr_01.min() == 0.0
    assert np.isclose(arr_01.max(), 1.0, atol=1e-5)
    assert np.unique(arr_01).size > 256, f"Lost 16-bit precision! tag={tag}"

    padded = letterbox_resize_to_u16(arr_01, img_size=128)
    assert padded.dtype == np.uint16
    assert padded.shape == (128, 128)
    assert np.unique(padded).size > 256


def test_aspect_ratio_padding_geometry() -> None:
    # Tall image 200x100 -> resized to 100x50 inside 100x100 with zero padding on left/right
    arr = np.ones((200, 100), dtype=np.float32) * 0.5
    padded = letterbox_resize_to_u16(arr, img_size=100)
    assert padded.shape == (100, 100)
    assert padded[:, 0].max() == 0
    assert padded[:, -1].max() == 0
    assert padded[50, 50] > 30000


def test_cache_rebuild_if_missing(tmp_path: Path) -> None:
    src = tmp_path / "x.png"
    _write_16bit_png(src, np.full((32, 64), 40000, dtype=np.uint16))
    cache_dir = tmp_path / "cache"

    cache_file, built1, _, _ = ensure_cached_image("x", src, cache_dir, img_size=64)
    assert built1 is True
    assert cache_file.exists()

    _, built2, _, _ = ensure_cached_image("x", src, cache_dir, img_size=64)
    assert built2 is False

    # Delete and verify rebuild
    cache_file.unlink()
    _, built3, _, _ = ensure_cached_image("x", src, cache_dir, img_size=64)
    assert built3 is True
    arr = load_cached_float01(cache_file)
    assert np.isclose(arr[32, 32], 40000 / 65535.0, atol=1e-4)


def test_repeat_3ch_imagenet_norm_and_aug_no_flip() -> None:
    arr = np.zeros((64, 64), dtype=np.float32)
    arr[:, :32] = 0.2
    arr[:, 32:] = 0.8

    chw = to_model_input_chw(arr)
    assert chw.shape == (3, 64, 64)
    expected_ch0_left = (0.2 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    assert np.isclose(chw[0, 10, 10], expected_ch0_left, atol=1e-5)

    # Verify augmentation keeps right side brighter than left (no horizontal flip)
    rng = np.random.default_rng(7)
    aug = augment_train_image(arr, rng, rotation_deg=5.0, shift_frac=0.03, brightness=0.05, contrast=0.05)
    assert aug.shape == (64, 64)
    assert aug.min() >= 0.0 and aug.max() <= 1.0
    assert aug[:, 40:].mean() > aug[:, :24].mean()


def test_expand_studies_and_end_to_end_smoke(tmp_path: Path) -> None:
    data_root, studies_csv = _make_synthetic_phase2(tmp_path / "data")
    studies_df = pd.read_csv(studies_csv)
    views_df = expand_studies_to_views(studies_df)
    assert len(views_df) == 12
    assert set(views_df["view"].unique()) == {"AP", "LAT"}

    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "temp_cache"
    report = run_data_prep(
        data_path=data_root,
        out_dir=out_dir,
        seed=42,
        cache_dir=cache_dir,
        studies_csv=studies_csv,
        smoke_test=True,
    )
    assert report["cache"]["newly_built"] == 12
    assert report["cache"]["built_images_with_gt_256_levels"] == 12
    assert (out_dir / "paired_samples_grid.png").exists()
    assert (out_dir / "paired_augmented_grid.png").exists()
    assert (out_dir / "data_prep_report.json").exists()
