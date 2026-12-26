"""Configuration loading and Kaggle input path discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON configuration from disk."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a JSON object.")
    return cfg


def discover_kaggle_paths(
    root: str | Path = "/kaggle/input",
    image_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
) -> dict[str, Any]:
    """Auto-discover dataset.csv, image folders, and annotation folders under root."""
    root_path = Path(root)
    result: dict[str, Any] = {
        "root": str(root_path),
        "exists": root_path.exists(),
        "dataset_csv": None,
        "image_dirs": [],
        "annotation_dirs": [],
    }
    if not root_path.exists():
        return result

    csv_matches = sorted(root_path.rglob("dataset.csv"))
    if csv_matches:
        result["dataset_csv"] = str(csv_matches[0])

    ext_set = {e.lower() for e in image_extensions}
    img_dir_counts: dict[Path, int] = {}
    ann_dirs: set[Path] = set()

    for p in root_path.rglob("*"):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in ext_set:
            img_dir_counts[p.parent] = img_dir_counts.get(p.parent, 0) + 1
        elif suffix in {".txt", ".json", ".xml"} and "dataset" not in p.stem.lower():
            parent_name = p.parent.name.lower()
            if any(k in parent_name for k in ("annot", "label", "yolo", "coco", "box", "bbox")):
                ann_dirs.add(p.parent)

    result["image_dirs"] = [
        {"path": str(d), "count": c}
        for d, c in sorted(img_dir_counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    ]
    result["annotation_dirs"] = [str(d) for d in sorted(ann_dirs)]
    return result
