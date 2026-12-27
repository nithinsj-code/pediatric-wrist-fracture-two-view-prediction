"""Unit tests for Phase 8 FastAPI demo backend (non-image rejection, no upload storage)."""

from __future__ import annotations

import io
import py_compile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from demo.backend.main import DISCLAIMER, _load_bytes_as_float01, app


def _png_bytes(arr: np.ndarray, mode: str) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint_includes_disclaimer() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["disclaimer"] == DISCLAIMER


def test_predict_rejects_non_images() -> None:
    client = TestClient(app)
    res = client.post(
        "/predict",
        files={
            "ap_image": ("not_an_image.txt", b"hello world", "text/plain"),
            "lat_image": ("also_bad.txt", b"goodbye", "text/plain"),
        },
    )
    assert res.status_code == 400


def test_predict_rejects_color_photo_and_bright_document() -> None:
    client = TestClient(app)
    # Strongly colored RGB photo
    color = np.zeros((64, 64, 3), dtype=np.uint8)
    color[..., 0] = 220
    color[..., 1] = 80
    color[..., 2] = 40
    res_color = client.post(
        "/predict",
        files={
            "ap_image": ("photo.png", _png_bytes(color, "RGB"), "image/png"),
            "lat_image": ("photo2.png", _png_bytes(color, "RGB"), "image/png"),
        },
    )
    assert res_color.status_code == 400
    assert "color photo" in res_color.json()["detail"].lower()

    # Bright white document/syllabus page
    doc = np.full((64, 64), 235, dtype=np.uint8)
    res_doc = client.post(
        "/predict",
        files={
            "ap_image": ("syllabus.png", _png_bytes(doc, "L"), "image/png"),
            "lat_image": ("syllabus2.png", _png_bytes(doc, "L"), "image/png"),
        },
    )
    assert res_doc.status_code == 400
    assert "document" in res_doc.json()["detail"].lower()


def test_xray_like_grayscale_and_slightly_tinted_rgb_pass() -> None:
    # Real-like 16-bit wrist X-ray: dark background, bright central bone region
    xray = np.full((64, 64), 2000, dtype=np.uint16)
    xray[16:48, 22:42] = 42000
    arr = _load_bytes_as_float01(_png_bytes(xray, "I;16"), "xray16.png")
    assert arr.shape == (64, 64)

    # Slightly tinted RGB export (channel diff < 0.04)
    rgb_xray = np.full((64, 64, 3), 15, dtype=np.uint8)
    rgb_xray[16:48, 22:42, 0] = 180
    rgb_xray[16:48, 22:42, 1] = 182
    rgb_xray[16:48, 22:42, 2] = 186
    arr_rgb = _load_bytes_as_float01(_png_bytes(rgb_xray, "RGB"), "xray_rgb.png")
    assert arr_rgb.shape == (64, 64)


def test_backend_compiles() -> None:
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "demo" / "backend" / "main.py"), doraise=True)
