"""Unit tests for Phase 8 FastAPI demo backend (non-image rejection, no upload storage)."""

from __future__ import annotations

import py_compile
from pathlib import Path

from fastapi.testclient import TestClient

from demo.backend.main import DISCLAIMER, app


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


def test_backend_compiles() -> None:
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "demo" / "backend" / "main.py"), doraise=True)
