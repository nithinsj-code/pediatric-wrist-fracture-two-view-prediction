"""Phase 8: FastAPI inference backend for two-view pediatric wrist X-ray research demo.

Safety & privacy guarantees:
- Uploads are read strictly in memory (never stored on disk).
- Non-image uploads are rejected with HTTP 400.
- Uses the exact Phase 2 16-bit preserving letterbox preprocessing.
- Uses frozen Phase 6 val-fitted temperature & "needs review" band (never refit).
- Always returns: "Research use only, not for diagnosis".

Run locally:
    cd demo/backend
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration import apply_temperature, prob_to_logit
from src.data import letterbox_resize_to_u16, to_model_input_chw

DISCLAIMER = "Research use only, not for diagnosis"
ALLOWED_MIME_PREFIX = "image/"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file
IMG_SIZE = 384

WEIGHTS_PATH = Path(os.environ.get("MODEL_A_WEIGHTS", REPO_ROOT / "demo_bundle" / "model_A_seed1.pt"))
CALIBRATION_PATH = Path(os.environ.get("CALIBRATION_JSON", REPO_ROOT / "demo_bundle" / "frozen_val_calibration.json"))

app = FastAPI(title="Pediatric Wrist Fracture Research Demo", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_STATE: dict[str, Any] = {"loaded": False, "model": None, "calibration": None, "device": None, "error": None}


def _validate_xray_like(arr_raw: np.ndarray, arr_01: np.ndarray, filename: str) -> None:
    """Conservative sanity guard to reject obvious non-X-rays (color photos, bright white documents).

    Thresholds are intentionally loose so real 16-bit/8-bit wrist X-rays (and slightly tinted
    RGB viewer exports) always pass. This is NOT a guaranteed medical OOD detector.
    """
    # 1. Color check (reject strongly colored RGB photos)
    if arr_raw.ndim == 3 and arr_raw.shape[2] >= 3:
        scale = 65535.0 if arr_raw.dtype == np.uint16 else (255.0 if arr_raw.dtype == np.uint8 else float(max(arr_raw.max(), 1.0)))
        r = arr_raw[..., 0].astype(np.float32) / scale
        g = arr_raw[..., 1].astype(np.float32) / scale
        b = arr_raw[..., 2].astype(np.float32) / scale
        mean_chroma = max(
            float(np.abs(r - g).mean()),
            float(np.abs(g - b).mean()),
            float(np.abs(r - b).mean()),
        )
        if mean_chroma > 0.04:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Image appears to be a color photo rather than a grayscale wrist X-ray ({filename}). "
                    "Please upload a grayscale AP/lateral radiograph."
                ),
            )

    # 2. Bright document check (reject bright white pages with almost no dark X-ray background)
    median_val = float(np.median(arr_01))
    dark_frac = float((arr_01 < 0.15).mean())
    if median_val > 0.70 and dark_frac < 0.05:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image appears to be a bright document/photo without a radiograph background ({filename}). "
                "Please upload a wrist X-ray."
            ),
        )


def _load_bytes_as_float01(raw: bytes, filename: str) -> np.ndarray:
    """Validate uploaded bytes as an image and convert to float32 [0, 1] without 8-bit clipping."""
    if not raw:
        raise HTTPException(status_code=400, detail=f"Empty file uploaded: {filename}")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail=f"File too large (>25 MB): {filename}")

    try:
        with Image.open(io.BytesIO(raw)) as verify_img:
            verify_img.verify()
        with Image.open(io.BytesIO(raw)) as img:
            arr_raw = np.asarray(img)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or non-image file: {filename}") from exc

    arr = arr_raw
    if arr.ndim == 3:
        if arr.shape[2] >= 3 and np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]):
            arr = arr[..., 0]
            if arr.dtype == np.uint16:
                arr_01 = np.clip(arr.astype(np.float32) / 65535.0, 0.0, 1.0)
            elif arr.dtype == np.uint8:
                arr_01 = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported image pixel format ({arr.dtype}): {filename}")
            _validate_xray_like(arr_raw, arr_01, filename)
            return arr_01
        else:
            max_val = 65535.0 if arr.dtype == np.uint16 else (255.0 if arr.dtype == np.uint8 else float(max(arr.max(), 1.0)))
            lum = 0.299 * arr[..., 0].astype(np.float32) + 0.587 * arr[..., 1].astype(np.float32) + 0.114 * arr[..., 2].astype(np.float32)
            arr_01 = np.clip(lum / max_val, 0.0, 1.0).astype(np.float32)
            _validate_xray_like(arr_raw, arr_01, filename)
            return arr_01

    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    elif arr.dtype in (np.int32, np.uint32):
        max_seen = float(arr.max()) if arr.size else 1.0
        denom = 65535.0 if max_seen > 255.0 else 255.0
        if max_seen > 65535.0:
            denom = max_seen
        out = arr.astype(np.float32) / denom
    elif arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported image pixel format ({arr.dtype}): {filename}")

    arr_01 = np.clip(out, 0.0, 1.0).astype(np.float32)
    _validate_xray_like(arr_raw, arr_01, filename)
    return arr_01


def _overlay_cam_png_b64(arr_01: np.ndarray, cam_01: np.ndarray, alpha: float = 0.40) -> str:
    """Render grayscale X-ray + jet Grad-CAM overlay as base64-encoded PNG (in memory)."""
    gray = np.repeat(np.clip(arr_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    heat = cm.jet(np.clip(cam_01, 0.0, 1.0))[:, :, :3]
    blended = np.clip((1.0 - alpha) * gray + alpha * heat, 0.0, 1.0)
    img_u8 = np.round(blended * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _ensure_model_loaded() -> None:
    if _STATE["loaded"]:
        return
    if not WEIGHTS_PATH.exists() or not CALIBRATION_PATH.exists():
        _STATE["error"] = (
            f"Missing weights or calibration JSON. Expected:\n"
            f"  - {WEIGHTS_PATH}\n"
            f"  - {CALIBRATION_PATH}\n"
            "Download demo_bundle/ from Kaggle Output and place it at repo root."
        )
        raise HTTPException(status_code=503, detail=_STATE["error"])

    import torch
    from src.models import SingleViewNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SingleViewNet(pretrained=False, dropout=0.0).to(device)
    state_dict = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    cal = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))

    _STATE.update({"loaded": True, "model": model, "calibration": cal, "device": device, "error": None})


def _predict_and_gradcam(arr_01_384: np.ndarray) -> tuple[float, np.ndarray]:
    import torch
    import torch.nn.functional as F

    model = _STATE["model"]
    device = _STATE["device"]
    captured: dict[str, Any] = {}

    def fwd_hook(_m, _inp, out):
        captured["fmap"] = out
        if out.requires_grad:
            out.retain_grad()

    handle = model.features.register_forward_hook(fwd_hook)
    try:
        x = torch.from_numpy(to_model_input_chw(arr_01_384)).unsqueeze(0).to(device)
        model.zero_grad(set_to_none=True)
        logit = model(x)
        prob = float(torch.sigmoid(logit).item())
        logit.backward()
        fmap = captured["fmap"]
        weights = fmap.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        cmax = float(cam_np.max())
        if cmax > 0:
            cam_np = cam_np / cmax
        return prob, cam_np
    finally:
        handle.remove()


def _validate_mime(upload: UploadFile) -> None:
    ct = (upload.content_type or "").lower()
    if ct and not ct.startswith(ALLOWED_MIME_PREFIX) and ct != "application/octet-stream":
        raise HTTPException(status_code=400, detail=f"Unsupported content type '{ct}' for {upload.filename}; images only.")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": bool(_STATE["loaded"]),
        "weights_present": WEIGHTS_PATH.exists(),
        "calibration_present": CALIBRATION_PATH.exists(),
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict")
async def predict(
    ap_image: UploadFile = File(...),
    lat_image: UploadFile = File(...),
) -> dict[str, Any]:
    _validate_mime(ap_image)
    _validate_mime(lat_image)

    ap_bytes = await ap_image.read()
    lat_bytes = await lat_image.read()

    # Validate & preprocess strictly in memory (never written to disk)
    ap_raw = _load_bytes_as_float01(ap_bytes, ap_image.filename or "ap_image")
    lat_raw = _load_bytes_as_float01(lat_bytes, lat_image.filename or "lat_image")
    ap_384 = letterbox_resize_to_u16(ap_raw, img_size=IMG_SIZE).astype(np.float32) / 65535.0
    lat_384 = letterbox_resize_to_u16(lat_raw, img_size=IMG_SIZE).astype(np.float32) / 65535.0

    _ensure_model_loaded()

    p_ap, cam_ap = _predict_and_gradcam(ap_384)
    p_lat, cam_lat = _predict_and_gradcam(lat_384)

    # Combine with frozen val-selected B_mean calibration
    cal_models = _STATE["calibration"]["models"]
    b_cfg = cal_models.get("B_mean") or cal_models[next(iter(cal_models))]
    temp = float(b_cfg["temperature"])
    thr95 = float(b_cfg["threshold_sens95"]["threshold"])
    band_low = float(b_cfg["needs_review_band"]["band_low"])
    band_high = float(b_cfg["needs_review_band"]["band_high"])

    b_mean_raw = 0.5 * (p_ap + p_lat)
    b_mean_logit = prob_to_logit(np.array([b_mean_raw]))[0]
    cal_prob = float(apply_temperature(np.array([b_mean_logit]), temp)[0])

    needs_review = bool(band_low < cal_prob < band_high)
    if needs_review:
        state_label = "needs_review"
    elif cal_prob >= thr95:
        state_label = "elevated_risk"
    else:
        state_label = "low_risk"

    return {
        "disclaimer": DISCLAIMER,
        "model_used": "B_mean (Model A seed 1, frozen val temperature & thresholds)",
        "ap_raw_score": round(p_ap, 4),
        "lat_raw_score": round(p_lat, 4),
        "calibrated_score": round(cal_prob, 4),
        "temperature": round(temp, 4),
        "threshold_sens95": round(thr95, 4),
        "review_band": [round(band_low, 4), round(band_high, 4)],
        "needs_review": needs_review,
        "state": state_label,
        "ap_heatmap_png": _overlay_cam_png_b64(ap_384, cam_ap),
        "lat_heatmap_png": _overlay_cam_png_b64(lat_384, cam_lat),
    }
