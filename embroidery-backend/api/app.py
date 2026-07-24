"""
embroidery-backend/api/app.py
FastAPI backend for StitchForge — Image to Embroidery Converter.

Endpoints:
  POST /convert   — accepts an image + settings, returns DST/PES/etc file + preview
  GET  /health    — health check

Run with:
  cd embroidery-backend
  uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
import os
import time
import base64
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import cv2

# ── Path setup ────────────────────────────────────────────────────────────────
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
ML_DIR      = PROJECT_DIR / 'embroidery-ml'

sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(ML_DIR))

# ── ML model (loaded once at startup) ────────────────────────────────────────
CHECKPOINT = ML_DIR / 'checkpoints' / 'best_model.pt'
USE_ML     = CHECKPOINT.exists()

if USE_ML:
    from inference.ml_digitizer import MLDigitizer
    print(f"✓ ML model found at {CHECKPOINT} — using MLDigitizer")
else:
    print(f"⚠  No ML checkpoint at {CHECKPOINT} — falling back to algorithmic Digitizer")

from core.digitizer import Digitizer
from core.exporter  import export_to_bytes, SUPPORTED_FORMATS
from core.emb_exporter import export_to_emb_bytes

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="StitchForge API",
    description="Convert images to embroidery files (DST, PES, JEF, etc.)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_digitizer(
    target_width_mm:  float,
    target_height_mm: float,
    target_stitches:  int,
    max_jumps:        int,
    outline_only:     bool = False,
):
    """Return an ML or algorithmic digitizer."""
    if USE_ML:
        return MLDigitizer(
            checkpoint_path=str(CHECKPOINT),
            target_width_mm=target_width_mm,
            target_height_mm=target_height_mm,
            target_stitches=target_stitches,
            max_jumps=max_jumps,
        )
    else:
        return Digitizer(
            target_width_mm=target_width_mm,
            target_height_mm=target_height_mm,
            target_stitches=target_stitches,
            max_jumps=max_jumps,
            outline_only=outline_only,
        )


# ── /health ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":     "ok",
        "ml_enabled": USE_ML,
        "checkpoint": str(CHECKPOINT) if USE_ML else None,
    }


# ── /convert ──────────────────────────────────────────────────────────────────
@app.post("/convert")
async def convert(
    image:            UploadFile = File(...),
    format:           str   = Form("dst"),
    target_width_mm:  float = Form(100.0),
    target_height_mm: float = Form(0.0),
    target_stitches:  int   = Form(0),
    max_jumps:        int   = Form(0),
    include_preview:  bool  = Form(True),
    outline_only:     bool  = Form(False),
):
    # ── Validate format ───────────────────────────────────────────────────────
    fmt = format.lower().lstrip('.')
    all_formats = set(SUPPORTED_FORMATS) | {'emb'}
    if fmt not in all_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{fmt}'. Choose from: {', '.join(sorted(all_formats))}"
        )

    # ── Read + decode image ───────────────────────────────────────────────────
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image file.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image. Send PNG, JPG, or WebP.")

    # ── Digitize ──────────────────────────────────────────────────────────────
    t0 = time.time()
    try:
        digitizer = get_digitizer(
            target_width_mm=target_width_mm,
            target_height_mm=target_height_mm,
            target_stitches=target_stitches,
            max_jumps=max_jumps,
            outline_only=outline_only,
        )
        result = digitizer.digitize(img)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Digitizing failed: {e}")

    elapsed = time.time() - t0

    # ── Export to embroidery file bytes ───────────────────────────────────────
    try:
        if fmt == 'emb' and USE_ML:
            # Object-level .emb — re-run with digitize_with_objects to get regions
            from inference.ml_digitizer import MLDigitizer as _ML
            _ml = _ML(
                checkpoint_path  = str(CHECKPOINT),
                target_width_mm  = target_width_mm,
                target_height_mm = target_height_mm,
                target_stitches  = target_stitches,
                max_jumps        = max_jumps,
            )
            result, region_objects = _ml.digitize_with_objects(img)
            file_bytes = export_to_emb_bytes(result, region_objects)
        else:
            file_bytes = export_to_bytes(result, fmt)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {e}")

    file_b64 = base64.b64encode(file_bytes).decode('utf-8')

    # ── Build preview payload ─────────────────────────────────────────────────
    preview = None
    if include_preview:
        from core.digitizer import StitchType

        hex_colors = [
            '#{:02x}{:02x}{:02x}'.format(r, g, b)
            for r, g, b in result.colors
        ]

        xs = [s.x for s in result.stitches]
        ys = [s.y for s in result.stitches]
        min_x = float(min(xs)) if xs else 0.0
        min_y = float(min(ys)) if ys else 0.0

        stitch_type_map = {
            StitchType.NORMAL:       'normal',
            StitchType.JUMP:         'jump',
            StitchType.TRIM:         'trim',
            StitchType.COLOR_CHANGE: 'color_change',
            StitchType.END:          'end',
        }

        stitches_payload = [
            {
                'x': float(round(s.x - min_x, 2)),
                'y': float(round(s.y - min_y, 2)),
                't': stitch_type_map.get(s.stitch_type, 'normal'),
                'c': int(s.color_index),
            }
            for s in result.stitches
        ]

        preview = {
            'stitches': stitches_payload,
            'colors':   hex_colors,
            'width_mm': float(result.width_mm),
            'height_mm': float(result.height_mm),
        }

    # ── Response ──────────────────────────────────────────────────────────────
    stem     = Path(image.filename).stem if image.filename else 'design'
    filename = f"{stem}.{fmt}"

    return JSONResponse({
        'filename':          filename,
        'format':            fmt,
        'stitch_count':      int(result.stitch_count),
        'region_count':      int(result.region_count),
        'width_mm':          float(result.width_mm),
        'height_mm':         float(result.height_mm),
        'color_count':       int(len(result.colors)),
        'processing_time_s': round(elapsed, 2),
        'ml_used':           USE_ML,
        'file_b64':          file_b64,
        'preview':           preview,
    })
