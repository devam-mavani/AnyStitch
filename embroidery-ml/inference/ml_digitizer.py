"""
ML Inference Engine
Drop-in replacement for the algorithmic Digitizer in the backend.

Changes vs original:
  - Hardcoded absolute path removed — uses relative path resolution
  - predict_region() result no longer references thread_color_rgb
    (removed from model; color comes from ColorExtractor palette)
"""

import math
import numpy as np
import cv2
import torch
from pathlib import Path
from typing import Optional, List, Tuple

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# FIX: resolve backend path relative to this file, not hardcoded to one machine
_ML_DIR      = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _ML_DIR.parent / 'embroidery-backend'
sys.path.insert(0, str(_BACKEND_DIR))

from models.stitch_net import StitchNet
from data.dst_parser import PATCH_SIZE, ANGLE_MAX, DENSITY_MIN, DENSITY_MAX


class MLDigitizer:
    """
    Uses the trained StitchNet to predict stitch parameters per region,
    then uses the algorithmic fill/satin generators with ML-predicted
    parameters instead of hardcoded defaults.
    """

    def __init__(self, checkpoint_path: str,
                 target_width_mm:  float = 100.0,
                 target_height_mm: float = 0.0,
                 max_colors:       int   = 8,
                 target_stitches:  int   = 0,
                 max_jumps:        int   = 0):
        self.target_width_mm  = target_width_mm
        self.target_height_mm = target_height_mm
        self.max_colors       = max_colors
        self.target_stitches  = target_stitches
        self.max_jumps        = max_jumps
        self.device = self._get_device()
        self.model  = self._load_model(checkpoint_path)

    def _get_device(self) -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')

    def _load_model(self, checkpoint_path: str) -> StitchNet:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}\n"
                f"Run train.py first to train the model."
            )
        model = StitchNet(pretrained=False)
        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model.load_state_dict(state['model_state'])
        model = model.to(self.device)
        model.eval()
        print(f"✓ Loaded model from {checkpoint_path} "
              f"(epoch {state.get('epoch', '?')})")
        return model

    def predict_region(self, region_img: np.ndarray) -> dict:
        """
        Given an image crop of one region, predict stitch parameters.
        Returns angle, density, length, and region_type.
        thread_color_rgb is no longer returned — use palette from ColorExtractor.
        """
        patch = cv2.resize(region_img, (PATCH_SIZE, PATCH_SIZE),
                           interpolation=cv2.INTER_AREA)
        patch = patch.astype(np.float32) / 255.0
        tensor = torch.from_numpy(
            patch.transpose(2, 0, 1)
        ).unsqueeze(0).to(self.device)

        return self.model.predict(tensor)

    def digitize(self, img_array: np.ndarray):
        """
        Full digitizing pipeline using ML predictions per region.
        Returns DigitizeResult (same interface as algorithmic Digitizer).
        """
        from core.digitizer import (
            ImagePreprocessor, ColorQuantizer, RegionExtractor,
            FillStitcher, SatinStitcher, UnderlayStitcher, RunningStitcher,
            StitchPoint, StitchType, DigitizeResult,
            apply_pull_compensation, _is_outline_color, _region_is_thin,
        )

        # 1. Preprocess
        preprocessor = ImagePreprocessor()
        img = preprocessor.preprocess(img_array)
        h, w = img.shape[:2]

        px_per_mm = w / self.target_width_mm
        width_mm  = w / px_per_mm
        height_mm = h / px_per_mm

        # 2. Extract colors
        quantizer = ColorQuantizer(self.max_colors)
        quant_img, palette = quantizer.quantize(img)

        # 3. Extract regions
        extractor = RegionExtractor()
        regions   = extractor.extract(quant_img, palette)

        # 4. Per-region: ML predicts params → algorithmic stitchers execute
        all_stitches = []
        underlay_gen = UnderlayStitcher(px_per_mm=px_per_mm)
        prev_color   = None

        for region in regions:
            # Skip background (same check as algorithmic Digitizer)
            if region.is_background:
                continue

            if region.color_index != prev_color:
                if all_stitches:
                    all_stitches.append(StitchPoint(
                        x=all_stitches[-1].x, y=all_stitches[-1].y,
                        stitch_type=StitchType.TRIM,
                        color_index=region.color_index))
                    all_stitches.append(StitchPoint(
                        x=all_stitches[-1].x, y=all_stitches[-1].y,
                        stitch_type=StitchType.COLOR_CHANGE,
                        color_index=region.color_index))
                prev_color = region.color_index

            x, y, bw, bh = region.bbox
            crop = img[y:y+bh, x:x+bw]
            if crop.size == 0:
                continue

            # ML prediction for this region's stitch parameters
            pred = self.predict_region(crop)

            fill_angle   = pred['stitch_angle_deg']
            fill_spacing = pred['stitch_density_mm']
            stitch_len   = pred['stitch_length_mm']
            region_type  = pred['region_type']

            rgb = palette[region.color_index]

            # Respect outline/thin regions the same way the website does.
            # Dark colors or narrow bands → running stitch, no fill.
            use_outline = (
                _is_outline_color(rgb) or
                _region_is_thin(region.contour, px_per_mm, max_width_mm=6.0)
            )

            if use_outline or region_type == 'running':
                brightness = sum(rgb) / 3.0
                passes = 2 if brightness < 80 else 1
                gen = RunningStitcher(
                    stitch_len_mm=2.0,
                    px_per_mm=px_per_mm,
                    passes=passes,
                )
                raw_pts = gen.generate(region.contour)

            else:
                # Edge underlay (fill + satin only)
                underlay_pts = underlay_gen.generate_edge_walk(region.contour)
                for pt in underlay_pts:
                    all_stitches.append(StitchPoint(
                        x=pt[0], y=pt[1],
                        stitch_type=StitchType.NORMAL,
                        color_index=region.color_index))

                if underlay_pts:
                    all_stitches.append(StitchPoint(
                        x=underlay_pts[-1][0], y=underlay_pts[-1][1],
                        stitch_type=StitchType.JUMP,
                        color_index=region.color_index))

                if region_type == 'satin':
                    gen = SatinStitcher(px_per_mm=px_per_mm)
                    raw_pts = gen.generate(region.contour, h, w)
                else:
                    gen = FillStitcher(
                        spacing_mm=fill_spacing,
                        stitch_len_mm=stitch_len,
                        angle_deg=fill_angle,
                        px_per_mm=px_per_mm,
                    )
                    raw_pts = gen.generate(region.contour, h, w)

            raw_pts = apply_pull_compensation(raw_pts, 0.2)

            for pt in raw_pts:
                all_stitches.append(StitchPoint(
                    x=pt[0], y=pt[1],
                    stitch_type=StitchType.NORMAL,
                    color_index=region.color_index))

        if all_stitches:
            all_stitches.append(StitchPoint(
                x=all_stitches[-1].x, y=all_stitches[-1].y,
                stitch_type=StitchType.END, color_index=0))

        # Apply target stitch count limit
        if self.target_stitches > 0:
            normal_count = sum(1 for s in all_stitches
                               if s.stitch_type == StitchType.NORMAL)
            if normal_count > self.target_stitches:
                keep_ratio = self.target_stitches / normal_count
                kept, normal_seen = [], 0
                for s in all_stitches:
                    if s.stitch_type == StitchType.NORMAL:
                        normal_seen += 1
                        if normal_seen / normal_count <= keep_ratio or normal_seen == normal_count:
                            kept.append(s)
                    else:
                        kept.append(s)
                all_stitches = kept

        # Apply max jump stitches limit
        if self.max_jumps > 0:
            filtered, jump_run = [], 0
            for s in all_stitches:
                if s.stitch_type == StitchType.JUMP:
                    jump_run += 1
                    if jump_run <= self.max_jumps:
                        filtered.append(s)
                else:
                    jump_run = 0
                    filtered.append(s)
            all_stitches = filtered

        if all_stitches:
            all_stitches.append(StitchPoint(
                x=all_stitches[-1].x, y=all_stitches[-1].y,
                stitch_type=StitchType.END, color_index=0))

        # Build preview via Digitizer helper
        from core.digitizer import Digitizer
        d = Digitizer(
            target_width_mm=self.target_width_mm,
            target_height_mm=self.target_height_mm,
            max_colors=self.max_colors,
            target_stitches=self.target_stitches,
            max_jumps=self.max_jumps,
        )
        preview = d._build_preview(all_stitches, palette, width_mm, height_mm)

        return DigitizeResult(
            stitches=all_stitches,
            colors=palette,
            width_mm=width_mm,
            height_mm=height_mm,
            stitch_count=sum(1 for s in all_stitches
                             if s.stitch_type == StitchType.NORMAL),
            region_count=len(regions),
            preview_data=preview,
        )

    def digitize_with_objects(self, img_array):
        """
        Same as digitize() but also returns a list of RegionObject —
        one per stitched region — for use with emb_exporter.export_to_emb_bytes().

        Returns:
            (DigitizeResult, List[RegionObject])
        """
        import sys
        from pathlib import Path
        _BACKEND_DIR = Path(__file__).resolve().parent.parent.parent / 'embroidery-backend'
        sys.path.insert(0, str(_BACKEND_DIR))

        from core.digitizer import (
            ImagePreprocessor, ColorQuantizer, RegionExtractor,
            FillStitcher, SatinStitcher, UnderlayStitcher, RunningStitcher,
            StitchPoint, StitchType, DigitizeResult,
            apply_pull_compensation, _is_outline_color, _region_is_thin,
        )
        from core.emb_exporter import RegionObject

        # ── Preprocess ────────────────────────────────────────────────────────
        preprocessor = ImagePreprocessor()
        img = preprocessor.preprocess(img_array)
        h, w = img.shape[:2]

        px_per_mm = w / self.target_width_mm
        width_mm  = w / px_per_mm
        height_mm = h / px_per_mm

        # ── Color quantize ────────────────────────────────────────────────────
        quantizer = ColorQuantizer(self.max_colors)
        quant_img, palette = quantizer.quantize(img)

        # ── Region extract ────────────────────────────────────────────────────
        extractor = RegionExtractor()
        regions   = extractor.extract(quant_img, palette)

        # ── Per-region ML prediction + stitch generation ──────────────────────
        all_stitches   = []
        region_objects = []            # ← one RegionObject per region
        underlay_gen   = UnderlayStitcher(px_per_mm=px_per_mm)
        prev_color     = None

        for region in regions:
            # Skip background
            if region.is_background:
                continue

            # Color change
            if region.color_index != prev_color:
                if all_stitches:
                    all_stitches.append(StitchPoint(
                        x=all_stitches[-1].x, y=all_stitches[-1].y,
                        stitch_type=StitchType.TRIM,
                        color_index=region.color_index))
                    all_stitches.append(StitchPoint(
                        x=all_stitches[-1].x, y=all_stitches[-1].y,
                        stitch_type=StitchType.COLOR_CHANGE,
                        color_index=region.color_index))
                prev_color = region.color_index

            # TRIM + JUMP between same-color regions that are far apart
            contour_start = region.contour[0][0]
            region_start_x, region_start_y = float(contour_start[0]), float(contour_start[1])
            if all_stitches:
                last = all_stitches[-1]
                travel_dist = math.hypot(last.x - region_start_x, last.y - region_start_y)
                if travel_dist > px_per_mm * 2.0:
                    all_stitches.append(StitchPoint(
                        x=last.x, y=last.y,
                        stitch_type=StitchType.TRIM,
                        color_index=region.color_index))
                    all_stitches.append(StitchPoint(
                        x=region_start_x, y=region_start_y,
                        stitch_type=StitchType.JUMP,
                        color_index=region.color_index))

            x, y, bw, bh = region.bbox
            crop = img[y:y+bh, x:x+bw]
            if crop.size == 0:
                continue

            # ML prediction
            pred         = self.predict_region(crop)
            fill_angle   = pred['stitch_angle_deg']
            fill_spacing = pred['stitch_density_mm']
            stitch_len   = pred['stitch_length_mm']
            region_type  = pred['region_type']   # 'fill' | 'satin' | 'running'

            # Build RegionObject for .emb export
            r, g, b = palette[region.color_index]
            region_objects.append(RegionObject(
                region_type   = region_type,
                color_rgb     = (int(r), int(g), int(b)),
                angle_deg     = fill_angle,
                density_mm    = fill_spacing,
                stitch_len_mm = stitch_len,
                contour_pts   = region.contour,
                color_index   = region.color_index,
                px_per_mm     = px_per_mm,
            ))

            rgb = palette[region.color_index]

            # Outline detection: same logic as algorithmic Digitizer.
            # Dark colors or thin rings (detected by compactness, not bounding box)
            # → running stitch trace only, no fill, no underlay.
            use_outline = (
                _is_outline_color(rgb) or
                _region_is_thin(region.contour, px_per_mm, max_width_mm=6.0) or
                region_type == 'running'
            )

            if use_outline:
                brightness = sum(rgb) / 3.0
                passes = 2 if brightness < 80 else 1
                gen = RunningStitcher(
                    stitch_len_mm=2.0,
                    px_per_mm=px_per_mm,
                    passes=passes,
                )
                raw_pts = gen.generate(region.contour)
                raw_pts = apply_pull_compensation(raw_pts, 0.2)
                for pt in raw_pts:
                    all_stitches.append(StitchPoint(
                        x=pt[0], y=pt[1],
                        stitch_type=StitchType.NORMAL,
                        color_index=region.color_index))
                continue

            # Edge underlay (fill + satin only)
            underlay_pts = underlay_gen.generate_edge_walk(region.contour)
            for pt in underlay_pts:
                all_stitches.append(StitchPoint(
                    x=pt[0], y=pt[1],
                    stitch_type=StitchType.NORMAL,
                    color_index=region.color_index))
            if underlay_pts:
                all_stitches.append(StitchPoint(
                    x=underlay_pts[-1][0], y=underlay_pts[-1][1],
                    stitch_type=StitchType.JUMP,
                    color_index=region.color_index))

            # Fill / Satin stitches
            if region_type == 'satin':
                gen = SatinStitcher(px_per_mm=px_per_mm)
                raw_pts = gen.generate(region.contour, h, w)
            else:
                gen = FillStitcher(
                    spacing_mm    = fill_spacing,
                    stitch_len_mm = stitch_len,
                    angle_deg     = fill_angle,
                    px_per_mm     = px_per_mm,
                )
                raw_pts = gen.generate(region.contour, h, w)

            raw_pts = apply_pull_compensation(raw_pts, 0.2)
            for pt in raw_pts:
                all_stitches.append(StitchPoint(
                    x=pt[0], y=pt[1],
                    stitch_type=StitchType.NORMAL,
                    color_index=region.color_index))

        if all_stitches:
            all_stitches.append(StitchPoint(
                x=all_stitches[-1].x, y=all_stitches[-1].y,
                stitch_type=StitchType.END, color_index=0))

        # Build DigitizeResult
        from core.digitizer import Digitizer
        d = Digitizer(
            target_width_mm  = self.target_width_mm,
            target_height_mm = self.target_height_mm,
            max_colors       = self.max_colors,
            target_stitches  = self.target_stitches,
            max_jumps        = self.max_jumps,
        )
        preview = d._build_preview(all_stitches, palette, width_mm, height_mm)

        dig_result = DigitizeResult(
            stitches     = all_stitches,
            colors       = palette,
            width_mm     = width_mm,
            height_mm    = height_mm,
            stitch_count = sum(1 for s in all_stitches
                               if s.stitch_type == StitchType.NORMAL),
            region_count = len(regions),
            preview_data = preview,
        )
        return dig_result, region_objects
