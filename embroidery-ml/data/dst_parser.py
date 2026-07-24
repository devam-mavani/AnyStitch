"""
DST Parser & Renderer
Converts .dst files into:
  1. Rendered bitmap images (the "source image" equivalent)
  2. Structured stitch records for training labels

Changes vs original:
  - SCALE 0.3 → 0.6  (higher-res renders; thin outlines survive)
  - line thickness 1 → 2  (filled-looking patches closer to real logo input)
  - Sliding window patch extraction (10-20x more training samples)
  - Fixed density label (area/total_length instead of area/count/100)

Augmentation update:
  - STRIDE PATCH_SIZE*2 → PATCH_SIZE  (2-3x more patches per file)
  - MAX_PER_BLOCK 12 → 20             (more patches from large blocks)
  - Added DSTAugmenter class          (coordinate-level augmentation,
                                       5x dataset expansion via rotation+scale)
"""

import numpy as np
import cv2
import pyembroidery
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math
import copy
import random


@dataclass
class StitchRecord:
    """One labeled sample extracted from a DST file."""
    patch: np.ndarray           # shape (64, 64, 3) float32
    stitch_angle: float         # 0–180 degrees (normalized 0–1)
    stitch_density: float       # mm spacing (normalized 0–1)
    stitch_length: float        # avg stitch length mm (normalized 0–1)
    color_r: float              # thread color R (0–1)
    color_g: float              # thread color G (0–1)
    color_b: float              # thread color B (0–1)
    region_type: int            # 0=fill, 1=satin, 2=running


@dataclass
class ParsedDST:
    """Everything extracted from one .dst file."""
    filepath: str
    render: np.ndarray
    width_mm: float
    height_mm: float
    stitch_count: int
    color_blocks: List[dict]
    records: List[StitchRecord]


# ── Normalization ranges ────────────────────────────────────────────────────
ANGLE_MAX    = 180.0
DENSITY_MIN  = 0.2
DENSITY_MAX  = 2.0
LENGTH_MIN   = 0.5
LENGTH_MAX   = 12.0
PATCH_SIZE   = 128


class DSTAugmenter:
    """
    Coordinate-level augmentation on parsed color blocks.

    Operates on the raw stitch point arrays (before rendering), so each
    variant produces genuinely different pixel content AND correct labels.
    Rotation variants are the most valuable: they directly diversify the
    angle label distribution which is the hardest label to learn.

    Usage:
        augmenter = DSTAugmenter()
        variants = augmenter.augment(parsed, n_variants=5)
        for v in variants:
            all_records.extend(v.records)
    """

    def augment(self, parsed: ParsedDST, n_variants: int = 5) -> List[ParsedDST]:
        """
        Returns n_variants augmented copies of parsed.
        Each variant independently randomizes rotation and scale per color block.
        """
        variants = []
        parser = DSTParser()

        for _ in range(n_variants):
            aug_blocks = []
            for b in parsed.color_blocks:
                if not b:
                    aug_blocks.append(b)
                    continue
                aug_blocks.append(self._augment_block(b))

            if not aug_blocks:
                continue

            # Recompute overall bounding box from augmented blocks
            all_pts = np.vstack([b['points'] for b in aug_blocks if b and 'points' in b])
            min_x = float(all_pts[:, 0].min())
            min_y = float(all_pts[:, 1].min())
            max_x = float(all_pts[:, 0].max())
            max_y = float(all_pts[:, 1].max())
            w_units = max_x - min_x
            h_units = max_y - min_y

            if w_units < 50 or h_units < 50:
                continue

            # Re-render from augmented blocks
            render = parser._render_from_blocks(
                aug_blocks, min_x, min_y, w_units, h_units)

            # Re-extract patches
            records = parser._build_records(
                aug_blocks, render, min_x, min_y, w_units, h_units)

            if not records:
                continue

            variant = ParsedDST(
                filepath=parsed.filepath + f"_aug",
                render=render,
                width_mm=w_units / 10.0,
                height_mm=h_units / 10.0,
                stitch_count=parsed.stitch_count,
                color_blocks=aug_blocks,
                records=records,
            )
            variants.append(variant)

        return variants

    def _augment_block(self, block: dict) -> dict:
        b = copy.deepcopy(block)
        pts = b['points'].copy()   # (N, 2) float32

        # ── Random rotation around centroid ──────────────────────────────
        # Use 90° multiples + random offset to ensure full 0–180° angle coverage
        base_angle = random.choice([0, 45, 90, 135])
        jitter     = random.uniform(-25.0, 25.0)
        angle      = base_angle + jitter
        rad        = math.radians(angle)
        cx, cy     = pts.mean(axis=0)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        centered   = pts - [cx, cy]
        rotated    = np.stack([
            centered[:, 0] * cos_a - centered[:, 1] * sin_a,
            centered[:, 0] * sin_a + centered[:, 1] * cos_a,
        ], axis=1) + [cx, cy]

        # Update the angle label to match rotation
        b['angle_deg'] = (block['angle_deg'] + angle) % 180.0

        # ── Random scale (diversifies density + length labels) ───────────
        scale = random.uniform(0.75, 1.30)
        cx2, cy2 = rotated.mean(axis=0)
        scaled   = (rotated - [cx2, cy2]) * scale + [cx2, cy2]

        b['points']        = scaled.astype(np.float32)
        b['avg_length_mm'] = float(np.clip(
            block['avg_length_mm'] * scale, LENGTH_MIN, LENGTH_MAX))
        b['density_mm']    = float(np.clip(
            block['density_mm'] * scale, DENSITY_MIN, DENSITY_MAX))

        # Update bbox and normalized label values
        b['bbox'] = (
            float(b['points'][:, 0].min()), float(b['points'][:, 1].min()),
            float(b['points'][:, 0].max()), float(b['points'][:, 1].max()),
        )

        return b


class DSTParser:

    def parse(self, dst_path: str) -> Optional[ParsedDST]:
        try:
            pattern = pyembroidery.read(dst_path)
            if not pattern or not pattern.stitches:
                return None

            stitches = pattern.stitches

            xs = [s[0] for s in stitches if s[2] == pyembroidery.STITCH]
            ys = [s[1] for s in stitches if s[2] == pyembroidery.STITCH]
            if not xs:
                return None

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            w_units = max_x - min_x
            h_units = max_y - min_y

            width_mm  = w_units / 10.0
            height_mm = h_units / 10.0

            if width_mm < 5 or height_mm < 5:
                return None

            render = self._render(stitches, min_x, min_y, w_units, h_units,
                                  pattern.threadlist)

            color_blocks = self._extract_color_blocks(
                stitches, pattern.threadlist, min_x, min_y)

            records = self._build_records(
                color_blocks, render, min_x, min_y, w_units, h_units)

            stitch_count = sum(1 for s in stitches
                               if s[2] == pyembroidery.STITCH)

            return ParsedDST(
                filepath=dst_path,
                render=render,
                width_mm=width_mm,
                height_mm=height_mm,
                stitch_count=stitch_count,
                color_blocks=color_blocks,
                records=records
            )

        except Exception as e:
            print(f"  [!] Failed to parse {Path(dst_path).name}: {e}")
            return None

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render(self, stitches, min_x, min_y, w_units, h_units,
                threadlist) -> np.ndarray:
        SCALE = 0.6
        img_w = max(int(w_units * SCALE) + 20, 64)
        img_h = max(int(h_units * SCALE) + 20, 64)

        img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 245

        color_idx = 0
        colors = self._get_thread_colors(threadlist)
        prev_x = prev_y = None
        drawing = False

        for stitch in stitches:
            x, y, cmd = stitch[0], stitch[1], stitch[2]
            px = int((x - min_x) * SCALE) + 10
            py = int((y - min_y) * SCALE) + 10
            px = max(0, min(img_w - 1, px))
            py = max(0, min(img_h - 1, py))

            if cmd == pyembroidery.STITCH:
                if drawing and prev_x is not None:
                    color = colors[color_idx % len(colors)]
                    cv2.line(img, (prev_x, prev_y), (px, py),
                             color, thickness=2, lineType=cv2.LINE_AA)
                prev_x, prev_y = px, py
                drawing = True

            elif cmd in (pyembroidery.JUMP, pyembroidery.TRIM):
                prev_x, prev_y = px, py
                drawing = False

            elif cmd == pyembroidery.COLOR_CHANGE:
                color_idx += 1
                drawing = False

        return img

    def _render_from_blocks(self, color_blocks: List[dict],
                             min_x: float, min_y: float,
                             w_units: float, h_units: float) -> np.ndarray:
        """
        Render directly from augmented color_blocks (no raw stitch list needed).
        Used by DSTAugmenter after coordinate transforms.
        """
        SCALE = 0.6
        img_w = max(int(w_units * SCALE) + 20, 64)
        img_h = max(int(h_units * SCALE) + 20, 64)
        img   = np.ones((img_h, img_w, 3), dtype=np.uint8) * 245

        for block in color_blocks:
            if not block or 'points' not in block or len(block['points']) < 2:
                continue
            color = block.get('color_bgr', (30, 30, 180))
            pts   = block['points']
            for i in range(1, len(pts)):
                x0 = int((pts[i-1][0] - min_x) * SCALE) + 10
                y0 = int((pts[i-1][1] - min_y) * SCALE) + 10
                x1 = int((pts[i][0]   - min_x) * SCALE) + 10
                y1 = int((pts[i][1]   - min_y) * SCALE) + 10
                x0 = max(0, min(img_w - 1, x0))
                y0 = max(0, min(img_h - 1, y0))
                x1 = max(0, min(img_w - 1, x1))
                y1 = max(0, min(img_h - 1, y1))
                cv2.line(img, (x0, y0), (x1, y1),
                         color, thickness=2, lineType=cv2.LINE_AA)

        return img

    def _get_thread_colors(self, threadlist) -> List[Tuple[int,int,int]]:
        defaults = [
            (30, 30, 180), (30, 120, 30), (180, 30, 30),
            (30, 30, 30),  (180, 120, 30), (120, 30, 180),
        ]
        if not threadlist:
            return defaults

        colors = []
        for t in threadlist:
            if hasattr(t, 'color') and t.color:
                r = (t.color >> 16) & 0xFF
                g = (t.color >> 8)  & 0xFF
                b =  t.color        & 0xFF
                colors.append((b, g, r))
            else:
                colors.append(defaults[len(colors) % len(defaults)])

        return colors if colors else defaults

    # ── Color Block Extraction ────────────────────────────────────────────────

    def _extract_color_blocks(self, stitches, threadlist,
                               min_x, min_y) -> List[dict]:
        blocks = []
        current = []
        color_idx = 0
        colors = self._get_thread_colors(threadlist)

        for s in stitches:
            cmd = s[2]
            if cmd == pyembroidery.STITCH:
                current.append((s[0], s[1]))
            elif cmd == pyembroidery.COLOR_CHANGE:
                if current:
                    blocks.append(self._analyze_block(
                        current, colors[color_idx % len(colors)], color_idx))
                current = []
                color_idx += 1
            elif cmd == pyembroidery.END:
                if current:
                    blocks.append(self._analyze_block(
                        current, colors[color_idx % len(colors)], color_idx))
                break

        return blocks

    def _analyze_block(self, points: List[Tuple],
                        color_bgr: Tuple, color_idx: int) -> dict:
        if len(points) < 2:
            return {}

        pts = np.array(points, dtype=np.float32)

        diffs = np.diff(pts, axis=0)
        lengths_units = np.linalg.norm(diffs, axis=1)
        lengths_mm    = lengths_units / 10.0

        normal = lengths_mm[lengths_mm < 15.0]
        if len(normal) == 0:
            normal = lengths_mm

        avg_length_mm = float(np.median(normal))

        # ── Angle: computed from stitch DISPLACEMENT vectors, not point coords ──
        # PCA on raw coordinates finds the bbox orientation, not the stitch
        # direction. PCA on displacement vectors finds the actual thread angle.
        if len(pts) > 10:
            diffs_valid = diffs[lengths_units < 150.0]   # exclude jumps (>15mm)
            if len(diffs_valid) > 5:
                cov = np.cov(diffs_valid.T)
                if cov.ndim == 2:
                    vals, vecs = np.linalg.eigh(cov)
                    principal = vecs[:, np.argmax(vals)]
                    angle_deg = math.degrees(math.atan2(principal[1], principal[0])) % 180
                else:
                    angle_deg = 0.0
            else:
                angle_deg = 0.0
        else:
            angle_deg = 0.0

        bbox_w = pts[:, 0].max() - pts[:, 0].min()
        bbox_h = pts[:, 1].max() - pts[:, 1].min()

        total_length_mm = float(np.sum(lengths_mm[lengths_mm < 15.0])) if len(normal) > 0 else 1.0
        area_mm2 = (bbox_w / 10.0) * (bbox_h / 10.0)
        if total_length_mm > 0 and area_mm2 > 0:
            density_mm = float(np.clip(area_mm2 / total_length_mm, DENSITY_MIN, DENSITY_MAX))
        else:
            density_mm = 0.35

        # ── Region type: multi-signal classifier (replaces aspect > 3.0 rule) ──
        # Old rule only checked aspect ratio — missed wide satin columns and
        # mis-classified narrow fill blocks. Now uses 4 independent signals:
        #
        #   1. aspect ratio of bbox         (satin is narrow + long)
        #   2. stitch count per mm²         (running is sparse; fill is dense)
        #   3. avg stitch length            (running stitches are long jumps)
        #   4. direction consistency        (satin stitches are highly parallel)
        #
        # Each signal votes; majority wins with fill as the default tiebreak.

        aspect = max(bbox_w, bbox_h) / max(min(bbox_w, bbox_h), 1.0)
        stitch_density_per_mm2 = len(points) / max(area_mm2, 0.01)
        n_valid_diffs = diffs[lengths_units < 150.0]

        # Direction consistency: std of stitch angles (low = parallel = satin)
        if len(n_valid_diffs) > 5:
            stitch_angles = np.degrees(np.arctan2(n_valid_diffs[:, 1],
                                                   n_valid_diffs[:, 0])) % 180
            angle_std = float(np.std(stitch_angles))
        else:
            angle_std = 90.0

        votes_satin   = 0
        votes_running = 0

        if aspect > 2.5 and min(bbox_w, bbox_h) < 300:
            votes_satin += 2          # strong bbox signal
        if angle_std < 25.0:
            votes_satin += 1          # stitches are parallel
        if avg_length_mm > 3.0 and avg_length_mm < 7.5:
            votes_satin += 1          # typical satin stitch length

        if avg_length_mm < 1.8:
            votes_running += 2        # very short stitches = outline/running
        if stitch_density_per_mm2 < 0.5:
            votes_running += 1        # sparse = running
        if len(points) < 80:
            votes_running += 1        # few stitches = likely outline

        if votes_satin >= 2 and votes_satin > votes_running:
            region_type = 1   # satin
        elif votes_running >= 2 and votes_running > votes_satin:
            region_type = 2   # running/outline
        else:
            region_type = 0   # fill

        b, g, r = color_bgr
        return {
            "color_idx":     color_idx,
            "color_bgr":     color_bgr,
            "color_rgb_01":  (r/255.0, g/255.0, b/255.0),
            "angle_deg":     angle_deg,
            "density_mm":    density_mm,
            "avg_length_mm": avg_length_mm,
            "region_type":   region_type,
            "stitch_count":  len(points),
            "bbox":          (pts[:,0].min(), pts[:,1].min(),
                              pts[:,0].max(), pts[:,1].max()),
            "points":        pts,
        }

    # ── Patch Extraction (Sliding Window) ────────────────────────────────────

    def _build_records(self, color_blocks, render,
                        min_x, min_y, w_units, h_units) -> List[StitchRecord]:
        """
        Sliding window extraction across each color block bbox.
        STRIDE reduced to PATCH_SIZE (was PATCH_SIZE*2) — 2-3x more patches.
        MAX_PER_BLOCK raised to 20 (was 12) — more from large blocks.
        Blank patches (std < 8) are skipped to avoid training on background.
        """
        records = []
        img_h, img_w = render.shape[:2]
        SCALE = 0.6              # must match _render()
        STRIDE = PATCH_SIZE      # was PATCH_SIZE * 2 — doubles patch yield
        MAX_PER_BLOCK = 20       # was 12

        for block in color_blocks:
            if not block or block.get('stitch_count', 0) < 10:
                continue

            bx0, by0, bx1, by1 = block['bbox']
            px0 = max(0, int((bx0 - min_x) * SCALE) - 8)
            py0 = max(0, int((by0 - min_y) * SCALE) - 8)
            px1 = min(img_w, int((bx1 - min_x) * SCALE) + 8)
            py1 = min(img_h, int((by1 - min_y) * SCALE) + 8)

            if px1 <= px0 or py1 <= py0:
                continue

            cr, cg, cb = block['color_rgb_01']

            def make_record(patch_raw):
                if patch_raw.size == 0:
                    return None
                patch = cv2.resize(patch_raw, (PATCH_SIZE, PATCH_SIZE),
                                   interpolation=cv2.INTER_AREA)
                patch = patch.astype(np.float32) / 255.0
                return StitchRecord(
                    patch=patch,
                    stitch_angle=float(block['angle_deg']) / ANGLE_MAX,
                    stitch_density=float(np.clip(
                        (block['density_mm'] - DENSITY_MIN) /
                        (DENSITY_MAX - DENSITY_MIN), 0, 1)),
                    stitch_length=float(np.clip(
                        (block['avg_length_mm'] - LENGTH_MIN) /
                        (LENGTH_MAX - LENGTH_MIN), 0, 1)),
                    color_r=float(cr),
                    color_g=float(cg),
                    color_b=float(cb),
                    region_type=int(block['region_type']),
                )

            region_w = px1 - px0
            region_h = py1 - py0
            n_extracted = 0

            if region_w >= PATCH_SIZE and region_h >= PATCH_SIZE:
                for sy in range(py0, py1 - PATCH_SIZE + 1, STRIDE):
                    for sx in range(px0, px1 - PATCH_SIZE + 1, STRIDE):
                        if n_extracted >= MAX_PER_BLOCK:
                            break
                        patch_raw = render[sy:sy+PATCH_SIZE, sx:sx+PATCH_SIZE]
                        if patch_raw.std() < 8.0:
                            continue
                        rec = make_record(patch_raw)
                        if rec:
                            records.append(rec)
                            n_extracted += 1
                    if n_extracted >= MAX_PER_BLOCK:
                        break

            # Fallback: block smaller than patch size → resize whole region
            if n_extracted == 0:
                patch_raw = render[py0:py1, px0:px1]
                rec = make_record(patch_raw)
                if rec:
                    records.append(rec)

        return records
