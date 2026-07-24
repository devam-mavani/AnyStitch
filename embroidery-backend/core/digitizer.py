"""
core/digitizer.py
Algorithmic embroidery digitizer.

Provides:
  - ImagePreprocessor   — clean + resize input image
  - ColorExtractor      — extract exact colors from image (no invented averages)
  - RegionExtractor     — find per-color filled regions
  - FillStitcher        — parallel-line fill stitch generator
  - SatinStitcher       — satin (zigzag) stitch generator
  - RunningStitcher     — outline/border stitch generator (traces contour)
  - UnderlayStitcher    — edge-walk underlay generator
  - StitchPoint / StitchType / DigitizeResult — data classes
  - apply_pull_compensation — shrink contours slightly
  - Digitizer           — top-level orchestrator (algorithmic mode)
"""

import cv2
import numpy as np
import pyembroidery
import base64
import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

class StitchType(Enum):
    NORMAL       = auto()
    JUMP         = auto()
    TRIM         = auto()
    COLOR_CHANGE = auto()
    END          = auto()


@dataclass
class StitchPoint:
    x: float
    y: float
    stitch_type: StitchType = StitchType.NORMAL
    color_index: int = 0


@dataclass
class Region:
    contour:     np.ndarray               # OpenCV contour array
    color_index: int
    bbox:        Tuple[int,int,int,int]   # x, y, w, h
    is_background: bool = False           # True = skip fill, it's the canvas bg


@dataclass
class DigitizeResult:
    stitches:     List[StitchPoint]
    colors:       List[Tuple[int,int,int]]   # RGB tuples (exact from image)
    width_mm:     float
    height_mm:    float
    stitch_count: int
    region_count: int
    preview_data: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def apply_pull_compensation(points: List[Tuple[float,float]],
                             amount_mm: float = 0.2) -> List[Tuple[float,float]]:
    """Tiny inward nudge on every point to counteract fabric pull."""
    if len(points) < 2:
        return points
    pts = np.array(points, dtype=np.float32)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    result = []
    for x, y in points:
        dx, dy = cx - x, cy - y
        dist = math.hypot(dx, dy)
        if dist > 0:
            scale = min(amount_mm, dist * 0.5) / dist
            x += dx * scale
            y += dy * scale
        result.append((float(x), float(y)))
    return result


def _color_distance(c1: Tuple[int,int,int], c2: Tuple[int,int,int]) -> float:
    """Perceptual color distance in RGB space."""
    return math.sqrt(
        2.0 * (c1[0]-c2[0])**2 +
        4.0 * (c1[1]-c2[1])**2 +
        3.0 * (c1[2]-c2[2])**2
    )


def _dominant_angle(contour: np.ndarray) -> float:
    """
    Find the dominant fill angle for a region using PCA on its contour points.
    Returns angle in degrees (0-175, step 5).
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 5:
        return 45.0
    mean, eigenvectors = cv2.PCACompute(pts, mean=None)
    angle = math.degrees(math.atan2(eigenvectors[0, 1], eigenvectors[0, 0])) % 180
    angle = round(angle / 5) * 5
    return float(angle)


def _auto_density(area_px: float, px_per_mm: float) -> float:
    """
    Choose stitch density based on region area.
    Returns spacing in mm.
    """
    area_mm2 = area_px / (px_per_mm ** 2)
    if area_mm2 < 25:
        return 0.25
    elif area_mm2 < 100:
        return 0.30
    elif area_mm2 < 500:
        return 0.35
    elif area_mm2 < 2000:
        return 0.40
    else:
        return 0.45


def _is_background_region(contour: np.ndarray, img_h: int, img_w: int,
                            border_margin: float = 0.02) -> bool:
    """
    Detect if a contour is the image background.

    A region is background if it satisfies ALL of:
      1. Touches or nearly touches all 4 image borders (i.e. it wraps the whole image)
      2. Its filled area covers > 60% of the image area

    OR if its area alone is > 88% of the image (truly dominant single colour).

    This stricter dual-condition prevents inner design elements (black borders,
    thick outlines) from being misidentified as the background just because they
    happen to touch one edge.
    """
    area = cv2.contourArea(contour)
    image_area = img_h * img_w

    # Overwhelmingly dominant region → definitely background
    if area / image_area > 0.88:
        return True

    # Must cover a significant filled area AND touch all 4 sides
    if area / image_area < 0.55:
        return False

    margin_x = img_w * border_margin
    margin_y = img_h * border_margin
    pts = contour.reshape(-1, 2)

    touches_left   = (pts[:, 0] < margin_x).any()
    touches_right  = (pts[:, 0] > img_w - margin_x).any()
    touches_top    = (pts[:, 1] < margin_y).any()
    touches_bottom = (pts[:, 1] > img_h - margin_y).any()

    # Background wraps the whole canvas → must touch all 4 sides
    if touches_left and touches_right and touches_top and touches_bottom:
        return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Image Preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class ImagePreprocessor:
    """Resize, sharpen edges, and normalise an input image."""

    MAX_DIM = 1200

    def preprocess(self, img: np.ndarray,
                   transparent_bg_color: Tuple[int,int,int] = (255, 255, 255)
                   ) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Handle alpha channel: composite transparent pixels onto a solid bg colour
        # so they don't produce spurious intermediate colours after resize/filter
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr   = img[:, :, :3].astype(np.float32)
            bg    = np.array(transparent_bg_color[::-1], dtype=np.float32)  # RGB→BGR
            composited = bgr * alpha + bg * (1.0 - alpha)
            img = np.clip(composited, 0, 255).astype(np.uint8)

        h, w = img.shape[:2]
        if max(h, w) > self.MAX_DIM:
            scale = self.MAX_DIM / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)

        # Mild bilateral filter — smooths noise without blurring color boundaries
        img = cv2.bilateralFilter(img, d=5, sigmaColor=15, sigmaSpace=10)

        # Very gentle unsharp mask — keeps colour edges crisp without introducing
        # intermediate RGB values that break palette matching
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img  = cv2.addWeighted(img, 1.4, blur, -0.4, 0)
        img  = np.clip(img, 0, 255).astype(np.uint8)

        return img


# ─────────────────────────────────────────────────────────────────────────────
# Color Extractor
# ─────────────────────────────────────────────────────────────────────────────

class ColorExtractor:
    """
    Extract the actual dominant colors present in the image — no averaging.

    Strategy:
      1. Collect all unique pixel colors.
      2. Cluster them by perceptual distance so near-identical shades merge.
      3. Pick the most frequent representative from each cluster.
      4. Auto-detect how many colors are meaningfully distinct (up to max_colors).
      5. Rebuild a quantized image where every pixel maps to its nearest chosen color.
    """

    # Merge threshold: colours closer than this perceptual distance are merged.
    # 30 is wide enough to collapse anti-aliased edge fringe into the nearest
    # solid colour, preventing phantom cyan/magenta entries in the palette.
    MERGE_THRESHOLD = 30.0

    def __init__(self, max_colors: int = 16):
        self.max_colors = max_colors

    def quantize(self, img: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int,int]]]:
        return self.extract(img)

    def extract(self, img: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int,int,int]]]:
        h, w = img.shape[:2]
        pixels_bgr = img.reshape(-1, 3)

        unique_colors, counts = np.unique(pixels_bgr, axis=0, return_counts=True)

        order = np.argsort(-counts)
        unique_colors = unique_colors[order]
        counts = counts[order]

        unique_rgb = [(int(c[2]), int(c[1]), int(c[0])) for c in unique_colors]

        palette_rgb: List[Tuple[int,int,int]] = []
        for color, count in zip(unique_rgb, counts):
            too_close = any(
                _color_distance(color, kept) < self.MERGE_THRESHOLD
                for kept in palette_rgb
            )
            if not too_close:
                palette_rgb.append(color)
            if len(palette_rgb) >= self.max_colors:
                break

        if not palette_rgb:
            palette_rgb = [unique_rgb[0]] if unique_rgb else [(0, 0, 0)]

        palette_bgr = np.array(
            [(b, g, r) for r, g, b in palette_rgb], dtype=np.float32
        )

        pixels_f = pixels_bgr.astype(np.float32)
        weights = np.array([2.0, 4.0, 3.0], dtype=np.float32)
        diffs = pixels_f[:, None, :] - palette_bgr[None, :, :]
        dists = (diffs ** 2 * weights).sum(axis=2)
        labels = dists.argmin(axis=1)

        palette_bgr_u8 = np.array(
            [(b, g, r) for r, g, b in palette_rgb], dtype=np.uint8
        )
        quant = palette_bgr_u8[labels].reshape(h, w, 3)

        return quant, palette_rgb


# ─────────────────────────────────────────────────────────────────────────────
# Region Extractor
# ─────────────────────────────────────────────────────────────────────────────

class RegionExtractor:
    """Find filled contour regions for each quantized color."""

    MIN_AREA = 200  # Raised: ignore tiny fringe / anti-alias specks

    def extract(self, quant_img: np.ndarray,
                palette: List[Tuple[int,int,int]]) -> List[Region]:
        img_h, img_w = quant_img.shape[:2]
        regions: List[Region] = []

        for color_idx, rgb in enumerate(palette):
            r, g, b = rgb
            target_bgr = np.array([b, g, r], dtype=np.uint8)
            mask = cv2.inRange(quant_img, target_bgr, target_bgr)

            # OPEN removes isolated edge-fringe specks; CLOSE fills tiny holes
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
            mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < self.MIN_AREA:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                is_bg = _is_background_region(cnt, img_h, img_w)
                regions.append(Region(
                    contour=cnt,
                    color_index=color_idx,
                    bbox=(x, y, bw, bh),
                    is_background=is_bg,
                ))

        # Sort by area descending (large regions first)
        regions.sort(key=lambda r: cv2.contourArea(r.contour), reverse=True)
        return regions


# ─────────────────────────────────────────────────────────────────────────────
# Running Stitcher  (outline / border tracing)
# ─────────────────────────────────────────────────────────────────────────────

class RunningStitcher:
    """
    Traces the contour outline with evenly-spaced running stitches.
    Used for border/outline regions instead of fill stitching them.
    Produces a clean edge outline with no interior fill.
    Optionally runs multiple passes for thicker outlines.

    Start-point fix: always begins from the bottommost-leftmost contour point
    so the machine needle enters from a consistent, predictable location instead
    of whichever arbitrary point OpenCV returned first. This eliminates the
    long diagonal jump line that appeared when the first contour point was in
    the middle of the shape.
    """

    def __init__(self, stitch_len_mm: float = 2.5,
                 px_per_mm: float = 5.0,
                 passes: int = 2):
        self.stitch_len_px = stitch_len_mm * px_per_mm
        self.passes = passes

    @staticmethod
    def _best_start(pts: np.ndarray) -> int:
        """
        Return the index of the best starting point on the contour.
        Picks the bottommost point (max y), breaking ties by leftmost x.
        This gives a stable, predictable entry point at the bottom-left
        of each shape - matching how a digitizer would naturally enter.
        """
        order = np.lexsort((-pts[:, 1], pts[:, 0]))
        return int(order[0])

    def _trace_once(self, pts: np.ndarray) -> List[Tuple[float, float]]:
        """Trace around pts (already closed: last point == first point)."""
        points: List[Tuple[float, float]] = []
        accumulated = 0.0
        points.append((float(pts[0, 0]), float(pts[0, 1])))

        for i in range(1, len(pts)):
            p0 = pts[i - 1]
            p1 = pts[i]
            seg_len = np.linalg.norm(p1 - p0)
            if seg_len == 0:
                continue
            accumulated += seg_len

            while accumulated >= self.stitch_len_px:
                t = 1.0 - (accumulated - self.stitch_len_px) / seg_len
                t = max(0.0, min(1.0, t))
                points.append((
                    float(p0[0] + t * (p1[0] - p0[0])),
                    float(p0[1] + t * (p1[1] - p0[1])),
                ))
                accumulated -= self.stitch_len_px

        return points

    def generate(self, contour: np.ndarray) -> List[Tuple[float, float]]:
        raw = contour.reshape(-1, 2).astype(float)
        if len(raw) < 2:
            return []

        # Rotate contour so it starts at the best entry point
        start = self._best_start(raw)
        raw = np.roll(raw, -start, axis=0)

        # Close the contour
        pts = np.vstack([raw, raw[0:1]])

        points: List[Tuple[float, float]] = []
        for pass_idx in range(self.passes):
            if pass_idx == 0:
                points.extend(self._trace_once(pts))
            else:
                # Subsequent passes reverse direction for lock-stitch effect
                points.extend(self._trace_once(pts[::-1]))

        return points



# ─────────────────────────────────────────────────────────────────────────────
# Fill Stitcher
# ─────────────────────────────────────────────────────────────────────────────

class FillStitcher:
    """
    Generates parallel-line fill stitches inside a contour.
    """

    def __init__(self,
                 spacing_mm:    float = 0.35,
                 stitch_len_mm: float = 3.5,
                 angle_deg:     float = 45.0,
                 px_per_mm:     float = 5.0):
        self.spacing_px    = spacing_mm   * px_per_mm
        self.stitch_len_px = stitch_len_mm * px_per_mm
        self.angle_deg     = angle_deg
        self.px_per_mm     = px_per_mm

    def generate(self, contour: np.ndarray,
                 img_h: int, img_w: int) -> List[Tuple[float, float]]:
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

        angle_rad = math.radians(self.angle_deg)
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

        pts = contour.reshape(-1, 2).astype(float)
        rot_pts = np.column_stack([
            pts[:, 0] * cos_a + pts[:, 1] * sin_a,
           -pts[:, 0] * sin_a + pts[:, 1] * cos_a,
        ])
        v_min, v_max = rot_pts[:, 1].min(), rot_pts[:, 1].max()

        points: List[Tuple[float, float]] = []
        v = v_min
        row_idx = 0

        while v <= v_max:
            u_min_r = rot_pts[:, 0].min() - 10
            u_max_r = rot_pts[:, 0].max() + 10

            p0 = np.array([u_min_r * cos_a - v * sin_a,
                           u_min_r * sin_a + v * cos_a])
            p1 = np.array([u_max_r * cos_a - v * sin_a,
                           u_max_r * sin_a + v * cos_a])

            seg_pts = self._clip_line_to_mask(mask, p0, p1)

            if seg_pts:
                if row_idx % 2 == 1:
                    seg_pts = seg_pts[::-1]
                for i in range(len(seg_pts) - 1):
                    a, b = np.array(seg_pts[i]), np.array(seg_pts[i+1])
                    dist = np.linalg.norm(b - a)
                    n_stitches = max(int(dist / self.stitch_len_px), 1)
                    for j in range(n_stitches + 1):
                        t = j / n_stitches
                        pt = a + t * (b - a)
                        points.append((float(pt[0]), float(pt[1])))

            v += self.spacing_px
            row_idx += 1

        return points

    def _clip_line_to_mask(self, mask, p0, p1,
                            n_samples: int = 300) -> List[Tuple[float,float]]:
        h, w = mask.shape
        ts = np.linspace(0, 1, n_samples)
        xs = p0[0] + ts * (p1[0] - p0[0])
        ys = p0[1] + ts * (p1[1] - p0[1])

        inside_pts = []
        for x, y in zip(xs, ys):
            ix, iy = int(round(x)), int(round(y))
            if 0 <= ix < w and 0 <= iy < h and mask[iy, ix]:
                inside_pts.append((x, y))

        if not inside_pts:
            return []
        return [inside_pts[0], inside_pts[-1]]


# ─────────────────────────────────────────────────────────────────────────────
# Satin Stitcher
# ─────────────────────────────────────────────────────────────────────────────

class SatinStitcher:
    """Generates satin (zigzag) stitches across a narrow region."""

    def __init__(self, px_per_mm: float = 5.0, density_mm: float = 0.3):
        self.px_per_mm  = px_per_mm
        self.spacing_px = density_mm * px_per_mm

    def generate(self, contour: np.ndarray,
                 img_h: int, img_w: int) -> List[Tuple[float, float]]:
        pts = contour.reshape(-1, 2).astype(float)
        if len(pts) < 4:
            return []

        n    = len(pts)
        half = n // 2
        side_a = pts[:half]
        side_b = pts[half:][::-1]

        n_steps = max(int(cv2.arcLength(contour, True) / (2 * self.spacing_px)), 4)
        side_a  = self._resample(side_a, n_steps)
        side_b  = self._resample(side_b, n_steps)

        points: List[Tuple[float, float]] = []
        for i in range(n_steps):
            if i % 2 == 0:
                points.append((float(side_a[i, 0]), float(side_a[i, 1])))
                points.append((float(side_b[i, 0]), float(side_b[i, 1])))
            else:
                points.append((float(side_b[i, 0]), float(side_b[i, 1])))
                points.append((float(side_a[i, 0]), float(side_a[i, 1])))
        return points

    def _resample(self, pts: np.ndarray, n: int) -> np.ndarray:
        if len(pts) < 2:
            return np.tile(pts[0], (n, 1)) if len(pts) else np.zeros((n, 2))
        diffs = np.diff(pts, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        cum   = np.concatenate([[0], np.cumsum(dists)])
        total = cum[-1]
        if total == 0:
            return np.tile(pts[0], (n, 1))
        ts_new = np.linspace(0, total, n)
        xs = np.interp(ts_new, cum, pts[:, 0])
        ys = np.interp(ts_new, cum, pts[:, 1])
        return np.column_stack([xs, ys])


# ─────────────────────────────────────────────────────────────────────────────
# Underlay Stitcher
# ─────────────────────────────────────────────────────────────────────────────

class UnderlayStitcher:
    """Generates a simple edge-walk underlay along the contour boundary."""

    def __init__(self, px_per_mm: float = 5.0, stitch_len_mm: float = 3.0):
        self.stitch_len_px = stitch_len_mm * px_per_mm

    def generate_edge_walk(self, contour: np.ndarray) -> List[Tuple[float, float]]:
        pts = contour.reshape(-1, 2).astype(float)
        if len(pts) < 2:
            return []

        result: List[Tuple[float, float]] = []
        accumulated = 0.0
        result.append((float(pts[0, 0]), float(pts[0, 1])))

        for i in range(1, len(pts)):
            p0 = pts[i - 1]
            p1 = pts[i]
            seg_len = np.linalg.norm(p1 - p0)
            accumulated += seg_len
            if accumulated >= self.stitch_len_px:
                result.append((float(p1[0]), float(p1[1])))
                accumulated = 0.0

        return result


# ─────────────────────────────────────────────────────────────────────────────
# Region classifier helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_outline_color(rgb: Tuple[int,int,int]) -> bool:
    """
    Returns True if this color looks like an outline/border color that should
    be stitched as a running-stitch outline rather than a filled region.
    Only checks color darkness. Region geometry is checked separately by
    _region_is_thin() so we don't conflate color and shape decisions.
    """
    r, g, b = rgb
    brightness = (r + g + b) / 3.0
    if brightness < 60:      # dark / black -> outline
        return True
    return False


def _region_is_thin(contour: np.ndarray, px_per_mm: float,
                    max_width_mm: float = 8.0) -> bool:
    """
    Returns True if this region is a thin band/ring (outline) rather than
    a solid fill area.

    Uses area-to-perimeter compactness ratio instead of bounding-box min
    dimension. A solid filled circle has compactness ~1.0; a thin ring has
    compactness close to 0 because its area is tiny relative to its perimeter.

    Threshold 0.15 catches rings/bands up to ~15% fill factor — wide enough
    to catch thick outlines (like the yellow LEGO ring) without accidentally
    flagging chunky fill regions.

    Old bounding-box approach failed for wide rings: a yellow ring that spans
    the full width of the logo has a large min(bw,bh) so it was never flagged
    as thin, even though its actual fill area is a narrow band.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter < 1:
        return False
    # Isoperimetric compactness: 1.0 = solid circle, ~0 = thin ring
    compactness = (4 * math.pi * area) / (perimeter ** 2)
    return compactness < 0.15


# ─────────────────────────────────────────────────────────────────────────────
# Top-level Digitizer (algorithmic mode)
# ─────────────────────────────────────────────────────────────────────────────

class Digitizer:
    """
    Algorithmic digitizer — no ML.

    Key behaviors:
      - Skips background region (largest region touching the image border).
      - Dark/narrow regions (outlines, borders) → running stitch outline.
      - All other non-background regions → fill stitched.
      - Extracts exact colors from the image (no invented averaged colors).
      - Auto-detects number of distinct colors via perceptual distance.
      - Auto-computes fill angle per region (PCA on contour shape).
      - Auto-computes stitch density per region (based on area).
      - Emits TRIM + JUMP between every disconnected region.
    """

    def __init__(self,
                 target_width_mm:  float = 100.0,
                 target_height_mm: float = 0.0,
                 max_colors:       int   = 16,
                 target_stitches:  int   = 0,
                 max_jumps:        int   = 0,
                 outline_only:     bool  = False):
        self.target_width_mm  = target_width_mm
        self.target_height_mm = target_height_mm
        self.max_colors       = max_colors
        self.target_stitches  = target_stitches
        self.max_jumps        = max_jumps
        self.outline_only     = outline_only

    def digitize(self, img_array: np.ndarray) -> DigitizeResult:
        preprocessor = ImagePreprocessor()
        img = preprocessor.preprocess(img_array)
        h, w = img.shape[:2]

        if self.target_height_mm > 0:
            aspect = h / w
            implied_height = self.target_width_mm * aspect
            scale_factor = self.target_height_mm / implied_height
            new_w = int(w * scale_factor)
            new_h = int(h * scale_factor)
            if new_w > 10 and new_h > 10:
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]

        px_per_mm = w / self.target_width_mm
        width_mm  = float(w / px_per_mm)
        height_mm = float(h / px_per_mm)

        # ── Extract exact colors from image ───────────────────────────────
        extractor_color = ColorExtractor(max_colors=self.max_colors)
        quant_img, palette = extractor_color.extract(img)

        # ── Extract regions per color ──────────────────────────────────────
        extractor = RegionExtractor()
        regions   = extractor.extract(quant_img, palette)

        all_stitches: List[StitchPoint] = []
        underlay_gen = UnderlayStitcher(px_per_mm=px_per_mm)
        prev_color   = None

        for region in regions:
            # ── SKIP background region ────────────────────────────────────
            if region.is_background:
                continue

            color_idx = region.color_index
            rgb = palette[color_idx]

            # ── Color change between different thread colors ───────────────
            if color_idx != prev_color:
                if all_stitches:
                    last = all_stitches[-1]
                    all_stitches.append(StitchPoint(
                        x=last.x, y=last.y,
                        stitch_type=StitchType.TRIM,
                        color_index=color_idx))
                    all_stitches.append(StitchPoint(
                        x=last.x, y=last.y,
                        stitch_type=StitchType.COLOR_CHANGE,
                        color_index=color_idx))
                prev_color = color_idx

            # ── TRIM + JUMP to start of this region ────────────────────────
            contour_start = region.contour[0][0]
            region_start_x = float(contour_start[0])
            region_start_y = float(contour_start[1])

            if all_stitches:
                last = all_stitches[-1]
                travel_dist = math.hypot(
                    last.x - region_start_x,
                    last.y - region_start_y
                )
                if travel_dist > px_per_mm * 2.0:
                    all_stitches.append(StitchPoint(
                        x=last.x, y=last.y,
                        stitch_type=StitchType.TRIM,
                        color_index=color_idx))
                    all_stitches.append(StitchPoint(
                        x=region_start_x, y=region_start_y,
                        stitch_type=StitchType.JUMP,
                        color_index=color_idx))

            # ── Decide stitch type for this region ────────────────────────
            #
            # outline_only mode: ALL regions → running stitch outline only
            #   (no fill, no underlay — just the contour traced with thread color)
            #
            # Normal mode rules:
            #   • Dark (black/near-black) colors  → running stitch outline
            #   • Thin regions (narrow bands)      → running stitch outline
            #   • Everything else                  → fill stitch
            #
            area_px = float(cv2.contourArea(region.contour))
            x, y_coord, bw, bh = region.bbox
            aspect = max(bw, bh) / max(min(bw, bh), 1)

            if self.outline_only:
                # ── OUTLINE-ONLY MODE ─────────────────────────────────────
                # Trace every region contour with a running stitch.
                # Finer stitch length (1.5 mm) for smoother curves.
                # Single pass per region — clean contour, no fill clutter.
                outline_gen = RunningStitcher(
                    stitch_len_mm=1.5,
                    px_per_mm=px_per_mm,
                    passes=1,
                )
                raw_pts = outline_gen.generate(region.contour)

            else:
                use_outline = (
                    _is_outline_color(rgb) or
                    _region_is_thin(region.contour, px_per_mm, max_width_mm=6.0)
                )

                if use_outline:
                    # Running stitch — trace the outline, no fill
                    brightness = sum(rgb) / 3.0
                    passes = 2 if brightness < 80 else 1
                    outline_gen = RunningStitcher(
                        stitch_len_mm=2.0,
                        px_per_mm=px_per_mm,
                        passes=passes,
                    )
                    raw_pts = outline_gen.generate(region.contour)

                elif aspect > 3 and min(bw, bh) < 40:
                    # Narrow elongated region → satin stitch
                    density = _auto_density(area_px, px_per_mm)
                    gen = SatinStitcher(px_per_mm=px_per_mm, density_mm=density)
                    raw_pts = gen.generate(region.contour, h, w)

                else:
                    # Standard fill region → underlay + fill stitch
                    underlay_pts = underlay_gen.generate_edge_walk(region.contour)
                    for pt in underlay_pts:
                        all_stitches.append(StitchPoint(
                            x=pt[0], y=pt[1],
                            stitch_type=StitchType.NORMAL,
                            color_index=color_idx))

                    angle   = _dominant_angle(region.contour)
                    density = _auto_density(area_px, px_per_mm)
                    gen = FillStitcher(
                        spacing_mm=density,
                        stitch_len_mm=max(density * 8, 2.0),
                        angle_deg=angle,
                        px_per_mm=px_per_mm,
                    )
                    raw_pts = gen.generate(region.contour, h, w)

            raw_pts = apply_pull_compensation(raw_pts, 0.2)

            for pt in raw_pts:
                all_stitches.append(StitchPoint(
                    x=pt[0], y=pt[1],
                    stitch_type=StitchType.NORMAL,
                    color_index=color_idx))

        # ── END stitch ────────────────────────────────────────────────────
        if all_stitches:
            last = all_stitches[-1]
            all_stitches.append(StitchPoint(
                x=last.x, y=last.y,
                stitch_type=StitchType.END,
                color_index=0))

        # ── Target stitch count: thin out normal stitches if over budget ──
        if self.target_stitches > 0:
            normal_count = sum(1 for s in all_stitches
                               if s.stitch_type == StitchType.NORMAL)
            if normal_count > self.target_stitches:
                keep_ratio = self.target_stitches / normal_count
                kept, normal_seen = [], 0
                for s in all_stitches:
                    if s.stitch_type == StitchType.NORMAL:
                        normal_seen += 1
                        if (normal_seen / normal_count <= keep_ratio
                                or normal_seen == normal_count):
                            kept.append(s)
                    else:
                        kept.append(s)
                all_stitches = kept

        # ── Max jump stitches ──────────────────────────────────────────────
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

        preview = self._build_preview(all_stitches, palette, width_mm, height_mm)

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

    def _build_preview(self,
                        stitches:  List[StitchPoint],
                        palette:   List[Tuple[int,int,int]],
                        width_mm:  float,
                        height_mm: float,
                        canvas_px: int = 512) -> Optional[str]:
        """Render a preview PNG and return as base64 string."""
        if not stitches:
            return None

        xs = [s.x for s in stitches]
        ys = [s.y for s in stitches]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span_x = max(max_x - min_x, 1)
        span_y = max(max_y - min_y, 1)

        scale = canvas_px / max(span_x, span_y)
        img_w = int(span_x * scale) + 20
        img_h = int(span_y * scale) + 20
        canvas = np.ones((img_h, img_w, 3), dtype=np.uint8) * 245

        prev: Optional[StitchPoint] = None
        for sp in stitches:
            if prev is None or sp.stitch_type in (
                    StitchType.JUMP, StitchType.TRIM,
                    StitchType.COLOR_CHANGE, StitchType.END):
                prev = sp
                continue

            px0 = int((prev.x - min_x) * scale) + 10
            py0 = int((prev.y - min_y) * scale) + 10
            px1 = int((sp.x   - min_x) * scale) + 10
            py1 = int((sp.y   - min_y) * scale) + 10

            r, g, b = palette[sp.color_index % len(palette)]
            cv2.line(canvas, (px0, py0), (px1, py1),
                     (b, g, r), thickness=1, lineType=cv2.LINE_AA)
            prev = sp

        _, buf = cv2.imencode('.png', canvas)
        return base64.b64encode(buf).decode('utf-8')

# Backward-compat alias for ml_digitizer.py
ColorQuantizer = ColorExtractor
