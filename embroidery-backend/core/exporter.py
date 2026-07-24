"""
core/exporter.py
Converts a DigitizeResult into embroidery file bytes (DST, PES, JEF, etc.)
using pyembroidery.
"""

import pyembroidery
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.digitizer import DigitizeResult

# Map of supported format names → pyembroidery write format strings
SUPPORTED_FORMATS = {
    'dst': 'dst',
    'pes': 'pes',
    'jef': 'jef',
    'exp': 'exp',
    'vp3': 'vp3',
    'hus': 'hus',
}


def export_to_bytes(result, fmt: str = 'dst') -> bytes:
    """
    Convert a DigitizeResult to embroidery file bytes.

    Args:
        result:  DigitizeResult from Digitizer.digitize() or MLDigitizer.digitize()
        fmt:     Output format — 'dst', 'pes', 'jef', etc. (default: 'dst')

    Returns:
        Raw bytes of the embroidery file.
    """
    fmt = fmt.lower().lstrip('.')
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{fmt}'. "
            f"Choose from: {', '.join(SUPPORTED_FORMATS)}"
        )

    from core.digitizer import StitchType

    pattern = pyembroidery.EmbPattern()

    # Add thread colors from palette
    for r, g, b in result.colors:
        thread = pyembroidery.EmbThread()
        thread.color = (r << 16) | (g << 8) | b
        pattern.add_thread(thread)

    # DST unit = 0.1 mm; our coords are in pixels where px_per_mm = w / width_mm
    # We stored raw pixel coords — convert to DST units (0.1 mm each)
    # px_per_mm = image_width_px / width_mm, but we only have width_mm and stitch px coords.
    # During digitizing, px_per_mm = w / target_width_mm. We reconstruct the scale
    # by noting width_mm is stored on the result.
    #
    # Safe approach: treat stitch coords as already in 0.1mm units by scaling.
    # Actual pixel span can be inferred from the stitch extents.

    xs = [s.x for s in result.stitches]
    ys = [s.y for s in result.stitches]
    if not xs:
        raise ValueError("No stitches to export.")

    span_x_px = max(xs) - min(xs)
    span_y_px = max(ys) - min(ys)

    # Scale so the design fits result.width_mm × result.height_mm
    # DST units = 0.1 mm  →  mm_to_unit = 10
    MM_TO_UNIT = 10.0
    scale_x = (result.width_mm  * MM_TO_UNIT) / max(span_x_px, 1)
    scale_y = (result.height_mm * MM_TO_UNIT) / max(span_y_px, 1)
    scale   = min(scale_x, scale_y)   # uniform scale

    min_x = min(xs)
    min_y = min(ys)

    for sp in result.stitches:
        dx = int(round((sp.x - min_x) * scale))
        dy = int(round((sp.y - min_y) * scale))

        if sp.stitch_type == StitchType.NORMAL:
            pattern.add_stitch_absolute(pyembroidery.STITCH, dx, dy)

        elif sp.stitch_type == StitchType.JUMP:
            pattern.add_stitch_absolute(pyembroidery.JUMP, dx, dy)

        elif sp.stitch_type == StitchType.TRIM:
            pattern.add_stitch_absolute(pyembroidery.TRIM, dx, dy)

        elif sp.stitch_type == StitchType.COLOR_CHANGE:
            pattern.add_stitch_absolute(pyembroidery.COLOR_CHANGE, dx, dy)

        elif sp.stitch_type == StitchType.END:
            pattern.add_stitch_absolute(pyembroidery.END, dx, dy)

    pattern.end()

    # Write to a temp file then read back as bytes
    # (pyembroidery requires a file path, not a file-like object)
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=f'.{fmt}', delete=False) as tmp:
        tmp_path = tmp.name
    try:
        pyembroidery.write(pattern, tmp_path)
        with open(tmp_path, 'rb') as f:
            return f.read()
    finally:
        os.unlink(tmp_path)
