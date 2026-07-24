"""
test_inference.py — Test the trained model on an image

Usage:
    python test_inference.py --image logo_1.png
    python test_inference.py --image logo_1.png --output result.dst --width_mm 120

Produces output identical to the website /convert endpoint.
"""

import argparse
import sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'embroidery-backend'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',       required=True,         help='Input image path')
    parser.add_argument('--checkpoint',  default='checkpoints/best_model.pt')
    parser.add_argument('--output',      default='output.dst',  help='Output file (dst/pes/emb etc)')
    parser.add_argument('--format',      default='dst',         help='Export format: dst, pes, jef, emb')
    # Match website Form defaults exactly
    parser.add_argument('--width_mm',    type=float, default=100.0)
    parser.add_argument('--height_mm',   type=float, default=0.0,   help='0 = auto from aspect ratio')
    parser.add_argument('--colors',      type=int,   default=8)
    parser.add_argument('--stitches',    type=int,   default=0,     help='0 = no limit')
    parser.add_argument('--max_jumps',   type=int,   default=0,     help='0 = no limit')
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"❌ Image not found: {img_path}")
        sys.exit(1)

    # ── Bug 1 fix: load with cv2 exactly like the website (BGR, IMREAD_UNCHANGED)
    # PIL .convert('RGBA') gave RGB channel order — red/blue were swapped,
    # so colors, region boundaries, and background detection were all wrong.
    print(f"Loading image {img_path}…")
    raw = img_path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"❌ Could not decode image. Make sure it is PNG, JPG, or WebP.")
        sys.exit(1)

    # ── Bug 2 fix: load model with the same params the website passes
    # test_inference.py was missing target_height_mm, target_stitches, max_jumps —
    # those defaulted to different values inside MLDigitizer than the website used.
    print(f"Loading model from {args.checkpoint}…")
    from inference.ml_digitizer import MLDigitizer
    digitizer = MLDigitizer(
        checkpoint_path  = args.checkpoint,
        target_width_mm  = args.width_mm,
        target_height_mm = args.height_mm,   # was missing — defaulted to 0 inside class
        target_stitches  = args.stitches,     # was missing
        max_jumps        = args.max_jumps,    # was missing
        max_colors       = args.colors,
    )

    print("Digitizing…")
    result = digitizer.digitize(img)

    print(f"\n✓ Digitizing complete:")
    print(f"  Stitches     : {result.stitch_count:,}")
    print(f"  Regions      : {result.region_count}")
    print(f"  Colors       : {len(result.colors)}")
    print(f"  Size         : {result.width_mm:.1f} × {result.height_mm:.1f} mm")

    # ── Export
    fmt = args.format.lower().lstrip('.')

    # Auto-set output extension to match format if user left it as default
    output_path = Path(args.output)
    if output_path.suffix.lstrip('.').lower() != fmt:
        output_path = output_path.with_suffix(f'.{fmt}')

    if fmt == 'emb':
        # Object-level .emb — needs digitize_with_objects for region data
        print("Re-digitizing for object-level .emb export…")
        result, region_objects = digitizer.digitize_with_objects(img)
        from core.emb_exporter import export_to_emb_bytes
        data = export_to_emb_bytes(result, region_objects)
    else:
        from core.exporter import export_to_bytes
        data = export_to_bytes(result, fmt)

    output_path.write_bytes(data)
    print(f"\n✅ Saved {fmt.upper()} → {output_path} ({len(data):,} bytes)")


if __name__ == '__main__':
    main()
