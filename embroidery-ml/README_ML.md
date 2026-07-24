# StitchNet — ML Training Guide

Train a neural network on your own `.dst` files to produce more accurate,
style-consistent embroidery digitization.

---

## How It Works

```
Your .dst files
      ↓
  Parse stitches + render to image (pyembroidery)
      ↓
  Extract per-region patches + labels
  (angle, density, stitch length, color, region type)
      ↓
  Train MobileNetV2-based CNN on Mac M4 (MPS accelerated)
      ↓
  best_model.pt — drop-in replacement for algorithmic digitizer
```

---

## Project Structure

```
embroidery-ml/
├── train.py               ← Run this to train
├── test_inference.py      ← Test trained model on an image
├── data/
│   ├── dst_parser.py      ← DST → image + stitch labels
│   └── dataset.py         ← PyTorch Dataset + builder
├── models/
│   └── stitch_net.py      ← MobileNetV2 + regression/classification heads
├── training/
│   └── trainer.py         ← Training loop, checkpointing, early stopping
├── inference/
│   └── ml_digitizer.py    ← Drop-in replacement for backend Digitizer
└── checkpoints/           ← Saved models + loss curves (created on first run)
```

---

## Setup

```bash
cd embroidery-ml

# Same venv as the backend — all packages already installed
source ../embroidery-backend/venv/bin/activate

# Install additional ML packages
pip install torch torchvision tqdm matplotlib scikit-learn
```

---

## Training

```bash
# Point it at your folder of .dst files
python train.py --dst_folder /path/to/your/dst/files

# With custom settings
python train.py \
  --dst_folder /path/to/dst/files \
  --epochs 80 \
  --batch_size 16 \
  --lr 0.001
```

**What happens:**
1. All `.dst` files are parsed and rendered to images (~1–3 min for 200 files)
2. Per-region patches + labels are extracted and cached to disk
3. MobileNetV2 trains for up to 60 epochs with early stopping
4. Best model saved to `checkpoints/best_model.pt`
5. Loss curves saved to `checkpoints/loss_curves.png`

**Expected training time on Mac M4:**
- 50 DST files  → ~5–10 min
- 200 DST files → ~20–40 min

---

## Verify Training

```bash
# Check loss curves opened in Preview
open checkpoints/loss_curves.png
```

Good signs:
- Train and val loss both decrease
- Angle MAE drops below 15° (ideally under 8°)
- Val loss doesn't diverge from train loss (no overfitting)

---

## Test on an Image

```bash
python test_inference.py --image /path/to/image.jpg
# Outputs output.dst in current directory
```

---

## Integrate with Your Backend

In `embroidery-backend/api/app.py`, swap the digitizer:

```python
# OLD (algorithmic)
from core.digitizer import Digitizer
digitizer = Digitizer(...)
result = digitizer.digitize(img_arr)

# NEW (ML-powered) — just change these two lines
import sys; sys.path.insert(0, '../embroidery-ml')
from inference.ml_digitizer import MLDigitizer
digitizer = MLDigitizer('path/to/checkpoints/best_model.pt')
result = digitizer.digitize(img_arr)
```

The `result` object is identical — no other changes needed.

---

## Label Definitions (What the Model Learns)

| Label | Range | Meaning |
|---|---|---|
| `stitch_angle` | 0–180° | Dominant fill stitch angle |
| `stitch_density` | 0.2–2.0 mm | Row spacing between fill lines |
| `stitch_length` | 0.5–12.0 mm | Average stitch jump length |
| `color_r/g/b` | 0–1 | Thread color |
| `region_type` | fill/satin/running | Stitch technique |

---

## Tips for Better Results

| Situation | What to do |
|---|---|
| Less than 50 DST files | Use `--lr 0.0005` (lower LR to avoid overfitting) |
| Loss not decreasing | Try `--batch_size 16` |
| Overfitting (val >> train) | Reduce `--epochs 30` |
| Want to retrain from scratch | Add `--rebuild` flag |
| Add more DST files later | Add `--rebuild` to re-parse |
