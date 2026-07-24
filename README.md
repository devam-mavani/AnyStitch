# StitchForge — Image to Embroidery Converter

Convert any image into an embroidery file (DST, PES, etc.) using algorithmic digitization with an optional ML-powered pipeline for style-consistent stitch prediction.

## Project Structure

```
Embroiderer/
├── stitchforge-ui.html          # Frontend — drag-and-drop image converter UI
├── file_renamer.py              # Utility — batch rename DST files sequentially
├── embroidery-backend/          # FastAPI backend
│   ├── requirements.txt
│   ├── api/
│   │   └── app.py               # Server entry point (POST /convert, GET /health)
│   └── core/
│       ├── digitizer.py         # Algorithmic stitch digitizer
│       ├── emb_exporter.py      # Embroidery file format exporter
│       └── exporter.py          # Generic file export utilities
└── embroidery-ml/               # ML training & inference (StitchNet)
    ├── README_ML.md             # Detailed ML guide
    ├── train.py                 # Training entry point
    ├── test_inference.py        # Test trained model on an image
    ├── profile_epoch.py         # Training profiling
    ├── data/
    │   ├── dst_parser.py        # DST → image + stitch labels
    │   └── dataset.py           # PyTorch Dataset + builder
    ├── models/
    │   └── stitch_net.py        # MobileNetV2 CNN with regression/classification heads
    ├── training/
    │   └── trainer.py           # Training loop, checkpointing, early stopping
    ├── inference/
    │   └── ml_digitizer.py      # Drop-in ML replacement for algorithmic Digitizer
    └── checkpoints/             # Saved models + loss curves
```

## Quick Start

### Backend

```bash
cd embroidery-backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

Open `stitchforge-ui.html` in a browser and point it at `http://localhost:8000`.

### ML Training (optional)

Train StitchNet on your own `.dst` files for better stitch predictions:

```bash
cd embroidery-ml
source ../embroidery-backend/venv/bin/activate
python train.py --dst_folder /path/to/your/dst/files
```

See [embroidery-ml/README_ML.md](embroidery-ml/README_ML.md) for the full ML guide.

### Utility

```bash
# Batch rename DST files in numbered sequence
python file_renamer.py
```

## How It Works

1. **Upload an image** via the StitchForge UI
2. The backend preprocesses the image and extracts regions
3. Each region is digitized into stitches using either:
   - **Algorithmic** path — rule-based stitch generation
   - **ML-powered** path — MobileNetV2 predicts stitch angle, density, length, color, and region type (auto-enabled when `checkpoints/best_model.pt` exists)
4. Stitches are exported as a DST or PES file and returned for download

## Requirements

- Python 3.10+
- PyTorch with MPS support (for ML on Apple Silicon) or CUDA
- See `embroidery-backend/requirements.txt` for full dependency list
