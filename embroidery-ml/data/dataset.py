"""
Dataset Builder
Scans a folder of .dst files, parses them, builds a PyTorch Dataset.

Changes vs original:
  - Stronger augmentation: contrast jitter, channel shuffle, Gaussian noise,
    random erasing — bridges the domain gap between DST renders and real logos.

Augmentation update:
  - DSTAugmenter integrated: 5 coordinate-level variants per file (~5x records)
  - WeightedRandomSampler added: fixes fill/satin/running class imbalance
  - Elastic deformation added to _augment(): simulates fabric stretch
  - Background texture mixing added to _augment(): closes render-vs-real gap
  - Classification accuracy metric exported for trainer to log
"""

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from pathlib import Path
from typing import List, Tuple, Optional
import pickle
import json
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.dst_parser import DSTParser, DSTAugmenter, StitchRecord, PATCH_SIZE


class EmbroideryDataset(Dataset):
    """
    PyTorch dataset of (image_patch, labels, region_type) triples.

    Labels tensor — 3 values (color removed; predicted by ColorExtractor):
      [0] stitch_angle    (0–1, representing 0–180°)
      [1] stitch_density  (0–1, representing 0.2–2.0 mm)
      [2] stitch_length   (0–1, representing 0.5–12.0 mm)
    """

    def __init__(self, records: List[StitchRecord], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        patch = r.patch.copy().astype(np.float32)

        if self.augment:
            patch = self._augment(patch)

        # Normalize with ImageNet mean/std — required for EfficientNet-B2
        # pretrained weights. Patches are already in [0,1] float32.
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        patch = (patch - mean) / std

        img_tensor = torch.from_numpy(patch.transpose(2, 0, 1))   # (3, 128, 128)

        labels = torch.tensor([
            r.stitch_angle,
            r.stitch_density,
            r.stitch_length,
        ], dtype=torch.float32)

        region_type = torch.tensor(r.region_type, dtype=torch.long)

        return img_tensor, labels, region_type

    def get_class_weights(self) -> List[float]:
        """
        Returns per-sample weights for WeightedRandomSampler.
        Inversely proportional to class frequency — balances fill/satin/running.
        """
        type_counts = [0, 0, 0]
        for r in self.records:
            type_counts[r.region_type] += 1

        # Avoid division by zero for missing classes
        type_counts = [max(c, 1) for c in type_counts]
        total = sum(type_counts)
        print(f"  Region distribution — fill: {type_counts[0]} "
              f"({100*type_counts[0]//total}%), "
              f"satin: {type_counts[1]} ({100*type_counts[1]//total}%), "
              f"running: {type_counts[2]} ({100*type_counts[2]//total}%)")

        weights = [1.0 / type_counts[r.region_type] for r in self.records]
        return weights

    def _augment(self, patch: np.ndarray) -> np.ndarray:
        """
        Patch-level augmentation to bridge domain gap between
        DST renders (thin colored lines) and real input images (filled regions).
        """
        import cv2, random

        # ── Geometric ────────────────────────────────────────────────────
        if random.random() > 0.5:
            patch = patch[:, ::-1, :].copy()
        if random.random() > 0.5:
            patch = patch[::-1, :, :].copy()
        k = random.randint(0, 3)
        if k > 0:
            patch = np.rot90(patch, k).copy()

        # ── Contrast + brightness jitter ─────────────────────────────────
        alpha = random.uniform(0.7, 1.3)
        beta  = random.uniform(-0.1, 0.1)
        patch = np.clip(patch * alpha + beta, 0, 1).astype(np.float32)

        # ── Channel shuffle ───────────────────────────────────────────────
        if random.random() > 0.6:
            idx = list(range(3))
            random.shuffle(idx)
            patch = patch[:, :, idx].copy()

        # ── Gaussian noise ────────────────────────────────────────────────
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.025, patch.shape).astype(np.float32)
            patch = np.clip(patch + noise, 0, 1)

        # ── Random erasing ────────────────────────────────────────────────
        if random.random() > 0.65:
            x1 = random.randint(0, 48)
            y1 = random.randint(0, 48)
            x2 = min(x1 + random.randint(4, 16), PATCH_SIZE)
            y2 = min(y1 + random.randint(4, 16), PATCH_SIZE)
            fill = random.uniform(0.85, 1.0)
            patch[y1:y2, x1:x2] = fill

        # ── Elastic deformation (simulates fabric stretch) ────────────────
        # DISABLED: cv2.remap + 2x GaussianBlur per sample was the dominant
        # CPU cost in this pipeline (measured ~500-600s/epoch on M4 with this
        # enabled, vs much faster with it off). Re-enable only if you have a
        # GPU-bound workload elsewhere or accept the runtime cost on CPU.
        if False and random.random() > 0.7:
            alpha_e, sigma_e = 8.0, 3.0
            dx = cv2.GaussianBlur(
                np.random.randn(PATCH_SIZE, PATCH_SIZE).astype(np.float32) * alpha_e,
                (0, 0), sigma_e)
            dy = cv2.GaussianBlur(
                np.random.randn(PATCH_SIZE, PATCH_SIZE).astype(np.float32) * alpha_e,
                (0, 0), sigma_e)
            x_grid, y_grid = np.meshgrid(
                np.arange(PATCH_SIZE), np.arange(PATCH_SIZE))
            map_x = (x_grid + dx).astype(np.float32)
            map_y = (y_grid + dy).astype(np.float32)
            patch = cv2.remap(patch, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

        # ── Background texture mixing ─────────────────────────────────────
        # Replaces near-white background pixels with a varied tone so the model
        # doesn't overfit to the clean white DST render background.
        if random.random() > 0.6:
            bg_color = random.uniform(0.78, 1.0)
            bg_noise = np.random.normal(bg_color, 0.02, patch.shape).astype(np.float32)
            mask = patch.mean(axis=2) > 0.90   # near-white = background pixel
            patch[mask] = np.clip(bg_noise[mask], 0, 1)

        return patch.copy()


class DatasetBuilder:

    def __init__(self, dst_folder: str, cache_path: Optional[str] = None):
        self.dst_folder = Path(dst_folder)
        self.cache_path = Path(cache_path) if cache_path else None
        self.parser     = DSTParser()
        self.augmenter  = DSTAugmenter()

    def build(self, force_rebuild: bool = False,
              aug_variants: int = 5
              ) -> Tuple[EmbroideryDataset, EmbroideryDataset, dict,
                         WeightedRandomSampler]:
        """
        Returns (train_ds, val_ds, stats, sampler).
        Pass sampler to DataLoader instead of shuffle=True to fix class imbalance.

        aug_variants: number of coordinate-level augmentation variants per file.
                      5 gives ~5x expansion. Set to 0 to disable.
        """
        if self.cache_path and self.cache_path.exists() and not force_rebuild:
            print(f"Loading cached dataset from {self.cache_path}")
            return self._load_cache()

        dst_files = (list(self.dst_folder.glob("**/*.dst")) +
                     list(self.dst_folder.glob("**/*.DST")) +
                     list(self.dst_folder.glob("**/*.emb")) +
                     list(self.dst_folder.glob("**/*.EMB")))

        if not dst_files:
            raise FileNotFoundError(
                f"No .dst or .emb files found in {self.dst_folder}\n"
                f"Make sure your embroidery files are in that folder."
            )

        print(f"Found {len(dst_files)} embroidery files (.dst + .emb). Parsing…")

        all_records: List[StitchRecord] = []
        failed = 0
        file_stats = []

        for path in tqdm(dst_files, desc="Parsing embroidery files"):
            parsed = self.parser.parse(str(path))
            if parsed is None:
                failed += 1
                continue

            # Original records
            all_records.extend(parsed.records)

            # Coordinate-level augmentation variants
            if aug_variants > 0:
                variants = self.augmenter.augment(parsed, n_variants=aug_variants)
                for v in variants:
                    all_records.extend(v.records)

            file_stats.append({
                "file":     path.name,
                "stitches": parsed.stitch_count,
                "width_mm": round(parsed.width_mm, 1),
                "height_mm":round(parsed.height_mm, 1),
                "records":  len(parsed.records),
            })

        if not all_records:
            raise ValueError(
                "No training records could be extracted from your DST files. "
                "Check that your files are valid embroidery designs."
            )

        print(f"\n✓ Parsed {len(dst_files) - failed}/{len(dst_files)} files (.dst + .emb)")
        print(f"✓ Extracted {len(all_records)} training records "
              f"(including {aug_variants} augmentation variants per file)")

        np.random.seed(42)
        idx   = np.random.permutation(len(all_records))
        split = int(len(idx) * 0.85)
        train_records = [all_records[i] for i in idx[:split]]
        val_records   = [all_records[i] for i in idx[split:]]

        train_ds = EmbroideryDataset(train_records, augment=True)
        val_ds   = EmbroideryDataset(val_records,   augment=False)

        # ── WeightedRandomSampler — fixes class imbalance ─────────────────
        print("\nClass distribution in training set:")
        sample_weights = train_ds.get_class_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        stats = {
            "total_files":   len(dst_files),
            "parsed_files":  len(dst_files) - failed,
            "failed_files":  failed,
            "total_records": len(all_records),
            "train_records": len(train_records),
            "val_records":   len(val_records),
            "aug_variants":  aug_variants,
            "file_stats":    file_stats,
        }

        if self.cache_path:
            self._save_cache(train_ds, val_ds, stats, sample_weights)
            print(f"✓ Cached to {self.cache_path}")

        return train_ds, val_ds, stats, sampler

    def _save_cache(self, train_ds, val_ds, stats, sample_weights):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, 'wb') as f:
            pickle.dump({
                'train_records':  train_ds.records,
                'val_records':    val_ds.records,
                'stats':          stats,
                'sample_weights': sample_weights,
            }, f)

    def _load_cache(self):
        with open(self.cache_path, 'rb') as f:
            data = pickle.load(f)
        train_ds = EmbroideryDataset(data['train_records'], augment=True)
        val_ds   = EmbroideryDataset(data['val_records'],   augment=False)
        stats    = data['stats']

        sample_weights = data.get('sample_weights')
        if sample_weights is None:
            # Recompute if cache was built without weights (old format)
            sample_weights = train_ds.get_class_weights()

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        print(f"  Train: {len(train_ds)} records")
        print(f"  Val:   {len(val_ds)} records")
        return train_ds, val_ds, stats, sampler
