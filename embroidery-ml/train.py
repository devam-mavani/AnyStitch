"""
train.py — Run this to train StitchNet on your .dst files

Usage:
    python train.py --dst_folder /path/to/your/dst/files

Options:
    --dst_folder     Path to folder containing your .dst files (required)
    --epochs         Max training epochs (default: 100)
    --batch_size     Batch size (default: 64)
    --lr             Learning rate (default: 0.0005)
    --aug_variants   Coordinate-level augmentation variants per file (default: 5)
    --rebuild        Force re-parse DST files even if cache exists
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data.dataset import DatasetBuilder
from training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(
        description='Train StitchNet on your embroidery DST files'
    )
    parser.add_argument('--dst_folder',   type=str,   required=True,
                        help='Folder containing your .dst files')
    parser.add_argument('--epochs',       type=int,   default=100)
    parser.add_argument('--batch_size',   type=int,   default=64)
    parser.add_argument('--lr',           type=float, default=5e-4)
    parser.add_argument('--aug_variants', type=int,   default=5,
                        help='Coordinate-level augmentation variants per DST file. '
                             'Set to 0 to disable. (default: 5 → ~5x more records)')
    parser.add_argument('--rebuild',      action='store_true',
                        help='Force re-parse DST files (ignore cache)')
    parser.add_argument('--workers',      type=int,   default=4,
                        help='DataLoader worker processes for parallel augmentation '
                             '(default: 4; set to 0 to disable multiprocessing)')
    args = parser.parse_args()

    dst_folder = Path(args.dst_folder)
    if not dst_folder.exists():
        print(f"❌ Folder not found: {dst_folder}")
        sys.exit(1)

    print("=" * 55)
    print("  StitchNet Training")
    print("=" * 55)
    print(f"  DST folder    : {dst_folder}")
    print(f"  Epochs        : {args.epochs}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Learning rate : {args.lr}")
    print(f"  Aug variants  : {args.aug_variants} per file")
    print()

    # ── Step 1: Parse DST files → dataset ─────────────────────────────────
    cache_path = Path("checkpoints/dataset_cache.pkl")
    builder = DatasetBuilder(
        dst_folder=str(dst_folder),
        cache_path=str(cache_path)
    )
    # DatasetBuilder.build() now returns 4 values — train_ds, val_ds, stats, sampler
    train_ds, val_ds, stats, sampler = builder.build(
        force_rebuild=args.rebuild,
        aug_variants=args.aug_variants,
    )

    print(f"\nDataset summary:")
    print(f"  Files parsed  : {stats['parsed_files']}/{stats['total_files']}")
    print(f"  Train records : {stats['train_records']}")
    print(f"  Val records   : {stats['val_records']}")
    print(f"  Aug variants  : {stats.get('aug_variants', 0)} per file")

    if stats['train_records'] < 10:
        print("\n⚠️  Very few training records extracted.")
        print("   Check your DST files are valid and non-empty.")
        print("   Continuing anyway…")

    # Save dataset stats
    Path("checkpoints").mkdir(exist_ok=True)
    with open("checkpoints/dataset_stats.json", "w") as f:
        safe_stats = {k: v for k, v in stats.items() if k != 'file_stats'}
        safe_stats['files'] = stats.get('file_stats', [])
        json.dump(safe_stats, f, indent=2)

    # ── Step 2: Train ──────────────────────────────────────────────────────
    trainer = Trainer(
        checkpoint_dir="checkpoints",
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_epochs=args.epochs,
        patience=20,
        num_workers=args.workers,
    )

    # Pass sampler so DataLoader uses class-balanced batches
    history = trainer.train(train_ds, val_ds, sampler=sampler)

    # ── Step 3: Summary ────────────────────────────────────────────────────
    best_epoch   = history['val_loss'].index(min(history['val_loss'])) + 1
    best_val     = min(history['val_loss'])
    best_angle   = min(history['val_angle_mae']) * 180
    best_cls_acc = max(history['val_cls_accuracy']) * 100

    print("\n" + "=" * 55)
    print("  Training Complete!")
    print("=" * 55)
    print(f"  Best epoch       : {best_epoch}")
    print(f"  Best val loss    : {best_val:.4f}")
    print(f"  Best angle MAE   : {best_angle:.1f}°")
    print(f"  Best cls_acc     : {best_cls_acc:.1f}%")
    print(f"  Model saved to   : checkpoints/best_model.pt")
    print(f"  Loss curves      : checkpoints/loss_curves.png")
    print()
    print("  Next steps:")
    print("  1. Check checkpoints/loss_curves.png — 4th panel shows cls accuracy")
    print("  2. Run inference test:")
    print("     python test_inference.py --image your_image.jpg")
    print("  3. Swap the backend to use the ML model:")
    print("     See README_ML.md for integration instructions")


if __name__ == '__main__':
    main()
