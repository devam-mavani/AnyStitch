"""
Run this from inside embroidery-ml/ to find out exactly where epoch time goes:
   python ../profile_epoch.py

It times:
  1. Pure dataloading (no model) for 20 batches
  2. Model forward+backward only (no dataloader) for 20 batches
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import pickle
from torch.utils.data import DataLoader
from data.dataset import EmbroideryDataset
from models.stitch_net import StitchNet, StitchLoss

CACHE = "checkpoints/dataset_cache.pkl"

with open(CACHE, "rb") as f:
    cache = pickle.load(f)

if isinstance(cache, dict):
    print(f"Cache is a dict with keys: {list(cache.keys())}")
    for k, v in cache.items():
        print(f"  {k}: {type(v)} len={len(v) if hasattr(v, '__len__') else 'N/A'}")
    # try common key names
    for key in ["train", "train_records", "records", "train_set"]:
        if key in cache:
            train_records = cache[key]
            break
    else:
        # fall back to first list-like value
        train_records = next(v for v in cache.values() if hasattr(v, '__len__') and len(v) > 100)
elif isinstance(cache, (list, tuple)):
    print(f"Cache is a {type(cache)} of length {len(cache)}")
    train_records = cache[0]
else:
    print(f"Cache is type: {type(cache)}")
    train_records = cache
print(f"Loaded {len(train_records)} train records")

ds = EmbroideryDataset(train_records, augment=True)

for workers in [0]:
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=workers)
    it = iter(loader)
    # warmup
    next(it)
    t0 = time.time()
    for i in range(20):
        imgs, labels, region = next(it)
    dt = time.time() - t0
    print(f"workers={workers}: 20 batches in {dt:.2f}s -> {dt/20*1000:.1f} ms/batch "
          f"-> est. epoch time: {dt/20 * (len(train_records)//64):.1f}s")
    del loader, it

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = StitchNet(pretrained=True).to(device)
criterion = StitchLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=0)
it = iter(loader)
imgs, labels, region = next(it)
imgs, labels, region = imgs.to(device), labels.to(device), region.to(device)

# warmup
for _ in range(3):
    optimizer.zero_grad()
    reg_pred, cls_pred = model(imgs)
    loss, _ = criterion(reg_pred, labels, cls_pred, region)
    loss.backward()
    optimizer.step()

t0 = time.time()
for _ in range(20):
    optimizer.zero_grad()
    reg_pred, cls_pred = model(imgs)
    loss, _ = criterion(reg_pred, labels, cls_pred, region)
    loss.backward()
    optimizer.step()
torch.mps.synchronize() if device.type == "mps" else None
dt = time.time() - t0
print(f"Model-only (same batch, no dataloader): 20 steps in {dt:.2f}s -> {dt/20*1000:.1f} ms/step "
      f"-> est. epoch time: {dt/20 * (len(train_records)//64):.1f}s")
