"""Parameterized Attempt-3 training for the extension experiments.

Usage: python train_attempt3_v2.py <dark_weight> <use_cc:0|1> <out_suffix>
  - dark_weight: oversampling weight for dark-skin rows (medium = dark/6, light/ham = 1)
  - use_cc: 1 = train on Shades-of-Gray color-corrected images (HAM_cc + PAD_cc)
  - out_suffix: checkpoint saved as best_model_<out_suffix>.pth

Everything else identical to Attempt 3 (fresh EfficientNet-B3, lr=1e-4, 10 epochs,
best-on-val, tone oversampling). Lets us test CC-stacking and oversampling strength.
"""
import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from skinfair import (get_device, build_model, load_ham, load_pad,
                      SkinLesionDataset, train_transform, eval_transform)

dark_weight = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
use_cc = bool(int(sys.argv[2])) if len(sys.argv) > 2 else False
suffix = sys.argv[3] if len(sys.argv) > 3 else 'v2'
CKPT = f'best_model_{suffix}.pth'

BATCH_SIZE, NUM_EPOCHS, LR = 32, int(os.environ.get('EPOCHS', 10)), 0.0001
device = get_device()
print(f"Device: {device} | dark_weight={dark_weight} | use_cc={use_cc} | ckpt={CKPT}")

# ----- HAM -----
ham, ham_raw_paths = load_ham()
if use_cc:
    ham_dir = os.path.join('data', 'ham10000_cc')
    ham_paths = {os.path.splitext(f)[0]: os.path.join(ham_dir, f)
                 for f in os.listdir(ham_dir) if f.endswith('.jpg')}
else:
    ham_paths = ham_raw_paths
ham_train = ham[ham['split'] == 'train'][['image_id', 'binary_label']].copy()
ham_train['tone_group'] = 'ham'
ham_val = ham[ham['split'] == 'val'][['image_id', 'binary_label']].copy()

# ----- PAD -----
pad, _ = load_pad()
pad_dir = os.path.join('data', 'pad_ufes', 'images_cc' if use_cc else 'images_300')
pad_paths = {os.path.splitext(f)[0]: os.path.join(pad_dir, f)
             for f in os.listdir(pad_dir) if f.endswith('.jpg')}
pad_train = pad[['image_id', 'binary_label', 'tone_group']].copy()

combined_train = pd.concat([ham_train, pad_train], ignore_index=True)
combined_paths = {**ham_paths, **pad_paths}
print("Combined train rows:", len(combined_train))

TW = {'dark': dark_weight, 'medium': dark_weight / 6.0, 'light': 1.0, 'ham': 1.0}
weights = combined_train['tone_group'].map(lambda t: TW.get(t, 1.0)).values.astype('float64')
sampler = WeightedRandomSampler(weights=weights, num_samples=len(combined_train), replacement=True)

train_ds = SkinLesionDataset(combined_train, combined_paths, train_transform)
val_ds = SkinLesionDataset(ham_val, ham_paths, eval_transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = build_model(device)
nb = (combined_train['binary_label'] == 'benign').sum()
nm = (combined_train['binary_label'] == 'malignant').sum()
pos_weight = torch.tensor([float(nb / nm)], dtype=torch.float32).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=LR)


def run_epoch(train):
    model.train() if train else model.eval()
    loader = train_loader if train else val_loader
    total = 0.0
    torch.set_grad_enabled(train)
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.float().to(device)
        if train:
            optimizer.zero_grad()
        loss = criterion(model(images).squeeze(1), labels)
        if train:
            loss.backward(); optimizer.step()
        total += loss.item()
    return total / len(loader)


best = float('inf')
for e in range(NUM_EPOCHS):
    tr, va = run_epoch(True), run_epoch(False)
    print(f"Epoch {e+1}/{NUM_EPOCHS} — train {tr:.4f} | val {va:.4f}", flush=True)
    if va < best:
        best = va
        torch.save(model.state_dict(), CKPT)
        print("  -> saved new best", flush=True)
print("Done. Best val:", best)
