"""Attempt 3: add PAD-UFES-20 (clinical cancer photos) to HAM10000 training,
OVERSAMPLING medium/dark-skin examples, then test on untouched DDI.

Controlled vs baseline: same fresh EfficientNet-B3 from ImageNet, same lr=1e-4,
10 epochs, best-on-val-loss. The changes under test are (a) added clinical PAD
cancer data and (b) tone-based oversampling. Raw images (no color constancy),
so this is isolated from Attempt 2.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from skinfair import (get_device, build_model, load_ham, load_pad,
                      SkinLesionDataset, train_transform, eval_transform)

BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 0.0001
CKPT = 'best_model_attempt3.pth'

device = get_device()
print("Device:", device)

# ----- HAM10000 (raw images, same split as baseline) -----
ham, ham_paths = load_ham()
ham_train = ham[ham['split'] == 'train'][['image_id', 'binary_label']].copy()
ham_train['tone_group'] = 'ham'          # HAM has no tone label; treat as its own bucket
ham_val = ham[ham['split'] == 'val'][['image_id', 'binary_label']].copy()

# ----- PAD-UFES-20 (resized clinical images) -----
pad, _ = load_pad()
pad_dir = os.path.join('data', 'pad_ufes', 'images_300')
pad_paths = {os.path.splitext(f)[0]: os.path.join(pad_dir, f)
             for f in os.listdir(pad_dir) if f.endswith('.jpg')}
pad_train = pad[['image_id', 'binary_label', 'tone_group']].copy()

# ----- combine -----
import pandas as pd
combined_train = pd.concat([ham_train, pad_train], ignore_index=True)
combined_paths = {**ham_paths, **pad_paths}
print("Combined train rows:", len(combined_train))
print(combined_train['binary_label'].value_counts())

# ----- tone-based oversampling weights -----
# emphasize the rare non-light clinical examples; HAM & light stay at 1.
TONE_WEIGHT = {'dark': 30.0, 'medium': 5.0, 'light': 1.0, 'ham': 1.0, None: 1.0}
sample_weights = combined_train['tone_group'].map(lambda t: TONE_WEIGHT.get(t, 1.0)).values.astype('float64')
sampler = WeightedRandomSampler(weights=sample_weights,
                                num_samples=len(combined_train), replacement=True)
print("Oversampling weights — dark rows:", (sample_weights == 30).sum(),
      "| medium rows:", (sample_weights == 5).sum())

train_ds = SkinLesionDataset(combined_train, combined_paths, train_transform)
val_ds = SkinLesionDataset(ham_val, ham_paths, eval_transform)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = build_model(device)   # fresh ImageNet weights

n_benign = (combined_train['binary_label'] == 'benign').sum()
n_malig = (combined_train['binary_label'] == 'malignant').sum()
pos_weight = torch.tensor([float(n_benign / n_malig)], dtype=torch.float32).to(device)
print("pos_weight:", float(n_benign / n_malig))
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=LR)


def run_epoch(train):
    model.train() if train else model.eval()
    loader = train_loader if train else val_loader
    total = 0.0
    torch.set_grad_enabled(train)
    for images, labels, _ in loader:
        images = images.to(device)
        labels = labels.float().to(device)
        if train:
            optimizer.zero_grad()
        out = model(images).squeeze(1)
        loss = criterion(out, labels)
        if train:
            loss.backward()
            optimizer.step()
        total += loss.item()
    return total / len(loader)


best_val = float('inf')
for epoch in range(NUM_EPOCHS):
    tr = run_epoch(True)
    va = run_epoch(False)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} — train {tr:.4f} | val {va:.4f}", flush=True)
    if va < best_val:
        best_val = va
        torch.save(model.state_dict(), CKPT)
        print("  -> saved new best", flush=True)

print("Done. Best val loss:", best_val)
