"""Train a fresh EfficientNet-B3 on COLOR-CONSTANCY-corrected HAM10000.

Controlled experiment: identical to the baseline training in every way
(architecture, lesion-grouped split, pos_weight, Adam lr=1e-4, 10 epochs,
best-on-val-loss checkpoint) EXCEPT the images are Shades-of-Gray corrected.
So any difference in the audit is attributable to the color constancy alone."""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from skinfair import (get_device, build_model, load_ham, SkinLesionDataset,
                      train_transform, eval_transform)

CC_DIR = os.path.join('data', 'ham10000_cc')       # precomputed corrected images
BATCH_SIZE = 32
NUM_EPOCHS = 10
LR = 0.0001
CKPT = 'best_model_cc.pth'

device = get_device()
print("Device:", device)

df, _ = load_ham()
# point at the precomputed color-corrected images (already 300x300)
cc_paths = {os.path.splitext(f)[0]: os.path.join(CC_DIR, f)
            for f in os.listdir(CC_DIR) if f.endswith('.jpg')}
print("Color-corrected images available:", len(cc_paths))

train_df = df[df['split'] == 'train']
val_df = df[df['split'] == 'val']
print(f"train {len(train_df)} | val {len(val_df)}")

train_ds = SkinLesionDataset(train_df, cc_paths, train_transform)   # no preprocess: already corrected
val_ds = SkinLesionDataset(val_df, cc_paths, eval_transform)
# num_workers=0: images are precomputed (fast decode), avoids macOS spawn issues
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

model = build_model(device)   # fresh ImageNet weights, same as baseline start

n_benign = (train_df['binary_label'] == 'benign').sum()
n_malig = (train_df['binary_label'] == 'malignant').sum()
pos_weight = torch.tensor([float(n_benign / n_malig)], dtype=torch.float32).to(device)
print("pos_weight:", (n_benign / n_malig))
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
