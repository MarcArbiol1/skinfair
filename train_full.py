"""Full data integration: HAM10000 + PAD-UFES-20 + MRA-MIDAS + DDI2, with
dark-skin oversampling (x50 sweet spot). Fresh EfficientNet-B3, test on DDI.

Image ids are source-prefixed to avoid any key collision across datasets.
"""
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from skinfair import (get_device, build_model, load_ham, load_pad, load_mra, load_ddi2,
                      SkinLesionDataset, train_transform, eval_transform)

DARK_W = float(os.environ.get('DARK_W', 50))
NUM_EPOCHS = int(os.environ.get('EPOCHS', 4))
CKPT = f"best_model_full{os.environ.get('SUFFIX', '')}.pth"
device = get_device()
print(f"Device: {device} | dark_w={DARK_W} | epochs={NUM_EPOCHS}")

frames, paths = [], {}


def add(df, src_paths, prefix, resized_dir=None):
    """Add a source: prefix its image_id, register resized (or raw) paths."""
    sub = df[['image_id', 'binary_label', 'tone_group']].copy()
    sub['image_id'] = prefix + sub['image_id'].astype(str)
    for _, r in df.iterrows():
        key = prefix + str(r['image_id'])
        if resized_dir:
            p = os.path.join(resized_dir, os.path.splitext(str(r['image_id']))[0] + '.jpg')
        else:
            p = src_paths[r['image_id']]
        paths[key] = p
    frames.append(sub)


# HAM (raw images, only its train split; tone bucket 'ham')
ham, ham_paths = load_ham()
ham_tr = ham[ham['split'] == 'train'][['image_id', 'binary_label']].copy()
ham_tr['tone_group'] = 'ham'
add(ham_tr, ham_paths, 'ham::')
ham_val = ham[ham['split'] == 'val'][['image_id', 'binary_label']].copy()

# PAD, MRA, DDI2 (precomputed 300px clinical)
pad, pad_p = load_pad()
add(pad, pad_p, 'pad::', os.path.join('data', 'pad_ufes', 'images_300'))
mra, mra_p = load_mra()
add(mra, mra_p, 'mra::', os.path.join('data', 'mra_midas', 'images_300'))
ddi2, ddi2_p = load_ddi2()
add(ddi2, ddi2_p, 'ddi2::', os.path.join('data', 'ddi2', 'images_300'))

combined = pd.concat(frames, ignore_index=True)
print("Combined train rows:", len(combined))
print(combined['binary_label'].value_counts().to_dict())
print("tone:", combined['tone_group'].value_counts(dropna=False).to_dict())

TW = {'dark': DARK_W, 'medium': DARK_W / 6.0, 'light': 1.0, 'ham': 1.0}
w = combined['tone_group'].map(lambda t: TW.get(t, 1.0)).values.astype('float64')
sampler = WeightedRandomSampler(w, num_samples=len(combined), replacement=True)

train_ds = SkinLesionDataset(combined, paths, train_transform)
val_ds = SkinLesionDataset(ham_val, ham_paths, eval_transform)
train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

model = build_model(device)
nb = (combined['binary_label'] == 'benign').sum()
nm = (combined['binary_label'] == 'malignant').sum()
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(nb / nm)], dtype=torch.float32).to(device))
optimizer = optim.Adam(model.parameters(), lr=0.0001)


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
