"""Fairness check: do the baseline and color-constancy models perform
COMPARABLY on the HAM10000 test set (in-distribution)? If yes, the audit
comparison on DDI/Fitz is fair. If the CC model is much worse here, its
training was just weaker and the audit result would be confounded."""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
from skinfair import (get_device, build_model, SkinLesionDataset, eval_transform,
                      load_ham)
from torch.utils.data import DataLoader
import torch

device = get_device()
df, raw_paths = load_ham()
test_df = df[df['split'] == 'test'].copy()
print("HAM test size:", len(test_df))

# color-corrected HAM paths (precomputed)
cc_dir = os.path.join('data', 'ham10000_cc')
cc_paths = {os.path.splitext(f)[0]: os.path.join(cc_dir, f)
            for f in os.listdir(cc_dir) if f.endswith('.jpg')}


def evaluate(model, image_paths):
    ds = SkinLesionDataset(test_df, image_paths, eval_transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    ys, ps = [], []
    model.eval()
    with torch.no_grad():
        for images, labels, _ in loader:
            out = model(images.to(device)).squeeze(1)
            ps.extend(torch.sigmoid(out).cpu().numpy())
            ys.extend(labels.numpy())
    ys, ps = np.array(ys), np.array(ps)
    pred = (ps >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(ys, pred, labels=[0, 1]).ravel()
    return {
        'sensitivity': round(tp / (tp + fn), 3),
        'specificity': round(tn / (tn + fp), 3),
        'auc': round(roc_auc_score(ys, ps), 3),
    }

baseline = build_model(device, weights_path=os.path.join('models', 'best_model.pth'))
cc = build_model(device, weights_path='best_model_cc.pth')

print("\nBaseline model on HAM test (RAW images):    ", evaluate(baseline, raw_paths))
print("Color-constancy model on HAM test (CC images):", evaluate(cc, cc_paths))
