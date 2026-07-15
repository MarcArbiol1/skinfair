"""Generic DDI audit for any checkpoint.
Usage: python audit_model.py <ckpt.pth> <use_cc:0|1> <label>
  use_cc=1 applies Shades-of-Gray to DDI at audit time (for CC-trained models).
Prints DDI per-tone AUC vs baseline + HAM-test competence check.
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix
from skinfair import (get_device, build_model, predict_dataframe, audit_by_tone,
                      load_ddi, load_ham, SkinLesionDataset, eval_transform, shade_of_gray)

ckpt = sys.argv[1]
use_cc = bool(int(sys.argv[2])) if len(sys.argv) > 2 else False
label = sys.argv[3] if len(sys.argv) > 3 else ckpt
pre = shade_of_gray if use_cc else None

device = get_device()
model = build_model(device, weights_path=ckpt)
print(f"=== {label}  (use_cc={use_cc}) ===")

# HAM competence check (in-distribution). Use CC HAM images if the model is CC-trained.
ham, ham_raw = load_ham()
ham_test = ham[ham['split'] == 'test'].copy()
if use_cc:
    ccd = os.path.join('data', 'ham10000_cc')
    ham_paths = {os.path.splitext(f)[0]: os.path.join(ccd, f) for f in os.listdir(ccd) if f.endswith('.jpg')}
    ham_pre = None  # already corrected on disk
else:
    ham_paths, ham_pre = ham_raw, None
ds = SkinLesionDataset(ham_test, ham_paths, eval_transform, preprocess=ham_pre)
loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
ys, ps = [], []
model.eval()
with torch.no_grad():
    for images, labels, _ in loader:
        ps.extend(torch.sigmoid(model(images.to(device)).squeeze(1)).cpu().numpy()); ys.extend(labels.numpy())
ys, ps = np.array(ys), np.array(ps)
print(f"HAM test AUC: {roc_auc_score(ys, ps):.3f}  (baseline 0.917)")

# DDI audit
ddi_df, ddi_paths = load_ddi()
ddi_pred = predict_dataframe(model, ddi_df, ddi_paths, device, preprocess=pre)
audit = audit_by_tone(ddi_pred, label)
base = {'light': 0.642, 'medium': 0.725, 'dark': 0.498}
a3 = {'light': 0.704, 'medium': 0.787, 'dark': 0.619}
print("  tone    n   baseline  attempt3   this")
for _, r in audit.iterrows():
    t = r['tone_group']
    print(f"  {t:6s} {r['n']:4d}   {base[t]:.3f}    {a3[t]:.3f}    {r['auc']:.3f}")
