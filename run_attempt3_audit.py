"""Audit the Attempt-3 model (HAM + PAD, tone-oversampled) on the untouched DDI
set, and also on HAM test (fairness/competence check). Raw images, no color
constancy — so it's directly comparable to the ORIGINAL baseline."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader
import torch
from skinfair import (get_device, build_model, predict_dataframe, audit_by_tone,
                      load_ddi, load_ham, SkinLesionDataset, eval_transform)

pd.set_option('display.width', 160)
device = get_device()
print("Device:", device)

model = build_model(device, weights_path='best_model_attempt3.pth')
print("Attempt-3 model loaded.\n")

# ---- HAM test competence check ----
ham, ham_paths = load_ham()
ham_test = ham[ham['split'] == 'test'].copy()
ds = SkinLesionDataset(ham_test, ham_paths, eval_transform)
loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
ys, ps = [], []
model.eval()
with torch.no_grad():
    for images, labels, _ in loader:
        out = model(images.to(device)).squeeze(1)
        ps.extend(torch.sigmoid(out).cpu().numpy()); ys.extend(labels.numpy())
ys, ps = np.array(ys), np.array(ps)
pred = (ps >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(ys, pred, labels=[0, 1]).ravel()
print(f"HAM test (in-distribution): sens {tp/(tp+fn):.3f}  spec {tn/(tn+fp):.3f}  AUC {roc_auc_score(ys,ps):.3f}")
print("  (baseline was: sens 0.861  spec 0.825  AUC 0.917)\n")

# ---- DDI audit (raw images) ----
ddi_df, ddi_paths = load_ddi()
ddi_pred = predict_dataframe(model, ddi_df, ddi_paths, device)   # raw, no preprocess
ddi_audit = audit_by_tone(ddi_pred, 'DDI (attempt3)')

baseline = {'light': 0.642, 'medium': 0.725, 'dark': 0.498}
print("=== DDI: baseline -> attempt3 ===")
for _, r in ddi_audit.iterrows():
    b = baseline[r['tone_group']]
    print(f"  {r['tone_group']:6s} n={r['n']:4d}  AUC {b:.3f} -> {r['auc']:.3f}  ({r['auc']-b:+.3f})")

ddi_pred.to_csv('ddi_attempt3_predictions.csv', index=False)
print("\nFull DDI table:")
print(ddi_audit.to_string(index=False))
