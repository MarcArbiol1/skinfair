"""Audit the color-constancy model and compare against the original baseline.

The CC model was trained on Shades-of-Gray images, so at audit time we apply the
SAME correction to DDI and Fitzpatrick via the preprocess hook. Then we put the
new AUCs next to the baseline AUCs so the effect of color constancy is explicit."""

import os
import pandas as pd
from skinfair import (get_device, build_model, predict_dataframe, audit_by_tone,
                      load_ddi, load_fitz_atlas, shade_of_gray)

pd.set_option('display.width', 160)

device = get_device()
print("Device:", device)

cc_model = build_model(device, weights_path='best_model_cc.pth')
print("Color-constancy model loaded.\n")

ddi_df, ddi_paths = load_ddi()
fitz_df, fitz_paths = load_fitz_atlas()

# apply color constancy at audit time (matches training preprocessing)
ddi_pred = predict_dataframe(cc_model, ddi_df, ddi_paths, device, preprocess=shade_of_gray)
fitz_pred = predict_dataframe(cc_model, fitz_df, fitz_paths, device, preprocess=shade_of_gray)

cc_ddi = audit_by_tone(ddi_pred, 'DDI (color-constancy)')
cc_fitz = audit_by_tone(fitz_pred, 'Fitz-Atlas (color-constancy)')

# baseline numbers (from run_baseline_audit.py, verified reproducible)
baseline = {
    ('DDI', 'light'): 0.642, ('DDI', 'medium'): 0.725, ('DDI', 'dark'): 0.498,
    ('Fitz', 'light'): 0.768, ('Fitz', 'medium'): 0.658, ('Fitz', 'dark'): 0.693,
}

print("=== DDI ===")
for _, r in cc_ddi.iterrows():
    b = baseline[('DDI', r['tone_group'])]
    print(f"  {r['tone_group']:6s} n={r['n']:4d}  AUC {b:.3f} -> {r['auc']:.3f}  ({r['auc']-b:+.3f})")

print("\n=== Fitzpatrick-Atlas ===")
for _, r in cc_fitz.iterrows():
    b = baseline[('Fitz', r['tone_group'])]
    print(f"  {r['tone_group']:6s} n={r['n']:4d}  AUC {b:.3f} -> {r['auc']:.3f}  ({r['auc']-b:+.3f})")

ddi_pred.to_csv('ddi_cc_predictions.csv', index=False)
fitz_pred.to_csv('fitz_cc_predictions.csv', index=False)
print("\nFull tables:")
print(pd.concat([cc_fitz, cc_ddi], ignore_index=True).to_string(index=False))
