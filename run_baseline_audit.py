"""Reproduce the baseline fairness audit locally, to validate the pipeline
against the known Kaggle numbers (DDI dark AUC ~0.498)."""

import os
import pandas as pd
from skinfair import (get_device, build_model, predict_dataframe, audit_by_tone,
                      load_ddi, load_fitz_atlas)

pd.set_option('display.width', 140)

device = get_device()
print("Device:", device)

model = build_model(device, weights_path=os.path.join('models', 'best_model.pth'))
print("Baseline model loaded.\n")

ddi_df, ddi_paths = load_ddi()
fitz_df, fitz_paths = load_fitz_atlas()
print(f"DDI rows: {len(ddi_df)}  |  Fitz-Atlas rows: {len(fitz_df)}\n")

ddi_pred = predict_dataframe(model, ddi_df, ddi_paths, device)
fitz_pred = predict_dataframe(model, fitz_df, fitz_paths, device)

fitz_audit = audit_by_tone(fitz_pred, 'Fitzpatrick17k-Atlas')
ddi_audit = audit_by_tone(ddi_pred, 'DDI')

table = pd.concat([fitz_audit, ddi_audit], ignore_index=True)
print(table.to_string(index=False))

# save predictions for reuse (grad-cam etc.)
ddi_pred.to_csv('ddi_baseline_predictions.csv', index=False)
fitz_pred.to_csv('fitz_baseline_predictions.csv', index=False)
print("\nSaved predictions to ddi_baseline_predictions.csv / fitz_baseline_predictions.csv")
