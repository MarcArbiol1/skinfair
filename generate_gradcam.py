"""Generate a clean 2-panel Grad-CAM figure for the README:
left  = dark-skin melanoma the model MISSED (heat drifts off the lesion)
right = light-skin melanoma the model CAUGHT (heat on the lesion)."""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from skinfair import build_model, load_ddi, eval_transform

device = torch.device('cpu')   # grad-cam needs gradients; CPU is safe + fast for 2 imgs
model = build_model(device, weights_path='models/best_model.pth')
model.eval()

ddi_df, ddi_paths = load_ddi()
pred = pd.read_csv('ddi_baseline_predictions.csv')

# pick the most-confidently-missed dark melanoma, and a confidently-caught light one
dark_fn = pred[(pred.tone_group == 'dark') & (pred.true_label == 1) & (pred.prob < 0.5)].sort_values('prob').iloc[0]
light_tp = pred[(pred.tone_group == 'light') & (pred.true_label == 1) & (pred.prob >= 0.5)].sort_values('prob', ascending=False).iloc[0]

cam = GradCAM(model=model, target_layers=[model.features[-1]])


def make_overlay(image_id):
    img = Image.open(ddi_paths[image_id]).convert('RGB').resize((300, 300))
    x = eval_transform(img).unsqueeze(0)
    g = cam(input_tensor=x, targets=[ClassifierOutputTarget(0)])[0]
    rgb = np.array(img) / 255.0
    return show_cam_on_image(rgb, g, use_rgb=True)


fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
axes[0].imshow(make_overlay(dark_fn['image_id']))
axes[0].set_title("Dark skin — cancer MISSED\n(model's focus drifts off the lesion)", fontsize=11)
axes[0].axis('off')
axes[1].imshow(make_overlay(light_tp['image_id']))
axes[1].set_title("Light skin — cancer CAUGHT\n(focus sits on the lesion)", fontsize=11)
axes[1].axis('off')
plt.tight_layout()
plt.savefig('figures/gradcam_comparison.png', dpi=130, bbox_inches='tight')
print("saved figures/gradcam_comparison.png")
print("dark FN prob:", round(float(dark_fn['prob']), 3), "| light TP prob:", round(float(light_tp['prob']), 3))
