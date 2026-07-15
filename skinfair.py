"""Shared SkinFair utilities: data loading, model loading, prediction, audit.

Design note (robustness fix vs. the original Kaggle notebook):
the old code kept predictions in separate numpy arrays and matched them to the
metadata dataframe *by row position*. That works only as long as nothing
reorders the dataframe between predicting and auditing. Here we attach the
predictions back onto a copy of the dataframe as new columns, so tone_group,
true label, and predicted probability always travel together in one place.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# eval transform: no augmentation, just resize + normalize (identical to notebook)
eval_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

train_transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


class SkinLesionDataset(Dataset):
    """Returns (image_tensor, label, row_index) so predictions can be joined
    back to the exact source row — no positional-order assumption."""

    def __init__(self, dataframe, image_paths, transform, preprocess=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_paths = image_paths
        self.transform = transform
        self.preprocess = preprocess  # optional PIL->PIL step (e.g. color constancy)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image_path = self.image_paths[row['image_id']]
        image = Image.open(image_path).convert('RGB')
        if self.preprocess is not None:
            image = self.preprocess(image)
        image = self.transform(image)
        label = 1 if row['binary_label'] == 'malignant' else 0
        return image, label, idx


def build_model(device, weights_path=None):
    model = models.efficientnet_b3(weights=None if weights_path else 'IMAGENET1K_V1')
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 1)
    if weights_path:
        state = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(state)
    return model.to(device)


def predict_dataframe(model, dataframe, image_paths, device,
                      transform=eval_transform, preprocess=None, batch_size=32):
    """Run inference and return a COPY of `dataframe` with two new columns:
    'prob' (sigmoid malignant probability) and 'true_label' (0/1).
    Alignment is by row index, not batch order, so it is reorder-proof."""
    ds = SkinLesionDataset(dataframe, image_paths, transform, preprocess=preprocess)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    n = len(ds)
    probs = np.full(n, np.nan)
    labels = np.full(n, -1, dtype=int)

    model.eval()
    with torch.no_grad():
        for images, batch_labels, idxs in loader:
            images = images.to(device)
            out = model(images).squeeze(1)
            p = torch.sigmoid(out).cpu().numpy()
            idxs = idxs.numpy()
            probs[idxs] = p
            labels[idxs] = batch_labels.numpy()

    out_df = ds.dataframe.copy()  # already reset_index(drop=True), same order as arrays
    out_df['prob'] = probs
    out_df['true_label'] = labels
    return out_df


def audit_by_tone(pred_df, dataset_name, threshold=0.5):
    """Audit a dataframe that already has 'tone_group', 'true_label', 'prob'."""
    from sklearn.metrics import roc_auc_score, confusion_matrix
    results = []
    for group in ['light', 'medium', 'dark']:
        sub = pred_df[pred_df['tone_group'] == group]
        y = sub['true_label'].values
        p = sub['prob'].values
        pred = (p >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
        auc = roc_auc_score(y, p) if len(set(y)) > 1 else float('nan')

        results.append({
            'dataset': dataset_name, 'tone_group': group, 'n': len(sub),
            'n_malignant': int((y == 1).sum()),
            'sensitivity': round(sens, 3), 'specificity': round(spec, 3),
            'auc': round(auc, 3) if auc == auc else float('nan'),
        })
    return pd.DataFrame(results)


# ---------- dataset loaders (local paths) ----------
BASE = os.path.dirname(os.path.abspath(__file__))


def load_ddi():
    folder = os.path.join(BASE, 'data', 'ddi', 'ddidiversedermatologyimages')
    df = pd.read_csv(os.path.join(folder, 'ddi_metadata.csv'))
    df['binary_label'] = df['malignant'].apply(lambda x: 'malignant' if x else 'benign')
    df['tone_group'] = df['skin_tone'].map({12: 'light', 34: 'medium', 56: 'dark'})
    df = df.rename(columns={'DDI_file': 'image_id'})
    image_paths = {f: os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.png')}
    return df, image_paths


def load_fitz_atlas():
    folder = os.path.join(BASE, 'data', 'fitzpatrick_atlas')
    df = pd.read_csv(os.path.join(folder, 'fitz_ready.csv'))  # already has image_id, binary_label, tone_group
    img_folder = os.path.join(folder, 'images')
    image_paths = {row['image_id']: os.path.join(img_folder, row['image_id'] + '.jpg')
                   for _, row in df.iterrows()}
    return df, image_paths


# ---------- color constancy (Shades of Gray) ----------
def shade_of_gray(pil_image, power=6):
    """Shades-of-Gray color constancy (Finlayson & Trezzi).
    Estimates the illuminant as the p=6 power-mean of each colour channel,
    then rescales the channels so the average grey assumption holds.
    Input & output are PIL RGB images, so it drops into the dataset preprocess hook."""
    img = np.asarray(pil_image).astype('float32')          # H x W x 3, 0-255
    img_power = np.power(img, power)
    rgb_vec = np.power(np.mean(img_power, axis=(0, 1)), 1.0 / power)  # per-channel illuminant
    rgb_norm = np.sqrt(np.sum(rgb_vec ** 2))
    rgb_vec = rgb_vec / rgb_norm                            # unit illuminant direction
    scale = 1.0 / (rgb_vec * np.sqrt(3))                    # gain per channel
    img = img * scale
    img = np.clip(img, 0, 255).astype('uint8')
    return Image.fromarray(img)


def load_ham():
    """HAM10000 with the SAME lesion-grouped 70/15/15 split as the baseline
    (random_state=42), returning metadata (with 'split') and image paths."""
    from sklearn.model_selection import train_test_split
    folder = os.path.join(BASE, 'data', 'ham10000')
    df = pd.read_csv(os.path.join(folder, 'HAM10000_metadata.csv'))
    malignant_codes = ['mel', 'bcc', 'akiec']
    df['binary_label'] = df['dx'].apply(lambda x: 'malignant' if x in malignant_codes else 'benign')

    unique_lesions = np.array(df['lesion_id'].astype(object).unique(), dtype=object)
    train_lesions, temp_lesions = train_test_split(unique_lesions, test_size=0.3, random_state=42)
    val_lesions, test_lesions = train_test_split(temp_lesions, test_size=0.5, random_state=42)
    train_set, val_set = set(train_lesions), set(val_lesions)

    def assign(lid):
        if lid in train_set:
            return 'train'
        elif lid in val_set:
            return 'val'
        return 'test'
    df['split'] = df['lesion_id'].apply(assign)

    image_paths = {}
    for sub in ['HAM10000_images_part_1', 'HAM10000_images_part_2']:
        d = os.path.join(folder, sub)
        for f in os.listdir(d):
            if f.endswith('.jpg'):
                image_paths[f.replace('.jpg', '')] = os.path.join(d, f)
    return df, image_paths


def load_pad():
    """PAD-UFES-20 (clinical smartphone photos) from the ISIC download.
    Label rule matches HAM: Benign->benign, everything else (Malignant +
    Indeterminate=actinic keratosis) -> malignant. Tone from Fitzpatrick."""
    folder = os.path.join(BASE, 'data', 'pad_ufes', 'images')
    df = pd.read_csv(os.path.join(folder, 'metadata.csv'))
    df['binary_label'] = df['diagnosis_1'].apply(lambda x: 'benign' if x == 'Benign' else 'malignant')

    def tone(f):
        if f in ['I', 'II']:
            return 'light'
        if f in ['III', 'IV']:
            return 'medium'
        if f in ['V', 'VI']:
            return 'dark'
        return None
    df['tone_group'] = df['fitzpatrick_skin_type'].apply(tone)
    df = df.rename(columns={'isic_id': 'image_id'})
    image_paths = {r['image_id']: os.path.join(folder, r['image_id'] + '.jpg')
                   for _, r in df.iterrows()}
    return df, image_paths


def _fitz_roman_to_tone(v):
    if not isinstance(v, str):
        return None
    tok = v.strip().lower().split()[0].strip(',')
    return {'i': 'light', 'ii': 'light', 'iii': 'medium', 'iv': 'medium',
            'v': 'dark', 'vi': 'dark'}.get(tok)


def load_mra(clinical_only=True):
    """MRA-MIDAS (Stanford/Cleveland). Exclude controls + missing diagnosis.
    malignant/benign from midas_path prefix; drop ambiguous 'other-'. Tone from
    midas_fitzpatrick. clinical_only drops dermoscopic ('dscope') images to match
    DDI's clinical domain."""
    folder = os.path.join(BASE, 'data', 'mra_midas')
    df = pd.read_csv(os.path.join(folder, 'metadata.csv'))
    df = df[df['midas_iscontrol'] == 'no']
    df = df[df['midas_path'].notna()]
    if clinical_only:
        df = df[df['midas_distance'] != 'dscope']

    def lab(p):
        p = str(p).lower()
        if p.startswith('malignant'):
            return 'malignant'
        if p.startswith('benign'):
            return 'benign'
        return None
    df = df.copy()
    df['binary_label'] = df['midas_path'].apply(lab)
    df = df[df['binary_label'].notna()]
    df['tone_group'] = df['midas_fitzpatrick'].apply(_fitz_roman_to_tone)
    df = df.rename(columns={'midas_file_name': 'image_id'})
    image_paths = {r['image_id']: os.path.join(folder, r['image_id']) for _, r in df.iterrows()}
    df = df[df['image_id'].apply(lambda f: os.path.exists(os.path.join(folder, f)))]
    return df, image_paths


def load_ddi2(clinical_only=True):
    """DDI-2 (Asian patients, Stanford). benign_malignant label; Fitzpatrick digit
    tone. clinical_only uses non-cropped (clinical) photos."""
    folder = os.path.join(BASE, 'data', 'ddi2')
    df = pd.read_csv(os.path.join(folder, 'metadata.csv'))
    if clinical_only:
        df = df[df['cropped_'] == 'N'].copy()
    else:
        df = df.copy()
    df['binary_label'] = df['benign_malignant'].str.lower().map(
        {'benign': 'benign', 'malignant': 'malignant'})
    df = df[df['binary_label'].notna()]

    def tone(v):
        s = str(v).strip()
        first = s.split(',')[0].strip()
        return {'1': 'light', '2': 'light', '3': 'medium', '4': 'medium',
                '5': 'dark', '6': 'dark'}.get(first)
    df['tone_group'] = df['fitzpatrick_skin_type'].apply(tone)
    df['image_id'] = df['photo_id'].astype(str) + '.jpg'
    image_paths = {r['image_id']: os.path.join(folder, r['image_id']) for _, r in df.iterrows()}
    df = df[df['image_id'].apply(lambda f: os.path.exists(os.path.join(folder, f)))]
    return df, image_paths
