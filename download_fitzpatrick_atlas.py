import os
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

download_folder = os.path.join(os.path.dirname(__file__), 'data', 'fitzpatrick_atlas', 'images')
os.makedirs(download_folder, exist_ok=True)

df = pd.read_csv('https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv')

fitz_valid = df[df['fitzpatrick_scale'] != -1].reset_index(drop=True)
fitz_valid = fitz_valid.dropna(subset=['url']).reset_index(drop=True)
fitz_valid['domain'] = fitz_valid['url'].apply(
    lambda u: 'dermaamin' if 'dermaamin' in u else ('atlasderm' if 'atlasdermatologico' in u else 'other')
)

fitz_atlas = fitz_valid[fitz_valid['domain'] == 'atlasderm'].reset_index(drop=True)
print("Atlas Dermatologico rows to download:", len(fitz_atlas))


def download_image(row):
    url = row['url']
    md5hash = row['md5hash']
    save_path = os.path.join(download_folder, md5hash + '.jpg')

    if os.path.exists(save_path):
        return True

    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
        else:
            return False
    except Exception:
        return False


rows = [row for _, row in fitz_atlas.iterrows()]
success_count = 0
fail_count = 0

with ThreadPoolExecutor(max_workers=30) as executor:
    futures = [executor.submit(download_image, row) for row in rows]
    for i, future in enumerate(as_completed(futures)):
        if future.result():
            success_count += 1
        else:
            fail_count += 1
        if (i + 1) % 500 == 0:
            print(f"Progress: {i + 1}/{len(rows)} — {success_count} succeeded, {fail_count} failed")

print(f"\nDone. Total succeeded: {success_count}, Total failed: {fail_count}")

fitz_atlas['file_exists'] = fitz_atlas['md5hash'].apply(
    lambda h: os.path.exists(os.path.join(download_folder, h + '.jpg'))
)
fitz_ready = fitz_atlas[fitz_atlas['file_exists']].reset_index(drop=True)
print("Rows with successfully downloaded images:", len(fitz_ready))

fitz_ready['binary_label'] = fitz_ready['three_partition_label'].apply(
    lambda x: 'malignant' if x == 'malignant' else 'benign'
)


def tone_group(scale):
    if scale in [1, 2]:
        return 'light'
    elif scale in [3, 4]:
        return 'medium'
    else:
        return 'dark'


fitz_ready['tone_group'] = fitz_ready['fitzpatrick_scale'].apply(tone_group)
fitz_ready = fitz_ready.rename(columns={'md5hash': 'image_id'})

print(fitz_ready['binary_label'].value_counts())
print(fitz_ready['tone_group'].value_counts())

out_csv = os.path.join(os.path.dirname(__file__), 'data', 'fitzpatrick_atlas', 'fitz_ready.csv')
fitz_ready.to_csv(out_csv, index=False)
print("Saved metadata to", out_csv)
