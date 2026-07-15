"""Precompute Shades-of-Gray color-corrected HAM10000 images once, at 300x300,
so training doesn't recompute color constancy every epoch.

Order matches audit-time behaviour exactly: open full-res -> color constancy on
full-res -> resize to 300 -> save. That way a model trained on these files sees
the same transformation the audit will apply to DDI/Fitz."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from skinfair import shade_of_gray, load_ham

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ham10000_cc')
os.makedirs(OUT, exist_ok=True)


def process_one(args):
    image_id, path = args
    save_path = os.path.join(OUT, image_id + '.jpg')
    if os.path.exists(save_path):
        return True
    try:
        img = Image.open(path).convert('RGB')
        img = shade_of_gray(img)            # color constancy on full resolution
        img = img.resize((300, 300))        # then resize
        img.save(save_path, quality=95)
        return True
    except Exception as e:
        print("FAIL", image_id, e)
        return False


if __name__ == '__main__':
    df, image_paths = load_ham()
    items = list(image_paths.items())
    print(f"Precomputing color constancy for {len(items)} HAM images -> {OUT}")

    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        futures = [ex.submit(process_one, it) for it in items]
        for i, f in enumerate(as_completed(futures)):
            done += 1 if f.result() else 0
            if (i + 1) % 2000 == 0:
                print(f"  {i+1}/{len(items)}")
    print(f"Done. {done}/{len(items)} written.")
