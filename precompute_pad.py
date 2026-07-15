"""Resize PAD-UFES-20 images to 300x300 once (raw, NO color constancy) so
Attempt-3 training decodes fast. Matches baseline preprocessing (raw images)."""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from skinfair import load_pad

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'pad_ufes', 'images_300')
os.makedirs(OUT, exist_ok=True)


def one(args):
    image_id, path = args
    sp = os.path.join(OUT, image_id + '.jpg')
    if os.path.exists(sp):
        return True
    try:
        Image.open(path).convert('RGB').resize((300, 300)).save(sp, quality=95)
        return True
    except Exception as e:
        print("FAIL", image_id, e)
        return False


if __name__ == '__main__':
    _, paths = load_pad()
    items = list(paths.items())
    print(f"Resizing {len(items)} PAD images -> {OUT}")
    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for f in as_completed([ex.submit(one, it) for it in items]):
            done += 1 if f.result() else 0
    print(f"Done. {done}/{len(items)}")
