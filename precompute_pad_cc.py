"""Color-constancy (Shades-of-Gray) versions of PAD-UFES-20 at 300x300, for the
combined Attempt-3 + colour-constancy experiment. Same order as HAM CC:
full-res -> shade_of_gray -> resize."""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from skinfair import shade_of_gray, load_pad

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'pad_ufes', 'images_cc')
os.makedirs(OUT, exist_ok=True)


def one(args):
    image_id, path = args
    sp = os.path.join(OUT, image_id + '.jpg')
    if os.path.exists(sp):
        return True
    try:
        img = Image.open(path).convert('RGB')
        img = shade_of_gray(img).resize((300, 300))
        img.save(sp, quality=95)
        return True
    except Exception as e:
        print("FAIL", image_id, e)
        return False


if __name__ == '__main__':
    _, paths = load_pad()
    items = list(paths.items())
    print(f"Color-constancy PAD: {len(items)} images -> {OUT}")
    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for f in as_completed([ex.submit(one, it) for it in items]):
            done += 1 if f.result() else 0
    print(f"Done. {done}/{len(items)}")
