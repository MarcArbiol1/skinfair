"""Resize MRA-MIDAS (clinical) and DDI2 (clinical) images to 300x300 raw for
fast training. Outputs to data/mra_midas/images_300 and data/ddi2/images_300."""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from PIL import Image
from skinfair import load_mra, load_ddi2

BASE = os.path.dirname(os.path.abspath(__file__))


def resize_one(args):
    src, dst = args
    if os.path.exists(dst):
        return True
    try:
        Image.open(src).convert('RGB').resize((300, 300)).save(dst, quality=95)
        return True
    except Exception as e:
        print("FAIL", src, e)
        return False


def run(name, loader):
    df, paths = loader()
    out = os.path.join(BASE, 'data', name, 'images_300')
    os.makedirs(out, exist_ok=True)
    jobs = [(paths[r['image_id']], os.path.join(out, os.path.splitext(r['image_id'])[0] + '.jpg'))
            for _, r in df.iterrows()]
    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        for f in as_completed([ex.submit(resize_one, j) for j in jobs]):
            done += 1 if f.result() else 0
    print(f"{name}: {done}/{len(jobs)} resized -> {out}")


if __name__ == '__main__':
    run('mra_midas', load_mra)
    run('ddi2', load_ddi2)
