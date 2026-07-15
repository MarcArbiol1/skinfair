"""Leakage check: are any MRA-MIDAS / DDI2 (candidate training) images
near-duplicates of DDI (held-out test) images? Uses a 64-bit average-hash
(aHash) and flags pairs within Hamming distance <= 5. Different formats/sizes
won't collide on md5, so we use perceptual hashing."""
import numpy as np
from PIL import Image
from skinfair import load_ddi, load_mra, load_ddi2


def ahash(path):
    try:
        img = Image.open(path).convert('L').resize((8, 8))
        a = np.asarray(img, dtype=np.float32)
        bits = (a > a.mean()).flatten()
        return np.packbits(bits)
    except Exception:
        return None


def hashes_for(df, paths):
    out = {}
    for _, r in df.iterrows():
        h = ahash(paths[r['image_id']])
        if h is not None:
            out[r['image_id']] = h
    return out


print("Hashing DDI (test)...")
ddi_df, ddi_paths = load_ddi()
ddi_h = hashes_for(ddi_df, ddi_paths)
ddi_ids = list(ddi_h)
ddi_mat = np.array([ddi_h[i] for i in ddi_ids])   # (N_ddi, 8) uint8

def hamming_to_ddi(h):
    x = np.bitwise_xor(ddi_mat, h)              # xor with all ddi hashes
    # popcount per row
    return np.unpackbits(x, axis=1).sum(axis=1)

flagged = 0
for name, loader in [('MRA-MIDAS', load_mra), ('DDI2', load_ddi2)]:
    df, paths = loader()
    hs = hashes_for(df, paths)
    print(f"\n{name}: checking {len(hs)} images against {len(ddi_ids)} DDI test images")
    hits = []
    for iid, h in hs.items():
        d = hamming_to_ddi(h)
        j = int(d.argmin())
        if d[j] <= 5:
            hits.append((iid, ddi_ids[j], int(d[j])))
    if hits:
        flagged += len(hits)
        print(f"  ⚠️  {len(hits)} possible duplicate(s):")
        for a, b, dist in hits[:20]:
            print(f"     {name}:{a}  ~  DDI:{b}  (hamming {dist})")
    else:
        print("  ✅ no near-duplicates (min hamming distance > 5)")

print(f"\n=== TOTAL flagged: {flagged} ===")
