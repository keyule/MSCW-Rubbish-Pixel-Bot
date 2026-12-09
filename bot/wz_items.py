"""Item drop images straight from the game data, for teaching the detector what loot looks like.

    python bot/wz_items.py              # extract -> templates/wz_items/<group>/<id>.png
    python bot/wz_items.py sheet        # a review sheet -> logs/wz_item_review.png

A drop lying on the ground is drawn with the item's "iconRaw" (its icon without the drop
shadow). Groups: etc (monster drops, ores), use (potions, scrolls), meso (the 4 meso bags,
every animation frame) and the equipment kinds. Cash shop items never drop and are left out.
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
OUT = ROOT / "templates" / "wz_items"
ITEM_FILES = {"etc": "Item/Etc", "use": "Item/Consume"}
EQUIP = ("Weapon", "Cap", "Coat", "Longcoat", "Pants", "Shoes", "Glove", "Shield", "Cape",
         "Accessory", "Ring")


def canvas_file(sub):
    fs = sorted(glob.glob(str(DATA / sub / "_Canvas" / "_Canvas_0*.wz")))
    return fs[0] if fs else None


def save(wz, c, path):
    import wzread
    if not (isinstance(c, tuple) and c[0] == "canvas" and len(c) == 7) or c[1] < 10 or c[2] < 10:
        return False
    rgba = wzread.decode_canvas(wz.data, c)
    if rgba is None or (rgba[..., 3] > 128).sum() < 80:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return True


def extract():
    import wzread
    counts = {}
    for group, sub in ITEM_FILES.items():
        wz = wzread.WzFile(canvas_file(sub))
        n = 0
        for img in wz.names():
            for iid, v in wz.image(img).items():
                info = v.get("info") if isinstance(v, dict) else None
                if isinstance(info, dict) and not info.get("cash"):
                    n += save(wz, info.get("iconRaw"), OUT / group / f"{iid}.png")
        counts[group] = n
    wz = wzread.WzFile(canvas_file("Item/Special"))
    n = 0
    for iid, v in wz.image("0900.img").items():          # meso: 09000000-09000003, animated
        frames = v.get("iconRaw") if isinstance(v, dict) else None
        for k, c in (frames or {}).items():
            n += save(wz, c, OUT / "meso" / f"{iid}_{k}.png")
    counts["meso"] = n
    for kind in EQUIP:
        f = canvas_file(f"Character/{kind}")
        if not f:
            continue
        wz = wzread.WzFile(f)
        n = 0
        for img in wz.names():
            info = wz.image(img).get("info")
            if isinstance(info, dict) and not info.get("cash"):
                n += save(wz, info.get("iconRaw"), OUT / kind.lower() / f"{img.split('.')[0]}.png")
        counts[kind.lower()] = n
    print(", ".join(f"{g} {n}" for g, n in counts.items()), f"-> {OUT}")


def load(per_group=None, seed=0):
    """Item images as BGRA arrays: {group: [images]} (at most per_group a group, random)."""
    import random
    rnd = random.Random(seed)
    out = {}
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()) if OUT.exists() else []:
        fs = sorted(d.glob("*.png"))
        if per_group and len(fs) > per_group:
            fs = rnd.sample(fs, per_group)
        ims = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in fs]
        out[d.name] = [i for i in ims if i is not None and i.ndim == 3 and i.shape[2] == 4]
    return out


def sheet(path=ROOT / "logs" / "wz_item_review.png", per_row=24, cell=36):
    rows = []
    for group, ims in load(per_row, seed=1).items():
        row = np.full((cell + 4, 90 + per_row * (cell + 4), 3), 70, np.uint8)
        cv2.putText(row, group, (4, cell // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1)
        x = 90
        for im in ims:
            a = im[..., 3:4] / 255.0
            im = (im[..., :3] * a + np.array([70, 70, 70]) * (1 - a)).astype(np.uint8)[:cell, :cell]
            row[2:2 + im.shape[0], x:x + im.shape[1]] = im
            x += cell + 4
        rows.append(row)
    cv2.imwrite(str(path), np.vstack(rows))
    print(path)


if __name__ == "__main__":
    sheet() if sys.argv[1:] == ["sheet"] else extract()
