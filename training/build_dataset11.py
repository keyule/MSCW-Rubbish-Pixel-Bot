"""Build dataset11: maple11 -> maple12, teaching the detector loot from the game's item images.

    python training/build_dataset11.py [synthetic count]      (default 1500)

- Synthetic frames: real screenshots with labelled platforms (dataset/), with drops pasted
  lying on the floors - the game's own item images (templates/wz_items, from wz_items.py):
  meso bags, monster drops, potions/scrolls and equipment, often a few together the way a
  kill scatters them, now and then mid-air (a fresh drop pops up). Each gets an exact "item"
  box. The background's own labels are kept (rewritten to maple9.yaml's class numbers).
- Plus everything dataset10 has (your reviewed frames x3 and a sample of dataset9), so the
  monsters and the character aren't forgotten. Run build_dataset10.py first.
Writes dataset11/{images,labels}/{train,val}, dataset11/{train,val}.txt and dataset11/maple11.yaml.
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import os
import random
import shutil
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset"
PREV = ROOT / "dataset10"
DST = ROOT / "dataset11"
sys.path.insert(0, str(ROOT))
from build_dataset10 import names
from detect import UI_MASKS
from tools_synth import overlaps, paste
from wz_items import load

GROUP_SHARE = {"meso": 3, "etc": 3, "use": 2}     # the rest (equipment kinds) weigh 1 each
PER_IMAGE = (2, 7)
CLUSTER = 0.6         # chance the next drop lands next to the last one (a kill's scatter)
AIR = 0.08            # chance a drop is pasted in the air (popping up as it's dropped)


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    random.seed(11)
    old, new = names(SRC / "maple.yaml"), names(PREV / "maple10.yaml")
    remap = {i: new.index(c) for i, c in enumerate(old) if c in new}
    plat, item = old.index("platform"), new.index("item")
    items = load()
    groups = list(items)
    weights = [GROUP_SHARE.get(g, 1) for g in groups]
    print("item images: " + ", ".join(f"{g} {len(v)}" for g, v in items.items()))

    backgrounds = []
    for split in ("train", "val"):
        for img in sorted((SRC / "images" / split).glob("*.png")):
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if lab.exists():
                rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
                if any(int(r[0]) == plat for r in rows):
                    backgrounds.append((img, rows))
    random.shuffle(backgrounds)
    print(f"{len(backgrounds)} screenshots with platforms to paste onto")

    if DST.exists():
        shutil.rmtree(DST)
    lists = {}
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True)
        (DST / "labels" / split).mkdir(parents=True)
        lists[split] = [l for l in (PREV / f"{split}.txt").read_text().splitlines() if l.strip()]

    pasted = 0
    for k in range(count):
        bg, rows = backgrounds[k % len(backgrounds)]
        img = cv2.imread(str(bg))
        H, W = img.shape[:2]
        boxes = [(int(r[0]), ((float(r[1]) - float(r[3]) / 2) * W, (float(r[2]) - float(r[4]) / 2) * H,
                              (float(r[1]) + float(r[3]) / 2) * W, (float(r[2]) + float(r[4]) / 2) * H))
                 for r in rows]
        floors = [(b[0], b[2], b[1] + 10) for c, b in boxes if c == plat and b[2] - b[0] > 40]
        if not floors:
            continue
        taken = [b for c, b in boxes if c in remap and old[c] not in ("platform", "climbable")]
        taken += list(UI_MASKS) + [(0, 730, W, H), (0, 0, W, 40)]
        added, last = [], None
        for _ in range(random.randint(*PER_IMAGE)):
            g = random.choices(groups, weights)[0]
            it = random.choice(items[g])
            if random.random() < 0.5 and g != "meso":
                it = cv2.flip(it, 1)
            h, w = it.shape[:2]
            for _try in range(15):
                if last and random.random() < CLUSTER:
                    x = int(last[0] + random.choice((-1, 1)) * random.uniform(w * 0.9, w * 2.2))
                    y = int(last[1] - h + random.randint(-1, 2))
                    fl = (x, last[1])
                elif random.random() < AIR:
                    fx0, fx1, surf = random.choice(floors)
                    x = int(random.uniform(fx0, max(fx0 + 1, fx1 - w)))
                    y = int(surf - h - random.randint(15, 60))
                    fl = None
                else:
                    fx0, fx1, surf = random.choice(floors)
                    x = int(random.uniform(fx0, max(fx0 + 1, fx1 - w)))
                    y = int(surf - h + random.randint(-1, 2))
                    fl = (x, surf)
                box = (x, y, x + w, y + h)
                if any(overlaps(box, t, pad=1) for t in taken):
                    continue
                vis = paste(img, it, x, y)
                if vis:
                    taken.append(box)
                    added.append(vis)
                    last = fl or last
                break
        if not added:
            continue
        pasted += len(added)
        split = "val" if k % 10 == 9 else "train"
        stem = f"synth11_{k:04d}"
        out = DST / "images" / split / f"{stem}.png"
        cv2.imwrite(str(out), img)
        lines = [f"{remap[c]} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} "
                 f"{(b[3] - b[1]) / H:.6f}" for c, b in boxes if c in remap]
        lines += [f"{item} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} "
                  f"{(b[3] - b[1]) / H:.6f}" for b in added]
        (DST / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        lists[split].append(out.resolve().as_posix())
        if k % 300 == 299:
            print(f"  {k + 1}/{count} frames", flush=True)

    for split, keep in lists.items():
        random.shuffle(keep)
        (DST / f"{split}.txt").write_text("\n".join(keep) + "\n")
    body = "\n".join(f"  {i}: {c}" for i, c in enumerate(new))
    (DST / "maple11.yaml").write_text(f"path: {DST.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n{body}\n")
    print(f"{pasted} drops pasted; {len(lists['train'])} train + {len(lists['val'])} val -> {DST / 'maple11.yaml'}")


if __name__ == "__main__":
    main()
