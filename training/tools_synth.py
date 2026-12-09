"""Synthetic training screenshots: paste monster sprites (ripped from the game files, same
scale as the game) onto real labelled screenshots. The background's own labels stay valid
and every pasted monster gets an exact box - lots of examples of monsters we've never met.

Usage: python training/tools_synth.py [count]          (default 600; writes dataset/*/synth_*.png)

Placement: mostly standing on a labelled platform top (or the character's floor), else
anywhere in the play area; random facing; now and then faded (fog drifting over it) or cut
by the screen edge. Pastes never cover labelled things or the UI.
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detect import UI_MASKS
from label_tool import read_classes, write_classes

SPRITES = ROOT / "templates" / "sprites"
DATA = ROOT / "dataset"
FOLDER_CLASS = {"slimes": "slime"}            # sprite folder -> class name where they differ
BOOST = {"stump": 3, "dark_stump": 3, "green_mushroom": 3}   # monsters of the map we're on now
PER_IMAGE = (2, 5)
FLOOR_SHARE = 0.75


def load_sprites():
    out = {}
    for d in sorted(p for p in SPRITES.iterdir() if p.is_dir()):
        poses = []
        for f in sorted(d.glob("*.png")):
            s = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if s is not None and s.ndim == 3 and s.shape[2] == 4 and s.shape[0] >= 20:
                poses.append(s)
        if poses:
            out[FOLDER_CLASS.get(d.name, d.name)] = poses
    return out


ITEMS = ROOT / "templates" / "items"
ITEMS_PER_IMAGE = (1, 3)


def load_items():
    """Loot cut-outs (templates/items/<name>.png + <name>_mask.png) as RGBA images. Pasted as
    "item": a shell on the ground looks like its snail, and the model swung at loot."""
    out = []
    for f in sorted(ITEMS.glob("*.png")):
        if f.stem.endswith("_mask"):
            continue
        m = ITEMS / f"{f.stem}_mask.png"
        img = cv2.imread(str(f))
        mask = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) if m.exists() else None
        if img is not None and mask is not None:
            out.append(np.dstack([img, mask]))
    return out


def read_labels(img_path):
    lab = DATA / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    if not lab.exists():
        return None
    out = []
    for line in lab.read_text().splitlines():
        if line.strip():
            c, x, y, w, h = line.split()
            out.append((int(c), float(x), float(y), float(w), float(h)))
    return out


def overlaps(a, b, pad=4):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def paste(img, sprite, x, y, fade=1.0):
    """Alpha-blend sprite with its top-left at (x, y); clipped at the frame edges.
    Returns the visible box (x0, y0, x1, y1) of the sprite's own pixels, or None."""
    H, W = img.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (s[..., 3:].astype(np.float32) / 255.0) * fade
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (s[..., :3] * a + roi * (1 - a)).astype(np.uint8)
    ys, xs = np.nonzero(s[..., 3] > 128)
    if len(xs) < 80:
        return None
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    random.seed(1)
    sprites = load_sprites()
    classes = read_classes()
    for name in sprites:
        if name not in classes:
            classes.append(name)
    write_classes(classes)
    items = load_items()
    item_cls = classes.index("item")
    print(f"{len(items)} loot images")
    weights = {n: BOOST.get(n, 1) for n in sprites}
    names = list(sprites)
    print(f"{len(sprites)} monsters, {sum(len(v) for v in sprites.values())} poses; classes now {len(classes)}")

    backgrounds = []
    for split in ("train", "val"):
        for p in sorted((DATA / "images" / split).glob("*.png")):
            labels = None if p.stem.startswith("synth_") else read_labels(p)
            # only fully labelled ones (platforms too), or the new-map ones (monsters labelled)
            if labels is not None and (p.stem.startswith("perion")
                                       or any(classes[c] == "platform" for c, *_ in labels)):
                backgrounds.append((split, p))
    random.shuffle(backgrounds)
    print(f"{len(backgrounds)} labelled screenshots to paste onto")

    made = {}
    for k in range(count):
        split, bg = backgrounds[k % len(backgrounds)]
        img = cv2.imread(str(bg))
        H, W = img.shape[:2]
        labels = read_labels(bg)
        boxes = [((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H) for c, x, y, w, h in labels]
        floors = [(b[0], b[2], b[1] + 10) for (c, *_), b in zip(labels, boxes) if classes[c] == "platform"]
        floors += [(b[0] - 150, b[2] + 150, b[3] - 2) for (c, *_), b in zip(labels, boxes) if classes[c] == "player"]
        taken = [b for (c, *_), b in zip(labels, boxes) if classes[c] not in ("platform",)]
        taken += [(x0, y0, x1, y1) for x0, y0, x1, y1 in UI_MASKS] + [(0, 730, W, H), (0, 0, W, 40)]
        new = []
        for _ in range(random.randint(*PER_IMAGE)):
            name = random.choices(names, [weights[n] for n in names])[0]
            s = random.choice(sprites[name])
            if random.random() < 0.5:
                s = cv2.flip(s, 1)
            h, w = s.shape[:2]
            for _try in range(20):
                if floors and random.random() < FLOOR_SHARE:
                    fx0, fx1, surf = random.choice(floors)
                    x = int(random.uniform(fx0, max(fx0 + 1, fx1 - w)))
                    y = int(surf - h + random.randint(0, 3))       # feet on the floor
                else:
                    x, y = random.randint(-w // 3, W - 2 * w // 3), random.randint(60, 700 - h)
                box = (x, y, x + w, y + h)
                if any(overlaps(box, t) for t in taken):
                    continue
                fade = random.uniform(0.55, 0.85) if random.random() < 0.12 else 1.0
                vis = paste(img, s, x, y, fade)
                if vis:
                    taken.append(box)
                    new.append((classes.index(name), vis))
                    made[name] = made.get(name, 0) + 1
                break
        # loot lying on the floor (drops land on platform tops)
        for _ in range(random.randint(*ITEMS_PER_IMAGE) if items and floors else 0):
            it = random.choice(items)
            h, w = it.shape[:2]
            for _try in range(15):
                fx0, fx1, surf = random.choice(floors)
                x = int(random.uniform(fx0, max(fx0 + 1, fx1 - w)))
                y = int(surf - h + random.randint(-1, 2))
                box = (x, y, x + w, y + h)
                if any(overlaps(box, t, pad=1) for t in taken):
                    continue
                vis = paste(img, it, x, y)
                if vis:
                    taken.append(box)
                    new.append((item_cls, vis))
                    made["(loot)"] = made.get("(loot)", 0) + 1
                break
        out_split = "val" if k % 10 == 9 else "train"
        stem = f"synth_{k:04d}"
        cv2.imwrite(str(DATA / "images" / out_split / f"{stem}.png"), img)
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in labels]
        lines += [f"{c} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} "
                  f"{(b[3] - b[1]) / H:.6f}" for c, b in new]
        (DATA / "labels" / out_split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    print(f"made {count} screenshots; pasted: {dict(sorted(made.items()))}")


if __name__ == "__main__":
    main()
