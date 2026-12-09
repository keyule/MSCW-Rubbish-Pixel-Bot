"""Build dataset9 for the maple9 detector: monsters + player + item, no platform / climbable.

    python training/build_dataset9.py [synthetic count]       (default 2400)

- Real screenshots: the frames maple8 trained on (fully labelled, or monster-only maps), hard-
  linked from dataset/ (no copies), labels rewritten to the new class list without platform
  and climbable (the bot gets floors and ropes from the game data now).
- Synthetic screenshots: game sprites (templates/wz_sprites, from wz_sprites.py) pasted onto
  real frames, standing on their labelled platforms; monsters new to the model are pasted
  more often (they have no real examples yet), plus loot as "item".
- Classes: player, item, the 25 monsters maple8 knows, and the Victoria Island field monsters
  from the map spawn data that have game sprites (no bosses).
Writes dataset9/{images,labels}/{train,val}, dataset9/{train,val}.txt and dataset9/maple9.yaml.
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import glob
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "dataset"
DST = ROOT / "dataset9"
WZS = ROOT / "templates" / "wz_sprites"
sys.path.insert(0, str(ROOT))
from detect import UI_MASKS
from tools_synth import load_items, overlaps, paste
from train import MONSTER_ONLY_PREFIXES

DROP = {"platform", "climbable"}
NEW_WEIGHT = 4          # new monsters are pasted this many times as often as known ones
PER_IMAGE = (2, 5)
FLOOR_SHARE = 0.8


def old_classes():
    names = {}
    for line in (SRC / "maple.yaml").read_text().split("names:", 1)[1].splitlines():
        m = re.match(r"\s*(\d+):\s*(\S+)", line)
        if m:
            names[int(m.group(1))] = m.group(2)
    return [names[i] for i in sorted(names)]


def victoria_monsters():
    """Monster class names spawning on Victoria Island maps (ids 01xxxxxxx), commonest first,
    that have game sprites; bosses (ids 700000+) left out."""
    cnt, names = Counter(), {}
    for f in glob.glob(str(ROOT / "layouts" / "wz" / "01*.json")):
        for sp in json.load(open(f))["spawns"]:
            if sp["mob"] < 700000:
                cnt[sp["mob"]] += 1
                names[sp["mob"]] = sp["name"]
    from wz_sprites import class_name
    have = {p.name for p in WZS.iterdir() if p.is_dir()}
    return [class_name(names[m]) for m, _ in cnt.most_common() if class_name(names[m]) in have]


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
    random.seed(9)
    old = old_classes()
    known = [c for c in old if c not in DROP and c not in ("player", "item")]
    new = [c for c in victoria_monsters() if c not in known]
    classes = ["player", "item"] + known + new
    remap = {i: classes.index(c) for i, c in enumerate(old) if c in classes}
    plat = old.index("platform")
    print(f"{len(classes)} classes: player, item, {len(known)} known monsters, {len(new)} new: {', '.join(new)}")

    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True)
        (DST / "labels" / split).mkdir(parents=True)

    # ---- real frames (the same selection maple8 trained on)
    lists = {"train": [], "val": []}
    backgrounds = []
    for split in ("train", "val"):
        for img in sorted((SRC / "images" / split).glob("*.png")):
            lab = SRC / "labels" / split / (img.stem + ".txt")
            if not lab.exists():
                continue
            rows = [l.split() for l in lab.read_text().splitlines() if l.strip()]
            has_plat = any(int(r[0]) == plat for r in rows)
            if not (img.stem.startswith(MONSTER_ONLY_PREFIXES) or has_plat):
                continue
            out = DST / "images" / split / img.name
            try:
                os.link(img, out)
            except OSError:
                shutil.copy2(img, out)
            keep = [f"{remap[int(r[0])]} {' '.join(r[1:])}" for r in rows if int(r[0]) in remap]
            (DST / "labels" / split / (img.stem + ".txt")).write_text("\n".join(keep) + "\n")
            lists[split].append(out.resolve().as_posix())
            if has_plat:
                backgrounds.append((img, rows))
    print(f"real frames: {len(lists['train'])} train + {len(lists['val'])} val; "
          f"{len(backgrounds)} with platforms to paste onto")

    # ---- synthetic frames with the game's own sprites
    sprites = {}
    for c in known + new:
        poses = []
        for f in sorted((WZS / c).glob("*.png")) if (WZS / c).exists() else []:
            s = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if s is not None and s.ndim == 3 and s.shape[2] == 4 and s.shape[0] >= 16 and s.shape[1] >= 16:
                poses.append(s)
        if poses:
            sprites[c] = poses
    names = list(sprites)
    weights = [NEW_WEIGHT if n in new else 1 for n in names]
    items = load_items()
    made = Counter()
    random.shuffle(backgrounds)
    for k in range(count):
        bg, rows = backgrounds[k % len(backgrounds)]
        img = cv2.imread(str(bg))
        H, W = img.shape[:2]
        boxes = [(int(r[0]), ((float(r[1]) - float(r[3]) / 2) * W, (float(r[2]) - float(r[4]) / 2) * H,
                              (float(r[1]) + float(r[3]) / 2) * W, (float(r[2]) + float(r[4]) / 2) * H)) for r in rows]
        floors = [(b[0], b[2], b[1] + 10) for c, b in boxes if c == plat]
        taken = [b for c, b in boxes if old[c] not in DROP]
        taken += list(UI_MASKS) + [(0, 730, W, H), (0, 0, W, 40)]
        added = []
        for _ in range(random.randint(*PER_IMAGE)):
            name = random.choices(names, weights)[0]
            s = random.choice(sprites[name])
            if random.random() < 0.5:
                s = cv2.flip(s, 1)
            h, w = s.shape[:2]
            for _try in range(20):
                if floors and random.random() < FLOOR_SHARE:
                    fx0, fx1, surf = random.choice(floors)
                    x = int(random.uniform(fx0, max(fx0 + 1, fx1 - w)))
                    y = int(surf - h + random.randint(0, 3))
                else:
                    x, y = random.randint(-w // 3, W - 2 * w // 3), random.randint(60, max(61, 700 - h))
                box = (x, y, x + w, y + h)
                if any(overlaps(box, t) for t in taken):
                    continue
                vis = paste(img, s, x, y, random.uniform(0.55, 0.85) if random.random() < 0.1 else 1.0)
                if vis:
                    taken.append(box)
                    added.append((classes.index(name), vis))
                    made[name] += 1
                break
        for _ in range(random.randint(0, 2) if items and floors else 0):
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
                    added.append((classes.index("item"), vis))
                    made["(loot)"] += 1
                break
        split = "val" if k % 10 == 9 else "train"
        stem = f"synth9_{k:04d}"
        out = DST / "images" / split / f"{stem}.png"
        cv2.imwrite(str(out), img)
        lines = [f"{remap[c]} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} "
                 f"{(b[3] - b[1]) / H:.6f}" for c, b in boxes if c in remap]
        lines += [f"{c} {(b[0] + b[2]) / 2 / W:.6f} {(b[1] + b[3]) / 2 / H:.6f} {(b[2] - b[0]) / W:.6f} "
                  f"{(b[3] - b[1]) / H:.6f}" for c, b in added]
        (DST / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        lists[split].append(out.resolve().as_posix())
        if k % 200 == 199:
            print(f"  {k + 1}/{count} synthetic frames", flush=True)

    for split in ("train", "val"):
        (DST / f"{split}.txt").write_text("\n".join(lists[split]) + "\n")
    yaml = [f"path: {DST.as_posix()}", "train: train.txt", "val: val.txt", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (DST / "maple9.yaml").write_text("\n".join(yaml) + "\n")
    print(f"synthetic: {count} frames, pasted {sum(made.values())}: {dict(sorted(made.items()))}")
    print(f"total: {len(lists['train'])} train + {len(lists['val'])} val -> {DST / 'maple9.yaml'}")


if __name__ == "__main__":
    main()
