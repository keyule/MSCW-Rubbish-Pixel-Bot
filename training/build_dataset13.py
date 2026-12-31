"""Build dataset13: maple13a -> maple14, for monsters just hit, and the pigs east of Henesys.

    python training/build_dataset13.py

A monster that is hit shows its "hit1" picture from the game data (a pig turns to face you with
wide white eyes). maple13a saw 0-10% of hit pigs at the bot's 50%, and 57% of all hit monsters
against 78% of walking ones: hit pictures were only one pose in eight when sprites were pasted.

- Your frames from Fix detections named after pigs (review_pig+ribbon_pig_*): their split is kept,
  the val ones are never trained on or pasted onto. Only pigs, players and drops are kept as labels
  (the Christmas reindeer there aren't targets), and your character is boxed where you didn't.
- The same train frames with more pigs pasted on, half of them hit, with damage numbers over them.
  Now and then a dying pig (die1) without a label: a corpse is no target.
- Labelled frames of other maps with any monster pasted on, nearly half of them hit.
- Real frames of the older sets, so nothing is forgotten.
Writes dataset13/{images,labels}/{train,val}, dataset13/{train,val}.txt, dataset13/maple13.yaml
and two sheets to check by eye: logs/dataset13_review.png (labels) and dataset13_players.png (the
characters filled in).
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import random
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import screenpos
from build_dataset10 import link, names
from capture import find_minimap
from detect import UI_MASKS
from tools_synth import load_items, overlaps, paste
from train import MONSTER_ONLY_PREFIXES

ROOT = Path(__file__).resolve().parents[1]
SRC, DST, SPR = ROOT / "dataset", ROOT / "dataset13", ROOT / "templates" / "wz_sprites"
MODEL = ROOT / "runs/detect/runs/maple13a/weights/best.pt"
PIGS = ("pig", "ribbon_pig")
REPEAT = 3                    # your frames weigh this many times as much as an old one
PIG_SYNTH, OTHER_SYNTH = 450, 900
OLD = {"dataset": (900, 100), "dataset11": (500, 50), "dataset12": (300, 10)}   # older frames: train, val
rng = random.Random(13)
POOL, SAVING = ThreadPoolExecutor(6), []


def rgba(im):
    return im if im is not None and im.ndim == 3 and im.shape[2] == 4 and min(im.shape[:2]) >= 16 else None


def poses(kind):
    """(hit pictures, the others) of a monster."""
    hit, other = [], []
    for f in sorted((SPR / kind).glob("*.png")):
        im = rgba(cv2.imread(str(f), cv2.IMREAD_UNCHANGED))
        if im is not None:
            (hit if f.stem.startswith("hit") else other).append(im)
    return hit, other


def dying():
    """The pigs' death pictures, straight from the game data (wz_sprites.py leaves them out)."""
    import wz_sprites
    import wzread
    wz = wzread.WzFile(str(wz_sprites.DATA / "Mob" / "_Canvas" / "_Canvas_000.wz"))
    ids = {k: wz_sprites.class_name(n) for k, n in wz_sprites.mob_names().items()}
    out = []
    for img in wz.names():
        if ids.get(int(img.split(".")[0])) in PIGS:
            for c in wz.image(img).get("die1", {}).values():
                if isinstance(c, tuple) and c[0] == "canvas" and len(c) == 7:
                    im = wzread.decode_canvas(wz.data, c)
                    if im is not None:
                        out.append(cv2.cvtColor(im, cv2.COLOR_RGBA2BGRA))
    return out


DIGITS = {int(f.stem[-1]): cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
          for f in (ROOT / "templates" / "dmg_digits" / "dealt").glob("NoCri1_[0-9].png")}


def damage(img, box):
    """The game's damage number over a monster's head, sometimes covering part of it."""
    ds = [DIGITS[int(c)] for c in str(rng.randint(3, 160))]
    x = int((box[0] + box[2]) / 2 - sum(d.shape[1] - 4 for d in ds) / 2 + rng.randint(-14, 14))
    y = int(box[1] - ds[0].shape[0] + rng.randint(-24, 20))
    for d in ds:
        paste(img, d, x, y, rng.uniform(0.7, 1.0))
        x += d.shape[1] - 4


def read(lab, cls, W, H):
    out = []
    for line in lab.read_text().splitlines():
        if line.strip():
            c, x, y, w, h = line.split()
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            out.append((cls[int(c)], (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return out


def same(a, b):
    """Whether two boxes are around the same thing (not just touching)."""
    both = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((q[2] - q[0]) * (q[3] - q[1]) for q in (a, b))
    return both > 0.6 * area


def by_name_tag(img, tag):
    """Your character's box, from the name tag under its feet (as big as the boxes drawn by hand), or None."""
    tr = screenpos.Tracker.__new__(screenpos.Tracker)
    tr.tag, tr.last_tag, tr.v = tag, None, SimpleNamespace(minimap=find_minimap(img[..., ::-1]))
    at = None if tag is None else tr._find_tag(np.ascontiguousarray(img[..., ::-1]))
    return at and (at[0] - 23.5, at[1] - 65, at[0] + 23.5, at[1] + 2.5)


def size(png):
    """(H, W) of a PNG, from its header."""
    with open(png, "rb") as f:
        b = f.read(24)
    return int.from_bytes(b[20:24], "big"), int.from_bytes(b[16:20], "big")


def write(split, stem, img, labels, cls):
    """img: the picture, or the path of one to link."""
    ip = DST / "images" / split / f"{stem}.png"
    if isinstance(img, Path):
        link(img, ip)
        H, W = size(img)
    else:
        H, W = img.shape[:2]
        SAVING.append(POOL.submit(cv2.imwrite, str(ip), img, [cv2.IMWRITE_PNG_COMPRESSION, 1]))
        if len(SAVING) > 60:                 # (not all pictures in memory at once)
            SAVING.pop(0).result()
    (DST / "labels" / split / f"{stem}.txt").write_text("".join(
        f"{cls.index(n)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n"
        for n, (x0, y0, x1, y1) in labels))
    return ip.resolve().as_posix()


def add(img, labels, floors, kinds, spr, n, hit_share, corpses=(), items=()):
    """Paste n monsters of kinds() standing on floors [(x0, x1, y)]; returns the new labels."""
    H, W = img.shape[:2]
    taken = [b for _, b in labels] + list(UI_MASKS) + [(0, 730, W, H), (0, 0, W, 40)]
    new, todo = list(labels), []
    for _ in range(n):
        kind = kinds()
        hit, other = spr[kind]
        is_hit = bool(hit) and (not other or rng.random() < hit_share)
        todo.append((kind, rng.choice(hit if is_hit else other), is_hit))
    if corpses and rng.random() < 0.4:
        todo.append((None, rng.choice(corpses), False))
    todo += [("item", rng.choice(items), False) for _ in range(rng.randint(0, 2) if items else 0)]
    for kind, s, is_hit in todo:
        if rng.random() < 0.5:
            s = cv2.flip(s, 1)
        h, w = s.shape[:2]
        for _try in range(20):
            if floors and rng.random() < 0.85:
                fx0, fx1, y = rng.choice(floors)
                x, y = int(rng.uniform(fx0, max(fx0 + 1, fx1 - w))), int(y - h + rng.randint(-1, 3))
            else:
                x, y = rng.randint(-w // 3, W - 2 * w // 3), rng.randint(60, max(61, 700 - h))
            box = (x, y, x + w, y + h)
            # (monsters often stand half behind one another: let the pasted ones touch)
            if any(overlaps(box, t, pad=0 if kind in PIGS else 4) for t in taken):
                continue
            faded = kind is None or rng.random() < 0.06
            vis = paste(img, s, x, y, rng.uniform(0.35, 0.8) if faded else 1.0)
            if vis:
                inset = 6 if kind in PIGS else 0
                taken.append((x + inset, y, x + w - inset, y + h))
                if kind:
                    new.append((kind, vis))
                if is_hit and rng.random() < 0.7:
                    damage(img, vis)
            break
    return new


def main():
    from ultralytics import YOLO
    old_cls, cls = names(SRC / "maple.yaml"), names(ROOT / "dataset12" / "maple12.yaml")
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "val"):
        for d in ("images", "labels"):
            (DST / d / split).mkdir(parents=True)
    lists, count, sheet = {"train": [], "val": []}, Counter(), []
    spr = {c: poses(c) for c in cls if (SPR / c).exists()}
    spr = {c: p for c, p in spr.items() if p[0] or p[1]}
    corpses, items, model = dying(), load_items(), YOLO(str(MODEL))
    print(f"{len(spr)} monsters with sprites, {sum(bool(p[0]) for p in spr.values())} with a hit picture; "
          f"{len(corpses)} pictures of dying pigs")

    # ---- your pig frames
    mine, filled, tag = [], [], screenpos._tag_template()
    for split in ("train", "val"):
        for lab in sorted((SRC / "labels" / split).glob("review_pig+*.txt")):
            ip = SRC / "images" / split / f"{lab.stem}.png"
            img = cv2.imread(str(ip))
            H, W = img.shape[:2]
            labels = [(n, b) for n, b in read(lab, old_cls, W, H) if n in PIGS + ("player", "item")]
            r = model.predict(img, imgsz=960, conf=0.6, verbose=False)[0]
            you = by_name_tag(img, tag)
            if you and not any(n == "player" and same(you, b) for n, b in labels):
                labels.append(("player", you))
                count["your character filled in"] += 1
                filled.append((img, you))
            for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
                if r.names[int(c)] in PIGS and not any(same(b, q) for _, q in labels):
                    count["pigs maybe not boxed"] += 1
                    print(f"  look again: a pig without a box at {int(b[0])},{int(b[1])} in {split}/{ip.name}?")
            for k in range(REPEAT if split == "train" else 1):
                lists[split].append(write(split, f"{lab.stem}_{k}", ip, labels, cls))
            count[f"yours {split}"] += 1
            count.update(f"{n} in {split}" for n, _ in labels)
            if split == "train":
                mine.append((lab.stem, img, labels))
            if len(sheet) < 4:
                sheet.append((img, labels))
    if not mine:
        raise SystemExit("no labelled pig frames yet (Advanced > Fix detections)")

    # ---- more pigs on them
    for k in range(PIG_SYNTH):
        stem, img, labels = mine[k % len(mine)]
        img = img.copy()
        feet = [(b[0] - 260, b[2] + 260, b[3]) for n, b in labels if n in PIGS + ("player",)]
        labels = add(img, labels, feet, lambda: rng.choice(PIGS) if rng.random() < 0.8 else rng.choice(list(spr)), spr,
                     rng.randint(3, 7), 0.5, corpses)
        lists["train"].append(write("train", f"{stem}_s{k:04d}", img, labels, cls))
        if k in (0, 1, 2, 3):
            sheet.append((img, labels))

    # ---- any monster on the other maps' frames, and those frames themselves
    share = [(3 if c in PIGS else 1) for c in spr]
    for split in ("train", "val"):
        real = []
        for lab in sorted((SRC / "labels" / split).glob("*.txt")):
            ip = SRC / "images" / split / f"{lab.stem}.png"
            if lab.stem.startswith(("review_pig+", "review_exc_", "synth_")) or not ip.exists():
                continue
            rows = [l.split()[0] for l in lab.read_text().splitlines() if l.strip()]
            floor = str(old_cls.index("platform")) in rows
            if floor or lab.stem.startswith(MONSTER_ONLY_PREFIXES + ("review_",)):
                real.append((ip, lab, floor))
        for ip, lab, _ in rng.sample(real, min(OLD["dataset"][split == "val"], len(real))):
            H, W = size(ip)
            labels = [(n, b) for n, b in read(lab, old_cls, W, H) if n in cls]
            lists[split].append(write(split, f"old_{lab.stem}", ip, labels, cls))
            count[f"older real {split}"] += 1
        floored = [(ip, lab) for ip, lab, floor in real if floor]
        for k in range(OTHER_SYNTH if split == "train" else OTHER_SYNTH // 12):
            ip, lab = rng.choice(floored)
            img = cv2.imread(str(ip))
            H, W = img.shape[:2]
            every = read(lab, old_cls, W, H)
            labels = [(n, b) for n, b in every if n in cls]
            floors = [(b[0], b[2], b[1] + 10) for n, b in every if n == "platform"]
            labels = add(img, labels, floors, lambda: rng.choices(list(spr), share)[0], spr, rng.randint(2, 6), 0.45,
                         items=items)
            lists[split].append(write(split, f"hit_{k:04d}", img, labels, cls))
            if split == "train" and k < 4:
                sheet.append((img, labels))

    # ---- frames of the two sets before this one (same classes): drops, fog, the character
    for d in ("dataset11", "dataset12"):
        for split in ("train", "val"):
            have = [l.strip() for l in open(ROOT / d / f"{split}.txt") if f"/{d}/" in l and Path(l.strip()).exists()]
            lists[split] += rng.sample(have, min(OLD[d][split == "val"], len(have)))

    if not all(s.result() for s in SAVING):
        raise SystemExit("a picture couldn't be saved (disk full?)")
    for split, keep in lists.items():
        rng.shuffle(keep)
        (DST / f"{split}.txt").write_text("\n".join(keep) + "\n")
    (DST / "maple13.yaml").write_text(f"path: {DST.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n"
                                      + "".join(f"  {i}: {c}\n" for i, c in enumerate(cls)))
    tiles = []
    for img, labels in sheet[:12]:
        v = img.copy()
        for n, (x0, y0, x1, y1) in labels:
            cv2.rectangle(v, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 2)
            cv2.putText(v, n, (int(x0), max(12, int(y0) - 3)), 0, 0.6, (0, 255, 0), 2)
        tiles.append(cv2.resize(v, (690, 403), interpolation=cv2.INTER_AREA))
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
    cv2.imwrite(str(ROOT / "logs" / "dataset13_review.png"),
                np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    cut = [cv2.resize(i[max(0, int(b[1]) - 30):int(b[3]) + 30, max(0, int(b[0]) - 30):int(b[2]) + 30], (120, 140))
           for i, b in filled[:48]]
    if cut:
        cut += [np.zeros_like(cut[0])] * (-len(cut) % 12)
        cv2.imwrite(str(ROOT / "logs" / "dataset13_players.png"),
                    np.vstack([np.hstack(cut[i:i + 12]) for i in range(0, len(cut), 12)]))
    print(", ".join(f"{k}: {v}" for k, v in sorted(count.items())))
    print(f"train {len(lists['train'])}, val {len(lists['val'])} -> {DST / 'maple13.yaml'}")


if __name__ == "__main__":
    main()
