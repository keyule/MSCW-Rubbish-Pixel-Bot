"""Auto-label Perion screenshots for training: stumps / dark stumps by template matching
(templates/perion, bootstrapped with more poses from confident matches), the class by colour
(stumps are saturated brown, dark stumps grey), everything else from the current model.

Usage: python tools_autolabel_stumps.py <list.json of screenshot paths> [--write]
Without --write it only prints counts; with it, writes dataset/images|labels (prefix perion_).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from detect import UI_MASKS
from label_tool import read_classes

TPL = ROOT / "templates" / "perion"
THR1, THR2, KEEP = 0.62, 0.62, 0.78
DARK_MAX_SAT = 100                  # median HSV saturation: stump ~159, dark stump ~48
PAD = 3
NL = chr(10)


SPRITES = ROOT / "templates" / "sprites"
SPRITE_THR = 0.80            # masked match: only the sprite's own pixels count (0.98 on a real stump)


MATCH_CLASSES = ("stump", "dark_stump", "green_mushroom")    # monsters seen around Perion


def sprite_templates(classes=MATCH_CLASSES):
    """Sprite poses ripped from the game files (templates/sprites/<class>/NN.png: transparent
    background, same scale as the game) as (name, BGR, mask), both facings. Stump and dark
    stump share their shapes, so both count as "stump" here and colour decides later."""
    out = []
    for cls in classes:
        for p in sorted((SPRITES / cls).glob("*.png")):
            s = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if s is None or s.shape[0] < 20:
                continue
            name = "stump" if "stump" in cls else {"slimes": "slime"}.get(cls, cls)
            for t in (s, cv2.flip(s, 1)):
                out.append((name, np.ascontiguousarray(t[..., :3]), ((t[..., 3] > 128) * 255).astype(np.uint8)))
    return out


def sprite_matches(img, sprites, thr=SPRITE_THR):
    hits = []
    for name, t, m in sprites:
        r = np.nan_to_num(cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED, mask=m), nan=-1, posinf=-1)
        ys, xs = np.where(r >= thr)
        hits += [(float(r[y, x]), int(x), int(y), t.shape[1], t.shape[0], name) for y, x in zip(ys, xs)]
    hits.sort(reverse=True)
    out = []
    for h in hits:
        if all(abs((h[1] + h[3] / 2) - (o[1] + o[3] / 2)) > 22 or abs((h[2] + h[4] / 2) - (o[2] + o[4] / 2)) > 20
               for o in out):
            out.append(h)
    return out


def matches(img, templates, thr):
    """templates: [(class name, image)] -> [(score, x, y, w, h, name)], overlaps removed."""
    hits = []
    for name, t in templates:
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.where(r >= thr)
        hits += [(float(r[y, x]), int(x), int(y), t.shape[1], t.shape[0], name) for y, x in zip(ys, xs)]
    hits.sort(reverse=True)
    out = []
    for h in hits:
        if all(abs(h[1] - o[1]) > 25 or abs(h[2] - o[2]) > 22 for o in out):
            out.append(h)
    return out


def in_ui(x, y):
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in UI_MASKS) or y > 730


def main():
    files = json.load(open(sys.argv[1]))
    imgs = [cv2.imread(f) for f in files]
    named = [(p.stem, cv2.imread(str(p))) for p in sorted(TPL.glob("*.png"))]
    templates = named + [(n, cv2.flip(t, 1)) for n, t in named]
    base = [t for n, t in named if "stump" in n]
    # bootstrap: more poses (walking, turned, hit) from confident matches
    extra = []
    # fog drifting over a stump washes it out, and a washed-out template matches plain rock
    # everywhere (8688 "dark stumps"): only clear, high-contrast poses become templates
    min_std = 0.8 * min(cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).std() for t in base)
    for img in imgs:
        for s, x, y, w, h, name in matches(img, templates, THR1):
            if "stump" in name and s >= KEEP and not in_ui(x, y):
                crop = img[y:y + h, x:x + w]
                if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < min_std:
                    continue
                if all(cv2.matchTemplate(crop, e[:crop.shape[0], :crop.shape[1]],
                                         cv2.TM_CCOEFF_NORMED).max() < 0.9 for e in extra):
                    extra.append(crop.copy())
    if "--bootstrap" not in sys.argv:          # off: extra poses matched rock texture everywhere
        extra = []
    templates += [("stump", e) for e in extra[:20]]
    match = MATCH_CLASSES
    if "--match" in sys.argv:
        match = tuple(sys.argv[sys.argv.index("--match") + 1].split(","))
    sprites = sprite_templates(match)
    have = {n for n, _, _ in sprites}
    templates = [(n, t) for n, t in templates if not ("stump" in n and "stump" in have) and n not in have]
    print(f"{len(sprites)} sprite poses, {len(templates)} plain templates")

    classes = read_classes()
    S, D = classes.index("stump"), classes.index("dark_stump")
    from ultralytics import YOLO
    from hunt import pick_weights
    weights = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else         str(pick_weights(ROOT / "runs" / "detect" / "runs"))
    model = YOLO(weights)
    print("pre-labels from", weights)
    sprite_sizes = {(n, t.shape[1], t.shape[0]) for n, t, _ in sprites}
    out_rows = []
    for k, (f, img) in enumerate(zip(files, imgs)):
        boxes = []
        hits = sprite_matches(img, sprites) + matches(img, templates, THR2)
        for s, x, y, w, h, name in hits:
            if in_ui(x + w // 2, y + h // 2):
                continue
            if "stump" in name:
                sat = np.median(cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV)[..., 1])
                c = D if sat < DARK_MAX_SAT else S
            else:
                c = classes.index(name)
            pad = 0 if (name, w, h) in sprite_sizes else PAD      # sprites are the whole monster
            boxes.append([c, x - pad, y - pad, x + w + pad, y + h + pad])
        sprite_boxes = [b for b in boxes]
        res = model.predict(img, imgsz=960, conf=0.4, device="cpu", verbose=False)[0]
        for (x0, y0, x1, y1), c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist()):
            name = model.names[int(c)]
            # maple6 and older called Shrooms "orange_mushroom" (the real Orange Mushroom is a
            # different monster, white body + spotted cap)
            if name == "orange_mushroom" and "shroom" in classes and "shroom" not in model.names.values():
                name = "shroom"
            if name not in ("player", "climbable", "platform", "item") and sprite_boxes:
                # a sprite match of a monster here wins (exact shape), the model's guess goes
                if any(not (x1 < b[1] or x0 > b[3] or y1 < b[2] or y0 > b[4]) for b in sprite_boxes):
                    continue
            boxes.append([classes.index(name), x0, y0, x1, y1])
        out_rows.append({"file": f, "split": "val" if k % 5 == 4 else "train", "boxes": boxes})
    Path(sys.argv[1]).with_suffix(".labels.json").write_text(json.dumps(out_rows))
    n = {}
    for r in out_rows:
        for b in r["boxes"]:
            n[classes[b[0]]] = n.get(classes[b[0]], 0) + 1
    print("labels:", n)


def write(labels_json, drop=()):
    """Copy screenshots + YOLO labels into dataset/ (prefix = source folder name)."""
    rows = json.loads(Path(labels_json).read_text())
    data = ROOT / "dataset"
    n = 0
    for k, r in enumerate(rows):
        if k in drop:
            continue
        src = Path(r["file"])
        img = cv2.imread(str(src))
        H, W = img.shape[:2]
        name = f"{src.parent.name}_{src.stem}"
        lines = []
        for c, x0, y0, x1, y1 in r["boxes"]:
            x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
            if x1 - x0 >= 3 and y1 - y0 >= 3:
                lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (data / "images" / r["split"]).mkdir(parents=True, exist_ok=True)
        (data / "labels" / r["split"]).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(data / "images" / r["split"] / f"{name}.png"), img)
        (data / "labels" / r["split"] / f"{name}.txt").write_text(NL.join(lines) + (NL if lines else ""))
        n += 1
    print(f"wrote {n} labelled screenshots to {data}")


if __name__ == "__main__":
    if "--write" in sys.argv:
        drop = {int(a) for a in sys.argv[sys.argv.index("--write") + 1:] if a.isdigit()}
        write(Path(sys.argv[1]).with_suffix(".labels.json"), drop)
    else:
        main()
