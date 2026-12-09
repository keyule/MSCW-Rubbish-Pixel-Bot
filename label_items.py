"""Find items lying on the ground (drops: mesos, shells, caps, potions...) in screenshots with
masked template matching (templates/items/<name>.png + <name>_mask.png), to auto-label the
"item" class for training.

Drops sit half in the grass, so the masks only cover the top ~3/4 of each icon.

Usage:
  python label_items.py --crops [folder ...]   save a sheet of every hit to logs/item_hits.png
                                               for checking by eye
  python label_items.py --preview=N [folder]   draw hits on N frames (logs/item_preview_*.png)
  python label_items.py                        add item lines to dataset/labels/* (replacing
                                               older item lines)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from detect import UI_MASKS

ROOT = Path(__file__).parent
ITEM = 7
THRESH = 0.80
PAD = 2                       # label box: template box + a little (the grass-hidden bottom)


def load_templates():
    out = []
    for p in sorted((ROOT / "templates/items").glob("*.png")):
        if p.stem.endswith("_mask"):
            continue
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        mp = p.with_name(p.stem + "_mask.png")
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
        name = p.stem.split("~")[0]
        out.append((name, img, mask))
        out.append((name, img[:, ::-1].copy(), None if mask is None else mask[:, ::-1].copy()))
    return out


_yolo = None


def monster_boxes(frame):
    """Live monsters (and players) from the trained model: their shells look exactly like
    shell drops, so template hits inside these are not items."""
    global _yolo
    if _yolo is None:
        from detect import YoloDetector
        from hunt import pick_weights
        _yolo = YoloDetector(weights=str(pick_weights(ROOT / "runs/detect/runs")), conf=0.35)
    _yolo._cache_id = None
    return [b for n, _, b in _yolo._detect(frame) if n not in ("climbable", "platform", "item")]


def find_items(frame, templates, thresh=THRESH, exclude=None):
    """[(name, x0, y0, x1, y1, score)] in window px."""
    exclude = monster_boxes(frame) if exclude is None else exclude
    hits = []
    top, bottom = 30, frame.shape[0] - 30
    area = np.ascontiguousarray(frame[top:bottom])
    for name, img, mask in templates:
        res = cv2.matchTemplate(area, img, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=0, posinf=0, neginf=0)
        h, w = img.shape[:2]
        ys, xs = np.nonzero(res >= thresh)
        for x, y in zip(xs, ys):
            hits.append((name, int(x), int(y + top), int(x + w), int(y + top + h), float(res[y, x])))
    hits.sort(key=lambda h: -h[5])
    keep = []
    for h in hits:
        cx, cy = (h[1] + h[3]) / 2, (h[2] + h[4]) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in UI_MASKS):
            continue
        if any(abs(cx - (k[1] + k[3]) / 2) < 14 and abs(cy - (k[2] + k[4]) / 2) < 14 for k in keep):
            continue
        if any(a - 2 <= cx <= c + 2 and b - 2 <= cy <= d + 2 for a, b, c, d in exclude):
            continue                                  # part of a live monster
        keep.append(h)
    return keep


def yolo(cls, b, W, H):
    x0, y0, x1, y1 = b
    return f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def frames_in(folders):
    for f in folders:
        yield from sorted((ROOT / f).glob("*.png"))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tpl = load_templates()
    if "--crops" in sys.argv:
        crops = []
        for path in frames_in(args or ["dataset_raw/shg2", "dataset_raw/kills"]):
            bgr = cv2.imread(str(path))
            for name, x0, y0, x1, y1, s in find_items(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tpl):
                c = bgr[max(0, y0 - 8):y1 + 8, max(0, x0 - 8):x1 + 8]
                c = cv2.resize(c, (80, 80), interpolation=cv2.INTER_NEAREST)
                cv2.putText(c, f"{s:.2f}", (2, 10), 0, 0.35, (0, 255, 255), 1)
                crops.append(c)
        print(f"{len(crops)} hits")
        if crops:
            cols = 16
            rows = [np.hstack(crops[i:i + cols] + [np.zeros((80, 80, 3), np.uint8)] * (cols - len(crops[i:i + cols])))
                    for i in range(0, min(len(crops), 16 * 12), cols)]
            cv2.imwrite(str(ROOT / "logs/item_hits.png"), np.vstack(rows))
        return
    preview = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--preview=")), 0)
    if preview:
        n = 0
        for path in frames_in(args or ["dataset_raw/shg2"]):
            bgr = cv2.imread(str(path))
            hits = find_items(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), tpl)
            if not hits:
                continue
            for name, x0, y0, x1, y1, s in hits:
                cv2.rectangle(bgr, (x0, y0), (x1, y1), (0, 255, 255), 2)
                cv2.putText(bgr, f"{name} {s:.2f}", (x0, y0 - 3), 0, 0.4, (0, 255, 255), 1)
            cv2.imwrite(str(ROOT / "logs" / f"item_preview_{n}.png"), bgr)
            n += 1
            if n >= preview:
                break
        print(f"previewed {n}")
        return
    from multiprocessing import Pool
    paths = [p for split in ("train", "val") for p in sorted((ROOT / "dataset/images" / split).glob("*.png"))]
    with Pool(12) as pool:
        counts = pool.map(label_one, paths, chunksize=8)
    print(f"item boxes: {sum(counts)} in {sum(1 for c in counts if c)} frames")


_tpl = None


def label_one(path):
    """Worker: label one dataset image (template matching is ~1 s/frame, so 12 at a time)."""
    global _tpl
    if _tpl is None:
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        _tpl = load_templates()
    lab = ROOT / "dataset/labels" / path.parent.name / (path.stem + ".txt")
    bgr = cv2.imread(str(path))
    H, W = bgr.shape[:2]
    hits = find_items(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), _tpl)
    lines = [l for l in (lab.read_text().splitlines() if lab.exists() else [])
             if l.strip() and int(l.split()[0]) != ITEM]
    lines += [yolo(ITEM, (x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD + 2), W, H)
              for _, x0, y0, x1, y1, _ in hits]
    lab.write_text("\n".join(lines) + "\n")
    return len(hits)


if __name__ == "__main__":
    main()
