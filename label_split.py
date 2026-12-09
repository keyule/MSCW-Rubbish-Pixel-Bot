"""Label raw A Split Road screenshots (from grab_frames.py) for training, with extra care for
orange mushrooms, which the current model sometimes misses.

Monsters are found three ways and merged:
  1. the current trained model at a low confidence (0.2)
  2. masked template matching (snails coloured by shell, orange mushroom caps)
  3. orange-cap colour blobs, each confirmed by a looser local template match - catches
     mushrooms both of the above miss (shape score >= 0.5: autumn leaves fail it)
The player comes from the name tag, ropes/ladders from label_climbables.

Usage: python label_split.py [raw folder] [--preview N]
Writes into dataset/images|labels/{train,val}; --preview only draws N labelled frames.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from collect import CLASS_ID, CLASSES, player_box, snail_box, yolo_line
from detect import UI_MASKS, Detector, YoloDetector, _nms, recolour, Detection
from label_climbables import CLIMB, boxes_for
from ropes import RopeDetector

ROOT = Path(__file__).parent
DATA = ROOT / "dataset"
WEIGHTS = ROOT / "runs/detect/runs/maple5/weights/best.pt"


def in_ui(x, y):
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in UI_MASKS)


def cap_candidates(frame):
    """Centres of orange mushroom-cap coloured blobs."""
    hsv = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 6) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 150) & (hsv[..., 2] > 170)).astype(np.uint8)
    for x0, y0, x1, y1 in UI_MASKS:
        m[y0:y1, x0:x1] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    return [tuple(map(int, cen[i])) for i in range(1, n)
            if 18 <= st[i][2] <= 60 and 8 <= st[i][3] <= 34 and st[i][4] >= 120]


def mushroom_by_colour(frame, det, already):
    """Confirm orange blobs with a looser template match around them."""
    tpl = [t for t in det.mobs if t.name == "orange_mushroom"]
    out = []
    H, W = frame.shape[:2]
    for cx, cy in cap_candidates(frame):
        if any(abs(cx - d.x) < 30 and abs(cy - d.y) < 30 for d in already):
            continue
        best = None
        for t in tpl:
            for facing, img, mask in t.variants:
                h, w = img.shape[:2]
                x0, y0 = max(0, cx - w), max(0, cy - h)
                sub = frame[y0:min(H, cy + h), x0:min(W, cx + w)]
                if sub.shape[0] < h or sub.shape[1] < w:
                    continue
                res = np.nan_to_num(cv2.matchTemplate(sub, img, cv2.TM_CCOEFF_NORMED, mask=mask))
                _, s, _, loc = cv2.minMaxLoc(res)
                if s >= 0.50 and (best is None or s > best.score):
                    best = Detection("orange_mushroom", x0 + loc[0] + w // 2, y0 + loc[1] + h // 2, w, h, float(s), facing)
        if best:
            out.append(best)
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def label(frame, det, yolo, ropes):
    H, W = frame.shape[:2]
    lines, mobs = [], []
    p = det.player(frame)
    if p is None:
        return None, []
    lines.append(yolo_line(1, player_box(p), W, H))
    # 1. model at low confidence (boxes already full-sprite)
    yolo.conf = 0.2
    yolo._cache_id = None
    model_boxes = [(n, d, b) for n, d, b in yolo._detect(frame) if n in CLASS_ID]
    # 2. templates (shell / cap boxes, expanded to the full sprite like collect.py does)
    tmpl = det.monsters(frame)
    # 3. colour + loose shape for mushrooms nobody found
    extra = mushroom_by_colour(frame, det, tmpl + [d for _, d, _ in model_boxes])
    boxes = []
    for n, d, b in model_boxes:
        boxes.append((n, b, d.score + 0.2))           # model boxes fit the sprite best
    for d in recolour(frame, tmpl + extra):
        boxes.append((d.name, snail_box(d), d.score))
    # merge overlapping boxes (any monster class), keeping the most confident
    boxes.sort(key=lambda t: -t[2])
    keep = []
    for n, b, s in boxes:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if in_ui(cx, cy):
            continue
        if any(iou(b, k[1]) > 0.45 for k in keep):       # same monster (side-by-side ones
            continue                                      # overlap far less than this)
        keep.append((n, b, s))
    for n, b, s in keep:
        l = yolo_line(CLASS_ID[n], b, W, H)
        if l:
            lines.append(l)
            mobs.append((n, b, s))
    climb = boxes_for(frame, det, ropes) or []
    return [l for l in lines if l] + climb, mobs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    raw = ROOT / (args[0] if args else "dataset_raw/split")
    preview = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--preview=")), 0)
    det, ropes = Detector(), RopeDetector()
    yolo = YoloDetector(str(WEIGHTS))
    imgs = sorted(raw.glob("*.png"))
    if preview:
        random.seed(1)
        imgs = random.sample(imgs, min(preview, len(imgs)))
    counts = {}
    saved = 0
    for i, path in enumerate(imgs):
        bgr = cv2.imread(str(path))
        frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lines, mobs = label(frame, det, yolo, ropes)
        if lines is None:
            continue
        for n, _, _ in mobs:
            counts[n] = counts.get(n, 0) + 1
        if preview:
            out = bgr.copy()
            for n, b, s in mobs:
                col = (0, 140, 255) if n == "orange_mushroom" else (255, 128, 0)
                cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                cv2.putText(out, f"{n[:6]} {s:.2f}", (int(b[0]), int(b[1]) - 3), 0, 0.45, col, 1)
            cv2.imwrite(str(ROOT / "logs" / f"label_preview_{i}.png"), out)
            continue
        split = "val" if random.random() < 0.15 else "train"
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DATA / "images" / split / path.name), bgr)
        (DATA / "labels" / split / (path.stem + ".txt")).write_text("\n".join(lines) + "\n")
        saved += 1
    print(f"{'previewed' if preview else 'labelled'} {len(imgs)} frames, saved {saved}; monster boxes: {counts}")
    if not preview:
        (DATA / "maple.yaml").write_text(
            f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))


if __name__ == "__main__":
    main()
