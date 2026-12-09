"""Collect auto-labelled screenshots for training a YOLO detector.

Labels come from the template detector (snails) and the name tag (player).
Writes dataset/images/<split>/*.png and dataset/labels/<split>/*.txt in YOLO format.

Usage: python training/collect.py [seconds] [interval]      (defaults 300, 0.7)
Only takes screenshots; run hunt.py at the same time for varied camera positions.
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import random
import sys
import time
from pathlib import Path

import cv2

from capture import Vision
from detect import Detector

DATA = Path(__file__).resolve().parents[1] / "dataset"
CLASSES = ["snail", "player", "blue_snail", "climbable", "red_snail", "orange_mushroom", "platform", "item"]
CLASS_ID = {"snail": 0, "blue_snail": 2, "red_snail": 4, "orange_mushroom": 5}
# Full sprite size per monster (w, h, px of sprite above the shell); templates cover only the shell,
# which sits at the back of the body.
FULL_SIZE = {"snail": (43, 26, 0), "blue_snail": (40, 34, 5), "red_snail": (42, 33, 6)}
MUSHROOM_SIZE = (46, 37)   # orange mushroom: template is the cap, body hangs below it, centred
PLAYER_BOX = (44, 66)   # approx. character sprite size above the feet


def snail_box(d):
    """Expand a shell detection to the whole snail (head is on the facing side)."""
    if d.name == "orange_mushroom":
        w, h = MUSHROOM_SIZE
        top = d.y - d.h // 2
        return d.x - w // 2, top, d.x + w // 2, top + h
    w, h, above = FULL_SIZE[d.name]
    sx0, sy0 = d.x - d.w // 2, d.y - d.h // 2
    sx1 = sx0 + d.w
    x0 = sx0 if d.facing == "right" else sx1 - w
    return x0, sy0 - above, x0 + w, sy0 - above + h


def player_box(p):
    px, feet = p[0], p[1]
    w, h = PLAYER_BOX
    return px - w // 2, feet - h, px + w // 2, feet + 2


def yolo_line(cls, box, W, H):
    x0, y0, x1, y1 = [float(v) for v in box]
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 300
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
    v, det = Vision(), Detector()   # template matching labels the data (it knows both snails)
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)
    end = time.time() + duration
    saved = boxes = 0
    while time.time() < end:
        t = time.time()
        frame = v.frame()
        H, W = frame.shape[:2]
        p = det.player(frame)
        if p is None:
            time.sleep(interval)
            continue
        lines = [yolo_line(1, player_box(p), W, H)]
        lines += [yolo_line(CLASS_ID[m.name], snail_box(m), W, H) for m in det.monsters(frame)]
        lines = [l for l in lines if l]
        split = "val" if random.random() < 0.15 else "train"
        name = f"{int(t * 1000)}"
        cv2.imwrite(str(DATA / "images" / split / f"{name}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        (DATA / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
        saved += 1
        boxes += len(lines) - 1
        time.sleep(max(0, interval - (time.time() - t)))
    (DATA / "maple.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    print(f"saved {saved} frames with {boxes} monster boxes")


if __name__ == "__main__":
    main()
