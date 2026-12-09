"""Add a "climbable" class (ropes + ladders) to the training data, without hand-labelling.

Two label sources, per saved screenshot:
  1. ropes found by the on-screen rope detector (ropes.py)
  2. ropes/ladders the bot has climbed and saved in layouts/<map>.json, projected onto the
     screenshot from the player's minimap position (dot) and screen position (name tag)

Each run rewrites only class 3 lines, so it can be re-run as the bot learns more climbables.
Usage: python training/label_climbables.py
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import json
from pathlib import Path

import cv2

from capture import find_minimap, player_position
from collect import CLASSES
from detect import UI_MASKS, Detector
from ropes import RopeDetector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
CLIMB = 3
DEFAULT_SCALE = 15.9          # Snail Hunting Ground I (measured by walking)
LADDER_W, ROPE_W = 44, 14     # box widths in screen px


def load_layout(minimap):
    x0, y0, x1, y1 = minimap
    path = ROOT / "layouts" / f"map_{x1 - x0}x{y1 - y0}.json"
    if not path.exists():
        return DEFAULT_SCALE, []
    d = json.loads(path.read_text())
    climbs = [c for c in d.get("climbables", [])
              if c.get("verified", True) and c.get("top_known", True) and not c.get("dead")]
    return d.get("scale") or DEFAULT_SCALE, climbs


def in_ui(cx, cy):
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in UI_MASKS)


def boxes_for(frame, det, ropes):
    H, W = frame.shape[:2]
    mm = find_minimap(frame)
    p = det.player(frame)
    if mm is None or p is None:
        return None
    dot = player_position(frame, mm)
    if dot is None:
        return None
    px, feet = p[0], p[1]
    scale, climbs = load_layout(mm)
    seen = ropes.detect(frame)
    boxes = []
    used = set()
    for c in climbs:
        sx = px + (c["x"] - dot[0]) * scale
        yb = feet + (c["bottom"] - dot[1]) * scale
        yt = feet + (c["top"] - dot[1]) * scale
        if sx < -20 or sx > W + 20 or yb < 0 or yt > H:
            continue
        # if the rope detector saw it, use its exact line; otherwise it's a ladder-width box
        match = [i for i, r in enumerate(seen) if abs(r.x - sx) < 14 and r.top < yb and r.bottom > yt]
        if match:
            r = seen[match[0]]
            used.add(match[0])
            boxes.append((r.x - ROPE_W / 2, min(r.top, yt), r.x + ROPE_W / 2, max(r.bottom, yb)))
        else:
            boxes.append((sx - LADDER_W / 2, yt, sx + LADDER_W / 2, yb))
    for i, r in enumerate(seen):
        if i not in used:
            boxes.append((r.x - ROPE_W / 2, r.top, r.x + ROPE_W / 2, r.bottom))
    out = []
    for x0, y0, x1, y1 in boxes:
        x0, x1 = max(0, x0), min(W, x1)
        y0, y1 = max(0, y0), min(H, y1)
        if x1 - x0 < 6 or y1 - y0 < 30 or in_ui((x0 + x1) / 2, (y0 + y1) / 2):
            continue
        out.append(f"{CLIMB} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return out


def main():
    det, ropes = Detector(), RopeDetector()
    n_img = n_box = skipped = 0
    for img in sorted((DATA / "images").rglob("*.png")):
        lab = DATA / "labels" / img.parent.name / (img.stem + ".txt")
        lines = [l for l in (lab.read_text().splitlines() if lab.exists() else [])
                 if l.strip() and not l.startswith(f"{CLIMB} ")]
        frame = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
        new = boxes_for(frame, det, ropes)
        if new is None:
            skipped += 1
            new = []
        lab.write_text("\n".join(lines + new) + "\n")
        n_img += 1
        n_box += len(new)
    names = CLASSES + ["climbable"] if "climbable" not in CLASSES else CLASSES
    (DATA / "maple.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    print(f"{n_img} images, {n_box} climbable boxes, {skipped} without player/minimap (left unlabelled)")


if __name__ == "__main__":
    main()
