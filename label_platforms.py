"""Auto-label platforms in screenshots from the learned map.

Every screenshot contains the minimap. The yellow dot gives where the character is on the
map, the name tag gives where it is on screen; with the map's minimap->screen scale, every
platform the bot has learned for that map (layouts/<map>_world.json: stood-on ones only) can
be projected onto the screen. Each visible platform becomes a "platform" box around its
walkable top surface (the grass edge), a few px above and below it.

Usage:
  python label_platforms.py --preview=N [folder]   draw N frames to logs/plat_preview_*.png
  python label_platforms.py [folder ...]           add platform lines to dataset/labels/*
                                                   (images in dataset/images/*), replacing
                                                   older platform lines
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from capture import find_minimap, player_position
from detect import UI_MASKS, Detector

ROOT = Path(__file__).parent
LAYOUTS = ROOT / "layouts"
PLATFORM = 6
ABOVE, BELOW = 10, 14         # box: px above / below the walkable surface
MIN_W = 24                    # visible width (px) for a box to be worth labelling

_maps = {}


def map_data(key):
    if key not in _maps:
        try:
            lay = json.loads((LAYOUTS / f"{key}.json").read_text())
            world = json.loads((LAYOUTS / f"{key}_world.json").read_text())
        except (OSError, ValueError):
            _maps[key] = None
            return None
        plats = [p for p in world["platforms"] if p.get("confirmed") and not p.get("dead")
                 and p.get("hint") != "fake"]
        _maps[key] = (lay.get("scale"), plats) if lay.get("scale") else None
    return _maps[key]


def level_at(p, x):
    pr = p.get("profile") or []
    if not pr:
        return p["level"]
    xs, ys = [a for a, _ in pr], [b for _, b in pr]
    return float(np.interp(x, xs, ys))


def game_area(frame):
    """Rows the game world occupies (below the title bar, above the status bar)."""
    return 30, frame.shape[0] - 30


def platform_boxes(frame, det):
    """[(x0, y0, x1, y1)] screen boxes, or None if this frame can't be placed on a known map."""
    mm = find_minimap(frame)
    if mm is None:
        return None
    key = f"map_{mm[2] - mm[0]}x{mm[3] - mm[1]}"
    data = map_data(key)
    if data is None:
        return None
    scale, plats = data
    dot = player_position(frame, mm)
    feet = det.player(frame)
    if dot is None or feet is None:
        return None
    # the character must be standing (mid-jump, the dot and feet don't line up with a floor)
    on = [p for p in plats if p["x0"] - 1 <= dot[0] <= p["x1"] + 1 and abs(level_at(p, dot[0]) - dot[1]) <= 0.8]
    if not on:
        return None
    H, W = frame.shape[:2]
    top, bottom = game_area(frame)
    sx, sy = feet[0], feet[1]
    out = []
    for p in plats:
        xa = sx + (p["x0"] - dot[0]) * scale
        xb = sx + (p["x1"] - dot[0]) * scale
        x0, x1 = max(0, xa), min(W - 1, xb)
        if x1 - x0 < MIN_W:
            continue
        # surface height along the visible part (slopes: the box spans the whole rise)
        xs = np.linspace(x0, x1, 12)
        ys = [sy + (level_at(p, dot[0] + (x - sx) / scale) - dot[1]) * scale for x in xs]
        y0, y1 = min(ys) - ABOVE, max(ys) + BELOW
        if y1 < top or y0 > bottom:
            continue
        y0, y1 = max(top, y0), min(bottom, y1)
        if y1 - y0 < 8:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in UI_MASKS) and x1 - x0 < 150:
            continue                      # (small ones hidden under the minimap / chat box)
        out.append((x0, y0, x1, y1))
    return out


def yolo(cls, b, W, H):
    x0, y0, x1, y1 = b
    return f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    preview = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--preview=")), 0)
    det = Detector()
    if preview:
        folder = ROOT / (args[0] if args else "dataset/images/train")
        imgs = sorted(folder.glob("*.png"))
        random.seed(2)
        random.shuffle(imgs)
        n = 0
        for path in imgs:
            bgr = cv2.imread(str(path))
            boxes = platform_boxes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det)
            if not boxes:
                continue
            for b in boxes:
                cv2.rectangle(bgr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 255), 2)
            cv2.imwrite(str(ROOT / "logs" / f"plat_preview_{n}.png"), bgr)
            n += 1
            if n >= preview:
                break
        print(f"previewed {n}")
        return
    total, frames, skipped = 0, 0, 0
    for split in ("train", "val"):
        for path in sorted((ROOT / "dataset/images" / split).glob("*.png")):
            lab = ROOT / "dataset/labels" / split / (path.stem + ".txt")
            bgr = cv2.imread(str(path))
            H, W = bgr.shape[:2]
            boxes = platform_boxes(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), det)
            if boxes is None:
                skipped += 1
                continue                  # unknown map / not standing: leave the frame as it is
            lines = [l for l in (lab.read_text().splitlines() if lab.exists() else [])
                     if l.strip() and int(l.split()[0]) != PLATFORM]
            lines += [yolo(PLATFORM, b, W, H) for b in boxes]
            lab.write_text("\n".join(lines) + "\n")
            total += len(boxes)
            frames += 1
    print(f"platform boxes: {total} in {frames} frames ({skipped} frames skipped: unknown map or mid-air)")


if __name__ == "__main__":
    main()
