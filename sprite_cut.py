"""Cut monster sprite sheets (ripped from the game files) into one transparent PNG per pose.

Usage: python sprite_cut.py            -> templates/sprites/<class>/NN.png + a contact sheet

Sheets come with a transparent background, a magenta (255,0,255) one, or a solid colour:
the background is whatever colour fills the corners. Each blob big enough to be a monster
becomes a pose; the ripper's credit text is too short to pass. Check the contact sheet
(templates/sprites/_cut.png) and delete any pose file that isn't the monster.
"""
import re
from pathlib import Path

import cv2
import numpy as np

SPRITES = Path(__file__).parent / "templates" / "sprites"
MIN_H, MIN_AREA = 20, 250


def class_name(path):
    m = re.search(r"-\s*([^-]+?)(\s*\(\d+\))?\.png$", path.name)
    name = m.group(1) if m else path.stem
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def foreground(im):
    if im.shape[2] == 4 and im[0, 0, 3] == 0:
        return im[..., 3] > 128, im
    bgr = im[..., :3].astype(int)
    bg = bgr[0, 0]
    fg = np.abs(bgr - bg).max(axis=2) > 10
    rgba = np.dstack([im[..., :3], (fg * 255).astype(np.uint8)])
    return fg, rgba


def cut(sheet):
    im = cv2.imread(str(sheet), cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    fg, rgba = foreground(im)
    # no dilation: poses only 1-2 px apart (and the credit text) were merging into one blob
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    out = []
    for i, (x, y, w, h, a) in enumerate(st[1:], start=1):
        if h < MIN_H or a < MIN_AREA:
            continue
        if a > 0.93 * w * h and w * h > 3000:
            continue                     # a solid rectangle: an embedded panel, not a monster
        crop = rgba[y:y + h, x:x + w].copy()
        crop[..., 3] = np.where(lab[y:y + h, x:x + w] == i, crop[..., 3], 0)   # only this blob
        out.append(crop)
    return out


def main():
    sheets = sorted(p for p in SPRITES.glob("*.png") if not re.search(r"_\d\d\.png$", p.name)
                    and not p.name.startswith("_") and "(1)" not in p.name and p.name != "dark_stump_sheet.png")
    rows = []
    for sheet in sheets:
        name = class_name(sheet)
        poses = cut(sheet)
        d = SPRITES / name
        d.mkdir(exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()
        for k, p in enumerate(poses):
            cv2.imwrite(str(d / f"{k:02d}.png"), p)
        print(f"{name:18s} {len(poses)} poses")
        tiles = []
        for k, p in enumerate(poses):
            t = np.full((p.shape[0] + 14, max(p.shape[1], 24), 3), 60, np.uint8)
            a = p[..., 3:] / 255.0
            t[14:, :p.shape[1]] = (p[..., :3] * a + 60 * (1 - a)).astype(np.uint8)
            cv2.putText(t, str(k), (1, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(t)
        H = max([t.shape[0] for t in tiles] + [30])
        label = np.full((H, 130, 3), 30, np.uint8)
        cv2.putText(label, name[:16], (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        row = [label] + [np.vstack([t, np.full((H - t.shape[0], t.shape[1], 3), 30, np.uint8)]) for t in tiles]
        rows.append(np.hstack(row))
    W = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.hstack([r, np.full((r.shape[0], W - r.shape[1], 3), 30, np.uint8)]) for r in rows])
    cv2.imwrite(str(SPRITES / "_cut.png"), sheet)
    print("contact sheet:", SPRITES / "_cut.png", sheet.shape)


if __name__ == "__main__":
    main()
