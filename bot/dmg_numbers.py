"""Damage numbers on screen, found by the game's own digit images (Effect/BasicEff).

    orange/yellow (NoRed)  damage we dealt          -> a swing landed on that monster
    pink (NoCri)           a critical hit we dealt  -> same
    violet (NoViolet)      damage we took           -> we were hit
The first digit of a number is drawn from the big set ("...1"), the rest from the small one
("...0"). Numbers rise and fade, so only their top-left digits are fully opaque for long; each
digit is matched on its solid pixels with a loose colour tolerance.

    python bot/dmg_numbers.py frames/*.png      # draw what's found -> logs/dmg_check/
"""
import glob
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
OUT = ROOT / "templates" / "dmg_digits"
SETS = {"dealt": ("NoRed1", "NoRed0", "NoCri1", "NoCri0"), "taken": ("NoViolet1", "NoViolet0")}
MAX_DIFF = 38.0       # RMS colour difference over a digit's solid pixels (fading adds some)
DIGITS = "0123456789"


def extract():
    import wzread
    wz = wzread.WzFile(sorted(glob.glob(str(DATA / "Effect" / "_Canvas" / "_Canvas_0*.wz")))[0])
    im = wz.image("BasicEff.img")
    n = 0
    for kind, sets in SETS.items():
        for s in sets:
            for d in DIGITS:
                c = (im.get(s) or {}).get(d)
                if isinstance(c, tuple):
                    rgba = wzread.decode_canvas(wz.data, c)
                    (OUT / kind).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(OUT / kind / f"{s}_{d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
                    n += 1
    print(f"{n} digit images -> {OUT}")


@lru_cache(maxsize=None)
def templates():
    """[(kind, digit, rgb, mask)] - only the digit's own colour, not its black/white outline
    (the outline is the same for every digit and every kind: no help telling them apart)."""
    if not OUT.exists():
        extract()
    out = []
    for f in sorted(OUT.glob("*/*.png")):
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] != 4:
            continue
        rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2HSV)
        mask = ((im[..., 3] > 230) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)).astype(np.uint8)
        # half size: 4x faster, and the colour gradient survives it
        rgb = cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(mask * 255, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) > 200).astype(np.uint8)
        if mask.sum() >= 20:
            out.append((f.parent.name, f.stem.rsplit("_", 1)[1], rgb, mask))
    return out


def find(frame, box=None, kinds=("dealt", "taken")):
    """Damage numbers in frame (RGB), optionally only inside box (x0, y0, x1, y1):
    [(kind, x, y)] - each number's centre (screen px), one per number."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box or (0, 0, W, H)
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return []
    roi = cv2.resize(frame[y0:y1, x0:x1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hits = []
    for kind, d, rgb, mask in templates():
        if kind not in kinds or roi.shape[0] < rgb.shape[0] or roi.shape[1] < rgb.shape[1]:
            continue
        sq = cv2.matchTemplate(roi, rgb, cv2.TM_SQDIFF, mask=mask)
        diff = np.sqrt(np.maximum(sq, 0) / (mask.sum() * 3))
        h, w = rgb.shape[:2]
        for yy, xx in zip(*np.nonzero(diff < MAX_DIFF)):
            hits.append((float(diff[yy, xx]), kind, x0 + (xx + w / 2) * 2, y0 + (yy + h / 2) * 2))
    hits.sort()
    nums = []                     # digits side by side are one number: keep one hit per ~number
    for d, kind, x, y in hits:
        if all(abs(x - n[1]) > 40 or abs(y - n[2]) > 22 for n in nums):
            nums.append((kind, x, y))
    return nums


if __name__ == "__main__":
    out = ROOT / "logs" / "dmg_check"
    out.mkdir(parents=True, exist_ok=True)
    for f in sys.argv[1:]:
        img = cv2.imread(f)
        t = time.time()
        found = find(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ms = (time.time() - t) * 1000
        for kind, x, y in found:
            col = (0, 200, 255) if kind == "dealt" else (255, 0, 200)
            cv2.rectangle(img, (int(x) - 30, int(y) - 20), (int(x) + 30, int(y) + 20), col, 2)
            cv2.putText(img, kind, (int(x) - 30, int(y) - 24), 0, 0.5, col, 1)
        cv2.imwrite(str(out / Path(f).name), img)
        print(f"{Path(f).name}: {[(k, int(x), int(y)) for k, x, y in found]}  ({ms:.0f} ms full frame)")
