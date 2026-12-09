"""Monster sprites straight from the game data (Data/Mob/_Canvas), for training the detector.

    python bot/wz_sprites.py            # extract -> templates/wz_sprites/<class>/<anim>_<n>.png
    python bot/wz_sprites.py sheet      # a review sheet -> logs/wz_sprite_review.png

Every animation frame of every monster, cut exactly with its transparency - no hand cutting
from sprite sheets. Death frames (die1) are left out: a dying monster isn't a target, and
training on them taught older models to swing at corpses. Class names follow the detector's
(snake_case of the game's name: "Jr. Necki" -> jr_necki).
"""
import glob
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
OUT = ROOT / "templates" / "wz_sprites"
LIVE = ("stand", "move", "jump", "fly", "hit1", "attack1", "attack2", "skill1")   # (not "revive": sparkles)
RENAME = {"jr_boogie_1": "jr_boogie"}


def class_name(game_name):
    n = re.sub(r"[^a-z0-9]+", "_", game_name.lower()).strip("_")
    return RENAME.get(n, n)


def mob_names():
    import wzread
    s = wzread.WzFile(glob.glob(str(DATA / "String" / "String_0*.wz"))[0])
    return {int(k): v.get("name") for k, v in s.image("Mob.img").items() if isinstance(v, dict) and v.get("name")}


def extract():
    import wzread
    names = mob_names()
    wz = wzread.WzFile(str(DATA / "Mob" / "_Canvas" / "_Canvas_000.wz"))
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for img in wz.names():
        mid = int(img.split(".")[0])
        name = names.get(mid)
        if not name:
            continue
        cls = class_name(name)
        d = OUT / cls
        n = 0
        for anim, frames in wz.image(img).items():
            if anim not in LIVE or not isinstance(frames, dict):
                continue
            for k, c in frames.items():
                if not (isinstance(c, tuple) and c[0] == "canvas" and len(c) == 7):
                    continue
                if c[1] < 8 or c[2] < 8:
                    continue                        # effect specks, not the monster
                rgba = wzread.decode_canvas(wz.data, c)
                if rgba is None:
                    continue
                d.mkdir(exist_ok=True)
                cv2.imwrite(str(d / f"{anim}_{k}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
                n += 1
        if n:
            total += n
            print(f"{cls:22s} {n:3d} frames  ({name}, id {mid})")
    print(f"{total} frames -> {OUT}")


def sheet(path=ROOT / "logs" / "wz_sprite_review.png", per_row=10, cell=64):
    """One row per monster, up to per_row frames, on grey."""
    rows = []
    for d in sorted(p for p in OUT.iterdir() if p.is_dir()):
        fs = sorted(d.glob("*.png"), key=lambda f: (LIVE.index(f.stem.rsplit("_", 1)[0])
                                                    if f.stem.rsplit("_", 1)[0] in LIVE else 99, f.stem))
        step = max(1, len(fs) // per_row)
        fs = fs[::step][:per_row]
        row = np.full((cell + 6, 150 + per_row * (cell + 6), 3), 34, np.uint8)
        cv2.putText(row, f"{d.name} ({len(list(d.glob('*.png')))})", (4, cell // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1)
        x = 150
        for f in fs:
            im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            a = im[..., 3:4] / 255.0
            im = (im[..., :3] * a + np.array([70, 70, 70]) * (1 - a)).astype(np.uint8)
            s = min(cell / im.shape[0], cell / im.shape[1], 1.0)
            im = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))))
            y0 = 3 + (cell - im.shape[0])
            row[y0:y0 + im.shape[0], x:x + im.shape[1]] = im
            x += cell + 6
        rows.append(row)
    out = np.vstack(rows)
    cv2.imwrite(str(path), out)
    print(f"sheet {out.shape[1]}x{out.shape[0]} -> {path}")
    return path


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sheet":
        sheet()
    else:
        extract()
        sheet()
