"""Draw dataset labels onto a grid of random images to eyeball label quality.

Usage: python review_labels.py [out.png] [count]
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).parent / "dataset"
COLORS = [(0, 0, 255), (0, 200, 0), (255, 120, 0), (255, 0, 255)]   # snail, player, blue snail, climbable


def draw(img_path):
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    lab = DATA / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    for line in lab.read_text().split("\n") if lab.exists() else []:
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c), float(x) * W, float(y) * H, float(w) * W, float(h) * H
        cv2.rectangle(img, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), COLORS[c], 2)
    return img


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "labels_review.png"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    imgs = sorted((DATA / "images").rglob("*.png"))
    pick = random.sample(imgs, min(n, len(imgs)))
    tiles = [cv2.resize(draw(p), (691, 403)) for p in pick]
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    cv2.imwrite(out, grid)
    print(f"{len(imgs)} images; wrote {out}")
