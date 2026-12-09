"""Detect ropes on screen and turn them into map climbables.

A rope is a thin vertical line of beaded tan rope texture. Detection:
  1. masked template match of a short rope segment (templates/terrain/rope.png)
  2. keep matches that line up into long vertical runs
  3. check the run is thin: the pixels a few px to each side must look different

Ladders are not detected here (their rails didn't match reliably); they are still found by
walking into them holding Up.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from detect import UI_MASKS

TEMPLATE = Path(__file__).resolve().parents[1] / "templates" / "terrain" / "rope.png"


@dataclass
class Rope:
    x: int        # screen x of the rope centre
    top: int      # screen y of the top end
    bottom: int   # screen y of the bottom end


class RopeDetector:
    def __init__(self, threshold=0.75, min_length=80, max_gap=10):
        t = cv2.cvtColor(cv2.imread(str(TEMPLATE)), cv2.COLOR_BGR2RGB)
        tt = t.astype(int)
        r, g, b = tt[..., 0], tt[..., 1], tt[..., 2]
        mask = ((r - b > 25) | (r + g + b < 220)).astype(np.uint8) * 255
        cols = mask.mean(axis=0) > 127            # rope columns only
        x0, x1 = np.nonzero(cols)[0][[0, -1]]
        self.img = np.ascontiguousarray(t[:, x0:x1 + 1])
        self.mask = np.ascontiguousarray(mask[:, x0:x1 + 1])
        self.threshold, self.min_length, self.max_gap = threshold, min_length, max_gap

    def detect(self, frame):
        f = frame.copy()
        H, W = f.shape[:2]
        for x0, y0, x1, y1 in UI_MASKS:
            f[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0   # panel edges look like ropes
        f[:, :32] = 0
        f[:, W - 32:] = 0                          # window borders and portal light beams look like ropes
        h, w = self.img.shape[:2]
        res = cv2.matchTemplate(f, self.img, cv2.TM_CCOEFF_NORMED, mask=self.mask)
        res = np.nan_to_num(res, nan=0, posinf=0, neginf=0)
        hit = res >= self.threshold
        hit = cv2.dilate(hit.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0   # 1 px wobble
        runs = []
        for x in np.nonzero(hit.sum(axis=0) >= self.min_length // 6)[0]:
            ys = np.nonzero(hit[:, x])[0]
            start = prev = ys[0]
            for y in list(ys[1:]) + [None]:
                if y is None or y - prev > self.max_gap:
                    if prev + h - start >= self.min_length:
                        runs.append((int(x + w // 2), int(start), int(prev + h)))
                    start = y
                if y is not None:
                    prev = y
        # merge neighbouring columns of the same rope
        runs.sort()
        ropes = []
        for x, t, b in runs:
            if ropes and x - ropes[-1].x <= 4 and t < ropes[-1].bottom and b > ropes[-1].top:
                r = ropes[-1]
                r.x, r.top, r.bottom = (r.x + x) // 2, min(r.top, t), max(r.bottom, b)
            else:
                ropes.append(Rope(x, t, b))
        return [r for r in ropes if self._thin(frame, r)]

    @staticmethod
    def _thin(frame, r, side=5):
        """A rope is a thin line: its colour must differ from the pixels just beside it."""
        ys = slice(r.top + 5, r.bottom - 5)
        if r.x - side < 0 or r.x + side >= frame.shape[1]:
            return False
        mid = frame[ys, r.x].astype(int)
        left = frame[ys, r.x - side].astype(int)
        right = frame[ys, r.x + side].astype(int)
        d = np.minimum(np.abs(mid - left).sum(axis=1), np.abs(mid - right).sum(axis=1))
        return np.median(d) > 40


def to_minimap(rope, player_screen, player_mm, scale=16.0):
    """Rope in minimap coords: (x, bottom dot-y, top dot-y).

    Dot-y is the player-dot height for someone whose feet are at that screen y.
    """
    px, feet = player_screen[0], player_screen[1]
    mx = player_mm[0] + (rope.x - px) / scale
    bottom = player_mm[1] + (rope.bottom - feet) / scale
    top = player_mm[1] + (rope.top - feet) / scale
    return mx, bottom, top


if __name__ == "__main__":
    import sys
    import time

    paths = sys.argv[1:]
    det = RopeDetector()
    for p in paths:
        frame = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        t = time.time()
        ropes = det.detect(frame)
        print(f"{Path(p).name}: {len(ropes)} ropes in {(time.time() - t) * 1000:.0f} ms:",
              [(r.x, r.top, r.bottom) for r in ropes])
        out = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        for r in ropes:
            cv2.line(out, (r.x, r.top), (r.x, r.bottom), (255, 0, 255), 3)
        cv2.imwrite(str(Path(p).with_name(Path(p).stem + "_ropes.png")), out)
