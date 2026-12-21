"""Which floor is the character standing on - read from the screen.

Standing on floor F, every floor from the game data near the character must show up on screen
as a ledge edge at a known place: (x - our x) * scale across, (its height - F's height) * scale
down from our feet. Try each floor under our x as F and score how strongly the screen has
horizontal edges along all the projected floor lines: the right F lines them all up.

Needed where the minimap can't say: on Perion's big map the minimap window's height is
guessed, and the guesses swung 70+ minimap px (stairs vs ground); stair steps 1-2 px apart
are below the dot's resolution anyway. Measured there: true floor 255, next best 164.
"""
import time

import cv2
import numpy as np

FEET_ABOVE_TAG = 3      # screen px: the walkable line sits this far above the name tag's top
SEARCH = 3              # screen px either side of a projected line to look for its edge
HUD_BOTTOM = 176        # screen px at the bottom taken by the status bar / chat
MIN_POINTS = 150        # projected points needed for a verdict
MARGIN = 1.25           # best score must beat the runner-up by this factor


class FloorFinder:
    def __init__(self, platforms, scale):
        self.scale = float(scale)
        self.lines = []                           # (platform, xs, levels) sampled every 0.25 px
        for q in platforms:
            xs = np.arange(q.x0, q.x1 + 1e-6, 0.25)
            if len(xs) < 2:
                continue
            self.lines.append((q, xs, np.array([q.level_at(a) for a in xs])))
        self.last = None                          # (time, ranking) of the last look

    def rank(self, frame, tag, x, minimap=None, near_y=None, near=3.0):
        """[(score, points, platform)] best first, for the floors under minimap x (only those
        within `near` of height near_y, if given)."""
        g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        E = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        H, W = E.shape
        E[H - HUD_BOTTOM:, :] = 0
        E[:32, :] = 0
        if minimap is not None:                   # (the minimap's own picture is all edges)
            x0, y0, x1, y1 = minimap
            E[:y1 + 30, :x1 + 10] = 0
        # max over +-SEARCH rows once, so each line needs one lookup per point
        Em = E.copy()
        for d in range(1, SEARCH + 1):
            Em[:-d] = np.maximum(Em[:-d], E[d:])
            Em[d:] = np.maximum(Em[d:], E[:-d])
        S, tx, ty = self.scale, tag[0], tag[1] - FEET_ABOVE_TAG
        half_w, half_h = W / S, H / S
        out = []
        for F, fxs, flv in self.lines:
            if not (F.x0 - 0.5 <= x <= F.x1 + 0.5):
                continue
            lv = float(np.interp(min(max(x, F.x0), F.x1), fxs, flv))
            if near_y is not None and abs(lv - near_y) > near:
                continue
            tot, cnt = 0.0, 0
            for q, xs, lvs in self.lines:
                if xs[-1] < x - half_w or xs[0] > x + half_w:
                    continue
                if lvs.min() > lv + half_h or lvs.max() < lv - half_h:
                    continue
                sx = np.round(tx + (xs - x) * S).astype(int)
                sy = np.round(ty + (lvs - lv) * S).astype(int)
                ok = (sx >= 0) & (sx < W) & (sy >= 32) & (sy < H - HUD_BOTTOM)
                n = int(ok.sum())
                if n:
                    tot += float(Em[sy[ok], sx[ok]].sum())
                    cnt += n
            out.append((tot / cnt if cnt else 0.0, cnt, F))
        out.sort(key=lambda r: -r[0])
        self.last = (time.time(), out)
        return out

    def verdict(self, frame, tag, x, minimap=None, near_y=None):
        """The floor we're on if the screen is clear about it, else None."""
        if tag is None or frame is None:  # name tag not seen this frame - can't tell
            return None
        r =[a for a in self.rank(frame, tag, x, minimap, near_y) if a[1] >= MIN_POINTS]
        if not r:
            return None
        if len(r) == 1 or r[0][0] >= MARGIN * r[1][0]:
            return r[0][2]
        return None
