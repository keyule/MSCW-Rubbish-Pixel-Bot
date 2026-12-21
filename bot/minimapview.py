"""Where the minimap's visible window sits on a big map.

On big maps the game shows only part of the map in the minimap (about 210 x 112 px, less tall
in towns) and scrolls it with the character. Positions read from the minimap are then relative
to that window, not to the map. ViewFinder works out the window's offset, so positions can be
turned into full-map minimap coordinates - the ones the game data and the planner use.

Three sources, most trusted first:
  1. the edges: like the game camera, the window stops at the map's edges. A dot well off the
     window's centre means the window is pushed against that edge - its offset is then exact
     (0, or map size - window size). Henesys: dot at x=195 of 210 -> offset 221.
  2. tracking: between two reads the minimap picture slides by exactly how far the window
     scrolled (phase correlation of the two pictures) - exact for any art, towns included.
  3. matching the picture against the map's floors drawn from the game data: only to start, or
     when the match is clearly good. On grassy maps it's fine (3-Way Road-Split 0.87); in towns
     there's little grass and the tiled art repeats - in Henesys it picked 153 instead of 221.
"""
import time

import cv2
import numpy as np

import mapgraph


class ViewFinder:
    EDGE_ZONE = 0.30   # dot within this share of the window's width/height from a side: clamped
    TRUST = 0.75       # a picture match this good overrides tracking
    RECHECK = 1.0      # s between picture matches while tracking

    def __init__(self, m, view_size):
        """m = wzmaps map data; view_size = (w, h) of the minimap box on screen."""
        mm = m["minimap"]
        self.k = 2 ** mm["mag"]
        self.cx, self.cy = mm["centerX"], mm["centerY"]
        self.full = (mm["width"] / self.k, mm["height"] / self.k)
        self.view = view_size
        W, H = view_size
        # the full map, padded where it's smaller than the window (narrow maps are centred)
        self.pad = (max(0.0, (W - self.full[0]) / 2), max(0.0, (H - self.full[1]) / 2))
        self.max_off = (max(0.0, self.full[0] - W), max(0.0, self.full[1] - H))
        cw = int(max(W, self.full[0]) + 1)
        ch = int(max(H, self.full[1]) + 1)
        img = np.zeros((ch, cw), np.float32)
        for f in m["footholds"]:
            if f[5] > f[3]:                       # floors (left to right)
                a = (int(round((f[3] + self.cx) / self.k + self.pad[0])), int(round((f[4] + self.cy) / self.k + self.pad[1])))
                b = (int(round((f[5] + self.cx) / self.k + self.pad[0])), int(round((f[6] + self.cy) / self.k + self.pad[1])))
                cv2.line(img, a, b, 1.0, 1)
        self.render = cv2.GaussianBlur(img, (5, 5), 1.2)
        # floors as surface heights along x, in the render's coordinates (for the floor rule)
        import wzmaps
        self.floors = []
        for _, x0, x1, prof in wzmaps.platforms(m):
            xs = [(a + self.cx) / self.k + self.pad[0] for a, _ in prof]
            ys = [(b + self.cy) / self.k + self.pad[1] for _, b in prof]
            self.floors.append((xs[0], xs[-1], xs, ys))
        self._dots = []
        # the game's own minimap picture of the whole map (wzmaps.export_minimaps): matching
        # the screen against it says exactly which part is in view
        self.pic = None
        try:
            import wzmaps
            rgba = wzmaps.minimap_picture(m["id"])
        except Exception:
            rgba = None
        if rgba is not None:
            ph, pw = rgba.shape[:2]
            fh, fw = max(H, ph), max(W, pw)
            px0 = int(round((fw - pw) / 2)) if pw < W else 0     # narrow: centred in the box
            py0 = int(round((fh - ph) / 2)) if ph < H else 0
            P = np.zeros((fh, fw), np.float32)
            M = np.zeros((fh, fw), np.float32)
            gray = cv2.cvtColor(np.ascontiguousarray(rgba[..., :3]), cv2.COLOR_RGB2GRAY).astype(np.float32)
            P[py0:py0 + ph, px0:px0 + pw] = gray
            M[py0:py0 + ph, px0:px0 + pw] = (rgba[..., 3] > 128).astype(np.float32)
            self.pic = (P * M, P * P * M, M)
            self.pic_quality = None
        self.scroll_x = self.full[0] > W + 2.5
        self.scroll_y = self.full[1] > H + 2.5
        self.scrolls = self.scroll_x or self.scroll_y
        self.offset = (0.0, 0.0)
        self.score = None
        self.how = ""
        self._prev = None
        self._match_at = 0.0
        self._known = False

    @staticmethod
    def floor_edges(mm_rgb):
        """Top edges of grass/ground in a minimap picture (where the floors are drawn)."""
        g = mapgraph.grass_mask(mm_rgb)
        top = g & ~np.vstack([np.zeros((1, g.shape[1]), bool), g[:-1]])
        return cv2.GaussianBlur(top.astype(np.float32), (5, 5), 1.2)

    def _match(self, mm_rgb):
        e = self.floor_edges(mm_rgb)
        R = self.render
        if e.shape[0] > R.shape[0] or e.shape[1] > R.shape[1] or e.sum() < 20:
            return None, 0.0
        res = cv2.matchTemplate(R, e, cv2.TM_CCORR_NORMED)
        _, best, _, loc = cv2.minMaxLoc(res)
        return (float(loc[0]) - self.pad[0], float(loc[1]) - self.pad[1]), float(best)

    def _on_floor(self, mm_rgb, dot, fixed_x=None):
        """Standing still, the dot sits just above a floor: only offsets that put it there are
        possible. Of those, the one whose picture matches best: (offset, score) or (None, 0).
        Picks among a handful of candidates instead of every offset, so it works even where the
        window is too small for picture matching alone (The Forest East of Henesys: 232 x 51)."""
        e = self.floor_edges(mm_rgb)
        R = self.render
        if e.shape[0] > R.shape[0] or e.shape[1] > R.shape[1]:
            return None, 0.0
        res = cv2.matchTemplate(R, e, cv2.TM_CCORR_NORMED) if e.sum() >= 20 else             np.zeros((R.shape[0] - e.shape[0] + 1, R.shape[1] - e.shape[1] + 1), np.float32)
        dot_gap = mapgraph.DOT_ABOVE_SURFACE
        best = None
        oxs = [int(round(fixed_x + self.pad[0]))] if fixed_x is not None else range(res.shape[1])
        for ox in oxs:
            if not 0 <= ox < res.shape[1]:
                continue
            fx = dot[0] + ox
            for x0, x1, xs, ys in self.floors:
                if not x0 - 0.5 <= fx <= x1 + 0.5:
                    continue
                oy = int(round(float(np.interp(fx, xs, ys)) - dot_gap - dot[1]))
                if 0 <= oy < res.shape[0]:
                    sc = float(res[oy, ox])
                    if best is None or sc > best[0]:
                        best = (sc, ox, oy)
        if best is None:
            return None, 0.0
        return (best[1] - self.pad[0], best[2] - self.pad[1]), best[0]

    def _slide(self, gray):
        """How far the window scrolled since the last picture (dx, dy), or None."""
        if self._prev is None or self._prev.shape != gray.shape:
            return None
        win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(self._prev, gray, win)
        if resp < 0.1 or abs(sx) > 30 or abs(sy) > 30:
            return None
        # the picture moved by (sx, sy): the window moved the other way
        return -round(sx), -round(sy)

    PIC_NEAR = 10       # px searched around the last offset between full searches
    PIC_FULL = 0.5      # s between full searches
    PIC_GOOD = 900.0    # mean squared grey difference over the picture's pixels: a match

    def _picture(self, gray, near=None):
        """Best window offset by matching against the game's minimap picture: ((ox, oy), mean
        squared difference over the map's drawn pixels) or (None, inf). Masked SSD from three
        correlations: sum M(P-V)^2 = sum MP^2 - 2 sum MP.V + sum M.V^2."""
        MP, MPP, M = self.pic
        H, W = gray.shape
        ax = ay = 0
        if near is not None:
            ax = max(0, int(near[0]) - self.PIC_NEAR)
            ay = max(0, int(near[1]) - self.PIC_NEAR)
            bx = min(M.shape[1], int(near[0]) + self.PIC_NEAR + W)
            by = min(M.shape[0], int(near[1]) + self.PIC_NEAR + H)
            MP, MPP, M = MP[ay:by, ax:bx], MPP[ay:by, ax:bx], M[ay:by, ax:bx]
        if M.shape[0] < H or M.shape[1] < W:
            return None, float("inf")
        V = gray
        ones = np.ones_like(V)
        A = cv2.matchTemplate(MPP, ones, cv2.TM_CCORR)
        B = cv2.matchTemplate(MP, V, cv2.TM_CCORR)
        C = cv2.matchTemplate(M, V * V, cv2.TM_CCORR)
        N = cv2.matchTemplate(M, ones, cv2.TM_CCORR)
        ssd = (A - 2 * B + C) / np.maximum(N, 1.0)
        ssd[N < 0.08 * W * H] = np.inf                   # too little of the map in view to judge
        oy, ox = np.unravel_index(int(np.argmin(ssd)), ssd.shape)
        return (float(ox + ax), float(oy + ay)), float(ssd[oy, ox])

    # Height from the screen (capture.Vision sets this: () -> (world y in screen px, camera
    # resets) or None) and screen px per minimap px. The screen measures how far the character
    # moved up or down exactly; the window can only have moved by that much minus how far the
    # dot moved inside it. On Perion (dot always mid-window, so the window's position is ALL the
    # height there is) the floor guess flipped the window 73-77 px between the stairs and the
    # ground every second, and the picture match once drifted 77 px with the character
    # standing still: every floor was then misread.
    screen = None
    screen_k = 16.0
    SCREEN_TOL = 2.0     # minimap px a guess may differ from the screen's prediction
    _s_last = None       # (screen y, resets, window offset y, dot y in the window)
    screen_locked = False

    def locate(self, mm_rgb, dot=None):
        """Offset (dx, dy) of the visible window inside the full map (minimap px). `dot` = the
        player dot in window coordinates (for the edge rule)."""
        if not self.scrolls:
            return self.offset
        ox, oy = self._locate(mm_rgb, dot)
        sv = self.screen() if self.screen is not None else None
        oy2, self.how = self.screen_fix(oy, dot, sv, self.how, time.time())
        if oy2 != oy:
            self.offset = (ox, oy2)
        return self.offset

    def screen_fix(self, oy, dot, sv, how, now):
        """The window's y offset checked against the screen: (offset, how). Once tracking, the
        screen's prediction is used, not the guess (letting guesses within a px or two through
        let a drifting picture match creep the window 2 px at a time). Guesses only count at
        the map's top/bottom edge (exact) or when the picture match, checked 5 times at least
        0.8 s apart, keeps asking for the same correction (how a wrong start is put right)."""
        prev = self._s_last
        if not (self.scroll_y and sv is not None and dot is not None):
            self._s_last = None
            return oy, how
        edge = "top edge" in how or "bottom edge" in how
        # (only once the reading is known good: the explorer locks it when the character
        # stands on a real floor, and unlocks it when it stands on none - a wrong first guess,
        # 10 px off on a fresh start, was otherwise held for good)
        if prev is not None and self._known and not edge and self.screen_locked:
            moved = (sv[0] - prev[0]) / self.screen_k if sv[1] == prev[1] else 0.0
            pred = min(max(prev[2] + moved - (dot[1] - prev[3]), 0.0), self.max_off[1])
            accept = False
            if "picture" in how and abs(oy - pred) > self.SCREEN_TOL:
                votes = [v for v in getattr(self, "_pic_votes", []) if now - v[0] < 8.0]
                if not votes or now - votes[-1][0] >= 0.8:
                    votes.append((now, oy - pred))
                self._pic_votes = votes
                last = [v[1] for v in votes[-5:]]
                if len(last) == 5 and max(last) - min(last) <= 1.5:
                    self._pic_votes, accept = [], True
                    how += ", picture agreed 5x"
            elif "picture" in how:
                self._pic_votes = []                  # it agrees with the screen again
            if not accept:
                if abs(oy - pred) > 0.5:
                    self.screen_overrides = getattr(self, "screen_overrides", 0) + 1
                    how = (how + ", " if how else "") + "screen"
                oy = pred
        self._s_last = (sv[0], sv[1], oy, dot[1])
        return oy, how

    def _locate(self, mm_rgb, dot=None):
        W, H = self.view
        gray = cv2.cvtColor(np.ascontiguousarray(mm_rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
        if self.pic is not None:
            now = time.time()
            full = not self._known or now - getattr(self, "_pic_full_at", 0) >= self.PIC_FULL
            off, q = self._picture(gray, near=None if full else self.offset)
            if full:
                self._pic_full_at = now
            if off is not None and q <= self.PIC_GOOD:
                self.offset, self.score, self.pic_quality = off, q, q
                self._known = True
                self.how = f"minimap picture ({q:.0f})"
                self._prev = gray
                return self.offset
            if off is not None and not full:             # lost it nearby: look everywhere
                off, q = self._picture(gray)
                self._pic_full_at = now
                if off is not None and q <= self.PIC_GOOD:
                    self.offset, self.score, self.pic_quality = off, q, q
                    self._known = True
                    self.how = f"minimap picture, full search ({q:.0f})"
                    self._prev = gray
                    return self.offset
            self.pic_quality = q
        ox, oy = self.offset
        how = []
        slid = self._slide(gray)
        if slid is not None and self._known:
            ox, oy = ox + slid[0], oy + slid[1]
            how.append("tracked")
        now = time.time()
        if dot is not None:
            self._dots = (self._dots + [(now, dot[0], dot[1])])[-6:]
        standing = len(self._dots) >= 3 and now - self._dots[-3][0] < 1.0 and             max(d[2] for d in self._dots[-3:]) - min(d[2] for d in self._dots[-3:]) < 0.3
        if not self._known or now - self._match_at >= self.RECHECK:
            self._match_at = now
            off, score = self._match(mm_rgb)
            self.score = score
            if off is not None and (not self._known or score >= self.TRUST):
                ox, oy = off
                how.append(f"picture {score:.2f}")
                self._known = True
            elif dot is not None and (standing or not self._known):
                # a weak picture match: use the floors to narrow it down
                fx = None
                if self.scroll_x and dot[0] < W * self.EDGE_ZONE:
                    fx = 0.0
                elif self.scroll_x and dot[0] > W * (1 - self.EDGE_ZONE):
                    fx = self.max_off[0]
                elif self._known or not self.scroll_x:
                    fx = ox if self.scroll_x else 0.0
                off, sc = self._on_floor(mm_rgb, dot, fixed_x=fx)
                if off is not None:
                    ox, oy = off
                    how.append(f"on a floor {sc:.2f}")
                    self._known = True
        # the edge rule wins: exact whenever the window is pushed against a side
        if dot is not None:
            if self.scroll_x:
                if dot[0] < W * self.EDGE_ZONE:
                    ox = 0.0
                    how.append("left edge")
                elif dot[0] > W * (1 - self.EDGE_ZONE):
                    ox = self.max_off[0]
                    how.append("right edge")
            if self.scroll_y:
                if dot[1] < H * self.EDGE_ZONE:
                    oy = 0.0
                    how.append("top edge")
                elif dot[1] > H * (1 - self.EDGE_ZONE):
                    oy = self.max_off[1]
                    how.append("bottom edge")
            if any("edge" in h for h in how):
                self._known = True
        # an axis that doesn't scroll: window = map (any padding is in wzmaps.Transform)
        ox = min(max(ox, 0.0), self.max_off[0]) if self.scroll_x else 0.0
        oy = min(max(oy, 0.0), self.max_off[1]) if self.scroll_y else 0.0
        self.offset = (float(ox), float(oy))
        self.how = ", ".join(how)
        self._prev = gray
        return self.offset
