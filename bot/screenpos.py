"""Exact player position from the screen, not just the minimap dot.

The minimap dot moves in whole minimap pixels (~16 screen px) and can't say where inside that
pixel the character is, so every reading is up to ~8 px off. Lining up a hop, a take-off or a
rope grab needed more than that: running leaps landed 57-80% of the time, short hops 40-79%.

This runs a background thread (~60 Hz) that works out, from every frame:

  * where the character's name tag is on screen (template of the logged-in character's tag,
    the same one detect.Detector uses), to the pixel;
  * how far the camera has scrolled, from a handful of small patches of scenery near the
    character's feet tracked from frame to frame. The camera follows the character but lags
    (it keeps scrolling ~0.6-1 s after a stop), so the tag's screen spot alone isn't enough.
    The median of the patches is used, so a pet or monster walking over a few can't drag it.

world x = tag x + camera x is smooth and exact but has an unknown offset; the dot fixes it:
whenever the dot steps from one pixel to the next, the character is right on the line between
them, so that moment pins the offset to ~1 px. Between steps the estimate is kept inside the
dot's pixel. If the tag or the scenery can't be seen the reading falls back to the dot alone,
so it's never worse than before.

Measured on the Fighter in Perion (logs/movement_test/): after a stop the dot stayed put while
the character slid 12-14 px; taps of 0.05 s moved it 2-9 px, most of which the dot never showed.
"""
import threading
import time

import cv2
import numpy as np

import capture

PATCH = 28                 # px, side of a tracked scenery patch
N_PATCHES = 10
SEARCH = 70                # px either way a patch is looked for around its predicted spot
MIN_SCORE = 0.82           # template match score for a patch to count
AGREE_PX = 2.0             # patches this close to the median shift agree with it
MIN_AGREE = 3
TAG_SCORE = 0.6
FRESH_S = 0.08             # a reading older than this isn't used (fall back to the dot)
HIDDEN_FOR = 10.0          # s the name tag may be hidden with its spot worked out from the camera
DOT_LAG = 0.12             # minimap px of slack around the dot's pixel (it can lag a frame)
UI_BOTTOM = 170            # px at the bottom of the window with the chat/status bar
SKIP_RIGHT = 245           # px on the right with the quest helper (top part)


def _white(img):
    return ((img.min(axis=2) > 225) * 255).astype(np.uint8)


class Tracker:
    def __init__(self, vision, tag, scale=16.0, log=print):
        self.v = vision
        self.tag = tag                     # uint8 0/255 mask of the name text
        self.scale = float(scale)          # screen px per minimap px
        self.log = log
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.reset()
        self.latest = None                 # (t, x_mm, y_mm, exact) - exact: from the screen
        self.stats = {"frames": 0, "exact": 0, "resets": 0, "tag_lost": 0, "cam_lost": 0}
        self.thread = threading.Thread(target=self._run, daemon=True, name="screenpos")
        self.thread.start()

    def reset(self):
        self.hist = []                     # [(t, exact x)] over the last 0.25 s: the speed
        self.patches = []                  # [anchor_x, anchor_y, img, last_sx, last_sy, misses]
        self.cam = None                    # (cx, cy): world = screen + cam
        self.raw = None                    # (t, world x, world y) in screen px, up to a constant
        self.raw_hist = []                 # [(t, world y in screen px)] over the last 0.3 s
        self.offset = [None, None]         # minimap px: x_mm = (tag_x + cx) / scale + offset[0]
        self._pinned = [False, False]
        self.last_dot = None
        self.last_tag = None
        self.cam_bad = 0
        self.known = None                  # (t, x_mm, dot y, world x, world y) with the tag last seen
        self.me = None                     # (t, tag x, tag y) on screen, also while it's hidden

    def set_scale(self, scale):
        if scale and abs(float(scale) - self.scale) > 1e-6:
            with self.lock:
                self.scale = float(scale)
                self.offset = [None, None]

    def set_tag(self, tag):
        with self.lock:
            self.tag = tag
            self.last_tag = None

    def close(self):
        self.stop.set()
        if self in _LIVE:
            _LIVE.remove(self)

    # ---- reading ------------------------------------------------------------------------
    def pos(self, max_age=FRESH_S):
        """(x, y) in minimap px - x exact to a screen px or two - or None if there's no
        recent reading (the caller then reads the dot itself)."""
        r = self.latest
        if r is None or time.time() - r[0] > max_age:
            return None
        return (r[1], r[2])

    def velocity(self, span=0.12):
        """Horizontal speed in minimap px/s over the last `span` s (least squares), or None."""
        h = [p for p in list(self.hist) if p[0] >= time.time() - span - 0.02]
        if len(h) < 4 or h[-1][0] - h[0][0] < span * 0.6:
            return None
        t = np.array([p[0] for p in h]) - h[0][0]
        x = np.array([p[1] for p in h])
        return float(np.polyfit(t, x, 1)[0])

    def ahead(self, dt):
        """Where the character will be dt s from now at its current speed - for acting on a
        position: a key pressed now takes a frame or two to show, and the reading is a frame
        old already. (x, y) in minimap px, or None."""
        r = self.latest
        if r is None or not r[3] or time.time() - r[0] > FRESH_S:
            return None
        v = self.velocity() or 0.0
        return (r[1] + v * (time.time() - r[0] + dt), r[2])

    def exact(self, max_age=FRESH_S):
        """True if the latest reading came from the screen (not the dot alone)."""
        r = self.latest
        return bool(r and time.time() - r[0] <= max_age and r[3])

    def on_screen(self, max_age=0.25):
        """(x, y) of the name tag's top centre on screen - worked out from the camera and the
        minimap dot while something hides it (a plant drawn in front of the character) - or None."""
        me = self.me
        return (me[1], me[2]) if me is not None and time.time() - me[0] <= max_age else None

    def _hidden(self, dot, t):
        """Where the hidden name tag is in the world (screen px, like cam): where it was last
        seen, moved as far as the dot has moved. The dot's pixel is 16 screen px wide: x is kept
        where it was until the dot says otherwise, so it's ~8 px off at most while walking."""
        if self.known is None or t - self.known[0] > HIDDEN_FOR or self.cam is None:
            return None
        t0, x, dy, wx, wy = self.known
        now_x = min(max(x, dot[0] - 0.5), dot[0] + 0.5)
        up = dot[1] - dy
        if now_x != x or abs(up) >= 1:
            wx, wy = wx + (now_x - x) * self.scale, wy + (up * self.scale if abs(up) >= 1 else 0)
            self.known = (t0, now_x, dot[1] if abs(up) >= 1 else dy, wx, wy)
        return wx, wy

    # ---- the loop -----------------------------------------------------------------------
    def _run(self):
        while not self.stop.is_set():
            try:
                self._tick()
            except Exception as e:             # (a grab failing during a map change, say)
                self.latest = None
                self.reset()
                if str(e) != getattr(self, "_last_err", None):      # (once: a closed game fails on and on)
                    self.log(f"[screenpos] {type(e).__name__}: {e} - starting over")
                    self._last_err = str(e)
                time.sleep(0.5)

    def _tick(self):
        now = time.time()
        if now >= getattr(self, "_tag_check", 0):        # (another character logged in?)
            self._tag_check = now + 5.0
            name = _character()
            if name != getattr(self, "_tag_name", name):
                tag = _tag_template()
                if tag is not None:
                    self.set_tag(tag)
                    self.reset()
                    self.log(f"[screenpos] now following {name}'s name tag")
            self._tag_name = name
        mm = self.v.minimap
        if mm is None or not self.v.hwnd:
            self.latest = None
            time.sleep(0.05)
            return
        t = time.time()
        f = capture.grab(self.v.hwnd)
        if self.v.minimap != mm:
            return
        dot = capture.player_position(f, mm)
        if dot is None:
            self.latest = None
            self.reset()
            time.sleep(0.02)
            return
        dot = self.v._full(dot, f[mm[1]:mm[3], mm[0]:mm[2]])
        with self.lock:
            self.stats["frames"] += 1
            tag = self._find_tag(f)
            hidden = self._hidden(dot, t) if tag is None else None
            if tag is not None:
                cam = self._camera(f, tag)
                self.me = (t, tag[0], tag[1])
            else:
                self.stats["tag_lost"] += 1
                # (keep following the scenery, or the camera is lost too when the tag is back)
                cam = self._camera(f, (hidden[0] - self.cam[0], hidden[1] - self.cam[1])) if hidden else None
                if cam is not None and self.known is not None:
                    self.me = (t, hidden[0] - cam[0], hidden[1] - cam[1])
            if tag is not None and cam is not None:   # world position in screen px, unpinned
                self.raw = (t, tag[0] + cam[0], tag[1] + cam[1])
                self.raw_hist.append((t, self.raw[2]))
                while self.raw_hist and t - self.raw_hist[0][0] > 0.3:
                    self.raw_hist.pop(0)
            x = self._fuse(dot, tag, cam, 0)
            if tag is not None and cam is not None:
                self.known = (t, x if x is not None else dot[0], dot[1], tag[0] + cam[0], tag[1] + cam[1])
            # (height stays the dot's: fused from the screen it drifted up to ~19 screen px
            # during jumps - the camera's vertical follow fooled it - and jumps measured with
            # it came out 15 px too low)
            y = None
            self.latest = (t, x if x is not None else dot[0], y if y is not None else dot[1], x is not None)
            if x is not None:
                self.hist.append((t, x))
                while self.hist and t - self.hist[0][0] > 0.25:
                    self.hist.pop(0)
            else:
                self.hist = []
            if x is not None:
                self.stats["exact"] += 1
            self.last_dot = dot

    def _find_tag(self, f):
        """Screen x of the name tag's centre (and its top y), or None."""
        h, w = self.tag.shape
        H, W = f.shape[:2]
        top_ui = 30
        if self.last_tag is not None:
            lx, ly = self.last_tag
            x0, y0 = max(0, int(lx - w / 2 - 120)), max(top_ui, int(ly - 140))
            x1, y1 = min(W, int(lx + w / 2 + 120)), min(H - UI_BOTTOM + 20, int(ly + h + 140))
        else:
            x0, y0, x1, y1 = 0, top_ui, W, H - UI_BOTTOM + 20
        if x1 - x0 < w + 2 or y1 - y0 < h + 2:
            self.last_tag = None
            return None
        roi = _white(f[y0:y1, x0:x1])
        mmr = self.v.minimap                     # (the minimap has white text too)
        if mmr is not None:
            roi[max(0, mmr[1] - 40 - y0):max(0, mmr[3] + 5 - y0), max(0, mmr[0] - 5 - x0):max(0, mmr[2] + 5 - x0)] = 0
        res = cv2.matchTemplate(roi, self.tag, cv2.TM_CCOEFF_NORMED)
        _, score, _, (lx, ly) = cv2.minMaxLoc(res)
        if score < TAG_SCORE:
            if self.last_tag is not None:
                self.last_tag = None
                return self._find_tag(f)         # look over the whole screen once
            return None
        self.last_tag = (x0 + lx + w / 2, y0 + ly)
        return self.last_tag

    def _usable(self, sx, sy, f, tag):
        H, W = f.shape[:2]
        if sx < 5 or sy < 32 or sx + PATCH > W - 5 or sy + PATCH > H - UI_BOTTOM:
            return False
        mm = self.v.minimap
        if mm and sx < mm[2] + 10 and sy < mm[3] + 10:
            return False
        if sx + PATCH > W - SKIP_RIGHT and sy < 250:
            return False
        tx, ty = tag                             # not the character itself
        if abs(sx + PATCH / 2 - tx) < 55 and ty - 110 < sy + PATCH and sy < ty + 22:
            return False
        return True

    def _pick_patches(self, f, g, tag, need):
        """New scenery patches with plenty of texture, mostly along the floor under the feet
        (floors are foreground: they scroll with the camera exactly; far backgrounds don't)."""
        H, W = g.shape
        tx, ty = tag
        rows = [ty + 8, ty + 40, ty - 60, ty - 150]
        taken = [(p[3], p[4]) for p in self.patches]
        cands = []
        for k, ry in enumerate(rows):
            for sx in range(10, W - PATCH - 10, PATCH):
                sy = int(ry)
                if not self._usable(sx, sy, f, tag):
                    continue
                if any(abs(sx - a) < PATCH and abs(sy - b) < PATCH for a, b in taken):
                    continue
                p = g[sy:sy + PATCH, sx:sx + PATCH]
                gx = np.abs(np.diff(p, axis=1)).mean() + np.abs(np.diff(p, axis=0)).mean()
                if p.std() < 18 or gx < 6:
                    continue
                cands.append((k, -gx, sx, sy))
        cands.sort()
        out = []
        for k, _, sx, sy in cands:
            if len(out) >= need:
                break
            if any(abs(sx - a) < PATCH * 2 and abs(sy - b) < PATCH for a, b in out):
                continue
            out.append((sx, sy))
        cx, cy = self.cam
        for sx, sy in out:
            self.patches.append([sx + cx, sy + cy, g[sy:sy + PATCH, sx:sx + PATCH].copy(), sx, sy, 0])

    def _camera(self, f, tag):
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
        if self.cam is None:
            self.cam = (0.0, 0.0)
            self.patches = []
            self._pick_patches(f, g, tag, N_PATCHES)
            return self.cam if len(self.patches) >= MIN_AGREE else None
        H, W = g.shape
        found = []
        for p in self.patches:
            ax, ay, img, lsx, lsy, _ = p
            x0, y0 = max(0, int(lsx - SEARCH)), max(0, int(lsy - SEARCH))
            x1, y1 = min(W, int(lsx + PATCH + SEARCH)), min(H, int(lsy + PATCH + SEARCH))
            if x1 - x0 <= PATCH or y1 - y0 <= PATCH:
                p[5] = 99
                continue
            res = cv2.matchTemplate(g[y0:y1, x0:x1], img, cv2.TM_CCOEFF_NORMED)
            _, s, _, (mx, my) = cv2.minMaxLoc(res)
            if s < MIN_SCORE:
                p[5] += 1
                continue
            sx, sy = x0 + mx, y0 + my
            found.append((ax - sx, ay - sy, p, sx, sy))
        if len(found) < MIN_AGREE:
            return self._lost_camera(f, g, tag)
        mx = float(np.median([a[0] for a in found]))
        my = float(np.median([a[1] for a in found]))
        agree = [a for a in found if abs(a[0] - mx) <= AGREE_PX and abs(a[1] - my) <= AGREE_PX]
        if len(agree) < MIN_AGREE or len(agree) < len(found) / 2:
            return self._lost_camera(f, g, tag)
        cx = float(np.mean([a[0] for a in agree]))
        cy = float(np.mean([a[1] for a in agree]))
        ok = {id(a[2]) for a in agree}
        for a in found:
            p = a[2]
            p[3], p[4] = a[3], a[4]
            p[5] = 0 if id(p) in ok else p[5] + 1
        for p in self.patches:                    # (not found this frame: follow the camera)
            if all(p is not a[2] for a in found):
                p[3], p[4] = p[0] - cx, p[1] - cy
        self.cam = (cx, cy)
        self.cam_bad = 0
        # drop patches that keep disagreeing (a monster, a parallax background) or left the view
        self.patches = [p for p in self.patches if p[5] < 6 and self._usable(int(p[3]), int(p[4]), f, tag)]
        if len(self.patches) < N_PATCHES - 3:
            self._pick_patches(f, g, tag, N_PATCHES - len(self.patches))
        return self.cam

    def _lost_camera(self, f, g, tag):
        self.cam_bad += 1
        self.stats["cam_lost"] += 1
        if self.cam_bad >= 4:                     # start again from here: the dot re-pins it
            self.stats["resets"] += 1
            self.cam, self.offset, self.patches = (0.0, 0.0), [None, None], []
            self.known = None                     # (the world's zero moved)
            self._pick_patches(f, g, tag, N_PATCHES)
            self.cam_bad = 0
        return None

    def _fuse(self, dot, tag, cam, axis=0):
        """Exact x (axis 0) or y (axis 1) in minimap px, or None to use the dot. The screen
        gives where the name tag is in the world up to an offset; each step of the dot pins
        that offset (the character is on the line between the dot's old and new pixel)."""
        if tag is None or cam is None:
            return None
        rel = (tag[axis] + cam[axis]) / self.scale
        d = dot[axis]
        last = self.last_dot[axis] if self.last_dot is not None else None
        off = self.offset[axis]
        if off is None:
            off = d - rel                          # (pinned properly at the next dot step)
            self._pinned[axis] = False
        elif last is not None and 0.5 <= abs(d - last) <= 2.5:
            # the dot just stepped: we're on the line between its old pixel and the new one
            # (a jump of 2+ px skipped some lines - the last one crossed is next to the new one)
            want = (d - 0.5 if d > last else d + 0.5) - rel
            if self._pinned[axis]:
                off += 0.5 * (want - off)              # smooth out the odd late step
            else:
                off, self._pinned[axis] = want, True
        v = rel + off
        lo, hi = d - 0.5 - DOT_LAG, d + 0.5 + DOT_LAG
        if v < lo or v > hi:                       # can't be outside the dot's pixel
            if abs(v - min(max(v, lo), hi)) > 1.5:
                # well outside: the camera reading slipped - believe the dot, re-pin later
                self.offset[axis], self._pinned[axis] = d - rel, False
                return None
            off += min(max(v, lo), hi) - v
            v = min(max(v, lo), hi)
        self.offset[axis] = off
        return v


_LIVE = []      # running trackers: only one bot runs at a time, so a new one ends the others


def start(vision, scale=16.0, log=print):
    """Start (or retarget) the tracker on this Vision, with the logged-in character's tag.
    A Vision with no_tracker set (a one-off look at which map we're on) gets none: each of
    those started a tracker that grabbed the screen nonstop for good."""
    vision.y_ref = None                    # (a new map: the height anchor is meaningless)
    if getattr(vision, "no_tracker", False):
        return None
    tag = _tag_template()
    if tag is None:
        log("[screenpos] no name tag template - positions come from the minimap dot only")
        return None
    tr = getattr(vision, "tracker", None)
    if tr is not None and tr.thread.is_alive():
        tr.set_scale(scale)
        tr.set_tag(tag)
        return tr
    for old in list(_LIVE):                # (a run that never closed its tracker)
        old.close()
    tr = Tracker(vision, tag, scale=scale, log=log)
    vision.tracker = tr
    _LIVE.append(tr)
    log(f"[screenpos] tracking the character on screen (scale {scale:g} screen px per minimap px)")
    return tr


TEMPLATES = __import__("pathlib").Path(__file__).resolve().parents[1] / "templates"


def _character():
    try:
        return (TEMPLATES / "last_character.txt").read_text().strip()
    except OSError:
        return ""


def _tag_template():
    name = _character()
    path = TEMPLATES / f"nametag_{name}.png"
    if not name or not path.exists():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    return _white(img[..., ::-1])
