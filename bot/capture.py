"""Screen capture for MapleStory: window frames, minimap location, player position."""
import time
import ctypes
from ctypes import wintypes

import cv2
import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.SetProcessDPIAware()


class GameGone(RuntimeError):
    """There is no MapleStory window (not started, closed or crashed)."""
    def __init__(self):
        super().__init__("MapleStory window not found")


def find_window(title="MapleStory"):
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        raise GameGone
    return hwnd


def window_rect(hwnd):
    r = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(r)):      # (closed since we found it)
        raise GameGone
    return r.left, r.top, r.right, r.bottom


def uncovered(hwnd):
    """False if another window lies over the parts that say who is playing and where (the
    minimap, the status bar): a picture of the screen would show that window instead."""
    if user32.IsIconic(hwnd):
        return False
    l, t, r, b = window_rect(hwnd)
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    user32.WindowFromPoint.restype = user32.GetAncestor.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    spots = ((l + 60, t + 50), (l + 200, t + 120), ((l + r) // 2, b - 25), (l + (r - l) * 2 // 5, b - 25))
    return all(user32.GetAncestor(user32.WindowFromPoint(wintypes.POINT(x, y)), 2) == hwnd for x, y in spots)


def is_foreground(hwnd):
    return user32.GetForegroundWindow() == hwnd


def focus(hwnd):
    import time
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    user32.keybd_event(0x12, 0, 0, 0)  # Alt tap lets SetForegroundWindow succeed
    user32.keybd_event(0x12, 0, 2, 0)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)
    return is_foreground(hwnd)


import threading
_local = threading.local()          # mss handles can't be shared between threads
GRAB_RETRY_FOR = 8.0                # s: keep retrying a failed screen grab this long


def grab_region(left, top, width, height, retry=GRAB_RETRY_FOR):
    """Screen region as an RGB numpy array. Uses mss (~7 ms for the whole window,
    ~3 ms for the minimap); PIL's ImageGrab took ~40 ms for either. If Windows refuses, tries
    again for `retry` s: 0 in the app window's own thread, which freezes meanwhile."""
    import time
    import mss
    deadline = None
    while True:
        sct = getattr(_local, "sct", None)
        if sct is None:
            sct = _local.sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        try:
            shot = sct.grab({"left": left, "top": top, "width": width, "height": height})
            return np.ascontiguousarray(np.asarray(shot)[..., 2::-1])   # BGRA -> RGB
        except mss.exception.ScreenShotError:
            # Windows refused the copy for a moment (BitBlt failed: the screen locking, a UAC
            # prompt, the display changing mode...). It stopped a whole run once - start a
            # fresh handle and try again for a few seconds before giving up
            try:
                sct.close()
            except Exception:
                pass
            _local.sct = None
            now = time.time()
            if not retry:
                raise
            if deadline is None:
                deadline = now + retry
                print("[capture] screen grab failed (BitBlt) - retrying")
            elif now > deadline:
                raise
            time.sleep(0.2)


def grab(hwnd, retry=GRAB_RETRY_FOR):
    """Return the game window as an RGB numpy array (H, W, 3). GameGone if it was closed."""
    l, t, r, b = window_rect(hwnd)
    return grab_region(l, t, r - l, b - t, retry)


def _white_runs(row, min_len, max_gap=0):
    """Start/end x of horizontal runs of pure white at least min_len long. Runs split by gaps
    of up to max_gap px are joined (the mouse pointer resting on a border breaks it up)."""
    w = np.concatenate(([False], row, [False]))
    d = np.diff(w.astype(np.int8))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    runs = []
    for s, e in zip(starts, ends):
        if runs and s - runs[-1][1] <= max_gap:
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
    return [(s, e) for s, e in runs if e - s >= min_len]


BORDER_WHITE = 236          # min brightness of the minimap's white border
MINIMAP_BORDER_GAP = 40     # px of border hidden by the mouse pointer that still counts as border


def find_minimap(frame, search=(0, 30, 600, 500)):
    """Locate the minimap's map area (inside its 1-px pure-white border).

    Returns (x0, y0, x1, y1) in window coordinates, exclusive end, or None. Tries the strict
    border first; if the mouse pointer is resting on the border (no box found), tries again
    allowing small gaps in it.
    """
    return _find_minimap(frame, search, 0) or _find_minimap(frame, search, MINIMAP_BORDER_GAP)


def _find_minimap(frame, search, max_gap):
    x0s, y0s, x1s, y1s = search
    region = frame[y0s:y1s, x0s:x1s].astype(int)
    # near-white grey, not just 255: the border is sometimes drawn with a faint gradient
    # (243 at the left rising to 255), and the strict test lost its left part
    white = (region.min(axis=2) >= BORDER_WHITE) & (region.max(axis=2) - region.min(axis=2) <= 3)
    # Rows that contain a long white run are candidate top/bottom borders.
    rows = {y: _white_runs(white[y], 60, max_gap=max_gap) for y in range(white.shape[0])}
    rows = {y: r for y, r in rows.items() if r}
    ys = sorted(rows)
    found = []
    for i, top in enumerate(ys):
        for s, e in rows[top]:
            for bottom in ys[i + 1:]:
                if bottom - top < 30:
                    continue
                if not any(abs(s2 - s) <= 2 and abs(e2 - e) <= 2 for s2, e2 in rows[bottom]):
                    continue
                inner = white[top + 1:bottom, s + 2:e - 2]
                if inner.mean() > 0.2:  # inside should be mostly map, not white
                    continue
                # another border runs through it: two stacked boxes. (Only white runs across
                # this box count: a bright patch of scenery beside the minimap - white light in
                # The Forest South of Ellinia, x 330-455 - used to hide the minimap completely.)
                if any(y in rows and any(min(e2, e) - max(s2, s) > 0.5 * (e - s) for s2, e2 in rows[y])
                       for y in range(top + 2, bottom - 1)):
                    break
                # a border two rows thick (a near-white row beside the white one): the map
                # starts below the inner row - keeps boxes (and map file names) as before
                t_in, b_in = top, bottom
                if white[top + 1, s + 2:e - 2].mean() > 0.9:
                    t_in = top + 1
                if white[bottom - 1, s + 2:e - 2].mean() > 0.9:
                    b_in = bottom - 1

                # Shrink horizontally past the left/right white border columns.
                # (skip the whole frame edge: it's 3 white columns with a 1-px dark line
                # beside them, which the gap-joined border runs start on)
                # A border column is white over (almost) the box's whole height. Testing one
                # middle row instead let white map art there (sky, icons) count as border: on
                # 2026-11-25 Kerning City Middle Forest II came out 195 px wide instead of 204,
                # every x shifted by 9 and the bot started a second, empty map file.
                col = white[top + 1:bottom, :].mean(axis=0) > 0.8
                left = s
                while left < e and col[left:left + 3].any():
                    left += 1
                right = e - 1
                while right > left and col[max(0, right - 2):right + 1].any():
                    right -= 1
                found.append((x0s + left, y0s + t_in + 1, x0s + right + 1, y0s + b_in))
                break
    if not found:
        return None
    # The header (icon + map name) is also boxed; the map area is the largest box.
    return tuple(int(v) for v in max(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))


def player_position(frame, minimap):
    """Centre of the yellow player dot in minimap pixels, or None."""
    x0, y0, x1, y1 = minimap
    m = frame[y0:y1, x0:x1].astype(int)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    mask = ((r > 220) & (g > 200) & (b < 90)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    # The dot is a small round blob (6x6 px, ~24 px filled). Other yellow bits must not be taken
    # or averaged in: an NPC's "+" quest marker (~5 px) shifted the reading ~9 px up once, and in
    # towns the yellow mushroom-house roofs (Henesys: a 10x6 blob of 29 px, bigger than the dot)
    # were taken for the dot - the bot thought it was 90 px away and stood still. So: the biggest
    # dot-shaped blob; the biggest blob of all only if nothing is dot-shaped.
    w, h, a = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    dotlike = (w >= 4) & (w <= 8) & (h >= 4) & (h <= 8) & (np.abs(w - h) <= 1) & (a >= 0.55 * w * h)
    pool = np.where(dotlike)[0] if dotlike.any() else np.arange(len(a))
    i = 1 + int(pool[np.argmax(a[pool])])
    return float(cen[i][0]), float(cen[i][1])


HP_BAR = (511, 615, 786)   # x0, x1, row of the HP bar in the status bar (window coords)


def hp_fraction(frame):
    """Fraction of the HP bar that is red (0..1), or None if the bar isn't visible."""
    x0, x1, y = HP_BAR
    if frame.shape[0] <= y or frame.shape[1] < x1:
        return None
    row = frame[y, x0:x1].astype(int)
    red = (row[:, 0] > 170) & (row[:, 1] < 90) & (row[:, 2] < 90)
    grey = (abs(row[:, 0] - row[:, 1]) < 12) & (abs(row[:, 1] - row[:, 2]) < 12) & (row[:, 0] > 150)
    if (red | grey).mean() < 0.9:
        # at low HP the bar flashes pale pink (224,150,147): read as "no bar" just when it matters
        r, g, b = row[:, 0], row[:, 1], row[:, 2]
        red |= (r > 170) & (r - g > 40) & (abs(g - b) < 40)
        if (red | grey).mean() < 0.9:   # not the HP bar (UI hidden / different layout)
            return None
    return float(red.mean())


MP_BAR = (619, 724, 786)   # x0, x1, row of the MP bar


def mp_fraction(frame):
    """Fraction of the MP bar that is blue (0..1), or None if the bar isn't visible."""
    x0, x1, y = MP_BAR
    if frame.shape[0] <= y or frame.shape[1] < x1:
        return None
    row = frame[y, x0:x1].astype(int)
    blue = (row[:, 2] > 170) & (row[:, 0] < 90)
    even = (abs(row[:, 0] - row[:, 1]) < 12) & (abs(row[:, 1] - row[:, 2]) < 12)
    grey = even & (row[:, 0] > 150)
    # Every change of MP blinks the bar between nearly black and nearly white for 0.7 s. Its blue part
    # is still the bluish one. (12-26: read as "0" and "no bar", and a mage with MP left used its weapon)
    tint = row[:, 2] - row[:, 0] > 40
    at = np.nonzero(tint)[0]
    if len(at) and at[0] <= 2 and at[-1] - at[0] < len(at) + 2 and (tint | even).mean() >= 0.9:
        return float(tint.mean())
    if (blue | grey).mean() < 0.9:
        return None
    return float(blue.mean())


EXP_ROW = (725, 860, 786)  # x range to search and row of the EXP bar


def exp_fraction(frame):
    """Fraction of the EXP bar filled (0..1), or None if not found."""
    x0, x1, y = EXP_ROW
    if frame.shape[0] <= y or frame.shape[1] < x1:
        return None
    row = frame[y, x0:x1].astype(int)
    filled = (row[:, 1] > 190) & (row[:, 2] < 60) & (row[:, 0] > 140)
    empty = (abs(row[:, 0] - 189) < 6) & (abs(row[:, 1] - 189) < 6) & (abs(row[:, 2] - 189) < 6)
    bar = np.nonzero(filled | empty)[0]
    if len(bar) < 60:
        return None
    span = bar.max() - bar.min() + 1
    return float(filled[bar.min():bar.max() + 1].sum() / span)


class Vision:
    """Caches the minimap location and re-detects it when the player dot disappears."""

    def __init__(self, hwnd=None):
        self.hwnd = hwnd or find_window()
        self.minimap = None
        # minimapview.ViewFinder on big maps whose minimap shows only a scrolling window:
        # positions are then turned into full-map coordinates (set by nav.Navigator)
        self.view = None

    def frame(self):
        return grab(self.hwnd)

    def _full(self, pos, mm_rgb):
        if pos is None or self.view is None or not self.view.scrolls:
            return pos
        tr = self.tracker
        if tr is not None:
            self.view.screen_k = tr.scale
            if self.view.screen is None:
                def screen(tr=tr):
                    r = tr.raw
                    return (r[2], tr.stats["resets"]) if r is not None and time.time() - r[0] < 0.2 else None
                self.view.screen = screen
        dx, dy = self.view.locate(mm_rgb, dot=pos)
        return (pos[0] + dx, pos[1] + dy)

    tracker = None      # screenpos.Tracker: exact x from the screen (set by nav.Navigator)

    def exact(self):
        """True if positions right now come from the screen, exact to a px or two (not just
        the minimap dot, which is ~16 screen px a step)."""
        return bool(self.tracker and self.tracker.exact())

    def me_on_screen(self):
        """(x, feet y, score) of the character on screen, like Detector.player(), while its name
        tag is hidden: from the camera and the minimap dot (screenpos). None if that's lost too."""
        p = self.tracker.on_screen() if self.tracker is not None else None
        return (int(p[0]), int(p[1] - 4), 0.5) if p is not None else None

    REACT_S = 0.05      # s from reading a position to a key press showing in the game

    def player_ahead(self, dt=None):
        """The position predicted dt s ahead (default: the reaction time) from the exact
        position and speed; the plain position if there's no exact reading."""
        tr = self.tracker
        p = tr.ahead(self.REACT_S if dt is None else dt) if tr is not None else None
        if not p:
            return self.player()
        y = self.screen_y()
        return (p[0] + self.map_dx, p[1] if y is None else y)

    map_dx = 0.0        # minimap px added to x so readings match the game data (nav.Layout)

    # Height from the screen. The minimap dot is too coarse to tell stair steps apart (Perion:
    # steps 1-2 minimap px apart, and the dot reads the same floor a px higher or lower from
    # one moment to the next). The screen measures height changes exactly (a jump: 78 px every
    # time) but not where zero is - so the explorer anchors it whenever the character stands
    # on a floor it's sure of (anchor_y), and heights are read relative to that.
    y_ref = None        # (screen world y, minimap y, tracker resets) at the anchor
    y_why = {}          # counts of why the screen height was or wasn't used (testing)
    _y_off_since = None # when the screen height and the dot started disagreeing
    _y_fixed_at = 0.0
    _y_still_off = None # when it started disagreeing with the character standing still

    def anchor_y(self, y):
        """The character is standing at minimap height y right now (a known floor)."""
        tr = self.tracker
        r = tr.raw if tr is not None else None
        if r is not None and time.time() - r[0] < 0.15:
            self.y_ref = (r[2], float(y), tr.stats["resets"])

    def screen_y(self):
        """Height in minimap px from the screen, or None (no anchor, or the camera reading
        was lost since - its zero moved - or it disagrees with the dot)."""
        ref, tr = self.y_ref, self.tracker
        why = self.y_why
        if ref is None or tr is None or tr.raw is None:
            why["no anchor"] = why.get("no anchor", 0) + 1
            return None
        if tr.stats["resets"] != ref[2]:
            why["camera reset"] = why.get("camera reset", 0) + 1
            self.y_ref = None
            return None
        if time.time() - tr.raw[0] > 0.15:
            why["stale"] = why.get("stale", 0) + 1
            return None
        y = ref[1] + (tr.raw[2] - ref[0]) / tr.scale
        dot = tr.latest[2] if tr.latest else None
        now = time.time()
        if dot is not None and abs(y - dot) > 2.0:
            view = self.view
            # (only where the window scrolls up and down: elsewhere - Kerning City scrolls only
            # sideways - the dot's height is sound and it's the screen height that slipped)
            if view is not None and getattr(view, "scrolls", False) and getattr(view, "scroll_y", False) \
                    and now - (self._y_off_since or now) < 20.0:
                # A minimap that shows a scrolling window of the map: the follower sometimes
                # puts the window at the wrong height (Perion: the dot jumped 53 px while the
                # character walked along the ground) - the screen is right. Correct the
                # follower once it's been off for a moment; give up on the screen if the two
                # stay apart for 20 s (then it's the screen that slipped).
                # (only standing still: in the air the dot lags a few px behind, and
                # "correcting" that shifted the window wrongly)
                still = self.y_still(span=0.3, px=1.0)
                if self._y_off_since is None or not still:
                    self._y_off_since = self._y_off_since or now
                    self._y_still_off = now if not still else (self._y_still_off or now)
                elif now - (self._y_still_off or now) >= 0.4 and now - self._y_fixed_at >= 1.0:
                    ox, oy = view.offset
                    view.offset = (ox, oy + round(y - dot))
                    self._y_fixed_at = now
                    why["fixed the minimap window"] = why.get("fixed the minimap window", 0) + 1
                why["screen over dot"] = why.get("screen over dot", 0) + 1
                return y
            why["off the dot"] = why.get("off the dot", 0) + 1
            self.y_ref, self._y_off_since, self._y_still_off = None, None, None
            return None
        self._y_off_since = self._y_still_off = None
        why["ok"] = why.get("ok", 0) + 1
        return y

    def y_exact(self):
        return self.screen_y() is not None

    def y_still(self, span=0.1, px=2.0):
        """True if the screen height hasn't changed by more than px over the last span s
        (standing, or hanging still) - unlike the dot, it shows a landing at once."""
        tr = self.tracker
        if tr is None or not tr.raw_hist:
            return False
        h = [y for t, y in tr.raw_hist if tr.raw_hist[-1][0] - t <= span]
        return len(h) >= 3 and tr.raw_hist[-1][0] - tr.raw_hist[0][0] >= span and max(h) - min(h) <= px

    def player(self, frame=None):
        p = self._player(frame)
        if p is None:
            return p
        y = self.screen_y()
        out = (p[0] + self.map_dx, p[1] if y is None else y)
        tr = self.__dict__.setdefault("trail", __import__("collections").deque(maxlen=400))
        now = time.time()
        if not tr or now - tr[-1][0] >= 0.1:
            tr.append((now, out[0], out[1]))     # (where it went lately: logged on a fall)
        return out

    def recent(self, secs=6.0):
        """[(s ago, x, y)] positions read over the last secs, oldest first."""
        now = time.time()
        return [(now - t, x, y) for t, x, y in getattr(self, "trail", ()) if now - t <= secs]

    def _player(self, frame=None):
        tr = self.tracker
        if tr is not None and self.minimap is not None:
            p = tr.pos()
            if p is not None:
                return p
        if frame is None and self.minimap is not None:
            # Fast path: grab only the minimap area.
            l, t, _, _ = window_rect(self.hwnd)
            x0, y0, x1, y1 = self.minimap
            m = grab_region(l + x0, t + y0, x1 - x0, y1 - y0)
            pos = player_position(m, (0, 0, x1 - x0, y1 - y0))
            if pos is not None:
                return self._full(pos, m)
        frame = self.frame() if frame is None else frame
        if self.minimap is not None:
            pos = player_position(frame, self.minimap)
            if pos is not None:
                x0, y0, x1, y1 = self.minimap
                return self._full(pos, frame[y0:y1, x0:x1])
        self.minimap = find_minimap(frame)
        if not self.minimap:
            return None
        x0, y0, x1, y1 = self.minimap
        return self._full(player_position(frame, self.minimap), frame[y0:y1, x0:x1])


if __name__ == "__main__":
    v = Vision()
    f = v.frame()
    print("minimap:", find_minimap(f))
    print("player:", v.player(f))


_ocr = None
TITLE_SKIP = ("mini map", "minimap", "world")


OCR_THREADS = 2    # per OCR engine. The default (one per core, spinning while idle) made the
                   # two engines burn ~10 of 32 cores: reading the loot corner cost 6.5 CPU-s.


def make_ocr(threads=OCR_THREADS):
    """A RapidOCR engine that stays light on the CPU: a few threads that sleep when idle
    (not one busy-waiting thread per core), no upside-down-text pass (game text is upright),
    and small crops are no longer blown up to 736 px before reading."""
    import onnxruntime as ort
    import rapidocr_onnxruntime.utils as ru
    from rapidocr_onnxruntime import RapidOCR

    def options():
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        o.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return o

    ru.SessionOptions = options
    return RapidOCR(use_angle_cls=False, det_model_path=None,
                    det_limit_side_len=960, det_limit_type="max")


def _ocr_reader():
    """The shared OCR engine for map names and the pop-up check (made on first use), or
    None if RapidOCR isn't installed."""
    global _ocr
    if _ocr is None:
        try:
            _ocr = make_ocr()
        except Exception:
            return None
    return _ocr


def read_map_title(frame, minimap):
    """(region, map name) from the minimap's header, e.g. ("Victoria Road", "Henesys Hunting
    Ground I"), or None if it can't be read. The header sits just above the map area: the
    lowest line of text there is the map's name, the line above it the region."""
    global _ocr
    if minimap is None:
        return None
    try:
        if _ocr_reader() is None:
            return None
        x0, y0, x1, y1 = minimap
        crop = frame[max(0, y0 - 80):y0, max(0, x0 - 20):x1 + 10][..., ::-1]   # RGB -> BGR
        # 3x larger: the title text is tiny. On 60 saved frames from 9 maps: an exact map name
        # 57 times at 3x, 53 at 1x (2x was worse, 42 - "Ground W" for "Ground II")
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        res, _ = _ocr(np.ascontiguousarray(crop))
    except Exception:
        return None
    lines = [(b[0][1], t.strip()) for b, t, sc in res or []
             if float(sc) > 0.6 and t.strip() and t.strip().lower() not in TITLE_SKIP
             and not any(w in t.lower() for w in ("uorl", "world", "worl", "mini"))]
    if not lines:
        return None
    lines.sort()
    i = len(lines) - 1                     # the lowest line is the name...
    try:
        # ...unless another line reads more like a real map name: a player's name tag over
        # the minimap ("w33ds" in Perion) was taken for the map's name
        import difflib
        import wzmaps
        known = {wzmaps._norm(v["name"]) for v in wzmaps.index().values() if v["name"]}
        if known:
            like = lambda t: max((difflib.SequenceMatcher(None, wzmaps._norm(t), k).ratio() for k in known),
                                 default=0)
            # only when it doesn't read like a map name at all: the region line above it
            # ("Victoria Road") is a map name too, and must not win over the real title
            if like(lines[i][1]) < 0.7:
                j = max(range(len(lines) - 1), key=lambda j: (round(like(lines[j][1]), 2), j), default=None)
                if j is not None and like(lines[j][1]) >= 0.7:
                    i = j
    except Exception:
        pass
    name = lines[i][1]
    region = lines[i - 1][1] if i > 0 else ""
    return region, name


def map_slug(name):
    """A file-name key from an OCR'd map name. OCR wobbles on spaces and on a final Roman
    numeral ("Ground I" reads as "Ground!" or "Ground l"), so keep letters/digits only and
    straighten those out."""
    import re
    n = name.strip()
    n = re.sub(r"[!|]$|(?<=[\sI])[l1]$", "I", n)   # a final Roman I misread ("Hill" stays)
    n = re.sub(r"[^A-Za-z0-9]", "", n).lower()
    return n


NAME_BOX = (250, 740, 560, 806)   # x0, y0, x1, y1: job + character name, bottom-left status bar


def read_character_name(frame):
    """(name, box) of the character from the status bar - the lowest text line there, under
    the job - or None. box is in window px."""
    lines = status_lines(frame)
    return lines[-1] if lines else None


def status_lines(frame):
    """[(text, box)] at the left of the status bar, top to bottom: the job, the name."""
    ocr = _ocr_reader()
    if ocr is None or frame.shape[0] < NAME_BOX[3]:
        return []
    x0, y0, x1, y1 = NAME_BOX
    res, _ = ocr(np.ascontiguousarray(frame[y0:y1, x0:x1][..., ::-1]))
    lines = []
    for b, txt, sc in res or []:
        txt = txt.strip()
        if float(sc) < 0.6 or len(txt) < 3 or not txt.isalnum() or txt.upper().startswith(("LV", "HP", "MP", "EXP")):
            continue
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        if min(xs) > 200:                       # name/job sit at the left of this box
            continue
        lines.append((max(ys), txt, (int(min(xs)) + x0, int(min(ys)) + y0, int(max(xs)) + x0, int(max(ys)) + y0)))
    return [(txt, box) for _, txt, box in sorted(lines)]
