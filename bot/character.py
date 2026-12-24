"""Who is playing: name, job and level, read off the status bar at the bottom of the game.

The level's digits are always the same pictures (templates/ui/level/<n>.png: 0-9 cut from 1-10),
so reading it takes well under a millisecond and works at any level. Name and job are text: read
with OCR, and only again when those pixels change (a login, a job change).

What is known about each character is kept in logs/characters.json (private, never uploaded): job,
level, and the ability points from the last time its stat window was open (abilities.py).
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LV_DIR = ROOT / "templates" / "ui" / "level"
LV_AREA = (320, 760, 430, 805)    # window px (x0, y0, x1, y1) around the level's orange boxes
CELL, PITCH = 11, 12              # px: a digit's box, and from one box to the next
FILE = ROOT / "logs" / "characters.json"

_digits = None


# ---- level -------------------------------------------------------------------------------------
def level_mask(frame):
    """The white strokes inside the level's orange boxes (a 0/1 array cut to them), or None."""
    x0, y0, x1, y1 = LV_AREA
    reg = frame[y0:y1, x0:x1].astype(int)
    if reg.size == 0:
        return None
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    ys, xs = np.where((r > 200) & (b < 80) & (g > 80) & (g < 190))
    if len(xs) < 20:
        return None
    box = reg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return (box.min(2) > 190).astype(np.uint8)


def digits():
    """{0..9: its picture}"""
    global _digits
    if _digits is None:
        def pic(n):
            im = cv2.imread(str(LV_DIR / f"{n}.png"), cv2.IMREAD_GRAYSCALE)
            return None if im is None else (im > 127).astype(np.uint8)
        out = {n: pic(n) for n in range(1, 10)}
        ten = pic(10)
        out[0] = None if ten is None else ten[:, PITCH:PITCH + CELL]
        _digits = {n: p for n, p in out.items() if p is not None}
    return _digits


def read_level(frame):
    """The level on the status bar, or None (hidden, or not a clean read)."""
    m = level_mask(frame)
    if m is None or (m.shape[1] + 1) % PITCH:
        return None
    n = 0
    for x in range(0, m.shape[1], PITCH):
        cell = m[:, x:x + CELL]
        d = next((d for d, p in digits().items() if p.shape == cell.shape and np.count_nonzero(p != cell) <= 2), None)
        if d is None:
            return None
        n = n * 10 + d
    return n or None


# ---- name and job ------------------------------------------------------------------------------
def known_name(name):
    """A status-bar read matched to a character already seen (templates/nametag_<name>.png):
    the read drops a letter now and then - "SnailFan" came out "SnalFan", and with no name tag
    for that the position tracker fell back to the minimap dot and walked back and forth past
    every portal. No close match: the read as it is."""
    import difflib
    if not name:
        return name
    known = [q.stem[len("nametag_"):] for q in (ROOT / "templates").glob("nametag_*.png")]
    if name in known:
        return name
    like = lambda k: difflib.SequenceMatcher(None, k.lower(), name.lower()).ratio()
    best = max(known, key=like, default=None)
    return best if best and like(best) >= 0.8 else name


class Reader:
    """Name, job and level from frame after frame, cheaply. A level counts once two reads in a
    row agree; a name or job is kept until the next one is read."""

    RETRY = 5.0          # s between tries while the name can't be read

    def __init__(self):
        self.name = self.job = self.level = None
        self._lv = self._text = None
        self._next = 0.0

    def look(self, frame):
        from capture import NAME_BOX, status_lines
        lv = read_level(frame)
        if lv is not None and lv == self._lv:
            self.level = lv
        self._lv = lv
        x0, y0, x1, y1 = NAME_BOX
        text = frame[y0:y1, x0 + 120:x0 + 260].min(axis=2) > 170           # (just the white letters)
        same = self._text is not None and text.shape == self._text.shape and \
            np.count_nonzero(text != self._text) <= 6
        if text.any() and (not same or self.name is None) and time.time() >= self._next:
            lines = status_lines(frame)
            if lines:
                self._text = text
                name = known_name(lines[-1][0])
                if name != self.name:
                    self.level = lv
                self.name, self.job = name, lines[-2][0] if len(lines) > 1 else None
            else:
                self._next = time.time() + self.RETRY
        return self


# ---- what is remembered per character ------------------------------------------------------------
def _all():
    try:
        d = json.loads(FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def recall(name):
    return dict(_all().get(name) or {}) if name else {}


def remember(name, **facts):
    if not name:
        return
    d = _all()
    d.setdefault(name, {}).update(facts, at=time.strftime("%Y-%m-%d %H:%M"))
    try:
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_text(json.dumps(d, indent=1))
    except OSError:
        pass
