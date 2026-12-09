"""Safety watcher (ideas from auto-maple's notifier): other players, runes, death.

All checks work on the minimap / status bar of a single frame, so they're cheap enough
to run every hunter tick.
"""
import cv2
import numpy as np

from capture import hp_fraction

# auto-maple's HSV range for the purple rune icon on the minimap (OpenCV HSV, H in 0..180)
RUNE_HSV = ((141, 148, 245), (146, 158, 255))


def _blobs(mask, min_px):
    n, _, st, c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [tuple(cc) for cc, s in zip(c[1:], st[1:]) if s[4] >= min_px]


def other_players(frame, minimap):
    """Red dots on the minimap = other players: list of (x, y) in minimap px."""
    x0, y0, x1, y1 = minimap
    m = frame[y0:y1, x0:x1].astype(int)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    return _blobs((r > 200) & (g < 60) & (b < 60), 4)


def rune(frame, minimap):
    """Rune icon on the minimap, or None."""
    x0, y0, x1, y1 = minimap
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1]), cv2.COLOR_RGB2HSV)
    found = _blobs(cv2.inRange(hsv, RUNE_HSV[0], RUNE_HSV[1]) > 0, 4)
    return found[0] if found else None


class Watcher:
    def __init__(self):
        self.players = 0
        self.rune_at = None
        self.zero_reads = 0
        self.dots = []

    def check(self, frame, minimap):
        """Returns a reason string if the hunt must stop, else None. Prints notable changes."""
        hp = hp_fraction(frame)
        # a nearly empty HP bar can read as 0 once: only call it after 3 reads in a row
        self.zero_reads = self.zero_reads + 1 if hp is not None and hp == 0.0 else 0
        if self.zero_reads >= 3:
            return "character died"
        if minimap is None:
            return None
        self.dots = other_players(frame, minimap)      # (minimap px, the hunter maps them to floors)
        n = len(self.dots)
        if n != self.players:
            print(f"[watch] other players on map: {self.players} -> {n}")
            self.players = n
        r = rune(frame, minimap)
        if r and not self.rune_at:
            print(f"[watch] rune appeared on the minimap at x={r[0]:.0f}, y={r[1]:.0f}")
        self.rune_at = r
        return None
