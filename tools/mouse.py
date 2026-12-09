import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]

import atexit
import random
import threading
import time

import interception

from capture import Vision, focus, is_foreground, window_rect
from controller import NotFocused, Stopped  # reuse the same exception types


class Mouse:
    def __init__(self, vision=None, stop_event=None, focus_window=True):
        # Add mouse capture (controller.py only grabs the keyboard). Safe to call
        # even if the keyboard was already captured elsewhere.
        interception.auto_capture_devices(mouse=True)
        self.vision = vision or Vision()
        self.stop_event = stop_event or threading.Event()
        if focus_window and not focus(self.vision.hwnd):
            raise NotFocused("could not focus ResearchServer")

    # --- low level -------------------------------------------------------
    def check_stop(self):
        if self.stop_event.is_set():
            raise Stopped("stopped by the user")

    def _guard(self):
        self.check_stop()
        if not is_foreground(self.vision.hwnd):
            import ctypes
            u = ctypes.windll.user32
            h = u.GetForegroundWindow()
            buf = ctypes.create_unicode_buffer(256)
            u.GetWindowTextW(h, buf, 256)
            raise NotFocused(f"ResearchServer lost focus to window '{buf.value}'")

    def _to_screen(self, x, y):
        """Window-relative pixel -> absolute screen pixel."""
        l, t, _, _ = window_rect(self.vision.hwnd)
        return int(round(l + x)), int(round(t + y))

    def position(self):
        """Current cursor position in window pixels."""
        sx, sy = interception.mouse_position()
        l, t, _, _ = window_rect(self.vision.hwnd)
        return sx - l, sy - t

    # --- actions ---------------------------------------------------------
    def move_to(self, x, y, jitter=2, duration=None, arc=0.12):
        """Smoothly glide the cursor to window pixel (x, y).

        The motion is interpolated point-by-point with real pauses (interception's
        own move_to sends a single absolute jump, i.e. a teleport), eased in and
        out and bowed sideways by a little so it reads as a hand, not a line.

        duration : seconds for the whole move; None scales with distance.
        jitter   : +-px of slop on the landing point.
        arc      : sideways bow as a fraction of the travel distance (0 = straight).
        """
        self._guard()
        if jitter:
            x += random.uniform(-jitter, jitter)
            y += random.uniform(-jitter, jitter)
        ex, ey = self._to_screen(x, y)
        sx, sy = interception.mouse_position()
        dist = ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5
        if dist < 1.5:
            interception.move_to(ex, ey)
            return
        if duration is None:
            duration = min(0.9, 0.12 + dist / 1600) * random.uniform(0.85, 1.15)
        steps = max(12, min(120, int(dist / 6)))
        # perpendicular control offset -> a gentle quadratic-bezier bow
        ox, oy = -(ey - sy), (ex - sx)                      # perpendicular vector
        bow = arc * dist * random.uniform(-1, 1) / (dist or 1)
        cx, cy = (sx + ex) / 2 + ox * bow, (sy + ey) / 2 + oy * bow
        for i in range(1, steps + 1):
            self.check_stop()
            t = i / steps
            e = t * t * (3 - 2 * t)                          # smoothstep ease
            mt = 1 - e
            px = mt * mt * sx + 2 * mt * e * cx + e * e * ex
            py = mt * mt * sy + 2 * mt * e * cy + e * e * ey
            interception.move_to(int(round(px)), int(round(py)))
            time.sleep(duration / steps)

    def move_screen(self, sx, sy):
        """Move to an absolute screen pixel (when you already have screen coords)."""
        self._guard()
        interception.move_to(int(sx), int(sy))

    def move_rel(self, dx, dy):
        self._guard()
        interception.move_relative(int(dx), int(dy))

    def click(self, x=None, y=None, button="left", clicks=1, jitter=2):
        """Click, optionally moving to window pixel (x, y) first."""
        if x is not None:
            self.move_to(x, y, jitter=jitter)
            time.sleep(random.uniform(0.04, 0.09))   # settle before the press
        self._guard()
        interception.click(button=button, clicks=clicks,
                           interval=random.uniform(0.06, 0.12))

    def right_click(self, x=None, y=None, **kw):
        self.click(x, y, button="right", **kw)

    def drift(self, x, y, radius=60, steps=4):
        """Wander the cursor to roughly (x, y) in a few loose hops, pausing
        between them - looks like an idle hand, not a straight dash."""
        for _ in range(steps):
            self.move_to(x + random.uniform(-radius, radius),
                         y + random.uniform(-radius, radius), jitter=0)
            time.sleep(random.uniform(0.15, 0.4))
        self.move_to(x, y)


def _demo():
    try:
        m = Mouse()
    except NotFocused as e:
        raise SystemExit(str(e))
    l, t, r, b = window_rect(m.vision.hwnd)
    cx, cy = (r - l) // 2, (b - t) // 2
    print(f"window {r-l}x{b-t}, drifting around centre ({cx},{cy}) - move mouse manually to stop")
    try:
        for _ in range(5):
            m.drift(cx, cy, radius=120)
            print("  at", m.position())
    except (Stopped, NotFocused) as e:
        print("stopped:", e)


if __name__ == "__main__":
    _demo()
