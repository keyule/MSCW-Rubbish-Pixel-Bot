"""MapleStory closed (or crashed) while Mesos Watch is open. The live picture waited 8 s for a window
that was gone, again and again, in the app window's own thread: the app hung until it was closed (12-25)."""
import time
import types
import unittest
from unittest import mock

from fake import GameTest, hunt

import alert
import capture

GONE = 0x7FFFFFF0                                               # (no window has this handle)


class Grab(unittest.TestCase):
    def test_a_closed_window_fails_at_once(self):
        t = time.perf_counter()
        with self.assertRaises(capture.GameGone):
            capture.grab(GONE)
        self.assertLess(time.perf_counter() - t, 0.5)

    def refused(self, times):
        """mss whose first so many grabs Windows refuses."""
        import mss
        left = [times]

        def grab(box):
            left[0] -= 1
            if left[0] >= 0:
                raise mss.exception.ScreenShotError("BitBlt failed")
            import numpy as np
            return np.zeros((box["height"], box["width"], 4), np.uint8)
        capture._local.sct = None
        self.addCleanup(setattr, capture._local, "sct", None)
        fake = types.SimpleNamespace(grab=grab, close=lambda: None)
        return mock.patch.multiple(mss, create=True, MSS=lambda: fake, mss=lambda: fake)

    def test_the_bot_tries_again_the_window_does_not(self):
        import mss
        with self.refused(2), mock.patch("builtins.print"):
            self.assertEqual(capture.grab_region(0, 0, 8, 6).shape, (6, 8, 3))
        with self.refused(2):
            with self.assertRaises(mss.exception.ScreenShotError):
                capture.grab_region(0, 0, 8, 6, retry=0)


class Hunt(GameTest):
    def test_the_bot_stops_and_says_so(self):
        """Wherever in its loop it finds out."""
        told, now = [], [1000.0]
        self.patch(alert, "alert", lambda text, *x: told.append(text))
        self.patch(hunt, "game_window_alive", lambda hwnd: False)
        self.patch(capture, "is_foreground", lambda hwnd: False)
        self.patch(hunt, "time", types.SimpleNamespace(
            time=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))

        def gone(*x):
            raise capture.GameGone
        base = next(c for c in vars(hunt).values() if isinstance(c, type) and "wait_for_focus" in vars(c))
        for where in ("map_changed", "tick", "watchdog"):
            told.clear()
            fine = lambda *x, **k: False
            h = types.SimpleNamespace(
                goal_reached=False, stats={}, tick=fine, watchdog=fine, stop_moving=fine, close=fine, set_intent=fine,
                n=types.SimpleNamespace(map_changed=fine), explorer=types.SimpleNamespace(draw=fine),
                loot=types.SimpleNamespace(items={}, mesos=0),
                c=types.SimpleNamespace(check_stop=fine, release_all=fine, skill_uses=0,
                                        vision=types.SimpleNamespace(hwnd=GONE)))
            setattr(h.n if where == "map_changed" else h, where, gone)
            h.game_gone = types.MethodType(base.game_gone, h)
            h.wait_for_focus = types.MethodType(base.wait_for_focus, h)
            base.run(h, 600)
            self.assertEqual(len(told), 1, where)
            self.assertIn("closed", told[0])


if __name__ == "__main__":
    unittest.main()
