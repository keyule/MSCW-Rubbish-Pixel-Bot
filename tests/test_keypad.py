"""The on-screen keys: what each button sends, and that nothing stays down."""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fake                                                                # noqa: F401

import keypad                                                              # noqa: E402
from ui import config                                                      # noqa: E402
from expmeter import ExpMeter                                              # noqa: E402
from ui.keypad import BOARD, WAITING, keys_of, layout                      # noqa: E402

KEYS = keys_of(config.DEFAULTS)


class Buttons(unittest.TestCase):
    def setUp(self):
        self.sent, self.said, self.front, self.busy, self.mouse = [], [], True, False, True
        self.pad = keypad.Pad(KEYS, say=self.said.append, busy=lambda: self.busy, game=lambda: 1,
                              send=lambda down, key: self.sent.append(("+" if down else "-") + key),
                              in_front=lambda hwnd: self.front, to_front=lambda hwnd: self.front, mouse_down=lambda: self.mouse)
        self.addCleanup(self.pad.close)

    def until(self, true, secs=3):
        end = time.time() + secs
        while not true() and time.time() < end:
            time.sleep(0.005)
        self.assertTrue(true(), self.sent)

    def idle(self):
        return not self.pad.todo.unfinished_tasks

    def click(self, name, hold=0.0):
        """What it sent, a key sent again left out."""
        self.sent.clear()
        self.pad.press(name)
        self.until(lambda: self.sent)
        time.sleep(hold)
        self.pad.release()
        self.until(self.idle)
        return " ".join(k for i, k in enumerate(self.sent) if k not in self.sent[max(0, i - 1):i])

    def test_the_moves(self):
        for name, want in (("left", "+left -left"), ("jump_left", "+left +space -left -space"),
                           ("jump_right", "+right +space -right -space"), ("drop", "+down +space -space -down"),
                           ("rope_up", "+space -space +up -up"),
                           ("rope_left", "+left +space -space +up -left -up"), ("z", "+z -z")):
            self.assertEqual(self.click(name), want, name)

    def test_every_button_lets_go_of_its_keys(self):
        move, act, rest = layout(KEYS)
        for name, _, _ in (*sum(move, []), *sum(act, []), *rest):
            if name not in self.pad.moves:
                self.assertTrue(config.valid_key(name), name)
            self.click(name)
            self.assertEqual({k[1:] for k in self.sent if k[0] == "+"}, {k[1:] for k in self.sent if k[0] == "-"}, name)

    def test_no_button_twice(self):
        for keys in (KEYS, keys_of({**config.DEFAULTS, "potion_key": "delete", "mp_potion_key": "home"}),
                     keys_of({"profile": "x", "profiles": {"x": {"skill": "c", "chair": "j"}}, "keys": {"npc": "n"}})):
            move, act, rest = layout(keys)
            names = [b[0] for b in (*sum(move, []), *sum(act, []), *rest)]
            self.assertEqual(len(names), len(set(names)))

    def test_the_whole_keyboard(self):
        rows = [[k if isinstance(k, tuple) else (k, 1) for k in row] for row in BOARD]
        self.assertEqual([sum(wide for _, wide in row) for row in rows], [15] * 6, "every row as wide")
        names = [k for row in rows for k, _ in row]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual([k for k in names if not config.valid_key(k)], [])
        self.assertLessEqual({*WAITING, *"abcdefghijklmnopqrstuvwxyz0123456789", "enter", "backspace", "space"}, set(names))

    def test_shift_waits_for_the_next_key(self):
        self.pad.lock("shift", once=True)
        self.until(lambda: "shift" in self.pad.locked)
        time.sleep(keypad.REPEAT * 3)
        self.assertEqual(self.sent, ["+shift"], "(not sent again while it waits)")
        self.assertEqual(self.click("a"), "+a -a -shift")
        self.assertEqual(self.click("a"), "+a -a")
        self.pad.lock("shift")                                             # (right-click: stays)
        self.until(lambda: "shift" in self.pad.locked)
        self.click("a")
        self.assertEqual(self.pad.down, ["shift"])

    def test_a_held_attack_key_is_sent_again_and_an_arrow_is_not(self):
        self.click("ctrl", hold=keypad.REPEAT_AFTER + 0.3)
        self.assertGreater(self.sent.count("+ctrl"), 3)
        self.click("left", hold=keypad.REPEAT_AFTER + 0.2)
        self.assertEqual(self.sent, ["+left", "-left"])

    def test_locked_while_clicking_another(self):
        self.pad.lock("left")
        self.until(lambda: self.pad.locked == ["left"])
        self.assertEqual(self.click("space"), "+space -space")
        self.assertEqual(self.pad.down, ["left"])
        self.click("right")                                               # (never both ways at once)
        self.assertEqual(self.pad.down, [])
        self.pad.lock("left")
        self.until(lambda: self.pad.locked == ["left"])
        self.assertEqual(self.click("left"), "-left", "clicked: unlocked")

    def test_nothing_stays_down_when_the_game_goes_or_the_bot_starts(self):
        for what in ("front", "busy"):
            self.pad.lock("right")
            self.until(lambda: self.pad.locked)
            setattr(self, what, what == "busy")
            self.until(lambda: not self.pad.down)
            self.sent.clear()
            self.pad.press("space")
            self.until(self.idle)
            self.assertEqual((self.sent, bool(self.said[-1])), ([], True))
            self.front, self.busy = True, False

    def test_the_game_goes_in_the_middle_of_a_combo(self):
        self.pad.press("rope_left")
        self.until(lambda: "up" in self.pad.down)
        self.front = False
        self.until(self.idle)
        self.assertEqual(self.pad.down, [])

    def test_a_quick_click_is_long_enough(self):
        for name, key in (("ctrl", "ctrl"), ("jump_left", "space")):
            at = {}
            self.pad.send = lambda down, k: at.setdefault((k, down), time.time())
            self.pad.press(name)
            self.pad.release()
            self.until(self.idle)
            self.assertGreaterEqual(at[key, False] - at[key, True], keypad.SHORTEST - 0.01, name)

    def test_a_mouse_button_let_go_unseen(self):
        self.pad.press("left")
        self.until(lambda: self.pad.down)
        self.mouse = False                                                 # (no release() came)
        self.until(lambda: not self.pad.down)

    def test_closing_lets_go(self):
        self.pad.lock("up")
        self.until(lambda: self.pad.locked)
        self.pad.close()
        self.assertEqual((self.sent[-1], self.pad.down), ("-up", []))


class Exp(unittest.TestCase):
    def meter(self, *exp, name="A", every=30):
        m = ExpMeter()
        for i, e in enumerate(exp):
            m.add(name, e, 1000 + i * every)
        return m

    def test_the_speed(self):
        self.assertEqual(self.meter(0.10, 0.11).read()[0], None, "too early")
        rate, gained = self.meter(0.10, 0.11, 0.12, 0.13, 0.14).read()
        self.assertAlmostEqual(gained, 0.04)
        self.assertAlmostEqual(rate, 1.2)                                  # (4% in 2 minutes)

    def test_a_level_up_a_death_and_a_wrong_look(self):
        self.assertAlmostEqual(self.meter(0.90, 0.95, 0.02, 0.03).read()[1], 0.13)
        self.assertAlmostEqual(self.meter(0.50, 0.42, 0.43).read()[1], 0.01, msg="(a death: nothing gained)")
        self.assertAlmostEqual(self.meter(0.50, 0.00, 0.51, None, 0.52).read()[1], 0.02)

    def test_a_new_start_for_another_character_and_after_a_break(self):
        m = self.meter(0.10, 0.20, 0.30)
        m.add("B", 0.50, 1100)
        self.assertEqual(m.read(), (None, 0.0))
        m = self.meter(0.10, 0.20, 0.30)
        m.add("A", 0.35, 9000)
        self.assertEqual(m.read(), (None, 0.0))

    def test_only_the_last_quarter_of_an_hour_counts(self):
        m = self.meter(*(0.1 + 0.01 * i for i in range(30)), *[0.39] * 40)
        self.assertEqual(m.read()[0], 0.0)


if __name__ == "__main__":
    unittest.main()
