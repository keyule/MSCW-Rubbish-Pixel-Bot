"""Reading who is playing, and putting ability points where the Character page says."""
import shutil
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

import fake
from fake import GameTest

import capture                                                             # noqa: E402
import abilities                                                           # noqa: E402
import character                                                           # noqa: E402

IMAGES = fake.ROOT / "tests" / "images"


def plan(rest="STR", **goals):
    return abilities.plan_of({"stat_points": {"on": True, "rest": rest, "goals": {
        k: {"mode": m, "n": n} for k, (m, n) in goals.items()}}})


class Level(unittest.TestCase):
    def frame(self, digits_mask):
        """A frame with these level boxes on the status bar."""
        f = np.zeros((807, 1382, 3), np.uint8)
        h, w = digits_mask.shape
        cell = np.where(digits_mask[..., None] > 0, 255, np.uint8([255, 140, 0]))
        for x in range(character.CELL, w, character.PITCH):
            cell[:, x] = 0                                                  # (the gap between two boxes)
        f[770:770 + h, 340:340 + w] = cell
        return f

    def test_every_level_digit_by_digit(self):
        for n in range(1, 15):
            m = cv2.imread(str(character.LV_DIR / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127
            self.assertEqual(character.read_level(self.frame(m)), n)

    def test_a_level_never_seen_before(self):
        f = np.zeros((807, 1382, 3), np.uint8)
        f[760:805, 320:430] = cv2.imread(str(IMAGES / "bar_level33.png"))[..., ::-1]
        self.assertEqual(character.read_level(f), 33)

    def test_hidden_is_unknown_not_a_guess(self):
        self.assertIsNone(character.read_level(np.zeros((807, 1382, 3), np.uint8)))
        self.assertIsNone(character.read_level(np.zeros((100, 100, 3), np.uint8)))


class FreshDownload(GameTest):
    """The name pictures are private: a new PC has none (12-27: it crashed on Start there)."""

    def setUp(self):
        super().setUp()
        import detect
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.patch(detect, "TEMPLATES", self.dir)
        self.patch(detect, "time", fake.sim.CLOCK)
        self.d = detect.Detector(mobs=[])
        self.frame = np.zeros((806, 1382, 3), np.uint8)
        tag = np.zeros((10, 42), np.uint8)
        for i, letter in enumerate("NewOne"):
            cv2.putText(tag, letter, (i * 7, 9), cv2.FONT_HERSHEY_PLAIN, 0.7, 255)
        tag = (tag > 60) * np.uint8(255)
        self.box = (300, 780, 341, 789)
        self.frame[780:790, 300:342] = tag[..., None]
        self.frame[400:410, 600:642] = tag[..., None]          # (the same above the character)
        self.reads = []
        self.patch(capture, "read_character_name", lambda f: self.reads.pop(0) if self.reads else None)
        self.vision = types.SimpleNamespace(frame=lambda: self.frame)

    def test_no_name_yet(self):
        self.assertIsNone(self.d.player(self.frame))

    def test_learns_the_name_and_finds_the_character(self):
        self.reads = [None, None, ("NewOne", self.box)]        # (something over it at first)
        self.assertEqual(self.d.wait_for_character(self.vision, log=self.lines.append), "NewOne")
        self.assertTrue((self.dir / "nametag_NewOne.png").exists())
        self.assertAlmostEqual(self.d.player(self.frame)[0], 621, delta=3)
        self.assertEqual(len(self.said("can't read the name")), 1)

    def test_says_what_is_wrong(self):
        with self.assertRaisesRegex(RuntimeError, "can't read your character's name") as e:
            self.d.wait_for_character(self.vision)
        self.assertNotIn("1382x806", str(e.exception))
        self.frame = np.zeros((768, 1366, 3), np.uint8)
        with self.assertRaisesRegex(RuntimeError, "1366x768.*1382x806"):
            self.d.wait_for_character(self.vision)


class Numbers(unittest.TestCase):
    def read(self, name):
        f = np.zeros((807, 1382, 3), np.uint8)
        im = cv2.imread(str(IMAGES / name))[..., ::-1]
        f[290:290 + im.shape[0], 370:370 + im.shape[1]] = im
        return abilities.read_window(f, abilities._find(f, "stat_str"))

    def test_reads_the_stat_window_without_the_equipment(self):
        self.assertEqual(self.read("stats_level4.png"), (dict(STR=12, DEX=5, INT=4, LUK=4), 15))
        self.assertEqual(self.read("stats_level33.png"), (dict(STR=147, DEX=27, INT=4, LUK=4), 3))

    def test_a_sum_that_is_wrong_is_a_misread(self):
        self.assertEqual(abilities.base_value("153 (147+6)"), 147)
        self.assertEqual(abilities.base_value("40 (43-3)"), 43)
        for bad in ("153 (117+6)", "15B", "", "(147+6)"):
            self.assertIsNone(abilities.base_value(bad), bad)


class Plan(unittest.TestCase):
    have = dict(STR=50, DEX=27, INT=4, LUK=4)

    def test_nothing_set_means_all_strength(self):
        p = abilities.plan_of({})
        self.assertEqual((p["on"], abilities.split(5, self.have, p, 20)), (False, [("STR", 5)]))

    def test_goals_first_the_rest_after(self):
        p = plan(DEX=("to", 30))
        self.assertEqual(abilities.split(5, self.have, p, 20), [("DEX", 3), ("STR", 2)])
        self.assertEqual(abilities.split(2, self.have, p, 20), [("DEX", 2)])
        self.assertEqual(abilities.split(5, {**self.have, "DEX": 30}, p, 20), [("STR", 5)])

    def test_a_goal_that_follows_the_level(self):
        p = plan("INT", LUK=("level", 3))
        self.assertEqual(abilities.split(5, {**self.have, "LUK": 21}, p, 20), [("LUK", 2), ("INT", 3)])
        self.assertEqual(abilities.split(5, self.have, p, None), [("INT", 5)])       # (level not known)

    def test_the_rest_can_be_kept(self):
        self.assertEqual(abilities.split(5, self.have, plan(None, DEX=("to", 28)), 20), [("DEX", 1)])

    def test_odd_settings_are_ignored(self):
        p = abilities.plan_of({"stat_points": {"goals": {"DEX": {"mode": "to", "n": "x"}, "LUK": None}, "rest": "HP"}})
        self.assertEqual((p["goals"], p["rest"], p["key"]), ({}, None, "s"))


class Spending(GameTest):
    """abilities.spend against a stat window of our own."""

    def start(self, have, points, plan, broken=None, unreadable=False, hidden=()):
        """hidden: which looks at the window (0, 1, 2...) can't read DEX."""
        w = types.SimpleNamespace(have=dict(have), points=points, open=False, clicks=[], keys=[], looks=0)
        self.patch(abilities.time, "sleep", lambda s: None)
        self.patch(abilities, "_find", lambda f, name: (500, 300) if w.open else None)

        def read_window(f, label):
            w.looks += 1
            if unreadable:
                return {k: None for k in w.have}, None
            return {**w.have, **({"DEX": None} if w.looks - 1 in hidden else {})}, w.points
        self.patch(abilities, "read_window", read_window)
        self.patch(character, "remember", lambda who, **facts: w.keys.append(("saved", who, facts)))

        def click(x, y, jitter=0):
            k = abilities.STATS[(y - 300) // abilities.ROW]
            w.clicks.append(k)
            if w.points:
                w.have[broken or k] += 1
                w.points -= 1

        def frame():                                              # (the blind way looks at pixels)
            f = np.zeros((807, 1382, 3), np.uint8)
            f[290:400, 520:620] = w.points * 50
            return f
        self.patch(abilities, "_mouse", lambda c: types.SimpleNamespace(click=click, move_to=lambda x, y: None))

        def tap(key):
            w.keys.append(key)
            w.open = not w.open
        c = types.SimpleNamespace(release_all=lambda: None, tap=tap, vision=types.SimpleNamespace(frame=frame))
        w.added = abilities.spend(c, plan, log=print, level=20, who="A")
        return w

    HAVE = dict(STR=50, DEX=27, INT=4, LUK=4)

    def test_goal_then_rest_and_the_window_is_closed(self):
        w = self.start(self.HAVE, 5, plan(DEX=("to", 30)))
        self.assertEqual((w.added, w.have["DEX"], w.have["STR"], w.points), ({"DEX": 3, "STR": 2}, 30, 52, 0))
        self.assertEqual(w.clicks, ["DEX"] * 3 + ["STR"] * 2)               # (not one click too many)
        self.assertEqual([k for k in w.keys if isinstance(k, str)], ["s", "s"])
        self.assertFalse(w.open)

    def test_what_it_read_is_remembered(self):
        w = self.start(self.HAVE, 0, plan())
        self.assertEqual((w.added, w.clicks), ({}, []))
        self.assertIn(("saved", "A", {"stats": self.HAVE, "points": 0, "level": 20}), w.keys)

    def test_numbers_that_do_not_add_up_stop_it(self):
        w = self.start(self.HAVE, 5, plan(DEX=("to", 40)), broken="LUK")
        self.assertLessEqual(len(w.clicks), 3)
        self.assertFalse(w.open)

    def test_a_number_it_cannot_read_is_no_reason_to_click_again(self):
        """(The click had counted: DEX went to 31 of 30, and points can't be taken back.)"""
        for hidden in ((1,), (1, 2), (1, 2, 3), (0, 2), (1, 5)):
            with self.subTest(hidden=hidden):
                w = self.start({**self.HAVE, "DEX": 29}, 5, plan(None, DEX=("to", 30)), hidden=hidden)
                self.assertEqual((w.have["DEX"], w.added, w.clicks), (30, {"DEX": 1}, ["DEX"]))

    def test_a_number_that_stays_unreadable_stops_it(self):
        w = self.start(self.HAVE, 5, plan(DEX=("to", 40)), hidden=range(1, 99))
        self.assertEqual((w.clicks, w.open), (["DEX"], False))
        self.assertTrue(self.said("can't read DEX"))

    def test_unreadable_with_goals_spends_nothing(self):
        w = self.start(self.HAVE, 5, plan(DEX=("to", 40)), unreadable=True)
        self.assertEqual((w.added, w.clicks), ({}, []))
        self.assertTrue(self.said("can't read the numbers"))

    def test_unreadable_without_goals_still_puts_all_into_one(self):
        w = self.start(self.HAVE, 5, plan("STR"), unreadable=True)
        self.assertEqual((w.added, w.points), ({"STR": 5}, 0))


class Hunting(GameTest):
    def hunter(self, plan, until=None):
        g = self.game()
        h = self.stage(g)
        h.stat_plan, h.until_level, self.spent = plan, until, []
        self.patch(abilities, "spend", lambda c, p, **k: self.spent.append(k["level"]))
        return h

    def levels(self, h, *seen):
        it = iter(seen)
        self.patch(character, "read_level", lambda f: next(it))
        for _ in seen:
            h.note_level(None)

    def test_points_only_after_a_level_up(self):
        h = self.hunter(plan())
        self.levels(h, 20, 20, 20, None, 20, 20)
        self.assertFalse(h.points_due)
        self.levels(h, 21, 21)
        self.assertTrue(h.points_due and h.spend_points())
        self.assertEqual((self.spent, h.points_due), ([21], False))

    def test_switched_off_the_window_stays_shut(self):
        h = self.hunter(abilities.plan_of({}))
        self.levels(h, 20, 20, 21, 21)
        self.assertFalse(h.spend_points())
        self.assertEqual(self.spent, [])

    def test_one_odd_read_is_not_a_level_up(self):
        h = self.hunter(plan())
        self.levels(h, 20, 20, 29, 20, 20)
        self.assertEqual((h.level, h.points_due), (20, False))

    def test_stops_at_the_goal_level(self):
        h = self.hunter(plan(), until=21)
        self.levels(h, 20, 20)
        self.assertFalse(h.goal_reached)
        self.levels(h, 21, 21)
        self.assertTrue(h.goal_reached)

    def test_a_goal_already_passed_does_not_stop_it(self):
        h = self.hunter(plan(), until=15)
        self.levels(h, 20, 20, 21, 21)
        self.assertFalse(h.goal_reached)


if __name__ == "__main__":
    unittest.main()
