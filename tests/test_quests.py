"""Get to 21's quests: reading the Quest Helper, what to tick in it, the order of the talks."""
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np

import fake                                                                # noqa: F401
from fake import get21

FRAME = np.zeros((807, 1382, 3), np.uint8)
AMHERST, FIELD, SPLIT = "000001010", "000001000", "000000050"


def ocr(*lines):
    """An OCR that reads these lines, top to bottom."""
    return lambda crop: ([([[0, 20 * i]], text, 0.9) for i, text in enumerate(lines)], None)


class Patched(unittest.TestCase):
    def patch(self, thing, name, value):
        self.addCleanup(setattr, thing, name, getattr(thing, name))
        setattr(thing, name, value)


class QuestHelper(Patched):
    def test_counts(self):
        q = get21.quest_helper(FRAME, ocr("Quest Helper (2/5)", "Biggs's Collection of Items",
                                          "18 / 10 Blue Snail Shell", "0 / 1 Orange Mushroom Cap",
                                          "Mai's Final Training", "1/1Orange Mushroom"))
        self.assertEqual(q["counts"], [(18, 10, "Blue Snail Shell"), (0, 1, "Orange Mushroom Cap"),
                                       (1, 1, "Orange Mushroom")])

    def test_a_slash_read_as_something_else(self):
        for text in ("0 / 3 Red Snail", "0 l 3 Red Snail", "0 | 3 Red Snail", "0 I 3Red Snail"):
            self.assertEqual(get21.quest_helper(FRAME, ocr(text))["counts"], [(0, 3, "Red Snail")], text)

    def test_which_item_a_line_is_about(self):
        for text, key in (("Blue Snail Shell", "shell"), ("Orange Mushroom Cap", "cap"), ("Qrange Mushroon", "mush"),
                          ("Stump", None)):
            self.assertEqual(get21._field_key(text), key, text)

    def test_reading_does_not_hold_up_the_hunt(self):
        seen = []
        self.patch(get21, "quest_helper", lambda frame, ocr=None: time.sleep(.2) or seen.append(1) or {"counts": seen})
        self.patch(__import__("capture"), "make_ocr", lambda *a, **k: None)
        reader = get21.QuestReader()
        self.addCleanup(reader.stop)
        t = time.perf_counter()
        self.assertEqual(reader.ask(FRAME), get21.QuestReader.NOTHING)
        self.assertLess(time.perf_counter() - t, 0.05)
        end = time.perf_counter() + 5
        while reader.last is get21.QuestReader.NOTHING and time.perf_counter() < end:
            time.sleep(0.02)
        self.assertEqual(reader.last, {"counts": seen})


class Ticks(unittest.TestCase):
    """The helper holds 5 quests; it was once full of event quests, with no room for Mai's."""
    EVENTS = ["+'[Event Find the Lost Rudol...", "+ [Event] Torr's Antlers", "[Event] Tasty Snowball fro...",
              "[Event] A Gift From Cliff ", "[Event] Maple Claws'Gift Box"]
    HEN, MAI, FINAL, BIGGS = ("+ To Henesys, the Prairie To...", "WIMai's Training", "Mai's Final Training",
                              "Biggs's Collection of It...")

    def plan(self, on, off, *want):
        rows = [(t, 20 * i, True) for i, t in enumerate(on)] + [(t, 200 + 20 * i, False) for i, t in enumerate(off)]
        out, into = get21.tick_plan(rows, want or (get21.MAI,))
        return [t for t, _ in out], [t for t, _ in into]

    def test_full_of_events(self):
        self.assertEqual(self.plan(self.EVENTS, [self.HEN, self.MAI]), (self.EVENTS, [self.MAI, self.HEN]))

    def test_events_are_never_ticked(self):
        self.assertEqual(self.plan([], self.EVENTS + [self.HEN, self.MAI]), ([], [self.MAI, self.HEN]))

    def test_room_for_one(self):
        self.assertEqual(self.plan(self.EVENTS[:4], [self.HEN, self.MAI]), ([], [self.MAI]))

    def test_nothing_missing(self):
        self.assertEqual(self.plan(self.EVENTS[:4] + [self.MAI], self.EVENTS[4:]), ([], []))
        self.assertEqual(self.plan(self.EVENTS, [self.HEN]), ([], []))

    def test_two_quests_wanted(self):
        self.assertEqual(self.plan(self.EVENTS[:4], [self.FINAL, self.BIGGS], get21.MAI, get21.BIGGS),
                         (self.EVENTS[:4], [self.FINAL, self.BIGGS]))

    def test_our_own_quests_stay(self):
        self.assertEqual(self.plan([self.HEN, "a", "b", "c", "d"], [self.MAI]), ([], []))


class Stage(Patched):
    """Whole quest stages with the walking and talking replaced by notes of what was done.
    "|" = the stage was cut short (a rest, a lost window) and started again."""

    def setUp(self):
        self.did, self.world = [], {}
        self.patch(get21, "_char", dict(get21._char, name="A", set=True))
        self.patch(get21, "STEPS_FILE", Path(tempfile.mkdtemp()) / "steps.json")
        self.patch(get21, "go", self.go)
        self.patch(get21, "rain_quiz", self.part("Rain", "quiz lost"))
        self.patch(get21, "pio_quest", self.part("crates", "crates lost", pio=False))
        self.patch(get21, "pio_counts", lambda run: {} if self.world.get("pio") else None)
        self.patch(get21, "has_quest", lambda run, *words: bool(self.world.get("reply")))
        self.run_ = types.SimpleNamespace(c=None, log=lambda *x: None, stop=None, stopped=lambda: False,
                                          fighter=types.SimpleNamespace(log=None), talk=lambda **k: "done",
                                          talk_to=self.talk_to)

    def talk_to(self, mid, name, accept=True, fight=False):
        self.did.append(name)
        self.world.update({"Lucas": {"reply": True}, "Pio": {"pio": True}}.get(name, {}))
        return "accepted"

    def part(self, name, lost, **after):
        def do(run, mid):
            if self.world.pop(lost, None):
                raise RuntimeError("window lost")
            self.did.append(name)
            self.world.update(after)
            return True
        return do

    def go(self, run, mid, to):
        if mid != to:
            self.did.append("->" + {AMHERST: "Amherst", FIELD: "field", SPLIT: "Split", "000000060": "Southperry"}[to])
            if self.world.get("rests") and to == self.world["rest_to"]:
                self.world["rests"] -= 1
                raise get21.LowHP("0.4")
        return True

    def play(self, stage, *starts, **world):
        """Run the stage, restarting it as the bot does, from these maps. What was done, as text."""
        self.world.update(world)
        starts = list(starts)
        for _ in range(8):
            mid = starts.pop(0) if len(starts) > 1 else starts[0]
            try:
                if stage(self.run_, mid):
                    break
            except (get21.LowHP, RuntimeError):
                self.did.append("|")
        return " ".join(self.did)

    def test_amherst(self):
        self.assertEqual(self.play(get21.amherst, AMHERST), "Lucas Rain Pio crates ->Split")

    def test_amherst_from_the_field(self):
        self.assertEqual(self.play(get21.amherst, FIELD), "->Amherst Lucas Rain Pio crates ->Split")

    def test_amherst_with_rests_on_the_way_back(self):
        self.assertEqual(self.play(get21.amherst, AMHERST, FIELD, rests=2, rest_to=SPLIT),
                         "Lucas Rain Pio crates ->Split | ->Split | ->Split")

    def test_amherst_window_lost(self):
        self.assertEqual(self.play(get21.amherst, AMHERST, **{"quiz lost": True}),
                         "Lucas | Rain Pio crates ->Split")

    def test_amherst_window_lost_at_the_crates(self):
        self.assertEqual(self.play(get21.amherst, AMHERST, **{"crates lost": True}),
                         "Lucas Rain Pio | crates ->Split")

    def test_amherst_partly_done_before(self):
        self.assertEqual(self.play(get21.amherst, AMHERST, reply=True, pio=True), "crates ->Split")

    def test_amherst_all_done_before(self):
        self.assertEqual(self.play(get21.amherst, AMHERST, reply=True), "->Split")

    def test_biggs_then_the_field(self):
        self.assertEqual(self.play(get21.biggs_then_field, SPLIT, rests=2, rest_to=FIELD),
                         "->Southperry Biggs ->field | ->field | ->field")


class WhichStage(unittest.TestCase):
    """stage_for(): the map and what's been done decide the stage."""

    def test_a_new_character_starts_at_the_first(self):
        self.assertEqual(get21.stage_for(get21.STAGES[0]["maps"][0])[0], 1)

    def test_no_stage_for_a_strange_map(self):
        self.assertEqual(get21.stage_for("999999999"), (None, None))

    def test_the_same_map_later_on_is_a_later_stage(self):
        there = [i for i, s in enumerate(get21.STAGES, 1) if SPLIT in s["maps"]]
        self.assertGreater(len(there), 1)
        for n in there:
            self.assertEqual(get21.stage_for(SPLIT, progress=n, finished=n - 1)[0], n)

    def test_never_skips_ahead(self):
        """Reviving in Southperry in the middle of the training must not sail off with Shanks."""
        last = max(i for i, s in enumerate(get21.STAGES, 1) if "000000060" in s["maps"])
        self.assertEqual(get21.stage_for("000000060", progress=last - 2, finished=last - 3), (None, None))
        self.assertEqual(get21.stage_for("000000060", progress=last - 1, finished=last - 2), (None, None))


if __name__ == "__main__":
    unittest.main()
