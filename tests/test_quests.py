"""Get to 21's quests: reading the Quest Helper, what to tick in it, the order of the talks."""
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

import fake                                                                # noqa: F401
from fake import need_map, get21

import abilities                                                           # noqa: E402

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


class Counting(Patched):
    """Hunting for a quest until the Quest Helper has shown it done - on three readings, not one."""

    def helper(self, *readings):
        """The Quest Helper reads these, one after the other; the last one from then on."""
        left, self.asked = [{"lines": lines, "counts": counts} for lines, counts in readings], 0

        def read(run):
            self.asked += 1
            return left.pop(0) if len(left) > 1 else {**left[0]}
        self.patch(get21, "read_helper", read)

    def test_one_misread_is_not_done(self):
        sure = get21.SureCounts()
        for have in (1, 10, 1, 2, 10, 10, 3, 4):
            sure.add({}, {"shell": have})
        self.assertEqual(sure.best, {"shell": 3})

    def test_a_line_missed_does_not_undo_it(self):
        sure = get21.SureCounts()
        for counts in ({"shell": 10}, {"shell": 10}, {}, {"shell": 10}, {}, {"shell": 1}):
            sure.add({}, counts)
        self.assertEqual(sure.best, {"shell": 10})

    def test_the_same_reading_twice_is_one(self):
        sure, reading = get21.SureCounts(), {}
        for _ in range(5):
            sure.add(reading, {"shell": 10})
        self.assertEqual(sure.best, {})

    def mai(self, blue):
        return ["Mai's Training"], [(blue, 10, "Blue Snail"), (10, 10, "Shroom"), (5, 5, "Red Snail")]

    def stage(self, stage, hunt):
        self.patch(get21, "time", types.SimpleNamespace(sleep=lambda s: None, time=time.time))
        self.patch(get21.character, "read_level", lambda f: 5)
        self.patch(get21, "retick_quests", lambda *a: None)
        self.patch(get21, "hunt_mobs", hunt)
        self.patch(get21, "talk_to_each", lambda name: lambda run, mid: self.did.append(name) or True)
        self.patch(get21, "get_mai_final", lambda run, mid: True)
        self.patch(get21, "go", lambda run, mid, to: True)
        self.did = []
        run = types.SimpleNamespace(c=types.SimpleNamespace(vision=types.SimpleNamespace(frame=lambda: FRAME)),
                                    log=lambda *x: None, stopped=lambda: False)
        return stage(run, SPLIT)

    def test_mais_training_with_a_misread(self):
        looks = []

        def hunt(run, until, **k):
            while not until():
                looks.append(1)
            return True
        # (six looks before the hunt: Lucas's reply, is it listed, which one, and three times: done already?)
        self.helper(*[self.mai(1)] * 6, self.mai(10), self.mai(2), self.mai(3), self.mai(10))
        self.assertTrue(self.stage(get21.split_road_back, hunt))
        self.assertGreaterEqual(len(looks), 4)
        self.assertEqual(self.did, ["Mai"])

    def test_mais_training_done_before_a_restart(self):
        self.helper(self.mai(10))
        self.assertTrue(self.stage(get21.split_road_back, lambda *a, **k: self.fail("nothing left to hunt")))
        self.assertEqual(self.did, ["Mai"])

    def test_the_field_quests_with_a_misread(self):
        field = lambda shells: (["Mai's Final Training", "Biggs's Collection"],
                                [(shells, 10, "Blue Snail Shell"), (1, 1, "Orange Mushroom Cap"), (1, 1, "Orange Mushroom")])
        left = []

        def hunt(run, until, **k):
            self.helper(field(1), field(10), field(2), field(9), field(10))
            while not until():
                pass
            left.append(self.asked)
            return False                                         # (the rest of the stage is not what this is about)
        self.helper(field(1))
        self.assertFalse(self.stage(get21.mai_final, hunt))
        self.assertEqual(left, [7])                              # (done with the third 10 in a row)


class Loading(Patched):
    """A loading screen has neither a minimap nor a title: where() raises."""

    def setUp(self):
        self.t = 0.0
        self.patch(get21, "time", types.SimpleNamespace(sleep=self.sleep, time=lambda: self.t))
        self.run_ = types.SimpleNamespace(stopped=lambda: False)

    def sleep(self, s):
        self.t += s

    def shows(self, since, mid=SPLIT):
        def where():
            if self.t < since:
                raise RuntimeError("can't see the minimap")
            return mid, "a map"
        self.patch(get21, "where", where)

    def test_it_waits_for_the_map(self):
        self.shows(6)
        self.assertEqual(get21._where_soon(self.run_), (SPLIT, "a map"))

    def test_not_for_ever_and_not_after_stop(self):
        self.shows(999)
        self.assertEqual(get21._where_soon(self.run_), (None, None))
        self.assertLess(self.t, 20)
        self.t, self.run_.stopped = 0.0, lambda: True
        self.assertEqual(get21._where_soon(self.run_), (None, None))
        self.assertLess(self.t, 1)

    def test_the_ship_to_lith_harbor(self):
        """(The crossing's black screen ended the run with an error.)"""
        self.shows(20, get21.LITH_HARBOR)
        page = iter((True, True, False))                         # Shanks's chat: open, its YES page, closed
        found = {"npc_endchat": lambda: next(page), "npc_yes": lambda: None}
        f = types.SimpleNamespace(frame=lambda: FRAME, minimap=1)
        c = types.SimpleNamespace(vision=f, keys={}, tap=lambda key: None, check_stop=lambda: None)
        yes = iter([(5, 5)])
        found["npc_yes"] = lambda: next(yes, None)
        for name, new in (("ui_find", lambda frame, name, *a: found[name]()), ("has_quest", lambda *a: False),
                          ("go", lambda *a: True), ("npc", lambda *a: {"x": 0, "y": 0}), ("park_mouse", lambda c: None)):
            self.patch(get21, name, new)
        self.patch(get21.character, "read_level", lambda frame: 10)
        self.run_ = types.SimpleNamespace(c=c, log=lambda *x: None, shot=lambda name: None, stopped=lambda: False,
                                          nav=lambda: (None, None), goto=lambda *a, **k: True)
        self.assertTrue(get21.shanks_sail(self.run_, "000000060"))
        self.assertGreater(self.t, 20)


class LevelUps(Patched):
    def test_no_stat_points_are_added(self):
        """The user puts them in themselves (12-26: a mage must not get STR)."""
        levels, opened, run = iter([3, 3, 4, 5, 6]), [], types.SimpleNamespace(
            log=print, level=None, c=types.SimpleNamespace(release_all=lambda: None, vision=types.SimpleNamespace(frame=lambda: FRAME)))
        self.patch(get21.character, "read_level", lambda f: next(levels))
        self.patch(abilities, "spend", lambda *a, **k: opened.append(1))
        self.patch(get21, "hunt_mobs", lambda run, until: any(until() for _ in range(4)))
        self.assertTrue(get21.train_to(6)(run, "000000042"))
        self.assertEqual((run.level, opened), (6, []))
        with open(get21.__file__, encoding="utf-8") as f:
            self.assertNotIn("abilities", f.read())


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


class Reviving(Patched):
    def test_presses_revive_in_town(self):
        clicked, t = [], [0.0]
        box = {"died": (692, 407), "revive": (684, 453)}
        mouse = types.SimpleNamespace(Mouse=lambda **k: types.SimpleNamespace(click=lambda *at: clicked.append(at)))
        self.addCleanup(sys.modules.pop, "mouse", None)
        sys.modules["mouse"] = mouse
        self.patch(get21, "ui_find", lambda f, name, thr=0.8: None if clicked else box[name])
        self.patch(get21, "time", types.SimpleNamespace(time=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s)))
        run = types.SimpleNamespace(log=lambda *a: None, shot=lambda what: None, c=types.SimpleNamespace(
            vision=types.SimpleNamespace(frame=lambda: FRAME), release_all=lambda: None))
        with self.assertRaises(get21.Died):
            get21.check_dead(run)
        self.assertEqual(clicked, [box["revive"]])
        self.assertTrue(run.revived)
        get21.check_dead(run)                                              # (alive again: nothing)


class PickingAJob(Patched):
    """After Lith Harbor (stage 13): the job picked on the app's page (stage 14), from wherever it is."""
    LITH, ELLINIA, PERION, HENESYS, GARDEN = "010000000", "010002000", "010004000", "010001000", "010001021"

    def start(self, mid, beginner, stage=13, finished=13, job=None, dies=0):
        """Press Start there: what it did, in order. dies: this often in the garden."""
        need_map("010002000")
        did, now = [], [mid]
        self.addCleanup(get21.use_job, get21.load_job())
        self.patch(get21, "load_job", lambda: job)
        self.at = {"stage": stage, "finished": finished}

        def save(n, name=None, finished=False):
            self.at.update({"stage": n, **({"finished": n} if finished else {})})

        def stage(name, to):
            def do(run, mid):
                did.append(name)
                now[0] = to or now[0]
                return True
            return do

        def walk(to, **k):
            did.append(f"walk to {to}")
            now[0] = to
            return True
        run = types.SimpleNamespace(stopped=lambda: len(did) > 6, det=None, fighter=None, revived=False)

        def garden(r, mid):
            if did.count("died") < dies:
                did.append("died")
                now[0], r.revived = self.HENESYS, True
                raise get21.Died()
            return stage("garden", None)(r, mid)
        c = types.SimpleNamespace(keys={}, vision=types.SimpleNamespace(frame=lambda: FRAME), release_all=lambda: None)
        stages = [dict(s) for s in get21.STAGES]
        town = {"warrior": self.PERION, "mage": self.ELLINIA}.get(job)
        for n, name, to in ((13, "Lith Harbor", town), (14, "job", self.HENESYS), (15, "garden", None)):
            stages[n - 1]["do"] = garden if name == "garden" else stage(name, to)
        for name, value in (("STAGES", stages), ("Run", lambda *a: run), ("_install_explorer", lambda: None),
                            ("set_character", lambda n: None), ("current_character", lambda: "A"),
                            ("check_dead", lambda r: None), ("heal_in_town", lambda r: did.append("heal") if dies else None),
                            ("_where_soon", lambda r: (now[0], "a town")), ("save_progress", save),
                            ("load_progress", lambda who=None: self.at["stage"]),
                            ("load_finished", lambda who=None: self.at["finished"]), ("_is_beginner", lambda c: beginner)):
            self.patch(get21, name, value)
        self.patch(__import__("capture"), "read_character_name", lambda f: ("A",))
        self.patch(get21, "time", types.SimpleNamespace(time=lambda: 0.0, sleep=lambda s: None))
        self.patch(get21.travel, "travel", walk)
        self.patch(get21.travel, "plan", lambda a, b: ["a map"])
        get21._run(c, lambda *a: None, None)
        return did

    def test_from_lith_harbor_to_the_garden(self):
        for job in get21.JOBS:
            self.assertEqual(self.start(self.LITH, True, stage=12, finished=12, job=job), ["Lith Harbor", "job", "garden"])

    def test_none_picked_it_stays_in_lith_harbor(self):
        self.assertEqual(self.start(self.LITH, True, stage=12, finished=12), ["Lith Harbor"])
        self.assertEqual((self.at["stage"], self.at["finished"]), (13, 13))
        for town in (self.LITH, self.ELLINIA, self.HENESYS):
            for beginner in (True, None):                                  # (None: the job can't be read)
                self.assertEqual(self.start(town, beginner), [], town)

    def test_picked_after_it_stopped_there(self):
        """12-26: Lith Harbor was finished before there was anything to pick."""
        self.assertEqual(self.start(self.LITH, True, job="mage"), ["Lith Harbor", "job", "garden"])
        self.assertEqual(self.start(self.ELLINIA, True, job="mage"), ["job", "garden"])
        self.assertEqual(self.start(self.HENESYS, True, job="mage"), [f"walk to {self.ELLINIA}", "job", "garden"])

    def test_another_job_picked_halfway(self):
        self.assertEqual(self.start(self.PERION, True, stage=14, job="mage"), [f"walk to {self.ELLINIA}", "job", "garden"])
        self.assertEqual(self.start(self.LITH, True, stage=14, job="mage"), ["Lith Harbor", "job", "garden"])

    def test_with_a_job_it_goes_on_to_the_garden(self):
        for job in (None, "warrior", "mage"):
            for stage in (13, 14):
                with self.subTest(picked=job, stage=stage):
                    self.assertEqual(self.start(self.LITH, False, stage, job=job), [f"walk to {self.GARDEN}", "garden"])
                    self.assertEqual(self.start(self.HENESYS, False, stage, job=job), ["garden"])
                    for town in (self.ELLINIA, self.PERION):               # (only the cab is left there)
                        self.assertEqual(self.start(town, False, stage, job=job), ["job", "garden"])

    def test_dying_there_it_heals_up_and_goes_back_every_time(self):
        self.assertEqual(self.start(self.GARDEN, False, stage=15, finished=14, job="mage", dies=2),
                         ["died", "heal", "died", "heal", "garden"])

    def lith(self, job, beginner=True):
        """The end of Lith Harbor: the taxis taken."""
        rides = []
        for name, value in (("taxi", lambda run, mid, who, to: rides.append((who, to)) or True), ("load_job", lambda: job),
                            ("_map_now", lambda: (self.LITH, "Lith Harbor")), ("_is_beginner", lambda c: beginner),
                            ("_steps", lambda stage: {"quests", "scroll"})):
            self.patch(get21, name, value)
        run = types.SimpleNamespace(c=None, log=print, fighter=types.SimpleNamespace(log=None))
        self.assertTrue(get21.lith_harbor(run, self.LITH))
        return rides

    def test_the_taxi_out_of_lith_harbor(self):
        self.assertEqual(self.lith("warrior"), [("Phil", "perion")])
        self.assertEqual(self.lith("mage"), [("Phil", "ellinia")])
        self.assertEqual(self.lith(None), [])
        self.assertEqual(self.lith("mage", beginner=False), [])

    def test_the_job_itself(self):
        """Stage 14, the walking and talking replaced by notes of what was done."""
        need_map("010002003")
        did, me = [], {}
        note = lambda what, ok=True, **after: lambda *a, **k: did.append(what) or me.update(after) or ok
        where = {}
        for name, value in (("_is_beginner", lambda c: me["beginner"]), ("_map_now", lambda: (where["map"], "")),
                            ("enter_indoor", note("in")), ("has_quest", lambda run, *w: False), ("_steps", lambda s: set()),
                            ("_step_done", lambda *a: None), ("go", note("walk"))):
            self.patch(get21, name, value)
        run = types.SimpleNamespace(c=None, log=lambda *a: None, fighter=types.SimpleNamespace(log=None),
                                    talk_to=lambda mid, who, **k: did.append(who) or "accepted")
        for j in get21.JOBS.values():
            self.addCleanup(j.update, leave=j["leave"])
            j["leave"] = note("out")

        def play(mid, beginner=True, learns=True, cab=True):
            did.clear()
            me["beginner"], where["map"] = beginner, mid
            self.patch(get21, "ask_for_job", lambda run, who, at, click: did.append(who) or me.update(beginner=not learns))
            self.patch(get21, "taxi", note("cab", cab))
            return get21.first_job(run, mid), " ".join(did)
        wizard, chief = "Grendel the Really Old", "Dances with Balrog"
        self.assertEqual(play(self.ELLINIA), (True, f"in {wizard} out cab"))
        self.assertEqual(play(self.PERION), (True, f"Ayan Silas Irons in {chief} out cab"))
        self.assertEqual(play(get21.LIBRARY), (True, f"{wizard} out cab"), "started again in there")
        self.assertEqual(play(self.ELLINIA, beginner=False), (True, "cab"))
        self.assertEqual(play(self.ELLINIA, cab=False), (True, f"in {wizard} out cab walk"))
        self.assertEqual(play(self.ELLINIA, learns=False), (False, f"in {wizard} out"))

    def test_dying_on_the_way_to_the_garden(self):
        """Revived in a town with stage 15 started: back to the garden, whatever the job says."""
        self.assertEqual(self.start(self.ELLINIA, None, stage=15, finished=14), [f"walk to {self.GARDEN}", "garden"])


class StartedAgain(Patched):
    """Start pressed on some map with the last stage not finished: where it goes, and the stage it does."""
    SNAILS = ("000000040", "000000041", "000000042")

    def start(self, mid, stage, finished=None, job="mage"):
        need_map(mid)
        did, now = [], [mid]
        at = {"stage": stage, "finished": stage - 1 if finished is None else finished}
        self.addCleanup(get21.use_job, get21.load_job())
        get21.use_job(job)
        self.patch(get21, "load_job", lambda: job)

        def walk(to, **k):
            did.append(to)
            now[0] = to
            return True

        def save(n, name=None, finished=False):
            at.update({"stage": n, **({"finished": n} if finished else {})})
        stages = [dict(s) for s in get21.STAGES]
        for n, s in enumerate(stages, 1):
            s["do"] = lambda r, mid, n=n: did.append(n)              # (None: not done, so _run ends there)
        run = types.SimpleNamespace(stopped=lambda: len(did) > 4, det=None, fighter=None, revived=False)
        c = types.SimpleNamespace(keys={}, vision=types.SimpleNamespace(frame=lambda: FRAME), release_all=lambda: None)
        for name, value in (("Run", lambda *a: run), ("_install_explorer", lambda: None), ("set_character", lambda n: None),
                            ("current_character", lambda: "A"), ("check_dead", lambda r: None), ("heal_in_town", lambda r: None),
                            ("_where_soon", lambda r: (now[0], "a map")), ("save_progress", save),
                            ("load_progress", lambda who=None: at["stage"]), ("load_finished", lambda who=None: at["finished"]),
                            ("_is_beginner", lambda c: at["stage"] < 15), ("_steps", lambda n: set())):
            self.patch(get21, name, value)
        with mock.patch.object(get21, "STAGES", stages), \
                mock.patch.object(get21.travel, "travel", walk), \
                mock.patch.object(get21, "time", types.SimpleNamespace(time=lambda: 0.0, sleep=lambda s: None)), \
                mock.patch.object(__import__("capture"), "read_character_name", lambda f: ("A",)):
            get21._run(c, lambda *a: None, None)
        return did

    def test_past_a_portal_that_goes_one_way(self):
        """2027-01-01: stopped in the portal out of Todd's map, it never got on to Sam."""
        one, two, three = self.SNAILS
        self.assertEqual(self.start(one, stage=4), [5])
        self.assertEqual(self.start(two, stage=4), [one, 5])
        self.assertEqual(self.start(three, stage=4), [one, 5])
        self.assertEqual(self.start("010000000", stage=12), [13], "off Shanks's ship")

    def test_where_there_is_a_way_back_it_goes_back(self):
        self.assertEqual(self.start(SPLIT, stage=7), [self.SNAILS[2], 7])
        self.assertEqual(self.start(SPLIT, stage=5), [self.SNAILS[0], 5])
        self.assertEqual(self.start("000000060", stage=10)[-1], 10)

    def test_never_stuck_on_the_route(self):
        """Whatever stage was left unfinished, on every map from there to the next stage's end."""
        for n, s in enumerate(get21.STAGES[:12], 1):
            for mid in {*s["maps"], s["to"], *get21.STAGES[n]["maps"]}:
                with self.subTest(stage=n, map=mid):
                    self.assertIn(self.start(mid, stage=n)[-1:], ([n], [n + 1]))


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
