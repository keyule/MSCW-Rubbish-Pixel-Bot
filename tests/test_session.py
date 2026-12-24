"""The training plan: how long on each map, the trips between them, and what one map's turn keeps."""
import random
import sys
import threading
import types
import unittest

import fake                                                                # noqa: F401  (blocks writes to the project)

sys.path.insert(0, str(fake.ROOT / "bot"))
import session                                                             # noqa: E402


class Clock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


class Hunter:
    """Trains until its time is up, or until the map changes after `leaves` seconds."""

    def __init__(self, clock, leaves=None):
        self.clock, self.leaves = clock, leaves
        self.stats, self.exp_gained, self.levelups = {"kills": 0}, 0.0, 0
        self.started, self.level, self.points_due = clock.time(), None, False
        self.goal_reached = self.map_changed_stop = False
        self.turn = None

    def run(self, seconds):
        self.map_changed_stop = self.leaves is not None and self.leaves < seconds
        self.ran = self.leaves if self.map_changed_stop else seconds
        self.clock.now += self.ran
        self.stats["kills"] += 10


class HowLong(unittest.TestCase):
    def test_each_map_has_its_own_minutes(self):
        s = {"hunt_rotate_min": 20, "hunt_minutes": {"1": 7}}
        self.assertEqual((session.minutes_on(s, "1"), session.minutes_on(s, "2")), (7, 20))

    def test_nonsense_becomes_the_default(self):
        self.assertEqual(session.minutes_on({"hunt_minutes": {"1": "x"}, "hunt_rotate_min": None}, "1"), 20)

    def test_a_turn_is_one_to_two_minutes_longer_or_shorter(self):
        s = {"hunt_rotate_min": 10, "hunt_vary_min": 2}
        got = [session.turn_minutes(s, "1", random.Random(i)) - 10 for i in range(300)]
        self.assertTrue(all(1 <= abs(d) <= 2 for d in got))
        self.assertTrue(80 < sum(d > 0 for d in got) < 220)                # (about as often either way)

    def test_no_variation_and_very_short_turns(self):
        self.assertEqual(session.turn_minutes({"hunt_rotate_min": 10, "hunt_vary_min": 0}, "1"), 10)
        short = [session.turn_minutes({"hunt_rotate_min": 1, "hunt_vary_min": 5}, "1") for _ in range(100)]
        self.assertTrue(all(0.5 <= m <= 1.5 for m in short))


class Style(unittest.TestCase):
    def test_from_map_to_map_it_always_clears(self):
        for style in ("fast", "stay", "clear"):
            self.assertEqual(session.style_of({"hunt_plan": ["1", "2"], "rotation_style": style}), "clear")
        self.assertEqual(session.style_of({"hunt_plan": ["1", "2"], "rotation": False}), "clear")

    def test_on_one_map_it_is_the_users_choice(self):
        self.assertEqual(session.style_of({"hunt_plan": ["1"], "rotation_style": "fast"}), "fast")
        self.assertEqual(session.style_of({"rotation": False, "rotation_style": "stay"}), "off")

    def test_the_line_beside_start(self):
        idx = {"1": {"name": "A"}, "2": {"name": "B"}}
        self.assertIn("stands", session.plan_text({}, idx))
        self.assertEqual(session.plan_text({"hunt_plan": ["1"]}, idx), "Walks to A and trains there")
        self.assertEqual(session.plan_text({"hunt_plan": ["1", "2"], "hunt_minutes": {"2": 5}}, idx),
                         "2 maps in turn: A 20 min, B 5 min")

    def test_back_and_forth_along_the_plan(self):
        self.assertEqual(session.bounce_order(4, 3, -1), [3, 2, 1, 0, 1, 2])
        self.assertEqual(session.bounce_order(2, 0, 1), [0, 1])


class Rounds(unittest.TestCase):
    """_session with the game's part faked: trips work at once, hunters just let time pass."""

    def setUp(self):
        self.clock, self.trips, self.hunters = Clock(), [], []
        self.stop, self.blocked = threading.Event(), set()

        def travel(target, **k):
            self.trips.append(target)
            return target not in self.blocked
        for thing, name, value in ((session, "time", self.clock), (session, "map_name", lambda m, idx=None: f"map {m}"),
                                   (session, "plan_order", lambda plan, c: list(range(len(plan)))),
                                   (session, "print", lambda *a: None)):
            old = getattr(thing, name, None)
            self.addCleanup(lambda t=thing, n=name, o=old: setattr(t, n, o) if o else delattr(t, n))
            setattr(thing, name, value)
        old = sys.modules.get("travel")
        sys.modules["travel"] = types.SimpleNamespace(travel=travel)
        self.addCleanup(lambda: sys.modules.__setitem__("travel", old) if old else sys.modules.pop("travel"))

    def go(self, s, minutes, leaves=()):
        leaves = iter(leaves)

        def build(c):
            self.hunters.append(Hunter(self.clock, next(leaves, None)))
            return self.hunters[-1]
        return session._session(s, self.stop, minutes, build, None, None)

    def test_every_map_gets_its_minutes_round_and_round(self):
        h = self.go({"hunt_plan": ["1", "2"], "hunt_minutes": {"1": 5, "2": 8}, "hunt_vary_min": 0}, 18)
        self.assertEqual(self.trips, ["1", "2", "1"])
        self.assertEqual([round(x.ran / 60) for x in self.hunters], [5, 8, 5])
        self.assertEqual(h.stats["kills"], 30)                              # (counted over the whole session)

    def test_it_knows_when_the_turn_ends_and_what_comes_next(self):
        self.go({"hunt_plan": ["1", "2"], "hunt_rotate_min": 5, "hunt_vary_min": 0}, 5)
        self.assertEqual(self.hunters[0].turn, {"until": 1300.0, "next": "map 2"})

    def test_knocked_off_the_map_it_walks_back_for_the_rest_of_the_turn(self):
        self.go({"hunt_plan": ["1", "2"], "hunt_rotate_min": 10, "hunt_vary_min": 0}, 20, leaves=[240])
        self.assertEqual(self.trips, ["1", "1", "2"])
        self.assertEqual(self.hunters[0].ran, 240)
        self.assertAlmostEqual(self.hunters[1].ran, 360, delta=2)

    def test_a_map_it_cannot_reach_is_left_out(self):
        self.blocked = {"1"}
        self.go({"hunt_plan": ["1", "2"], "hunt_rotate_min": 10, "hunt_vary_min": 0}, 10)
        self.assertEqual(self.trips, ["1", "2"])

    def test_one_map_is_not_left_after_a_turn(self):
        self.go({"hunt_plan": ["1"], "hunt_rotate_min": 5}, 60)
        self.assertEqual((self.trips, round(self.hunters[0].ran / 60)), (["1"], 60))

    def test_no_plan_no_trip(self):
        self.go({}, 30)
        self.assertEqual((self.trips, len(self.hunters)), ([], 1))

    def test_the_level_goes_along_to_the_next_map(self):
        a, b = Hunter(self.clock), Hunter(self.clock)
        a.level, a.points_due, a.levelups = 12, True, 2
        session.carry_session(a, b)
        self.assertEqual((b.level, b.points_due, b.levelups), (12, True, 2))


if __name__ == "__main__":
    unittest.main()
