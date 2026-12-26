"""Stay on chosen floors: every chosen floor gets its turn, and the floor picker (Training > Floors)
joins floors the way the bot does. On Northern Top of Construction Site (12-25) the top left floor
was chosen and hardly ever hunted: the middle floor filled up faster than it was cleared."""
import collections
import types
import unittest

from fake import GameTest, brain, explore, need_map, sim

TOP = dict(map="northerntopofconstructionsite", wz="010003081", style="stay", mob="octopus", attack_range=50, hp=2)
LEFT, RIGHT, MIDDLE, LOW, STEP = 30056, 30054, 40042, 40007, 40045


class Turns(GameTest):
    def hunt(self, floors, minutes=4, **options):
        """A hunt by the app's own loop. Returns the share of the time spent on each floor."""
        g = self.game(**{**TOP, "floors": floors, "minutes": minutes, **options})
        seen, real = collections.Counter(), brain.Brain.worth

        def worth(b, look, level):
            seen[look.cur.id if look.cur else None] += 1
            return real(b, look, level)
        self.patch(brain.Brain, "worth", worth)
        a = types.SimpleNamespace(attack_range=50, style="stay", minutes=minutes)
        sim.hunt_as_app(a, g.c, g.nav, g.ex, g.w)
        return {i: n / sum(seen.values()) for i, n in seen.items()}

    def test_a_busy_floor_does_not_keep_it_from_the_others(self):
        on = self.hunt([LEFT, MIDDLE], respawn=8)
        self.assertGreater(on.get(LEFT, 0), 0.15, on)
        self.assertGreater(on.get(MIDDLE, 0), 0.3, on)

    def test_three_floors(self):
        on = self.hunt([LEFT, MIDDLE, LOW], respawn=8, minutes=5)
        for i, share in ((LEFT, 0.1), (MIDDLE, 0.3), (LOW, 0.02)):   # (LOW: two monsters, done in seconds)
            self.assertGreater(on.get(i, 0), share, on)

    def test_one_chosen_floor_is_never_left(self):
        on = self.hunt([MIDDLE], respawn=8, minutes=2)
        self.assertGreater(on[MIDDLE], 0.95, on)
        self.assertFalse(self.said("on to the next chosen floor"))


    def test_leaves_a_second_after_the_last_confirmed_kill(self):
        """Not before the kill's EXP message is in, and not much later."""
        g = self.game(**{**TOP, "floors": [LEFT, MIDDLE, LOW], "minutes": 5, "respawn": 25, "hp": 1})
        killed, left, real = [], [], explore.Explorer.next_home

        def next_home(ex, why):
            if why.startswith("whole floor"):
                left.append((sim.CLOCK.t, killed[-1] if killed else None, self.unsure()))
            return real(ex, why)

        def note_kill(ex, *x, **k):
            killed.append(sim.CLOCK.t)
            return noted(ex, *x, **k)
        noted, brains = explore.Explorer.note_kill, []
        self.unsure = lambda: len(brains[-1]._unsure)
        real_worth = brain.Brain.worth
        self.patch(brain.Brain, "worth", lambda b, *x: brains.append(b) or real_worth(b, *x))
        self.patch(explore.Explorer, "next_home", next_home)
        self.patch(explore.Explorer, "note_kill", note_kill)
        sim.hunt_as_app(types.SimpleNamespace(attack_range=50, style="stay", minutes=5), g.c, g.nav, g.ex, g.w)
        self.assertGreater(len(left), 5)
        after = sorted(t - k for t, k, _ in left if k is not None)
        self.assertGreaterEqual(after[0], explore.STAY_WAIT - 0.05)
        self.assertLess(after[len(after) // 4], explore.STAY_WAIT + 1.0, after)
        self.assertFalse([1 for *_, waiting in left if waiting], "a kill was still waiting for its EXP message")


class Turn(GameTest):
    """home_turn() by itself, with a clock of our own."""

    def setUp(self):
        super().setUp()
        self.g = self.game(**TOP, floors=[LEFT, MIDDLE, LOW])
        self.ex = self.g.ex
        self.ex.stay_mode, self.ex.stay_floors = True, {TOP["map"]: [LEFT, MIDDLE, LOW]}
        self.now = 1000.0
        self.patch(explore, "time", types.SimpleNamespace(time=lambda: self.now, sleep=lambda s: None))
        self.ex.ensure_home(self.g.floor(MIDDLE))

    def look(self, floor, seconds, step=0.1):
        """Looks from this floor for so long. The last answer: on the way to the next floor?"""
        out = False
        for _ in range(round(seconds / step)):
            self.now += step
            out = self.ex.home_turn(self.g.floor(floor), self.now, 30.0)
        return out

    def next(self):
        return next(iter(self.ex.home["floors"][self.ex.home["i"]]))

    def test_the_next_floor_after_its_time(self):
        self.assertFalse(self.look(MIDDLE, 29))
        self.assertTrue(self.look(MIDDLE, 2))
        self.assertEqual(self.next(), LOW)
        self.assertTrue(self.look(MIDDLE, 5), "still on the way: only what's in the way")
        self.assertFalse(self.look(LOW, 1), "there: everything on it")

    def left_after(self, floor, busy):
        """Seconds until it leaves this floor, with something to fight for the first `busy` s."""
        t0, h = self.now, self.ex.home
        while self.ex.home is h and self.next() == floor and self.now - t0 < 60:
            self.now += 0.1
            fighting = self.now - t0 < busy
            self.ex.home_turn(self.g.floor(floor), self.now, 45.0, fighting)
            if not fighting:                                   # (the hunter only asks for a walk then)
                q = self.g.floor(floor)
                self.ex._stay_step(((q.x0 + q.x1) / 2, q.level), q, h, (640, 400))
        return self.now - t0

    def test_waits_for_more_once_it_is_empty(self):
        """Counted from the last monster, or from getting there. It was counted from when it set
        off for the floor: after a 6 s walk it left again at once (12-25, "rotates too fast")."""
        self.ex.view_w = 1280
        self.look(MIDDLE, 31)                                  # its turn is over: on to LOW...
        self.now += 20                                         # ...a long way
        for floor, busy in ((LOW, 0), (LEFT, 0), (MIDDLE, 12)):
            took = self.left_after(floor, busy)
            self.assertAlmostEqual(took, busy + explore.STAY_WAIT, delta=0.5, msg=floor)
            self.now += 6

    def test_a_rest_or_the_way_back_up_does_not_count(self):
        self.look(MIDDLE, 20)
        self.now += 40                                         # (sat on the chair)
        self.assertFalse(self.look(STEP, 5))                   # (knocked off)
        self.assertFalse(self.look(MIDDLE, 8))
        self.assertTrue(self.look(MIDDLE, 3))

    def test_a_floor_it_cannot_get_to_is_skipped_once(self):
        self.look(MIDDLE, 31)
        self.assertEqual(self.next(), LOW)
        self.assertFalse(self.look(MIDDLE, 61), "gave up: fights on here")
        self.assertEqual(self.next(), MIDDLE)
        self.look(MIDDLE, 31)
        self.assertEqual(self.next(), LEFT)

    def test_knocked_onto_another_chosen_floor_stays_there(self):
        self.look(MIDDLE, 20)
        self.assertFalse(self.look(LOW, 20))
        self.assertEqual(self.next(), LOW)


class Picker(unittest.TestCase):
    def test_joins_floors_the_way_the_bot_does(self):
        need_map(TOP["wz"])
        import floorpick
        d = floorpick.load(TOP["map"], int(TOP["wz"]))
        if d["tf"] is None:
            self.skipTest("needs layouts/ for this map")
        self.assertEqual(d["groups"][LEFT], {LEFT}, "there's a gap between the two top halves")
        self.assertEqual(d["groups"][RIGHT], {RIGHT})


if __name__ == "__main__":
    unittest.main()
