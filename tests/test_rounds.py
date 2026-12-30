"""Rounds over the floors of one monster (The Field West of Amherst, Orange Mushrooms): going to
one in sight, floors that couldn't be reached, falling off."""
import types
import unittest

from fake import FIELD, GameTest, explore, stage_brain

FLOORS = {10260, 10273, 10339}


class Rounds(GameTest):
    def setUp(self):
        super().setUp()
        self.g = self.game(**FIELD)
        self.ex = self.g.ex
        self.now = explore.time.time
        self.ex.start_rounds(set(FLOORS))
        self.ex.retry_failed = True                           # (Get to 21; the normal bot: False)

    def walk(self, target, floors):
        """go() called on each of these floors in turn. Returns the move counts."""
        ex, seen = self.ex, []
        ex.target = target
        self.patch(type(ex.graph), "route", lambda s, a, b: [(b, ("walk", 0.0))])
        self.patch(ex, "do", lambda *a, **k: True) if hasattr(ex, "do") else None
        ex.execute = lambda *a, **k: True
        for i in floors:
            ex.go(self.g.floor(i), target)
            seen.append(ex.moves_to_target)
            if target.id in ex.failed:
                break
        return seen

    def test_goes_to_the_mushroom_in_sight(self):
        """12-24, 05:49: it changed channel with one standing a step up in plain sight."""
        me = self.g.floor(10260)
        mob = lambda name, x, up: types.SimpleNamespace(name=name, x=x, y=620 - 12 - up)
        look = types.SimpleNamespace(ok=True, cur=me, px=721, feet=620, mm=(175.8, me.level_at(175.8)),
                                     mobs=[mob("orange_mushroom", 1098, 59), mob("red_snail", 600, 0)])
        h = types.SimpleNamespace(_wanted={"orange_mushroom"}, _went={}, n=self.g.nav, explorer=self.ex)
        wanted = lambda: getattr(stage_brain.StageBrain.wanted_floor(h, look), "id", None)
        self.assertEqual(wanted(), 10271)
        h._went = {10271: 2}
        self.assertIsNone(wanted(), "at most twice a round")
        h._went, h._wanted = {}, set()
        self.assertIsNone(wanted(), "not when any monster will do")
        h._wanted = {"orange_mushroom"}
        look.mobs = look.mobs[1:]
        self.assertIsNone(wanted(), "not for a snail")

    def test_a_floor_not_reached_gets_one_more_try(self):
        ex, me = self.ex, self.g.floor(10260)
        costs = ex.graph.costs_from(me)
        ex.swept |= {10260, 10339}
        ex.failed[10273] = self.now() + 90
        self.assertEqual(ex.round_stop(me, costs)[0].id, 10273)
        ex.failed[10273] = self.now() + 90
        self.assertIsNone(ex.round_stop(me, costs)[0])
        self.assertTrue(ex.round_over)

    def test_the_normal_bot_leaves_it(self):
        ex, me = self.ex, self.g.floor(10260)
        ex.retry_failed = False
        ex.swept |= {10260, 10339}
        ex.failed[10273] = self.now() + 90
        ex.round_stop(me, ex.graph.costs_from(me))
        self.assertTrue(ex.round_over)

    def test_a_new_round_forgets_what_failed(self):
        self.ex.failed[10339] = self.now() + 90
        self.ex.next_round()
        self.assertNotIn(10339, self.ex.failed)

    def test_a_long_way_without_a_mistake_is_not_given_up(self):
        seen = self.walk(self.g.floor(10260), (10124, 10062, 10066, 10294, 10143, 10245, 10240, 10250, 10255))
        self.assertLessEqual(max(seen), 2)

    def test_getting_no_closer_is_given_up(self):
        self.ex.retry_failed = False
        self.walk(self.g.floor(10260), [10143] * 10)
        self.assertIn(10260, self.ex.failed)

    def test_knocked_off_it_climbs_back(self):
        """12-24, 06:09: hit off the ledge by a mushroom, it wrote the ledge off."""
        seen = self.walk(self.g.floor(10339), (10230, 10221, 10143, 10143, 10245, 10240, 10240, 10250, 10235, 10230))
        self.assertLess(max(seen), explore.MAX_MOVES)
        self.assertNotIn(10339, self.ex.failed)


class Drops(unittest.TestCase):
    """What the background search for drops found, shown where the drop is now."""

    def shown(self, moved=0.0, climbed=0.0, scale=16.0):
        import types
        import hunt
        n = types.SimpleNamespace(layout=types.SimpleNamespace(key="m"), scale=scale)
        found = ("then", [("mesos", 800, 420, 26, 24, 1.0)], 430, (700, 50.0, 40.0))
        dm = types.SimpleNamespace(key="m", learn=lambda names: None, latest=lambda: found)
        h = types.SimpleNamespace(n=n, drops=dm, loot=types.SimpleNamespace(items={}), stats={})
        return [(d.x, d.y) for d in hunt.Hunter.matched_drops(h, [], None, 700, 430, (50.0 + moved, 40.0 - climbed))]

    def test_it_stays_put_while_we_move(self):
        self.assertEqual(self.shown(), [(800, 420)])
        self.assertEqual(self.shown(moved=5), [(720, 420)])

    def test_a_drop_of_the_floor_below_is_not_on_ours(self):
        """(One search a second: a result is up to 1.2 s old, time enough to be on another floor.)"""
        self.assertEqual(self.shown(climbed=8), [(800, 420 + 8 * 16)])
        self.assertEqual(self.shown(climbed=.4), [(800, 420)], "the height reading flickers")

    def test_a_result_lasts_until_the_next_one(self):
        import inspect
        import drop_match
        age = inspect.signature(drop_match.DropMatcher.latest).parameters["max_age"].default
        self.assertGreater(age, drop_match.EVERY + 0.3)

    def test_the_model_helpers_sleep_between_looks(self):
        import os
        import subprocess
        import sys
        from pathlib import Path
        bot = str(Path(__file__).resolve().parents[1] / "bot")
        env = {k: v for k, v in os.environ.items() if k != "KMP_BLOCKTIME"}
        code = f"import sys; sys.path.insert(0, {bot!r}); import hunt, os; print(os.environ.get('KMP_BLOCKTIME'), 'torch' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stdout
        self.assertEqual(out.split()[-2:], ["1", "False"], "set before the model's library loads")


if __name__ == "__main__":
    unittest.main()
