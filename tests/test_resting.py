"""Where the bot rests, and when."""
import types
import unittest

from fake import FIELD, GameTest, get21, stage_brain


class Resting(GameTest):
    def test_no_chair_before_the_quest_that_gives_it(self):
        g = self.game()
        self.patch(get21, "load_finished", lambda *x: 3)
        g.c.keys["chair"] = "j"
        self.assertEqual(self.stage(g, hunting=False).c.keys["chair"], "")

    def test_nearly_dead_and_alone_rests_on_the_spot(self):
        g = self.game(regen=.03)
        h = self.stage(g, hunting=False)
        for m in g.w.mobs:
            m["dead_until"] = 9e12
        g.w.hp = .15
        h.rest(.15)
        self.assertTrue(self.said("resting right here"))
        self.assertGreaterEqual(g.w.hp, .88)

    def test_rests_on_a_quiet_floor_with_the_chair(self):
        g = self.game(regen=.012)
        self.patch(get21, "load_finished", lambda *x: 12)
        g.c.keys["chair"] = "j"
        h = self.stage(g, hunting=False)
        g.w.hp = .40
        h.rest(.40)
        self.assertGreaterEqual(g.w.hp, .85)
        self.assertIn("j", g.keys)


class QuietFloors(GameTest):
    """The Field West of Amherst. Orange Mushrooms spawn on 10260, 10273 and 10339; they go up
    the small steps between touching floors, but not across gaps."""

    def test_a_step_next_to_monsters_is_not_quiet(self):
        reach = self.game(**FIELD).ex.spawn_reach()
        self.assertGreater(reach[10271], 0)                   # the step between two of their floors
        for ledge in (10255, 10301, 10240, 17):
            self.assertEqual(reach[ledge], 0, ledge)

    def test_picks_a_ledge_behind_a_gap(self):
        g = self.game(**FIELD)
        for floor in (10260, 10273):
            self.assertIn(g.ex.safe_platform(g.floor(floor))[0].id, (10255, 10301))

    def test_rests_early_only_near_strong_monsters(self):
        g = self.game(**FIELD)
        h = types.SimpleNamespace(n=g.nav, g21=get21, _strong_at=None)

        def near(floor, mobs=()):
            q = g.floor(floor)
            look = types.SimpleNamespace(mobs=list(mobs), mm=((q.x0 + q.x1) / 2, q.level))
            return stage_brain.StageBrain.strong_near(h, look)
        for floor, want in ((10260, True), (10339, True), (10255, True), (10066, False), (10124, False)):
            self.assertIs(near(floor), want, floor)
        self.assertIs(near(10066, [types.SimpleNamespace(name="orange_mushroom")]), True)


if __name__ == "__main__":
    unittest.main()
