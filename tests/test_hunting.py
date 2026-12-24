"""A Get to 21 hunt from start to end: what stops it, and which settings it follows."""
import unittest

from fake import GameTest, get21, sim, stage_brain


class Hunt(GameTest):
    def test_ends_when_the_goal_is_reached_and_lets_go_of_the_keys(self):
        g = self.game()
        self.assertIs(self.stage(g).hunt(lambda: g.w.kills >= 5, timeout=600), True)
        self.assertLess(g.w.kills, 9)
        self.assertFalse(g.w.held)

    def test_ends_when_time_is_up(self):
        self.assertIs(self.stage(self.game()).hunt(lambda: False, timeout=20), False)

    def test_another_map_restarts_the_stage(self):
        g, t = self.game(), sim.CLOCK.t
        g.nav.map_changed = lambda: sim.CLOCK.sleep(.01) or sim.CLOCK.t > t + 15
        with self.assertRaises(get21.MapChanged):
            self.stage(g).hunt(lambda: False, timeout=60)
        self.assertFalse(g.w.held)

    def test_dying_is_reported(self):
        g = self.game(regen=0)

        def dead(run, frame=None):
            raise get21.Died()
        self.patch(get21, "check_dead", dead)
        g.w.hp = 0.0
        with self.assertRaises(get21.Died):
            self.stage(g).hunt(lambda: False, timeout=30)
        self.assertFalse(g.w.held)

    def test_dead_without_the_box_yet_presses_nothing(self):
        g = self.game(regen=0)
        g.w.hp = 0.0
        self.stage(g).hunt(lambda: False, timeout=8)
        self.assertEqual((g.w.t_swing, g.w.t_move), (0, 0))

    def test_a_monster_that_does_not_live_here(self):
        self.assertIs(self.stage(self.game()).hunt(lambda: False, timeout=10, mobs_only={"Nobody"}), False)
        self.assertTrue(self.said("nothing to hunt"))

    def test_follows_the_profile(self):
        """Potion key and level, skill key, and monsters to skip come from the app's settings."""
        g = self.game(regen=0, minutes=1)

        def profile(run):
            run.hp_pot, run.mp_pot, run.skill = ("end", .5), ("pagedown", .1), "c"
            run.mob_rules, run.use_profile = {"shroom": "skip"}, True
        self.patch(get21, "apply_profile", profile)
        g.run.use_profile = True
        h, t = self.stage(g), sim.CLOCK.t
        g.w.hp = .45
        h.hunt(lambda: sim.CLOCK.t > t + 60, timeout=70)
        self.assertIn("end", g.keys)
        self.assertEqual(g.c.keys["skill"], "c")
        self.assertTrue(self.said("fight:"))
        self.assertFalse(self.said("fight: shroom"))


if __name__ == "__main__":
    unittest.main()
