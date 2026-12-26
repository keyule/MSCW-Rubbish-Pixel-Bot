"""Swinging: the attack key has to be sent again and again while it's held."""
import types
import unittest

import fake
from fake import GameTest, controller, get21, sim


class AttackKey(GameTest):
    def test_a_key_held_once_is_one_swing(self):
        """How the real game behaves (tried live 12-24). A simulator that repeats the swing by
        itself hides a bot that stands still in front of monsters."""
        g = self.game(only=["nothing"])
        t0 = sim.CLOCK.t
        g.c.down("ctrl")
        sim.CLOCK.sleep(5)
        self.assertAlmostEqual(g.w.t_swing, sim.SWING, delta=0.05, msg=f"in {sim.CLOCK.t - t0:.0f} s")

    def test_keep_swinging_sends_the_key_like_a_keyboard(self):
        sent, now = [], [100.0]
        self.patch(controller, "time", types.SimpleNamespace(time=lambda: now[0]))
        self.patch(controller, "_send", lambda down, key: sent.append((down, key)))
        c = controller.Controller.__new__(controller.Controller)
        c.keys, c.held, c.attack_mode, c._guard = {"attack": "ctrl", "skill": ""}, set(), "attack", lambda: None
        key = c.hold_swing()
        for _ in range(100):                                  # 1 s, asked every 10 ms
            now[0] += 0.01
            c.keep_swinging(key)
        self.assertEqual(set(sent), {(True, "ctrl")})
        self.assertTrue(10 <= len(sent) <= 25, len(sent))
        self.assertEqual(c.held, {"ctrl"})

    def test_a_fight_swings_back_to_back(self):
        g = self.game(hp=6, regen=1)
        self.stage(g).hunt(lambda: False, timeout=120)
        self.assertGreater(g.w.kills, 5)
        self.assertLess(g.w.t_idle, 0.12 * 120, "stood still too long")

    def test_the_sentinel_is_hit_twice_in_one_go(self):
        g = self.game(only=["nothing"])
        self.patch(get21, "time", sim.CLOCK)
        at, swings0 = (sim.PX + 40, sim.FEET - 12), g.w.t_swing
        done = lambda: g.w.t_swing - swings0 > 1.5 * sim.SWING
        finder = types.SimpleNamespace(find=lambda f, near=None: [] if done() else [at])
        g.run.player = lambda f=None: (sim.PX, sim.FEET - 12)
        walk = types.SimpleNamespace(walking=False, facing=None, stop_walk=lambda: None, walk_in=lambda dx: None)
        self.assertTrue(get21.punch_sentinel(g.run, walk, finder, at, tries=1))

    def test_stop_while_looking_if_the_sentinel_is_gone(self):
        g = self.game(only=["nothing"])
        self.patch(get21, "time", sim.CLOCK)
        at, looks = (sim.PX + 40, sim.FEET - 12), []
        g.run.player = lambda f=None: (sim.PX, sim.FEET - 12)
        walk = types.SimpleNamespace(walking=False, facing=None, stop_walk=lambda: None, walk_in=lambda dx: None)
        swings0 = g.w.t_swing

        def find(f, near=None):
            if g.w.t_swing - swings0 > 1.5 * sim.SWING:
                looks.append(1)
                return []
            return [at]
        g.run.stopped = lambda: bool(looks)                     # (Stop, right after the first look at the empty spot)
        self.assertFalse(get21.punch_sentinel(g.run, walk, types.SimpleNamespace(find=find), at, tries=1))
        self.assertTrue(looks)


if __name__ == "__main__":
    unittest.main()
