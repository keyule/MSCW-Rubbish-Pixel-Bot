"""Walking from map to map: monsters, low HP and potions on the way."""
import json
import tempfile
import types
import unittest
from pathlib import Path

from fake import GameTest, controller, get21, sim, travel


def cross(fighter, g, secs=120):
    """Walk from one end of the floor to the other as travel.py does. Returns the seconds taken."""
    cur, t = g.graph.at(g.w.x, g.w.y), sim.CLOCK.t
    g.w.x, goal = cur.x0 + 3, cur.x1 - 3
    fighter.on_map(g.c, g.nav, g.ex)
    while abs(g.w.x - goal) > 2 and sim.CLOCK.t - t < secs:
        g.c.move_to(goal, tol=1.0, timeout=30, on_tick=lambda pos, d: fighter.ahead(g.c, d))
        fighter.clear(g.c)
    return sim.CLOCK.t - t


def main_fighter(g):
    f = travel.Fighter.__new__(travel.Fighter)
    f.log, f.brain, f.clean_at, f.settings, f.d = print, None, 0.0, {"attack_range": 45}, g.run.det
    return f


class Trips(GameTest):
    def test_the_main_bot_gets_across(self):
        g = self.game(regen=1)
        self.assertLess(cross(main_fighter(g), g), 119)

    def test_get21_gets_across_without_fighting(self):
        g = self.game(regen=1, extra=37)
        self.assertLess(cross(get21.Get21Fighter(g.run), g), 119)
        self.assertEqual(g.w.t_swing, 0)

    def test_a_map_without_game_data(self):
        g = self.game(regen=1)
        g.nav.scale, g.nav.wz, g.nav.wz_tf, g.nav.layout.scale = 16.0, None, None, None
        self.assertLess(cross(main_fighter(g), g, 200), 199)

    def test_the_name_tag_is_not_looked_up_on_each_map(self):
        g, asked = self.game(), []
        f = main_fighter(g)
        f.d = det = sim.Det(g.w)
        det.use_character, det.character = lambda f, log=None: asked.append(1), "x"
        for _ in range(3):
            f.on_map(g.c, g.nav, g.ex)
        self.assertFalse(asked)

    def test_low_hp_without_potions_stops_to_rest(self):
        g = self.game(regen=0)
        f = get21.Get21Fighter(g.run)
        f.on_map(g.c, g.nav, g.ex)
        g.w.hp = .40
        with self.assertRaises(get21.LowHP):
            f.clear(g.c)

    def test_low_hp_with_potions_drinks(self):
        g = self.game(regen=0)
        g.run.hp_pot = ("end", .5)
        f = get21.Get21Fighter(g.run)
        f.on_map(g.c, g.nav, g.ex)
        g.w.hp = .40
        f.clear(g.c)
        f.ahead(g.c, "right")
        self.assertIn("end", g.keys)

    def test_one_bad_hp_reading_is_not_low_hp(self):
        g = self.game(regen=0)
        f = get21.Get21Fighter(g.run)
        f.on_map(g.c, g.nav, g.ex)
        reads = [.30, .95]
        self.patch(get21, "hp_fraction", lambda frame: reads.pop(0) if reads else .95)
        f.ahead(g.c, "right")                                 # (raises LowHP if it believes it)
        get21.hp_fraction = lambda frame: .30
        with self.assertRaises(get21.LowHP):
            f.ahead(g.c, "right")
        f.flee = True                                         # running for safety: not again
        self.assertIs(f.ahead(g.c, "right"), False)

    def test_window_lost_while_running_for_safety(self):
        g = self.game()

        def lost(*x, **k):
            raise controller.NotFocused("other window")
        run = types.SimpleNamespace(c=g.c, log=print, stop=None)
        self.patch(get21, "run_for_safety", lost)
        self.patch(travel, "_wait_focus", lambda *x: True)
        self.assertIs(get21.recover(run, .3), True)
        travel._wait_focus = lambda *x: False
        self.assertIs(get21.recover(run, .3), False)


class CoveredGame(GameTest):
    """Another window over the minimap (2027-01-01: it read the map's name off a chat window)."""

    def test_waits_till_it_is_gone(self):
        import capture
        now, said, let_go = [0.0], [], []
        c = types.SimpleNamespace(vision=types.SimpleNamespace(hwnd=1), release_all=lambda: let_go.append(1))
        self.patch(travel, "time", types.SimpleNamespace(time=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
        self.patch(capture, "uncovered", lambda hwnd: now[0] > 9)
        self.assertTrue(travel._wait_uncovered(c, None, said.append))
        self.assertEqual((len(let_go), len(said)), (1, 2))
        self.assertTrue(travel._wait_uncovered(c, None, said.append))
        self.assertEqual(len(said), 2, "in full view: nothing to say")
        capture.uncovered = lambda hwnd: False
        self.assertFalse(travel._wait_uncovered(c, None, said.append))
        self.assertGreater(now[0], travel.FOCUS_WAIT)


class Notes(GameTest):
    """logs/get21_steps.json: which parts of a stage this character has done."""

    def test_only_for_this_character_and_stage(self):
        notes = Path(tempfile.mkdtemp()) / "steps.json"
        self.patch(get21, "STEPS_FILE", notes)
        self.patch(get21, "_char", dict(get21._char, name="A", set=True))
        get21._step_done(8, "Maria")
        self.assertEqual(get21._steps(8), {"Maria"})
        self.assertEqual(get21._steps(10), set())
        get21._char["name"] = "B"
        self.assertEqual(get21._steps(8), set())
        notes.write_text(json.dumps({"stage": 13, "done": ["quests"]}))      # (an old file: no name)
        self.assertEqual(get21._steps(13), set())


if __name__ == "__main__":
    unittest.main()
