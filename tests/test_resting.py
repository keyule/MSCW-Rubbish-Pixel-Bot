"""Where the bot rests, and when."""
import types
import unittest

from fake import FIELD, GameTest, brain, get21, hunt, sim, stage_brain


class Resting(GameTest):
    def test_no_chair_before_the_quest_that_gives_it(self):
        g = self.game()
        self.patch(get21, "load_finished", lambda *x: 3)
        g.c.keys["chair"] = "j"
        self.assertEqual(self.stage(g, hunting=False).c.keys["chair"], "")

    def test_the_chair_works_once_the_quest_is_done(self):
        """(In one run from stage 1 on it stayed off until a restart.)"""
        g, done = self.game(), [3]
        self.patch(get21, "load_finished", lambda *x: done[0])
        g.c.keys["chair"] = "j"
        for finished, key in ((3, ""), (5, ""), (get21.CHAIR_STAGE, "j"), (12, "j")):
            done[0] = finished
            self.assertEqual(self.stage(g, hunting=False).c.keys["chair"], key, finished)
        g.c.keys["chair"] = "k"                                 # (changed since: the new one stays)
        self.assertEqual(self.stage(g, hunting=False).c.keys["chair"], "k")

    def test_nearly_dead_and_alone_rests_on_the_spot(self):
        g = self.game(regen=.03)
        h = self.stage(g, hunting=False)
        for m in g.w.mobs:
            m["dead_until"] = 9e12
        g.w.hp = .15
        h.rest(.15)
        self.assertTrue(self.said("resting right here"))
        self.assertGreaterEqual(g.w.hp, .88)

    def out_of_mp(self, rate=.012):
        """A mage among monsters, just out of MP; it comes back by `rate` a second. attacks: the MP at each."""
        g = self.game(regen=.03)
        self.patch(get21, "load_finished", lambda *x: 12)
        g.c.keys["chair"] = "j"
        g.run.skill, g.run.spell_range = "c", 300.0
        h, start, attacks = self.stage(g), sim.CLOCK.t, []
        g.c._skill_proven = "c"
        self.mp = lambda f=None: min(1.0, .07 + rate * (sim.CLOCK.t - start))
        for m in (brain, hunt):
            self.patch(m, "mp_fraction", self.mp)
        real = g.c.hold_swing
        g.c.hold_swing = lambda: attacks.append(self.mp()) or real()
        h.sense(g.c.vision.frame())
        return g, h, attacks

    def test_a_mage_without_mp_runs_to_its_rest_and_fights_nothing(self):
        """12-26: it took 80 s to get to its ledge, hitting everything on the way with its staff."""
        self.patch(stage_brain, "REST_DASH", -1)
        g, h, attacks = self.out_of_mp()
        started = sim.CLOCK.t
        h.sit = lambda sit=h.sit: self.sat.append(sim.CLOCK.t) or sit()
        self.sat = []
        h.rest(1.0, for_mp=True)
        self.assertGreaterEqual(self.mp(), hunt.MP_RESUME)
        self.assertIn("j", g.keys)
        self.assertLess(self.sat[0] - started, 20)
        self.assertTrue(h._dash, "stops for nothing on the way, however low its HP")
        self.assertTrue(all(mp >= hunt.MP_REST_FIGHT for mp in attacks), attacks)
        self.assertNotIn(g.c.keys["attack"], g.keys)

    def test_stays_seated_until_mp_is_back(self):
        """On the chair 10% to 85% takes 5 to 6 minutes at level 13 (12-26); after 3 it went looking for another spot."""
        g, h, _ = self.out_of_mp(rate=.0025)
        h.rest(1.0, for_mp=True)
        self.assertGreaterEqual(self.mp(), hunt.MP_RESUME)
        self.assertEqual(self.said("trying another spot"), [])

    def drinks(self, h, keys, works="f", gives=.4):
        """The MP potion is on the key `works` in the game. -> the times it was pressed"""
        real, drunk = h.c.tap, []

        def tap(key, *a, **k):
            if key == works:
                drunk.append(sim.CLOCK.t)
            real(key, *a, **k)
        h.c.tap = tap
        mp = self.mp
        for m in (brain, hunt):
            self.patch(m, "mp_fraction", lambda f=None: min(1.0, mp() + gives * len(drunk)))
        return drunk

    def test_an_mp_potion_that_works_ends_the_rest(self):
        """12-28: it sat there for 10 minutes with 200 MP potions, once it thought they were out."""
        g, h, _ = self.out_of_mp(rate=.002)
        started, h.stage.mp_pot, h.mp_pots_out_until = sim.CLOCK.t, ("f", .1), sim.CLOCK.t + 600
        drunk = self.drinks(h, g.keys)
        h.rest(1.0, for_mp=True)
        self.assertEqual(len(drunk), 1)
        self.assertLess(sim.CLOCK.t - started, 60)
        self.assertEqual(h.mp_pots_out_until, 0.0, "drinks again from now on")

    def test_an_empty_potion_key_is_tried_only_now_and_then(self):
        g, h, _ = self.out_of_mp(rate=.0025)
        started, h.stage.mp_pot = sim.CLOCK.t, ("pagedown", .1)
        h.rest(1.0, for_mp=True)
        self.assertGreaterEqual(self.mp(), hunt.MP_RESUME)
        self.assertEqual(self.said("works (MP"), [])
        self.assertLessEqual(g.keys.count("pagedown"), (sim.CLOCK.t - started) / hunt.MP_POT_TRY + 2)

    def test_another_potion_key_is_used_at_once(self):
        g, h, _ = self.out_of_mp(rate=0.0)
        pressed = []
        h.potion_key, h.mp_potion_key, h.mp_potion_at = None, "pagedown", .35
        for _ in range(60):
            h.drink(1.0, .07, pressed.append)
            sim.CLOCK.sleep(.1)
        self.assertEqual(pressed, ["pagedown"] * brain.POT_MISSES)
        self.assertTrue(self.said("another key in the game?"))
        h.mp_potion_key = "f"
        h.drink(1.0, .07, pressed.append)
        self.assertEqual(pressed[-1], "f")

    def test_drinks_on_the_way_to_its_rest(self):
        """12-26: running straight there nothing looked at its HP; it arrived with 21%, 127 potions in its bag."""
        g, h, _ = self.out_of_mp()
        seen = []
        self.patch(g.ex, "travel", lambda spot, on_tick=None: seen.append(h._committed) or False)
        h.rest_here = lambda **k: "done"
        h.rest(1.0, for_mp=True)
        self.assertTrue(seen and all(seen), "the HP watcher is off")
        self.assertFalse(h._committed)

    def test_rests_on_after_a_pause(self):
        g, h, _ = self.out_of_mp(rate=0.0)
        self.patch(g.ex, "travel", lambda *a, **k: (_ for _ in ()).throw(hunt.NotFocused("another window")))
        with self.assertRaises(hunt.NotFocused):
            h.rest(1.0, for_mp=True)
        rests = []
        for level, want in ((.42, 1), (.42, 1), (.90, 1)):         # (only once; and not when MP is back)
            self.mp = lambda f=None: level
            for m in (brain, hunt):
                self.patch(m, "mp_fraction", self.mp)
            again = self.stage(g)                                   # (the stage starts over with a new brain)
            again.rest = lambda hp, for_mp=False: rests.append(for_mp)
            again.ready(again.sense(g.c.vision.frame()))
            self.assertEqual(rests, [True] * want)

    def test_a_hit_on_the_way_is_not_one_at_the_rest_spot(self):
        g, h, _ = self.out_of_mp()
        for m in g.w.mobs:
            m["dead_until"] = 9e12
        h._resting, h.rest_for_mp, h.last_hp = True, True, 1.0
        g.w.hp = .70                                    # (lost while it walked: no look at HP meanwhile)
        self.assertEqual(h.rest_here(), "done")
        self.assertEqual(self.said("no MP to fight"), [])

    def test_a_mage_hit_while_resting_without_mp_moves_on(self):
        g, h, attacks = self.out_of_mp(rate=0.0)
        h._resting = h.rest_for_mp = True
        real = h.sit
        h.sit = lambda: real() or setattr(h, "last_hurt", sim.CLOCK.t + 1)
        self.assertEqual(h.rest_here(), "busy")
        self.assertTrue(self.said("no MP to fight"))
        self.assertEqual(attacks, [])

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
