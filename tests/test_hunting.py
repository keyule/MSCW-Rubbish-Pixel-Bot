"""A Get to 21 hunt from start to end: what stops it, and which settings it follows."""
import types
import unittest

import numpy as np

from fake import GameTest, brain, get21, sim, stage_brain
import capture


class Hunt(GameTest):
    def test_ends_when_the_goal_is_reached_and_lets_go_of_the_keys(self):
        g = self.game()
        self.assertIs(self.stage(g).hunt(lambda: g.w.kills >= 5, timeout=600), True)
        self.assertLess(g.w.kills, 9)
        self.assertFalse(g.w.held)

    def test_ends_when_time_is_up(self):
        self.assertIs(self.stage(self.game()).hunt(lambda: False, timeout=20), False)

    def test_an_hour_is_not_the_end(self):
        """12-28: it stopped after exactly 3600 s, among the monsters, and died there."""
        asked = []

        def until():
            if not asked:
                sim.CLOCK.t += 4000
            asked.append(1)
            return len(asked) > 3
        self.assertIs(self.stage(self.game()).hunt(until), True)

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

    def test_a_mage_hits_from_afar(self):
        """12-26: the last stage follows what the character is, not the class the profile is set to."""
        s = {"profile": "swordsman", "attack_range": 50, "mp_potion_key": "pagedown", "mob_rules": {"a": "attack", "b": "skip"},
             "profiles": {"swordsman": {"skill": "v"}, "mage": {"skill": "c", "range": 180.0}}}
        self.patch(get21, "profile_settings", lambda: s)
        self.patch(get21, "go", lambda *a: True)
        self.patch(get21, "train_to", lambda level: lambda run, mid: True)
        g = self.game()
        for job, skill, px, rules in (("Magician", "c", 180, {"b": "skip"}), ("Swordsman", "v", None, s["mob_rules"]),
                                      (None, "v", None, s["mob_rules"])):
            with self.subTest(job=job):
                self.patch(get21, "job_name", lambda f: job)
                get21.mushroom_garden(g.run, "010001000")
                h = self.stage(g)
                self.assertEqual((g.run.skill, g.run.mob_rules, h.skill_only), (skill, rules, px is not None))
                self.assertEqual((h.attack_range, h.reach), (px, None) if px else h.weapon)
        self.patch(get21, "job_name", lambda f: "Magician")
        get21.mushroom_garden(g.run, "010001000")
        g.c.skill_off = True                                   # (no such skill on that key: the wand)
        self.assertEqual(self.stage(g).attack_range, h.weapon[0])

    def test_a_blinking_mp_bar_is_read(self):
        """Colours from the game, 12-26: it blinks for 0.7 s whenever MP changes, and that read as "0 MP"."""
        for name, blue, empty in (("still", (0, 156, 231), 189), ("dark", (0, 52, 77), 63), ("pale", (147, 199, 224), 210)):
            for n in (2, 20, 104):
                with self.subTest(name=name, n=n):
                    f = np.zeros((810, 900, 3), np.uint8)
                    x0, x1, y = capture.MP_BAR
                    f[y, x0:x1], f[y, x0] = empty, 241                       # (its white frame)
                    f[y, x0 + 1:x0 + 1 + n] = blue
                    self.assertAlmostEqual(capture.mp_fraction(f), n / 105, places=2)
        f = np.zeros((810, 900, 3), np.uint8)
        self.assertIsNone(capture.mp_fraction(f))                            # (a black screen isn't 0 MP)
        f[y, x0:x1] = 189
        self.assertEqual(capture.mp_fraction(f), 0.0)

    def test_back_to_the_skill_once_there_is_mp(self):
        """(A Fighter: without MP it hits with its weapon.)"""
        g = self.game(hp=500)
        g.run.skill = "c"
        h = self.stage(g)
        c, pressed = g.c, []
        c._skill_proven = "c"
        self.patch(brain, "mp_fraction", lambda f: 0.0 if len(pressed) < 1 else 0.5)
        real = c.hold_swing
        at = []
        c.hold_swing = lambda: at.append(sim.CLOCK.t) or pressed.append(real()) or pressed[-1]
        h.upkeep = lambda: None                                              # (no rest for the "0 MP")
        h.hunt(lambda: len(pressed) > 1, timeout=30)
        self.assertEqual(pressed[0], c.keys["attack"])
        self.assertLess(at[1] - at[0], 1.5)                                  # (not the whole fight later)
        self.assertEqual(set(pressed[1:]), {"c"}, pressed)

    def test_a_bolt_flies_level(self):
        """Shots in Mushroom Garden, 12-26: from the foot of the hill it fired into it, and downhill over the snails."""
        h = self.stage(self.game())
        h.reach, h.attack_range, h._stand = None, 300, (700, (0, 0))
        for up, name, hits in ((119, "red_snail", False), (54, "shroom", False), (41, "shroom", True), (0, "red_snail", True),
                               (-10, "red_snail", True), (-19, "red_snail", False), (-46, "orange_mushroom", True),
                               (-84, "orange_mushroom", False)):
            with self.subTest(up=up, name=name):
                h.slope_dy = lambda *a: -up
                m = types.SimpleNamespace(x=800, name=name, w=36)
                self.assertEqual(h.reach_of(m), 300 if hits else brain.SLOPE_REACH)
                h.attack_range = 50                                          # (a weapon has its own reach, as ever)
                self.assertEqual(h.reach_of(m), 50)
                h.attack_range = 300

    def mage(self, **options):
        """A mage on a hunting stage. `pressed` gets (key, screen px to the monster) of every attack key, `mp` is its MP."""
        g = self.game(hp=500, **options)
        g.run.skill, g.run.spell_range = "c", 300.0
        h, c, pressed, mp = self.stage(g), g.c, [], [1.0]
        c._skill_proven, h.upkeep = "c", lambda: None
        self.patch(brain, "mp_fraction", lambda f: mp[0])
        real = c.hold_swing

        def press():
            key = real()
            pressed.append((key, abs(h.offset(h.target, now=h.target["last"], my=h._stand[1][0]))))
            return key
        c.hold_swing = press
        return g, h, pressed, mp

    def test_no_clear_shot_walks_up_until_there_is_one(self):
        for clear_from, far in ((999, 320), (100, 125)):
            with self.subTest(clear_from=clear_from):
                g, h, pressed, _ = self.mage()
                h.clear_shot = lambda m: abs(m.x - h._stand[0]) < clear_from
                h.hunt(lambda: len(pressed) > 4, timeout=60)
                self.assertGreater(len(pressed), 4)
                self.assertEqual({k for k, _ in pressed}, {"c"})
                self.assertLess(max(d for _, d in pressed), far)

    def test_a_mage_never_uses_its_weapon(self):
        """12-26: out of MP potions it hit snails with its staff ("there is no point in normal hitting at all for mages")."""
        g, h, pressed, mp = self.mage()
        g.run.mob_rules = {name: "attack" for name in ("snail", "blue_snail", "red_snail", "shroom", "orange_mushroom")}
        for mp[0], shoots in ((0.5, True), (0.05, False), (0.08, False), (0.12, True), (0.08, True)):
            with self.subTest(mp=mp[0]):
                h.let_go()
                now = sim.CLOCK.t
                h.hunt(lambda: g.c.mp == mp[0] and sim.CLOCK.t > now + 0.5, timeout=5)      # (the last look's MP)
                pressed.clear()
                h.hunt(lambda: len(pressed) > 3, timeout=20)
                self.assertEqual({k for k, _ in pressed}, {"c"} if shoots else set())
        self.assertNotIn(g.c.keys["attack"], g.keys)
        h.mob_rules = {"snail": "attack", "shroom": "skip"}
        for skill_only, rules, mode in ((True, ["skill", "skip"], "skill"), (False, ["attack", "skip"], "attack")):
            h.skill_only = skill_only
            h.attack_with("snail")
            self.assertEqual(([h.mob_rule("snail"), h.mob_rule("shroom")], g.c.attack_mode), (rules, mode))

    def test_a_dead_skill_key_is_said_not_replaced(self):
        c = self.mage()[0].c
        c._skill_proven, c.mp, c.attack_mode = None, 1.0, "skill"
        self.assertTrue(all(c._use_skill() for _ in range(c.SKILL_PROOF + 5)))
        self.assertTrue(self.said("is the spell on that key?"))

    def test_a_mage_drinks_before_it_rests_for_mp(self):
        g = self.game()
        h = self.stage(g)
        h.drink, h.hp, h.mp, h.skill_only = lambda *a: None, 1.0, .05, True
        self.assertEqual(h.upkeep(), "mp")
        h.mp_potion_key = "pagedown"
        self.assertIsNone(h.upkeep())
        sim.CLOCK.sleep(5)
        self.assertEqual(h.upkeep(), "mp", "the potions are out")
        h._dry_since, h.mp_pots_out_until = None, sim.CLOCK.t + 100
        self.assertEqual(h.upkeep(), "mp", "known to be out: no waiting for one")


if __name__ == "__main__":
    unittest.main()
