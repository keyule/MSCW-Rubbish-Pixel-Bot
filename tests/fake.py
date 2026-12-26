"""What the tests share: the bot's real code playing the simulator's fake game (tools/sim.py).
No game window, no key pressed, nothing of the bot's own files written (the simulator blocks it)."""
import argparse
import builtins
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bot")]

import sim                                                                 # noqa: E402
import brain, controller, detect, explore, get21, hunt, stage_brain, travel  # noqa: E402,F401


def _no_real_keys(down, key):
    raise AssertionError(f"a test tried to press a real key: {key}")


controller._send = _no_real_keys
OPTIONS = dict(map="asplitroad", wz="000000050", floors=[0], style="get21", minutes=3, attack_range=45, hp=3,
               respawn=7, miss=.05, flash=.35, up_hits=False, extra=12, ghost_drops=False, mob="snail", stall=None,
               set=[], no_exp=False, knock=0, seed=1, dmg=.07, regen=.01, only=[], until=0, channels=False,
               hide=[], no_guess=False)
FIELD = dict(map="thefieldwestofamherst", wz="000001000")      # Orange Mushrooms, ledges with gaps
HILL = dict(map="ahillwestofhenesys", wz="010001020")          # one way up to the garden's door: a rope, then a jump off it
SITE = dict(map="northerntopofconstructionsite", wz="010003081")    # a rope starts right under the drop from 30054
GARDEN = dict(map="mushroomgarden@010001021", wz="010001021")    # three ropes to the top floor, four rest ledges


def need_map(wz):
    if not (ROOT / "layouts" / "wz" / f"{wz}.json").exists():
        raise unittest.SkipTest("needs the game's map data (README, step 4): python bot/wzmaps.py export")


class GameTest(unittest.TestCase):
    """self.game(...) starts a fake game; what the bot prints goes to self.lines."""

    def setUp(self):
        self.lines = []
        self.patch(builtins, "print", lambda *x, **k: self.lines.append(" ".join(map(str, x))))
        self.patch(travel, "time", sim.CLOCK)
        self.addCleanup(setattr, sim.CLOCK, "world", None)

    def patch(self, thing, name, value):
        self.addCleanup(setattr, thing, name, getattr(thing, name))
        setattr(thing, name, value)

    def said(self, text):
        return [line for line in self.lines if text in line]

    def game(self, **options):
        """.w the fake world, .c .nav .ex .run what the bot's classes take, .keys what was tapped."""
        a = argparse.Namespace(**{**OPTIONS, **options})
        need_map(a.wz)
        sim.CLOCK.world = None
        sim.fake_game(a)
        c, nav, ex, w, graph = sim.build(a)
        graph.world.edges = {}                                # (what the bot learned changes with every run)
        graph._moves.clear()
        w.begin()
        detect.ALLOWED = {m["name"] for m in w.mobs}
        self.patch(get21, "check_dead", lambda run, frame=None: None)
        keys = []
        c.tap = lambda key, *x, **k: keys.append(key)
        run = types.SimpleNamespace(c=c, det=sim.Det(w), log=print, stopped=lambda: False, use_profile=False,
                                    hp_pot=None, mp_pot=None, skill=None, mob_rules={}, quest_line=lambda: "",
                                    player=lambda f=None: (sim.PX, sim.FEET))
        return types.SimpleNamespace(c=c, nav=nav, ex=ex, w=w, run=run, keys=keys, graph=graph,
                                     floor=graph.by_id.get)

    def stage(self, g, **k):
        return stage_brain.StageBrain(g.run, g.nav, g.ex, **k)
