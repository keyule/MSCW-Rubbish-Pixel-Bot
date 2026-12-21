"""Measure the logged-in character's jumps (moves.calibrate) with the exact screen position.
Saves layouts/physics_<character>.json.   python tools/calibrate_jumps.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bot"))
import detect, get21
from controller import Controller
from nav import Navigator
from explore import Explorer
c = Controller(keys=get21.game_keys()); c.loot_while_walking = False; c.random_hops = False
f = c.vision.frame(); c.vision.player(f); detect.Detector(mobs=[]).use_character(f)
n = Navigator(c); ex = Explorer(c, n, climb_source=None)
ex.walk_tick = lambda pos, d: False
time.sleep(1.0)
print("exact position:", c.vision.exact())
try:
    ex.calibrate_jumps()
finally:
    c.release_all()
