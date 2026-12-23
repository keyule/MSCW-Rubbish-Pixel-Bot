"""Offline simulator: the bot's real hunting loop (bot/brain.py), explorer and route planner play
a fake game built from the map's game data. No game, no keys pressed, nothing of the bot's saved.

    python tools/sim.py                                    # Northern Top, stay mode, 4 seeds
    python tools/sim.py --map rockyroadi --wz 010004060 --style clear --respawn 40
    python tools/sim.py --style get21 --map snailhuntinggroundiii --wz 000000042   # a Get to 21 stage
    python tools/sim.py --brain old_brain.py               # another copy of the loop, to compare

What's faked, and how:
  * looking costs time (screenshot 8 ms, detector 35 ms) and shows the moment it was taken
  * the detector misses monsters now and then, more often right after a hit, sees a monster that
    isn't there once in a while, and still sees a dead one fading for half a second
  * walking moves the dot 7 minimap px/s; a blow lands 0.25 s after the key, a swing takes 0.6 s
    and roots us; a hit knocks the monster back and makes it come at us; HP bars show over hit
    monsters; a touch pushes us back (--style get21: and costs HP)
  * EXP messages arrive 0.4 s late; drops fall and are picked up by pressing the key near them
  * trips walk for real to where the jump / rope / drop starts (monsters on the way count); the
    jump or climb itself takes a set time (NOT simulated: missed jumps, ropes)

--picture FILE draws the map with the character's path (blue = on the chosen floors, red = off
them), --log FILE writes what the bot printed. Files go to logs/ as sim_*, or outside the project."""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time as _rt
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bot"))

import cv2
import numpy as np


# ---- nothing here may write to the bot's own data: the real hunter saves kill counts and learned
# moves to layouts/ as it goes, and simulated runs overwrote a map's real kill counts (12-23).
# Any write under the project is dropped, except this tool's own picture in logs/.
class ReadOnly:
    dropped = {}

    @classmethod
    def blocks(cls, path):
        try:
            p = Path(path).resolve()
        except (TypeError, ValueError, OSError):
            return False
        if ROOT not in p.parents or (p.parent == ROOT / "logs" and p.name.startswith("sim_")):
            return False
        cls.dropped[p.name] = cls.dropped.get(p.name, 0) + 1
        return True


def _read_only():
    import builtins
    import io
    import os
    real_text, real_bytes, real_open = Path.write_text, Path.write_bytes, builtins.open
    real_img, real_mkdir = cv2.imwrite, Path.mkdir
    Path.write_text = lambda self, *a, **k: 0 if ReadOnly.blocks(self) else real_text(self, *a, **k)
    Path.write_bytes = lambda self, *a, **k: 0 if ReadOnly.blocks(self) else real_bytes(self, *a, **k)
    cv2.imwrite = lambda path, *a, **k: True if ReadOnly.blocks(path) else real_img(path, *a, **k)

    def guarded(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+") and not isinstance(file, int) and ReadOnly.blocks(file):
            return io.BytesIO() if "b" in mode else io.StringIO()
        return real_open(file, mode, *a, **k)
    builtins.open = guarded
    for name in ("remove", "unlink", "rename", "replace"):
        real = getattr(os, name)
        setattr(os, name, lambda path, *a, _r=real, **k: None if ReadOnly.blocks(path) else _r(path, *a, **k))


_read_only()


# ---- virtual clock: the bot's sleeps advance the fake world instead of waiting --------------
class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0
        self.world = None

    def time(self):
        return self.t

    monotonic = perf_counter = time

    def sleep(self, s):
        end = self.t + max(0.0, s)
        while self.t < end:
            dt = min(0.02, end - self.t)
            self.t += dt
            if self.world:
                self.world.step(dt)

    def __getattr__(self, name):            # strftime, localtime, gmtime...
        return getattr(_rt, name)


CLOCK = Clock()

if "--brain" in sys.argv:                  # another copy of the loop, in place of bot/brain.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("brain", sys.argv[sys.argv.index("--brain") + 1])
    sys.modules["brain"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["brain"])
import brain, controller, detect, explore, game_physics, get21, hunt     # noqa: E402
import mapgraph, moves, stage_brain, worldmap, wzmaps                     # noqa: E402
from detect import Detection                                              # noqa: E402

SCREEN_W, SCREEN_H = 1382, 807
PX, FEET = SCREEN_W // 2, 450              # where the character stands on screen
WALK = 7.0                                 # minimap px/s
HIT_EVERY = 1.2                            # s between touches of one monster
KNOCK = 1.4                                # minimap px a touch pushes the character back
LOOK_COST, FRAME_COST = 0.035, 0.008
LAND, SWING = 0.25, 0.6
MOVE_S = {"drop": 1.3, "walk_off": 1.0, "jump_up": 1.0, "climb": 3.0, "descend": 3.0, "portal": 1.5}


class World:
    def __init__(self, a, graph, scale, spawns, home_ids, rng):
        self.a, self.g, self.scale, self.rng = a, graph, scale, rng
        self.home_ids, self.attack_range = set(home_ids), a.attack_range
        self.held, self.facing, self.ctl = set(), "right", None
        start = max((graph.by_id[i] for i in home_ids), key=lambda q: q.x1 - q.x0)
        self.x = (start.x0 + start.x1) / 2
        self.y = start.level_at(self.x)
        self.start = (self.x, self.y)
        self.mobs = [{"x": sx, "home_x": sx, "plat": plat, "hp": self.a.hp, "dir": rng.choice((-1, 1)), "dead_until": 0.0,
                      "next_hit": 0.0, "hide": 0.0, "hurt": -9.0, "mad": 0.0, "died": -9.0,
                      "name": name if self.a.style == "get21" else self.a.mob} for sx, plat, name in spawns]
        self.t0 = CLOCK.t
        self.hp, self.hp_low, self.deaths = 1.0, 1.0, 0
        self.kills = self.kills_home = self.exp_events = self.picked = self.dropped = 0
        self.touched = self.left_alive = self.air = self.trips = 0
        self.exp_due, self.drops, self.gaps, self.t_kill = [], [], [], None
        self.next_push = float("inf")      # (begin() sets it)
        self.trail = []                    # (t, x, y, on_home)
        self.left_home = []                # (t, why, floor)
        self.was_home, self.last_knock = True, -99.0
        self.swing_at = self.swing_end = 0.0
        self.pressed = -9.0
        self.landed, self.trip, self.safe = True, False, 0.0
        self.move_dir, self.move_end, self.next_tap = 0, 0.0, 0.0
        self.t_move = self.t_swing = self.t_trip = self.t_idle = 0.0

    # where the character stands: the floor under x at (or a little above) its height
    def begin(self):
        """The hunt starts now."""
        self.t0 = CLOCK.t
        self.next_push = CLOCK.t + self.a.knock
        random.seed(self.a.seed)                       # (the bot's own random pauses)

    def ground(self, x, y):
        best = None
        for q in self.g.platforms:
            if q.x0 - 0.2 <= x <= q.x1 + 0.2:
                lv = q.level_at(min(max(x, q.x0), q.x1))
                if lv >= y - 1.2 and (best is None or lv < best[1]):
                    best = (q, lv)
        return best

    def plat(self):
        b = self.ground(self.x, self.y)
        return b[0] if b and abs(b[1] - self.y) < 0.6 else None

    def settle(self):
        b = self.ground(self.x, self.y)
        if b is not None:                  # (nothing under us here: fall to the floor below)
            self.y, self.firm = b[1], self.x
        elif getattr(self, "firm", None) is not None and abs(self.firm - self.x) < 3:
            self.x = self.firm             # no floor below at all: a wall ends the lowest one

    def step(self, dt):
        t = CLOCK.t
        if self.trip:                              # mid-jump / on a rope: out of it
            self.t_trip += dt
            self.world_step(dt, t)
            return
        swinging = t < self.swing_end
        if not swinging:                           # an arrow held through a swing turns us after it
            k = [k for k in ("left", "right") if k in self.held]
            self.facing = k[0] if len(k) == 1 else self.facing
        # a press starts a swing, the key just being down doesn't (tested in the game, 12-24)
        if not swinging and "ctrl" in self.held and t - self.pressed <= max(dt, 0.02):
            self.swing_at, self.swing_end, self.landed = t, t + SWING, False
            swinging = True
            if self.t_kill is not None:
                self.gaps.append(t - self.t_kill)
                self.t_kill = None
        if not self.landed and t >= self.swing_at + LAND:
            self.landed = True
            self.blow(t)
        d = (1 if "right" in self.held else 0) - (1 if "left" in self.held else 0)
        if d:
            self.move_dir, self.move_end = d, t + 0.09
        if swinging:
            self.t_swing += dt
        elif t < self.move_end:
            self.t_move += dt
            self.x += self.move_dir * WALK * dt
            self.settle()
        else:
            self.t_idle += dt
        if d and self.ctl.loot_while_walking and t >= self.next_tap:
            self.next_tap = t + (0.3 if t < self.ctl.loot_fast_until else 0.5)
            self.pickup()
        self.world_step(dt, t)

    def world_step(self, dt, t):
        if 0 < self.hp < 1:
            self.hp = min(1.0, self.hp + self.a.regen * dt)
        self.exp_events += sum(1 for e in self.exp_due if e <= t)
        self.exp_due = [e for e in self.exp_due if e > t]
        here = None if self.trip else self.plat()
        if self.a.knock and here is not None and t >= self.next_push:
            self.next_push = t + self.a.knock           # a hard hit near the edge: off the nearer end
            left = self.x - here.x0 < here.x1 - self.x
            self.x, self.last_knock = (here.x0 - 0.6 if left else here.x1 + 0.6), t
            self.settle()
            here = self.plat()
        for m in self.mobs:
            if m["dead_until"] > t:
                continue
            if m["hp"] <= 0:
                m.update(hp=self.a.hp, x=m["home_x"], mad=0.0, hurt=-9.0)
            if m["hp"] < self.a.hp and t - m["hurt"] > 6 and not m.get("left"):
                m["left"] = True                   # hit, then left alone alive for 6 s
                self.left_alive += 1
            q = m["plat"]
            v = 1.5
            if t < m["mad"] and here is q and abs(m["x"] - self.x) > 0.8:
                m["dir"], v = (1 if self.x > m["x"] else -1), 2.0
            if t - m["hurt"] > 0.35:
                m["x"] += m["dir"] * v * dt
            if m["x"] < q.x0 + 1 or m["x"] > q.x1 - 1 or self.rng.random() < 0.15 * dt:
                m["dir"] = -m["dir"]
                m["x"] = min(max(m["x"], q.x0 + 1), q.x1 - 1)
            if here is q and abs(m["x"] - self.x) * self.scale < 28 and t >= m["next_hit"]:
                m["next_hit"] = t + HIT_EVERY
                if t >= self.safe:
                    self.safe = t + 1.5             # (a moment of not being hit again)
                    self.touched += 1
                    self.hp = max(0.0, self.hp - self.a.dmg)
                    self.hp_low = min(self.hp_low, self.hp)
                    self.x += KNOCK * (1 if self.x >= m["x"] else -1)
                    self.last_knock = t
                    self.settle()
        if not self.trip and (not self.trail or t - self.trail[-1][0] >= 0.1):
            on = here is not None and here.id in self.home_ids
            if self.was_home and here is not None and not on:
                self.left_home.append((t, "knocked" if t - self.last_knock < 0.6 else "walked", here.id))
            if here is not None:
                self.was_home = on
            self.trail.append((t, self.x, self.y, on))

    def blow(self, t):
        d, here = 1 if self.facing == "right" else -1, self.plat()
        best = None
        for m in self.mobs:
            if m["dead_until"] > t or m["hp"] <= 0 or here is None:
                continue
            dx = (m["x"] - self.x) * self.scale * d
            if (m["plat"] is here or abs(m["plat"].level_at(m["x"]) - self.y) < 1.5) \
                    and -12 <= dx <= self.attack_range + self.a.extra and (best is None or dx < best[0]):
                best = (dx, m)
        if best is None and self.a.up_hits and here is not None:     # a jump swing at the ledge above
            for m in self.mobs:
                up = (self.y - m["plat"].level_at(m["x"])) * self.scale
                if (m["dead_until"] <= t and m["hp"] > 0 and 30 <= up <= 100
                        and -12 <= (m["x"] - self.x) * self.scale * d <= self.attack_range + self.a.extra):
                    best = (0, m)
                    break
        if best is None:
            self.air += 1
            return
        m = best[1]
        if self.a.stall and self.a.stall[0] <= t - self.t0 < self.a.stall[0] + self.a.stall[1]:
            return                            # the game isn't answering: the swing does nothing
        m["hp"] -= 1
        self.dealt = t
        m["left"] = False
        q = m["plat"]
        m["x"] = min(max(m["x"] + d * 1.2, q.x0 + 1), q.x1 - 1)
        m.update(hurt=t, mad=t + 6.0)
        if self.rng.random() < self.a.flash:
            m["hide"] = t + 0.25                   # the hit flash: not recognised
        if m["hp"] <= 0:
            m.update(dead_until=t + self.a.respawn, died=t)
            self.kills += 1
            self.kills_home += q.id in self.home_ids
            self.exp_due.append(t + 0.4)
            self.t_kill = t
            if self.rng.random() < 0.6:
                self.dropped += 1
                self.drops.append({"x": m["x"], "y": q.level_at(m["x"]), "t": t, "gone": None})

    def pickup(self):
        for o in self.drops:
            if o["gone"] is None and abs(o["x"] - self.x) <= 1.4 and abs(o["y"] - self.y) < 1.5 \
                    and CLOCK.t - o["t"] > 0.6:
                o["gone"] = CLOCK.t + 0.2
                self.picked += 1
                break

    def snapshot(self):
        t, mobs, bars, items = CLOCK.t, [], [], []
        for m in self.mobs:
            alive = m["dead_until"] <= t and m["hp"] > 0
            if not alive and t - m["died"] > 0.5:
                continue
            sx = PX + (m["x"] - self.x) * self.scale
            sy = FEET - 12 + (m["plat"].level_at(m["x"]) - self.y) * self.scale
            if not (0 < sx < SCREEN_W and 40 < sy < SCREEN_H - 60):
                continue
            if t - m["hurt"] < 5.0 and self.rng.random() > 0.05 and (alive or t - m["died"] < 0.3):
                bars.append((int(sx - 20), int(sx + 20), int(sy - 45), max(0.0, m["hp"] / self.a.hp)))
            if t < m["hide"] or self.rng.random() < self.a.miss:
                continue
            tall = hunt.mob_height(m["name"]) or 50        # (its feet on the floor, as on the real screen)
            mobs.append(Detection(m["name"], int(sx), int(sy + 12 - tall / 2 + self.rng.randint(-3, 3)), 50, tall, 0.95, "left" if m["dir"] < 0 else "right"))
        if self.rng.random() < 0.01:               # something misread as a monster for one look
            mobs.append(Detection(self.a.mob, self.rng.randint(100, 1280), FEET - 12, 50, 50, 0.7, "left"))
        self.drops = [o for o in self.drops if (o["gone"] is None or o["gone"] > t) and t - o["t"] < 90]
        for o in self.drops:
            sx, sy = PX + (o["x"] - self.x) * self.scale, FEET - 10 + (o["y"] - self.y) * self.scale
            if 0 < sx < SCREEN_W and 40 < sy < SCREEN_H - 60 and t - o["t"] > 0.5 and self.rng.random() > 0.05:
                items.append(Detection("item", int(sx), int(sy), 26, 24, 0.9, ""))
        if self.a.ghost_drops:                          # looks like a drop from afar only (live, 12-24)
            for q in self.g.platforms:
                gx = q.x0 + 0.2 * (q.x1 - q.x0)
                sx, sy = PX + (gx - self.x) * self.scale, FEET - 10 + (q.level_at(gx) - self.y) * self.scale
                if 220 < abs(sx - PX) < 420 and 40 < sy < SCREEN_H - 60:
                    items.append(Detection("item", int(sx), int(sy), 26, 24, 0.9, ""))
        return mobs, items, bars

# ---- fakes for the bot's game-facing parts ---------------------------------------------------
class Vision:
    minimap, hwnd = (10, 100, 160, 200), 0
    y_ref, y_why, map_dx = None, {}, 0.0

    def __init__(self, w):
        self.w = w
        self._f = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)

    def frame(self):
        self.snap = self.w.snapshot()
        self.seen = False
        CLOCK.sleep(FRAME_COST)
        return self._f

    def player(self, frame=None):
        return (self.w.x, self.w.y)

    def me_on_screen(self):
        """The name tag is hidden (--hide): worked out from the camera, ~8 px off."""
        return (PX + self.w.rng.randint(-8, 8), FEET, 0.5) if not self.w.a.no_guess else None

    def exact(self):
        return True

    def y_exact(self):
        return False

    def player_ahead(self, dt=None):
        w = self.w
        v = w.move_dir * WALK if CLOCK.t < w.move_end and CLOCK.t >= w.swing_end else 0.0
        return (w.x + v * (0.05 if dt is None else dt), w.y)

    def y_still(self, span=0.25):
        return True                      # (the fake dot is never mid-fall when read)

    def recent(self, secs=6.0):
        return []

class Controller(controller.Controller):
    """The real one (its walking, swinging, tapping) with the keys going to the fake game."""
    random_hops = False

    def __init__(self, w):
        self.w, w.ctl = w, self
        self.vision = Vision(w)
        self.keys = {"attack": "ctrl", "skill": None, "aoe": None, "jump": "alt", "pickup": "z"}
        self.held, self.mp, self.skill_uses, self.attack_mode = set(), None, 0, None
        self.stop_event = threading.Event()
        self.interrupted = False
        self.loot_while_walking, self.loot_fast_until = True, 0.0

    def check_stop(self):
        pass

    def down(self, k):
        self.held.add(k)
        self.w.held.add(k)
        if k == "ctrl":
            self.w.pressed = CLOCK.t
        if k in ("left", "right"):
            if CLOCK.t >= self.w.swing_end:
                self.w.facing = k
            # (during a swing the game ignores it)
        if k == "z":
            self.w.pickup()

    def up(self, k):
        self.held.discard(k)
        self.w.held.discard(k)

class Det:
    knows_items, knows_platforms, knows_climbables = True, False, False

    def __init__(self, w):
        self.w = w

    def use_character(self, frame, log=None):
        return None

    def platforms(self, frame):
        return []

    def look(self):
        v = self.w.ctl.vision
        if not v.seen:
            v.seen = True
            CLOCK.sleep(LOOK_COST)
        return v.snap

    def player(self, frame):
        if any(x0 <= self.w.x <= x1 for x0, x1 in self.w.a.hide):
            return None                                # behind a plant
        return (PX, FEET)

    def monsters(self, frame):
        return list(self.look()[0])

    def items(self, frame):
        return list(self.look()[1])

def bars(frame, region=None):
    x0, y0, x1, y1 = region or (0, 0, 9999, 9999)
    return [b for b in CLOCK.world.ctl.vision.snap[2] if x0 <= (b[0] + b[1]) / 2 <= x1 and y0 <= b[2] <= y1]
def build(a):
    """The real explorer on the map's real floors, with the game-facing parts swapped for fakes."""
    map_key, rng = a.map, random.Random(a.seed)
    L = json.loads((ROOT / "layouts" / f"{map_key}.json").read_text(encoding="utf-8"))
    wz = wzmaps.load(a.wz)
    tf = wzmaps.Transform(wz, L["minimap_size"])
    scale = L.get("scale") or tf.k                     # (not measured yet: the game data's, as the bot does)
    scale = L.get("scale") or tf.k                     # (not measured yet: the game data's, as the bot does)
    plats = []
    for fid, x0, x1, prof in wzmaps.platforms(wz, tf):
        if x1 - x0 < 1.5:
            continue
        y = sum(b for _, b in prof) / len(prof)
        flat = max(b for _, b in prof) - min(b for _, b in prof) < 0.3
        plats.append(mapgraph.Platform(fid, x0, x1, y, profile=() if flat else tuple(prof)))
    W = worldmap.WorldMap(map_key, plats, log=lambda s: None, fixed=plats)
    phys = moves.load()
    if not (phys or {}).get("variants"):
        phys = {"variants": game_physics.variants()}
    G = W.graph([dict(c) for c in L["climbables"]], phys, scale)
    dot = mapgraph.DOT_ABOVE_SURFACE
    spawns = []
    for s in wz["spawns"]:
        mx, my = tf.x(s["x"]), tf.y(s["y"]) - dot
        cand = [q for q in G.platforms if q.x0 <= mx <= q.x1]
        if cand:
            q = min(cand, key=lambda q: abs(q.level_at(mx) - my))
            if abs(q.level_at(mx) - my) < 3:
                spawns.append((mx, q, (s.get("name") or "?").lower().replace(" ", "_").replace(".", "")))

    # the explorer, on the real graph, without the learned-map files
    ex = explore.Explorer.__new__(explore.Explorer)
    ex.verbose = True
    ex.log = lambda msg: print(msg)
    ex.graph, ex.spawn_on = G, wzmaps.spawn_floors(wz)
    none = lambda *x, **k: None
    ex.world = types.SimpleNamespace(plats={}, dirty=False, fixed=True, _visits={}, edges={}, skip_until={},
                                     observe=none, save=none, record=none, failed_target=none)
    ex.target, ex.target_why, ex.sweep_to, ex.failed, ex.moves_to_target = None, "", None, {}, 0
    ex.started = CLOCK.t
    for name in ("observe", "draw", "observe_ropes", "see_platforms", "confirm_here", "rebuild", "_missed"):
        setattr(ex, name, none)
    floors = [i for i in a.floors if i in G.by_id]
    if not floors:                                     # (none given for this map: its widest spawn floor)
        floors = [max((x[1] for x in spawns), key=lambda q: q.x1 - q.x0).id]
    home_ids = set().union(*(ex.floor_group(G.by_id[i]) for i in floors))
    w = CLOCK.world = World(a, G, scale, spawns, home_ids, rng)
    c = Controller(w)
    nav = types.SimpleNamespace(
        layout=types.SimpleNamespace(key=map_key, climbables=L["climbables"], scale=L.get("scale")),
        scale=L.get("scale"), pos=lambda: c.vision.player(), on_climbable=lambda pos=None: None,
        get_off_climbable=lambda: False, leave_rope=lambda side: None, calibrate_scale=none, hang_on=lambda *x, **k: False,
        off_rope_top=lambda: False,
        grab_check=None, wz=wz, wz_tf=tf, _climb_until_stop=none, _odd_since=None,
        map_changed=lambda: CLOCK.sleep(0.01))         # (never; what the run loop does between ticks)
    ex.c, ex.n = c, nav
    ex.find_player, ex.climb_visible = None, none
    ex.stay_mode, ex.stay_floors, ex.home = a.style == "stay", {map_key: floors}, None
    ex.lap_mode, ex.clear_mode = a.style in ("clear", "fast"), a.style != "fast"
    ex.execute = lambda cur, nxt, kind, x: execute(ex, w, cur, nxt, kind, x)
    return c, nav, ex, w, G


def execute(ex, w, cur, nxt, kind, x):
    """One move of a trip: walk there for real, then the jump / rope / drop takes a set time."""
    ex.heading_x = x
    if abs(x - w.x) > 1.0:
        ex.c.move_to(x, tol=1.0, timeout=8 + abs(x - w.x) * 0.3, on_tick=ex.walk_tick)
        if ex.c.interrupted or abs(x - w.x) > 1.6 or kind == "walk":
            return True
    ex.c.release_all()
    w.trip = True
    CLOCK.sleep(MOVE_S.get(kind, 1.0))
    w.trip = False
    w.x = min(max(w.x, nxt.x0 + 1.0), nxt.x1 - 1.0)
    w.y = nxt.level_at(w.x)
    w.safe = CLOCK.t + 0.3
    w.was_home = nxt.id in w.home_ids                  # (a planned trip isn't walking off)
    w.trips += 1
    return True


def fake_game(a):
    """Swap what reads the game for the fake one, in every module of the bot."""
    for mod in (brain, controller, detect, explore, get21, hunt, mapgraph, stage_brain, worldmap):
        mod.time = CLOCK
    world = lambda: CLOCK.world

    class LootLog:
        ok, _ocr, mesos, pickups, items, recent = True, None if a.no_exp else object(), 0, 0, {}, []
        last_pickup = last_exp_event = 0.0
        exp_events = property(lambda self: world().exp_events)

        def __init__(self, *x, **k):
            pass

        def stop(self):
            pass
    sys.modules["loot"] = types.ModuleType("loot")
    sys.modules["loot"].LootLog = LootLog
    hunt.load_chair = lambda ch: None
    hunt.Watcher = lambda: types.SimpleNamespace(check=lambda *x, **k: None, players=0)
    hunt.alert.PopupWatch = lambda *x, **k: types.SimpleNamespace(close=lambda: None)
    detect.monster_bars = hunt.monster_bars = brain.monster_bars = bars
    for mod in (brain, hunt, get21, stage_brain):
        mod.hp_fraction = lambda f: world().hp
    for mod in (brain, hunt):
        mod.mp_fraction, mod.exp_fraction = (lambda f: 1.0), (lambda f: 0.5)
    get21.mp_fraction = lambda f: 1.0
    B = brain.Brain
    B.GUARD = False
    B.keep_picture = lambda self, *x, **k: None
    B.dmg_step = lambda self, *x, **k: [("dealt", -999, -999)] if 0 <= CLOCK.t - getattr(world(), "dealt", -9.0) < 0.8 else []
    for name in ("note_players", "misread_check", "save_kill_frame_due", "missed_check", "lost_unhit"):
        setattr(B, name, lambda self, *x, **k: None)
    B.channel_check = lambda self: False
    B.real_monster = lambda self, m: True
    B.matched_drops = lambda self, items, *x, **k: items
    for name, value in (s.split("=") for s in a.set):
        setattr(brain, name, type(getattr(brain, name))(float(value)))


def hunt_as_app(a, c, nav, ex, w):
    """The app's hunt: Brain.run, watchdog and all."""
    h = brain.Brain(controller=c, detector=Det(w), nav=nav, explorer=ex)
    h.attack_range, h.last_exp, h.clear_mode, h.no_park = a.attack_range, 0.5, a.style != "fast", True
    h.rest = lambda *x, **k: None
    w.begin()
    h.run(a.minutes * 60)
    return h


def hunt_as_stage(a, c, nav, ex, w):
    """A Get to 21 training stage: StageBrain.hunt in rounds, with HP, resting and dying."""
    end, stats = CLOCK.t + a.minutes * 60, {"rests": 0, "rounds": 0, "changes": 0}
    run = types.SimpleNamespace(c=c, det=Det(w), log=print, stopped=lambda: CLOCK.t >= end, use_profile=False,
                                hp_pot=None, mp_pot=None, skill=None, mob_rules={}, quest_line=lambda: "")

    def check_dead(run, frame=None):
        if w.hp > 0:
            return
        w.deaths += 1
        w.hp, (w.x, w.y) = 1.0, w.start
        w.held.clear()
        raise get21.Died()

    def next_round(h):                                 # (the real one changes channel: all monsters new)
        stats["changes"] += 1
        CLOCK.sleep(10)
        for m in w.mobs:
            m.update(hp=a.hp, dead_until=0.0)
        h.explorer.new_channel()
    get21.check_dead = check_dead
    detect.ALLOWED = {m["name"] for m in w.mobs}
    h = None
    w.begin()
    while CLOCK.t < end:
        try:
            h = stage_brain.StageBrain(run, nav, ex)
            h.last_exp = 0.5
            done = h.hunt(lambda: bool(a.until) and w.kills >= a.until, timeout=end - CLOCK.t,
                          mobs_only=set(a.only) or None, on_round=next_round if a.channels else None)
            print(f"[sim] the stage's hunt ended: {done}")
            break
        except get21.Died:
            print("[sim] died - revived at the start")
        finally:
            if h is not None:
                stats["rests"] += h.stats["rests"]
                stats["rounds"] = ex.round_n - 1
    h.stats.update(stats)
    return h


def one(a):
    fake_game(a)
    c, nav, ex, w, G = build(a)
    import builtins
    real, err, h = builtins.print, None, None
    log = open(a.log, "w", encoding="utf-8") if a.log else None
    builtins.print = (lambda *x, **k: real(f"[{CLOCK.t - w.t0:6.2f}]", *x, file=log)) if log else (lambda *x, **k: None)
    try:
        h = (hunt_as_stage if a.style == "get21" else hunt_as_app)(a, c, nav, ex, w)
    except Exception:
        import traceback
        err = traceback.format_exc()
    builtins.print = real
    if a.picture:
        draw(w, G, a.picture)
    if err:
        return {"err": err}
    tot = (CLOCK.t - w.t0) or 1
    m, g, pc = tot / 60, sorted(w.gaps), lambda t: round(100 * t / tot)
    q = lambda f: round(g[int(f * (len(g) - 1))], 2) if g else None
    out = {"kills": round(w.kills / m, 1), "gap50": q(0.5), "gap90": q(0.9), "swinging": pc(w.t_swing),
           "walking": pc(w.t_move), "standing": pc(w.t_idle), "trips": pc(w.t_trip),
           "picked": round(100 * w.picked / max(1, w.dropped)), "left hurt": round(w.left_alive / m, 1),
           "hit": round(w.touched / m, 1), "air": w.air, "stuck": h.stats["unsticks"], "flips": h.stats.get("flip_flops", 0)}
    if a.style == "stay":
        out["walked off"] = sum(1 for z in w.left_home if z[1] == "walked")
    if a.style == "get21":
        out.update({"rounds": h.stats["rounds"], "rests": h.stats["rests"], "lowest HP": round(100 * w.hp_low), "deaths": w.deaths})
    return out


def draw(w, G, out):
    xs = [q.x0 for q in G.platforms] + [q.x1 for q in G.platforms]
    ys = [q.level_at(q.x0) for q in G.platforms] + [q.level_at(q.x1) for q in G.platforms]
    x0, y0 = min(xs) - 3, min(ys) - 6
    k = 9
    W_, H_ = int((max(xs) + 3 - x0) * k), int((max(ys) + 6 - y0) * k) + 40
    img = np.full((H_, W_, 3), 32, np.uint8)
    P = lambda x, y: (int((x - x0) * k), int((y - y0) * k))
    for q in G.platforms:
        col = (90, 200, 90) if q.id in w.home_ids else (150, 150, 150)
        pts = [P(x, q.level_at(x)) for x in np.linspace(q.x0, q.x1, 12)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, col, 3 if q.id in w.home_ids else 2)
        cv2.putText(img, str(q.id), (pts[0][0], pts[0][1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    for i in range(1, len(w.trail)):
        a, b = w.trail[i - 1], w.trail[i]
        if abs(a[1] - b[1]) > 6 or abs(a[2] - b[2]) > 0.01 and abs(a[1] - b[1]) > 3:
            continue
        col = (235, 160, 60) if b[3] else (60, 60, 235)
        pa, pb = P(a[1], a[2] - 1.2), P(b[1], b[2] - 1.2)
        cv2.line(img, pa, pb, col, 2)
    for t, why, _ in w.left_home:
        at = min(w.trail, key=lambda z: abs(z[0] - t))
        if why == "walked":
            cv2.putText(img, "!", P(at[1], at[2] - 1.6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(img, "green = the chosen floors, blue path = on them, red = off them, ! = walked off", (8, H_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (220, 220, 220), 1)
    cv2.imwrite(str(out), img)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default="northerntopofconstructionsite")
    ap.add_argument("--wz", default="010003081")
    ap.add_argument("--floors", type=int, nargs="+", default=[40042, 30056, 40007],
                    help="chosen floors (stay mode)")
    ap.add_argument("--style", choices=("stay", "clear", "fast", "get21"), default="stay")
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--attack-range", type=float, default=50)
    ap.add_argument("--hp", type=int, default=3, help="swings a monster takes")
    ap.add_argument("--respawn", type=float, default=12)
    ap.add_argument("--miss", type=float, default=0.05, help="share of looks the detector misses a monster")
    ap.add_argument("--flash", type=float, default=0.35, help="share of hits that hide the monster 0.25 s")
    ap.add_argument("--up-hits", action="store_true", help="swings at monsters on the ledge above land")
    ap.add_argument("--extra", type=float, default=12, help="px past the attack range a swing still lands")
    ap.add_argument("--ghost-drops", action="store_true", help="scenery that looks like a drop from afar")
    ap.add_argument("--mob", default="octopus", help="monster kind: sets how tall it stands on screen")
    ap.add_argument("--stall", type=lambda s: [float(x) for x in s.split(",")] if s else None, default=None,
                    help="start,length in s: swings do nothing for that long")
    ap.add_argument("--set", action="append", default=[], help="NAME=VALUE: another value for a brain.py constant")
    ap.add_argument("--brain", default=None, help="another copy of brain.py to run instead")
    ap.add_argument("--no-exp", action="store_true", help="EXP messages can't be read")
    ap.add_argument("--knock", type=float, default=0, help="knocked off the floor every this many s")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None, help="just this one, here (else: --seeds runs)")
    ap.add_argument("--log")
    ap.add_argument("--picture", help="draw the run (with --seed)")
    ap.add_argument("--dmg", type=float, default=0.07, help="get21: HP a touch costs")
    ap.add_argument("--hide", type=lambda s: tuple(float(v) for v in s.split("-")), nargs="+", default=[],
                    help="minimap x ranges (150-153) where a plant hides the name tag")
    ap.add_argument("--no-guess", action="store_true", help="... and its spot isn't worked out from the camera")
    ap.add_argument("--regen", type=float, default=0.01, help="get21: HP back per second")
    ap.add_argument("--only", nargs="+", default=[], help="get21: only the floors where these spawn")
    ap.add_argument("--until", type=int, default=0, help="get21: the stage is done after this many kills")
    ap.add_argument("--channels", action="store_true", help="get21: change channel after each round")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.seed is not None:
        print(json.dumps(one(a)))
        return
    from concurrent.futures import ThreadPoolExecutor

    def go(seed):
        cmd = [sys.executable, __file__, *sys.argv[1:], "--seed", str(seed)]
        for opt in ("--log", "--picture"):             # one file per seed
            if opt in cmd:
                p = Path(cmd[cmd.index(opt) + 1])
                cmd[cmd.index(opt) + 1] = str(p.with_name(f"{p.stem}_{seed}{p.suffix}"))
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"})
        try:
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            return {"err": " | ".join((r.stderr or r.stdout).strip().splitlines()[-3:])}
    with ThreadPoolExecutor(min(8, a.jobs)) as pool:
        res = list(pool.map(go, range(1, a.seeds + 1)))
    print(f"{a.map}, {a.style}, {a.minutes:g} min x {a.seeds} seeds, monsters take {a.hp} swings, back after {a.respawn:g} s")
    ok = [r for r in res if "kills" in r]
    for r in res:
        if r.get("err"):
            print("FAILED:", r["err"])
    if ok:
        print("".join(f"{c:>11}" for c in ok[0]))
        print("".join(f"{sum(r[c] or 0 for r in ok) / len(ok):11.1f}" for c in ok[0])
              + "   kills/min by seed: " + " ".join(str(r["kills"]) for r in ok))
    if len(ok) < len(res):
        sys.exit(1)


if __name__ == "__main__":
    main()
