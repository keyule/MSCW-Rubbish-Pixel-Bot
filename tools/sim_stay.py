"""Offline simulator: runs the bot's real hunter + explorer code (bot/hunt.py, bot/explore.py)
against a fake game built from the map's game data - no game, no keys pressed - and draws
what happened. Made to test Stay mode: does the bot keep to its chosen floor, does it walk
off by itself, and does it come back up after being knocked down?

    python tools/sim_stay.py                                   # Excavation Site I, saved floors
    python tools/sim_stay.py --floors 30081 --minutes 15 --knock-every 40 --seed 3

What's real: every decision - which monster to fight, chasing, edges, sweeping the floor,
stay mode's "go back up". What's faked: the screen (monsters are placed where the detector
would report them), the keys (walking moves the dot ~7 minimap px/s, a swing hits what's in
reach), monsters (wander on their spawn floor, take 2 hits, respawn after 7 s, knock the
character back when they touch it) and the way back up after a fall (a 3 s trip, not the
real rope climbing - that part isn't simulated).

Writes logs/sim_stay_<floors>.png: the map, the chosen floor(s) in green, the character's
path (blue = on a chosen floor, red = off it), X = knocked off on purpose, ! = left a chosen
floor with no knock (walked off by itself)."""
import argparse
import json
import random
import sys
import threading
import time as _rt
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bot"))

import numpy as np
import cv2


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
fake_time = CLOCK

import mapgraph, worldmap, moves, game_physics, wzmaps     # noqa: E402
from mapgraph import Platform                               # noqa: E402

SCREEN_W, SCREEN_H = 1382, 807
PX, FEET = SCREEN_W // 2, 450              # where the character stands on screen
WALK = 7.0                                 # minimap px/s
HIT_EVERY = 1.2                            # s between touches of one monster
KNOCK = 1.4                                # minimap px a touch pushes the character back


class World:
    def __init__(self, graph, scale, spawns, home_ids, attack_range, knock_every, rng):
        self.g, self.scale, self.rng = graph, scale, rng
        self.home_ids = set(home_ids)
        self.attack_range = attack_range
        self.knock_every = knock_every
        self.next_knock = CLOCK.t + knock_every if knock_every else None
        self.held = set()
        self.facing = "right"
        home = [graph.by_id[i] for i in home_ids]
        start = max(home, key=lambda q: q.x1 - q.x0)
        self.x = (start.x0 + start.x1) / 2
        self.y = start.level_at(self.x)
        self.mobs = []
        for sx, plat in spawns:
            self.mobs.append({"x": sx, "home_x": sx, "plat": plat, "hp": 2, "dir": rng.choice((-1, 1)),
                              "dead_until": 0.0, "next_hit": 0.0, "name": "ghost_stump"})
        self.kills, self.kills_home = 0, 0
        self.exp_events = 0
        self.trail = []                    # (t, x, y, on_home)
        self.events = []                   # (t, kind, x, y)
        self.last_knock = -99.0
        self.was_home = True
        self.left_home = []                # (t, why)
        self.fall_until = 0.0

    # where the character stands: the floor under x at (or a little above) its height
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
        if b is None:
            return
        if b[1] > self.y + 0.6:            # nothing under us here: fall to the floor below
            self.fall_until = CLOCK.t + 0.4
        self.y = b[1]

    def step(self, dt):
        # the attack key held down (hunt's fight_target, get21.fight): the game swings again by
        # itself as each swing ends
        if "ctrl" in self.held and CLOCK.t >= getattr(self, "next_swing", 0.0):
            self.next_swing = CLOCK.t + 0.6
            self.swing()
        t = CLOCK.t
        if t >= self.fall_until:
            d = (1 if "right" in self.held else 0) - (1 if "left" in self.held else 0)
            if d:
                self.x += d * WALK * dt
                self.settle()
        # monsters wander on their floor and bump into the character
        for m in self.mobs:
            if m["dead_until"] > t:
                continue
            if m["hp"] <= 0:
                m.update(hp=2, x=m["home_x"])
            q = m["plat"]
            m["x"] += m["dir"] * 1.5 * dt
            if m["x"] < q.x0 + 1 or m["x"] > q.x1 - 1 or self.rng.random() < 0.15 * dt:
                m["dir"] = -m["dir"]
                m["x"] = min(max(m["x"], q.x0 + 1), q.x1 - 1)
            here = self.plat()
            if here is q and abs(m["x"] - self.x) * self.scale < 28 and t >= m["next_hit"] \
                    and t >= self.fall_until:
                m["next_hit"] = t + HIT_EVERY
                self.x += KNOCK * (1 if self.x >= m["x"] else -1)
                self.last_knock = t
                self.settle()
        if self.next_knock is not None and t >= self.next_knock:
            self.next_knock = t + self.knock_every
            q = self.plat()
            if q is not None and q.id in self.home_ids:
                # a hard hit near an edge: pushed off the nearer end
                side = -1 if self.x - q.x0 < q.x1 - self.x else 1
                self.x = (q.x0 - 0.6) if side < 0 else (q.x1 + 0.6)
                self.last_knock = t
                self.events.append((t, "knock", self.x, self.y))
                self.settle()
        here = self.plat()
        on = here is not None and here.id in self.home_ids
        if self.was_home and here is not None and not on:
            why = "knocked" if t - self.last_knock < 0.6 else "walked"
            self.left_home.append((t, why, here.id))
            if why == "walked":
                self.events.append((t, "walked", self.x, self.y))
        if here is not None:
            self.was_home = on
        if not self.trail or t - self.trail[-1][0] >= 0.1:
            self.trail.append((t, self.x, self.y, on))

    def swing(self):
        d = 1 if self.facing == "right" else -1
        here = self.plat()
        for m in self.mobs:
            if m["dead_until"] > CLOCK.t or m["hp"] <= 0:
                continue
            dx = (m["x"] - self.x) * self.scale
            same = here is not None and (m["plat"] is here or abs(m["plat"].level_at(m["x"]) - self.y) < 1.5)
            if same and -12 <= dx * d <= self.attack_range + 15:
                m["hp"] -= 1
                if m["hp"] <= 0:
                    m["dead_until"] = CLOCK.t + 7.0
                    self.kills += 1
                    self.kills_home += m["plat"].id in self.home_ids
                    self.exp_events += 1
                break

    def detections(self):
        from detect import Detection
        out = []
        for m in self.mobs:
            if m["dead_until"] > CLOCK.t:
                continue
            sx = PX + (m["x"] - self.x) * self.scale
            my = m["plat"].level_at(m["x"])
            sy = FEET - 12 + (my - self.y) * self.scale
            if 0 < sx < SCREEN_W and 40 < sy < SCREEN_H - 60:
                out.append(Detection(m["name"], int(sx), int(sy), 60, 60, 0.95,
                                     "left" if m["dir"] < 0 else "right"))
        return out


# ---- fakes for the bot's game-facing parts ---------------------------------------------------
class Vision:
    minimap = (10, 100, 160, 200)
    hwnd = 0

    def __init__(self, w):
        self.w = w
        self._f = np.zeros((SCREEN_H, SCREEN_W, 3), np.uint8)

    def frame(self):
        return self._f

    def player(self, frame=None):
        return (round(self.w.x, 1), round(self.w.y, 1))

    def exact(self):
        return False

    def y_still(self, span=0.25):
        return True                      # (the fake dot is never mid-fall when read)


class Controller:
    HOP_MIN_LEFT = 14.0
    SWING_GAP = 0.6

    def __init__(self, w):
        self.w = w
        self.vision = Vision(w)
        self.keys = {"attack": "ctrl", "skill": None, "aoe": None, "jump": "alt", "pickup": "z"}
        self.stop_event = threading.Event()
        self.interrupted = False
        self.swing_ready = 0.0
        self.mp = None
        self.attack_mode = None
        self.skill_off = False
        self.loot_fast_until = 0.0
        self.geo_walls = self.geo_floors = []
        self.skill_uses = 0
        self.last_attack = 0.0

    def check_stop(self):
        pass

    slide_s = None

    def down(self, k):
        if k == "ctrl":
            self.w.held.add(k)
        if k in ("left", "right"):
            self.w.held.discard("left" if k == "right" else "right")
            self.w.held.add(k)
            self.w.facing = k

    def up(self, k):
        self.w.held.discard(k)

    def release_all(self):
        self.w.held.clear()

    def face(self, d):
        self.w.facing = d

    def can_swing(self):
        return CLOCK.t >= self.swing_ready

    def swing(self):
        self.swing_ready = CLOCK.t + 0.6
        self.w.swing()
        CLOCK.sleep(0.05)

    def hold_swing(self):
        self.w.held.add("ctrl")              # (World.step swings while it's held)
        self.w.next_swing = CLOCK.t + 0.6
        self.w.swing()
        return "ctrl"

    def attack(self, times=1):
        for _ in range(times):
            self.swing()
            CLOCK.sleep(0.6)

    def move_to(self, x, tol=1.5, timeout=None, on_tick=None, **kw):
        self.interrupted = False
        end = CLOCK.t + (timeout or 5.0)
        nxt = CLOCK.t + 0.3
        while CLOCK.t < end:
            dx = x - self.w.x
            if abs(dx) <= tol:
                break
            self.down("right" if dx > 0 else "left")
            CLOCK.sleep(0.05)
            if on_tick and CLOCK.t >= nxt:
                nxt = CLOCK.t + 0.3
                if on_tick(self.vision.player(), "right" if dx > 0 else "left"):
                    self.interrupted = True
                    break
        self.release_all()
        return self.vision.player()

    def __getattr__(self, name):          # tap, jump, pickup, maybe_hop... : nothing to fake
        return lambda *a, **k: None


class Det:
    knows_items = knows_platforms = knows_climbables = False

    def __init__(self, w):
        self.w = w

    def use_character(self, frame):
        return None

    def player(self, frame):
        return (PX, FEET)

    def monsters(self, frame):
        return self.w.detections()

    def items(self, frame):
        return []

    def platforms(self, frame):
        return []


def build(map_key, wz_id, floors, minutes, knock_every, seed, attack_range):
    rng = random.Random(seed)
    L = json.loads((ROOT / "layouts" / f"{map_key}.json").read_text(encoding="utf-8"))
    wz = wzmaps.load(wz_id)
    tf = wzmaps.Transform(wz, L["minimap_size"])
    plats = []
    for fid, x0, x1, prof in wzmaps.platforms(wz, tf):
        if x1 - x0 < 1.5:
            continue
        y = sum(b for _, b in prof) / len(prof)
        flat = max(b for _, b in prof) - min(b for _, b in prof) < 0.3
        plats.append(Platform(fid, x0, x1, y, profile=() if flat else tuple(prof)))
    W = worldmap.WorldMap(map_key, plats, log=lambda s: None, fixed=plats)
    phys = moves.load()
    if not (phys or {}).get("variants"):
        phys = {"variants": game_physics.variants()}
    G = W.graph([dict(c) for c in L["climbables"]], phys, L["scale"])
    dot = mapgraph.DOT_ABOVE_SURFACE
    spawns = []
    for s in wz["spawns"]:
        mx, my = tf.x(s["x"]), tf.y(s["y"]) - dot
        cand = [q for q in G.platforms if q.x0 <= mx <= q.x1]
        if cand:
            q = min(cand, key=lambda q: abs(q.level_at(mx) - my))
            if abs(q.level_at(mx) - my) < 3:
                spawns.append((mx, q))

    import explore, hunt, get21
    for mod in (explore, hunt, mapgraph, worldmap, get21):
        mod.time = fake_time

    # the explorer, on the real graph, without the learned-map files
    ex = explore.Explorer.__new__(explore.Explorer)
    ex.verbose = True
    ex.log = lambda msg: print(msg)
    ex.graph, ex.spawn_on = G, wzmaps.spawn_floors(wz)
    ex.world = types.SimpleNamespace(plats={}, dirty=False, fixed=True, _visits={},
                                     observe=lambda *a, **k: None, save=lambda: None)
    ex.target, ex.target_why, ex.sweep_to, ex.failed, ex.moves_to_target = None, "", None, {}, 0
    ex.started = CLOCK.t
    for name in ("observe", "draw", "observe_ropes", "see_platforms", "confirm_here"):
        setattr(ex, name, lambda *a, **k: None)
    home_ids = set().union(*(ex.floor_group(G.by_id[i]) for i in floors))
    w = World(G, L["scale"], spawns, home_ids, attack_range, knock_every, rng)
    CLOCK.world = w
    c = Controller(w)
    nav = types.SimpleNamespace(
        layout=types.SimpleNamespace(key=map_key, climbables=L["climbables"], scale=L["scale"]),
        scale=L["scale"], pos=lambda: c.vision.player(), on_climbable=lambda pos=None: None,
        get_off_climbable=lambda: False, leave_rope=lambda side: None, calibrate_scale=lambda: None,
        grab_check=None, wz=wz, wz_tf=tf)
    ex.c, ex.n = c, nav

    def go(cur, target):
        # the trip back is not simulated move by move: it takes 3 s and lands on the floor
        w.events.append((CLOCK.t, "route", w.x, w.y))
        ex.log(f"[sim] route {cur.id} -> {target.id}: 3 s trip (ropes/jumps not simulated)")
        CLOCK.sleep(3.0)
        w.x = min(max(w.x, target.x0 + 2), target.x1 - 2)
        w.y = target.level_at(w.x)
        w.held.clear()
        return True
    ex.go = go

    # the hunter, its real __init__ with the game-facing parts swapped for fakes
    loot = types.ModuleType("loot")

    class LootLog:
        ok, _ocr, mesos, pickups, items, recent, last_pickup, last_exp_event = True, object(), 0, 0, {}, [], 0.0, 0.0

        def __init__(self, *a, **k):
            pass

        @property
        def exp_events(self):
            return w.exp_events

        def stop(self):
            pass
    loot.LootLog = LootLog
    sys.modules["loot"] = loot
    hunt.Navigator = lambda c_: nav
    hunt.Explorer = lambda c_, n_, climb_source=None: ex
    hunt.Detector = hunt.YoloDetector = lambda *a, **k: Det(w)
    hunt.load_chair = lambda ch: None
    hunt.Watcher = lambda: types.SimpleNamespace(check=lambda *a, **k: None)
    hunt.alert.PopupWatch = lambda *a, **k: None
    hunt.hp_fraction = lambda f: 1.0
    hunt.mp_fraction = lambda f: 1.0
    hunt.exp_fraction = lambda f: 0.5
    h = hunt.Hunter(controller=c)
    h.attack_range = attack_range
    h.last_exp = 0.5
    for name in ("note_players", "misread_check", "save_kill_frame_due", "missed_check", "lost_unhit"):
        setattr(h, name, lambda *a, **k: None)
    h.channel_check = lambda: False
    h.dmg_step = lambda *a, **k: []
    h.matched_drops = lambda items, *a, **k: items
    h.real_monster = lambda m: True
    h.died = lambda *a, **k: False
    h.rest = lambda *a, **k: None

    # Stay mode as the app sets it (app._apply_rotation, style "stay")
    ex.lap_mode = False
    ex.stay_floors = {map_key: list(floors)}
    ex.stay_mode = True
    ex.home = None
    h.clear_mode = ex.clear_mode = True
    return h, ex, w, G


def build_all(a):
    return build(a.map, a.wz, a.floors, a.minutes, a.knock_every, a.seed, a.attack_range)


def run(args):
    global T0
    T0 = CLOCK.t
    import builtins
    _print = builtins.print
    if not getattr(builtins, "_sim_stamped", False):
        builtins._sim_stamped = True
        builtins.print = lambda *x, **k: _print(f"[{CLOCK.t - T0:6.1f}s]", *x, **k)
    h, ex, w, G = build_all(args)
    end = CLOCK.t + args.minutes * 60
    ticks = 0
    while CLOCK.t < end:
        try:
            h.tick()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[sim] tick failed at {CLOCK.t - T0:.1f}s: {e}")
            break
        CLOCK.sleep(0.08)                 # a tick takes ~80 ms with the trained model
        ticks += 1
    return h, ex, w, G, ticks


def draw(w, G, floors, out):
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
    for t, kind, x, y in w.events:
        pt = P(x, y - 1.2)
        if kind == "knock":
            cv2.drawMarker(img, pt, (0, 200, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        elif kind == "walked":
            cv2.putText(img, "!", (pt[0] - 4, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(img, f"floors {floors}: green = chosen, blue path = on them, red = off them, "
                     f"X = knocked off, ! = walked off", (8, H_ - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (220, 220, 220), 1)
    cv2.imwrite(str(out), img)


def report(h, w, ticks, minutes, floors):
    on = sum(1 for t in w.trail if t[3]) / max(1, len(w.trail))
    knocked = [x for x in w.left_home if x[1] == "knocked"]
    walked = [x for x in w.left_home if x[1] == "walked"]
    # how long each trip off the chosen floors lasted
    trips, start = [], None
    for t, x, y, o in w.trail:
        if not o and start is None:
            start = t
        elif o and start is not None:
            trips.append(t - start)
            start = None
    print()
    print(f"==== {minutes} simulated min on floor(s) {floors}  ({ticks} ticks)")
    print(f"time on the chosen floor(s): {on:.0%}")
    print(f"kills: {w.kills} ({w.kills_home} on the chosen floors, {w.kills - w.kills_home} elsewhere)")
    print(f"left the chosen floors: {len(knocked)} knocked off, {len(walked)} WALKED OFF BY ITSELF"
          + (f" (at {', '.join(f'{t - T0:.0f}s to {pid}' for t, _, pid in walked)})" if walked else ""))
    if trips:
        print(f"time to get back: avg {sum(trips) / len(trips):.1f}s, max {max(trips):.1f}s")
    if start is not None:
        print(f"still off the chosen floors at the end (since {start - T0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default="excavationsitei")
    ap.add_argument("--wz", default="010004130", help="the map's id in the game data")
    ap.add_argument("--floors", type=int, nargs="+", default=None,
                    help="platform ids to stay on (default: the saved Stay floors for the map)")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--knock-every", type=float, default=45, help="s between forced knock-offs (0 = none)")
    ap.add_argument("--attack-range", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quiet", action="store_true", help="only the summary")
    a = ap.parse_args()
    s = {}
    try:
        s = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    a.floors = a.floors or (s.get("stay_floors") or {}).get(a.map)
    if not a.floors:
        raise SystemExit("no floors: pass --floors (platform ids from the Rotation tab)")
    a.attack_range = a.attack_range or float(s.get("attack_range") or 50)
    if a.quiet:
        import builtins, io
        _p = builtins.print
        builtins.print = lambda *x, **k: None
    h, ex, w, G, ticks = run(a)
    if a.quiet:
        builtins.print = _p
    report(h, w, ticks, a.minutes, a.floors)
    out = ROOT / "logs" / f"sim_stay_{'_'.join(map(str, a.floors))}.png"
    out.parent.mkdir(exist_ok=True)
    draw(w, G, a.floors, out)
    print(f"picture: {out}")
