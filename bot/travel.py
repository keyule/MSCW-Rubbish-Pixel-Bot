"""Travel between maps through portals, using the game's map data (wzmaps.py).

    python bot/travel.py "Kerning City Middle Forest III"     # go there
    python bot/travel.py --plan "Henesys Hunting Ground I"    # just print the route

Every map's portals say which map (and which portal there) they lead to, so the maps form a
graph. `plan()` finds the fewest-portal route; `travel()` walks it: on each map it routes to the
floor under the next portal with the explorer's planner, lines up on the portal, presses Up,
waits for the next map to load, checks it arrived where the data said, and carries on.
"""
import json
import sys
import time
from pathlib import Path
from collections import deque

import wzmaps

UP_PORTALS = (1, 2)        # portal types you enter by pressing Up (2 = visible, 1 = hidden)
TOUCH_PORTALS = (3,)       # ... and by walking into them (Henesys Hunting Ground I -> II -> III)
USABLE = UP_PORTALS + TOUCH_PORTALS
NO_MAP = 999999999

_graph = None


def graph():
    """{map id: [(portal, to map id)]} for every exported map, only portals to known maps."""
    global _graph
    if _graph is None:
        idx = wzmaps.index()
        _graph = {}
        for mid in idx:
            m = wzmaps.load(mid)
            out = []
            for p in m["portals"]:
                to = f"{p['to_map']:09d}"
                if p["type"] in USABLE and p["to_map"] != NO_MAP and to in idx and to != mid:
                    out.append((p, to))
            _graph[mid] = out
    return _graph


def resolve(dest):
    """A map id from a map id or a (roughly typed) map name."""
    idx = wzmaps.index()
    d = str(dest).strip()
    if d.isdigit() and f"{int(d):09d}" in idx:
        return f"{int(d):09d}"
    return wzmaps.find(d) or next((k for k, v in idx.items() if v["name"].lower() == d.lower()), None)


def plan(src, dst):
    """[(map id, portal dict, next map id), ...] with the fewest portals, or None."""
    g = graph()
    src, dst = f"{int(src):09d}", f"{int(dst):09d}"
    prev = {src: None}
    q = deque([src])
    while q:
        m = q.popleft()
        if m == dst:
            steps = []
            while prev[m] is not None:
                a, p = prev[m]
                steps.append((a, p, m))
                m = a
            return steps[::-1]
        for p, to in g.get(m, []):
            if to not in prev:
                prev[to] = (m, p)
                q.append(to)
    return None


def describe(steps):
    idx = wzmaps.index()
    return [f"{idx[a]['name']} --[{p['name']}]--> {idx[b]['name']}" for a, p, b in steps]


def reachable_names(src):
    """Names of all maps reachable from src, for the panel's list."""
    g = graph()
    seen, q = {src}, deque([src])
    while q:
        m = q.popleft()
        for _, to in g.get(m, []):
            if to not in seen:
                seen.add(to)
                q.append(to)
    idx = wzmaps.index()
    return sorted({idx[m]["name"] for m in seen if m != src and idx[m]["name"]})


# ---- a picture of the graph -----------------------------------------------------------------
LAYOUT_FILE = wzmaps.WZ_DIR / "graph_layout.json"


def worldmap_spots(data_dir=wzmaps.DEFAULT_DATA):
    """{map id: (x, y, world map name)} from the game's world maps (Map/WorldMap): where each
    map's marker sits on the in-game world map. Several maps can share one marker (a town and
    its shops)."""
    import glob
    import wzread
    out = {}
    files = glob.glob(str(data_dir / "Map" / "WorldMap" / "WorldMap_0*.wz"))
    for f in files:
        wz = wzread.WzFile(f)
        for img in wz.names():
            if not img.startswith("WorldMap"):
                continue
            ml = wz.image(img).get("MapList") or {}
            for spot in ml.values():
                if not isinstance(spot, dict) or not isinstance(spot.get("spot"), tuple):
                    continue
                for mid in (spot.get("mapNo") or {}).values():
                    out.setdefault(f"{int(mid):09d}", (spot["spot"][0], spot["spot"][1], img[:-4]))
    return out


def layout(rebuild=False):
    """{map id: [x, y]} for drawing the portal graph. Maps on the in-game world map sit at their
    marker (the world maps side by side); maps sharing a marker fan out around it; the rest go
    next to the maps their portals join, then everything is nudged apart. Cached in
    layouts/wz/graph_layout.json (delete it, or rebuild=True, after a re-export)."""
    import math
    import numpy as np
    if LAYOUT_FILE.exists() and not rebuild:
        return json.loads(LAYOUT_FILE.read_text())
    g = graph()
    nodes = [m for m in g if g[m] or any(m == to for v in g.values() for _, to in v)]
    try:
        spots = worldmap_spots()
    except Exception:
        spots = {}
    worlds = sorted({w for _, _, w in spots.values()})
    shift = {w: (i * 700, 0) for i, w in enumerate(worlds)}
    pos, anchored = {}, set()
    by_spot = {}
    for m in nodes:
        if m in spots:
            x, y, w = spots[m]
            by_spot.setdefault((x + shift[w][0], y + shift[w][1]), []).append(m)
    for (x, y), ms in by_spot.items():
        for i, m in enumerate(sorted(ms)):
            r = 0 if len(ms) == 1 else 10 + 2 * len(ms)
            a = 2 * math.pi * i / max(1, len(ms))
            pos[m] = [x + r * math.cos(a), y + r * math.sin(a)]
            anchored.add(m)
    nb = {m: set() for m in nodes}
    for m, out in g.items():
        for _, to in out:
            if m in nb and to in nb:
                nb[m].add(to)
                nb[to].add(m)
    rng = np.random.default_rng(1)
    for _ in range(40):                     # place maps next to placed neighbours, outward
        new = {}
        for m in nodes:
            if m in pos:
                continue
            placed = [pos[k] for k in nb[m] if k in pos]
            if placed:
                cx = sum(p[0] for p in placed) / len(placed)
                cy = sum(p[1] for p in placed) / len(placed)
                new[m] = [cx + rng.uniform(-30, 30), cy + rng.uniform(-30, 30)]
        if not new:
            break
        pos.update(new)
    left = [m for m in nodes if m not in pos]        # not connected to anything placed
    x0 = max((p[0] for p in pos.values()), default=0) + 150
    for i, m in enumerate(sorted(left)):
        pos[m] = [x0 + (i % 12) * 40, -300 + (i // 12) * 40]
    # nudge apart: repulsion between close nodes, springs along portals; markers stay put
    ids = list(pos)
    P = np.array([pos[m] for m in ids], float)
    fixed = np.array([m in anchored for m in ids])
    k = {m: i for i, m in enumerate(ids)}
    E = np.array([(k[a], k[b]) for a in ids for b in nb[a] if a < b] or [(0, 0)])
    for _ in range(300):
        D = P[:, None, :] - P[None, :, :]
        d2 = (D ** 2).sum(-1) + 1e-3
        F = (D / d2[..., None] * (d2 < 40 ** 2)[..., None]).sum(1) * 120
        S = P[E[:, 1]] - P[E[:, 0]]
        L = np.linalg.norm(S, axis=1, keepdims=True) + 1e-6
        pull = S * ((L - 45) / L) * 0.05
        np.add.at(F, E[:, 0], pull)
        np.add.at(F, E[:, 1], -pull)
        F[fixed] = 0
        P += np.clip(F, -5, 5)
    out = {m: [round(float(x), 1), round(float(y), 1)] for m, (x, y) in zip(ids, P)}
    LAYOUT_FILE.write_text(json.dumps(out))
    return out


def edges():
    """[(from id, to id)] one per connected pair (for drawing)."""
    seen = set()
    for m, out in graph().items():
        for _, to in out:
            seen.add(tuple(sorted((m, to))))
    return sorted(seen)


def hops_from(src):
    """{map id: portals needed} from src (breadth-first)."""
    g = graph()
    dist, q = {src: 0}, deque([src])
    while q:
        m = q.popleft()
        for _, to in g.get(m, []):
            if to not in dist:
                dist[to] = dist[m] + 1
                q.append(to)
    return dist


def current_map():
    """The map id the character is on now (reads the screen only), or None."""
    import types
    import capture
    from nav import Navigator
    v = capture.Vision()
    v.no_tracker = True                    # (a one-off look: no screen tracker thread)
    v.player()
    if v.minimap is None:
        raise RuntimeError("can't see the minimap - is a window (this panel?) covering the game?")
    n = Navigator(types.SimpleNamespace(vision=v))
    return f"{n.wz['id']:09d}" if n.wz else None


# ---- doing it -------------------------------------------------------------------------------
def _wait_new_map(c, old_size, timeout=12.0):
    """After pressing Up on a portal: True once the minimap went away (loading) or changed, and
    is back and steady."""
    v = c.vision
    end = time.time() + timeout
    changed = False
    while time.time() < end:
        c.check_stop() if hasattr(c, "check_stop") else None
        v.player()
        mm = v.minimap
        size = None if mm is None else (mm[2] - mm[0], mm[3] - mm[1])
        if size is None or size != old_size:
            changed = True
        if changed and size is not None:
            time.sleep(1.0)                      # let it finish fading in
            v.player()
            return v.minimap is not None
        time.sleep(0.1)
    return False


def rope_through(m, portal, min_air=60):
    """The rope/ladder passing through a touch portal that hangs at least min_air px above the
    floor under it, or None."""
    if portal["type"] not in TOUCH_PORTALS:
        return None
    floor = wzmaps.surface_below(m, portal["x"], portal["y"] - 10)
    if floor is not None and floor - portal["y"] < min_air:
        return None
    near = [r for r in m["ropes"] if abs(r["x"] - portal["x"]) <= 40 and r["top"] - 20 <= portal["y"] <= r["bottom"] + 20]
    return min(near, key=lambda r: abs(r["x"] - portal["x"])) if near else None


PORTAL_OFFSETS = Path(__file__).resolve().parents[1] / "layouts" / "portal_offsets.json"


def _portal_offsets():
    import json
    try:
        return json.loads(PORTAL_OFFSETS.read_text())
    except (OSError, ValueError):
        return {}


def _save_portal_offset(key, off):
    import json
    d = _portal_offsets()
    d[key] = round(off, 2)
    try:
        PORTAL_OFFSETS.write_text(json.dumps(d, indent=1, sort_keys=True))
    except OSError:
        pass


def enter_portal(c, n, x, log=print, touch=False):
    """Stand on the portal at minimap x and press Up (a touch portal takes you as soon as you
    walk into it; Up is pressed there too in case it doesn't). True if the map changed.
    Where the minimap is small (16 screen px a minimap px) the portal can sit ~3 px from where
    the game data puts it: it sweeps out to 3.5 px either side, and remembers what worked."""
    mm = c.vision.minimap
    size = (mm[2] - mm[0], mm[3] - mm[1])
    key = f"{n.wz['id']:09d}@{x:.1f}" if getattr(n, "wz", None) else None
    offs = [0, 0.5, -0.5, 1.0, -1.0, 1.75, -1.75, 2.5, -2.5, 3.25, -3.25]
    learned = _portal_offsets().get(key) if key else None
    if learned is not None:
        offs = [learned] + [o for o in offs if abs(o - learned) > 0.2]
    for off in offs:
        c.move_to(x + off, tol=0.3, timeout=15)
        c.nudge_to(x + off, tol=0.3)
        time.sleep(0.15)
        if touch and _wait_new_map(c, size, timeout=1.5):
            return True
        c.down("up")
        time.sleep(0.35)
        c.up("up")
        if _wait_new_map(c, size, timeout=4.0 if off == 0 else 3.0):
            if key and off != learned and abs(off) >= 0.5:
                _save_portal_offset(key, off)
                log(f"  (the portal is {off:+.2f} px off its game-data spot - remembered)")
            return True
        here_now = n.pos()
        if getattr(c, "slide_s", None) is not None:
            log(f"  (learned: slides {c.slide_s:.3f} s after letting go, a tap moves {c.tap_px or 0:.2f} px)")
        log(f"  Up at x={x + off:.1f} (standing at {here_now[0] if here_now else '?':.1f}) didn't take the portal - nudging"
            if here_now else f"  Up at x={x + off:.1f} didn't take the portal - nudging")
    return False


class Fighter:
    """Clears monsters out of the way while travelling, with the hunter's detector. Monsters on
    our floor that touch us or stand within REACH px get hit; it never chases further, and
    spends at most BUDGET seconds a call. Travelling through monster maps without fighting got
    the bot knocked off narrow ledges again and again (The Forest South of Ellinia)."""
    REACH = 160          # screen px: monsters this close on our floor are dealt with
    BUDGET = 6.0         # s per call

    def __init__(self, log=print):
        import json
        from hunt import pick_weights
        from detect import YoloDetector
        root = Path(__file__).resolve().parents[1]
        try:
            model = json.loads((root / "settings.json").read_text()).get("model", "auto")
        except (OSError, ValueError):
            model = "auto"
        weights = pick_weights(root / "runs/detect/runs", None if model == "auto" else model)
        from hunt import ATTACK_RANGE
        try:
            st = json.loads((root / "settings.json").read_text())
        except (OSError, ValueError):
            st = {}
        rng = st.get("attack_range")
        self.attack_range = ATTACK_RANGE
        if str(rng).strip().lower() in ("auto", "", "none"):
            import weapon_reach              # the weapon's reach from the game data (centre distance)
            r = weapon_reach.reach(weapon_reach.weapon_for(st.get("weapon"), st.get("profile")))
            if r:
                self.attack_range = r["far"] + 18
        else:
            try:
                self.attack_range = float(rng)
            except (TypeError, ValueError):
                pass
        self.d = YoloDetector(weights=str(weights)) if weights else None
        self.log = log
        self.kills = 0
        self._char = False
        self.clean_at = 0.0       # last time a look found nothing near

    def ahead(self, c, direction):
        """One look while walking (the key stays held): a monster on our floor within REACH
        in the direction we're going, or within swinging range either side -> True (stop and
        clear). Nothing -> False, and clear() can skip its own look for a moment."""
        if self.d is None:
            return False
        from hunt import SAME_LEVEL, looks_like_loot
        frame = c.vision.frame()
        if not self._char:
            self.d.use_character(frame, log=lambda *a: None)
            self._char = True
        p = self.d.player(frame)
        if p is None:
            return False
        sign = 1 if direction == "right" else -1
        for m in self.d.monsters(frame):
            if looks_like_loot(m) or abs(m.y - (p[1] - 12)) >= SAME_LEVEL:
                continue
            dx = (m.x - p[0]) * sign
            if -self.attack_range - 10 <= dx <= self.REACH:
                return True
        self.clean_at = time.time()
        return False

    def clear(self, c):
        """Hit monsters in the way until none are left nearby (or the budget runs out).
        Returns the number of swings."""
        if self.d is None:
            return 0
        if time.time() - self.clean_at < 0.6:
            return 0                     # just looked while walking: nothing near
        from capture import mp_fraction
        from hunt import SAME_LEVEL, looks_like_loot
        end = time.time() + self.BUDGET
        swings = 0
        try:
            while time.time() < end:
                frame = c.vision.frame()
                if not self._char:
                    self.d.use_character(frame, log=lambda *a: None)
                    self._char = True
                p = self.d.player(frame)
                if p is None:
                    return swings
                c.mp = mp_fraction(frame)
                near = [m for m in self.d.monsters(frame) if not looks_like_loot(m)
                        and abs(m.x - p[0]) <= self.REACH and abs(m.y - (p[1] - 12)) < SAME_LEVEL]
                if not near:
                    return swings
                m = min(near, key=lambda m: abs(m.x - p[0]))
                d = "right" if m.x > p[0] else "left"
                if abs(m.x - p[0]) > self.attack_range + 10:
                    c.tap(d, hold=0.12, after=0.02)          # step toward it
                    continue
                if swings == 0:
                    self.log(f"  clearing a {m.name.replace('_', ' ')} out of the way")
                c.face(d)
                c.attack(times=1)
                swings += 1
        finally:
            c.release_all()
        return swings


FOCUS_WAIT = 120     # s to wait for MapleStory to be the active window again
STUCK_AFTER = 15     # s without moving before the travel watchdog steps in
REFOCUS_AFTER = 8    # s: then bring it to the front ourselves (0 = never; set by unattended runs)


def _wait_focus(c, stop_event, log):
    """Keys are released when the game loses focus; wait for it to come back."""
    from capture import is_foreground
    log(f"  paused - waiting up to {FOCUS_WAIT // 60} min for MapleStory to be the active window")
    end = time.time() + FOCUS_WAIT
    next_try = time.time() + REFOCUS_AFTER
    while time.time() < end:
        if stop_event is not None and stop_event.is_set():
            return False
        if is_foreground(c.vision.hwnd):
            time.sleep(0.5)
            log("  MapleStory is active again - carrying on")
            return True
        if REFOCUS_AFTER and time.time() >= next_try:
            # unattended trips: bring the game back to the front ourselves
            from capture import focus
            focus(c.vision.hwnd)
            next_try = time.time() + REFOCUS_AFTER
        time.sleep(0.25)
    return False


_fighter = None


def travel(dest, c=None, log=print, max_hops=30, stop_event=None, on_map=None, fight=True):
    """Walk to map `dest` (id or name) through portals. Returns True when there. If the game
    loses focus on the way, waits for it (like the hunter) and re-plans from wherever it is.
    fight: clear monsters in the way (loads the monster detector once)."""
    global _fighter
    from controller import Controller, NotFocused
    c = c or Controller(stop_event=stop_event)
    fighter = None
    if fight:
        if _fighter is None:
            try:
                _fighter = Fighter(log)
            except Exception as ex:
                log(f"[travel] no monster detector ({ex}) - travelling without fighting")
                _fighter = False
        fighter = _fighter or None
        if fighter:
            fighter.log = log
    for _ in range(10):
        try:
            return _travel(dest, c=c, log=log, max_hops=max_hops, stop_event=stop_event, on_map=on_map,
                           fighter=fighter)
        except NotFocused as e:
            log(f"[travel] {e}")
            if c is None or not _wait_focus(c, stop_event, log):
                return False
    return False


def _travel(dest, c=None, log=print, max_hops=30, stop_event=None, on_map=None, fighter=None):
    from controller import Controller
    from explore import Explorer
    from nav import Navigator
    import mapgraph
    dst = resolve(dest)
    if dst is None:
        log(f"[travel] don't know a map called {dest!r}")
        return False
    c = c or Controller(stop_event=stop_event)
    idx = wzmaps.index()
    for hop in range(max_hops):
        if stop_event is not None and stop_event.is_set():
            return False
        # find the minimap afresh on each map: the box from the last one is kept while a dot
        # shows inside it - after dying on A Split Road (239x68) Southperry's bigger minimap
        # had one there, so it read as an unknown 239x68 map and the trip back never started
        if hasattr(c, "vision"):
            c.vision.minimap = None
        n = Navigator(c)
        # the title and minimap may still be fading in (after a portal, or reviving in town:
        # Southperry's minimap read as 239x68 for a moment and the trip back gave up at once).
        # Look again a few times over ~5 s
        for wait in (1.0, 1.5, 2.5):
            if n.wz:
                break
            time.sleep(wait)
            n = Navigator(c)
        if not n.wz:
            log("[travel] can't tell which map this is from the game data - stopping")
            return False
        here = f"{n.wz['id']:09d}"
        wzmaps.EXPECT = here                     # (the hunter's later reads of this map too)
        if on_map:
            on_map(here)
        if here == dst:
            log(f"[travel] arrived: {idx[dst]['name']}")
            return True
        steps = plan(here, dst)
        if not steps:
            log(f"[travel] no portal route from {idx[here]['name']} to {idx[dst]['name']}")
            return False
        if hop == 0:
            log(f"[travel] route ({len(steps)} portals):\n  " + "\n  ".join(describe(steps)))
        _, portal, nxt = steps[0]
        wzmaps.EXPECT = nxt                      # where this portal leads: decides a misread name
        m, tf = n.wz, n.wz_tf
        e = Explorer(c, n, climb_source=lambda f: [], verbose=True)
        e.log = log
        px = tf.x(portal["x"])
        # a touch portal hanging in the air with a rope through it (Henesys Hunting Ground I ->
        # II): it's reached by climbing that rope - go to the rope's foot instead
        via = rope_through(m, portal)
        if via is not None:
            # aim for the floor at the rope's TOP: the planner's own climb (lining up on screen,
            # jump-grabbing a rope that hangs high) takes it past the portal on the way
            px = tf.x(via["x"])
            floor = wzmaps.surface_above(m, via["x"], via["top"]) if via["uf"] else None
            if floor is None:
                floor = wzmaps.surface_below(m, via["x"], via["bottom"])
        else:
            floor = wzmaps.surface_below(m, portal["x"], portal["y"] - 10)
        level = tf.y(floor) - mapgraph.DOT_ABOVE_SURFACE if floor is not None else tf.y(portal["y"])
        target = min((p for p in e.graph.platforms if p.x0 - 0.5 <= px <= p.x1 + 0.5),
                     key=lambda p: abs(p.level_at(px) - level), default=None)
        if target is None:
            log(f"[travel] no floor under portal {portal['name']} - stopping")
            return False
        log(f"[travel] {idx[here]['name']}: to portal {portal['name']} at x={px:.1f} "
            f"(floor {target.id}) -> {idx[nxt]['name']}")
        mm = c.vision.minimap
        size0 = (mm[2] - mm[0], mm[3] - mm[1])

        def walk_tick(pos, direction, size0=size0):
            """Looked at while walking with the key held: stop for Stop, a map change (a
            touch portal on the way), or a monster ahead."""
            if stop_event is not None and stop_event.is_set():
                return True
            mm_now = c.vision.minimap
            if mm_now is None or (mm_now[2] - mm_now[0], mm_now[3] - mm_now[1]) != size0:
                return True
            return fighter is not None and fighter.ahead(c, direction)

        went = False
        end = time.time() + 600
        moved_at, last_pos = time.time(), None
        while time.time() < end:
            if stop_event is not None and stop_event.is_set():
                return False
            # watchdog: not moving at all for a while (a monster pinning us against something,
            # a wall a guessed move walks into): swing both ways, jump, and re-plan
            now_pos = n.pos()
            if now_pos and (last_pos is None or abs(now_pos[0] - last_pos[0]) + abs(now_pos[1] - last_pos[1]) >= 1.0):
                moved_at, last_pos = time.time(), now_pos
            elif time.time() - moved_at > STUCK_AFTER:
                log(f"  [watchdog] haven't moved for {STUCK_AFTER} s at {now_pos} - swinging, jumping, re-planning")
                c.release_all()
                if fighter is not None:
                    fighter.clear(c)
                for d in ("left", "right"):
                    c.tap(d, hold=0.05, after=0.05)
                    c.attack(times=2)
                c.jump()
                time.sleep(0.8)
                e.failed.clear()
                getattr(e.world, "skip_until", {}).clear()
                e.moves_to_target = 0
                e.rebuild()
                moved_at = time.time()
            if via is not None:
                c.vision.player()
                mm = c.vision.minimap
                if mm is None or (mm[2] - mm[0], mm[3] - mm[1]) != size0:
                    went = _wait_new_map(c, size0, timeout=6.0)   # touched the portal
                    if went:
                        break
            e.walk_tick = walk_tick
            e.observe()
            p, cur = e.here()
            if cur is not None and cur.id == target.id:
                if p is None or abs(p[0] - px) <= 2.5:
                    break
                # on the portal's floor but not at the portal yet (a floor can span the whole
                # map: The Forest South of Ellinia's bottom floor is 208 px, ~25 s of walking).
                # Walk there in legs, clearing monsters on the way.
                # One walk with the key held the whole way, looking for monsters as it goes:
                # 12 px legs with a stop to look after each was a visible walk-stop-walk.
                if fighter is not None:
                    fighter.clear(c)
                c.move_to(px, tol=1.0, timeout=8 + abs(px - p[0]) * 0.3, on_tick=walk_tick)
                continue
            if cur is None:
                if not e.n.get_off_climbable():
                    e.settle(timeout=1.0)
                continue
            e.target = target
            if fighter is not None:
                fighter.clear(c)                     # monsters in the way knock us off ledges
            if not e.go(cur, target):
                e.failed.pop(target.id, None)    # keep trying the portal's floor
                e.moves_to_target = 0
            e.draw()
        else:
            log("[travel] couldn't reach the portal's floor in 10 min - stopping")
            return False
        if went:
            continue                                  # through the portal on the way up
        if via is not None:
            mm = c.vision.minimap
            size = (mm[2] - mm[0], mm[3] - mm[1])
            ok = False
            for attempt in range(3):
                log(f"  climbing the rope at x={px:.1f} into portal {portal['name']}")
                n.climb_at(px, bounds=(target.x0, target.x1))
                if _wait_new_map(c, size, timeout=4.0):
                    ok = True
                    break
                n._climb_until_stop(key="down")        # back down, line up again
                e.settle()
            if ok:
                continue
            log(f"[travel] climbing into portal {portal['name']} didn't work - stopping")
            return False
        if not enter_portal(c, n, px, log, touch=portal["type"] in TOUCH_PORTALS):
            log(f"[travel] portal {portal['name']} didn't work - stopping")
            return False
    log("[travel] too many hops - stopping")
    return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--plan":
        import capture
        dst = resolve(" ".join(args[1:]))
        src = None
        try:                                     # where are we now? (reads the screen only)
            import types
            from nav import Navigator
            v = capture.Vision()
            v.no_tracker = True
            n = Navigator(types.SimpleNamespace(vision=v))
            src = f"{n.wz['id']:09d}" if n.wz else None
        except Exception as ex:
            print("can't read the current map:", ex)
        if not (src and dst):
            print("from", src, "to", dst, "- need both")
        else:
            steps = plan(src, dst)
            print("\n".join(describe(steps)) if steps else "no route")
    else:
        travel(" ".join(args))
