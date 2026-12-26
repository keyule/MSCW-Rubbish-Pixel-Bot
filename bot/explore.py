"""Map-wide exploration for the hunter, on top of the learned map (worldmap.py).

The hunter fights monsters on the platform it's on. When there are none, it calls step(),
which makes one move:

  1. where am I?            the platform under the minimap dot (learned map)
  2. pick the next platform  in order:
       - the nearest (by expected travel time) platform where monsters are visible
       - the nearest minimap platform never stood on: map it (or find out it isn't real)
       - an unclimbed rope reachable from here: climb it and record where it leads
       - a platform not visited for a while
       - now and then, hold Up under unreached areas to find hidden ropes/ladders
       - otherwise the least recently visited platform
  3. take the first move of the cheapest route (proven moves are preferred)
  4. wait until standing again, see where we landed, and record how the move went

A picture of what the bot believes is saved to logs/live_map.png every few seconds.
"""
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

import mapgraph
from mapgraph import find_platforms, measure_dot_offset, set_dot_offset
from nav import find_portals
from ropes import RopeDetector, to_minimap
import moves
import worldmap
from worldmap import WorldMap

ROPE_REACH = 7.5       # a rope bottom this far (minimap px) above a platform can be jump-grabbed
EXPLORE_EVERY = 90     # s: at least this often, go map a platform never stood on (higher first)
EXPLORE_MIN_HP = 0.8    # start an exploring trip only above this HP: the way up runs past the
                       # busy floors, and a trip begun at 60% ended in a rest before the climb
REST_NEAR_GOAL = 1.5   # rest-spot score per second of travel from the spot to the exploring goal
EXPLORE_STREAK = 45    # s: once exploring, keep picking unmapped platforms this long
EXPLORE_QUIET = 30     # s with no monsters seen anywhere: go exploring sooner
REVISIT_AFTER = 45     # seconds before a visited platform becomes a target again
MIN_TARGET_WIDTH = 6   # skip tiny slivers (often tree tops) as exploration targets
ROTATE_AFTER = 180     # s: a real floor not visited this long gets a visit (monsters spawn on all)
ROTATE_MIN_WIDTH = 20  # ... "real floor" = stood on and at least this wide (minimap px)
YIELD_PER_SPAWN = 2.5  # kills/min per spawn point: the starting guess for a floor's kill rate
YIELD_PRIOR_S = 90     # s of floor time that guess counts for (real kills take over after that)
YIELD_FORGET_S = 900   # s of floor time over which old kills fade (the floor's rate can change)
REFILL_TAU = 30        # s: a cleared floor's spawns refill like 1 - e^(-t/REFILL_TAU)
# experiment: a fixed loop of floors per map (layout key -> platform ids), {} = off
# top left > top right > middle > bottom right (by the rope) > middle > (back up to top left)
FIXED_ROUTE = {}
# FIXED_ROUTE = {"northerntopofconstructionsite": [30056, 30054, 40042, 40007, 40042]}
TARGET_COMMIT = 6      # s a new destination is kept before monsters elsewhere can change it (no ping-pong)
OTHER_HERE = 4         # s: another player's dot on a floor this recently = they're on it now
CLEAR_S = 4            # s: getting going on a floor (walk on, find the first one)
CLEAR_PER_MOB = 3      # s per monster to kill it and pick up
YIELD_LOW = 0.45       # floors under this share of the best one's kill rate: left out of laps
                       # (0.5 + the same filter on monsters-seen trips: 10.7 kills/min, run 24 - worse)
ROTATE_FORCE = 300     # s: ... and after this long it goes there even with monsters in view
REST_MAX_UNTRIED = 6   # rest spots: at most this many never-tried moves on the way there
                       # (each costs more; on a new map almost nothing is proven - 2 left the
                       # bot resting in the middle of the fight with "no safe platform known")
REST_TRIP_MAX = 15.0   # seconds of travel: rest spots further than this only as a last resort
SWEEP_LEG = 6.0        # minimap px walked per step when sweeping a platform
RUN_INTO_MOVE = 8.0    # minimap px before a running move where a walk hands over to it, moving
STAY_WAIT = 1.0        # s: stay mode leaves a floor this long after its last kill (or getting to an empty one)
STAY_LOST = 60.0       # s on the way to the next chosen floor: can't get there now, skip it this once
SWEEP_SEEN_MARGIN = 80  # screen px: the sweep ends once its far point is this far inside the view
FELL = 3.0            # s further from the target than at the last move: we fell off
MAX_MOVES = 8          # moves toward one target before giving up on it for now
LIVE_MAP = Path(__file__).resolve().parents[1] / "logs" / "live_map.png"


def minimap_icons(frame, minimap):
    """Centres of portal / NPC / player / other-player markers (masked out of platform detection)."""
    icons = list(find_portals(frame, minimap))
    x0, y0, x1, y1 = minimap
    m = frame[y0:y1, x0:x1].astype(int)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    for mask in ((r > 220) & (g > 200) & (b < 90), (r > 200) & (g < 60) & (b < 60)):
        n, _, st, c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        icons += [tuple(cc) for cc, s in zip(c[1:], st[1:]) if s[4] >= 4]
    return icons


class Explorer:
    def __init__(self, controller, navigator, verbose=True, climb_source=None):
        """climb_source(frame) -> [Rope]: e.g. the trained model's ropes+ladders; defaults to
        the slower template-based rope detector (ropes only)."""
        self.c, self.n, self.verbose = controller, navigator, verbose
        self.climb_source = climb_source
        self.started = time.time()
        frame = self.c.vision.frame()
        self.c.vision.player(frame)
        x0, y0, x1, y1 = self.c.vision.minimap
        icons = minimap_icons(frame, (x0, y0, x1, y1))
        wz_plats = self.wz_platforms()
        mm_plats = wz_plats or find_platforms(frame[y0:y1, x0:x1], icons)
        self.calibrate_offset(mm_plats)
        if wz_plats:
            self.sync_wz_ropes()
        else:
            self.add_minimap_ladders(frame[y0:y1, x0:x1], mm_plats, icons)
        self.world = WorldMap(self.n.layout.key, mm_plats, log=self.log, fixed=wz_plats or None)
        if wz_plats:
            import wzmaps
            dot = mapgraph.DOT_ABOVE_SURFACE           # walls as dot heights, like floors
            self.world.walls = [(x, a - dot, b - dot) for x, a, b in wzmaps.walls(self.n.wz, self.n.wz_tf)]
            self.world.no_drop = wzmaps.no_drop(self.n.wz, self.n.wz_tf)
            # hidden portals to elsewhere on this map (Up on "hide01" -> "tohide01"): moves too
            self.world.inner_portals = wzmaps.inner_portals(self.n.wz, self.n.wz_tf)
            if self.world.inner_portals:
                self.log(f"[map] {len(self.world.inner_portals)} portal(s) to elsewhere on this map: "
                         + ", ".join(n for n, _, _ in self.world.inner_portals))
        self.rebuild()
        self.target = None
        self.target_why = ""
        self.sweep_to = None
        self.failed = {}       # platform id / ("rope", x) / ("up", id) -> retry time
        self.moves_to_target = 0
        self.next_discover = 0
        self.ropes = RopeDetector()
        self.next_rope_scan = 0
        self.next_draw = 0
        self.last_minimap = frame[y0:y1, x0:x1].copy()

    def log(self, msg):
        if self.verbose:
            print(msg)

    # ---- the game's own map data (wzmaps.py) -------------------------------------------------
    def wz_platforms(self):
        """The map's real floors from the game data, as minimap platforms ([] without data)."""
        self.spawn_on = {}
        if not getattr(self.n, "wz", None):
            return []
        import wzmaps
        # the red dots: which floors monsters spawn on (hunt there; rest where none spawn)
        self.spawn_on = wzmaps.spawn_floors(self.n.wz)
        from mapgraph import Platform
        out = []
        for fid, x0, x1, prof in wzmaps.platforms(self.n.wz, self.n.wz_tf):
            if x1 - x0 < 1.5:
                continue
            y = sum(b for _, b in prof) / len(prof)
            flat = max(b for _, b in prof) - min(b for _, b in prof) < 0.3
            out.append(Platform(fid, x0, x1, y, profile=() if flat else tuple(prof)))
        self.log(f"game map data: {len(out)} floors, {len(self.n.wz['ropes'])} ropes/ladders, "
                 f"{len(self.n.wz['portals'])} portals, {len(self.n.wz['spawns'])} monster spawns "
                 f"on {len(self.spawn_on)} floors ({len(out) - len(self.spawn_on)} spawn-free)")
        return out

    def sync_wz_ropes(self):
        """Put the game data's ropes/ladders into the layout: exact x, top and foot; ropes that
        end in mid-air at the top (uf=0 - you'd have to jump off) aren't planned with; ropes the
        bot guessed that aren't in the game data are switched off."""
        import wzmaps
        m, tf, lay = self.n.wz, self.n.wz_tf, self.n.layout
        dot = mapgraph.DOT_ABOVE_SURFACE
        matched, report = set(), []
        for r in m["ropes"]:
            x = round(tf.x(r["x"]), 1)
            foot = wzmaps.surface_below(m, r["x"], r["bottom"])
            if foot is None:
                continue
            bottom = tf.y(foot) - dot
            reach = max(0.0, bottom - (tf.y(r["bottom"]) - dot))
            exit_y = wzmaps.surface_above(m, r["x"], r["top"]) if r["uf"] else None
            top = (tf.y(exit_y) if exit_y is not None else tf.y(r["top"])) - dot
            c = next((c for c in lay.climbables if id(c) not in matched
                      and abs(c["x"] - x) <= 3 and abs(c["bottom"] - bottom) <= 4), None)
            if c is None:
                c = {"seen": False}
                lay.climbables.append(c)
                report.append(f"new {x:.0f}")
            elif c.get("dead") and r["uf"]:
                report.append(f"revived {x:.0f}")
            matched.add(id(c))
            c.update({"x": x, "bottom": round(bottom, 1), "top": round(top, 1), "reach": round(reach, 1),
                      "top_known": True, "verified": True, "wz": True, "ladder": r["ladder"],
                      "top_exit": r["uf"],
                      # the rope itself, as dot heights while hanging on it (bottom/top above are
                      # the floor it's grabbed from and the floor it leads to)
                      "rope_top": round(tf.y(r["top"]) - dot, 1), "rope_bottom": round(tf.y(r["bottom"]) - dot, 1)})
            c.pop("doubted", None)
            if r["uf"]:
                c["dead"] = False
                c["tries"] = 0
            else:
                c["dead"] = True
                c["note"] = "game data: ends in mid-air at the top"
        for c in lay.climbables:
            if id(c) not in matched and not c.get("dead"):
                c["dead"] = True
                c["note"] = "not in the game data"
                report.append(f"off {c['x']:.0f}")
        lay.save()
        self.log(f"[ropes] from the game data: {sum(1 for c in lay.climbables if c.get('wz') and not c['dead'])} "
                 f"usable" + (f" ({', '.join(report)})" if report else ""))

    def calibrate_offset(self, mm_plats):
        """Per-map gap between the player dot and the ground under it (saved in the layout)."""
        lay = self.n.layout
        # with game-data floors the gap is always ~5.5-7.5; a reading outside that was taken
        # mid-jump or on the wrong floor (The Tree That Grew I once saved 9.67 and then
        # "wasn't on any platform" while walking the ground)
        ok = (lambda g: 4.5 <= g <= 8.5) if self.n.wz else (lambda g: True)
        if lay.dot_offset and ok(lay.dot_offset):
            set_dot_offset(lay.dot_offset)
            return
        if lay.dot_offset:
            self.log(f"map dot offset {lay.dot_offset:.2f} saved for this map can't be right - measuring again")
            lay.dot_offset = None
            set_dot_offset(6.5)
        p = self.n.pos()
        if p is None or self.n.on_climbable(p):
            return
        gap = measure_dot_offset(mm_plats, p[0], p[1])
        if gap is not None and not ok(gap):
            self.log(f"map dot offset reading {gap:.2f} looks wrong (mid-jump?) - using 6.5 for now")
            gap = None
        if gap is not None:
            lay.dot_offset = round(gap, 2)
            lay.save()
            set_dot_offset(gap)
            self.log(f"map dot offset: {gap:.2f} minimap px above the ground")

    # ---- map state -----------------------------------------------------------------------
    def rebuild(self):
        if not hasattr(self, "phys"):
            self.phys = moves.load()            # measured jumps (moves.py), if calibrated
            if not (self.phys or {}).get("variants"):
                import game_physics             # not measured yet: the game's own numbers
                self.phys = {"variants": game_physics.variants(), "from_game_data": True}
                self.log("jumps not measured yet - planning with the game's physics "
                         "(hop and running jump)")
        self.graph = self.world.graph(self.n.layout.climbables, self.phys, self.n.scale)
        t = getattr(self, "target", None)
        if t is not None:                         # same platform, in the new graph
            self.target = self.graph.by_id.get(t.id)

    def confirm_here(self):
        """Standing still somewhere (resting, parked, just arrived): feed the map a quick burst
        of dot positions - a platform counts as stood on only after 4+ steady readings within
        0.5 s, and resting/parking read the dot just once a second (resting 77 s on a platform
        left it "never stood on")."""
        for _ in range(8):
            self.observe()
            time.sleep(0.08)

    def observe(self, pos=None):
        """Feed a dot position to the learned map (call every tick)."""
        self.apply_hints()
        pos = pos or self.n.pos()
        if pos is None:
            return None
        before = (len(self.world.plats), sum(1 for d in self.world.plats.values() if d["confirmed"]))
        d = self.world.observe(pos, on_rope=bool(self.n.on_climbable(pos)))
        after = (len(self.world.plats), sum(1 for d in self.world.plats.values() if d["confirmed"]))
        if d is not None:
            self.world._visits[d["id"]] = time.time()
            p = self.graph.by_id.get(d["id"])
            if before != after or p is None or not (p.x0 - 0.5 <= pos[0] <= p.x1 + 0.5):
                self.rebuild()
            else:
                p.last_visit = time.time()
        self.world.save()
        return d

    def apply_hints(self):
        """Corrections from the Learned map page (maphints.py), saved in layouts/<map>_hints.json:
        platforms marked fake / safe / avoid, moves marked works / broken or taught, ropes
        marked dead / ok. Checked every couple of seconds; applied when the file changes."""
        now = time.time()
        if now < getattr(self, "_next_hint_check", 0):
            return
        self._next_hint_check = now + 2.0
        path = Path(__file__).resolve().parents[1] / "layouts" / f"{self.n.layout.key}_hints.json"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return
        if mtime == getattr(self, "_hints_mtime", None):
            return
        self._hints_mtime = mtime
        try:
            h = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        n = 0
        for pid, mark in h.get("platforms", {}).items():
            d = self.world.plats.get(int(pid))
            if d is None:
                continue
            if mark == "fake":
                d["dead"], d["hint"] = True, "fake"
            else:
                if d.get("hint") == "fake":
                    d["dead"], d["tries"] = False, 0
                d["hint"] = mark
            n += 1
        for m in h.get("moves", []):
            key = (int(m["a"]), int(m["b"]), m["kind"])
            e = self.world.edges.setdefault(key, {"x": float(m["x"]), "ok": 0, "fail": 0})
            if m["verdict"] == "works":
                # one success: enough to try it, but a real failure outweighs it straight away
                e.update(x=float(m["x"]), ok=max(e["ok"], 1), fail=0)
            else:
                e.update(ok=0, fail=max(e["fail"], 5), banned=True)
            n += 1
        for r in h.get("ropes", []):
            for c in self.n.layout.climbables:
                if abs(c["x"] - float(r["x"])) <= 1.5:
                    c["dead"] = r["verdict"] == "dead"
                    if r["verdict"] == "ok":
                        c["tries"] = 0
                    n += 1
        self.world.dirty = True
        self.world.save(force=True)
        self.n.layout.save()
        self.rebuild()
        self.log(f"[hints] applied {n} correction(s) from the map UI")

    def settle(self, timeout=2.5):
        """After a move: wait until the character stands still, feeding the map as we go."""
        end = time.time() + timeout
        last, since = None, None
        while time.time() < end:
            p = self.n.pos()
            self.observe(p)
            now = time.time()
            if p and last and abs(p[1] - last[1]) <= 0.3 and abs(p[0] - last[0]) <= 0.3:
                # height is the minimap dot's even with an exact x, and at the top of a jump
                # the dot holds still ~0.15 s: 0.12 s of stillness ended this mid-air (the next
                # move then started from the floor below). Sideways an exact x shows a stop
                # at once, so only height needs the longer wait.
                if since is None:
                    since = now
                # (with height from the screen a landing shows at once)
                if now - since >= (0.08 if self.c.vision.y_exact() and self.c.vision.y_still() else 0.22):
                    break
            else:
                since = None
                last = p
            time.sleep(0.04 if self.c.vision.exact() else 0.08)

    def here(self):
        p = self.n.pos()
        if not p:
            return None, None
        cur = self.graph.at(*p)
        v = self.c.vision
        if cur is None and v.y_ref is not None and v.y_still(span=0.2):
            # standing still on no floor at all: the screen height's anchor is wrong (tied
            # while hanging on a rope after a missed grab, say) - go back to the dot
            tr = v.tracker
            dot = tr.latest[2] if tr is not None and tr.latest else None
            alt = self.graph.at(p[0], dot) if dot is not None else None
            if alt is not None:
                v.y_ref = None
                v.y_why["dropped: on no floor"] = v.y_why.get("dropped: on no floor", 0) + 1
                p, cur = (p[0], dot), alt
        view = getattr(v, "view", None)
        scrolls = view is not None and getattr(view, "scrolls", False)
        if v.y_still(span=0.25):
            seen = self._floor_from_screen(p, cur)
            if seen is not None:
                p, cur = seen
                if scrolls:
                    view.screen_locked = True
            elif scrolls:
                if cur is not None:
                    view.screen_locked = True
                elif self.n.on_climbable(p) is None:
                    view.screen_locked = False     # standing on nothing: the reading is wrong
        self._anchor_height(p, cur)
        return p, cur

    SCREEN_FLOOR_EVERY = 3.0      # s between checks of the floor against the screen when sure

    def _floor_from_screen(self, p, cur):
        """Standing still: ask the screen which floor this is (screenfloor.py) when the reading
        isn't confirmed, is on no floor, or every few s. If it clearly disagrees, correct the
        height (the minimap window's offset and the screen height's anchor) and return the new
        (p, cur); else None."""
        v = self.c.vision
        tr = getattr(v, "tracker", None)
        if tr is None or tr.last_tag is None or tr.raw is None or time.time() - tr.raw[0] > 0.15:
            return None
        view = getattr(v, "view", None)
        unsure = cur is None or (view is not None and getattr(view, "scrolls", False)
                                 and not view.screen_locked) or not v.y_exact()
        now = time.time()
        if now - getattr(self, "_sf_at", 0.0) < (0.5 if unsure else self.SCREEN_FLOOR_EVERY):
            return None
        self._sf_at = now
        ff = getattr(self, "_sf", None)
        key = (self.n.scale, tuple((q.id, q.x0, q.x1) for q in self.graph.platforms))
        if ff is None or ff[0] != key:                   # (per map, not per graph rebuild)
            import screenfloor
            ff = self._sf = (key, screenfloor.FloorFinder(self.graph.platforms, self.n.scale))
        # Where the minimap doesn't scroll up and down its dot's height is sound to a px or
        # two: then the screen only picks between floors that close (stair steps). In Kerning
        # City the buildings' window rows fooled it into "correcting" 60 px up, then back.
        near_y = None
        if view is None or not getattr(view, "scrolls", False) or not getattr(view, "scroll_y", False):
            near_y = tr.latest[2] if tr.latest else p[1]
        F = ff[1].verdict(v.frame(), tr.last_tag, p[0], v.minimap, near_y=near_y)
        if F is None:
            return None
        lv = F.level_at(min(max(p[0], F.x0), F.x1))
        if cur is not None and cur.id == F.id and abs(p[1] - lv) <= 0.6:
            return None                                  # agrees
        dot = tr.latest[2] if tr.latest else None
        if view is not None and getattr(view, "scrolls", False) and dot is not None:
            ox, oy = view.offset
            view.offset = (ox, oy + (lv - dot))
            sl = view._s_last
            if sl is not None:
                view._s_last = (sl[0], sl[1], oy + (lv - dot), sl[3])
        v.anchor_y(lv)
        self.log(f"  the screen shows we're on floor {F.id} (height {lv:.1f}), "
                 f"not {cur.id if cur else 'nothing'} (height read {p[1]:.1f}) - corrected")
        return (p[0], lv), F

    # how far apart (minimap px) floors at the same x must be for the dot alone to say which
    # one we're on: it wobbles a px, so 3+ (the stairs in Perion are 1-2 apart)
    ANCHOR_CLEAR = 3.0

    def _anchor_height(self, p, cur):
        """Standing on a floor: tie the screen's exact height to it (capture.Vision.anchor_y).
        With an anchor, re-tie it each time we stand on a floor, so it can't drift. Without
        one, only where the floor is unmistakable: no other floor within ANCHOR_CLEAR."""
        v = self.c.vision
        if cur is None or not v.y_still() or getattr(v, "tracker", None) is None:
            return
        tr = v.tracker
        if tr.hist and abs(tr.velocity() or 0.0) > 0.5:
            return                                        # walking: may be on a slope edge
        lvl = cur.level_at(min(max(p[0], cur.x0), cur.x1))
        if v.y_exact():
            if abs(p[1] - lvl) <= 0.6:
                v.anchor_y(lvl)
            return
        others = [q for q in self.graph.platforms if q is not cur
                  and q.x0 - 0.5 <= p[0] <= q.x1 + 0.5
                  and abs(q.level_at(p[0]) - lvl) < self.ANCHOR_CLEAR]
        if not others and abs(p[1] - lvl) <= 1.2:
            v.anchor_y(lvl)

    # ---- ropes ---------------------------------------------------------------------------
    def observe_ropes(self, frame, player_screen, player_mm, every=1.5):
        """Look for ropes on screen and add the useful ones to the map (rate-limited)."""
        if time.time() < self.next_rope_scan or player_screen is None or player_mm is None:
            return
        self.next_rope_scan = time.time() + every
        added = 0
        found = self.climb_source(frame) if self.climb_source else self.ropes.detect(frame)
        if self.climb_source:
            self.check_mapped_ropes(found, player_screen, player_mm, frame.shape[1], frame.shape[0])
        if getattr(self.n, "wz", None):
            return                                   # the game data already lists every rope
        for rope in found:
            mx, bottom, top = to_minimap(rope, player_screen, player_mm, self.n.scale)
            cut = rope.top <= 40                     # runs off the top of the screen
            below = [p for p in self.graph.platforms
                     if p.x0 - 8 <= mx <= p.x1 + 8 and 0 <= p.level_at(mx) - bottom <= ROPE_REACH]
            if not below:
                continue                             # can't be reached from anything we know
            base = min(below, key=lambda p: (p.level_at(mx) - bottom, abs(p.cx - mx)))
            before = len(self.n.layout.climbables)
            self.n.layout.add_climbable(mx, base.level_at(mx), top, reach=base.level_at(mx) - bottom,
                                        seen=True, top_known=not cut)
            if len(self.n.layout.climbables) != before:
                added += 1
                self.log(f"[ropes] saw a rope at x={mx:.1f} from platform {base.id} "
                         f"(level {base.level:.1f}), top {'off screen' if cut else f'at level {top:.1f}'}")
        if added:
            self.rebuild()

    def add_minimap_ladders(self, mm, mm_plats, icons):
        """Ladders/ropes drawn on the minimap become climbables to try (the trained model can't
        see ladders). New ones only; one that failed before stays dead."""
        from mapgraph import find_minimap_ladders
        dot = mapgraph.DOT_ABOVE_SURFACE
        n = 0
        for x, top, bot, reach in find_minimap_ladders(mm, mm_plats, icons):
            bottom, up = bot.y - dot, top.y - dot
            if any(abs(c["x"] - x) <= 3 and abs(c["bottom"] - bottom) <= 4 for c in self.n.layout.climbables):
                continue
            self.n.layout.add_climbable(x, bottom, up, reach=reach, seen=True, source="minimap")
            self.log(f"[ropes] the minimap shows a ladder/rope at x={x} from level {bottom:.1f} up to "
                     f"{up:.1f} (its foot {reach:.0f} px above the floor) - will try it")
            n += 1
        return n

    # A second opinion on every mapped rope/ladder: whenever one should be on screen, did the
    # trained model see it? Measured on 1234 saved SHG2 frames: ropes the bot has climbed are
    # detected in 71-92% of the frames they're in view, ropes that turned out to lead nowhere
    # in 0%, and all four never-climbed ones in 0% too. So a never-climbed rope the model keeps
    # not seeing is "doubted": left out of route planning and rope exploring, until the model
    # sees it after all. Ropes the bot has climbed are never doubted - moving beats looking.
    ROPE_MATCH = 1.5          # minimap px between a detection and a mapped rope
    DOUBT_AFTER = 15          # in-view checks (1.5 s apart) with no detection
    DOUBT_RATIO = 0.1         # ... and detected in at most this share of them

    def check_mapped_ropes(self, found, player_screen, player_mm, screen_w, screen_h):
        scale = self.n.scale
        seen_x = [to_minimap(r, player_screen, player_mm, scale)[0] for r in found]
        changed = []
        for c in self.n.layout.climbables:
            if c.get("dead") or c.get("source") == "minimap":   # (the model can't see ladders)
                continue
            sx = player_screen[0] + (c["x"] - player_mm[0]) * scale
            sb = player_screen[1] + (c["bottom"] - player_mm[1]) * scale
            st = player_screen[1] + (c["top"] - player_mm[1]) * scale
            # fully in view sideways, and 60+ px of it on screen above the bottom HUD
            if not (40 <= sx <= screen_w - 40) or min(sb, screen_h - 80) - max(st, 0) < 60:
                continue
            hit = any(abs(x - c["x"]) <= self.ROPE_MATCH for x in seen_x)
            key = "det_seen" if hit else "det_missed"
            c[key] = c.get(key, 0) + 1
            n = c.get("det_seen", 0) + c.get("det_missed", 0)
            doubted = n >= self.DOUBT_AFTER and c.get("det_seen", 0) <= self.DOUBT_RATIO * n
            if doubted != bool(c.get("doubted")):
                c["doubted"] = doubted
                changed.append(c)
        for c in changed:
            if c.get("verified"):
                why = "climbed before, so still used" if c["doubted"] else "seen again"
            else:
                why = "not planning with it" if c["doubted"] else "using it again"
            self.log(f"[ropes] rope at x={c['x']:.1f} (level {c['bottom']:.1f}): "
                     + (f"the model never sees it ({c.get('det_missed', 0)} checks) - {why}" if c["doubted"]
                        else f"the model sees it now ({c.get('det_seen', 0)}/{c.get('det_seen', 0) + c.get('det_missed', 0)}) - {why}"))
        self.rope_checks = getattr(self, "rope_checks", 0) + 1
        if changed:
            self.n.layout.save()
            self.rebuild()
        elif self.rope_checks % 40 == 0:
            self.n.layout.save()              # keep the tallies (about once a minute)

    def rope_frontier(self, cur, costs):
        """Reachable ropes never climbed: [(cost, rope, base platform)], cheapest first."""
        out = []
        for c in self.n.layout.climbables:
            if c.get("verified") or not mapgraph.usable_rope(c)                     or self.failed.get(("rope", c["x"]), 0) > time.time():
                continue
            base = self.graph.at(c["x"], c["bottom"])
            if base is not None and base.id in costs:
                out.append((costs[base.id], c, base))
        return sorted(out, key=lambda t: t[0])

    def explore_rope(self, cur, rope, base):
        """Go to the rope's platform, climb it, record where it actually leads."""
        if base is not cur:
            return self.go(cur, base)
        self.log(f"climbing the unclimbed rope at x={rope['x']:.1f} to see where it leads")
        before = self.n.pos()
        ok = self.climb(rope["x"], (cur.x0 - 1, cur.x1 + 1))
        after = self.n.pos()
        if ok and before and after and before[1] - after[1] >= 4:
            if self.hanging():
                rope["dead"] = True                  # decorative: nothing to stand on at the top
                self.n.layout.save()
                self.log(f"  rope at x={rope['x']:.1f} leads nowhere - climbing back down")
                self.n._climb_until_stop(key="down")
                self.settle()
                return False
            self.settle()
            p, top = self.here()
            self.verify_rope(rope, p)
            if top is not None:
                self.world.record(cur.id, top.id, "climb", rope["x"], True)
                self.rebuild()
            return True
        rope["tries"] = rope.get("tries", 0) + 1
        if rope.get("wz"):                           # it's real (game data): our climb failed
            self.failed[("rope", rope["x"])] = time.time() + 120 * rope["tries"]
        elif rope["tries"] >= 2:
            rope["dead"] = True
            self.log(f"  could not climb the rope at x={rope['x']:.1f} twice - giving up on it")
        else:
            self.failed[("rope", rope["x"])] = time.time() + 60
        self.n.layout.save()
        self.settle()
        return False

    def hanging(self):
        """True if still on a rope: tapping sideways doesn't move you while hanging."""
        p0 = self.n.pos()
        self.c.tap("left", hold=0.15, after=0.15)
        p1 = self.n.pos()
        if p0 and p1 and abs(p1[0] - p0[0]) >= 0.5:
            self.c.tap("right", hold=0.15, after=0.1)   # step back onto the spot
            return False
        return True

    def verify_rope(self, rope, top_pos):
        if top_pos is None:
            return
        rope["top"] = round(top_pos[1], 1)
        rope["top_known"] = True
        rope["verified"] = True
        self.n.layout.save()
        self.rebuild()
        self.log(f"  rope at x={rope['x']:.1f} leads up to level {top_pos[1]:.1f}")

    def discover(self, cur, costs):
        """Hold Up along a reachable platform under unreached ones, to find hidden ropes."""
        unreached = [p for p in self.graph.platforms
                     if p.id not in costs and p.x1 - p.x0 >= MIN_TARGET_WIDTH]
        best = None
        for base in self.graph.platforms:
            if base.id not in costs or self.failed.get(("up", base.id), 0) > time.time():
                continue
            above = [u for u in unreached if u.level < base.level - 3
                     and min(u.x1, base.x1) - max(u.x0, base.x0) >= 3]
            if above and (best is None or len(above) > best[1]):
                best = (base, len(above), above)
        if not best:
            return False
        base, _, above = best
        goal = min(above, key=lambda u: base.level - u.level)
        if base is not cur:
            self.target, self.target_why = base, f"look for a way up toward platform {goal.id}"
            return self.go(cur, base)
        self.log(f"holding Up along platform {base.id} to find a way up toward {goal.id}")
        before = len(self.n.layout.climbables)
        ok = self.n.go_up(toward_x=goal.cx, verbose=self.verbose, bounds=(cur.x0, cur.x1))
        self.settle()
        if len(self.n.layout.climbables) != before:
            self.rebuild()
            self.log("  new rope/ladder learned")
        if not ok:
            self.failed[("up", base.id)] = time.time() + 900    # a whole-floor walk: not often
        return ok

    UNSEEN_NEEDED = 6      # separate looks at a minimap guess with nothing detected there
    # Off for now: maple6 was trained only on platforms the bot had stood on, so it misses
    # real platforms nobody has visited yet - exactly the ones being judged here (replaying
    # 1045 SHG2 frames dropped the real staircase, platforms 3-11 and 41). Votes are still
    # counted and "would drop" is logged; turn on once a detector trained on image-based
    # labels passes that same replay.
    DROP_UNSEEN = False

    def check_minimap_guesses(self, boxes, player_screen, pos, screen):
        """Negative evidence: a minimap guess (never stood on) that's fully on screen while the
        detector sees no platform there gets a "missed" vote; one it does see gets a "seen"
        vote. Missed on UNSEEN_NEEDED separate looks and (almost) never seen -> not a real
        platform (the minimap draws decorations and background as grass too). Returns how
        many guesses were dropped."""
        from detect import UI_MASKS
        W, H = screen
        scale = self.n.scale
        px, feet = player_screen[0], player_screen[1]
        now = time.time()
        dropped = 0
        for d in list(self.world.live()):
            if d["confirmed"] or d.get("source") != "minimap" or d.get("hint") in ("safe", "avoid"):
                continue
            sx0 = px + (d["x0"] - pos[0]) * scale
            sx1 = px + (d["x1"] - pos[0]) * scale
            mid = (d["x0"] + d["x1"]) / 2
            sy = feet + (worldmap._lvl_at(d, mid) - pos[1]) * scale
            # judge only guesses wholly in view, clear of the screen edges and the UI panels
            if sx0 < 20 or sx1 > W - 20 or sx1 - sx0 < 40 or not (60 <= sy <= H - 60):
                continue
            if any(a - 10 <= x <= c + 10 and b - 20 <= sy <= e + 20
                   for a, b, c, e in UI_MASKS for x in (sx0, (sx0 + sx1) / 2, sx1)):
                continue
            looked = self.__dict__.setdefault("_looked", {})
            if now - looked.get(d["id"], 0) < 0.5:
                continue                         # one vote per look, not per frame
            looked[d["id"]] = now
            hit = any(min(x1, sx1) - max(x0, sx0) >= 0.5 * min(x1 - x0, sx1 - sx0)
                      and abs(surf - sy) <= 0.9 * scale + 8 for x0, x1, surf, _ in boxes)
            if hit:
                d["seen"] = d.get("seen", 0) + 1
                continue
            d["unseen"] = d.get("unseen", 0) + 1
            if d["unseen"] >= self.UNSEEN_NEEDED and d.get("seen", 0) * 4 < d["unseen"]:
                if not self.DROP_UNSEEN:
                    if d["unseen"] == self.UNSEEN_NEEDED:
                        self.log(f"[map] platform {d['id']} looks like a minimap false positive "
                                 f"(on screen {d['unseen']}x, never detected) - not dropping it yet")
                    continue
                d["dead"] = True
                d["dead_why"] = "never seen on screen"
                self.world.dirty = True
                dropped += 1
                self.log(f"[map] platform {d['id']} (x {d['x0']:.0f}-{d['x1']:.0f}, level {d['level']:.1f}) "
                         f"was on screen {d['unseen']}x with no platform there - a minimap false positive")
        return dropped

    def see_platforms(self, boxes, player_screen, pos, screen_w, screen_h=None, enabled=True):
        """Platform tops the detector sees on screen -> learned map. Only while standing on a
        known platform (then the dot and the feet are at the same height, so on-screen offsets
        convert cleanly to minimap ones). With a model that knows platforms (enabled), also
        votes on the minimap's guesses - including when it sees none at all."""
        if not enabled or player_screen is None or pos is None or self.graph.at(*pos) is None:
            return
        if screen_h and self.check_minimap_guesses(boxes, player_screen, pos, (screen_w, screen_h)):
            self.rebuild()
        if not boxes:
            return
        scale = self.n.scale
        px, feet = player_screen[0], player_screen[1]
        added = False
        for x0, x1, surf, score in boxes:
            if score < 0.5 or x1 - x0 < 40:
                continue
            clipped = x0 <= 4 or x1 >= screen_w - 4
            mx0 = pos[0] + (x0 - px) / scale
            mx1 = pos[0] + (x1 - px) / scale
            level = pos[1] + (surf - feet) / scale
            if self.world.saw_platform(mx0, mx1, level, clipped) is not None:
                added = True
        if added:
            self.rebuild()

    # ---- monsters and safe spots -------------------------------------------------------------
    # ---- kill rate per floor (kills per minute spent there, saved per map) --------------------
    def note_time(self, p):
        """Called every tick by the hunter with the floor we're on."""
        now = time.time()
        dt = min(1.0, now - getattr(self, "_yield_at", now))
        self._yield_at = now
        d = self.world.plats.get(p.id) if p is not None else None
        if d is None or dt <= 0:
            return
        f = np.exp(-dt / YIELD_FORGET_S)
        d["yield_t"] = d.get("yield_t", 0.0) * f + dt
        d["yield_k"] = d.get("yield_k", 0.0) * f
        self.world.dirty = True

    def note_kill(self, p):
        d = self.world.plats.get(p.id) if p is not None else None
        if d is not None:
            d["yield_k"] = d.get("yield_k", 0.0) + 1
            self.world.dirty = True

    def kill_rate(self, p):
        """Kills per minute while on floor p: measured, pulled toward a guess from its spawn
        count (game data) until there's enough time there to go on."""
        d = self.world.plats.get(p.id, {})
        sp = (getattr(self, "spawn_on", None) or {}).get(p.id, 0)
        guess = sp * YIELD_PER_SPAWN / 60
        k, t = d.get("yield_k", 0.0), d.get("yield_t", 0.0)
        return 60 * (k + guess * YIELD_PRIOR_S) / (t + YIELD_PRIOR_S)

    def taken(self, p):
        """Another player is on floor p right now (their minimap dot, last OTHER_HERE s)."""
        return time.time() - getattr(self, "others_on", {}).get(p.id, 0.0) < OTHER_HERE

    def waiting(self, p):
        """Monsters likely on floor p now. Respawns go to empty spawn points all over the map,
        so a floor we keep clearing stays empty: what's there grows with the time since we
        last left it (all its spawns if not visited this run)."""
        sp = (getattr(self, "spawn_on", None) or {}).get(p.id, 0)
        now = time.time()
        # another player on it clears it like we would: count their visits too
        other = getattr(self, "others_on", {}).get(p.id, 0.0)
        if now - other < OTHER_HERE:
            return 0.0                            # someone's on it right now
        last = max(p.last_visit or 0.0, other)
        if not last:
            return float(sp)
        away = now - last
        return sp * (1.0 - np.exp(-away / REFILL_TAU))

    def trip_value(self, p, cost):
        """Monsters per second of a trip to p: what's likely waiting there over the time to get
        there and clear it."""
        w = self.waiting(p)
        if p.id in getattr(self, "mob_last", {}) and time.time() - self.mob_last[p.id] < 3:
            w = max(w, 1.0)                       # seen there just now
        # floors pay differently per spawn point (hard to reach, monsters falling off, a
        # transit floor): weigh by its measured kill rate against what its spawns suggest
        sp = (getattr(self, "spawn_on", None) or {}).get(p.id, 0)
        eff = 1.0
        if sp:
            eff = min(1.5, max(0.25, self.kill_rate(p) / (sp * YIELD_PER_SPAWN)))
        return eff * w / (max(0.0, cost) + CLEAR_S + CLEAR_PER_MOB * w)

    def saw_monsters(self, plats):
        """Remember where monsters are (this run: last seen time; saved: how often seen)."""
        now = time.time()
        if not hasattr(self, "mob_last"):
            self.mob_last = {}
        for p in plats:
            if now - self.mob_last.get(p.id, 0) > 5:          # count sightings, not frames
                d = self.world.plats.get(p.id)
                if d is not None:
                    d["mob_seen"] = d.get("mob_seen", 0) + 1
                    self.world.dirty = True
            self.mob_last[p.id] = now

    def hurt_at(self, pos, amount=1):
        """The character lost HP here: remember the platform as dangerous (saved per map)."""
        p = self.graph.at(*pos) if pos else None
        if p is None:
            return
        d = self.world.plats.get(p.id)
        if d is not None:
            d["hurt"] = d.get("hurt", 0) + amount
            self.world.dirty = True

    def spawn_floor(self, p):
        """Monsters spawn on this floor (game data). Without spawn data every floor counts."""
        sp = getattr(self, "spawn_on", None)
        return not sp or p.id in sp

    def across_gap(self, p, q, kind):
        """A "walk" between floors that don't touch, on a map whose floors are known exactly, that
        never worked: a guess meant for maps read off the minimap (A Split Road: floor 14 "walks"
        34 px through the air to ledge 20146, so that quiet ledge looked busy)."""
        return (kind == "walk" and self.world.fixed and max(q.x0 - p.x1, p.x0 - q.x1) > 0.6
                and not (self.world.edges.get((p.id, q.id, kind)) or {}).get("ok"))

    def spawn_reach(self):
        """{floor id: spawns on it or on floors you can walk onto it from} - monsters wander
        along connected floors, so a spawn-free floor next to a busy one isn't quiet."""
        sp = getattr(self, "spawn_on", None) or {}
        out, by_id, joined = {}, {p.id: p for p in self.graph.platforms}, {}
        # a walk_off drops onto q, monsters can't climb back up - but floors a plain walk joins
        # count both ways, also up the small steps between them: an Orange Mushroom went up two of
        # ~60 screen px in a second (The Field West of Amherst, 12-24: a step between two mushroom
        # floors, "walk" only downhill, passed for a quiet ledge)
        for a in self.graph.platforms:
            for q, (kind, _) in self.graph.moves(a):
                if kind == "walk" and not self.across_gap(a, q, kind):
                    joined.setdefault(a.id, set()).add(q.id)
                    joined.setdefault(q.id, set()).add(a.id)
        for p in self.graph.platforms:
            if p.id in out:
                continue
            todo, seen = [p.id], {p.id}
            while todo:
                for i in joined.get(todo.pop(), ()):
                    if i not in seen and i in by_id:
                        seen.add(i)
                        todo.append(i)
            members = [by_id[i] for i in seen]
            n = sum(sp.get(m.id, 0) for m in members)
            for m in members:
                out[m.id] = n
        return out

    def spawns_crossed(self, cur, dst):
        """Monster spawns on the floors the planned route from cur to dst walks over."""
        sp, route = getattr(self, "spawn_on", None) or {}, self.graph.route(cur, dst) or []
        return sum(sp.get(q.id, 0) for q, _ in route[:-1])

    def unproven_moves(self, cur, dst):
        """How many moves on the planned route from cur to dst have never worked (None: no
        route). An untried climb up a known (verified) rope/ladder counts as proven: it's
        lined up on screen, and where it leads is known. So do a jump off a rope onto a ledge and a
        drop onto the floor right below."""
        route = self.graph.route(cur, dst)
        if route is None:
            return None
        a, n = cur, 0
        for q, (kind, x) in route:
            e = self.world.edges.get((a.id, q.id, kind))
            f = self.world.fresh_fails(e) if e else 0
            ok = e and e["ok"] and f <= e["ok"]
            known_rope = kind == "climb" and f < 2 and any(
                abs(c["x"] - x) <= 1.5 and c.get("verified") and not c.get("dead")
                for c in self.n.layout.climbables)
            off_rope = kind == "ropechain" and f < 2 and (a.id, q.id, "land") in self.graph.chains
            drop = kind == "drop" and f < 2 and self.graph.sure_drop(a, q)
            n += 0 if ok or known_rope or off_rope or drop else 1
            a = q
        return n

    def safe_platform(self, cur, avoid=()):
        """Where to rest: a platform we've stood on (so it's real and reachable), wide enough,
        not a rope, with no monsters seen there lately. Monster-prone platforms (saved counts)
        and long trips cost more. Returns (platform, why) or (None, None)."""
        now = time.time()
        pos = self.n.pos()
        costs = self.graph.costs_from(cur, at=pos[0] if pos and cur.contains(*pos, tol=3) else None)
        last = getattr(self, "mob_last", {})
        bottom = max(p.level for p in self.graph.platforms)
        # which platforms monsters can walk onto from a neighbour: they turn around at edges
        # (never drop down) and can't climb or jump, so only same-height walking counts
        walk_in = {}
        for a in self.graph.platforms:
            for q, (kind, _) in self.graph.moves(a):
                if kind == "walk":
                    walk_in.setdefault(q.id, set()).add(a.id)
        # exploring somewhere: rest near the way there, not across the map - the walk back
        # through the busy floors used up the rested HP before the climb even started
        goal = getattr(self, "explore_goal", None)
        goal = self.graph.by_id.get(goal.id) if goal is not None else None
        if goal is not None and goal.confirmed:
            goal = self.explore_goal = None
        best = None
        spawn_known = bool(getattr(self, "spawn_on", None))
        spawn_near = self.spawn_reach() if spawn_known else {}
        for p in self.graph.platforms:
            width = p.x1 - p.x0
            hint = self.world.plats.get(p.id, {}).get("hint")
            if p.id not in costs or p.id in avoid or hint == "avoid":
                continue
            if width < 3 and hint != "safe":                    # a ledge will do, not a sliver
                continue
            guess = not p.confirmed and hint != "safe"       # minimap guess: may not be real
            # with low HP, moves that never worked are a gamble - but on a new map almost
            # nothing is proven yet, and refusing every route left the bot resting on the busy
            # floor it was losing on. So untried moves cost extra instead (the trip is
            # abandoned anyway if HP drops below TRIP_ABORT_HP on the way).
            untried = 0 if p.id == cur.id else self.unproven_moves(cur, p)
            if untried is None or untried > REST_MAX_UNTRIED:
                continue
            if guess and width < 6:
                continue
            recent = now - last.get(p.id, 0) < 120             # monsters there within 2 minutes
            seen = self.world.plats.get(p.id, {}).get("mob_seen", 0)
            hurt = self.world.plats.get(p.id, {}).get("hurt", 0)
            rest_hurt = self.world.plats.get(p.id, {}).get("rest_hurt", 0)
            if spawn_known and not spawn_near.get(p.id, 0):
                # nothing spawns here or can walk here: what was "seen here" stood on the floor
                # beside it. (The Field West of Amherst, 12-24: a ledge 3 px away with 6 such
                # sightings lost to one two floors down, through three Orange Mushrooms: dead)
                recent, seen = False, 0
            # the trip itself is the most dangerous part (walking past monsters with low HP)
            score = 3.0 * costs[p.id] + 8.0 * min(seen, 15)    # monster-prone: much worse
            # long trips cost extra per second - a gradual slope, not a cliff: a flat +200 past
            # 15 s made the pit it was standing in (monsters seen 10x) beat every safe platform,
            # because from a pit everything is more than 15 s away
            score += 4.0 * max(0.0, costs[p.id] - REST_TRIP_MAX)
            score += 8.0 * min(hurt, 10)                       # we've been hit / died here
            score += 0.15 * width                              # big floors get more spawns
            if p.level >= bottom - 2:
                score += 30                                    # the ground floor: busiest of all
            score += 10 * len(walk_in.get(p.id, ()))           # every way monsters can walk in
            if spawn_known:
                # the game data's spawn points: monsters appear right here (worst), or on a
                # floor they can walk over from; a floor with neither only gets fliers
                own = self.spawn_on.get(p.id, 0)
                near = spawn_near.get(p.id, 0) - own
                score += 25 * min(own, 6) + 6 * min(near, 10)
                if own == 0 and near == 0:
                    score -= 50
            if recent:
                score += 60                                    # only if nothing quieter is reachable
            score += 25 * min(untried, 2) + 40 * max(0, untried - 2)   # each move that never worked
            if guess:
                score += 40                                    # never stood on: might not exist
                score += 12 * min(self.spawns_crossed(cur, p), 8)
            if goal is not None:
                to_goal = self.graph.costs_from(p).get(goal.id)
                score += REST_NEAR_GOAL * (to_goal if to_goal is not None else 60)
            if hint == "safe":
                score -= 60                                    # you said so: worth a gamble
            # hit while resting here before: that's what a rest spot must not be. 3 hits
            # outweigh your "safe" mark; a quiet rest here takes one off again
            score += 40 * min(rest_hurt, 6)
            # couldn't get there on earlier rests (two goes each): every rest used to start
            # with ~15 s of failing to reach the same quiet ledge at low HP
            score += 60 * min(self.world.plats.get(p.id, {}).get("rest_unreachable", 0), 5)
            if best is None or score < best[0]:
                best = (score, p, seen, len(walk_in.get(p.id, ())), untried, hint)
        if best is None:
            return None, None
        _, p, seen, ways, untried, hint = best
        spawn_why = ""
        if spawn_known:
            own = self.spawn_on.get(p.id, 0)
            near = spawn_near.get(p.id, 0) - own
            spawn_why = (f"{own} monster spawn(s) on it" if own else
                         "no spawns on it" + (f" ({near} on floors that walk onto it)" if near else
                                              " or walking onto it")) + ", "
        hurt = self.world.plats.get(p.id, {}).get("hurt", 0)
        rest_hurt = self.world.plats.get(p.id, {}).get("rest_hurt", 0)
        why = ((f"hit {rest_hurt}x while resting there before, " if rest_hurt else "") + spawn_why + f"{'no monsters seen there' if not seen else f'monsters seen there {seen}x'}, "
               f"{'never hurt there' if not hurt else f'hurt there {hurt}x'}, "
               f"{p.x1 - p.x0:.0f} px wide, " +
               ("can't be walked onto" if not ways else f"{ways} way(s) to walk on") +
               (", marked safe by you" if hint == "safe" else "") +
               (f", exploring toward platform {goal.id} next" if goal is not None else "") +
               (f", {untried} untried move(s) on the way" if untried else ""))
        return p, why

    def travel(self, target, max_moves=8, on_tick=None):
        """Go to a platform now (used for resting). on_tick() -> True aborts. Returns True
        if we're standing on it."""
        self.target, self.moves_to_target, self.sweep_to = target, 0, None
        for _ in range(max_moves):
            p, cur = self.here()
            if cur is None:
                self.settle(timeout=1.0)
                p, cur = self.here()
                if cur is None:
                    continue
            if cur.id == target.id:
                self.target = None
                return True
            if on_tick and on_tick():
                break
            before = self.n.pos()
            self.go(cur, self.graph.by_id.get(target.id, target))
            after = self.n.pos()
            if before and after and abs(after[0] - before[0]) < 1 and abs(after[1] - before[1]) < 1:
                stuck = getattr(self, "_travel_stuck", 0) + 1
                self._travel_stuck = stuck
                if stuck >= 2:
                    self.log("  not moving at all - giving up on this trip")
                    break
            else:
                self._travel_stuck = 0
        self._travel_stuck = 0
        self.target = None
        p, cur = self.here()
        return cur is not None and cur.id == target.id

    # ---- choosing where to go --------------------------------------------------------------
    def can_return(self, p, cur):
        """Is there a known (or guessed) way from p back to cur? Dropping down to a floor with
        no way back up left the bot stuck on Kerning City Middle Forest II's ground floor."""
        cache = getattr(self, "_back", None)
        if cache is None or cache[0] is not self.graph:
            cache = self._back = (self.graph, {})
        key = (p.id, cur.id)
        if key not in cache[1]:
            cache[1][key] = cur.id in self.graph.costs_from(p)
        return cache[1][key]

    def choose(self, cur, monster_plats, costs):
        if self.rounds is not None:
            return self.round_stop(cur, costs)
        now = time.time()
        reach = [p for p in self.graph.platforms
                 if p is not cur and p.id in costs and self.failed.get(p.id, 0) <= now
                 and self.world.plats.get(p.id, {}).get("hint") != "avoid"
                 and self.can_return(p, cur)]          # never somewhere with no way back
        seen_mobs = {m.id for m in monster_plats}
        route = FIXED_ROUTE.get(getattr(self.world, "key", None) or self.n.layout.key)
        if route:
            # experiment: the same loop of floors every time, whatever is on screen
            # keeps its place: the next stop only once it's standing on the current one
            # (floors passed on the way don't count - it used to restart from wherever it was)
            ids = {p.id: p for p in reach}
            i = getattr(self, "_route_i", None)
            if i is None or i >= len(route):
                i = route.index(cur.id) if cur.id in route else 0
                if cur.id in route:
                    i = (i + 1) % len(route)
            elif route[i] == cur.id:
                i = (i + 1) % len(route)
            for k in range(len(route)):
                j = (i + k) % len(route)
                if route[j] in ids:
                    self._route_i = j
                    return ids[route[j]], f"fixed route: stop {j + 1} of {len(route)}"
        if getattr(self, "spawn_on", None):
            # game data says where monsters spawn (the red dots): only those floors are worth
            # a trip - patrolling empty ledges and town-like corners was wasted walking.
            # A floor with monsters on it right now still counts (they wander, some fly)
            reach = [p for p in reach if p.id in self.spawn_on or p.id in seen_mobs]
        # a real floor left alone ROTATE_FORCE s goes first, even with monsters in view
        # elsewhere: there's nearly always something on screen, so it'd never come up
        top_rate = max((self.kill_rate(p) for p in reach), default=0.0)
        if self.lap_mode and getattr(self, "spawn_on", None):
            # laps lead: a round of the spawn floors (game data), so it works on any map. A
            # monster seen somewhere else used to pull it off the lap every few seconds - on
            # Excavation Site I it walked 62% of the time. Monsters on the way still get fought
            p, why = self.next_stop(cur, reach, costs)
            # ...but monsters in view on a floor nearer than the next stop come first: with other
            # players clearing floors, the lap alone walked to emptied floors (1 kill/min)
            mob = [q for q in reach if q.id in seen_mobs and not self.taken(q)]
            if mob:
                q = min(mob, key=lambda q: costs[q.id])
                if p is None or costs[q.id] < costs[p.id]:
                    if p is not None:
                        self.lap = [p.id] + (self.lap or [])     # (the lap stop waits its turn)
                    return q, "monsters seen there (nearer than the next lap stop)"
            if p is not None:
                return p, why
        overdue = [p for p in reach if p.confirmed and p.x1 - p.x0 >= ROTATE_MIN_WIDTH
                   and now - max(p.last_visit, getattr(self, "started", now)) > ROTATE_FORCE
                   and (not self.spawn_floor(p) or self.kill_rate(p) >= YIELD_LOW * top_rate)]
        if overdue:
            best = min(overdue, key=lambda p: (p.last_visit, costs[p.id]))
            ago = (now - max(best.last_visit, getattr(self, "started", now))) / 60
            return best, f"not visited for {ago:.0f} min - checking it for monsters"
        mob = [p for p in reach if p.id in seen_mobs]
        if mob:
            best = max(mob, key=lambda p: self.trip_value(p, costs[p.id]))
            return best, f"monsters seen there ({self.kill_rate(best):.1f} kills/min there)"
        if self.lap_mode and getattr(self, "spawn_on", None):
            p, why = self.next_stop(cur, reach, costs)
            if p is not None:
                return p, why
        # Exploring gets its own turn: monsters keep turning up on the floors already known,
        # so "never stood there" used to come last and the upper half of a map was never
        # visited - and when the known floors run dry there's nowhere else to go. Higher
        # platforms first (new spawns are usually up there, and the ways up are what's missing).
        unmapped = [p for p in reach if not p.confirmed and p.x1 - p.x0 >= MIN_TARGET_WIDTH]
        quiet = now - max(getattr(self, "mob_last", {}).values(), default=0) > EXPLORE_QUIET
        streak = now < getattr(self, "explore_until", 0)     # keep going up once started
        hp = getattr(self, "hp", None)
        healthy = hp is None or hp >= EXPLORE_MIN_HP or streak
        due = streak or quiet or now - getattr(self, "last_explore", now - EXPLORE_EVERY) >= EXPLORE_EVERY
        if unmapped and due:
            best = min(unmapped, key=lambda p: costs[p.id] - 0.5 * (cur.level - p.level))
            self.explore_goal = best          # rest spots near it are preferred (safe_platform)
        if unmapped and due and healthy:
            if not streak:
                self.explore_until = now + EXPLORE_STREAK
            self.last_explore = now
            up = cur.level - best.level
            return best, ("never stood there - exploring" + (f" ({up:.0f} px higher)" if up > 3 else "")
                          + (", no monsters around" if quiet else ""))
        # every real floor gets a visit now and then. "Where monsters usually are" feeds on
        # itself - floors visited most get seen most - and HHG II's top floor went unvisited
        # for whole runs while the bot paced the busy ones
        stale = [p for p in reach if p.confirmed and p.x1 - p.x0 >= ROTATE_MIN_WIDTH
                 and now - p.last_visit > ROTATE_AFTER
                 and (not self.spawn_floor(p) or self.kill_rate(p) >= YIELD_LOW * top_rate)]
        if stale and now - getattr(self, "started", now) > 20:
            # most spawns first among the ones left longest (spawn count from the game data)
            sp = getattr(self, "spawn_on", None) or {}
            best = min(stale, key=lambda p: (p.last_visit - 30 * min(sp.get(p.id, 0), 6), costs[p.id]))
            ago = "this run" if not best.last_visit else f"for {(now - best.last_visit) / 60:.0f} min"
            return best, f"not visited {ago} - checking it for monsters"
        # nothing on screen right now: go where monsters usually are (counted over all runs),
        # not just wherever was visited longest ago - that's often an empty floor
        seen = lambda p: self.world.plats.get(p.id, {}).get("mob_seen", 0)
        top = max((seen(p) for p in self.graph.platforms), default=0)
        usual = [p for p in reach if seen(p) >= max(3, 0.3 * top) and now - p.last_visit > 20]
        if usual:
            best = min(usual, key=lambda p: costs[p.id] / (1 + np.log1p(seen(p))))
            return best, f"monsters usually there (seen {seen(best)}x)"
        if unmapped:
            self.last_explore = now
            return min(unmapped, key=lambda p: costs[p.id] - 0.5 * (cur.level - p.level)),                 "never stood there - mapping it"
        return None, None

    # ---- rounds: every floor of a set, nearest first, each walked end to end (Get to 21) -----------
    rounds = None          # the floors' ids; None: laps or stay mode, as set in the app
    round_over = False     # every one of them is done: whoever hunts calls next_round()

    retry_failed = False   # a round isn't over before a floor it couldn't get to is tried again

    def start_rounds(self, floors):
        self.rounds, self.round_n = set(floors), 0
        self.next_round()

    def next_round(self):
        self.swept, self.round_over, self._again, self._falls = set(), False, set(), 0
        if self.retry_failed:                     # (what went wrong last round is no reason now)
            for i in self.rounds or ():
                self.failed.pop(i, None)
        self.round_n += 1
        self.target, self.sweep_to = None, None
        self.log(f"[round] {self.round_n}: {len(self.rounds)} floor(s)")

    def round_stop(self, cur, costs):
        """The nearest floor not done this round, or (None, None) - then either the round is over
        or none of them can be reached from here."""
        todo = [p for p in self.graph.platforms if p.id in self.rounds and p.id not in self.swept
                and p.id in costs]
        left = [p for p in todo if self.failed.get(p.id, 0) <= time.time()]
        if not left and self.swept and self.retry_failed:
            # set aside after a failed trip, never seen this round: one more go
            left = [p for p in todo if p.id not in self._again]
            for p in left:
                self._again.add(p.id)
                self.failed.pop(p.id, None)
        if not left and self.swept:
            self.round_over = True
            return None, None
        if not left:                                  # all set aside after failed trips: again, then
            for p in todo:
                self.failed.pop(p.id, None)
            left = todo
        if not left:
            return None, None
        p = min(left, key=lambda p: costs[p.id])
        return p, f"round {self.round_n}, {len(left)} floor(s) to go"

    # ---- laps: a round of the spawn floors, planned from the game data ---------------------------
    lap_mode = False       # set by the hunter (settings "rotation")
    LAP_SKIP = 0.3         # chance a floor with few spawns (<= 2) is left out of a lap
    LAP_GAP = 25           # s: a stop visited this recently is skipped when its turn comes

    def new_channel(self):
        """After a channel change the monsters are all new: every floor counts as unvisited
        again, sightings from the old channel are forgotten, and the lap starts over from here."""
        self.world._visits.clear()
        for p in self.graph.platforms:
            p.last_visit = 0.0
        self.mob_last = {}
        self.lap, self.lap_order, self.lap_reuse = None, None, 0
        self.swept = set()
        self.target, self.sweep_to = None, None
        self.started = time.time()       # (no floor is "overdue" just because of the old channel)
        self.log("[lap] new channel: floor visits and the lap start over")

    def plan_lap(self, cur, reach):
        """A new order for a round of the spawn floors - not the same loop every time: picked
        nearest-first but with a random spread, quiet floors sometimes left out, and an
        order kept for one or two laps (sometimes walked backwards) before a new one is drawn."""
        sp = self.spawn_on or {}
        stops = [p for p in reach if p.id in sp and p.x1 - p.x0 >= 6] +                 ([cur] if cur.id in sp else [])
        if len(stops) < 2:
            return []
        rates = {p.id: self.kill_rate(p) for p in stops}
        top = max(rates.values())
        poor = [p for p in stops if rates[p.id] < YIELD_LOW * top]
        if len(stops) - len(poor) >= 2:
            stops = [p for p in stops if p not in poor]
            if poor:
                self.log("[lap] leaving out floors with few kills: " + ", ".join(
                    f"{p.id} ({rates[p.id]:.1f}/min vs {top:.1f})" for p in poor))
        old = getattr(self, "lap_order", None)
        ids = {p.id for p in stops}
        if old and getattr(self, "lap_reuse", 0) > 0 and set(old) <= ids | set(self.failed):
            self.lap_reuse -= 1
            order = [i for i in old if i in ids]
            if random.random() < 0.5:
                order.reverse()
                how = "same stops, walked the other way"
            else:
                how = "same order as last lap"
        else:
            keep = [p for p in stops if sp[p.id] > 2 or random.random() >= self.LAP_SKIP]
            if len(keep) < 2:
                keep = stops
            order, at, left = [], cur, list(keep)
            while left:
                c = self.graph.costs_from(at)
                # cheap and busy first, but scrambled: x0.6-1.7 on every cost
                nxt = max(left, key=lambda p: self.trip_value(p, c.get(p.id, 99.0))
                          * random.uniform(0.6, 1.7))
                order.append(nxt.id)
                left.remove(nxt)
                at = nxt
            self.lap_reuse = random.choice((0, 1, 1))
            how = "new order" + (f", {len(stops) - len(keep)} quiet floor(s) left out" if len(keep) < len(stops) else "")
        self.lap_order = order
        self.laps = getattr(self, "laps", 0) + 1
        self.log(f"[lap] lap {self.laps}: {' > '.join(map(str, order))} ({how})")
        return list(order)

    def next_stop(self, cur, reach, costs):
        """The next floor of the current lap (a new lap when this one's done)."""
        now = time.time()
        ok = {p.id: p for p in reach}
        for attempt in range(2):
            lap = getattr(self, "lap", None) or []
            while lap:
                pid = lap.pop(0)
                p = ok.get(pid)
                if p is None or p is cur or now - p.last_visit < self.LAP_GAP or self.taken(p):
                    continue                     # (gone, here already, or just been there)
                self.lap = lap
                n = len(self.lap_order) - len(lap)
                return p, f"lap {self.laps}, stop {n}/{len(self.lap_order)} ({self.spawn_on.get(pid, 0)} spawns)"
            self.lap = self.plan_lap(cur, reach)
            if not self.lap:
                break
        return None, None

    def patrol(self, cur, costs, stale_only):
        now = time.time()
        opts = [p for p in self.graph.platforms
                if p is not cur and p.id in costs and self.failed.get(p.id, 0) <= now
                and self.can_return(p, cur)
                # (a floor we've stood on is real however little of it we know yet - the
                # width rule is for minimap slivers that are often tree tops)
                and (p.confirmed or p.x1 - p.x0 >= MIN_TARGET_WIDTH)
                and self.world.plats.get(p.id, {}).get("hint") != "avoid"
                and self.spawn_floor(p)
                and (not stale_only or now - p.last_visit > REVISIT_AFTER)]
        if not opts:
            return None, None
        p = min(opts, key=lambda p: (p.last_visit, costs[p.id]))
        return p, ("not visited for a while" if stale_only else "patrolling")

    # ---- moving -------------------------------------------------------------------------------
    _closest = (None, 0.0)       # (floor, seconds): the nearest we've been to the target so far
    _left, _falls = 0.0, 0       # seconds to go at the last move; falls forgiven this round

    ROPE_UNTRIED = 15        # minimap px of walking: how much further we go for a rope that has worked before
    ROPE_MISSED = 100        # ... and to stay away from one we missed lately (per miss: 20 s lost under a rope 98
                             # screen px up, 12-26). Each wears off, slowly if that rope has never worked

    def rope_at(self, x):
        return next((c for c in self.n.layout.climbables if abs(c["x"] - x) <= 0.6 and not c.get("dead")), {})

    def rope_misses(self, x):
        c = self.rope_at(x)
        if not c.get("missed"):
            return 0
        forgive = self.world.FORGIVE * (1 if c.get("climbed") else 6)
        return max(0, c["missed"] - int((time.time() - c.get("miss_t", 0)) / forgive))

    ROPE_TOO_HIGH = 85       # screen px: a jump's top is ~79. In Mushroom Garden one hangs 98 up: never caught

    def rope_extra(self, a, r, known=None):
        """Minimap px of walking the rope at r (from floor a) is worth avoiding by."""
        c = self.rope_at(r)
        new = not c.get("climbed") and not (known and abs(known - r) <= 1.5)
        high = new and self.graph._hangs(a, r) * (self.n.scale or 16) > self.ROPE_TOO_HIGH
        return self.ROPE_UNTRIED * new + self.ROPE_MISSED * (high + self.rope_misses(r))

    def plan(self, cur, target):
        """The way from cur to target: [(floor, (kind, x)), ...] or None. Where several ropes go to the same
        floor, the one that makes the whole trip shortest. (The map kept one per floor: in Mushroom Garden it
        went all the way to the left rope each time, past two others - 34 s to its rest spot, 12-26.)
        A floor one or two moves away: whichever way there is shortest from where we stand, like up the nearest
        rope and off it onto a ledge."""
        route = self.graph.route(cur, target)
        pos = self.n.pos() if route else None
        if pos is None:
            return route
        ways = [route]
        if len(route) <= 2:
            ways += [[(target, mv)] for q, mv in self.graph.allowed_moves(cur) if q.id == target.id]
            ways += [[(q, mv), (target, then)] for q, mv in self.graph.allowed_moves(cur) if q.id != target.id
                     for r, then in self.graph.allowed_moves(q) if r.id == target.id]
        ways = [self.best_ropes(cur, way, pos[0]) for way in ways]
        return min(ways, key=lambda way: self.trip_cost(cur, way, pos[0]))

    def best_ropes(self, a, way, at):
        out = []
        for i, (q, (kind, x)) in enumerate(way):
            ropes = self.graph.ropes_between(a, q, kind)
            if len(ropes) > 1:
                known = (self.world.edges.get((a.id, q.id, kind)) or {}).get("ok") and x
                then = way[i + 1][1][1] if i + 1 < len(way) else None

                def cost(r):
                    return (abs(r - at) + (abs(then - r) if then is not None else 0)
                            + self.rope_extra(a, r, known))
                x = min(ropes, key=cost)
            elif kind == "drop":                       # (right here, if it's above the floor we want)
                x = self.graph.drop_at(a, q, at, x)
            out.append((q, (kind, x)))
            at, a = x, q
        return out

    def trip_cost(self, a, way, at):
        total = 0.0
        for q, (kind, x) in way:
            known = (self.world.edges.get((a.id, q.id, kind)) or {}).get("ok") and x
            total += self.graph.cost(a, q, kind, x, at=at) or 0.0
            if kind in ("climb", "descend"):
                total += 0.1 * self.rope_extra(a, x, known)
            a, at = q, self.graph.arrive(q, x)
        return total

    def rope_done(self, cur, nxt, kind, x, ok):
        """How a climb went, remembered per rope. True if it failed and another rope there is worth a go first
        (then it doesn't count against climbing there)."""
        c = self.rope_at(x) if kind == "climb" else None    # (down it says nothing about catching it from below)
        if not c:
            return False
        if ok:
            c["climbed"], c["missed"] = c.get("climbed", 0) + 1, 0
        else:
            c["missed"], c["miss_t"] = self.rope_misses(x) + 1, round(time.time())
        self.n.layout.save()
        if ok:
            return False
        others = [r for r in self.graph.ropes_between(cur, nxt, kind) if abs(r - x) > 1.5 and not self.rope_misses(r)]
        if others:
            self.log(f"  missed the rope at x={x:.1f} - next time one of the others there "
                     f"({', '.join(f'{r:.1f}' for r in others)})")
        return bool(others)

    def go(self, cur, target):
        if cur is not None and cur.id == target.id:
            self.moves_to_target = 0              # standing on it: it's been reached
        elif cur is not None:
            # getting closer: only moves that don't are counted. (From the portal to the Orange
            # Mushrooms is 8 moves when all goes well: one hit on the way and it gave up, 12-24)
            left, (to, best) = self.graph.costs_from(cur).get(target.id), self._closest
            if left is not None:
                # knocked off, all the way down: the way back alone is longer than the limit (an
                # Orange Mushroom hit it off its ledge, and the wounded mushroom was left, 12-24)
                fell = self.retry_failed and to == target.id and left > self._left + FELL and self._falls < 2
                self._falls += fell
                if fell or to != target.id or not self.moves_to_target or left < best - 0.5:
                    self._closest, self.moves_to_target = (target.id, left), 0
                self._left = left
        self.moves_to_target += 1
        # exploring goals sit across the map, past the busy floors: 8 moves ran out one jump short
        limit = 2 * MAX_MOVES if (self.target_why or "").startswith("never stood there") else MAX_MOVES
        if self.moves_to_target > limit:
            self.log(f"  platform {target.id} not reached in {limit} moves - leaving it for now")
            self.world.failed_target(target.id)
            self.failed[target.id] = time.time() + 90
            self.target, self.sweep_to, self.moves_to_target = None, None, 0
            self.rebuild()
            return False
        route = self.plan(cur, target)
        skip = getattr(self.world, "skip_until", None)
        if not route and skip:
            # moves skipped for missing twice were the only way: a skip is for picking another
            # way, never for standing still (it jammed A Hill West of Henesys: the one jump west
            # was skipped and travel stood re-planning into nothing for minutes)
            self.log(f"  no way to platform {target.id} without the {len(skip)} move(s) skipped for "
                     f"missing - trying them again")
            skip.clear()
            self.rebuild()
            route = self.plan(cur, target)
        if not route and self.world.fixed and time.time() - getattr(self, "_softened", 0) > 60:
            # every floor here is real (game data): when failures have cut off the only way,
            # give the written-off moves another try rather than giving up on the target
            n = 0
            for e in self.world.edges.values():
                if not e["ok"] and e["fail"] >= 2:
                    e["fail"] = 1
                    n += 1
            self._softened = time.time()
            if n:
                self.log(f"  no way to platform {target.id} left - giving {n} failed move(s) another try")
                self.world.dirty = True
                self.rebuild()
                route = self.plan(cur, target)
        if not route:
            self.world.failed_target(target.id)
            self.failed[target.id] = time.time() + 60
            self.target = None
            return False
        if getattr(self, "walk_tick", None) is not None:
            r = self.walk_through(cur, route)
            if r is not None:
                return r
        nxt, (kind, x) = route[0]
        return self.execute(cur, nxt, kind, x)

    def walk_through(self, cur, route):
        """Travelling: walk the route's walks, and on to where the next move (a jump, a climb)
        starts, as ONE walk with the key held - while they all go the same way. One move at a
        time stopped after each walk to let the dot settle and look around: walk, stop, walk,
        stop. None if there's nothing to join (the move is done the usual way)."""
        pos = self.n.pos()
        if pos is None:
            return None
        legs, xs, a = [], [], cur
        for q, (kind, x) in route:
            xs.append(x)
            if kind != "walk":
                break                     # walk to where this move starts, then do it
            legs.append((a, q, x))
            a = q
        # keep going only while it's the same direction (no walking back and forth)
        sign = 1 if xs[0] > pos[0] else -1
        end, last = None, pos[0]
        for i, x in enumerate(xs):
            if (x - last) * sign < -0.5:
                break
            end, last = i, x
        if end is None or abs(xs[end] - pos[0]) < 3:
            return None
        legs = legs[:end + 1]
        if not legs and abs(xs[0] - pos[0]) <= 2 * SWEEP_LEG:
            return None                   # just a short step to a move's start: as before
        target_x = xs[end]
        self.log(f"    walking from x={pos[0]:.1f} on {cur.id} toward x={target_x:.1f} - route: "
                 + ", ".join(f"{k} {q.id} at {x:.1f}" for q, (k, x) in route[:4]))
        self.heading_x = target_x             # (it was still the last trip's: turned back to fight there)
        self.c.move_to(target_x, tol=1.0, timeout=8 + abs(target_x - pos[0]) * 0.3, on_tick=self.walk_tick)
        p, now_on = self.here()
        if self.c.interrupted or now_on is None:
            if now_on is None and not self.c.interrupted:
                tr = self.c.vision.recent(4.0) if hasattr(self.c.vision, "recent") else []
                self.log("    the walk ended in the air - last 4 s (s ago: x,y): " + "  ".join(
                    f"{a:.1f}:{x:.1f},{y:.1f}" for a, x, y in tr[::3]))
            return True                   # (a monster ahead / mid-air: carry on next tick)
        # the walks that got us here worked
        ids = [q.id for _, q, _ in legs]
        if now_on.id in ids:
            for a, q, x in legs[:ids.index(now_on.id) + 1]:
                self.world.record(a.id, q.id, "walk", x, True)
            self.rebuild()
        elif legs and now_on.id == cur.id and p and abs(p[0] - pos[0]) < 0.8:
            self.log(f"  can't walk toward x={target_x:.1f} from x={pos[0]:.1f} - blocked")
            self._missed(cur, legs[0][1], "walk")
            self.rebuild()
            return True
        elif legs and now_on.id != cur.id:
            # ended on a floor that isn't on the way (walked off an edge and fell): that walk
            # doesn't go where planned. (This used to say "walked ... in one go" anyway and
            # record nothing - on Perion's stairs the bot walked off the same edge for minutes.)
            self.log(f"  walking {cur.id} -> {legs[0][1].id} ended on {now_on.id} - "
                     f"remembered that this walk doesn't get there")
            self.world.record(cur.id, legs[0][1].id, "walk", legs[0][2], False)
            self._missed(cur, legs[0][1], "walk")
            self.rebuild()
            return True
        if legs:
            onto = end >= len(legs)               # (also walked to where the next move starts)
            ids = ids[:ids.index(now_on.id) + 1] if now_on.id in ids else ids
            self.log(f"  walked {' -> '.join([str(cur.id)] + [str(i) for i in ids])} in one go"
                     + (f", on to x={target_x:.1f} for the next move" if onto else ""))
        return True

    def execute(self, cur, nxt, kind, x):
        """Do one move from platform cur toward nxt, then record where it really went."""
        self.heading_x = x                    # (the hunter fights only monsters in the way there)
        if kind in ("climb", "descend"):
            # aim at the rope itself: a learned climb's x can drift to wherever the character
            # stood when a climb worked (it lines up on screen first), and grabbing there misses
            # ...but only a rope that reaches this floor: one hanging from a higher floor isn't
            # there to grab (Excavation Site I: the climb at x=60.2 snapped to the rope at 68.1,
            # which starts on the floor above - the bot walked back and forth under nothing)
            def reaches(c):
                lv = cur.level_at(min(max(c["x"], cur.x0), cur.x1))
                if kind == "climb":
                    return c["bottom"] >= lv - 3 and c["top"] < lv - 2
                return abs(c["top"] - lv) <= 3 and c["bottom"] > lv + 2
            ropes = [c["x"] for c in self.n.layout.climbables if mapgraph.usable_rope(c)
                     and cur.x0 - 2 <= c["x"] <= cur.x1 + 2 and abs(c["x"] - x) <= 8 and reaches(c)]
            if ropes:
                x = min(ropes, key=lambda r: abs(r - x))
        pos = self.n.pos()
        walk_x = x
        up = kind in ("climb", "ropechain")
        if up and pos and self.n.jump_grab_rope(x) is not None:
            # a climb is done by running at the rope and jumping onto it: walk to where that
            # run starts, not right under the rope
            walk_x = self.n.jump_grab_start(x, pos, (cur.x0, cur.x1))
            walk_x = x if walk_x is None else walk_x
        tick = getattr(self, "walk_tick", None)
        if pos and tick is not None and self.c.vision.exact():
            # a move done at a run (a running leap, a jump onto a rope) with us heading its way
            # already: walk up to it (looking for monsters as usual) and go straight into the
            # move - no stop, settle and fresh start in between, which looked like a pause
            run_dir = None
            if kind.startswith("leap_") and kind.endswith("_run"):
                s_ = 1 if "_right_" in kind else -1
                run_dir = s_ if s_ * (x - pos[0]) > 0 else None
            elif up and walk_x == pos[0]:
                run_dir = 1 if x > pos[0] else -1      # (jump_grab_start said: run from here)
            if run_dir is not None and abs(x - pos[0]) > RUN_INTO_MOVE + 2:
                near = x - run_dir * RUN_INTO_MOVE
                self.c.move_to(near, tol=1.0, timeout=8 + abs(near - pos[0]) * 0.3, on_tick=tick,
                               brake=False)
                if self.c.interrupted:
                    return True                    # (a monster ahead: the hunter's turn)
                pos = self.n.pos() or pos
                walk_x = pos[0] if up else x
        if pos and abs(walk_x - pos[0]) > 2 * SWEEP_LEG:
            x_move, x = x, walk_x
            # far from where the move starts: walk one short leg toward it and hand back to
            # the hunter (HP checks, fighting) - the move carries on next tick. With a walk
            # tick (travelling: it looks for monsters with the key held) it's one smooth walk
            # all the way instead - legs with a settle after each were a walk-stop-walk
            tick = getattr(self, "walk_tick", None)
            self.log(f"    walking from x={pos[0]:.1f} toward x={x:.1f} for the {kind} at {x_move:.1f}")
            if tick is not None:
                self.c.move_to(x, tol=1.0, timeout=8 + abs(x - pos[0]) * 0.3, on_tick=tick)
                self.settle(timeout=0.5)
            else:
                self.c.move_to(pos[0] + (SWEEP_LEG if x > pos[0] else -SWEEP_LEG), tol=1.0, timeout=2.0)
                self.settle(timeout=1.0)
            after = self.n.pos()
            if after and abs(after[0] - pos[0]) >= 0.8:
                self.moves_to_target = max(0, self.moves_to_target - 1)   # a leg isn't a move
            else:
                # didn't get anywhere (a wall, a monster in the way): this counts, so a blocked
                # route is given up instead of walked at forever (it looped silently at the far
                # left of The Forest South of Ellinia)
                self.log(f"  can't walk toward x={x:.1f} from x={pos[0]:.1f} - blocked")
            x = x_move                            # (the move's own spot, for the record)
            p_now, now_on = self.here()
            fell = now_on is not None and now_on.id not in (cur.id, nxt.id)
            if fell and p_now and self.world.fixed:
                # really lower than the floor we were walking on? On a slope with a sliver of
                # floor just above it (The Forest South of Ellinia), whole-px dot readings put
                # us "on" the sliver - that's not a fall, and it isn't the move's fault
                fell = p_now[1] > cur.level_at(min(max(p_now[0], cur.x0), cur.x1)) + 2.0
            if fell:
                # fell off on the way to where the move starts: the floor doesn't go there.
                # Count it against the move - unrecorded, a guessed 27 px "walk" from 9 to 8 on
                # Kerning City Middle Forest II dropped the bot onto 11 nine times in a row
                self.log(f"  fell onto platform {now_on.id} on the way to the {kind} {cur.id} -> "
                         f"{nxt.id} at x={x:.1f} - counting it as failed")
                tr = self.c.vision.recent(6.0) if hasattr(self.c.vision, "recent") else []
                if tr:
                    self.log("    last 6 s (s ago: x,y): " + "  ".join(
                        f"{a:.1f}:{x:.1f},{y:.1f}" for a, x, y in tr[::3]))
                try:
                    import controller
                    ks = controller.recent_keys(6.0, skip=(self.c.keys.get("pickup"),))
                    self.log("    keys, last 6 s (s ago, v = down, ^ = up): " + "  ".join(
                        f"{a:.2f}{'v' if d else '^'}{k}" for a, k, d in ks))
                except Exception:
                    pass
                self.world.record(cur.id, nxt.id, kind, x, False)
                self.rebuild()
            return True
        e = self.world.edges.get((cur.id, nxt.id, kind))
        how = f"worked {e['ok']}x" if e and e["ok"] else ("untried" if not e else f"failed {e['fail']}x")
        self.log(f"  {kind} {cur.id} -> {nxt.id} at x={x:.1f} ({how})")
        bounds = (cur.x0, cur.x1)
        hp_before = self._hp()
        if kind == "walk":
            self.c.move_to(x, tol=0.8, on_tick=getattr(self, "walk_tick", None))
        elif kind == "climb":
            self.climb(x, bounds)
            if self.fight_at_rope(x):
                return False
            self.n.get_off_climbable()
        elif kind == "jump_up":
            # anywhere under the overlap works, kept 0.6 px clear of either floor's end
            zone = (max(cur.x0, nxt.x0) + 0.6, min(cur.x1, nxt.x1) - 0.6)
            self.n.jump_up_at(x, bounds=bounds, verbose=False,
                              zone=zone if zone[1] > zone[0] else None)
        elif kind in ("jump_left", "jump_right"):
            side = kind.split("_")[1]
            gap = (nxt.x0 - cur.x1) if side == "right" else (cur.x0 - nxt.x1)
            # take off early enough that the dot's lag can't walk us off the edge first, but not
            # so early we fall short: a running jump carries ~5 px (79 game px + the run)
            edge_lvl = cur.level_at(cur.x1 if side == "right" else cur.x0)
            next_lvl = nxt.level_at(nxt.x0 if side == "right" else nxt.x1)
            if gap <= 0.6 and next_lvl < edge_lvl - 0.6:
                # floors touching, the next one higher: a step with a wall - walk into it, jump
                self.n.step_up(x, side)
            else:
                lead = max(1.3, min(4.9 - max(gap, 0.0) - 1.0, 2.5))
                self.n.jump_across(x, side, bounds=bounds, verbose=False, lead=lead)
        elif kind.startswith("leap_"):
            _, side, name = kind.split("_", 2)
            p0, _path = moves.leap(self.c, name, side, x, self.n.scale, bounds=bounds)
            if p0:
                off = (p0[0] - x) * (1 if side == "right" else -1)
                self.log(f"    took off at x={p0[0]:.1f} (planned {x:.1f}: "
                         f"{abs(off):.1f} px {'late' if off > 0 else 'early'})")
        elif kind.startswith("ropejump_"):
            # jump at a rope hanging beside this floor, Up held to grab it, then climb up
            _, side, name = kind.split("_", 2)
            moves.leap(self.c, name, side, x, self.n.scale, bounds=bounds, grab=True)
            self.n._climb_until_stop()
            self.n.get_off_climbable()
        elif kind == "ropechain":
            xs = self.graph.chains.get((cur.id, nxt.id)) or [x]
            land, to = (self.graph.chains.get((cur.id, nxt.id, k)) for k in ("land", "to"))
            self.log(f"  rope chain: {' -> '.join(f'{r:.0f}' for r in xs)}"
                     + (f", then jump {'right' if land > 0 else 'left'} off "
                        f"{'the top' if to[-1] is None else f'at height {to[-1]:.0f}'}" if land else ""))
            ok = self.n.rope_chain(xs, bounds=bounds, log=self.log, to=to)
            if self.fight_at_rope(x):
                return False
            if land and ok:
                self.n.jump_off_rope("right" if land > 0 else "left", land=nxt)
            else:
                self.n.get_off_climbable()
        elif kind == "descend":
            self.n.descend_at(x, bounds=bounds)
        elif kind == "drop":
            self.c.move_to(x, tol=1.5)
            self.n.drop_down()
        elif kind == "walk_off":
            self.c.move_to(x, tol=0.8, timeout=4)
        elif kind == "portal":
            self.use_inner_portal(x, nxt)
        self.settle()
        if kind == "drop":
            p, on = self.here()
            if on is not None and self.n.hangs_under(p, on.level_at(p[0])):
                self.log(f"  caught the rope at x={p[0]:.1f} on landing - climbing back onto {on.id}")
                self.n.climb_last_bit(on.level_at(p[0]))
                self.settle(timeout=0.8)
        mm = self.c.vision.minimap
        if mm is None or self.n._map_key() != self.n.size_key:
            # the move took us through a portal (a touch portal on a rope, say): it didn't fail,
            # and positions on the new map mean nothing here - leave the record alone
            self.log(f"  {kind} {cur.id} -> {nxt.id}: the map changed on the way - not recording it")
            return True
        p, now_on = self.here()
        if now_on is None and self.get_off():            # (left hanging on a rope)
            p, now_on = self.here()
        if now_on is not None and now_on.id == nxt.id:   # (graph objects are rebuilt mid-move)
            getattr(self, "_streak", {}).pop((cur.id, nxt.id, kind), None)
            self.rope_done(cur, nxt, kind, x, True)
            self.world.record(cur.id, nxt.id, kind, x, True)
            self.rebuild()
            return True
        other_rope = self.rope_done(cur, nxt, kind, x, False)
        hp_after = self._hp()
        if hp_before is not None and hp_after is not None and hp_after < hp_before - 0.005:
            # hit by a monster on the way: the knock-back says nothing about the move itself
            self.log(f"  {kind} {cur.id} -> {nxt.id} didn't arrive, but we were hit on the way "
                     f"(HP {hp_before:.0%} -> {hp_after:.0%}) - not counting it against the move")
            if not other_rope:
                self._missed(cur, nxt, kind)
            self.rebuild()
            return False
        e_rec = None
        if not other_rope:
            e_rec = self.world.record(cur.id, nxt.id, kind, x, False)
            self._missed(cur, nxt, kind)
        if kind.startswith("leap_") and e_rec is not None and p is not None:
            # learn the take-off spot: landed past the target -> take off a little earlier next
            # time, short of it -> a little later (within the floor). A running leap onto an
            # 8 px ledge on The Forest South of Ellinia overshot or fell short 25 times in 60
            side = kind.split("_")[1]
            sign = 1 if side == "right" else -1
            far, near = (nxt.x1, nxt.x0) if sign > 0 else (nxt.x0, nxt.x1)
            shift = 0.0
            if sign * (p[0] - far) > 0:
                shift = -0.5 * sign                      # overshot
            elif sign * (p[0] - near) < 0:
                shift = 0.5 * sign                       # fell short
            if shift:
                new_x = round(min(max(e_rec["x"] + shift, cur.x0 + 0.4), cur.x1 - 0.4), 1)
                if new_x != e_rec["x"]:
                    self.log(f"  {'overshot' if shift * sign < 0 else 'fell short'} - next time taking off "
                             f"at x={new_x:.1f} instead of {e_rec['x']:.1f}")
                    e_rec["x"] = new_x
        if now_on is not None and now_on.id != cur.id:
            # it went somewhere else: that's a move we now know works
            self.world.record(cur.id, now_on.id, kind, x, True)
            self.log(f"  landed on {now_on.id} instead of {nxt.id} - remembered that this move goes there")
        else:
            self.log(f"  move failed (ended {'where we started' if now_on is cur else 'off the map'})")
            if (now_on is None and p and (kind in ("walk_off", "walk") or kind.startswith("leap_"))
                    and abs(p[1] - cur.level_at(min(max(p[0], cur.x0), cur.x1))) <= 1.0
                    and (p[0] > cur.x1 or p[0] < cur.x0)):
                # still at the floor's height past where we thought it ended: the floor is
                # longer than mapped (walking "off the edge" just kept walking). Extend it, so
                # the next plan doesn't try to walk off an edge that isn't there.
                edge = cur.x1 if p[0] > cur.x1 else cur.x0
                self.world.learn_walked(edge, p[0], p[1])
                self.log(f"  the floor goes on past x={edge:.1f} - platform {cur.id} extended to x={p[0]:.1f}")
        self.rebuild()
        return False

    def fight_at_rope(self, x):
        """True if a monster came at us by the rope: fight it (the hunter, next tick), then the same climb
        again - not a failed move."""
        if not getattr(self.n, "grab_aborted", False):
            return False
        self.n.grab_aborted = False
        self.log(f"  monster next to the rope at x={x:.1f} - fighting it first, then climbing")
        self.moves_to_target = max(0, self.moves_to_target - 1)
        return True

    STREAK_SKIP = 2          # non-arrivals in a row (any reason) before a move is skipped a while
    SKIP_FOR = 300           # s

    def use_inner_portal(self, x, nxt, tries=3):
        """Stand on a portal that leads elsewhere on this map and press Up (it puts us on
        platform nxt). Lined up with short taps: a portal is only ~2 minimap px wide, and the
        game data's x can be a little off (The Tree That Grew I: Up at x=50.5 never took), so
        after a straight try it jiggles - Up held while stepping left and right, wider each
        time - and checks after every step whether we went through."""
        def went(before, now):
            return before and now and (abs(now[0] - before[0]) > 3 or abs(now[1] - before[1]) > 3)

        for i in range(tries):
            self.c.move_to(x, tol=0.6, timeout=4)
            self.c.nudge_to(x, tol=0.5)
            self.c.release_all()
            time.sleep(0.15)
            before = self.n.pos()
            self.c.tap("up", hold=0.2, after=0.1)
            time.sleep(0.7)
            now = self.n.pos()
            if went(before, now):
                self.log(f"  through the portal at x={x:.1f}: now at ({now[0]:.1f}, {now[1]:.1f})")
                return True
            self.log(f"  pressed Up at x={now[0] if now else x:.1f} - the portal didn't take us "
                     f"({i + 1}/{tries}) - jiggling on the spot")
            if self._jiggle_portal(x, now or before, went):
                return True
        return False

    JIGGLE = (0.5, -0.5, 1.0, -1.0, 1.5, -1.5)   # minimap px either side of the portal spot

    def _jiggle_portal(self, x, at, went):
        """Up held, stepping a hair left and right of where we stand (we're on the portal
        spot already, just maybe a pixel off). Never more than 1.5 px away, and back to the
        spot when done."""
        home = at[0] if at else x
        offs = list(self.JIGGLE)
        if random.random() < 0.5:
            offs = [-o for o in offs]
        try:
            self.c.down("up")
            for o in offs:
                last = self.n.pos() or at
                self.c.nudge_to(home + o, tol=0.3, max_taps=3)
                time.sleep(0.3)                  # Up held: give the portal a moment to take
                now = self.n.pos()
                if went(last, now):
                    self.log(f"  through the portal (jiggled {o:+.1f} px): now at "
                             f"({now[0]:.1f}, {now[1]:.1f})")
                    return True
        finally:
            self.c.up("up")
        self.c.release_all()
        self.c.nudge_to(home, tol=0.5, max_taps=4)
        return False

    def _missed(self, cur, nxt, kind):
        """A move didn't arrive (failed, or excused by a hit): in a row twice and it's skipped
        for SKIP_FOR s - a ladder on A Hill West of Henesys was retried ten times (3 min), each
        miss either 'hit on the way' or outweighed by the one time it had worked."""
        k = (cur.id, nxt.id, kind)
        streak = getattr(self, "_streak", {})
        self._streak = streak
        streak[k] = streak.get(k, 0) + 1
        if streak[k] >= self.STREAK_SKIP:
            skip = getattr(self.world, "skip_until", None)
            if skip is None:
                skip = self.world.skip_until = {}
            skip[k] = time.time() + self.SKIP_FOR
            streak[k] = 0
            self.log(f"  {kind} {cur.id} -> {nxt.id} missed {self.STREAK_SKIP}x in a row - "
                     f"trying other ways for {self.SKIP_FOR // 60} min")
            if "climb" in kind or "rope" in kind or "ladder" in kind:
                self.doubt_height(f"no rope where floor {cur.id} has one")

    def doubt_height(self, why):
        """The height reading may be on the wrong floor: forget everything that holds it (the
        minimap window's position, the screen's height anchor) so the next reads find it afresh.
        On A Hill West of Henesys the reading said floor 10242 (height 51.5) for 4 minutes while
        the character stood on 10146, 60 px below - the same width, both flat, so the screen
        check couldn't tell them apart - and it pressed Up under a rope that wasn't there."""
        v = self.c.vision
        view = getattr(v, "view", None)
        if view is None or not getattr(view, "scroll_y", False):
            return False                       # the dot's height is sound where it doesn't scroll
        self.log(f"  {why} - not sure of our height any more: reading it afresh")
        v.y_ref = None
        v._y_off_since = v._y_still_off = None
        view._known = False
        view.screen_locked = False
        view._s_last = None
        view._pic_votes = []
        self._sf_at = 0.0
        return True

    def _hp(self):
        try:
            from capture import hp_fraction
            return hp_fraction(self.c.vision.frame())
        except Exception:
            return None

    def climb_visible(self, mx, timeout=7.0):
        """Climb the rope/ladder near minimap x by lining up with it *on screen*: the minimap
        is ~20 screen px per pixel, about the width of the grab window, but the model sees the
        rope and the character to a few px. Returns True (climbed), False (couldn't grab it)
        or None (can't see it - use the minimap way instead)."""
        find_player = getattr(self, "find_player", None)
        if not (self.climb_source and find_player):
            return None
        end = time.time() + timeout
        held, misses, seen = None, 0, False
        try:
            while time.time() < end:
                frame = self.c.vision.frame()
                p, mm = find_player(frame), self.c.vision.player(frame)
                if not p or not mm:
                    time.sleep(0.05)
                    continue
                want = p[0] + (mx - mm[0]) * self.n.scale           # where the rope should be
                ropes = [r for r in self.climb_source(frame)
                         if abs(r.x - want) < 90 and r.top < p[1] - 30 and r.bottom > p[1] - 140]
                if not ropes:
                    if held:
                        self.c.up(held)
                        held = None
                    return False if seen else None
                seen = True
                r = min(ropes, key=lambda r: abs(r.x - want))
                dx = r.x - p[0]
                if abs(dx) <= 6:
                    if held:
                        self.c.up(held)
                        held = None
                    time.sleep(0.05)
                    y0 = mm[1]
                    high = r.bottom < p[1] - 45                      # bottom above our head
                    self.c.down("up")
                    if high:
                        self.c.tap(self.c.keys["jump"], hold=0.08, after=0)
                    time.sleep(0.55)
                    now = self.n.pos()
                    if now and now[1] < y0 - 0.5:
                        self.n._climb_until_stop()                   # (keeps Up held to the top)
                        return True
                    self.c.up("up")
                    misses += 1
                    if misses >= 4 or self.n.grab_abort():
                        return False
                    # nudge a hair the other way of the last error and try again
                    self.c.tap("right" if dx >= 0 else "left", hold=0.03, after=0.15)
                    continue
                want_dir = "right" if dx > 0 else "left"
                if abs(dx) > 40:
                    if held != want_dir:
                        if held:
                            self.c.up(held)
                        self.c.down(want_dir)
                        held = want_dir
                    time.sleep(0.03)
                else:
                    if held:
                        self.c.up(held)
                        held = None
                    self.c.tap(want_dir, hold=0.03 if abs(dx) < 15 else 0.06, after=0.12)
        finally:
            if held:
                self.c.up(held)
            self.c.up("up")
        return False

    def climb(self, x, bounds):
        """Climb at minimap x: by sight if the rope is on screen (short), then the minimap
        way if that didn't work - never two long attempts while something may be hitting us."""
        self.n.grab_aborted = False
        if self.n.grab_abort():
            return False
        # run at it and catch it in the air (nav.jump_grab) - faster than lining up under it
        if self.n.jump_grab(x, bounds, log=self.log):
            return True
        if self.n.grab_aborted or self.n.grab_abort():
            return False
        if self.climb_visible(x, timeout=3.0):
            return True
        if self.n.grab_aborted or self.n.grab_abort():
            return False
        return self.n.climb_at(x, verbose=False, bounds=bounds)

    def get_off(self):
        """On no floor: get off the rope or ladder we hang on, if that's it. True if it did something."""
        p = self.n.pos()
        return self.off_rope(p) if p is not None and self.n.on_climbable(p) is not None else False

    def off_rope(self, p):
        """Still hanging on a rope/ladder when the next move is planned: a climb stopped short
        of the top (hit on the way, or let go of Up too soon) - and a hanging character counts
        as "on" the floor just above, so it swung and tried to walk from there for 50 s
        (Excavation Site I, the rope at x=121.2). Climb on up; if that goes nowhere, jump off
        sideways toward the nearest floor at about this height."""
        rope = self.n.on_climbable(p)
        self.c.release_all()
        top = self.n._climb_until_stop()
        if top and self.n.on_climbable(top) is None:
            self.log(f"  was still hanging on the rope at x={rope['x']:.1f} - climbed off the top")
            self.settle(timeout=0.8)
            return True
        at = top or p
        land = self.graph.off_rope_side(rope, at[1]) if "rope_top" in rope else None
        near = [q for q in self.graph.platforms if abs(q.level_at(min(max(at[0], q.x0), q.x1)) - at[1]) <= 4
                and not (q.x0 <= at[0] <= q.x1)]
        side = "left"
        if land:
            side = "right" if land > 0 else "left"
        elif near:
            q = min(near, key=lambda q: min(abs(q.x0 - at[0]), abs(q.x1 - at[0])))
            side = "right" if q.cx > at[0] else "left"
        else:
            under = [q for q in self.graph.platforms if q.x0 <= at[0] <= q.x1]
            if under:                                     # a floor here: step off onto its wider side
                q = under[0]
                side = "right" if q.x1 - at[0] > at[0] - q.x0 else "left"
        self.log(f"  stuck hanging on the rope at x={rope['x']:.1f} - jumping off to the {side}")
        self.n.leave_rope(side)
        self.settle(timeout=1.0)
        return True

    def calibrate_jumps(self):
        """Measure the jump variants (moves.py) and start planning with them."""
        phys = moves.calibrate(self.c, self, self.n.scale, log=self.log)
        if phys:
            self.phys = phys
            self.rebuild()
        return phys

    def untried(self, p):
        """Moves from platform p the bot has never tried (and isn't ruling out)."""
        return [(q, mv) for q, mv in self.graph.moves(p)
                if (p.id, q.id, mv[0]) not in self.world.edges
                and self.graph.cost(p, q, *mv) is not None
                and self.world.plats.get(q.id, {}).get("hint") != "avoid"]

    def escape(self, cur):
        """Nothing reachable to go to from here (e.g. dropped into a small pit whose only way
        out the map doesn't know yet): rather than stand still until the watchdog fires,
        try the moves out of this platform one by one - fewest failures first - and record
        how each goes. Returns False only when every move out was tried in the last minute."""
        now = time.time()
        held = getattr(self, "_escaping", None)
        if held and held[0] == cur.id and now < held[4]:
            # the move picked last tick isn't done yet (walking to its start takes a few ticks):
            # carry on with it, not a different one each tick
            q = self.graph.by_id.get(held[1])
            if q is not None:
                return self.execute(cur, q, held[2], held[3])
        self._escaping = None
        opts = []
        for q, (kind, x) in self.graph.moves(cur):
            if q.id == cur.id or self.world.plats.get(q.id, {}).get("hint") == "avoid"                     or self.failed.get(("escape", cur.id, q.id, kind), 0) > now:
                continue
            e = self.world.edges.get((cur.id, q.id, kind)) or {"ok": 0, "fail": 0}
            cost = self.graph.cost(cur, q, kind, x)
            opts.append((e["fail"] - e["ok"], 99 if cost is None else cost, q, kind, x))
        if not opts:
            if now > getattr(self, "_escape_note", 0):
                self._escape_note = now + 30
                self.log(f"stuck on platform {cur.id}: no known way out left to try")
            return False
        _, _, q, kind, x = min(opts, key=lambda o: o[:2])
        self.failed[("escape", cur.id, q.id, kind)] = now + 60
        self._escaping = (cur.id, q.id, kind, x, now + 12)
        self.log(f"nothing reachable from platform {cur.id} - trying a way out: {kind} -> {q.id} at x={x:.1f}")
        self.target_why = "getting out of here"
        return self.execute(cur, q, kind, x)

    def floor_group(self, start):
        return self.graph.floor_group(start, getattr(self, "spawn_on", None))

    def home_ids(self):
        h = getattr(self, "home", None)
        return set().union(*h["floors"]) if h else set()

    def on_home(self, plat):
        return bool(getattr(self, "stay_mode", False) and plat is not None and plat.id in self.home_ids())

    def same_home(self, a, b):
        """Stay mode: platforms a and b are pieces of the same chosen floor."""
        h = getattr(self, "home", None)
        if not getattr(self, "stay_mode", False) or not h or a is None or b is None:
            return False
        return any(a.id in f and b.id in f for f in h["floors"])

    def off_home(self, plat):
        """Stay mode, home floors known, and standing on a floor that isn't one of them
        (knocked down by a hit)."""
        return bool(getattr(self, "stay_mode", False) and getattr(self, "home", None)
                    and plat is not None and plat.id not in self.home_ids())

    def home_span(self, plat):
        """(x0, x1) of the chosen floor `plat` belongs to - all its pieces - or None."""
        h = getattr(self, "home", None)
        if not getattr(self, "stay_mode", False) or not h or plat is None:
            return None
        for f in h["floors"]:
            if plat.id in f:
                ps = [self.graph.by_id[i] for i in f if i in self.graph.by_id]
                return (min(q.x0 for q in ps), max(q.x1 for q in ps)) if ps else None
        return None

    def stay_step(self, p, cur, player_screen=None):
        """Stay mode: hold the chosen floor(s) - picked under Training > Floors, or the one we
        started on. Walk a floor end to end and back (the hunter fights everything met on the
        way), then on to the next chosen floor; knocked off -> route back."""
        h = self.ensure_home(cur)
        floors = h["floors"]
        if not floors or any(i not in self.graph.by_id for f in floors for i in f):
            self.home = None                               # map rebuilt: start again
            return False
        return self._stay_step(p, cur, h, player_screen)

    def ensure_home(self, cur):
        """Stay mode's floors for this map, picked now if not yet: the chosen ones or
        the floor `cur` we're on. The hunter calls this on its first tick - picked
        only once nothing was left to fight, a busy start floor left it unknown, and a knock
        down from there went unnoticed (it fought the floor below for good)."""
        key = self.n.layout.key
        h = getattr(self, "home", None)
        if (h is None or h["key"] != key) and cur is not None:
            picked = [i for i in (getattr(self, "stay_floors", None) or {}).get(key, ())
                      if i in self.graph.by_id]
            floors = []
            for i in picked or [cur.id]:
                g = self.floor_group(self.graph.by_id[i])
                if not any(g & f for f in floors):
                    floors.append(g)
            first = next((n for n, f in enumerate(floors) if cur.id in f), 0)
            h = self.home = {"key": key, "floors": floors, "i": first, "ends": 0, "since": time.time(),
                             "spent": 0.0, "looked": None, "going": None, "skip": None}
            for f in floors:
                ps = [self.graph.by_id[i] for i in f]
                self.log(f"stay mode: {'chosen' if picked else 'start'} floor - platform(s) "
                         f"{', '.join(str(i) for i in sorted(f))} (x {min(q.x0 for q in ps):.0f}-"
                         f"{max(q.x1 for q in ps):.0f})")
        return h

    def next_home(self, why):
        """Stay mode: on to the next chosen floor. False if there's only the one."""
        h = self.home
        n = len(h["floors"])
        if n < 2:
            return False
        i = (h["i"] + 1) % n
        if i == h["skip"] and n > 2:
            i = (i + 1) % n
        h.update(i=i, ends=0, since=time.time(), spent=0.0, skip=None, going=time.time())
        self.heading_x = None                  # (where the last trip was heading)
        self.log(f"stay mode: {why} - on to the next chosen floor")
        return True

    def home_turn(self, cur, now, most, busy=False):
        """Stay mode with several chosen floors: is it time for the next one? True from then
        until we're there (the hunter fights only what's in the way meanwhile). A floor used to
        be left only once nothing was left on it - but a busy one fills up faster than we clear
        it, also while we were already on the way out: 4 minutes on Northern Top's middle floor
        "heading to" the top left one, which looked as if it was never hunted (12-25). Now it's
        the next floor's turn after `most` s of looking at this one, at the latest.
        busy: there's something to fight on it, or a kill was just confirmed (the floor is left
        STAY_WAIT s after that)."""
        h = getattr(self, "home", None)
        if not getattr(self, "stay_mode", False) or not h or len(h["floors"]) < 2 or cur is None:
            return False
        mine = next((n for n, f in enumerate(h["floors"]) if cur.id in f), None)
        if mine is None:
            return False                       # knocked off them: off_home() has its own rule
        if mine != h["i"]:
            if h["going"] is not None and now - h["going"] <= STAY_LOST:
                return True
            if h["going"] is not None:
                self.log(f"stay mode: couldn't get to the next chosen floor in {STAY_LOST:.0f} s - "
                         f"staying on this one for now")
                h["skip"] = h["i"]
            h.update(i=mine, ends=0, since=now, spent=0.0)     # (or knocked onto another chosen floor)
        if busy or h["going"] is not None:
            h["since"] = now                   # (empty since now at the earliest; or just got here)
        h["going"] = None
        # (only time spent looking at this floor: not rests, or finding the way back to it)
        if h["looked"] is not None and 0 < now - h["looked"] < 1.0:
            h["spent"] += now - h["looked"]
        h["looked"] = now
        return h["spent"] > most and self.next_home(f"{most:.0f} s on this floor")

    def _stay_step(self, p, cur, h, player_screen=None):
        floors = h["floors"]
        mine = next((n for n, f in enumerate(floors) if cur.id in f), None)
        if mine is not None and mine != h["i"] and h.get("going") is None:
            h.update(i=mine, ends=0, since=time.time(), spent=0.0)   # knocked onto another chosen floor
        if mine is not None and mine == h["i"] and h["going"] is not None:
            h.update(going=None, since=time.time())
        plats = [self.graph.by_id[i] for i in floors[h["i"]]]
        if mine != h["i"]:
            costs = self.graph.costs_from(cur)
            back = min(plats, key=lambda q: costs.get(q.id, 1e9))
            self.target, self.target_why = back, "chosen floor (stay mode)"
            if self.sweep_to is not None or time.time() > getattr(self, "_home_note", 0):
                self._home_note = time.time() + 15
                self.log(f"{'off the chosen floors' if mine is None else 'next chosen floor'} "
                         f"(on platform {cur.id}) - heading to platform {back.id}")
            self.sweep_to = None
            if self.moves_to_target > MAX_MOVES:          # never give up on home: start counting again
                self.moves_to_target = 0
            r = self.go(cur, back)
            self.failed.pop(back.id, None)
            self.target = back
            return r
        self.target, self.target_why = cur, "chosen floor (stay mode)"
        self.moves_to_target = 0

        lo = min(q.x0 for q in plats) + 3.5
        hi = max(q.x1 for q in plats) - 3.5
        if hi <= lo:                                      # a tiny floor: stand and fight a while
            if time.time() - h["since"] > STAY_WAIT and self.next_home("small floor checked"):
                return True
            return False

        def stop_at(d):
            """Where to turn round going way d: as soon as the floor's end is on screen (the
            hunter only lets us walk when no monster is in view on this floor, so it's empty
            out there - walking on to the very end was time for nothing)."""
            end = hi if d > 0 else lo
            if self.n.scale and getattr(self, "view_w", 0) and player_screen is not None:
                room = (self.view_w - player_screen[0]) if d > 0 else player_screen[0]
                see = max(0.0, (room - SWEEP_SEEN_MARGIN) / self.n.scale)
                end = end - d * see
            return end
        d = getattr(self, "_stay_dir", 1)
        if (stop_at(1) - p[0]) <= 2 and (p[0] - stop_at(-1)) <= 2:
            # the whole floor is in view (and empty, or the hunter would be fighting): wait
            # here for respawns a while, then on to the next chosen floor
            if time.time() - h["since"] > STAY_WAIT and self.next_home("whole floor in view and empty"):
                return True
            self.c.release_all()
            time.sleep(0.3)
            return True
        end = stop_at(d)
        if (end - p[0]) * d <= 2:                         # this end is seen: turn round
            h["ends"] += 1
            if h["ends"] >= 2 and self.next_home("walked this floor both ways"):
                return True
            d = self._stay_dir = -d
            end = stop_at(d)
        self.sweep_to = end
        tick = getattr(self, "walk_tick", None)
        step = end - p[0] if tick is not None else max(-SWEEP_LEG, min(SWEEP_LEG, end - p[0]))
        before = p[0]
        self.c.move_to(p[0] + step, tol=1.0, timeout=2.0 + abs(step) * 0.3, on_tick=tick)
        now, on = self.here()
        if (now is None or abs(now[0] - before) < 0.5) and not getattr(self.c, "interrupted", False):
            self._stay_dir = -d                           # blocked (wall, edge): turn round
        return True

    def step(self, monster_plats=(), frame=None, player_screen=None):
        if frame is not None:
            self.view_w = frame.shape[1]
            x0, y0, x1, y1 = self.c.vision.minimap
            self.last_minimap = frame[y0:y1, x0:x1].copy()
            self.observe_ropes(frame, player_screen, self.n.pos())
        p, cur = self.here()
        if p is None:
            return False
        if self.n.on_climbable(p) is not None and not any(
                q.x0 - 0.5 <= p[0] <= q.x1 + 0.5 and abs(q.level_at(p[0]) - p[1]) <= 1.0
                for q in self.graph.platforms):
            # (standing on a floor by the rope's top isn't hanging: 30091 on Excavation Site I
            # slopes down to where its rope tops out - the dot there is within 1 px of the floor)
            return self.off_rope(p)
        if cur is None:
            # not on any known platform: mid-air, on a rope/ladder the map doesn't know, or on
            # a floor the minimap doesn't draw. Settle; hold Up in case it's a ladder; then take
            # a step so a floor gets learned (it needs sideways walking to count).
            self.settle(timeout=1.0)
            p, cur = self.here()
            if cur is None and p is not None:
                self.log(f"not on any known platform at ({p[0]:.1f},{p[1]:.1f}) - holding Up, then stepping")
                top = self.n._climb_until_stop()
                if top and p[1] - top[1] >= 4:
                    self.n.layout.add_climbable(p[0], p[1], top[1])
                    self.log(f"  it was a rope/ladder: learned it at x={p[0]:.1f}")
                    self.rebuild()
                self.settle(timeout=1.0)
                p = self.n.pos() or p
                # step toward the nearest platform at about this height (away from walls)
                near = [q for q in self.graph.platforms if abs(q.level_at(p[0]) - p[1]) <= 2]
                step = 1.5
                if near:
                    q = min(near, key=lambda q: min(abs(q.x0 - p[0]), abs(q.x1 - p[0])))
                    step = 1.5 if q.cx > p[0] else -1.5
                for s in (step, -step):
                    before = self.n.pos()
                    self.c.move_to(p[0] + s, tol=0.4, timeout=1.5)
                    self.settle(timeout=1.0)
                    now = self.n.pos()
                    if before and now and abs(now[0] - before[0]) >= 0.8:
                        if abs(now[1] - before[1]) <= 0.3:
                            # walked sideways at a steady height: that's floor (move_to doesn't
                            # feed observe(), so the map never saw this walk on its own)
                            self.world.learn_walked(before[0], now[0], now[1])
                            self.rebuild()
                        break
                p, cur = self.here()
            if cur is None:
                return False
        self.draw()
        if getattr(self, "stay_mode", False):
            return self.stay_step(p, cur, player_screen)
        costs = self.graph.costs_from(cur)
        # an untried rope starting right here: cheap to check and may open up the map
        for c in self.n.layout.climbables:
            if not c.get("verified") and not c.get("dead") and cur.contains(c["x"], c["bottom"], tol=3) \
                    and self.failed.get(("rope", c["x"]), 0) <= time.time():
                return self.explore_rope(cur, c, cur)
        if self.target is not None and self.target.id == cur.id:
            # arrived: sweep to the far end so the whole platform has been on screen - in
            # short legs, so the hunter checks HP and fights between them (one long walk
            # across a big floor took 24 s of hits without reacting)
            if self.sweep_to is None and not cur.confirmed:
                # a new platform: stand still long enough for it to count as stood on (it
                # takes ~0.5 s of a steady dot) - moving straight on left 23/24 "never stood
                # on", so the bot kept coming back to them
                self.c.release_all()
                self.settle(timeout=1.2)
                self.confirm_here()
                p, cur = self.here()
                if cur is None or cur.id != self.target.id:
                    return True                       # slid off: carry on next tick
            if self.sweep_to is None and cur.confirmed and self.world.fixed and                     not getattr(self, "clear_mode", False):     # (clear mode: walk the floor first)
                # a known floor and no monster left in view (the hunter only hands over then):
                # on to the next floor - sweeping to the far end, then fighting whatever had
                # respawned meanwhile, then sweeping back kept it on one floor for minutes
                self.log(f"  platform {cur.id}: clear - on to the next one")
                self.sweep_to = p[0]              # (nothing to sweep: picks the next floor below)
            if self.sweep_to is None:
                self.sweep_to = cur.x0 + 3.5 if p[0] - cur.x0 > cur.x1 - p[0] else cur.x1 - 3.5   # (walks overshoot 1-2 px)
                if self.lap_mode:
                    # not always to the very end: somewhere in the far part of the floor, and now
                    # and then a short stop first - the same walk every lap is easy to spot
                    far = self.sweep_to
                    self.sweep_to = far + (p[0] - far) * random.uniform(0.0, 0.45)
                self.log(f"arrived on platform {cur.id}: sweeping to x={self.sweep_to:.1f}")
                self.moves_to_target = 0      # (counting on from here gave up on the floor it was on)
            # the hunter only lets us walk when no monster is in view on this floor: once the
            # rest of the floor is on screen too, it's empty - move on instead of walking to
            # the end of it
            # (the camera stops at the map's edges, so measure from where we are on screen)
            seen = False
            if self.n.scale and getattr(self, "view_w", 0) and player_screen is not None:
                room = self.view_w - player_screen[0] if self.sweep_to > p[0] else player_screen[0]
                seen = abs(self.sweep_to - p[0]) * self.n.scale <= room - SWEEP_SEEN_MARGIN
            if seen and abs(p[0] - self.sweep_to) > 2:
                self.log(f"  platform {cur.id}: the rest of it is on screen and empty - moving on")
                self.sweep_to = p[0]
            if abs(p[0] - self.sweep_to) > 2:
                step = max(-SWEEP_LEG, min(SWEEP_LEG, self.sweep_to - p[0]))
                tick = getattr(self, "walk_tick", None)
                if tick is not None:
                    step = self.sweep_to - p[0]       # one walk, looking as it goes
                before = p[0]
                self.c.move_to(p[0] + step, tol=1.0, timeout=2.0 + abs(step) * 0.3, on_tick=tick)
                now = self.n.pos()
                if now is None or abs(now[0] - before) < 0.5:        # blocked: done sweeping
                    if self.rounds is not None:
                        if getattr(self.c, "interrupted", False):
                            return True              # (stopped to fight, not blocked: it goes on after)
                        self.swept.add(cur.id)
                    self.target, self.sweep_to = None, None
                return True
            self.target, self.sweep_to = None, None
            if self.rounds is not None:
                self.swept.add(cur.id)
        mob_ids = {m.id for m in monster_plats}
        exploring = (self.target_why or "").startswith("never stood there")
        held = time.time() - getattr(self, "target_since", 0)
        if (self.target is not None and mob_ids and self.target.id not in mob_ids and not exploring
                and self.rounds is None and held > TARGET_COMMIT):
            # monsters turned up somewhere else: switch only if they're much closer, or we've
            # been after this target a while (switching on every sighting made it flip-flop
            # between platforms, climbing up and down the same rope)
            near = min((costs[i] for i in mob_ids if i in costs), default=None)
            mine = costs.get(self.target.id)
            if near is not None and (mine is None or near < 0.5 * mine):
                self.target = None
        if self.target is None or self.target.id not in costs:
            self.target, why = self.choose(cur, monster_plats, costs)
            self.target_since = time.time()
            if self.round_over:
                return False
            if self.target is None:
                ropes = self.rope_frontier(cur, costs)
                if ropes:
                    _, rope, base = ropes[0]
                    self.log(f"next: the unclimbed rope at x={rope['x']:.1f} (platform {base.id})")
                    return self.explore_rope(cur, rope, base)
                self.target, why = self.patrol(cur, costs, stale_only=True)
                if self.target is None and time.time() > self.next_discover:
                    self.next_discover = time.time() + 60
                    if self.discover(cur, costs):
                        return True
                if self.target is None:
                    self.target, why = self.patrol(cur, costs, stale_only=False)
                held = {k: v for k, v in self.failed.items()
                        if not isinstance(k, tuple) and v > time.time()}
                if self.target is None and held:
                    # the only floors left were set aside a moment ago: try them again rather
                    # than scramble for a way out of a floor that has ways out
                    for k in held:
                        self.failed.pop(k, None)
                    self.target, why = self.patrol(cur, costs, stale_only=False)
                    if self.target is None:
                        self.failed.update(held)
                    else:
                        why = "the other floors were set aside - trying again"
                if self.target is None:
                    return self.escape(cur)
            self.moves_to_target, self.sweep_to, self.target_why = 0, None, why
            self.target_since = time.time()
            t = self.target
            if t.id == cur.id:
                # staying: walk this floor for its respawns (next tick's arrival step sweeps
                # it) - routing to the floor we're on found no way and re-planned every tick
                if time.time() > getattr(self, "_stay_note", 0):
                    self._stay_note = time.time() + 30
                    self.log(f"staying on platform {t.id}: {why}")
                return True
            self.log(f"heading to platform {t.id} (x {t.x0:.0f}-{t.x1:.0f}, level {t.level:.1f}): {why}")
        return self.go(cur, self.target)

    # ---- picture of what the bot believes ------------------------------------------------------
    def draw(self, every=4.0):
        if time.time() < self.next_draw:
            return
        self.next_draw = time.time() + every
        try:
            img = self.render()
            LIVE_MAP.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(LIVE_MAP), img)
            # for the map UI (ui.py): the raw minimap and where we are / what we're doing
            cv2.imwrite(str(LIVE_MAP.parent / "live_minimap.png"),
                        cv2.cvtColor(self.last_minimap, cv2.COLOR_RGB2BGR))
            p = self.n.pos()
            (LIVE_MAP.parent / "live.json").write_text(json.dumps({
                "key": self.n.layout.key, "time": time.time(),
                "pos": [round(p[0], 2), round(p[1], 2)] if p else None,
                "target": self.target.id if self.target is not None else None,
                "target_why": self.target_why, "dot_offset": mapgraph.DOT_ABOVE_SURFACE,
                "lap": (getattr(self, "lap_order", None) or []) if self.lap_mode else [],
                "lap_left": list(getattr(self, "lap", None) or []) if self.lap_mode else [],
                "wz_id": (self.n.wz or {}).get("id"), "wz_name": (self.n.wz or {}).get("name")}))
        except Exception as e:                    # never let the picture break the bot
            self.log(f"(live map not drawn: {e})")

    def render(self, S=6):
        mm = self.last_minimap
        img = cv2.resize(cv2.cvtColor(mm, cv2.COLOR_RGB2BGR), None, fx=S, fy=S,
                         interpolation=cv2.INTER_NEAREST)
        img = (img * 0.45).astype(np.uint8)
        dot = mapgraph.DOT_ABOVE_SURFACE
        for d in self.world.plats.values():
            y = int((d["level"] + dot) * S)
            if d.get("dead"):
                col = (0, 0, 200)
            elif d["confirmed"]:
                col = (0, 230, 0)
            else:
                col = (170, 170, 170)
            cv2.line(img, (int(d["x0"] * S), y), (int(d["x1"] * S), y), col, 3)
            cv2.putText(img, str(d["id"]), (int(d["x0"] * S), y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        for c in self.n.layout.climbables:
            if c.get("dead"):
                continue
            col = (0, 255, 255) if c.get("verified") else (0, 140, 140)
            cv2.line(img, (int(c["x"] * S), int((c["bottom"] + dot) * S)),
                     (int(c["x"] * S), int((c["top"] + dot) * S)), col, 2)
        for (a, b, kind), e in self.world.edges.items():
            pa, pb = self.graph.by_id.get(a), self.graph.by_id.get(b)
            if not (pa and pb) or not e["ok"]:
                continue
            cv2.arrowedLine(img, (int(e["x"] * S), int((pa.level + dot) * S)),
                            (int(pb.cx * S), int((pb.level + dot) * S)), (255, 255, 255), 1, tipLength=0.04)
        if self.target is not None:
            t = self.target
            cv2.rectangle(img, (int(t.x0 * S) - 4, int((t.level + dot) * S) - 10),
                          (int(t.x1 * S) + 4, int((t.level + dot) * S) + 6), (255, 0, 255), 2)
        p = self.n.pos()
        if p:
            cv2.circle(img, (int(p[0] * S), int(p[1] * S)), 7, (0, 0, 255), 2)
        h = img.shape[0]
        legend = ["green: stood on   grey: minimap guess   red: not real",
                  "white arrows: moves that worked   yellow: ropes   pink box: target"]
        img = cv2.copyMakeBorder(img, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        for i, s in enumerate(legend):
            cv2.putText(img, s, (6, h + 15 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        return img
