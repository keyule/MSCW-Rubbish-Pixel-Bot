"""The bot's learned map of one MapleStory map: platforms and the moves between them.

The minimap is only a first guess. Grass on the minimap can be a tree top, and real floors
(bridges, dirt, wood) may not be drawn as grass at all. So the map is corrected from what the
character actually does:

  platforms  every spot where the character stands (dot steady, not hanging on a rope)
             confirms a platform, measures its real height, and widens it to cover that spot.
             Walking from one platform onto another at the same height merges them (bridges).
             A minimap platform the bot keeps failing to reach is dropped (tree tops etc).
  moves      every move tried is recorded as (from platform, to platform, kind, x) with
             success / failure counts. Moves that worked are preferred; failures make a move
             dearer but never rule it out, and wear off over time (fresh_fails). If a move lands somewhere unexpected, that
             landing is recorded as a move that works.

Everything is saved per map in layouts/<map>_world.json, so each run starts from what
earlier runs learned. Heights here are player-dot y on the minimap ("levels").
"""
import heapq
import time
from pathlib import Path

import numpy as np

import files
import game_physics
import mapgraph
from mapgraph import MapGraph, Platform

LAYOUTS = Path(__file__).resolve().parents[1] / "layouts"

# rough time cost (seconds) of each kind of move; walking adds distance on top
BASE_COST = {"walk": 0.4, "jump_left": 1.5, "jump_right": 1.5, "jump_up": 1.5, "climb": 3.0,
             "descend": 2.0, "drop": 1.5, "walk_off": 1.5, "ropechain": 4.0,
             "portal": 2.0}          # a portal to elsewhere on the same map (stand on it, Up)
ROPEJUMP_COST = 3.5      # jump at a hanging rope, grab it, climb
ROPE_SPEED = 106.0       # screen px/s along a rope
ROPE_TOP_CLEAR = 3.0     # minimap px: drops land at least this far from the top of a rope (lining up is good to 1.5)
DROP_MAX = 800           # screen px: drops this far down nearly always work, from 900 on none of 6 did
GIVE_UP_TRIES = 3        # unconfirmed platform not reached in this many attempts: not real


def _lvl_at(d, x):
    if d.get("profile"):
        xs = [a for a, _ in d["profile"]]
        ys = [b for _, b in d["profile"]]
        return float(np.interp(x, xs, ys))
    return d["level"]


class WorldMap:
    # per-platform things learned while hunting, kept across runs on a fixed (game data) map
    KEEP = ("mob_seen", "hurt", "seen", "unseen", "last_mob", "yield_k", "yield_t")

    # Ropes hanging higher than this (minimap px) above the floor aren't planned from it unless
    # that climb has worked before (a jump lifts us ~5; ropes up to 6.4 up are caught, of those
    # over 8 up none ever was). It was only on in the hunting loop: on a trip the bot jumped at a
    # rope 8.2 up on The Field West of Amherst until the monsters there killed it (12-24).
    max_reach = 7.5

    def __init__(self, key, minimap_platforms, log=print, fixed=None, read_only=False):
        """fixed = the map's real floors from the game data (Platforms whose ids are foothold
        ids): then the floors are exactly those, never added to, merged, split or dropped -
        only which moves work between them (and monsters / damage per floor) is learned.
        read_only: just looking (the window's floor picker), the file is the bot's to write."""
        self.path = LAYOUTS / f"{key}_world.json"
        self.read_only = read_only
        self.fixed = fixed is not None
        if self.fixed:
            self._init_fixed(fixed, log)
            return
        self.log = log
        self.plats = {}          # id -> {"id","x0","x1","level","profile","confirmed","dead","tries"}
        self.edges = {}          # (a, b, kind) -> {"x", "ok", "fail"}
        self.next_id = 0
        self.hist = []           # recent (time, x, y) dot samples
        self._visits = {}        # platform id -> last time stood on (this run)
        self.dirty = False
        self.last_save = 0
        self.holes = []          # [{"x0","x1","level"}]: gaps in a floor - never merge across
        d = files.learned(self.path)
        self.next_id = d.get("next_id", 0)
        self.holes = d.get("holes", [])
        for p in d.get("platforms", []):
            self.plats[p["id"]] = p
        self._read_edges(d)
        self._despike()
        self._absorb_contained()
        added = self.merge_minimap(minimap_platforms)
        n_conf = sum(1 for p in self.plats.values() if p["confirmed"] and not p.get("dead"))
        self.log(f"world map: {len(self.live())} platforms ({n_conf} stood on), "
                 f"{sum(1 for e in self.edges.values() if e['ok'])} proven moves"
                 + (f", {added} new from the minimap" if added else ""))

    def _init_fixed(self, fixed, log):
        self.log = log
        self.plats, self.edges, self.hist, self._visits = {}, {}, [], {}
        self.holes, self.dirty, self.last_save = [], False, 0
        d = files.learned(self.path)
        old = {p["id"]: p for p in d.get("platforms", [])}
        self._read_edges(d)
        dot = mapgraph.DOT_ABOVE_SURFACE
        for p in fixed:
            d = {"id": p.id, "x0": round(p.x0, 1), "x1": round(p.x1, 1), "level": round(p.level, 2),
                 "profile": [[round(a, 1), round(b - dot, 2)] for a, b in p.profile],
                 "confirmed": True, "dead": False, "tries": 0, "source": "wz", "wz": True}
            for k in self.KEEP:
                if k in old.get(p.id, {}):
                    d[k] = old[p.id][k]
            self.plats[p.id] = d
        self.edges = {k: v for k, v in self.edges.items() if k[0] in self.plats and k[1] in self.plats}
        self.next_id = max(self.plats, default=0) + 1
        self.dirty = True
        self.save(force=True)
        self.log(f"world map: {len(self.plats)} floors from the game data (fixed), "
                 f"{sum(1 for e in self.edges.values() if e['ok'])} proven moves")

    # ---- storage ---------------------------------------------------------------------
    def _read_edges(self, d):
        for e in d.get("edges", []):
            self.edges[(e["a"], e["b"], e["kind"])] = {"x": e["x"], "ok": e["ok"], "fail": e["fail"], **({"t": e["t"]} if "t" in e else {})}

    def save(self, force=False):
        if self.read_only or not (self.dirty or force) or (not force and time.time() - self.last_save < 5):
            return
        LAYOUTS.mkdir(exist_ok=True)
        self.last_save = time.time()
        try:
            files.write_json(self.path, {
                "next_id": self.next_id,
                "holes": self.holes,
                "platforms": list(self.plats.values()),
                "edges": [{"a": a, "b": b, "kind": k, **v} for (a, b, k), v in self.edges.items()],
            })
        except OSError as e:                         # (locked for now: still dirty, so it's tried again)
            self.log(f"[map] couldn't save {self.path.name}: {e}")
            self.dirty = True
            return
        self.dirty = False

    def _new(self, x0, x1, level, profile=(), confirmed=False, source="minimap"):
        d = {"id": self.next_id, "x0": round(x0, 1), "x1": round(x1, 1), "level": round(level, 2),
             "profile": [[round(a, 1), round(b, 2)] for a, b in profile], "confirmed": confirmed,
             "dead": False, "tries": 0, "source": source}
        self.plats[d["id"]] = d
        self.next_id += 1
        self.dirty = True
        return d

    def merge_minimap(self, mm_plats):
        """Add minimap platforms we don't already know (a fresh map, or new grass seen)."""
        added = 0
        for p in mm_plats:
            prof = [(x, sy - mapgraph.DOT_ABOVE_SURFACE) for x, sy in p.profile] if p.profile else []
            known = any(min(d["x1"], p.x1) - max(d["x0"], p.x0) >= -1
                        and abs(_lvl_at(d, min(max(p.cx, d["x0"]), d["x1"])) - p.level) <= 3
                        for d in self.plats.values())
            if not known:
                self._new(p.x0, p.x1, p.level, prof)
                added += 1
        return added

    def live(self):
        return [d for d in self.plats.values() if not d.get("dead")]

    # ---- learning platforms from what the detector sees on screen ----------------------
    SEEN_NEEDED = 3            # sightings (on separate frames) before a seen platform is added

    def saw_platform(self, x0, x1, level, clipped, now=None):
        """The detector saw a platform top on screen at minimap x0..x1, height `level` (dot
        coordinates). Known platforms (or dead ones: a seen box over a platform the bot found
        isn't real doesn't revive it) just count the sighting. Unknown ones become candidates;
        seen on SEEN_NEEDED separate frames they're added as unconfirmed platforms ("seen"),
        which the explorer then goes to stand on. Returns the new platform, if one was added."""
        if self.fixed:
            return None
        now = now or time.time()
        cx = (x0 + x1) / 2
        for d in self.plats.values():
            overlap = min(d["x1"], x1) - max(d["x0"], x0)
            if overlap >= -1 and abs(_lvl_at(d, min(max(cx, d["x0"]), d["x1"])) - level) <= 2.5:
                if not d.get("dead"):
                    d["seen"] = d.get("seen", 0) + 1
                return None
        cand = getattr(self, "_seen_cand", None)
        if cand is None:
            cand = self._seen_cand = []
        for c in cand:
            if abs(c["level"] - level) <= 1.5 and min(c["x1"], x1) - max(c["x0"], x0) >= -1:
                if now - c["last"] < 0.4:
                    return None                 # same frame burst: count separate looks only
                c["n"] += 1
                c["last"] = now
                c["level"] = (c["level"] * (c["n"] - 1) + level) / c["n"]
                if not clipped:                 # boxes cut off at the screen edge are partial
                    c["x0"], c["x1"] = min(c["x0"], x0), max(c["x1"], x1)
                if c["n"] >= self.SEEN_NEEDED and c["x1"] - c["x0"] >= 2:
                    cand.remove(c)
                    d = self._new(c["x0"], c["x1"], c["level"], source="seen")
                    self.log(f"[map] new platform {d['id']} seen on screen: x={d['x0']:.0f}-{d['x1']:.0f}, "
                             f"level {d['level']:.1f} (not stood on yet)")
                    return d
                return None
        cand.append({"x0": x0, "x1": x1, "level": level, "n": 1, "last": now})
        del cand[:-40]
        return None

    # ---- learning platforms from where the character stands --------------------------
    def find(self, x, y, tol=1.5, confirmed=None):
        hits = [d for d in self.live()
                if d["x0"] - 1.5 <= x <= d["x1"] + 1.5 and abs(_lvl_at(d, x) - y) <= tol
                and (confirmed is None or d["confirmed"] == confirmed)]
        return min(hits, key=lambda d: abs(_lvl_at(d, x) - y)) if hits else None

    def observe(self, pos, on_rope=False, now=None):
        """Feed every dot position. Returns the platform stood on, if the dot shows standing."""
        if pos is None:
            return None
        now = now or time.time()
        x, y = pos
        self.hist.append((now, x, y))
        self.hist = [h for h in self.hist if now - h[0] <= 1.5]
        recent = [h for h in self.hist if now - h[0] <= 0.5]
        # (0.5 s and 4+ samples: at the top of a jump the dot also holds still for a moment)
        if on_rope or len(recent) < 4 or now - recent[0][0] < 0.4:
            return None
        if self.fixed:
            if max(h[2] for h in recent) - min(h[2] for h in recent) > 0.3 and not self._on_slope(recent):
                return None                     # jumping, falling, climbing
            return self.find(x, y, tol=2.5)
        if max(h[2] for h in recent) - min(h[2] for h in recent) > 0.3:
            # height changing: jumping, falling, climbing... or walking up/down a slope, which
            # is gentle, steady and one-directional, with sideways movement
            if not self._on_slope(recent):
                return None
            d = self.find(x, y, tol=1.5) or min(
                [o for o in self.live() if o["confirmed"] and o["x0"] - 3 <= x <= o["x1"] + 3
                 and abs(_lvl_at(o, min(max(x, o["x0"]), o["x1"])) - y) <= 2.0],
                key=lambda o: abs(_lvl_at(o, min(max(x, o["x0"]), o["x1"])) - y), default=None)
            if d is None:
                return None                     # a slope we can't tie to a known floor yet
            return self._stand(d, x, y)
        d = self.find(x, y, tol=1.5)
        if d is None:
            d = self.find(x, y, tol=3.5, confirmed=False)
        if d is not None and not d["confirmed"]:
            # first time standing on a minimap guess: this is its real height
            dy = y - _lvl_at(d, x)
            d["level"] = round(d["level"] + dy, 2)
            d["profile"] = [[a, round(b + dy, 2)] for a, b in d["profile"]]
        if d is None:
            # standing just past the end of a floor we've stood on, at the same height: the
            # floor is longer than we knew (bridges, floors the minimap doesn't draw)
            near = [o for o in self.live() if o["confirmed"]
                    and o["x0"] - 5 <= x <= o["x1"] + 5 and abs(_lvl_at(o, x) - y) <= 0.6]
            if near:
                d = min(near, key=lambda o: min(abs(o["x0"] - x), abs(o["x1"] - x)))
        if d is None:
            flat = [h for h in self.hist if now - h[0] <= 1.2]
            ys = [h[2] for h in flat]
            if max(ys) - min(ys) > 0.4:
                return None
            # only walking sideways at a steady height proves a floor: hanging still on a
            # rope/ladder the map doesn't know about looks just like standing
            if max(h[1] for h in flat) - min(h[1] for h in flat) < 0.8:
                return None
            d = self._new(x - 1.5, x + 1.5, y, confirmed=True, source="stood")
            self.log(f"[map] new platform {d['id']} where we're standing: x={x:.1f}, level {y:.1f}"
                     " (not on the minimap)")
        return self._stand(d, x, y)

    def learn_walked(self, xa, xb, y):
        """We walked from xa to xb at a steady height y (checked by the caller after settling):
        that's floor. Extend the platform it touches, or start a new one."""
        if self.fixed:
            return self.find(xb, y, tol=2.5)
        lo, hi = min(xa, xb), max(xa, xb)
        d = self.find(xb, y, tol=1.5)
        if d is None:
            near = [o for o in self.live() if o["confirmed"]
                    and o["x0"] - 5 <= xb <= o["x1"] + 5 and abs(_lvl_at(o, xb) - y) <= 0.6]
            d = min(near, key=lambda o: min(abs(o["x0"] - xb), abs(o["x1"] - xb)), default=None)
        if d is None:
            d = self._new(lo - 1, hi + 1, y, confirmed=True, source="stood")
            self.log(f"[map] new platform {d['id']} where we walked: x={lo:.1f}-{hi:.1f}, level {y:.1f}"
                     " (not on the minimap)")
        self._stand(d, xa, y)
        return self._stand(self.find(xb, y, tol=1.5) or d, xb, y)

    @staticmethod
    def _on_slope(samples):
        """Walking up or down a slope: moving sideways, height changing gently (no steeper
        than 1:1), steadily and in one direction. Jumps and falls are steeper and reverse."""
        xs = [h[1] for h in samples]
        ys = [h[2] for h in samples]
        dx, dy = xs[-1] - xs[0], ys[-1] - ys[0]
        if abs(dx) < 1.0 or abs(dy) > abs(dx):
            return False
        steps = [b - a for a, b in zip(ys, ys[1:])]
        if any(abs(s) > 0.7 for s in steps):
            return False
        return all(s >= -0.05 for s in steps) or all(s <= 0.05 for s in steps)

    def _stand(self, d, x, y):
        """We're standing on platform d at (x, y): confirm it, learn its shape and extent."""
        if not d["confirmed"]:
            d["confirmed"] = True
            self.log(f"[map] platform {d['id']} confirmed by standing on it (level {y:.1f})")
        # learn the floor's shape: slopes. A spot where we stand at a different height than the
        # shape says becomes a point of the profile, so floors joined by a slope line up (and
        # get merged) instead of looking like separate platforms with a step between them.
        if abs(y - _lvl_at(d, x)) > 0.3:
            prof = d["profile"] or [[d["x0"], d["level"]], [d["x1"], d["level"]]]
            prof = [pt for pt in prof if abs(pt[0] - x) > 0.6] + [[round(x, 1), round(y, 2)]]
            d["profile"] = sorted(prof)
            d = self._merge_neighbours(d)
        if (x - 1 < d["x0"] or x + 1 > d["x1"]) and not self.crosses_hole(
                d["level"], min(d["x0"], x - 1), max(d["x1"], x + 1)):
            d["x0"], d["x1"] = round(min(d["x0"], x - 1), 1), round(max(d["x1"], x + 1), 1)
            if d["profile"]:
                d["profile"] = sorted(d["profile"] + [[round(x, 1), round(y, 2)]])
            d = self._merge_neighbours(d)
        d["tries"] = 0
        self.dirty = True
        return d

    def _merge_neighbours(self, d):
        for o in list(self.live()):
            if o is d:
                continue
            gap = max(o["x0"] - d["x1"], d["x0"] - o["x1"])
            if gap > 1.0:
                continue
            edge = d["x1"] if o["x0"] >= d["x1"] - 1 else d["x0"]
            if abs(_lvl_at(o, edge) - _lvl_at(d, edge)) > 1.2:
                continue
            if self.crosses_hole(d["level"], min(d["x0"], o["x0"]), max(d["x1"], o["x1"])):
                continue                       # two floors either side of a known hole
            # walked from d onto o at the same height: one platform (seam, bridge)
            d["x0"], d["x1"] = min(d["x0"], o["x0"]), max(d["x1"], o["x1"])
            if d["profile"] or o["profile"]:
                d["profile"] = sorted((d["profile"] or [[d["x0"], d["level"]], [d["x1"], d["level"]]])
                                      + (o["profile"] or [[o["x0"], o["level"]], [o["x1"], o["level"]]]))
            del self.plats[o["id"]]
            self.edges = {(d["id"] if a == o["id"] else a, d["id"] if b == o["id"] else b, k): v
                          for (a, b, k), v in self.edges.items()}
            self.edges = {k: v for k, v in self.edges.items() if k[0] != k[1]}
            self.log(f"[map] platforms {d['id']} and {o['id']} are one floor - merged")
            self.dirty = True
        return d

    def _despike(self):
        """Drop lone profile points that stick out of an otherwise level floor (a reading taken
        mid-climb or mid-jump): HHG II's floor 23 had one point 2 px up at x=109.5, which made
        the floor look lower there than a sliver lying on it."""
        for d in self.live():
            pr = d.get("profile") or []
            if len(pr) < 3:
                continue
            keep = [pr[0]]
            for a, b, c in zip(pr, pr[1:], pr[2:]):
                if abs(a[1] - c[1]) <= 0.6 and abs(b[1] - a[1]) > 1.2 and abs(b[1] - c[1]) > 1.2:
                    self.dirty = True
                    continue                          # b is a spike between two level points
                keep.append(b)
            keep.append(pr[-1])
            d["profile"] = keep

    def _absorb_contained(self):
        """A stood-on sliver lying wholly inside a wider floor at the same height is that floor
        (HHG II's platform 64, x 108-111 inside floor 23, x 64-137): the bot was told it stood
        on the sliver, tried to "walk" onto the floor it was already on, and got stuck there 3
        times in 30 min. Fold it into the floor, moving its learned moves over."""
        for o in sorted(self.live(), key=lambda d: d["x1"] - d["x0"]):
            for d in self.live():
                if d is o or d["x1"] - d["x0"] <= o["x1"] - o["x0"]:
                    continue
                if not (d["x0"] - 0.5 <= o["x0"] and o["x1"] <= d["x1"] + 0.5):
                    continue
                mid = (o["x0"] + o["x1"]) / 2
                if not o.get("confirmed") or (abs(_lvl_at(d, mid) - _lvl_at(o, mid)) > 1.2
                                              and abs(d["level"] - o["level"]) > 1.2):
                    continue
                if self.crosses_hole(d["level"], o["x0"] - 1, o["x1"] + 1):
                    continue
                del self.plats[o["id"]]
                moved = {}
                for (a, b, k), v in self.edges.items():
                    key = (d["id"] if a == o["id"] else a, d["id"] if b == o["id"] else b, k)
                    if key[0] == key[1]:
                        continue
                    if key in moved:                   # keep the better record
                        w = moved[key]
                        if v["ok"] - v["fail"] <= w["ok"] - w["fail"]:
                            continue
                    moved[key] = v
                self.edges = moved
                d["mob_seen"] = d.get("mob_seen", 0) + o.get("mob_seen", 0)
                self.log(f"[map] platform {o['id']} (x {o['x0']:.0f}-{o['x1']:.0f}) lies inside floor "
                         f"{d['id']} at the same height - merged into it")
                self.dirty = True
                break

    # ---- holes: gaps inside what looked like one floor -------------------------------------
    def crosses_hole(self, level, x0, x1):
        """Does the floor x0..x1 reach into a known hole (by more than half a px)?"""
        return any(abs(h["level"] - level) <= 1.5 and min(x1, h["x1"]) - max(x0, h["x0"]) > 0.5
                   for h in self.holes)

    def split(self, pid, hx0, hx1, why=""):
        """Platform pid has a hole at hx0..hx1: keep the left part as pid, make the right part a
        new platform, and move learned moves over by where they start."""
        if self.fixed:
            return None
        d = self.plats.get(pid)
        if d is None or not (d["x0"] < hx0 < hx1 < d["x1"]):
            return None
        self.holes.append({"x0": round(hx0, 1), "x1": round(hx1, 1), "level": d["level"]})
        prof = d.get("profile") or []
        right = self._new(hx1, d["x1"], d["level"], [pt for pt in prof if pt[0] >= hx1],
                          confirmed=d["confirmed"], source=d.get("source", "minimap"))
        d["x1"] = round(hx0, 1)
        d["profile"] = [pt for pt in prof if pt[0] <= hx0]
        moved = {}
        for (a, b, k), v in self.edges.items():
            a2 = right["id"] if a == pid and v["x"] >= hx1 else a
            b2 = right["id"] if b == pid and v["x"] >= hx1 else b
            moved[(a2, b2, k)] = v
        self.edges = {k: v for k, v in moved.items() if k[0] != k[1]}
        self.log(f"[map] hole in platform {pid} at x={hx0:.0f}-{hx1:.0f}{why}: split off "
                 f"platform {right['id']} (x {right['x0']:.0f}-{right['x1']:.0f})")
        self.dirty = True
        return right

    # ---- learning moves ----------------------------------------------------------------
    def record(self, a, b, kind, x, ok):
        if a == b:
            return None
        da, db = self.plats.get(a), self.plats.get(b)
        if ok and kind == "walk" and da and db and db["level"] > da["level"] + 3                 and da["x0"] + 2 < x < da["x1"] - 2:
            # walking along a floor dropped us onto a lower one from its middle: there's a
            # hole there (seen when the bottom of a rope made two floors look like one)
            self.split(a, x - 1.0, x + 2.0, " (walked into it and fell)")
        e = self.edges.setdefault((a, b, kind), {"x": round(x, 1), "ok": 0, "fail": 0})
        if ok:
            e["ok"] += 1
            if kind not in ("climb", "descend") and not kind.startswith("leap_"):
                # (ropes don't move: keep the rope's x. Measured jumps: keep the planned
                # take-off spot - see Graph.moves)
                e["x"] = round(x, 1)
        else:
            e["fail"] += 1
            e["t"] = round(time.time())      # last failure: failures wear off (fresh_fails)
        self.dirty = True
        return e

    FORGIVE = 600   # s: each failure this old is forgiven (a monster knocking us off a rope
                    # or ledge isn't the move's fault, and a hit isn't always seen in HP)

    def fresh_fails(self, e):
        """Failures still held against a move: one is forgiven per FORGIVE s since the last
        one. Old saves without a time keep at most one."""
        f = e["fail"]
        if not f:
            return 0
        t = e.get("t")
        if t is None:
            return min(f, 1)
        return max(0, f - int((time.time() - t) / self.FORGIVE))

    def failed_target(self, pid):
        """A trip to this platform didn't arrive. Unconfirmed ones are dropped after a few."""
        if self.fixed:
            return
        d = self.plats.get(pid)
        if not d or d["confirmed"]:
            return
        d["tries"] = d.get("tries", 0) + 1
        if d["tries"] >= GIVE_UP_TRIES:      # (a game-data floor gets another chance next run)
            d["dead"] = True
            self.log(f"[map] platform {pid} (x {d['x0']:.0f}-{d['x1']:.0f}, level {d['level']:.1f}) "
                     f"never reached in {GIVE_UP_TRIES} tries - treating it as not a real platform")
        self.dirty = True

    # ---- planning ------------------------------------------------------------------------
    def graph(self, climbables, phys=None, scale=None):
        return Graph(self, climbables, phys, scale)


class Graph:
    """Planning view of a WorldMap: guessed moves (from platform shapes) plus learned ones,
    routed by expected time, with proven moves preferred and failed guesses left out."""

    def __init__(self, world, climbables, phys=None, scale=None):
        self.world = world
        self.phys = (phys or {}).get("variants") or {}
        self.scale = scale
        self.leap_margin = {}     # (a, b, kind) -> how far inside the target the landing is
        self.tight_leaps = set()  # (a, b, kind): only a narrow take-off window lands - costs more
        dot = mapgraph.DOT_ABOVE_SURFACE
        self.platforms = []
        for d in world.live():
            prof = tuple((a, b + dot) for a, b in d["profile"])
            p = Platform(d["id"], d["x0"], d["x1"], d["level"] + dot, profile=prof)
            p.confirmed = d["confirmed"]
            p.last_visit = getattr(world, "_visits", {}).get(d["id"], 0.0)
            self.platforms.append(p)
        self.by_id = {p.id: p for p in self.platforms}
        ropes = [c for c in climbables if c.get("top_known", True) and mapgraph.usable_rope(c)]
        self.wz_ropes = [c for c in climbables if c.get("wz") and "rope_top" in c
                         and not (c.get("dead") and c.get("top_exit"))]     # (marked "can't climb" by the user)
        self.walls = getattr(world, "walls", [])
        self.chains = {}          # (a, b) -> [rope x, ...] for "ropechain" moves; (a, b, "to") -> how high to climb
                                  # each; (a, b, "land") -> the side to jump off the last one (1 right, -1 left)
        self.grab_rope = {}       # (a, b, kind) -> rope x for "ropejump_*" moves
        # a rope standing on the floor just past a platform's end: the floor reaches it
        for c in ([] if world.fixed else ropes):
            for p in self.platforms:
                if abs(p.level_at(min(max(c["x"], p.x0), p.x1)) - c["bottom"]) <= 2 and \
                        p.x0 - 8 <= c["x"] <= p.x1 + 8:
                    p.x0, p.x1 = min(p.x0, c["x"] - 2), max(p.x1, c["x"] + 2)
        self.ropes = ropes
        self.dead_ropes = [c["x"] for c in climbables if c.get("dead")]   # (user: "leads nowhere")
        self._guess = MapGraph.__new__(MapGraph)       # reuse its move rules, not its __init__
        self._guess.platforms, self._guess.climbables, self._guess.banned = self.platforms, ropes, set()
        self._moves, self._ropes_from = {}, {}
        self.long_shots = set()

    WALK_GAP = 0.6           # minimap px (~10 world px): floors further apart aren't one floor

    def floor_group(self, start, spawn_on=None):
        """The whole floor a platform is part of: the platforms you can walk between both ways
        (the game data splits one long floor into pieces at every slope and step). With spawn
        data, spawn-free pieces at the ends are left out (pieces in between are the way across).
        A guessed "walk" over a gap doesn't join two floors: the bot never walks those (get21.py),
        so the floor picker showed Northern Top's two top halves as one floor to choose, and
        only the left one was ever hunted (12-25)."""
        walk = lambda p: {q.id for q, (kind, _) in self.moves(p) if kind == "walk"
                          and max(q.x0 - p.x1, p.x0 - q.x1) <= self.WALK_GAP}
        group, todo = {start.id}, [start]
        while todo:
            p = todo.pop()
            for qid in walk(p):
                q = self.by_id.get(qid)
                if q is not None and qid not in group and p.id in walk(q):
                    group.add(qid)
                    todo.append(q)
        if spawn_on:
            busy = [self.by_id[i] for i in group if spawn_on.get(i)]
            if busy:
                lo, hi = min(q.x0 for q in busy), max(q.x1 for q in busy)
                group = {i for i in group if self.by_id[i].x1 > lo + 1 and self.by_id[i].x0 < hi - 1}
        return group

    def at(self, x, y):
        hits = [p for p in self.platforms if p.contains(x, y)]
        return min(hits, key=lambda p: abs(y - p.level_at(x))) if hits else None

    def moves(self, p):
        if p.id in self._moves:
            return self._moves[p.id]
        out = {}
        for q, (kind, x) in self._guess.moves(p):
            out[(q.id, kind)] = (q, (kind, x))
        if self.world.fixed:
            out = self._fixed_moves(p, out)
        for name, (sx, sy), (tx, ty) in getattr(self.world, "inner_portals", None) or []:
            # (floor y's are grass level; platforms are looked up by dot height)
            dot = mapgraph.DOT_ABOVE_SURFACE
            if not p.contains(sx, sy - dot):
                continue
            q = self.at(tx, ty - dot)
            if q is not None and q is not p:
                out[(q.id, "portal")] = (q, ("portal", sx))
        else:
            # long shots: a platform right beside us that looks too high to jump onto. Maybe the
            # minimap exaggerates the step; try it (expensive, so only when nothing better exists)
            # and let the recorded result decide.
            # Measured jumps (moves.py): to each side-by-side platform, for every jump variant, the
            # take-off spot whose predicted landing falls deepest inside it. These replace the old
            # one-size "running jump from the edge" guesses.
            if self.phys and self.scale and not self.world.fixed:
                # (game-data maps: _fixed_moves already placed these with the simulated jumps,
                # which keep back from the floor's end and need the spots beside to land too.
                # This rougher search ran after it and overwrote them - East Entrance to
                # Mushroom Town's hop 10065 -> 10074 taking off 0.3 px from the end walked off
                # it 9 times in a row on the way to Peter)
                for q in self.platforms:
                    if q is p or min(p.x1, q.x1) - max(p.x0, q.x0) > 0:
                        continue
                    found = self._leaps(p, q)
                    if found:
                        side = "right" if q.x0 >= p.x1 - 0.5 else "left"
                        out.pop((q.id, "jump_" + side), None)
                        for kind, x, margin in found:
                            out[(q.id, kind)] = (q, (kind, x))
                            self.leap_margin[(p.id, q.id, kind)] = margin
            # A walk between side-by-side platforms is a guess from minimap heights, which can't
            # show steps under ~1 minimap px (~18 screen px). Keep a running jump as the backup:
            # walking is tried first (cheaper); once it fails, the jump is what's left.
            for (qid, kind), (q, mv) in list(out.items()):
                if kind != "walk" or min(p.x1, q.x1) - max(p.x0, q.x0) > 0:
                    continue
                side = "right" if q.x0 >= p.x1 - 0.5 else "left"
                if any(k.startswith("leap_") and i == qid for i, k in out):
                    continue
                if (qid, "jump_" + side) not in out:
                    x = p.x1 - 0.5 if side == "right" else p.x0 + 0.5
                    out[(qid, "jump_" + side)] = (q, ("jump_" + side, x))
                    self.long_shots.add((p.id, q.id, "jump_" + side))
            have = {qid for qid, _ in out}
            for q in self.platforms:
                if q is p or q.id in have or min(p.x1, q.x1) - max(p.x0, q.x0) > 0:
                    continue
                side = "right" if q.x0 >= p.x1 else "left"
                gap = q.x0 - p.x1 if side == "right" else p.x0 - q.x1
                edge = p.x1 if side == "right" else p.x0
                dy = q.level_at(q.x0 if side == "right" else q.x1) - p.level_at(edge)
                if gap <= 4 and -14 <= dy < 0:
                    x = p.x1 - 0.5 if side == "right" else p.x0 + 0.5
                    out[(q.id, "jump_" + side)] = (q, ("jump_" + side, x))
                    self.long_shots.add((p.id, q.id, "jump_" + side))
            if self.phys:
                # with measured jumps, the old fixed-distance edge jumps are only kept where they
                # have actually worked: most were guesses across gaps no jump can clear
                kept = {k: v for k, v in out.items() if k[1] not in ("jump_left", "jump_right")}
                # ...but never strand a platform: a side-by-side neighbour left with no move at all
                # gets a guess back - a walk if it's about level (the floor often continues where the
                # minimap draws a seam or a rope gap), else the old edge jump. Failures get recorded.
                reach = {qid for qid, _ in kept}
                for (qid, kind), (q, mv) in out.items():
                    if kind not in ("jump_left", "jump_right") or qid in reach:
                        continue
                    side = kind.split("_")[1]
                    edge = p.x1 if side == "right" else p.x0
                    dy = q.level_at(q.x0 if side == "right" else q.x1) - p.level_at(edge)
                    if -2.5 <= dy <= MapGraph.STEP_UP:
                        kept[(qid, "walk")] = (q, ("walk", q.x0 + 2.5 if side == "right" else q.x1 - 2.5))
                    kept[(qid, kind)] = (q, mv)
                    reach.add(qid)
                out = kept
            # A floor at the same height further along with nothing joining it: plain dirt / wood
            # floors aren't drawn as grass on the minimap, so we may only know bits of one long
            # floor (HHG II's ground: the bot paced between two bits for minutes). Guess a walk;
            # if it's really a pit, the failed move is recorded and not tried again.
            # (Not with the game's own floors: a gap there is one. 12 of 13 such walks never worked, and the one
            # between Mushroom Garden's rest ledges, 18 px of air, made both look like places monsters walk onto.)
            reach = {qid for qid, _ in out}
            for q in self.platforms if not self.world.fixed else ():
                if q is p or q.id in reach or min(p.x1, q.x1) - max(p.x0, q.x0) > 0:
                    continue
                side = "right" if q.x0 >= p.x1 else "left"
                gap = q.x0 - p.x1 if side == "right" else p.x0 - q.x1
                edge = p.x1 if side == "right" else p.x0
                dy = q.level_at(q.x0 if side == "right" else q.x1) - p.level_at(edge)
                if gap <= 40 and abs(dy) <= 1.5 and not self._between(p, q, side):
                    out[(q.id, "walk")] = (q, ("walk", q.x0 + 2.5 if side == "right" else q.x1 - 2.5))
        # Several ropes up to the same floor: the move list keeps one per (floor, kind), and it
        # used to be whichever came last - on HHG II a rope the model hardly ever sees, which
        # failed 4 of 5 climbs, so the top floor counted as unreachable while two good ropes
        # beside it were never tried. Take the best rope, and if the learned one keeps
        # failing, switch to the best other one with a fresh record.
        cands = {}
        for q, (kind, x) in self._guess.moves(p):
            if kind in ("climb", "descend"):
                cands.setdefault((q.id, kind), []).append(x)
        for (qid, kind), xs in cands.items():
            e = self.world.edges.get((p.id, qid, kind))
            if len(xs) < 2 or (e and e["ok"] and e["fail"] < e["ok"] + 3):
                continue                                  # one rope, or a proven one
            best = max(xs, key=self._rope_quality)
            failing = e and (e["fail"] >= e["ok"] + 3 or (not e["ok"] and e["fail"] >= 2))
            if failing and abs(e["x"] - best) > 1.5:
                self.world.log(f"[map] {kind} {p.id} -> {qid}: the rope at x={e['x']} keeps failing "
                               f"({e['ok']} ok / {e['fail']} failed) - switching to the rope at x={best:.1f}")
                self.world.edges[(p.id, qid, kind)] = {"x": round(best, 1), "ok": 0, "fail": 0}
                self.world.dirty = True
            out[(qid, kind)] = (self.by_id[qid], (kind, best))
        for (a, b, kind), e in self.world.edges.items():          # learned moves win
            if a == p.id and e["ok"] and b in self.by_id:
                planned = out.get((b, kind))
                if kind == "ropechain":                # (it's nothing without the plan: which ropes, jump off where)
                    continue
                if kind == "drop" and self.drop_spots(p, self.by_id[b]):
                    # any spot right above it will do (drop_at). One learned over something else says nothing
                    # about those: the garden's top floor to the ground at x=72 hit the ledge there 22 of 46
                    # times, so it climbed down a rope instead (12-26)
                    if planned is not None and not self._drops_to(p, self.by_id[b], e["x"]):
                        self.world.edges[(a, b, kind)] = {"x": planned[1][1], "ok": 0, "fail": 0}
                        self.world.dirty = True
                        continue
                # A drop onto a ledge that isn't under that spot, missed more often than not: Mushroom Garden's
                # 10068 -> 10077 at x=83 (2 of 6; the ledge starts at 95) took a mage down to the ground and back
                # up a rope to rest (12-26).
                if (kind == "drop" and self.world.fixed and e["fail"] > e["ok"]
                        and self._first_below(p, e["x"]) not in (None, self.by_id[b])):
                    continue
                if planned is not None and kind.startswith("leap_") and abs(planned[1][1] - e["x"]) > 1.0:
                    # a measured jump's take-off spot comes from the physics: a lucky landing
                    # from somewhere else once moved it there for good. East Entrance to
                    # Mushroom Town: the run 10101 -> 10052 planned from x=104.4 had been
                    # learned at 101.4 (lands on the floor below), failed 51 of 58 and the bot
                    # fell off it again and again on the way to Peter. Keep the planned spot,
                    # with a fresh record for it.
                    self.world.edges[(a, b, kind)] = {"x": planned[1][1], "ok": 0, "fail": 0}
                    self.world.dirty = True
                    continue
                out[(b, kind)] = (self.by_id[b], (kind, e["x"]))
        if self.world.max_reach is not None:
            for (qid, kind), (q, (_, x)) in list(out.items()):
                e = self.world.edges.get((p.id, qid, kind))
                if kind == "climb" and not (e and e["ok"]) and self._hangs(p, x) > self.world.max_reach:
                    del out[(qid, kind)]
        self._moves[p.id] = list(out.values())
        return self._moves[p.id]

    def ropes_between(self, p, q, kind):
        """Minimap x of every rope / ladder that goes from floor p to q (moves() keeps one of them)."""
        if kind not in ("climb", "descend"):
            return []
        if p.id not in self._ropes_from:
            found = self._ropes_from[p.id] = {}
            for r, (k, x) in self._guess.moves(p):
                if k in ("climb", "descend"):
                    found.setdefault((r.id, k), []).append(x)
        xs, top = self._ropes_from[p.id].get((q.id, kind), []), self.world.max_reach
        return [x for x in xs if kind == "descend" or top is None or self._hangs(p, x) <= top or self._climbed(x)]

    # ---- dropping down (game-data maps) ---------------------------------------------------
    def _drop_map(self, p):
        """{floor id: [x, ...]} - every 0.5 px of p that a drop goes straight down from, onto which floor. 1.5 px
        either way has to lead there too (that's how well it lines up), else at least the spot itself. Not onto the
        top of a rope if there's another spot: landing there can leave us hanging on it."""
        ropes = tuple(sorted(c["x"] for c in self.ropes if p.contains(c["x"], c["top"], tol=3)))
        tops = tuple(sorted((c["x"], c["top"]) for c in self.ropes))
        cache, key = self.world.__dict__.setdefault("_drop_cache", {}), (p.id, ropes, tops, len(self.platforms))
        if key not in cache:
            banned = getattr(self.world, "no_drop", {}).get(p.id, ())
            xs = [p.x0 + 0.5 + i * 0.5 for i in range(int(max(0.0, p.x1 - p.x0 - 1.0) * 2) + 1)]
            to = []
            for x in xs:
                # (Down on top of a rope climbs down it)
                ok = all(abs(x - r) > 3.5 for r in ropes) and not any(lo <= x <= hi for lo, hi in banned)
                q = self._first_below(p, x) if ok else None
                to.append(q.id if q is not None else None)
            found, tight = {}, {}
            for i, fid in enumerate(to):
                if fid is not None:
                    tight.setdefault(fid, []).append(xs[i])
                    if all(t == fid for t in to[max(0, i - 3):i + 4]):
                        found.setdefault(fid, []).append(xs[i])
            spots = {**tight, **found}
            for fid, at in spots.items():
                under = [r for r, top in tops if self.by_id[fid].contains(r, top, tol=3)]
                spots[fid] = [x for x in at if all(abs(x - r) > ROPE_TOP_CLEAR for r in under)] or at
            cache[key] = spots
        return cache[key]

    def drop_spots(self, p, q):
        """Where on p a drop lands on q ([] = nowhere, or the floors aren't from the game data)."""
        return self._drop_map(p).get(q.id, []) if self.world.fixed else []

    def drop_at(self, p, q, at, x):
        """The nearest of those to `at` (x if there are none)."""
        return min(self.drop_spots(p, q), key=lambda s: abs(s - at), default=x)

    def sure_drop(self, p, q):
        """It'll work, tried or not: q is right below somewhere, and not too far down."""
        spots = self.drop_spots(p, q)
        return bool(spots) and (q.level_at(spots[0]) - p.level_at(spots[0])) * (self.scale or 16) <= DROP_MAX

    def _drops_to(self, p, q, x):
        return any(abs(s - x) <= 0.5 for s in self.drop_spots(p, q))

    def _climbed(self, x):
        return any(abs(c["x"] - x) <= 0.6 and c.get("climbed") for c in self.ropes)

    def _hangs(self, p, x):
        """How far above floor p the rope at x ends (0 if there's no such rope)."""
        near = [c for c in self.ropes if abs(c["x"] - x) <= 1.0
                and abs(p.level_at(min(max(c["x"], p.x0), p.x1)) - c["bottom"]) <= 3]
        return min((c.get("reach") or 0.0 for c in near), default=0.0)

    # ---- moves on a fixed (game data) map ------------------------------------------------
    LEAP_STEP = 0.5          # minimap px between take-off spots tried
    LEAP_JITTER = 2          # take-off spots either side that must land on the target too
                             # (lining up is only good to ~1 px: the dot moves in whole px)
    EDGE_KEEP = 1.3          # minimap px: take off at least this far back from the floor's end
                             # in the jump's direction. On 3-Way Road-Split a hop planned 0.9 px
                             # from the edge lined up 0.4 px past it - walked off, never jumped
    LEAP_MIN_MARGIN = 0.5    # minimap px the landing must be inside the target's end
    GAP_JUMP = 3.0           # minimap px: widest gap between side-by-side floors for a gap jump
    GAP_RISE = 4.0           # minimap px: highest step up a gap jump is tried for (jump ~4.9)
    # Jumping off a rope with the direction held: a ~16 px hop (250 px/s up), then a fall like any other, drifting
    # sideways ~187 px/s (measured on Kerning City Middle Forest I 11-25, the same in Mushroom Garden 12-26).
    ROPE_VX, ROPE_V0 = 187.0, 250.0
    ROPE_DRIFT = 0.85, 1.0, 1.15     # a planned jump has to work with the drift this much off
    ROPE_GAP = 160           # screen px: farthest rope-to-rope jump tried (138 px caught first time, 12-26)
    ROPE_REACH = 90          # screen px: a rope ending higher over the floor isn't one to start on (a jump lifts us ~79)

    def _fixed_moves(self, p, out):
        """_fixed_moves_raw, cached on the WorldMap across rebuilds: on a game-data map the
        floors never change, so the simulated jumps from a floor don't either - but the graph
        is rebuilt after every move, and re-simulating them made the next route take ~3 s
        (7 s for all of Perion): a stand-still after every single move."""
        import json as _json
        sig = (self.scale, _json.dumps(self.phys, sort_keys=True, default=str)[:4000].__hash__(),
               tuple(sorted((round(c["x"], 1), round(c["top"], 1), round(c["bottom"], 1)) for c in self.ropes)),
               tuple(sorted((k[0], k[1]) for k in out)))
        cache = self.world.__dict__.setdefault("_fixed_moves_cache", {})
        hit = cache.get((p.id, sig))
        if hit is None:
            m0, t0, c0, g0 = dict(self.leap_margin), set(self.tight_leaps), dict(self.chains), dict(self.grab_rope)
            res = self._fixed_moves_raw(p, out)
            hit = (res,
                   {k: v for k, v in self.leap_margin.items() if k not in m0 or m0[k] != v},
                   self.tight_leaps - t0,
                   {k: v for k, v in self.chains.items() if k not in c0},
                   {k: v for k, v in self.grab_rope.items() if k not in g0})
            cache[(p.id, sig)] = hit
        res, margins, tight, chains, grabs = hit
        self.leap_margin.update(margins)
        self.tight_leaps |= tight
        self.chains.update(chains)
        self.grab_rope.update(grabs)
        # (to this graph's own floors: the cached ones are an earlier graph's. Explorer.plan didn't know them
        # again, so after the first move it went the long way round to every rest ledge, 12-26)
        return {k: (self.by_id[q.id], mv) for k, (q, mv) in res.items() if q.id in self.by_id}

    def _fixed_moves_raw(self, p, out):
        """Moves from p when every floor and wall is known exactly: the shape-based guesses for
        walking, dropping, climbing stay; jumps are replaced by simulated measured jumps (any
        target, even one overhanging p); rope-to-rope chains are added."""
        out = {k: v for k, v in out.items() if k[1] not in ("jump_left", "jump_right")}
        # a walk is real only between floors that touch: the shape-based rule allowed small gaps
        # (minimaps don't draw seams exactly), which on 3-Way Road-Split's floating platforms
        # walked the bot off the edge again and again. Gaps are for the simulated jumps.
        for key, (q, (kind, x)) in list(out.items()):
            if kind != "walk":
                continue
            gap = max(q.x0 - p.x1, p.x0 - q.x1)
            overlap = min(p.x1, q.x1) - max(p.x0, q.x0)
            # ... and not onto a floor lying under (or over) this one: on 3-Way Road-Split a
            # "walk" from step 50 onto the floor 30 px below it aimed at a spot still on the
            # step - the bot walked there and stood still, over and over
            if gap > 0.6 or overlap > 0.6:
                del out[key]
        # a drop falls onto the first floor under the spot, not the one the plan picked: on
        # Perion drops "to the ground" went straight through the small floors in between and
        # landed on those (9 of 13). Keep a drop only at spots where q is the first floor
        # below - the one nearest the middle of those - or not at all
        for key, (q, (kind, x)) in list(out.items()):
            if kind != "drop":
                continue
            if not self.drop_spots(p, q):
                del out[key]
            else:
                out[key] = (q, ("drop", self.drop_at(p, q, x, x)))
        # ... and down small steps, which the shapes alone took for something to walk
        for fid, spots in self._drop_map(p).items():
            q, x = self.by_id[fid], spots[len(spots) // 2]
            if (fid, "drop") not in out and q.level_at(x) - p.level_at(x) >= 2.5:
                out[(fid, "drop")] = (q, ("drop", x))
        # Gap jumps: floors side by side with a gap (or a step up) between their facing ends -
        # what a player does there: run at the edge and jump. Running jump: ~5 px up, ~5 px
        # across. The simulated leaps below may add more precise variants; this one is the
        # plain, forgiving one, and its record decides whether it stays.
        for q in self.platforms:
            if q is p or min(p.x1, q.x1) - max(p.x0, q.x0) > 0.6:
                continue
            side = "right" if q.x0 >= p.x1 - 0.6 else "left"
            gap = (q.x0 - p.x1) if side == "right" else (p.x0 - q.x1)
            edge = p.x1 if side == "right" else p.x0
            dy = q.level_at(q.x0 if side == "right" else q.x1) - p.level_at(edge)
            if gap > self.GAP_JUMP or dy < -self.GAP_RISE or dy > 12:
                continue
            if gap <= 0.6 and abs(dy) <= 0.6:
                continue                               # touching at the same height: a walk
            if q.x1 - q.x0 < 2.0:
                continue
            out[(q.id, "jump_" + side)] = (q, ("jump_" + side, edge))
        if self.phys and self.scale:
            for q in self.platforms:
                if q is p:
                    continue
                for kind, x, margin in self._leaps_sim(p, q):
                    out[(q.id, kind)] = (q, (kind, x))
                    self.leap_margin[(p.id, q.id, kind)] = margin
        # A floor right overhead (overlapping by 2+ px, like the steps of Perion's stairs:
        # ~32 screen px apart, each 5-6 px wide): stand under the middle of the overlap and
        # jump straight up through it. Sideways hops onto a step that narrow kept landing one
        # step too high or too low (35 wrong landings in 7 minutes there).
        stacked = set()
        for (qid, k), (q, (kind, x)) in out.items():
            if k == "jump_up" and min(p.x1, q.x1) - max(p.x0, q.x0) >= 2.0:
                stacked.add(qid)
        sim_to = {qid for (qid, k) in out if k.startswith("leap_")}
        for key in [k for k in out if k[1] == "jump_up" and k[0] in sim_to and k[0] not in stacked]:
            del out[key]                        # a simulated jump there is better placed
        for key in [k for k in out if k[0] in stacked and k[1].startswith(("leap_", "jump_left", "jump_right"))]:
            del out[key]
        paths = self._rope_paths(p)
        for q, path in self._rope_chains(paths):
            out[(q.id, "ropechain")] = (q, ("ropechain", self._keep_chain(p, q, path, None)))
        # ...and from a rope onto a ledge beside it: climb high enough, jump off sideways (A Hill West of
        # Henesys: the only way up to the Mushroom Garden door is the rope at x=100.8, then a jump right
        # onto the ledge at 106-117)
        for q, path, sign, y in self._rope_offs(p, paths):
            if (q.id, "ropechain") not in out:
                out[(q.id, "ropechain")] = (q, ("ropechain", self._keep_chain(p, q, path, y)))
                self.chains[(p.id, q.id, "land")] = sign
        if self.phys and self.scale:
            for q, kind, x, rx in self._rope_grabs(p):
                out[(q.id, kind)] = (q, (kind, x))
                self.grab_rope[(p.id, q.id, kind)] = rx
        return out

    def _first_below(self, p, x):
        """The floor something dropping through p at x lands on: the highest one under it."""
        lv = p.level_at(x)
        under = [q for q in self.platforms if q is not p and q.x0 <= x <= q.x1 and q.level_at(x) > lv + 0.5]
        return min(under, key=lambda q: q.level_at(x)) if under else None

    def _landings(self, p, name, sign, edge_keep=None):
        """For every take-off spot on p, where the measured jump `name` toward `sign` ends:
        [(x, platform id or None, landing x)]. None = hits a wall first or lands on nothing.
        Floors can be jumped through from below (as in the game); a jump lands on the first floor
        it comes down onto. Cached on the world map: the floors don't change."""
        cache = self.world.__dict__.setdefault("_landing_cache", {})
        edge_keep = self.EDGE_KEEP if edge_keep is None else edge_keep
        key = (p.id, name, sign, self.scale, edge_keep)
        if key in cache:
            return cache[key]
        from moves import VARIANTS
        v = self.phys[name]
        S = self.scale
        runup = VARIANTS[name][0] / S
        xs = np.arange(p.x0 + 0.3, p.x1 - 0.29, self.LEAP_STEP)
        st = xs - sign * runup
        keep = (xs <= p.x1 - edge_keep) if sign > 0 else (xs >= p.x0 + edge_keep)
        xs = xs[(st >= p.x0 + 0.3) & (st <= p.x1 - 0.3) & keep]
        if not len(xs):
            cache[key] = []
            return []
        t = np.arange(0.01, 1.8, 0.01)
        T = v["t"][-1]
        # past the measured landing (falling on below the take-off height): keep the sideways
        # speed it had in the air. (vx_end is measured after landing on flat ground, where a
        # standing jump stops dead - using it made jumps off ledges look far too short.)
        vt, vd = np.array(v["t"]), np.abs(np.array(v["dx"]))
        tail = max(3, len(vt) // 4)
        vx_air = float((vd[-1] - vd[-tail]) / max(1e-6, vt[-1] - vt[-tail])) if len(vt) > tail else 0.0
        dx = np.where(t <= T, np.abs(np.interp(t, v["t"], v["dx"])),
                      abs(v["dx"][-1]) + max(0.0, vx_air) * (t - T))
        dy = game_physics.fall_dy(t, v["v0"], v["g"])     # (no faster than the game's fallSpeed)
        y0 = np.array([p.level_at(x) for x in xs])
        X = xs[:, None] + sign * dx[None, :] / S
        Y = y0[:, None] + dy[None, :] / S
        Xp = np.concatenate([xs[:, None], X[:, :-1]], 1)
        Yp = np.concatenate([y0[:, None], Y[:, :-1]], 1)
        n = len(t)
        first = np.full(len(xs), n)
        hit = np.full(len(xs), -1)
        lo, hi = np.minimum(Xp, X), np.maximum(Xp, X)
        for wx, wt, wb in self.walls:
            # feet below the wall's top while crossing it (a wall hanging under our own
            # floor's edge doesn't count: we start above it)
            m = (lo < wx) & (wx <= hi) & (Y >= wt + 0.2) & (Y <= wb + 0.5)
            idx = np.where(m.any(1), m.argmax(1), n)
            upd = idx < first
            first[upd], hit[upd] = idx[upd], -2
        dot = mapgraph.DOT_ABOVE_SURFACE
        desc = Y > Yp
        for i, r in enumerate(self.platforms):
            if r.profile:
                ly = np.interp(X, [a for a, _ in r.profile], [b for _, b in r.profile]) - dot
            else:
                ly = np.full_like(X, r.level)
            m = (X >= r.x0) & (X <= r.x1) & desc & (Yp <= ly + 1e-6) & (ly <= Y)
            idx = np.where(m.any(1), m.argmax(1), n)
            upd = idx < first
            first[upd], hit[upd] = idx[upd], i
        res = []
        for k, x in enumerate(xs):
            h = hit[k]
            land = float(X[k, min(first[k], n - 1)])
            res.append((float(x), self.platforms[h].id if h >= 0 else None, land))
        cache[key] = res
        # the paths themselves, up to where each jump ends (rope grabs look along them)
        self.world.__dict__.setdefault("_path_cache", {})[key] = (xs, X, Y, first)
        return res

    GRAB_EDGE_KEEP = 0.4     # rope grabs: standing at the edge and jumping at the rope is fine
    GRAB_JITTER = 1

    def _rope_grabs(self, p):
        """[(q, kind, take-off x, rope x)]: jumps from p at a rope/ladder hanging beside it (not
        over it), Up held to grab it on the way, then up to the floor at its top (q). Like
        jumping onto a hanging rope from the top of the hay in Henesys Hunting Ground I. A grab
        counts when the measured jump arc crosses the rope's x while within its height, before
        hitting a wall or landing - and does so from the neighbouring take-off spots too."""
        cache = self.world.__dict__.setdefault("_grab_cache", {})
        key = (p.id, self.scale)
        if key in cache:
            return cache[key]
        out = {}
        ropes = [c for c in self.wz_ropes if c.get("top_exit")]
        for name in self.phys:
            if name == "hop0":
                continue
            for sign, side in ((1, "right"), (-1, "left")):
                self._landings(p, name, sign, edge_keep=self.GRAB_EDGE_KEEP)
                xs, X, Y, first = self.world._path_cache.get(
                    (p.id, name, sign, self.scale, self.GRAB_EDGE_KEEP), ([], None, None, None))
                if not len(xs):
                    continue
                n = X.shape[1]
                for c in ropes:
                    rx = c["x"]
                    # ropes over the floor are a plain climb; this is for ropes off its end
                    if p.x0 + 0.5 <= rx <= p.x1 - 0.5:
                        continue
                    if sign * (rx - (p.x1 if sign > 0 else p.x0)) < -0.5:
                        continue                        # on the other side
                    ok = []
                    for k in range(len(xs)):
                        cross = np.where(sign * (X[k] - rx) >= 0)[0]
                        if not len(cross) or cross[0] >= first[k]:
                            ok.append(False)            # never gets there, or stopped first
                            continue
                        y = Y[k, cross[0]]
                        ok.append(c["rope_top"] + 0.3 <= y <= c["rope_bottom"] - 0.3)
                    J = self.GRAB_JITTER
                    good = [k for k in range(J, len(xs) - J) if all(ok[k - J:k + J + 1])]
                    if not good:
                        continue
                    q = self.at(rx, c["top"])
                    if q is None or q is p:
                        continue
                    k = good[len(good) // 2]            # the middle of the spots that work
                    kind = f"ropejump_{side}_{name}"
                    if (q.id, kind) not in out:
                        out[(q.id, kind)] = (q, kind, round(float(xs[k]), 1), rx)
        cache[key] = list(out.values())
        return cache[key]

    def _leaps_sim(self, p, q):
        """[(kind, take-off x, margin)]: per jump variant and side, the take-off spot whose
        landing is deepest inside q - counting only spots where the neighbouring spots (a
        take-off a little off) land on q too."""
        out = []
        for name in self.phys:
            for sign, side in ((1, "right"), (-1, "left")):
                if name == "hop0" and sign < 0:
                    continue                    # straight up: one direction is enough
                res = self._landings(p, name, sign)
                best = None
                # strict first (a take-off 1 px off still lands); else a tight window (0.5 px
                # off still lands) - the only way up some stairs: the hill-top run onto the first
                # step of Kerning City Middle Forest I's staircase lands from 4 spots, and
                # without it the portal at the top was unreachable
                for J in (self.LEAP_JITTER, 1):
                    for k in range(J, len(res) - J):
                        group = res[k - J:k + J + 1]
                        if any(g[1] != q.id for g in group):
                            continue
                        margin = min(min(g[2] - q.x0, q.x1 - g[2]) for g in group)
                        if margin >= self.LEAP_MIN_MARGIN and (best is None or margin > best[2]):
                            best = (f"leap_{side}_{name}", round(res[k][0], 1), round(margin, 2))
                    if best:
                        if J < self.LEAP_JITTER:
                            self.tight_leaps.add((p.id, q.id, best[0]))
                        break
                if best:
                    out.append(best)
        return out

    def _keep_chain(self, p, q, path, last):
        """Note the ropes of a "ropechain" move and how high to climb each (None = to its top). Returns where it starts."""
        self.chains[(p.id, q.id)] = [r["x"] for r in path]
        self.chains[(p.id, q.id, "to")] = [self._rope_top(r) if r.get("top_exit") else None for r in path[:-1]] + [last]
        return path[0]["x"]

    def _rope_arc(self, c, y0, sign, drift=1.0):
        """Jumping off rope c at heights y0 (list) toward sign: x and y (one row per height) along the way, and per
        row where it ends: (step, floor), floor None for a wall or nowhere."""
        S = self.scale
        t = np.arange(0.0, 1.6, 0.01)
        X = c["x"] + sign * self.ROPE_VX * drift * t / S
        Y = np.asarray(y0, dtype=float)[:, None] + game_physics.fall_dy(t, self.ROPE_V0)[None, :] / S
        Xp, Yp = np.concatenate([X[:1], X[:-1]]), np.concatenate([Y[:, :1], Y[:, :-1]], 1)
        n, rows = len(t), len(Y)
        first, hit = np.full(rows, n), [None] * rows
        lo, hi = np.minimum(Xp, X), np.maximum(Xp, X)

        def ends(m, floor):
            for i in np.where(m.any(1))[0]:
                k = int(m[i].argmax())
                if k < first[i]:
                    first[i], hit[i] = k, floor
        for wx, wt, wb in self.walls:
            cross = (lo < wx) & (wx <= hi)
            if cross.any():
                ends(cross[None, :] & (Y >= wt + 0.2) & (Y <= wb + 0.5), None)
        for r in self.platforms:
            over = (X >= r.x0) & (X <= r.x1)
            if over.any():
                # (level_at, not the raw profile: that is the ground's own height, 6.5 px under where the dot
                # stands. With it a jump off the rope at x=55.6 in Mushroom Garden "landed" on the top floor,
                # which is over that rope's end - planned and failed 12 times)
                ly = np.array([r.level_at(x) if on else np.inf for x, on in zip(X, over)])
                ends(over[None, :] & (Y > Yp) & (Yp <= ly + 1e-6) & (ly <= Y), r)
        return X, Y, list(zip(first.tolist(), hit))

    def _rope_top(self, c):
        """The highest we can hang on rope c to jump off it (at the top of one that lets us off, we'd be standing)."""
        return c["rope_top"] + (2.5 if c.get("top_exit") else 0.0)

    def off_rope_side(self, c, y):
        """The side to jump off rope c at height y to land the highest: 1 right, -1 left, None if neither lands."""
        lands = {}
        for sign in (1, -1) if self.scale else ():
            X, _, ends = self._rope_arc(c, [y], sign)
            k, q = ends[0]
            if q is not None:
                lands[sign] = q.level_at(X[k])
        return min(lands, key=lands.get, default=None)

    def _rope_catch(self, c, b):
        """Does a jump off the top of rope c, Up held, catch rope b?"""
        gap = abs(b["x"] - c["x"]) * self.scale
        if not 1.5 * self.scale <= gap <= self.ROPE_GAP:
            return False
        sign = 1 if b["x"] > c["x"] else -1
        for drift in self.ROPE_DRIFT:
            X, Y, ends = self._rope_arc(c, [self._rope_top(c)], sign, drift)
            k = int(np.argmax(sign * (X - b["x"]) >= 0))
            if not k or k > ends[0][0] or not b["rope_top"] - 0.5 <= Y[0, k] <= b["rope_bottom"] - 1.0:
                return False
        return True

    def _rope_paths(self, p):
        """[[rope, ...]]: the ropes we can get onto from floor p, each with as few jumps as possible: grab one from
        the floor, climb it, jump to the next ..."""
        if not self.scale:
            return []
        paths = [[c] for c in self.wz_ropes if p.x0 - 0.5 <= c["x"] <= p.x1 + 0.5
                 and abs(p.level_at(c["x"]) - c["bottom"]) <= 2.5
                 and (c.get("reach", 0) * self.scale <= self.ROPE_REACH or c.get("climbed"))]
        seen = {id(path[0]) for path in paths}
        for path in paths:                             # (grows as we go)
            if len(path) > 1 and path[-1].get("top_exit") or len(path) >= 6:
                continue
            for b in self.wz_ropes:
                if id(b) not in seen and self._rope_catch(path[-1], b):
                    seen.add(id(b))
                    paths.append(path + [b])
        return paths

    def _rope_chains(self, paths):
        """[(q, [rope, ...])]: ways up that climb one rope and jump to the next until a rope that lets you off at
        its top. Plain one-rope climbs aren't included."""
        found = {}
        for path in paths:
            c = path[-1]
            q = self.at(c["x"], c["top"]) if len(path) > 1 and c.get("top_exit") else None
            if q is not None and q.id not in found:
                found[q.id] = (q, path)
        return list(found.values())

    ROPE_OFF_MARGIN = 0.5    # minimap px the landing must be inside the ledge, whatever the drift (ROPE_DRIFT)
    ROPE_OFF_SPAN = 1.5      # minimap px of rope it has to work from: we don't stop to the pixel (the top of a rope
                             # that ends in mid-air is exact)

    def _rope_offs(self, p, paths):
        """[(q, [rope, ...], sign, height)]: get onto a rope from p (or jump from rope to rope), climb to that
        height and jump off sideways, onto a higher floor q beside it. height None = the top of the rope."""
        out = {}
        for path in paths:
            c = path[-1]
            top = self._rope_top(c)
            ys = np.arange(top, c["rope_bottom"] - 1.0, 0.5)
            if not len(ys):
                continue
            for sign in (1, -1):
                lands = []
                for drift in self.ROPE_DRIFT:
                    X, _, ends = self._rope_arc(c, ys, sign, drift)
                    lands.append([(q, X[min(k, len(X) - 1)]) for k, q in ends])
                good = {}                              # floor -> the heights that land on it every time
                for i, y in enumerate(ys):
                    q, x = lands[1][i]
                    if (q is not None and q is not p and q.level_at(x) <= p.level_at(c["x"]) - 1.0
                            and all(l[i][0] is q and min(l[i][1] - q.x0, q.x1 - l[i][1]) >= self.ROPE_OFF_MARGIN
                                    for l in lands)):
                        good.setdefault(q.id, (q, []))[1].append(float(y))
                for q, at in good.values():
                    if q.id in out:
                        continue
                    hi, lo = at[0], at[-1]             # (highest spot, lowest spot)
                    if lo - hi >= self.ROPE_OFF_SPAN:
                        # low on the rope = less climbing, but not at the very end of what works
                        out[q.id] = (q, path, sign, round(max(hi + 0.7, lo - max(1.5, 0.3 * (lo - hi))), 1))
                    elif hi == top and not c.get("top_exit"):
                        out[q.id] = (q, path, sign, None)
        return list(out.values())

    def _rope_quality(self, x):
        """How much to trust the rope at x: climbed before, how often the model sees it."""
        c = min(self.ropes, key=lambda c: abs(c["x"] - x), default=None)
        if c is None or abs(c["x"] - x) > 0.6:
            return (0, 0.0)
        seen, missed = c.get("det_seen", 0), c.get("det_missed", 0)
        return (int(bool(c.get("verified"))) - int(bool(c.get("doubted"))), seen / (seen + missed + 1))

    def _between(self, p, q, side):
        """Another floor at about the same height lies between p and q (walk to that one)."""
        lo, hi = (p.x1, q.x0) if side == "right" else (q.x1, p.x0)
        return any(r is not p and r is not q and r.x1 > lo and r.x0 < hi
                   and abs(r.level_at((max(r.x0, lo) + min(r.x1, hi)) / 2) - p.level) <= 1.5
                   for r in self.platforms)

    def _leaps(self, p, q):
        """[(kind, take-off x, margin)] measured jumps from p that should land on q (cached on
        the WorldMap per floor pair, physics and scale: ~12000 calls per route otherwise)."""
        cache = self.world.__dict__.setdefault("_leaps_cache", {})
        key = (p.id, q.id, p.x0, p.x1, q.x0, q.x1, self.scale, id(self.phys) if not self.phys else
               tuple(sorted((k, v.get("reach"), v.get("rise")) for k, v in self.phys.items())))
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = self._leaps_raw(p, q)
        return list(hit)

    def _leaps_raw(self, p, q):
        from moves import VARIANTS, predict
        side = "right" if q.x0 >= p.x1 - 0.5 else "left"
        sign = 1 if side == "right" else -1
        gap = (q.x0 - p.x1) if sign > 0 else (p.x0 - q.x1)
        if gap * self.scale > 400:
            return []
        out = []
        for name, v in self.phys.items():
            if name == "hop0" or name not in VARIANTS:
                continue
            runup = VARIANTS[name][0] / self.scale
            best = None
            for x in np.arange(p.x0 + 0.3, p.x1 - 0.29, 0.5):
                start = x - sign * runup
                if not (p.x0 + 0.3 <= start <= p.x1 - 0.3):
                    continue
                lx_guess = x + sign * v["reach"] / self.scale
                dy = (q.level_at(min(max(lx_guess, q.x0), q.x1)) - p.level_at(x)) * self.scale
                d = predict(v, dy)
                if d is None:
                    continue
                lx = x + sign * d / self.scale
                margin = min(lx - q.x0, q.x1 - lx)
                if margin >= 0.6 and (best is None or margin > best[2]):
                    best = (f"leap_{side}_{name}", round(float(x), 1), round(float(margin), 2))
            if best:
                out.append(best)
        return out

    def cost(self, p, q, kind, x, at=None):
        """Rough seconds for a move from p to q starting at x, None if it's off for now. at = where on p we are
        (None: counted from its middle, over the best of the ropes there)."""
        if time.time() < getattr(self.world, "skip_until", {}).get((p.id, q.id, kind), 0):
            return None          # failed to arrive twice in a row just now: another way for a while
        e = self.world.edges.get((p.id, q.id, kind))
        rope_x = x if kind in ("climb", "descend") else self.grab_rope.get((p.id, q.id, kind))
        if rope_x is not None and any(abs(rope_x - d) <= 1.5 for d in self.dead_ropes) and                 not any(abs(rope_x - r["x"]) <= 1.5 for r in self.ropes):
            return None          # its rope is marked dead - even a move learned on it is off
        if at is None:
            at = p.cx
            x = min(self.ropes_between(p, q, kind) or [x], key=lambda r: abs(r - at))   # (Explorer.plan picks which)
            x = self.drop_at(p, q, at, x) if kind == "drop" else x
        c = BASE_COST.get(kind, 2.0) + abs(x - at) * 0.1
        down = q.level_at(min(max(x, q.x0), q.x1)) - p.level_at(min(max(x, p.x0), p.x1))
        if kind == "descend":                          # (7 s down the garden's ropes, and a drop is over in one)
            c += max(0.0, down * (self.scale or 16) / ROPE_SPEED - 1.0)
        sure = kind == "drop" and self.sure_drop(p, q)
        if kind.startswith("leap_"):
            c = 1.5 + abs(x - at) * 0.1 + 1.5 / max(self.leap_margin.get((p.id, q.id, kind), 0.6), 0.6)
            if (p.id, q.id, kind) in self.tight_leaps:
                c += 4.0                           # needs precise aim: only when it's the way
        elif kind.startswith("ropejump_"):
            c = ROPEJUMP_COST + abs(x - at) * 0.1
        elif kind == "ropechain":
            c += 1.5 * (len(self.chains.get((p.id, q.id)) or [x]) - 1)
        if e is None:
            # never tried (a jump off a rope lands where it's worked out to: only a bit dearer)
            c *= (6.0 if (p.id, q.id, kind) in self.long_shots else 1.0 if sure
                  else 1.3 if (p.id, q.id, "land") in self.chains else 2.0)
        elif e.get("banned"):
            return None                            # the user's map notes say it doesn't work
        else:
            # failures never rule a move out for good (a monster knocking us off counts as a
            # failure too): they make it dearer, and wear off with time (fresh_fails). Two
            # misses in a row still skip it for a while (Explorer._missed).
            f = self.world.fresh_fails(e)
            if sure and f < 4:
                c *= 1 + f                         # (the game refused 17 of 4864: bad timing, not a bad spot)
            elif e["ok"]:
                c *= 1 + 6 * f / (e["ok"] + f)     # a coin-flip move costs 4x
                if f >= e["ok"] + 3:
                    c *= 3.0                       # mostly fails lately: a last resort
            elif f:
                c *= 2.0 + 2.0 * min(f, 4)         # failed guess: 4x once, up to 10x
            else:
                c *= 1.0 if sure else 2.0          # its failures wore off: like untried
        if not getattr(q, "confirmed", True):
            c += 1.0
        return c

    def arrive(self, q, x):
        """Where on q a move that started at x sets us down (about)."""
        return min(max(x, q.x0), q.x1)

    def _costs_at(self, src, at):
        best, heap = {src.id: 0.0}, [(0.0, src.id, at)]
        while heap:
            c, pid, at = heapq.heappop(heap)
            if c > best.get(pid, 1e9):
                continue
            p = self.by_id[pid]
            for q, (kind, x) in self.moves(p):
                for x in [self.drop_at(p, q, at, x)] if kind == "drop" else self.ropes_between(p, q, kind) or [x]:
                    w = self.cost(p, q, kind, x, at=at)
                    if w is not None and c + w < best.get(q.id, 1e9):
                        best[q.id] = c + w
                        heapq.heappush(heap, (c + w, q.id, self.arrive(q, x)))
        return best

    def allowed_moves(self, p):
        return [(q, mv) for q, mv in self.moves(p) if self.cost(p, q, *mv) is not None]

    def route(self, src, dst):
        """Cheapest list of (platform, (kind, x)) steps from src to dst, or None."""
        if src is dst:
            return []
        best = {src.id: 0.0}
        prev = {}
        heap = [(0.0, src.id)]
        while heap:
            c, pid = heapq.heappop(heap)
            if pid == dst.id:
                steps = []
                while pid != src.id:
                    a, q, mv = prev[pid]
                    steps.append((q, mv))
                    pid = a
                return steps[::-1]
            if c > best.get(pid, 1e9):
                continue
            p = self.by_id[pid]
            for q, mv in self.moves(p):
                w = self.cost(p, q, *mv)
                if w is None:
                    continue
                if c + w < best.get(q.id, 1e9):
                    best[q.id] = c + w
                    prev[q.id] = (pid, q, mv)
                    heapq.heappush(heap, (c + w, q.id))
        return None

    def costs_from(self, src, at=None):
        """Expected time to every reachable platform: {platform id: seconds}. at = where on src we are: then all the
        walking is counted from spot to spot, not from the middle of each floor."""
        if at is not None:
            return self._costs_at(src, at)
        best = {src.id: 0.0}
        heap = [(0.0, src.id)]
        while heap:
            c, pid = heapq.heappop(heap)
            if c > best.get(pid, 1e9):
                continue
            p = self.by_id[pid]
            for q, mv in self.moves(p):
                w = self.cost(p, q, *mv)
                if w is not None and c + w < best.get(q.id, 1e9):
                    best[q.id] = c + w
                    heapq.heappush(heap, (c + w, q.id))
        return best
