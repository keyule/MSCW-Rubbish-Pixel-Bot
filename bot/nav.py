"""Vertical navigation: find and climb ropes/ladders, drop through platforms.

All positions are minimap pixels. Climbables are discovered the way a player
finds them (hold Up while walking; the character grabs whatever it passes) and
saved per map in layouts/<map key>.json so later trips go straight there.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from capture import map_slug, read_map_title, window_rect

LAYOUTS = Path(__file__).resolve().parents[1] / "layouts"
SCREEN_PER_MM = 16.0   # default screen px per minimap px (measured on Snail Hunting Ground I)
JUMP_SCREEN_PX = 79.5  # a jump rises this many screen px (5.0 minimap px x 15.9 on that map)
PORTAL_GUARD_EXACT = 2.0   # ... of a portal whose spot comes from the game data
PORTAL_GUARD = 14      # never hold Up within this many minimap px of a portal icon
                       # (icons near the minimap edge are drawn ~6 px away from the real portal)

# monsters the detector mistakes this map's monsters for: accept them here too.
# Excavation Site I: its ghost stumps get read as stump / dark stump
EXTRA_MOBS = {"10004130": ("stump", "dark_stump")}


def find_portals(frame, minimap):
    """Minimap icons where Up must never be held: list of (x, y) in minimap px.

    Cyan rings are portals. Green ovals are NPCs; Up there opens dialogs, so avoid them too.
    """
    x0, y0, x1, y1 = minimap
    m = frame[y0:y1, x0:x1].astype(int)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    cyan = ((b > 200) & (g > 150) & (r < 130) & (b - r > 100)).astype(np.uint8)
    green = ((g > 180) & (r < 120) & (b < 120)).astype(np.uint8)
    found = []
    for mask, min_px in ((cyan, 3), (green, 12)):
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        found += [(float(cx), float(cy)) for (cx, cy), s in zip(cents[1:], stats[1:]) if s[4] >= min_px]
    return found


class Layout:
    def __init__(self, key):
        self.key = key
        self.path = LAYOUTS / f"{key}.json"
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.climbables = data.get("climbables", [])   # {"x", "bottom", "top"}
        self.scale = data.get("scale")                 # screen px per minimap px on this map
        self.dot_offset = data.get("dot_offset")       # dot height above the surface stood on
        self.dead_ends = data.get("dead_ends", [])     # levels (y) with no way up found
        # moves that failed by falling: [from x, from level, to x, to level, kind]
        self.bad_moves = data.get("bad_moves", [])
        self.minimap_size = data.get("minimap_size")   # [w, h]: tells apart maps whose names read alike

    def save(self):
        LAYOUTS.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(
            {"scale": self.scale, "dot_offset": self.dot_offset, "climbables": self.climbables,
             "dead_ends": self.dead_ends, "bad_moves": self.bad_moves,
             "minimap_size": self.minimap_size}, indent=1))

    def add_climbable(self, x, bottom, top, reach=0.0, seen=False, top_known=True, source=None):
        """Record a rope/ladder. reach = how far (minimap px) its bottom end hangs above
        the platform it's grabbed from (> ~2.5 needs a jump). seen = found on screen."""
        if bottom - top < 4:      # a couple of px is a slope or a step, not a rope
            return
        for c in self.climbables:
            if abs(c["x"] - x) <= 3 and abs(c["bottom"] - bottom) <= 4:
                if not c.get("verified"):
                    c["top"] = min(c["top"], top)
                    c["top_known"] = c.get("top_known", True) or top_known
                c["reach"] = max(c.get("reach", 0.0), round(reach, 1))
                self.save()
                return
        c = {"x": round(x, 1), "bottom": round(bottom, 1), "top": round(top, 1),
             "reach": round(reach, 1), "seen": seen, "top_known": top_known,
             "verified": not seen}   # found by climbing = verified
        if source:
            c["source"] = source
        self.climbables.append(c)
        self.save()
        return c

    def from_level(self, y, tol=3):
        return [c for c in self.climbables if abs(c["bottom"] - y) <= tol]


def map_geometry(wz, tf):
    """Walls (stacked pieces joined: [(x, top, bottom)]) and floor pieces [(x0, y0, x1, y1)]
    in minimap px at grass level, for the controller's wall-height check and random hops."""
    import wzmaps
    cols = {}
    for x, a, b in wzmaps.walls(wz, tf):
        cols.setdefault(round(x, 2), []).append((a, b))
    walls = []
    for x, spans in cols.items():
        spans.sort()
        top, bot = spans[0]
        for a, b in spans[1:]:
            if a <= bot + 0.5:
                bot = max(bot, b)
            else:
                walls.append((x, top, bot))
                top, bot = a, b
        walls.append((x, top, bot))
    floors = [(tf.x(f[3]), tf.y(f[4]), tf.x(f[5]), tf.y(f[6])) for f in wz["footholds"] if f[5] > f[3]]
    return walls, floors


class Navigator:
    def __init__(self, controller):
        self.c = controller
        self.v = controller.vision
        self.v.view = None                     # (a big map's scrolling window: set below)
        frame = self.v.frame()
        self.v.player(frame)
        self.size_key = self._map_key()        # cheap; watched every tick for map changes
        self.map_title = self._read_title(frame)
        # the game's own map data (wzmaps.py): exact floors, ropes, portals - if the name and
        # minimap size point at exactly one map
        self.wz = self.wz_tf = None
        try:
            import detect
            detect.ALLOWED = None        # until the game data says which monsters live here
        except Exception:
            pass
        if self.map_title:
            try:
                import wzmaps
                mm = self.v.minimap
                mid = wzmaps.find(self.map_title[1], self.map_title[0], self._size(),
                                  minimap_rgb=frame[mm[1]:mm[3], mm[0]:mm[2]] if mm else None)
                for _ in range(4):
                    # one frame can be bad (right after the game window comes to the front:
                    # garbled title "Middlle Forest Im!", the minimap not drawn yet) - look again
                    if mid:
                        break
                    time.sleep(0.5)
                    frame = self.v.frame()
                    self.v.player(frame)
                    mm = self.v.minimap
                    self.map_title = self._read_title(frame) or self.map_title
                    mid = wzmaps.find(self.map_title[1], self.map_title[0], self._size(), verbose=True,
                                      minimap_rgb=frame[mm[1]:mm[3], mm[0]:mm[2]] if mm else None)
                    print(f"[map] looked again: name read as {self.map_title[1]!r} -> "
                          f"{'map ' + mid if mid else 'still no game data match'}")
                if mid:
                    self.wz = wzmaps.load(mid)
                    self.wz_tf = wzmaps.Transform(self.wz, self._size())
                    try:
                        import detect
                        from wz_sprites import class_name
                        kinds = {class_name(sp["name"]) for sp in self.wz["spawns"] if sp.get("name")}
                        # look-alikes the model names instead (map id -> extra kinds to accept)
                        kinds |= set(EXTRA_MOBS.get(str(mid).lstrip("0"), ()))
                        detect.set_allowed(kinds)
                    except Exception as ex:
                        print(f"[nav] monster list for this map not set: {ex}")
                    import minimapview
                    vf = minimapview.ViewFinder(self.wz, self._size())
                    if vf.scrolls:
                        # the minimap shows a window that scrolls with us: positions are turned
                        # into full-map coordinates from here on (capture.Vision.player)
                        self.v.view = vf
                        x0, y0, x1, y1 = self.v.minimap
                        vf.locate(frame[y0:y1, x0:x1])
                        print(f"[map] big map: the minimap shows a {self._size()[0]}x{self._size()[1]} window "
                              f"of {vf.full[0]:.0f}x{vf.full[1]:.0f} - following it (now at {vf.offset}, "
                              f"match {vf.score:.2f})")
                    self.map_title = (self.wz["street"] or self.map_title[0], self.wz["name"])
            except Exception as e:                       # no exported data: learn as before
                print(f"[map] game map data not used: {e}")
        self.c.geo_walls = self.c.geo_floors = None
        if self.wz:
            try:
                self.c.geo_walls, self.c.geo_floors = map_geometry(self.wz, self.wz_tf)
            except Exception as e:
                print(f"[map] walls/floors for the walker not set: {e}")
        self.map_key = map_slug(self.map_title[1]) if self.map_title else self.size_key
        if self.wz:
            # the official name, + the map id when another map shares it
            import wzmaps
            twins = [k for k, v in wzmaps.index().items() if v["name"] == self.wz["name"]]
            if len(twins) > 1:
                self.map_key += f"@{self.wz['id']:09d}"
        else:
            if self.map_key != self.size_key:
                self._adopt_size_files()
            self.map_key = self._check_same_map(self.map_key)
        self.layout = Layout(self.map_key)
        if self.layout.minimap_size is None:              # first time: remember its shape
            self.layout.minimap_size = self._size()
            if self.layout.path.exists():
                self.layout.save()
        print(f"map: {' / '.join(self.map_title) if self.map_title else '(name unreadable)'}"
              f" - saved as layouts/{self.map_key}*.json"
              + (f" - game data: map {self.wz['id']:09d}" if self.wz else " - no game data for it"))
        self.portals = find_portals(frame, self.v.minimap)
        if self.wz:
            # exact portal spots (and full-map coordinates on scrolling maps)
            self.portals = [(self.wz_tf.x(p["x"]), self.wz_tf.y(p["y"])) for p in self.wz["portals"]
                            if p["type"] != 0]
        self.scale = self.layout.scale or SCREEN_PER_MM

    def calibrate_scale(self, verbose=True):
        """Minimaps are drawn at different scales per map: measure it once from a jump."""
        if self.layout.scale:
            return self.layout.scale
        rises = []
        for _ in range(2):
            time.sleep(0.4)
            p0 = self.pos()
            if p0 is None:
                return self.scale
            ys = []
            self.c.jump()
            end = time.time() + 0.8
            while time.time() < end:
                p = self.pos()
                if p:
                    ys.append(p[1])
            if ys:
                rises.append(p0[1] - min(ys))
        if rises and 3 < min(rises) and max(rises) - min(rises) < 0.6:
            self.scale = self.layout.scale = round(JUMP_SCREEN_PX / (sum(rises) / len(rises)), 2)
            self.layout.save()
            if verbose:
                print(f"map scale: {self.scale} screen px per minimap px (jump rose {rises})")
        return self.scale

    def _read_title(self, frame):
        """The map's name from the minimap header (OCR, ~0.5 s): read it 3 times and keep
        the answer that came up most, so one misread doesn't start a new map file."""
        reads = []
        for k in range(3):
            f = frame if k == 0 else self.v.frame()
            t = read_map_title(f, self.v.minimap)
            if t:
                reads.append(t)
        if not reads:
            return None
        best = max(set(map_slug(n) for _, n in reads), key=lambda s: sum(map_slug(n) == s for _, n in reads))
        return next(t for t in reads if map_slug(t[1]) == best)

    def _adopt_size_files(self):
        """First visit under the map's name: carry over what was learned while files were
        named by minimap size (map_192x116_world.json -> henesyshuntinggroundi_world.json)."""
        import shutil
        if any(LAYOUTS.glob(f"{self.map_key}*.json")):
            return
        for f in LAYOUTS.glob(f"{self.size_key}*.json"):
            rest = f.name[len(self.size_key):]
            if rest == ".json" or rest.startswith("_"):
                shutil.copy(f, LAYOUTS / f"{self.map_key}{rest}")
                print(f"[map] {f.name} -> {self.map_key}{rest}")

    def _size(self):
        x0, y0, x1, y1 = self.v.minimap
        return [x1 - x0, y1 - y0]

    def _check_same_map(self, key):
        """Map identity = its name *and* its minimap's size. OCR wobbles on the end of a name
        ("Hunting Ground I" reads "Ground!", "Ground I"; "... II" reads "Ground !" or
        "Ground I!"), and two maps can read alike. So: a saved map of the same name family
        (name without trailing I/l/1/!) whose minimap is this size is this map; same name but
        a different size is a different map and gets "@WxH" files of its own."""
        if key == self.size_key:
            return key
        import difflib
        w, h = self._size()
        fits = lambda size: size and abs(size[0] - w) <= 3 and abs(size[1] - h) <= 3
        family = lambda k: k.split("@")[0].rstrip("il1")
        # OCR also slips inside a name ("Middle" read as "Middlle" on one run and right on the
        # next - which started Kerning City Middle Forest II over from nothing): names this close
        # with a minimap of the same size are the same map
        alike = lambda a, b: a == b or (min(len(a), len(b)) >= 10
                                        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9)
        learned = lambda k: (LAYOUTS / f"{k}_world.json").stat().st_size             if (LAYOUTS / f"{k}_world.json").exists() else 0
        same = []
        for f in LAYOUTS.glob("*.json"):
            k = f.stem
            if "_" in k or not alike(family(k), family(key)):   # (a map's main file only)
                continue
            size = Layout(k).minimap_size
            if fits(size):
                same.append(k)
        if same:
            found = max(same, key=lambda k: (learned(k), k == key))   # the one that knows most
            if found != key:
                print(f"[map] the name read as {key}; it's the saved map {found} (same name, same minimap size)")
            return found
        if Layout(key).minimap_size:                     # same name, different size, nothing saved
            alt = f"{key}@{w}x{h}"
            print(f"[map] the name reads like {key}, but its minimap is {w}x{h} - a different map: "
                  f"saving it as {alt}")
            return alt
        return key

    def _map_key(self):
        x0, y0, x1, y1 = self.v.minimap
        return f"map_{x1 - x0}x{y1 - y0}"

    def map_changed(self, persist=3.0):
        """True once the minimap has been missing (loading screen) or showed a different map
        for `persist` seconds in a row - a mouse pointer or tooltip over the minimap hides it
        for a moment, and that isn't a map change."""
        self.v.player()
        odd = self.v.minimap is None or self._map_key() != self.size_key
        now = time.time()
        if not odd:
            self._odd_since = None
            return False
        if getattr(self, "_odd_since", None) is None:
            self._odd_since = now
        return now - self._odd_since >= persist

    def pos(self):
        return self.v.player()

    def near_portal(self, x, y):
        # 14 px of margin was for portal icons read off the minimap (drawn up to ~6 px off);
        # with exact spots from the game data 2 px is enough - the wide margin made the bot
        # refuse to hold Up at a rope 13 px from a hidden portal (The Forest South of Ellinia)
        guard = PORTAL_GUARD_EXACT if getattr(self, "wz", None) else PORTAL_GUARD
        return any(abs(px - x) <= guard and abs(py - y) <= 10 for px, py in self.portals)

    def _climb_until_stop(self, key="up", settle=0.35, timeout=8.0):
        """Hold key until the vertical position stops changing. Returns final pos."""
        self.c.down(key)
        last = self.pos()
        last_change = time.time()
        end = time.time() + timeout
        try:
            while time.time() < end:
                time.sleep(0.03)
                self.c.down(key)
                p = self.pos()
                if p and last and abs(p[1] - last[1]) >= 0.5:
                    last, last_change = p, time.time()
                elif time.time() - last_change > settle:
                    break
        finally:
            self.c.up(key)
        return self.pos()

    def up_jump(self, x, verbose=False):
        """Line up under x with short taps, jump straight up, hold Up to catch the rope."""
        self.c.move_to(x, tol=1.2, timeout=4)
        self.c.nudge_to(x, tol=0.5)
        time.sleep(0.12)
        p0 = self.pos()
        if p0 is None:
            return False
        self.c.tap(self.c.keys["jump"], hold=0.08, after=0.05)
        self.c.down("up")
        time.sleep(0.75)                 # a plain jump has landed by now
        p1 = self.pos()
        if p1 and p1[1] < p0[1] - 1.5:
            if verbose:
                print(f"  up-jump grabbed the rope at x={p1[0]:.1f}")
            return True                  # Up stays held; caller keeps climbing
        self.c.up("up")
        if verbose:
            print(f"  up-jump at x={p0[0]:.1f} missed")
        return False

    def _sweep_grab(self, x, side, bounds, verbose, reach=2.5, jump=False):
        """Start `reach` px to one side of x and walk across it holding Up.

        Returns True once the character has grabbed something (rising without moving
        sideways); Up stays held so the caller can keep climbing.
        """
        lo, hi = (bounds[0] + 0.4, bounds[1] - 0.4) if bounds else (-1e9, 1e9)
        start_x = x + side * reach
        if not lo <= start_x <= hi:
            return False
        end_x = min(max(x - side * reach, lo), hi)
        if self.near_portal(x, (self.pos() or (0, 0))[1]):
            return False
        self.c.move_to(start_x, tol=0.8)
        time.sleep(0.15)
        p0 = self.pos()
        if p0 is None:
            return False
        direction = "left" if side > 0 else "right"
        self.c.down("up")
        deadline = time.time() + 3.0
        jumped_at = None
        recent = []           # (time, x): on a rope, x stops changing although we hold a direction
        # (rising alone isn't a grab: walking up a slope rises too - on The Forest South of
        # Ellinia every sweep "grabbed" the rope at x=38.8 and the bot stood still under it)
        still = lambda: len(recent) >= 3 and recent[-1][0] - recent[0][0] >= 0.15 and             max(r[1] for r in recent) - min(r[1] for r in recent) < 0.3
        try:
            while time.time() < deadline:
                self.c.down(direction)
                self.c.down("up")
                time.sleep(0.02)
                p = self.pos()
                if p is None:
                    break
                recent = [r for r in recent + [(time.time(), p[0])] if time.time() - r[0] <= 0.25]
                if jump:
                    # rope ends above head height: jump with Up held as we pass under it
                    if jumped_at is None and abs(p[0] - x) <= 1.2:
                        self.c.tap(self.c.keys["jump"], hold=0.08, after=0)
                        jumped_at = time.time()
                        continue
                    if jumped_at is None or time.time() - jumped_at < 0.75:
                        continue
                    if p[1] < p0[1] - 1.5 and still():
                        self.c.up(direction)
                        if verbose:
                            print(f"  grabbed at x={p[0]:.1f} with a jump")
                        return True
                    break
                if p[1] < p0[1] - 0.5 and still():
                    self.c.up(direction)
                    if verbose:
                        print(f"  grabbed at x={p[0]:.1f} sweeping {direction}")
                    return True
                if (side > 0 and p[0] <= end_x) or (side < 0 and p[0] >= end_x):
                    break
            if verbose:
                print(f"  sweep {direction} across x={x:.1f} found nothing")
        finally:
            self.c.up(direction)
        self.c.up("up")
        return False

    def descend_at(self, x, bounds=None, verbose=False):
        """From the top of a rope/ladder at x, climb down it to the bottom.

        Holding Down crouches instead of walking, so line up with short taps first.
        """
        lo, hi = (bounds[0] + 0.4, bounds[1] - 0.4) if bounds else (-1e9, 1e9)
        self.c.move_to(min(max(x, lo), hi), tol=1.5)
        for off in (0, 1, -1, 2, -2):
            tx = x + off
            if not lo <= tx <= hi:
                continue
            self.c.nudge_to(tx)
            time.sleep(0.15)
            p0 = self.pos()
            self.c.down("down")
            time.sleep(0.35)
            p1 = self.pos()
            if p0 and p1 and p1[1] > p0[1] + 0.5:
                end = self._climb_until_stop(key="down")
                if verbose:
                    print(f"  climbed down {p0} -> {end}")
                return True
            self.c.up("down")
        if verbose:
            print(f"  could not get onto the rope at x={x:.1f} from above")
        return False

    def jump_up_at(self, x, bounds=None, verbose=False):
        """Jump straight up onto a one-way platform overhead."""
        lo, hi = (bounds[0] + 0.5, bounds[1] - 0.5) if bounds else (-1e9, 1e9)
        self.c.move_to(min(max(x, lo), hi), tol=1.2)
        self.c.nudge_to(min(max(x, lo), hi), tol=1.0)
        time.sleep(0.15)
        p0 = self.pos()
        self.c.tap(self.c.keys["jump"], hold=0.12)
        time.sleep(0.8)
        p1 = self.pos()
        ok = bool(p0 and p1 and p1[1] < p0[1] - 2)
        if verbose:
            print(f"  jump up {p0} -> {p1}: {'ok' if ok else 'failed'}")
        return ok

    def step_up(self, edge_x, direction, verbose=False):
        """Up a step: walk into the wall at edge_x, then jump with the direction still held -
        how a player climbs a staircase. Against the wall the position is exact, so the jump
        can't start too far back (a running jump from 2.5 px out hit the 61 px wall of a step on
        A Hill West of Henesys and fell back every time). Returns True if we got higher."""
        p0 = self.pos()
        if p0 is None:
            return False
        jump = self.c.keys["jump"]
        try:
            self.c.down(direction)
            last, still_since, end = p0, None, time.time() + 4.0
            while time.time() < end:                # walk until the wall stops us
                time.sleep(0.03)
                self.c.down(direction)
                p = self.pos()
                if p is None:
                    continue
                if abs(p[0] - last[0]) < 0.2:
                    still_since = still_since or time.time()
                    if time.time() - still_since > 0.25:
                        break
                else:
                    still_since, last = None, p
            self.c.tap(jump, hold=0.1, after=0)
            time.sleep(0.6)                          # keep pushing toward the step in the air
        finally:
            self.c.up(direction)
        time.sleep(0.3)
        p1 = self.pos()
        ok = bool(p1 and p1[1] < p0[1] - 1.0)
        if verbose:
            print(f"  step up {direction} {p0} -> {p1}: {'ok' if ok else 'failed'}")
        return ok

    def jump_across(self, edge_x, direction, bounds=None, verbose=False, lead=1.3):
        """Running jump off the platform edge at edge_x toward `direction`, taking off `lead`
        minimap px before the edge (the dot lags 0.1-0.2 s behind: ~1-2 px at a run)."""
        sign = 1 if direction == "right" else -1
        lo, hi = (bounds[0] + 0.5, bounds[1] - 0.5) if bounds else (-1e9, 1e9)
        start = min(max(edge_x - sign * (lead + 2.2), lo), hi)     # a short run-up
        self.c.move_to(start, tol=1.0)
        time.sleep(0.1)
        p0 = self.pos()
        if p0 is None:
            return False
        self.c.down(direction)
        try:
            deadline = time.time() + 2.0
            while time.time() < deadline:
                self.c.down(direction)
                p = self.pos()
                # jump a little before the edge: the dot moves in whole px and lags, and at
                # -0.8 the character sometimes ran off the edge before the jump registered
                if p and sign * (p[0] - edge_x) >= -lead:
                    self.c.tap(self.c.keys["jump"], hold=0.12, after=0)
                    time.sleep(0.9)                          # keep running through the air
                    break
                time.sleep(0.015)
        finally:
            self.c.up(direction)
        time.sleep(0.4)
        p1 = self.pos()
        ok = bool(p1 and sign * (p1[0] - edge_x) > 2)
        if verbose:
            print(f"  jump {direction} {p0} -> {p1}: {'ok' if ok else 'failed'}")
        return ok

    def on_climbable(self, pos=None):
        """The known rope/ladder the character is currently hanging on, or None."""
        pos = pos or self.pos()
        if not pos:
            return None
        for c in self.layout.climbables:
            if abs(pos[0] - c["x"]) <= 1.5 and c["top"] + 0.5 < pos[1] < c["bottom"] - 0.5:
                return c
        return None

    def get_off_climbable(self):
        """If hanging on a rope/ladder, climb to its top. Returns True if we were on one."""
        before = self.pos()
        if self.on_climbable(before):
            after = self._climb_until_stop()
            # standing on a ledge beside the rope looks the same on the minimap;
            # only count it if holding Up actually moved us up
            return bool(before and after and after[1] < before[1] - 0.5)
        return False

    def hang_on(self, x, bounds=None, climb_for=0.5):
        """Grab the rope/ladder at x and stop part-way up (safe from ground monsters)."""
        for side in (1, -1):
            if self._sweep_grab(x, side, bounds, verbose=False):
                time.sleep(climb_for)
                self.c.up("up")
                return True
        return False

    def rope_chain(self, xs, bounds=None, log=print):
        """Climb the rope at xs[0], then jump from rope to rope (xs[1], ...) and climb the last
        one to its top. Ropes that end in mid-air (game data uf=0) are laid out like this as a
        way up. Jumping off a rope = direction + jump; holding Up in the air grabs the next one.
        Up is pressed only once clear of the rope we left, or it would grab that one again."""
        if not self.climb_at(xs[0], bounds=bounds):
            log(f"  couldn't grab the first rope at x={xs[0]:.1f}")
            return False
        jump = self.c.keys["jump"]
        for a, b in zip(xs, xs[1:]):
            d = "right" if b > a else "left"
            p0 = self.pos()
            if p0 is None:
                return False
            grabbed = False
            try:
                self.c.down(d)
                self.c.tap(jump, hold=0.08, after=0)
                up = False
                trace, t_jump = [], time.time()
                end = time.time() + 1.4
                sign = 1 if b > a else -1
                # Keep the direction held the whole way: letting go near the rope (as this
                # first did) stops the drift ~1 px short of it, and the character drops past.
                # A grab shows as the dot stopping on the rope's x and no longer falling
                # (Up is held, so it climbs); a miss keeps falling or drifts past.
                on_since = None
                while time.time() < end:
                    time.sleep(0.015)
                    p = self.pos()
                    if p is None:
                        continue
                    trace.append((round(time.time() - t_jump, 2), p[0], p[1]))
                    if not up and abs(p[0] - a) >= 1.0:
                        self.c.down("up")
                        up = True
                    if sign * (p[0] - b) > 2.0:
                        break                                # drifted past it
                    prev = trace[-2] if len(trace) > 1 else None
                    # (the dot moves in whole minimap px and sits up to ~1.3 px off a rope's x:
                    # on Forest I it hung at 116.5 on the rope at 117.8)
                    still = prev is not None and abs(p[0] - b) <= 1.6 and p[1] <= prev[2] + 0.05
                    if still:
                        on_since = on_since or (time.time(), p[1])
                        if time.time() - on_since[0] >= 0.25 and p[1] <= on_since[1] + 0.05:
                            grabbed = True
                            break
                    else:
                        on_since = None
            finally:
                self.c.up(d)
            if not grabbed:
                self.c.up("up")
                far = max(trace, key=lambda s: (s[1] - a) * (1 if b > a else -1), default=None)
                log(f"  missed the rope at x={b:.1f} (jumping from {a:.1f}, at y={p0[1]:.1f}): got as far as "
                    f"x={far[1] if far else '?'} at {far[0] if far else '?'} s; path {trace[:: max(1, len(trace) // 12)]}")
                return False
            self._climb_until_stop()                    # (presses Up itself)
        return True

    def leave_rope(self, direction):
        """Jump sideways off a rope/ladder that tops out with nothing to stand on."""
        self.c.down(direction)
        self.c.jump()
        time.sleep(0.5)
        self.c.up(direction)
        time.sleep(0.4)

    def grab_abort(self):
        """Between rope-grab tries: True (and Up let go) when the hunter wants to fight first -
        a monster right next to us. Kept trying to grab while being hit before."""
        chk = getattr(self, "grab_check", None)
        if chk is not None and chk():
            self.grab_aborted = True
            self.c.up("up")
            return True
        return False

    def climb_at(self, x, verbose=False, bounds=None):
        """Walk to a known climbable at minimap x and climb to its top.

        bounds=(x0, x1) keeps the alignment nudges on the current platform, so a rope at a
        platform's edge doesn't make us walk off it.
        """
        start = self.pos()
        self.grab_aborted = False
        # Ropes can only be grabbed within ~1 minimap px, and walking overshoots by 1-2 px,
        # so instead of stopping on the spot, walk slowly across it holding Up.
        known = [c for c in self.layout.climbables if abs(c["x"] - x) <= 1.5]
        # bottom end above the feet: jump first. (A rope is only grabbed from the ground near its
        # bottom end: on The Forest South of Ellinia ropes 1.5 and 2.5 px up were never caught by
        # walking across them holding Up - only by jumping at them. The jump also lines up with
        # small taps instead of sweeping, which walked off a small step.)
        high = bool(known) and known[0].get("reach", 0) > 0.8
        if high:
            # OriLevy/maple-bot's "up-jump": stand still right under the rope, jump, hold Up
            for off in (0, 0.5, -0.5, 1, -1):
                if bounds and not (bounds[0] + 0.4 <= x + off <= bounds[1] - 0.4):
                    continue
                if self.near_portal(x + off, (self.pos() or (0, 0))[1]):
                    continue
                if self.grab_abort():
                    return False
                if self.up_jump(x + off, verbose):
                    end = self._climb_until_stop()
                    if verbose:
                        print(f"  climbed {start} -> {end}")
                    return True
        order = ((1, True), (-1, True), (1, False), (-1, False)) if high else                 ((1, False), (-1, False), (1, True), (-1, True))
        for side, jump in order:
            if self.grab_abort():
                return False
            if self._sweep_grab(x, side, bounds, verbose, jump=jump):
                end = self._climb_until_stop()
                if verbose:
                    print(f"  climbed {start} -> {end}")
                return True
        # fallback: stand-and-press at small offsets
        if bounds:
            x = min(max(x, bounds[0] + 0.5), bounds[1] - 0.5)
        if not self.c.move_to(x, tol=0.6, verbose=verbose):
            return False
        for nudge in (0, 1, -1, 2, -2):
            p = self.pos()
            if p and self.near_portal(p[0] + nudge, p[1]):
                continue
            if nudge and bounds and not (bounds[0] + 0.5 <= x + nudge <= bounds[1] - 0.5):
                continue
            if self.grab_abort():
                return False
            if nudge:
                self.c.move_to(x + nudge, tol=0.5)
            time.sleep(0.15)  # let walking momentum settle
            p0 = self.pos()
            self.c.down("up")
            time.sleep(0.3)
            p1 = self.pos()
            if verbose:
                print(f"  up at x={p0[0] if p0 else None}: y {p0[1] if p0 else None} -> {p1[1] if p1 else None}")
            if p0 and p1 and p1[1] < p0[1] - 0.5:
                end = self._climb_until_stop()
                if verbose:
                    print(f"  climbed {start} -> {end}")
                return True
            self.c.up("up")
        return False

    def explore_up(self, direction, max_time=8.0, verbose=False, jump=False):
        """Walk in a direction holding Up until a rope/ladder is grabbed.

        jump=True also jumps every ~0.5 s (with Up held), which catches ropes whose bottom
        end hangs above head height. Records and climbs what it grabs. Returns True if we
        climbed, False if we hit a wall/edge.
        """
        start = self.pos()
        if start is None:
            return False
        floor_y = start[1]
        last_x, last_change = start[0], time.time()
        end = time.time() + max_time
        up_held = False
        next_jump = time.time() + 0.2
        airborne_until = 0.0
        try:
            self.c.down(direction)
            while time.time() < end:
                p = self.pos()
                if p is None:
                    return False
                if p[1] - floor_y > 3:
                    if verbose:
                        print("  fell off an edge while exploring")
                    return False
                # avoid portals: release Up while passing one
                want_up = not self.near_portal(p[0], p[1])
                if want_up and not up_held:
                    self.c.down("up")
                    up_held = True
                elif not want_up and up_held:
                    self.c.up("up")
                    up_held = False
                elif up_held:
                    self.c.down("up")
                self.c.down(direction)
                now = time.time()
                if jump and want_up and now >= next_jump:
                    self.c.tap(self.c.keys["jump"], hold=0.08, after=0)
                    airborne_until = now + 0.75      # a normal jump lands within ~0.7 s
                    next_jump = now + 1.0
                if jump and now < airborne_until:
                    time.sleep(0.02)
                    last_change = now                # mid-air: don't judge yet
                    continue
                if p[1] < floor_y - 1.5:
                    # still above the floor after any jump has landed: we grabbed something
                    self.c.up(direction)
                    grab_x = p[0]
                    top = self._climb_until_stop()
                    up_held = False
                    if top and floor_y - top[1] >= 4:
                        self.layout.add_climbable(grab_x, floor_y, top[1])
                        if verbose:
                            print(f"  found climbable at x={grab_x:.1f}: {floor_y:.1f} -> {top[1]:.1f}")
                        return True
                    if verbose and top:
                        print(f"  rose only {floor_y - top[1]:.1f} px at x={grab_x:.1f} (slope/step), not a rope")
                    return False
                if abs(p[0] - last_x) >= 0.5:
                    last_x, last_change = p[0], time.time()
                elif time.time() - last_change > 0.6:
                    if verbose:
                        print(f"  blocked at x={p[0]:.1f} while exploring {direction}")
                    return False
                time.sleep(0.02)
            return False
        finally:
            self.c.up(direction)
            if up_held:
                self.c.up("up")

    def go_up(self, toward_x=None, verbose=False, bounds=None):
        """Get to a higher level. Uses known climbables first, explores otherwise.

        bounds=(x0, x1) of the current platform: only ropes on this platform count
        (a rope at the same height on another platform is behind a wall or a gap).
        """
        p = self.pos()
        if p is None:
            return False
        known = [c for c in self.layout.from_level(p[1])
                 if bounds is None or bounds[0] - 1 <= c["x"] <= bounds[1] + 1]
        if known:
            target = toward_x if toward_x is not None else p[0]
            best = min(known, key=lambda c: abs(c["x"] - p[0]) + 0.5 * abs(c["x"] - target))
            if verbose:
                print(f"  using known climbable at x={best['x']}")
            if self.climb_at(best["x"], verbose=verbose, bounds=bounds):
                return True
        first = "right" if toward_x is not None and toward_x > p[0] else "left"
        other = "left" if first == "right" else "right"
        if self.near_portal(p[0], p[1]):
            # don't start a search with Up held on a portal: walk away from it first
            px = min(self.portals, key=lambda q: abs(q[0] - p[0]))[0]
            away = p[0] - (PORTAL_GUARD + 2) if px > p[0] else p[0] + PORTAL_GUARD + 2
            self.c.move_to(away, tol=1.5, timeout=4)
            first = "left" if px > p[0] else "right"
            other = "left" if first == "right" else "right"
        # walk holding Up first; then again jumping, for ropes that end above head height
        for d, jump in ((first, False), (other, False), (first, True), (other, True)):
            if self.map_changed():
                return False
            if self.explore_up(d, verbose=verbose, jump=jump):
                return True
            if self.pos() and self.pos()[1] > p[1] + 3:
                return False  # fell to a lower level; let the caller re-plan
        return False

    def drop_down(self, verbose=False, tries=2):
        """Down + jump to fall through the current platform (retries once)."""
        for _ in range(tries):
            if self._drop_once(verbose):
                return True
        return False

    def _drop_once(self, verbose):
        # auto-maple style: hold Down and tap Jump repeatedly until we actually start falling
        time.sleep(0.2)  # settle any walking momentum first
        p0 = self.pos()
        ok = False
        self.c.down("down")
        try:
            time.sleep(0.25)  # must be crouching before the jump, or it's a normal jump
            for _ in range(4):
                self.c.jump()
                time.sleep(0.25)
                p = self.pos()
                if p0 and p and p[1] > p0[1] + 1.5:
                    ok = True
                    break
        finally:
            self.c.up("down")
        time.sleep(0.35)      # land: falls are capped at the game's fallSpeed, so a long
        p1, still = self.pos(), 0     # drop takes a while - wait until the dot stops moving
        end = time.time() + 2.5
        while time.time() < end and still < 2:
            time.sleep(0.1)
            p2 = self.pos()
            still = still + 1 if (p1 and p2 and abs(p2[1] - p1[1]) < 0.3) else 0
            p1 = p2 or p1
        ok = bool(p0 and p1 and p1[1] > p0[1] + 2)
        if verbose:
            print(f"  drop down {p0} -> {p1}: {'ok' if ok else 'failed'}")
        return ok


if __name__ == "__main__":
    import sys

    from controller import Controller

    c = Controller()
    n = Navigator(c)
    print("map:", n.map_key, "portals:", n.portals, "player:", n.pos())
    print("known climbables:", n.layout.climbables)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "up":
        print("go_up:", n.go_up(float(sys.argv[2]) if len(sys.argv) > 2 else None, verbose=True))
    elif cmd == "explore":
        print("explore:", n.explore_up(sys.argv[2], verbose=True))
    elif cmd == "down":
        print("drop:", n.drop_down(verbose=True))
    print("player now:", n.pos())
