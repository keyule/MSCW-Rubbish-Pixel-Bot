"""Get to 21: take a brand-new character from the first map onward, one stage at a time.

    python bot/get21.py                 # work out where we are and carry on from there
    python bot/get21.py --jump=alt      # a different jump key than the profile's (default Space)
    python bot/get21.py --potion=delete # the key with HP potions (Eggs...) on it: drunk below 50% HP
    python bot/get21.py --job=mage      # the first job: warrior or mage (remembered, as on the app's page)
    python bot/get21.py --where         # only say which map and stage this is, press nothing

Every stage belongs to one map (or a few). When it starts, the bot reads the map from the
screen (minimap title + the game's map data), picks the stage for that map and runs it; when a
stage ends on another map it reads again and picks the next one. So it can be stopped and
started anywhere along the way.

Keys on the character: jump Space, move with the arrows, NPC chat N.
NPC dialogs: N opens the chat with the nearest NPC, Enter = Next / OK / pick the first quest
in the list, Y = Accept. Which button is showing is told from small pictures of the buttons
(templates/ui/npc_*.png).

The stages, in order: STAGES, near the end of this file (the app's Get to 21 page lists them).

It fights only on the stages that hunt. Walking to another map or to a quest NPC it walks past
monsters, and goes to a quiet ledge to rest when HP runs low.

Dying: it clicks Revive in Town, heals up in town, and walks back to the map of the last stage
it reached (logs/get21_progress.json).
"""
import glob
import json
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__":
    # hunt.py and stage_brain.py import get21: give them this module, not a second copy of it
    # (the copy's Died wasn't the one caught here: the character died and the run crashed)
    sys.modules["get21"] = sys.modules["__main__"]
import character
import travel
import weapon_reach
import wzmaps
from capture import hp_fraction, mp_fraction

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
UI = ROOT / "templates" / "ui"
SPRITES = ROOT / "templates" / "wz_sprites"
SHOTS = ROOT / "logs" / "get21"

# Each stage: the maps it covers, what it does there and where it ends up.
#   do="portal": go through the portals to map `to` (no fighting on the way)
#   do=<function>: run it (it gets a Run and returns True when the stage is done)
STAGES = []          # filled in below, once the stage functions exist


def stage_for(map_id, progress=None, finished=None):
    """(number from 1, stage) for this map, or (None, None) when no stage covers it yet. A map
    with more than one stage (A Split Road: Maria and Mai on the way out, Maria's reply and
    Mai's Training on the way back) gets the first one not before `progress` (the last stage
    started, logs/get21_progress.json) - else its first. A map whose stages are all behind
    `progress` gets none (the runner walks back to the last stage's map): reviving in
    Amherst during stage 11 re-ran stage 9 (Lucas) instead of going back to the field."""
    mine = [(i, st) for i, st in enumerate(STAGES, 1) if map_id in st["maps"]]
    if not mine:
        return None, None
    if progress:
        later = [(i, st) for i, st in mine if i >= progress]
        if later and later[0][0] == progress + 1 and finished is not None and finished < progress:
            # the next stage's map, but the last one started never finished: a new character died in
            # stage 7 (train to level 6 on Snail Hunting Ground III), rested on A Split Road on
            # the way back from Southperry, and carried on with stage 8 there - skipping the
            # training. Go back and finish it.
            return None, None
        if later and later[0][0] > progress + 1:
            # a stage further on than the next one: never skip ahead to it. Restarting in
            # Southperry mid-stage-10 (there for Biggs's quest) picked stage 12 (Shanks's
            # ship) - it would have sailed off with Biggs's quest never taken
            return None, None
        return later[0] if later else (None, None)
    return mine[0]


def no_way_back(mid, last):
    """True if stage `last` can't be gone back to from here, only on to the next one: the portal out
    of Todd's map and Shanks's ship go one way. (2027-01-01: a window over the game stopped stage 4 in
    its last portal; on Snail Hunting Ground I "going back to finish it" found no way, for good.)"""
    if not 1 <= last < len(STAGES):
        return False
    old, new = STAGES[last - 1]["maps"], STAGES[last]["maps"]
    if not old or not new or mid in old or travel.plan(mid, old[0]):
        return False
    return mid in new or bool(travel.plan(mid, new[0]))


def where():
    """(map id, map name) the character is on now - reads the screen, presses nothing."""
    try:
        mid = travel.current_map()
    except RuntimeError:
        # shops have no minimap box, only its title bar ("Victoria Road : Lith Harbor
        # Department Store"): read the name from that
        mid = _map_from_title()
        if mid is None:
            raise
    name = wzmaps.index().get(mid, {}).get("name", "?") if mid else None
    return mid, name


def _map_from_title():
    import capture
    f = capture.Vision().frame()
    if f is None:
        return None
    text = " ".join(t for t, _, _ in screen_lines(f, (10, 33, 350, 49), scale=2.0))
    # (letters and digits only: "Warriors' Sanctuary" - the OCR drops or mangles the ')
    key = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    name = key(text.split(":")[-1])
    if len(name) < 4:
        return None
    # (the bar's buttons read as junk after the name: the longest map name it starts with)
    hits = [(len(key(v["name"])), mid) for mid, v in wzmaps.index().items()
            if len(key(v.get("name", ""))) >= 4 and name.startswith(key(v["name"]))]
    if not hits:
        return None
    best = max(hits)[0]
    top = [mid for n, mid in hits if n == best]
    return top[0] if len(top) == 1 else None


def game_keys(jump=None, potion=None):
    """The keys from the app profile (PROFILE_NAME, else the active one), with an optional
    jump key on top."""
    s = profile_settings()
    k = dict(s.get("keys") or {})
    if jump:
        k["jump"] = jump
    k["potion"] = potion or ""       # (the profile's potion key is the main character's)
    k.setdefault("npc", "n")
    k.setdefault("chair", "j")       # (the user's chair from Pio, for resting)
    return k


# ---- jumping: learning to take off further back (get21 only) ------------------------------
# A running jump up that starts right at a floor's end can walk off the edge before the jump
# comes out (East Entrance to Mushroom Town: 30 misses, then made from 2.6 px back). get21's
# route planners learn to take off further back. Since 2026-12-19 the main bot uses it too:
# hunt.py installs it (_install_explorer) when it's imported.
UNSEEN_RELEARN = 6.0     # ... and before learning its name tag again
WALK_GAP_MAX = 0.6       # minimap px (~10 world px): wider gaps between floors aren't walks
LEAP_EDGE_MARGIN = 1.5   # minimap px (~24 world px): the least distance from the edge a leap
                         # takes off at, where the floor is long enough
LEAP_EDGE_MARGIN_EXACT = 0.6   # ... with the exact position from the screen (screenpos.py)
WALL_JUMP_MAX = 70    # world px: the highest step a Beginner gets up by jumping against it
STAIR_LEAD = 0.6      # minimap px (~10 world px) before a stair's riser to tap jump, mid-run
STAIR_GAP_LEAD = 1.7  # minimap px before the end to tap jump where the next step has a gap
                      # in front of it (nothing to run into: STAIR_LEAD ran off the end)
STAIR_JUMP_GAP = 0.45 # s after a jump before the next (still in the air till then)
STAIR_PUSHED_NEAR = 1.2  # minimap px: stopped this close to a riser = pushed against it
STAIR_DEBUG = False   # log each stair jump (where, why) and why the run ended
TAKEOFF_FILE = ROOT / "layouts" / "get21_takeoff.json"
_takeoff = None


def _takeoff_store():
    global _takeoff
    if _takeoff is None:
        try:
            _takeoff = json.loads(TAKEOFF_FILE.read_text())
        except (OSError, ValueError):
            _takeoff = {}
    return _takeoff


def _install_explorer():
    import explore

    if getattr(explore.Explorer, "_get21", False):
        return

    class Get21Explorer(explore.Explorer):
        _get21 = True

        def _map_key(self):
            return f"{self.n.wz['id']:09d}" if getattr(self.n, "wz", None) else str(getattr(self.n, "size_key", ""))

        def rebuild(self):
            super().rebuild()
            g, backs = self.graph, _takeoff_store().get(self._map_key(), {})
            plain = g.moves

            avoid = AVOID_FLOORS.get(self._map_key(), set())

            def moves(p, plain=plain):
                out = []
                for q, (kind, x) in plain(p):
                    if q.id in avoid:
                        continue                  # (a walled-in trap, like Phil's booth)
                    if kind == "walk" and max(q.x0 - p.x1, p.x0 - q.x1) > WALK_GAP_MAX:
                        # a "walk" over a gap with no floor in it (Snail Hunting Ground II:
                        # 10177 -> 10203 over 102 px, 10095 -> 10159 over 192 px): it walked off
                        # the end, fell to the bottom, climbed the rope and did it again, for
                        # minutes. Not a walk - leave it to the jumps and ropes.
                        continue
                    if kind.startswith("leap_"):
                        sign = 1 if "_right_" in kind else -1
                        # (the stored push-back only without exact positions: with them the
                        # take-off is the simulated jump's, and drops off the edge were the jump
                        # going off late - 3 px back put 10101 -> 10052 where it can't land)
                        b = 0.0 if self.c.vision.exact() else (backs.get(f"{p.id},{q.id},{kind}") or 0.0)
                        # take off well short of the edge we leap off: walking overshoots by
                        # 1-2 px, and 0.3 px from the edge (Snail Hunting Ground II, 10203 ->
                        # 10198) it stepped off and fell to the bottom floor every time, before
                        # the leap even started - so it never counted as a failure
                        edge = p.x1 if sign > 0 else p.x0
                        base = LEAP_EDGE_MARGIN_EXACT if self.c.vision.exact() else LEAP_EDGE_MARGIN
                        margin = min(base + b, max(0.3, (p.x1 - p.x0) / 2 - 0.2))
                        if sign * (edge - x) < margin:
                            x = edge - sign * margin
                        x = round(min(max(x, p.x0 + 0.3), p.x1 - 0.3), 1)
                    out.append((q, (kind, x)))
                return out
            g.moves = moves

        def wall_jump(self, cur, nxt, kind):
            """The step up is right against our floor (a wall no taller than a jump): walk up
            to the wall and jump while holding toward it - what a player does. The planner's
            running leap from further back kept failing at A Split Road's west staircase (60 px
            steps): it hit the wall face, or the shrooms on the ledge bumped it back, and it got
            beaten to death retrying."""
            right = "_right_" in kind
            touch = abs(nxt.x0 - cur.x1) <= 1.0 if right else abs(nxt.x1 - cur.x0) <= 1.0
            if not touch:
                return False
            edge = cur.x1 if right else cur.x0
            rise = cur.level_at(edge) - nxt.level_at(nxt.x0 if right else nxt.x1)  # minimap px
            k = self.n.wz_tf.k if getattr(self.n, "wz_tf", None) else 16
            if not (0 < rise * k <= WALL_JUMP_MAX):
                return False
            d = "right" if right else "left"
            c = self.c
            for i in range(3):
                c.move_to(edge - (0.8 if right else -0.8), tol=1.0, timeout=4)
                c.down(d)                                  # pressed against the wall
                time.sleep(0.15)
                c.tap(c.keys["jump"], hold=0.12, after=0.0)
                time.sleep(0.75)
                c.up(d)
                c.release_all()
                time.sleep(0.25)
                self.observe()
                _, q = self.here()
                if q is not None and q.id == nxt.id:
                    self.log(f"  [get21] up the step {cur.id} -> {nxt.id} by jumping against the wall")
                    return True
            return False

        def stair_chain(self, cur, route):
            """The steps up at the start of route that make a staircase: each move a jump or
            leap the same way onto a floor that touches the last one, no taller than a jump
            (WALL_JUMP_MAX). Returns (+1/-1, [(from, to, kind, x)])."""
            k = self.n.wz_tf.k if getattr(self.n, "wz_tf", None) else 16
            chain, a, d = [], cur, None
            for q, (kind, x) in route:
                if not kind.startswith(("leap_", "jump_")) or kind == "jump_up":
                    break
                dd = 1 if "right" in kind else -1 if "left" in kind else 0
                if not dd or (d is not None and dd != d):
                    break
                d = dd
                touch = abs(q.x0 - a.x1) <= 1.0 if d > 0 else abs(q.x1 - a.x0) <= 1.0
                edge = a.x1 if d > 0 else a.x0
                rise = a.level_at(edge) - q.level_at(q.x0 if d > 0 else q.x1)
                if not touch or not (0 < rise * k <= WALL_JUMP_MAX):
                    break
                chain.append((a, q, kind, x))
                a = q
            return d, chain

        def stairs_run(self, cur, d, chain):
            """Up a staircase the way a player does: hold the arrow the whole way and tap jump
            as each riser comes up (STAIR_LEAD before it, or as soon as we're pushed against
            it) - one smooth run. Each step used to be its own move: walk to a take-off point,
            stop, leap, look where it landed (often a miss, then the jump-against-the-wall
            fallback) - Southperry's stairs to Shanks went stop-start, step by step.
            Returns True if it got at least one step up."""
            c, g = self.c, self.graph
            dname = "right" if d > 0 else "left"
            jump = c.keys["jump"]
            floors = [cur] + [q for _, q, _, _ in chain]
            ids = [f.id for f in floors]
            # where to tap jump on each floor: a leap's planned take-off (the simulated jump - a
            # running jump needs it ~1.8 px before the end where there's a gap and no wall:
            # East Entrance to Mushroom Town's 10065 -> 10074 -> 10084, where STAIR_LEAD's 0.6 px
            # ran it off 10074's end every time), else STAIR_LEAD before the riser
            take = []
            for f, (_, q, kind, x) in zip(floors, chain):
                edge = f.x1 if d > 0 else f.x0
                gap = (q.x0 - f.x1) if d > 0 else (f.x0 - q.x1)
                if kind.startswith("leap_"):
                    take.append(x)
                elif gap > 0.3:
                    # a gap, no wall to run into: a running jump lands from ~0.7-2.7 px before
                    # the end there (simulated, 10101 -> 10052): tap in the middle of that
                    take.append(edge - d * STAIR_GAP_LEAD)
                else:
                    take.append(edge - d * STAIR_LEAD)
            best, jumps = 0, 0
            last_jump, last_x, still_since, top_since = 0.0, None, None, None
            progress_t = t0 = time.time()
            end = time.time() + 3.0 + 1.5 * len(chain)
            trace, why_end = [], "top reached"
            c.release_all()
            try:
                c.down(dname)
                while time.time() < end:
                    p = self.n.pos()
                    if p is None:
                        time.sleep(0.02)
                        continue
                    now = time.time()
                    q = g.at(*p)
                    i = ids.index(q.id) if q is not None and q.id in ids else None
                    if i is not None and i > best:
                        best, progress_t = i, now
                    # the top counts once we've stood on it a moment: mid-air over its riser the
                    # dot already reads as on it - letting go then dropped us back a step
                    if i == len(floors) - 1:
                        top_since = top_since or now
                        if now - top_since >= 0.15:
                            break
                    else:
                        top_since = None
                    if last_x is not None and abs(p[0] - last_x) < 0.12:
                        still_since = still_since or now
                    else:
                        still_since = None
                    last_x = p[0]
                    if i is not None and i < len(floors) - 1 and now - last_jump > STAIR_JUMP_GAP:
                        f = floors[i]
                        edge = f.x1 if d > 0 else f.x0
                        to_riser = (edge - p[0]) * d
                        ahead = c.vision.player_ahead(0.10) if c.vision.exact() else None
                        ax = ahead[0] if ahead else p[0] + d * 0.15
                        at_take = (ax - take[i]) * d >= 0
                        # (stopping counts as "against the riser" only near it: landing on a step
                        # stops us a moment too, and jumping there - 5 px short - was wasted)
                        pushed = (still_since is not None and now - still_since > 0.08
                                  and to_riser <= STAIR_PUSHED_NEAR)
                        if at_take or to_riser <= STAIR_LEAD or pushed:
                            c.tap(jump, hold=0.1, after=0.0)
                            jumps += 1
                            last_jump = now
                            trace.append(f"{now - t0:.2f}s on {f.id} {to_riser:+.2f}px "
                                         f"{'pushed' if pushed else 'lead'}")
                    if now - progress_t > 2.5:
                        why_end = f"no step gained for 2.5 s (on {q.id if q else 'air'})"
                        break                               # stuck: let the usual moves try
                    time.sleep(0.02)
                else:
                    why_end = "out of time"
            finally:
                c.up(dname)
                c.release_all()
            time.sleep(0.25)
            self.observe()
            _, here = self.here()
            reached = ids.index(here.id) if here is not None and here.id in ids else 0
            for a, q, kind, x in chain[:reached]:
                self.world.record(a.id, q.id, kind, x, True)
            if reached:
                self.rebuild()
                self.log(f"  [get21] up the stairs {' -> '.join(map(str, ids[:reached + 1]))} "
                         f"in one run ({jumps} jumps)" +
                         ("" if reached == len(chain) else f" - stopped at {here.id}"))
            if STAIR_DEBUG:
                self.log(f"    stairs: {why_end}; jumps: " + " | ".join(trace))
            return reached > 0

        def execute(self, cur, nxt, kind, x):
            # a staircase ahead (2+ steps up the same way): one run up it, not step by step
            tgt = getattr(self, "target", None)
            if kind.startswith(("leap_", "jump_")) and tgt is not None:
                route = self.graph.route(cur, tgt) or []
                if route and route[0][0].id == nxt.id:
                    d, chain = self.stair_chain(cur, route)
                    if len(chain) >= 2 and self.stairs_run(cur, d, chain):
                        return True
            ok = super().execute(cur, nxt, kind, x)
            if ok or not kind.startswith("leap_"):
                return ok
            self.observe()
            _, still = self.here()
            if still is not None and still.id == cur.id and self.wall_jump(cur, nxt, kind):
                return True
            p, _ = self.here()
            if p is None:
                return ok
            start = cur.level_at(min(max(p[0], cur.x0), cur.x1))
            goal = nxt.level_at(min(max(p[0], nxt.x0), nxt.x1))
            # ended below the start floor, and below the goal too: it fell off before (or
            # instead of) jumping - up or down
            if p[1] > start + 2.0 and p[1] > goal + 2.0:
                st = _takeoff_store().setdefault(self._map_key(), {})
                k = f"{cur.id},{nxt.id},{kind}"
                b = min(3.0, st.get(k, 0.0) + 1.0)
                if b != st.get(k):
                    st[k] = b
                    TAKEOFF_FILE.write_text(json.dumps(_takeoff_store(), indent=1))
                    self.log(f"  [get21] dropped off the edge before jumping - next time taking "
                             f"off {b:.1f} px further back")
                    self.rebuild()
            return ok

    explore.Explorer = Get21Explorer


# ---- game data: NPCs on a map ---------------------------------------------------------------
_npc_names = None


def npcs(mid):
    """[{"id", "name", "x", "y"}] - the NPCs standing on map `mid`, from Map.wz (world px)."""
    global _npc_names
    import wzread
    if _npc_names is None:
        s = wzread.WzFile(glob.glob(str(DATA / "String" / "String_0*.wz"))[0])
        _npc_names = {int(k): v.get("name", "") for k, v in s.image("Npc.img").items() if isinstance(v, dict)}
    img = f"{int(mid):09d}.img"
    for f in sorted(glob.glob(str(DATA / "Map" / "Map" / f"Map{img[0]}" / f"Map{img[0]}_0*.wz"))):
        wz = wzread.WzFile(f)
        if img in wz.names():
            out = []
            for v in (wz.image(img).get("life") or {}).values():
                if isinstance(v, dict) and v.get("type") == "n":
                    out.append({"id": int(v["id"]), "name": _npc_names.get(int(v["id"]), ""),
                                "x": v["x"], "y": v.get("cy", v.get("y"))})
            return out
    return []


def npc(mid, name):
    return next((p for p in npcs(mid) if p["name"].lower() == name.lower()), None)


# Where to stand to talk to an NPC, when not on its own spot (world px, map id + name). Phil
# stands in Lith Harbor's ticket booth: a floor boxed in by walls and a roof, 21 px above the
# ground - walking to his spot jumped the character into it, walled in and its name tag hidden.
# Talking works from the ground beside the booth (nearer him than Jane).
NPC_STAND = {("010000000", "phil"): (700, 347)}
# floors the route planner must never use (map id -> platform ids): Phil's booth floor
AVOID_FLOORS = {"010000000": {166}}


# ---- seeing things on screen ----------------------------------------------------------------
_ui = {}


PARK_AT = (690, 50)    # game-frame px: sky under the title bar - no dialog or button there


def park_mouse(c):
    """Move the pointer to an empty spot so it doesn't cover buttons the bot looks for."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        from mouse import Mouse
        Mouse(vision=c.vision, focus_window=False).move_to(*PARK_AT)
        time.sleep(0.1)
    except Exception:
        pass


def ui_find(frame, name, thr=0.8):
    """Centre (x, y) of a UI picture (templates/ui/<name>.png) on the frame, or None."""
    t = _ui.get(name)
    if t is None:
        t = _ui[name] = cv2.imread(str(UI / f"{name}.png"))
    r = cv2.matchTemplate(frame, t, cv2.TM_CCOEFF_NORMED)
    _, mx, _, (x, y) = cv2.minMaxLoc(r)
    return (x + t.shape[1] // 2, y + t.shape[0] // 2) if mx >= thr else None


class MobFinder:
    """Finds one kind of monster by its sprite frames from the game data (for monsters the
    detector was never trained on, like the tutorial ones). Each hit: (centre x, bottom y,
    score) in screen px."""
    THR = 0.6

    def __init__(self, cls):
        self.t, self.half = [], []
        for p in sorted((SPRITES / cls).glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            for im in (img, img[:, ::-1]):            # facing either way
                # RGB, like the frames. (These were left in OpenCV's BGR: a clear Jr. Sentinel
                # scored 0.67 instead of 1.0, and one just hit or half hidden by us fell under
                # the limit - "it's gone", one punch and off to the next.)
                rgb = np.ascontiguousarray(im[:, :, 2::-1])
                m = (im[:, :, 3] > 128).astype(np.uint8) * 255
                self.t.append((rgb, cv2.merge([m, m, m])))
                if not p.stem.startswith("hit"):
                    hm = (cv2.resize(m, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) > 128).astype(np.uint8) * 255
                    self.half.append((cv2.resize(rgb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA),
                                      cv2.merge([hm, hm, hm])))
        if not self.t:
            raise FileNotFoundError(f"no sprites for {cls} in {SPRITES} (python bot/wz_sprites.py)")

    @staticmethod
    def _peaks(f, templates, thr, most=8):
        """[(centre x, bottom y, score)] in f, best first."""
        best = None
        for img, mask in templates:
            if img.shape[0] > f.shape[0] or img.shape[1] > f.shape[1]:
                continue
            r = cv2.matchTemplate(f, img, cv2.TM_CCOEFF_NORMED, mask=mask)
            r[~np.isfinite(r)] = 0
            best = r if best is None else np.maximum(best[:r.shape[0], :r.shape[1]], r[:best.shape[0], :best.shape[1]])
        if best is None:
            return []
        h, w = templates[0][0].shape[:2]
        hits = []
        for _ in range(most):
            _, mx, _, (x, y) = cv2.minMaxLoc(best)
            if mx < thr:
                break
            hits.append((x + w // 2, y + h, float(mx)))
            best[max(0, y - h):y + h, max(0, x - w):x + w] = -1
        return hits

    def find(self, frame, top=40, bottom=650, near=None):
        """near=(x0, y0, x1, y1): only look there (~10 ms). Otherwise the whole screen: at half
        size first, then each find checked at full size (the old full-size search took 0.4 s a
        look - we walked 50 px meanwhile, into the monster)."""
        if near is not None:
            x0, y0 = max(0, int(near[0])), max(top, int(near[1]))
            x1, y1 = min(frame.shape[1], int(near[2])), min(bottom, int(near[3]))
            if x1 - x0 < 50 or y1 - y0 < 75:
                return []
            return [(x0 + x, y0 + y, s) for x, y, s in self._peaks(frame[y0:y1, x0:x1], self.t, self.THR)]
        small = cv2.resize(frame[top:bottom], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        hits = []
        for x, y, _ in self._peaks(small, self.half, self.THR - 0.15):
            x, y = 2 * x, top + 2 * y
            got = self.find(frame, top, bottom, near=(x - 45, y - 90, x + 45, y + 20))
            if got and all(abs(got[0][0] - h[0]) > 20 or abs(got[0][1] - h[1]) > 20 for h in hits):
                hits.append(got[0])
        return hits


QUEST_BOX = (1150, 128, 1378, 420)     # the Quest Helper, top right (window px; tall enough for 4-5 quests)
_ocr = None


class QuestReader:
    """Reads the Quest Helper on its own thread while hunting: ask(frame) hands it the picture and
    returns what it read last. Reading takes ~150 ms, and the hunt stood still for it, all keys
    let go, every few seconds."""

    NOTHING = {"lines": [], "counts": []}

    def __init__(self):
        self.last, self._frame, self._on = self.NOTHING, None, True
        self._go = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="quest reader").start()

    def _run(self):
        ocr = None                                    # (its own: the main one may be busy)
        while self._on:
            self._go.wait(1.0)
            self._go.clear()
            frame, self._frame = self._frame, None
            if frame is not None:
                try:
                    if ocr is None:
                        from capture import make_ocr
                        ocr = make_ocr()
                    self.last = quest_helper(frame, ocr)
                except Exception as e:                # (one odd picture: the next one will do)
                    print(f"  [get21] couldn't read the Quest Helper: {e}")

    def ask(self, frame):
        self._frame = frame
        self._go.set()
        return self.last

    def stop(self):
        self._on = False
        self._go.set()


def read_helper(run):
    """The Quest Helper now - or, while hunting, as last read a few seconds ago."""
    frame, reader = run.c.vision.frame(), getattr(run, "reader", None)
    return reader.ask(frame) if reader is not None else quest_helper(frame)


def quest_helper(frame, _ocr_=None):
    """{"lines": [...], "counts": [(have, need, what), ...]} read from the Quest Helper."""
    global _ocr
    if _ocr is None and _ocr_ is None:
        from capture import make_ocr
        _ocr = make_ocr()
    x0, y0, x1, y1 = QUEST_BOX
    crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res, _ = (_ocr_ or _ocr)(np.ascontiguousarray(crop[..., ::-1]))
    lines = [t for _, t, _ in sorted(res or [], key=lambda r: r[0][0][1])]
    counts = []
    for t in lines:
        # the OCR often reads the "/" of "0 / 3" as 1, l or |
        m = re.match(r"\s*(\d+)\s*[/|lI1]\s*(\d+)\s*(\D.*)", t)      # (the space after it is often lost)
        if m:
            counts.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))
    return {"lines": lines, "counts": counts}


# ---- NPC dialogs with choices (quizzes) ----------------------------------------------------
def dialog_box(frame):
    """(x0, y0, x1, y1) of the open NPC dialog (from its END CHAT button), or None."""
    e = ui_find(frame, "npc_endchat")
    if e is None:
        return None
    H, W = frame.shape[:2]
    return (max(0, e[0] - 48), max(0, e[1] - 240), min(W, e[0] + 477), min(H, e[1] + 20))


def dialog_options(frame):
    """The choices on the open dialog page: [(text, (x, y) screen centre)] top to bottom, and
    the index the red pointer is on (None if none). Choices are written in blue, the question
    in black - that's how they're told apart."""
    global _ocr
    box = dialog_box(frame)
    if box is None:
        return [], None
    if _ocr is None:
        from capture import make_ocr
        _ocr = make_ocr()
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    res, _ = _ocr(np.ascontiguousarray(crop[..., ::-1]))
    opts = []
    for quad, text, _ in sorted(res or [], key=lambda r: r[0][0][1]):
        qx0 = int(min(p[0] for p in quad)); qx1 = int(max(p[0] for p in quad))
        qy0 = int(min(p[1] for p in quad)); qy1 = int(max(p[1] for p in quad))
        if qx0 < 150 or qx0 > 330 or qy1 > crop.shape[0] - 40:   # (name tag; NEXT; buttons)
            continue
        px = crop[qy0:qy1, max(qx0, 0):qx1].reshape(-1, 3).astype(int)
        ink = px[px.sum(axis=1) < 400]                  # the letters, not the paper
        if len(ink) < 5:
            continue
        r, g, b = np.median(ink, axis=0)
        if b > r + 60 and b > g + 60:                   # blue = a choice
            t = re.sub(r"^[>\s.]+|[\s.]+$", "", text)
            opts.append((t, (x0 + (qx0 + qx1) // 2, y0 + (qy0 + qy1) // 2), (qy0 + qy1) // 2))
    sel = None
    for i, (_, _, cy) in enumerate(opts):
        m = crop[max(0, cy - 6):cy + 6, 160:185].reshape(-1, 3).astype(int)
        if ((m[:, 0] > 190) & (m[:, 1] < 90) & (m[:, 2] < 90)).sum() >= 3:   # the red pointer
            sel = i
    return [(t, xy) for t, xy, _ in opts], sel


# Rain's Maple Quiz, answers from the user (picked by their words - the order of the choices
# on screen isn't the order the user listed them in)
RAIN_ANSWERS = [r"\bup arrow", r"yes\b", r"\bequip", r"\bsleep", r"\blevel\s*10\b",
                r"(^|\D)5\s*points?\b", r"southperry",
                r"maple quiz"]                         # (the menu: the quiz, not "Talk to Rain")


def answer_dialog(run, answers, pages=40):
    """Go through an open NPC dialog choosing, on each page with choices, the one matching
    one of `answers` (regexes, any case); Y on an Accept page, Enter otherwise. A page of
    choices none of which matches: stop there (Esc) rather than guess. Returns "done",
    "unknown" (a page it couldn't answer) or "none" (no dialog open)."""
    c, log = run.c, run.log
    if dialog_box(c.vision.frame()) is None:
        return "none"
    for _ in range(pages):
        time.sleep(1.6)                                  # the text types itself out
        f = c.vision.frame()
        if dialog_box(f) is None:
            return "done"
        if ui_find(f, "npc_accept"):
            log("  [get21] accepting (Y)")
            c.tap("y")
            continue
        opts, sel = dialog_options(f)
        if not opts:
            c.tap("enter")
            continue
        texts = [t.lower() for t, _ in opts]
        pick = next((i for i, t in enumerate(texts) for a in answers if re.search(a, t)), None)
        if pick is None and all(re.search(r"^talk\s*to", t) for t in texts):
            c.tap("esc")                                 # (only small talk on offer: nothing to do)
            return "nothing"
        if pick is None:
            log(f"  [get21] no answer I know among {[t for t, _ in opts]} - stopping the chat")
            run.shot("unknown_question")
            c.tap("esc")
            return "unknown"
        for _ in range(6):                               # move the red pointer onto it
            if sel == pick:
                break
            c.tap("down" if sel is None or sel < pick else "up")
            time.sleep(0.25)
            _, sel = dialog_options(c.vision.frame())
        if sel != pick:
            log(f"  [get21] couldn't put the pointer on {opts[pick][0]!r} - stopping the chat")
            c.tap("esc")
            return "unknown"
        log(f"  [get21] choosing {opts[pick][0]!r}")
        c.tap("enter")
    c.tap("esc")
    return "done"


# ---- crates (reactors in the map data: Pio's quest) -------------------------------------------
CRATE_ID = "0000001"     # the wooden crate's reactor id (Map.wz)


def reactors(mid, rid=CRATE_ID):
    """[(x, y)] world px of the reactors `rid` on map `mid` (Map.wz)."""
    import wzread
    img = f"{int(mid):09d}.img"
    for f in sorted(glob.glob(str(DATA / "Map" / "Map" / f"Map{img[0]}" / f"Map{img[0]}_0*.wz"))):
        wz = wzread.WzFile(f)
        if img in wz.names():
            return [(v["x"], v["y"]) for v in (wz.image(img).get("reactor") or {}).values()
                    if isinstance(v, dict) and str(v.get("id")) == rid]
    return []


# two looks: crate.png (the user's picture, framed) and crate2.png (the top of the plain one,
# above the grass that hides its bottom - next to Pio). (dx, dy) = picture's top-left to the
# crate's middle
CRATE_PICS = (("crate", (26, 26)), ("crate2", (21, 16)))


def crates_on_screen(frame, thr=0.8):
    """[(x, y)] screen centres of the crates in sight."""
    out = []
    for name, (dx, dy) in CRATE_PICS:
        t = _ui.get(name)
        if t is None:
            t = _ui[name] = cv2.imread(str(UI / f"{name}.png"))
        r = cv2.matchTemplate(frame, t, cv2.TM_CCOEFF_NORMED)
        for y, x in zip(*np.where(r >= thr)):
            c = (int(x) + dx, int(y) + dy)
            if all(abs(c[0] - o[0]) > 20 or abs(c[1] - o[1]) > 20 for o in out):
                out.append(c)
    return out


# ---- the character's level --------------------------------------------------------------------
class Level:
    """The level on the status bar, and its level-ups in the log. Hidden for a moment: the last one."""

    def __init__(self, log=print):
        self.log, self.last = log, None

    def read(self, frame):
        lv = character.read_level(frame)
        if lv is not None:
            if self.last is not None and lv > self.last:
                self.log(f"[get21] level up: {lv}")
            self.last = lv
        return self.last


# ---- one run of the stages ------------------------------------------------------------------

SLIDE_PX = 8          # px it keeps sliding after the arrow is let go


class Puncher:
    """Walking up to a Tutorial Jr. Sentinel with the arrow held, and which way we face (turning
    is an arrow tap = a step, so only when needed). Everything else is fought by the hunting loop
    (stage_brain.py)."""

    def __init__(self, c):
        self.c = c
        self.facing = None
        self.walking = None           # the arrow held down by walk_in

    def forget(self):
        """We walked somewhere: the facing is whatever the last move left."""
        self.stop_walk()
        self.facing = None

    def walk_in(self, dx):
        """Walk toward a monster dx px away (signed) with the arrow HELD, like a player."""
        d = "right" if dx > 0 else "left"
        if self.walking != d:
            if self.walking:
                self.c.up(self.walking)
            self.c.down(d)
            self.walking = d
        self.facing = d

    def stop_walk(self):
        if self.walking:
            self.c.up(self.walking)
            self.walking = None


PROFILE_NAME = "Get to 21"   # the app profile these stages take their settings from (if it
                             # exists - else the app's active profile)
_profile_cache = {"mtime": None, "s": {}}


def profile_settings():
    """The settings of the app profile PROFILE_NAME (or the active one), from settings.json -
    re-read whenever the file changes, so edits in the app apply mid-run."""
    path = ROOT / "settings.json"
    try:
        mt = path.stat().st_mtime
    except OSError:
        return _profile_cache["s"]
    if mt != _profile_cache["mtime"]:
        try:
            raw = json.loads(path.read_text())
        except (OSError, ValueError):
            return _profile_cache["s"]          # (mid-write: keep the last good copy)
        store = raw.get("_profiles") or {}
        want = next((n for n in store if n.lower() == PROFILE_NAME.lower()), None)
        if want and raw.get("_active") != want:
            s = dict(store[want])
        else:
            s = {k: v for k, v in raw.items() if k not in ("_profiles", "_active")}
            want = raw.get("_active") or "settings"
        s["_name"] = want
        _profile_cache.update(mtime=mt, s=s)
    return _profile_cache["s"]


def apply_profile(run):
    """Potions, skill key and per-monster rules from the app profile (Settings and Monsters
    tabs): run.hp_pot / mp_pot / skill / mob_rules. Logs when they change."""
    s = profile_settings()

    def frac(k, d):
        try:
            return min(0.95, max(0.0, float(s.get(k, d))))
        except (TypeError, ValueError):
            return d
    hp_key = (s.get("potion_key") or "").strip().lower()
    mp_key = (s.get("mp_potion_key") or "").strip().lower()
    cls = getattr(run, "cls", None) or s.get("profile") or "swordsman"
    skill = (((s.get("profiles") or {}).get(cls) or {}).get("skill") or "").strip().lower()
    rules = dict(s.get("mob_rules") or {})
    run.spell_range = None
    if skill and cls not in weapon_reach.MELEE:       # from afar, and nothing but the skill: a wand hits
        run.spell_range = float(weapon_reach.range_of(s, cls))                      # softly, and up close
        rules = {k: v for k, v in rules.items() if v == "skip"}
    run.hp_pot = (hp_key, frac("hp_potion_at", 0.5)) if hp_key else None
    run.mp_pot = (mp_key, frac("mp_potion_at", 0.35)) if mp_key else None
    run.skill, run.mob_rules = skill or None, rules
    run.use_profile = True
    sig = (run.hp_pot, run.mp_pot, skill, run.spell_range, tuple(sorted(rules.items())))
    if sig != getattr(run, "_profile_sig", None):
        first = getattr(run, "_profile_sig", None) is None
        run._profile_sig = sig
        pots = ", ".join(f"{w} below {p[1]:.0%} ({p[0]})" for w, p in (("HP", run.hp_pot), ("MP", run.mp_pot)) if p) \
            or "no potions"
        sk = [k.replace("_", " ") for k, v in rules.items() if v == "skill"]
        skp = [k.replace("_", " ") for k, v in rules.items() if v == "skip"]
        run.log(f"[get21] settings {'from' if first else 'changed in'} profile '{s.get('_name')}': {pots}; "
                + (f"skill {skill} on everything, from {run.spell_range:g} px" if run.spell_range else
                   f"skill {skill} on everything except plain-attack ones"
                   + (f" (set to Skill: {', '.join(sk)})" if sk else "") if skill else "no skill")
                + (f"; skipping {', '.join(skp)}" if skp else ""))


class Get21Fighter(travel.Fighter):
    """What the walks to another map or an NPC look out for: dying, and HP running low (drink, or
    without potions stop and rest). Nothing is fought on the way (the user, 12-24): crossing A
    Split Road to Mai it fought what came near, was down to 38% HP, rested and set off again, over
    and over. A touch pushes us back a step and then nothing hurts for a moment: keep walking."""
    flee = False          # True: not even stopping to rest (run_for_safety)
    LIGHT_REACH = 70      # screen px: on the way to a rest spot, only monsters this close are fought

    def __init__(self, run):
        self.stage = run
        super().__init__(run.log)

    def load(self):
        self.d = self.stage.det

    def make(self, c, n, e):
        from stage_brain import StageBrain
        b = StageBrain(self.stage, n, e, hunting=False)
        # between tries at a rope: no fight, but HP (it went from 61% to 28% in one go at one)
        n.grab_check = lambda: self.look_out(c)
        return b

    def look_out(self, c):
        f = c.vision.frame()
        hp = hp_fraction(f)
        if hp is None or hp < 0.05:
            check_dead(self.stage, f)
        if self.flee or hp is None:
            return
        self.brain.settings()
        if self.brain.potion_key or self.brain.mp_potion_key:
            self.brain.drink(hp, mp_fraction(f))
        if not self.brain.potion_key and hp < TRAVEL_REST_AT:
            again = hp_fraction(c.vision.frame())        # (one bad read isn't low HP)
            if again is not None and again < TRAVEL_REST_AT:
                c.release_all()
                raise LowHP(again)

    def ahead(self, c, direction):
        self.look_out(c)
        return False                           # keep walking, whatever is there

    def clear(self, c):
        self.look_out(c)
        return 0


# -- dying --
PROGRESS_FILE = ROOT / "logs" / "get21_progress.json"   # the last stage reached (to go back to
                                                       # after reviving in town)


class Died(Exception):
    """The character died and was revived in town: start over from reading the map."""


class MapChanged(Died):
    """We're on another map all of a sudden (a stray portal): the same - read the map again."""


class LowHP(Exception):
    """HP fell low while travelling: rest on this map, then carry on."""


TRAVEL_REST_AT = 0.45   # travelling with less HP than this: stop and rest first (it died on A
                        # Split Road clearing its 205th monster in a row, never resting)


# Kept per character (by the name on the status bar): one file for all of them made a new
# character (12-21) start at the old one's stage 15 of 15 on the very first map.
_char = {"name": None, "set": False}


def set_character(name):
    """The character the stages are for (None: unknown - no saved stage is used)."""
    name = character.known_name(name)
    _char["name"], _char["set"] = name or None, True
    if name and (ROOT / "templates" / f"nametag_{name}.png").exists():
        try:                                    # (the app's stage list shows this one's)
            (ROOT / "templates" / "last_character.txt").write_text(name)
        except OSError:
            pass


def current_character():
    """The name read off the status bar last (Get to 21's run, else the last one the bot saw)."""
    if _char["set"]:
        return _char["name"]
    try:
        return (ROOT / "templates" / "last_character.txt").read_text().strip() or None
    except OSError:
        return None


def _progress_all():
    try:
        d = json.loads(PROGRESS_FILE.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_progress(stage, name=None, finished=False):
    """stage started (finished=False) or finished (True) by this character."""
    name = name or _char["name"]
    if not name:
        return                                  # (whose stage? don't guess)
    try:
        d = _progress_all()
        chars = d.setdefault("characters", {})
        old = chars.get(name) or {}
        rec = {"stage": stage, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "finished": stage if finished else old.get("finished", 0)}
        chars[name] = rec
        PROGRESS_FILE.parent.mkdir(exist_ok=True)
        PROGRESS_FILE.write_text(json.dumps(d, indent=1))
    except OSError:
        pass


def load_finished(name=None):
    """The last stage this character finished (0: none recorded)."""
    name = name or current_character()
    if not name:
        return 0
    try:
        return int(_progress_all()["characters"][name].get("finished") or 0)
    except (KeyError, ValueError, TypeError, AttributeError):
        return 0


def load_progress(name=None):
    """The last stage this character started, or None (a new character: by its map alone).
    The old shared {"stage": n} is kept in the file but belongs to no one."""
    name = name or current_character()
    if not name:
        return None
    try:
        return int(_progress_all()["characters"][name]["stage"])
    except (KeyError, ValueError, TypeError):
        return None


def check_dead(run, frame=None):
    """The "You have died" box on screen -> click Revive in Town, wait for the town, raise
    Died. Otherwise nothing."""
    f = frame if frame is not None else run.c.vision.frame()
    if ui_find(f, "died", 0.8) is None:
        return
    btn = ui_find(f, "revive", 0.8)
    run.c.release_all()
    run.log("[get21] the character died - reviving in town")
    run.shot("died")
    if btn is not None:
        sys.path.insert(0, str(ROOT / "tools"))
        from mouse import Mouse
        Mouse(vision=run.c.vision, focus_window=False).click(*btn)
    else:
        run.c.tap("enter")
    end = time.time() + 15
    while time.time() < end and ui_find(run.c.vision.frame(), "died", 0.8) is not None:
        time.sleep(0.5)
    time.sleep(3.0)                                   # the town loading in
    run.revived = True                                # (_run heals up before walking back)
    raise Died()


class Run:
    """What the stages share: the controller, the log, Stop, and (made when first needed) the
    player detector."""
    revived = False                       # just revived in town: heal up there first

    def __init__(self, c, log, stop_event):
        self.c, self.log, self.stop = c, log, stop_event
        self._det = self._fighter = None
        self.shots = 0
        # what a stage may use (apply_profile fills these from the app's settings)
        self.use_profile, self.hp_pot, self.mp_pot, self.skill, self.mob_rules = False, None, None, None, {}
        self.cls = self.spell_range = None    # ("mage" once we know we are one; px it hits from)
        self.level = None                 # (set while training: Level reads it off the status bar)

    def stopped(self):
        return self.stop is not None and self.stop.is_set()

    def shot(self, what):
        """Save a screenshot to logs/get21/ (dialogs, for checking afterwards)."""
        try:
            SHOTS.mkdir(parents=True, exist_ok=True)
            self.shots += 1
            cv2.imwrite(str(SHOTS / f"{time.strftime('%H%M%S')}_{self.shots:02d}_{what}.png"),
                        self.c.vision.frame()[..., ::-1])
        except Exception:
            pass                                  # (a screenshot is never worth stopping for)

    @property
    def det(self):
        if self._det is None:
            from detect import YoloDetector
            from hunt import pick_weights
            self._det = YoloDetector(weights=str(pick_weights(ROOT / "runs" / "detect" / "runs", None)))
            self._det.wait_for_character(self.c.vision, log=lambda *a: None)
        return self._det

    @property
    def fighter(self):
        """Clears monsters in the way. Shared with travel()."""
        if self._fighter is None:
            self._fighter = travel._fighter = Get21Fighter(self)
        return self._fighter

    def quest_line(self):
        """The Quest Helper's counts, for the log."""
        q = [f"{h}/{w} {t}" for h, w, t in read_helper(self)["counts"]]
        return f", quest {', '.join(q)}" if q else ""

    def player(self, frame=None):
        """The character on screen (x, y) or None."""
        p = self.det.player(frame if frame is not None else self.c.vision.frame())
        return (p[0], p[1]) if p else None

    # -- moving around a map --
    def nav(self):
        _install_explorer()
        from explore import Explorer
        from nav import navigator
        n = navigator(self.c)
        e = Explorer(self.c, n, climb_source=lambda f: [], verbose=True)
        e.log = self.log
        return n, e

    LOST_S = 3.0           # s standing on no floor we know before stepping aside

    def goto(self, n, e, wx, wy, tol=1.5, timeout=180, why="", fight=False):
        """Walk (and climb/jump, with the explorer's planner) to world point (wx, wy): the floor
        under it, then along to x. fight: a map with monsters - look out for low HP on the way
        (Get21Fighter; it walks past them). True when there."""
        fighter = self.fighter if fight else None
        if fighter is not None:
            fighter.on_map(self.c, n, e)

        def walk_tick(pos, direction):
            if self.stopped():
                return True
            return fighter is not None and fighter.ahead(self.c, direction)
        import mapgraph
        tf = n.wz_tf
        px = tf.x(wx)
        floor = wzmaps.surface_below(n.wz, wx, wy - 10)
        level = tf.y(floor) - mapgraph.DOT_ABOVE_SURFACE if floor is not None else tf.y(wy)
        target = min((p for p in e.graph.platforms if p.x0 - 0.5 <= px <= p.x1 + 0.5),
                     key=lambda p: abs(p.level_at(px) - level), default=None)
        if target is None:
            self.log(f"  [get21] no floor under {why or (wx, wy)}")
            return False
        end = time.time() + timeout
        lost, aside = None, 0                          # since when we stand on no floor we know, steps taken
        n.off_rope_top()                               # (stopped mid-climb the last time)
        while time.time() < end and not self.stopped():
            e.observe()
            p, cur = e.here()
            if cur is not None:
                lost, aside = None, 0
            if cur is not None and cur.id == target.id:
                if p is not None and abs(p[0] - px) <= tol:
                    self.c.release_all()
                    return True
                if fighter is not None:
                    fighter.clear(self.c)
                self.log(f"    on {cur.id} (the floor {why or 'it'} is on): walking from x={p[0]:.1f} to {px:.1f}")
                self.c.move_to(px, tol=tol * 0.7, timeout=6 + abs(px - p[0]) * 0.3,
                               on_tick=walk_tick if fighter is not None else None)
                now = n.pos()
                if now is not None and abs(now[0] - p[0]) < 0.5:
                    n.off_rope_top()                   # (the arrow did nothing: still on the ladder?)
                continue
            if cur is None:
                if not e.get_off():
                    e.settle(timeout=1.0)
                lost = lost or time.time()
                if p is not None and time.time() - lost > self.LOST_S:
                    # (12-26: two minutes on a branch that was missing from its floors)
                    aside += 1
                    off = (3 + 2 * aside) * (1 if aside % 2 else -1)
                    self.log(f"  [get21] no floor I know here ({p[0]:.1f}, {p[1]:.1f}) - a few steps to the {'right' if off > 0 else 'left'}")
                    self.c.move_to(p[0] + off, tol=1.0, timeout=3)
                    lost = time.time()
                continue
            e.target = target
            e.walk_tick = walk_tick                    # (without one it walks in 5 px steps)
            if fighter is not None:
                fighter.clear(self.c)
            if not e.go(cur, target):
                e.failed.pop(target.id, None)
                e.moves_to_target = 0
        self.c.release_all()
        return False

    # -- NPCs --
    def talk(self, accept=True, pages=20):
        """Press the NPC chat key next to an NPC and go through the dialog: Y on an Accept
        page (if accept), otherwise Enter, until the dialog closes. Returns "accepted",
        "done" (closed without an Accept page) or "none" (no dialog opened)."""
        c = self.c
        park_mouse(c)          # (a pointer left over the ACCEPT button hides it from ui_find)
        c.tap(c.keys.get("npc", "n"))
        opened = False
        for _ in range(15):
            time.sleep(0.2)
            if ui_find(c.vision.frame(), "npc_endchat"):
                opened = True
                break
        if not opened:
            return "none"
        said = "done"
        for i in range(pages):
            time.sleep(0.9)                         # the text types itself out first
            f = c.vision.frame()
            if not ui_find(f, "npc_endchat"):
                return said
            self.shot(f"dialog{i}")
            if ui_find(f, "npc_yes"):
                # a YES / NO page (a taxi, a ship - it costs mesos and moves us): never by
                # accident. Stages that want it say YES themselves (shanks_sail, taxi)
                self.log("  [get21] a YES / NO page - not this time (end chat)")
                c.tap("esc")
                return "declined"
            if ui_find(f, "npc_accept"):
                if not accept:
                    self.log("  [get21] the NPC offers a quest - not taking it (end chat)")
                    c.tap("esc")
                    return "declined"
                self.log("  [get21] accepting the quest (Y)")
                c.tap("y")
                said = "accepted"
            else:
                c.tap("enter")
        self.log("  [get21] the dialog didn't close - pressing Esc")
        c.tap("esc")
        return said

    def talk_to(self, mid, name, accept=True, fight=False):
        """Walk to NPC `name` on map `mid` (game data spot) and talk to it (fight: a map with
        monsters - see goto)."""
        p = npc(mid, name)
        if p is None:
            self.log(f"  [get21] no NPC called {name} on this map in the game data")
            return "none"
        n, e = self.nav()
        sx, sy = NPC_STAND.get((f"{int(mid):09d}", name.lower()), (p["x"], p["y"]))
        self.log(f"[get21] walking to {name} (x={sx}, y={sy})")
        for _ in range(3):
            if not self.goto(n, e, sx, sy, tol=2.0, why=name, fight=fight):
                self.log(f"[get21] couldn't reach {name}")
                return "none"
            time.sleep(0.3)
            r = self.talk(accept=accept)
            self.log(f"[get21] talked to {name}: {r}")
            if r != "none" or not fight or self.stopped():
                break                          # (else a monster may have bumped us away: once more)
        return r


# ---- stage 4: Todd's How-to-Hunt -------------------------------------------------------------
SENTINEL = "tutorial_jr_sentinel"
REACH = 42          # screen px between centres for a Beginner's punch
LEVEL_TOL = 45      # screen px: a monster's sprite bottom this close to the player's y = same floor


def todd_counts(run):
    """(kills, shellpieces) from the Quest Helper, or None when the quest isn't listed."""
    q = read_helper(run)
    if not any("how-to-hunt" in t.lower().replace(" ", "") for t in q["lines"]):
        return None
    kills = next((h for h, _, w in q["counts"] if "tutorial" in w.lower()), 0)
    shells = next((h for h, _, w in q["counts"] if "shell" in w.lower()), 0)
    return kills, shells


SWING_S = 0.70       # s a swing of the starter sword takes (game data: 0.8 s x 14/16 at speed 4)
SWORD_REACH = 56     # screen px between centres every swing of a starter weapon hits a Jr. Sentinel
                     # from (closer, we stand in front of it and can't see it)
TWO_SWINGS = 1.5 * SWING_S   # s to hold the attack key for two: the 2nd starts at 0.7, a 3rd would at 1.4


def punch_sentinel(run, pu, finder, h, tries=5):
    """Walk up to the Jr. Sentinel at h, hit it twice, make sure it's gone (else hit it twice
    more), then walk onto its spot and pick up the Shellpiece. True when it's gone.

    The attack key is HELD (and sent again and again) for the two swings, so the second starts
    as soon as the first ends. It used to be tapped twice 0.5-0.7 s apart: a swing takes 0.70 s, so the second
    tap mostly came mid-swing and was ignored - one hit, and off it went."""
    c = run.c
    hx, hy = h[0], h[1]

    def look(f=None, reach=90):
        """The Sentinel nearest to where ours was last seen, or None."""
        got = finder.find(c.vision.frame() if f is None else f,
                          near=(hx - reach, hy - 95, hx + reach, hy + 30))
        return min(got, key=lambda t: abs(t[0] - hx)) if got else None

    for _ in range(tries):
        lost, end = 0, time.time() + 12.0
        while time.time() < end and not run.stopped():          # walk up to it, arrow held
            f = c.vision.frame()
            me, t = run.player(f), look(f)
            if me is None or abs(me[1] - hy) > LEVEL_TOL:       # (can't see us / we left the floor)
                lost += 1
                pu.stop_walk()
                if lost >= 5:
                    return False
                time.sleep(0.05)
                continue
            if t is not None:                                   # (hidden behind us or someone else:
                hx, hy = t[0], t[1]                             # it stands still - go by where it was)
            dx = hx - me[0]
            if abs(dx) <= SWORD_REACH - (SLIDE_PX if pu.walking else 0):
                break
            pu.walk_in(dx)
            time.sleep(0.01)
        else:
            pu.stop_walk()
            return False
        pu.stop_walk()
        d = "right" if dx > 0 else "left"
        if pu.facing != d:
            c.face(d)
            pu.facing = d
        key, until = c.hold_swing(), time.time() + TWO_SWINGS
        try:
            while time.time() < until and not run.stopped():
                t = look() if until - time.time() > 0.2 else None
                if t is not None:
                    hx, hy = t[0], t[1]                         # (the first hit knocks it back a bit)
                c.keep_swinging(key)
                time.sleep(0.02)
        finally:
            c.up(key)
            c.swing_ready = time.time()
        time.sleep(0.3)                                         # (the second hit lands)
        gone = 0
        while gone < 3 and not run.stopped():                   # still there? then twice more
            t = look()
            if t is not None:
                break
            gone += 1
            time.sleep(0.08)
        if gone >= 3:
            break
        if t is None:                                           # (Stop was pressed while looking)
            return False
        hx, hy = t[0], t[1]
    else:
        return False
    end = time.time() + 2.5
    while time.time() < end and not run.stopped():              # its Shellpiece lies where it stood
        me = run.player(c.vision.frame())
        if me is None:
            time.sleep(0.05)
            continue
        if abs(hx - me[0]) <= 10:
            break
        pu.walk_in(hx - me[0])
        time.sleep(0.02)
    pu.stop_walk()
    for _ in range(3):
        c.pickup()
        time.sleep(0.12)
    return True


def hunt_sentinels(run, mid, want=3, timeout=600):
    """Defeat Tutorial Jr. Sentinels and pick up their Shellpieces until the Quest Helper
    says want/want for both."""
    c, log = run.c, run.log
    finder = MobFinder(SENTINEL)
    n, e = run.nav()
    tf = n.wz_tf
    spawns = [s for s in n.wz["spawns"] if s["mob"] == 1] or n.wz["spawns"]
    spawns.sort(key=lambda s: (s["y"] < 0, s["x"]))      # the low ones first (nearest the start)
    next_spawn = 0
    end = time.time() + timeout
    last_check, shown, fails = 0.0, None, 0
    pu = Puncher(c)
    mode, c.attack_mode = c.attack_mode, "attack"        # (a Beginner has no skill)
    try:
        while time.time() < end and not run.stopped():
            f = c.vision.frame()
            me = run.player(f)
            hits = finder.find(f) if me is not None else []
            same = [h for h in hits if abs(h[1] - me[1]) <= LEVEL_TOL]
            if same and fails < 3 and time.time() - last_check < 20.0:
                if punch_sentinel(run, pu, finder, min(same, key=lambda h: abs(h[0] - me[0]))):
                    log("  [get21] Jr. Sentinel down")
                    last_check, fails = 0.0, 0           # (look at the count now, not mid-fight)
                else:
                    fails += 1                           # (can't get at it: 3 times, then elsewhere)
                continue
            if time.time() - last_check > 4.0:
                pu.stop_walk()
                got = todd_counts(run)
                last_check = time.time()
                if got:
                    if got != shown:
                        log(f"  [get21] quest: {got[0]}/{want} Jr. Sentinels, {got[1]}/{want} Shellpieces")
                        shown = got
                    if got[0] >= want and got[1] >= want:
                        return True
                continue
            if me is None:
                time.sleep(0.2)
                continue
            # nothing on our floor: walk over the floor's drops, then go where they spawn
            pu.stop_walk()
            c.tap(c.keys["pickup"])
            if hits and fails < 3:
                h = min(hits, key=lambda h: abs(h[0] - me[0]) + abs(h[1] - me[1]))
                pm = n.pos()
                if pm:
                    wx = tf.world_x(pm[0] + (h[0] - me[0]) / tf.k)
                    # the floor under the monster: world y from the minimap dot's y
                    wy = (pm[1] - tf.oy) * tf.k - tf.cy + (h[1] - me[1])
                    log(f"  [get21] a Jr. Sentinel on another floor (screen {h[0]},{h[1]}) - going there")
                    run.goto(n, e, wx, wy, tol=3.0, timeout=40)
                    pu.forget()                          # (facing: whatever the walk left)
                    continue
            s = spawns[next_spawn % len(spawns)]
            next_spawn, fails = next_spawn + 1, 0
            log(f"  [get21] none in sight - to the spawn at x={s['x']}, y={s['y']}")
            run.goto(n, e, s["x"], s["y"], tol=3.0, timeout=60)
            pu.forget()
    finally:
        pu.stop_walk()
        c.attack_mode = mode
    return False


def todd_quest(run, mid):
    """Stage 4. Take Todd's quest (unless the Quest Helper already lists it), hunt, hand in to
    Peter, go through the portal to Snail Hunting Ground I."""
    log = run.log
    got = todd_counts(run)
    if got is None:
        r = run.talk_to(mid, "Todd")
        time.sleep(0.8)
        got = todd_counts(run)
        if got is None:
            if r == "accepted":
                log("[get21] took the quest but the Quest Helper doesn't show it - carrying on anyway")
                got = (0, 0)
            else:
                log("[get21] Todd had no quest for us - taking it as done already, moving on")
    if got is not None:
        if not hunt_sentinels(run, mid):
            log("[get21] the hunt didn't finish")
            return False
        r = run.talk_to(mid, "Peter")
        time.sleep(0.8)
        if todd_counts(run) is not None:
            log(f"[get21] talked to Peter ({r}) but the quest is still listed - stopping")
            return False
        log("[get21] quest handed in")
    return travel.travel("000000040", c=run.c, log=log, stop_event=run.stop, fight=False, max_hops=2)


# ---- hunting monsters the detector knows ---------------------------------------------------
REST_HERE_BELOW = 0.2    # with less HP than this and nothing near, rest where we stand
QUIT_AT = 0.35      # no potions: mid-fight, finish the monster first unless HP is below this
REST_AT = 0.45      # no potion key: below this much HP, go and rest on a floor nothing spawns on
# monsters that hit a low Beginner hard: one Orange Mushroom fight took a level-8 character
# from ~90% to 16% and it died resting. Maps with them: rest sooner, quit their fights sooner
STRONG_MOBS = {"orange_mushroom"}
STRONG_UNTIL = {"red_snail": 5}     # ... and one that's only too much below this level: 7+ hits to
                                    # kill at level 3, ~11% HP a touch - it cost over half the HP
                                    # and then the character (12-24). Only while one is on our floor
STRONG_REST_AT = 0.65
STRONG_QUIT = 0.55         # (0.45 left one touch to spare on the way to the ledge: they take 20% each)


def strong_now(name, level):
    return level is not None and level < STRONG_UNTIL.get(name, 0)


def quit_at():
    """HP below which a fight is dropped for a rest (between this and rest_at(): finish it first)."""
    import detect
    return STRONG_QUIT if (detect.ALLOWED or set()) & STRONG_MOBS else QUIT_AT


def rest_at():
    """REST_AT, or STRONG_REST_AT on a map where a STRONG_MOBS monster lives."""
    import detect
    return STRONG_REST_AT if (detect.ALLOWED or set()) & STRONG_MOBS else REST_AT
REST_TO = 0.9       # ... until HP is back to this
REST_MAX = 240      # s: give up healing in town after this
DRINK_AT = 0.5      # with a potion key (--potion=KEY): drink below this much HP
CHAIR_STAGE = 9     # Pio's crates: from here on the character has a chair


def hunt_mobs(run, until, timeout=None, mobs_only=None, on_round=None):
    """Hunt the map we're on with the hunting loop, in rounds over the floors monsters spawn on,
    until until() is True (see StageBrain.hunt). Low HP: rests. Dies: raises Died."""
    from stage_brain import StageBrain
    n, e = run.nav()
    e.observe()
    return StageBrain(run, n, e).hunt(until, timeout=timeout, mobs_only=mobs_only, on_round=on_round)


# ---- stage 5: Sam's Suggestion ---------------------------------------------------------------
def quest_listed(run, *words):
    """True when the Quest Helper shows a line with all these words (lower case, no spaces)."""
    lines = [t.lower().replace(" ", "") for t in read_helper(run)["lines"]]
    return any(all(w in t for w in words) for t in lines)


def sam_quest(run, mid):
    """Stage 5 (Snail Hunting Ground I). Take Sam's quest (defeat 10 Snails, then see the NPC
    on A Split Road - handed in at a later stage; training on III gives the kills), then on to
    Snail Hunting Ground II."""
    log = run.log
    if quest_listed(run, "suggestion"):
        log("[get21] Sam's Suggestion is already in the Quest Helper")
    else:
        r = run.talk_to(mid, "Sam", fight=True)
        time.sleep(0.8)
        if quest_listed(run, "suggestion"):
            log("[get21] took Sam's Suggestion")
        elif r == "accepted":
            log("[get21] accepted Sam's quest, but the Quest Helper doesn't show it - carrying on")
        else:
            log(f"[get21] talked to Sam ({r}) - no quest taken (done already?) - carrying on")
    run.fighter.log = log
    return travel.travel("000000041", c=run.c, log=log, stop_event=run.stop, fight=True, max_hops=2)


# ---- training: hunt until a level ---------------------------------------------------------------
def train_to(level):
    """A stage: hunt the map it's on until the character reaches `level`."""
    def train(run, mid):
        log = run.log
        lv = Level(log)
        now = None
        for _ in range(5):                  # (a new number is only believed after 3 reads)
            now = lv.read(run.c.vision.frame())
            if now is not None:
                break
            time.sleep(0.3)
        if now is None:
            log("[get21] can't read the level from the status bar - stopping")
            return False
        log(f"[get21] level {now} - hunting here until level {level}")
        seen, run.level = [now], now

        def done():
            # (the hunt asks this every few seconds, between fights)
            got = lv.read(run.c.vision.frame())
            if got is not None and got > seen[0]:
                seen[0] = run.level = got
            return (got or 0) >= level

        if now < level:
            if not hunt_mobs(run, until=done):
                log(f"[get21] the hunt stopped before level {level}")
                return False
        log(f"[get21] level {lv.last} - done training here")
        run.c.release_all()
        return True
    return train


def talk_to_each(*names, once=0):
    """A stage: walk to each NPC in turn and talk (accepting quests). An NPC that can't be
    reached or opens no dialog stops the stage. once: the stage's number - the ones talked to are
    noted, and skipped when it starts over (after every rest on the way to Mai it walked all the
    way back to Maria first and never got there, 12-24)."""
    def stage(run, mid):
        run.fighter.log = run.log
        for nm in names:
            if once and nm in _steps(once):
                run.log(f"[get21] talked to {nm} already")
                continue
            r = run.talk_to(mid, nm, fight=True)
            if r == "none":
                run.log(f"[get21] no dialog with {nm} - stopping here")
                return False
            # an NPC that takes a quest in hands the next one out only when talked to again
            # (Mai: Sam's quest in on the first talk, her own quest on the second). Talk again
            # until a chat ends with an accept, or one has nothing new
            for _ in range(2):
                if r == "accepted":
                    break
                time.sleep(0.8)
                r = run.talk(accept=True)
                run.log(f"[get21] talked to {nm} again: {r}")
                if r != "accepted":
                    break
            if once:
                _step_done(once, nm)
            time.sleep(0.8)
        return True
    return stage


def then_travel(first, to):
    """A stage: do `first`, then travel to map `to`."""
    def stage(run, mid):
        if not first(run, mid):
            return False
        return go(run, mid, to)
    return stage


def go(run, mid, to):
    if mid == to:
        return True
    run.log(f"[get21] on to {wzmaps.index()[to]['name']}")
    run.fighter.log = run.log
    return travel.travel(to, c=run.c, log=run.log, stop_event=run.stop, fight=True,
                         max_hops=len(travel.plan(mid, to) or []) + 1)


CRATE_HITS = 4           # the wooden box (Reactor.wz 0000001) breaks on its 4th hit (states 0-4)
CRATE_STAND = 30         # world px from the crate's middle to stand while punching it
CRATE_GONE = 3           # looks in a row without the crate (after a punch each) = broken
CRATE_MAX_PUNCHES = 20   # give up on a crate after this many


def hit_crate(run, wx, punches=CRATE_HITS + 2):
    """Punch the crate whose middle is at world x `wx`: stand still CRATE_STAND px to its
    side, face it, punch `punches` times (it breaks on the 4th; the user saw it punch once and
    walk off). Its picture isn't checked first: Pio, plants and the character itself hide it
    (the check said "no crate" and it never punched). An empty spot costs ~3 s of air punches."""
    c = run.c
    n, _ = run.nav()
    tf = n.wz_tf
    pm = n.pos()
    if pm is None:
        return False
    side = -1 if pm[0] < tf.x(wx) else 1                 # which side of it we're on
    spot = tf.x(wx + side * CRATE_STAND)
    c.move_to(spot, tol=0.3, timeout=4)
    c.nudge_to(spot, tol=0.3)
    c.release_all()
    c.face("left" if side > 0 else "right")
    time.sleep(0.1)
    # punch until it's gone (the user: 6 punches left it standing - some miss). The crate
    # should be CRATE_STAND px to the side we face: punch, look there, and stop once it has
    # been out of sight for CRATE_GONE looks in a row (after at least CRATE_HITS punches - the
    # character's own sprite can hide it for a moment). Never seen at all: `punches` and done
    seen = gone = n_p = 0
    while n_p < CRATE_MAX_PUNCHES and not run.stopped():
        c.attack(times=1)
        n_p += 1
        f = c.vision.frame()
        me = run.player(f)
        if me is None:
            continue
        cx = me[0] - side * CRATE_STAND
        here = [b for b in crates_on_screen(f) if abs(b[0] - cx) <= 45 and abs(b[1] - me[1]) <= 70]
        if here:
            seen += 1
            gone = 0
        else:
            gone += 1
        if seen and gone >= CRATE_GONE and n_p >= CRATE_HITS:
            run.log(f"  [get21] the crate broke after {n_p} punches")
            return True
        if not seen and n_p >= punches:
            run.log(f"  [get21] no crate seen there - {n_p} punches and on")
            return True
    run.log(f"  [get21] the crate still shows after {n_p} punches - leaving it")
    return True


def loot_around(run, x, spread=(0.0, -1.5, 1.5, -3.0, 3.0, 0.0)):
    """Walk over minimap x and either side of it, picking up (a broken crate's drops scatter)."""
    c = run.c
    for off in spread:
        c.move_to(x + off, tol=0.5, timeout=3)
        c.release_all()
        for _ in range(2):
            c.tap(c.keys["pickup"])
            time.sleep(0.1)


def pio_counts(run):
    """{"screw": have, "board": have} from the Quest Helper, or None if the quest isn't listed."""
    q = read_helper(run)
    if not any("pio" in t.lower() for t in q["lines"]):
        return None
    got = {}
    for have, need, what in q["counts"]:
        w = what.lower()
        if "screw" in w:
            got["screw"] = (have, need)
        elif "board" in w:
            got["board"] = (have, need)
    return got


def pio_quest(run, mid, timeout=900):
    """Amherst: Pio's Collecting Recycled Goods - break the crates (reactors in the map data),
    pick up what drops, until the Quest Helper has 2 Rusty Screws and 2 Old Wooden Boards;
    then hand them in to Pio (a chair)."""
    log = run.log
    spots = reactors(mid)
    broken = {}                                           # crate index -> when we broke it
    end = time.time() + timeout
    while time.time() < end and not run.stopped():
        got = pio_counts(run)
        log(f"[get21] Pio's quest: {got}")
        if got and all(h >= nd for h, nd in got.values()) and len(got) == 2:
            break
        n, e = run.nav()
        tf = n.wz_tf
        pm = n.pos()
        if pm is None:
            time.sleep(0.3)
            continue
        now = time.time()
        free = [i for i in range(len(spots)) if now - broken.get(i, -1e9) > 125]
        if not free:
            log("[get21] every crate is broken - waiting for them to come back")
            time.sleep(5)
            continue
        i = min(free, key=lambda i: abs(tf.x(spots[i][0]) - pm[0]) + 2 * abs(tf.y(spots[i][1]) - pm[1]))
        wx, wy = spots[i]
        # stand beside it, not on it: standing on the spot the character's own sprite hid
        # the crate from the picture match ("no crate there" at every one)
        import mapgraph
        want = e.graph.at(tf.x(wx), tf.y(wy) - mapgraph.DOT_ABOVE_SURFACE)
        side = -45 if tf.x(wx) > pm[0] else 45
        log(f"[get21] to the crate at x={wx}, y={wy} (floor {want.id if want else '?'})")
        if not run.goto(n, e, wx + side, wy, tol=1.0, why="crate"):
            broken[i] = time.time()                       # (unreachable: try others first)
            continue
        _, here = e.here()
        if want is not None and (here is None or here.id != want.id):
            log(f"[get21] ended on floor {here.id if here else '?'}, not the crate's - trying again")
            if not run.goto(n, e, wx + side, wy, tol=1.0, why="crate"):
                broken[i] = time.time()
                continue
        before = pio_counts(run)
        hit_crate(run, wx)
        broken[i] = time.time()
        loot_around(run, tf.x(wx))
        after = pio_counts(run)
        log(f"[get21] punched the crate and picked up: {before} -> {after}")
    else:
        log("[get21] Pio's things not collected in time - stopping")
        return False
    r = run.talk_to(mid, "Pio")
    if r == "done":
        time.sleep(0.8)
        run.talk()                                        # (a second chat, as with Mai)
    log(f"[get21] handed Pio his things: {r}")
    return True


def train_then(level, to):
    """A stage: train here to `level`, then travel to map `to`."""
    train = train_to(level)

    def stage(run, mid):
        if not train(run, mid):
            return False
        run.log(f"[get21] level {level} reached - on to the next map")
        run.fighter.log = run.log
        return travel.travel(to, c=run.c, log=run.log, stop_event=run.stop, fight=True,
                             max_hops=len(travel.plan(mid, to) or []) + 1)
    return stage


def rain_quiz(run, mid, talks=10):
    """Amherst: Rain's Maple Quiz - a chain of one-question quizzes; talk to her and answer
    (RAIN_ANSWERS) until a chat has no question left."""
    p = npc(mid, "Rain")
    n, e = run.nav()
    run.log("[get21] walking to Rain for her quiz")
    if not run.goto(n, e, p["x"], p["y"], tol=2.0, why="Rain"):
        return False
    for _ in range(talks):
        time.sleep(0.8)
        run.c.tap(run.c.keys.get("npc", "n"))
        time.sleep(0.8)
        r = answer_dialog(run, RAIN_ANSWERS)
        if r == "unknown":
            return False
        if r in ("nothing", "none"):                     # (no quiz left - just small talk)
            break
    run.log("[get21] Rain's quizzes done")
    return True


def has_quest(run, *words):
    """Is a quest with all these words (any case) in the Quest Helper?"""
    lines = [t.lower() for t in read_helper(run)["lines"]]
    return any(all(w in t for w in words) for t in lines)


def amherst(run, mid):
    """Amherst: Maria's letter to Lucas, Rain's quiz, Pio's crates - then back to A Split
    Road with Lucas's reply. What's done is noted: a rest in the field on the way back starts the
    stage over, and it must carry on to A Split Road, not walk to Amherst again."""
    me, amh = 9, "000001010"
    done = _steps(me)
    if "Pio" in done:
        return go(run, mid, "000000050")
    if not go(run, mid, amh):
        return False
    pio = pio_counts(run) is not None                    # (his quest is listed: Lucas and Rain are done)
    if not pio and "Lucas" not in done and has_quest(run, "lucas", "reply"):
        _step_done(me, "Pio")                            # (all of it done before these notes)
        return go(run, amh, "000000050")
    if not pio:
        if not talk_to_each("Lucas", once=me)(run, amh):
            return False
        if "Rain" not in done and not rain_quiz(run, amh):
            return False
        _step_done(me, "Rain")
        if pio_counts(run) is None:
            run.talk_to(amh, "Pio", accept=True)
    if not pio_quest(run, amh):
        return False
    _step_done(me, "Pio")
    return go(run, amh, "000000050")


class SureCounts:
    """How far each thing of a quest has got (.best): the highest count that READS readings of the
    Quest Helper in a row reached. A line one picture misses mustn't hide that it was done - but
    going by the highest number ever read, one misread too high (10 for 1) counted as done, and it
    walked off to hand in an unfinished quest."""
    READS = 3

    def __init__(self):
        self.best, self._seen, self._last = {}, {}, None

    def add(self, reading, counts):
        """counts: {what: have}, taken from `reading` (read_helper's: while hunting it hands out the
        same one until the next is ready - that is one reading, not two)."""
        if reading is self._last:
            return
        self._last = reading
        for k, have in counts.items():
            seen = self._seen[k] = (self._seen.get(k, []) + [have])[-self.READS:]
            if len(seen) == self.READS:
                self.best[k] = max(self.best.get(k, 0), min(seen))


def mai_counts(run, q=None):
    """{"blue": (have, need), "shroom": ..., "red": ...} for Mai's Training from the Quest
    Helper (q: what read_helper read), or None when it isn't listed."""
    q = q or read_helper(run)
    # (not "Mai's Final Training": its Orange Mushroom read as this one's Shroom, and it
    # hunted A Split Road for it)
    if not any("mai" in t.lower() and "train" in t.lower() and "final" not in t.lower()
               for t in q["lines"]):
        return None
    got = {}
    for have, need, what in q["counts"]:
        key = _mai_key(what)
        if key:
            # the targets are fixed; OCR sometimes reads "10/10" as "10/0"
            got[key] = (have, MAI_NEED[key])
    return got


MAI_NEED = {"blue": 10, "shroom": 10, "red": 5}


def _mai_key(what):
    """Which of Mai's monsters an OCR'd helper line is about - loosely, since the
    helper text comes back as 'Shro0m', 'Blue snal', 'Redisnail'..."""
    w = what.lower().replace("0", "o").replace("1", "l")
    if "orange" in w or "mush" in w:                    # (Mai's Final Training / Biggs)
        return None
    if "blu" in w or "bue" in w:
        return "blue"
    if "red" in w:
        return "red"
    if "shr" in w or "hro" in w or "room" in w:
        return "shroom"
    return None


def split_road_back(run, mid):
    """A Split Road, back from Amherst: Lucas's reply to Maria, then hunt here until Mai's
    Training (10 Blue Snails, 10 Shrooms, 5 Red Snails) is done, and hand it in to Mai."""
    log = run.log
    if has_quest(run, "lucas", "reply"):
        if not talk_to_each("Maria")(run, mid):
            return False
    listed = lambda: mai_counts(run) is not None or has_quest(run, "final", "training")
    if not listed():                                     # (the helper drops quests at times)
        retick_quests(run, MAI)
        for _ in range(3):
            if listed():
                break
            time.sleep(0.5)
    if mai_counts(run) is None:
        if has_quest(run, "final", "training"):          # (handed in already: on to the next)
            return biggs_then_field(run, mid)
        # handed in, but her next quest wasn't taken (once the pointer hid the ACCEPT button)
        log("[get21] neither Mai's Training nor her Final Training listed - asking Mai")
        return get_mai_final(run, mid)
    last = [0.0, None]
    sure = SureCounts()

    def done():
        q = read_helper(run)
        m = mai_counts(run, q)
        if m and m != last[1]:
            last[1] = m
            log(f"  [get21] Mai's Training: {m}")
        sure.add(q, {k: h for k, (h, _) in (m or {}).items() if h <= MAI_NEED[k]})   # (not misreads like 100/10)
        return all(sure.best.get(k, 0) >= nd for k, nd in MAI_NEED.items())

    for _ in range(SureCounts.READS):                    # (done already, after a restart?)
        ready = done()
        if ready:
            break
        time.sleep(0.5)
    if not ready:
        if not hunt_mobs(run, until=done):
            log("[get21] the hunt stopped before Mai's Training was done")
            return False
    log("[get21] Mai's Training done - to Mai")
    if not talk_to_each("Mai")(run, mid):
        return False
    return get_mai_final(run, mid)


def get_mai_final(run, mid):
    """Make sure Mai's Final Training is taken (talking to Mai until it shows), then on to
    Biggs and The Field West of Amherst."""
    log = run.log
    split = "000000050"
    got = has_quest(run, "final", "training")
    for _ in range(3):                                   # make sure we got her next quest
        if got:
            break
        if not go(run, mid, split):
            return False
        mid = split
        log("[get21] no Mai's Final Training in the Quest Helper - talking to Mai")
        r = run.talk_to(mid, "Mai", fight=True)
        time.sleep(1.0)
        got = r == "accepted" or has_quest(run, "final", "training")
    if not got:                                          # (the helper drops quests at times)
        retick_quests(run, MAI)
        got = has_quest(run, "final", "training")
    if not got:
        log("[get21] couldn't get Mai's Final Training - stopping")
        return False
    log("[get21] Mai's Final Training taken")
    return biggs_then_field(run, mid)


def biggs_then_field(run, mid):
    """Before Mai's Final Training: west to Southperry for Biggs's quest (the user's call),
    then east to The Field West of Amherst for the Orange Mushroom. (Biggs is noted: a rest on
    A Split Road on the way to the field isn't a reason to go back to him.)"""
    me = 10
    if "Biggs" not in _steps(me):
        if not go(run, mid, SOUTHPERRY):
            return False
        mid = SOUTHPERRY
        if not talk_to_each("Biggs", once=me)(run, mid):
            return False
    return go(run, mid, FIELD_WEST)


FIELD_WEST = "000001000"     # The Field West of Amherst (Orange Mushrooms)
SOUTHPERRY = "000000060"
STOP_LEVEL = 10              # Mai's Final Training: at this level stop and go to Southperry


def to_southperry(run, mid):
    run.log(f"[get21] level {STOP_LEVEL}+ - on to Southperry")
    return go(run, mid, SOUTHPERRY)


QUEST_KEY = "q"


def _red_tick(frame, x, y):
    m = frame[max(0, y - 6):y + 6, x - 6:x + 7].reshape(-1, 3).astype(int)
    return int(((m[:, 0] > 190) & (m[:, 1] < 90) & (m[:, 2] < 90)).sum())


HELPER_MAX = 5               # quests the Quest Helper holds
MAI, BIGGS = ("mai", "train"), ("biggs",)   # words of the quests stages 10 and 11 follow


def quest_rows(f, ax, ay):
    """The quest log's In Progress list on this frame: [(title, y of its box, ticked)]. (ax, ay):
    the In Progress tab."""
    x0, y0, x1, y1 = ax - 100, ay + 15, ax + 130, ay + 330
    res, _ = _ocr(np.ascontiguousarray(f[y0:y1, x0:x1, ::-1]))
    rows = []
    for quad, text, _ in res or []:
        if re.search(r"\(\d+\)\s*$", text):               # an area heading, not a quest
            continue
        cy = y0 + int(sum(p[1] for p in quad) / 4)
        rows.append((text, cy, _red_tick(f, ax - 95, cy) >= 4))
    return rows


def tick_plan(rows, want):
    """Which boxes to click: (untick, tick), both [(title, y)]. The quests in `want` (tuples of
    words) come first, other quests only when there's room, event quests never: the helper
    holds 5, and once 5 Christmas quests had filled it Mai's Training couldn't get in. When
    it's too full for the ones we need, the event quests come out."""
    event = lambda t: re.search(r"event", t[:10], re.I)
    wanted = lambda t: any(all(w in t.lower() for w in words) for words in want)
    on = [r for r in rows if r[2]]
    need = [r for r in rows if not r[2] and wanted(r[0])]
    rest = [r for r in rows if not r[2] and not wanted(r[0]) and not event(r[0])]
    out = []
    if len(on) + len(need) > HELPER_MAX:
        out = [r for r in on if event(r[0]) and not wanted(r[0])]
    room = max(0, HELPER_MAX - len(on) + len(out))
    return [r[:2] for r in out], [r[:2] for r in (need + rest)[:room]]


def retick_quests(run, *want):
    """Quests drop out of the Quest Helper now and then: open the quest log (Q), In Progress,
    and tick the boxes that aren't ticked (the user's way to get them back) - the ones in
    `want` first, see tick_plan()."""
    global _ocr
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from mouse import Mouse
    if _ocr is None:
        from capture import make_ocr
        _ocr = make_ocr()
    c, log = run.c, run.log
    c.release_all()
    mouse = Mouse(vision=c.vision, focus_window=False)

    def find_tab(f):
        res, _ = _ocr(np.ascontiguousarray(f[..., ::-1]))
        for quad, text, _ in res or []:
            if re.search(r"in\s*progress", text, re.I):
                return (int(sum(p[0] for p in quad) / 4), int(sum(p[1] for p in quad) / 4))
        return None

    tab = None
    for _ in range(2):
        c.tap(QUEST_KEY)
        time.sleep(0.8)
        tab = find_tab(c.vision.frame())
        if tab:
            break
    if not tab:
        log("  [get21] couldn't open the quest log")
        return 0
    ax, ay = tab
    mouse.click(ax, ay, jitter=1)
    time.sleep(0.5)
    ticked = 0
    clicked = []
    for _ in range(3):
        mouse.move_to(ax + 450, ay + 400)                     # (the hand covers the boxes)
        time.sleep(0.3)
        out, todo = tick_plan(quest_rows(c.vision.frame(), ax, ay), want)
        # (some never stay ticked - "To Henesys, the Prairie Town" - once is enough for those)
        todo = [(t, y) for t, y in todo if all(abs(y - o) > 5 for o in clicked)
                or any(all(w in t.lower() for w in words) for words in want)]
        if not todo:
            break
        if out:
            log(f"  [get21] the Quest Helper is full - taking {len(out)} event quest(s) out of it")
        for text, cy in out:
            mouse.click(ax - 95, cy, jitter=0)
            time.sleep(0.4)
        for text, cy in todo:
            log(f"  [get21] ticking '{text}' in the quest log (back into the Quest Helper)")
            mouse.click(ax - 95, cy, jitter=0)
            clicked.append(cy)
            ticked += 1
            time.sleep(0.4)
    c.tap(QUEST_KEY)                                          # close it
    time.sleep(0.5)
    park_mouse(c)
    return ticked


SPLIT_ROAD = "000000050"
# what The Field West of Amherst has to give: Mai's Final Training (1 Orange Mushroom) and
# Biggs's Collection of Items (10 Blue Snail Shells, 1 Orange Mushroom Cap)
FIELD_NEED = {"mush": 1, "shell": 10, "cap": 1}


def _field_key(what):
    w = what.lower().replace("0", "o").replace("1", "l")
    if "shel" in w or "she1" in w:
        return "shell"
    if "cap" in w:                                    # (Biggs's Orange Mushroom Cap)
        return "cap"
    if "orange" in w or "mush" in w:                  # (Mai's Orange Mushroom - no "cap")
        return "mush"
    return None


def field_counts(q):
    """{"mush"/"shell"/"cap": have} from what read_helper read (only what reads)."""
    got = {}
    for have, need, what in q["counts"]:
        k = _field_key(what)
        if k:                     # (items count past the target: 16/10 shells = done)
            got[k] = max(got.get(k, 0), min(have, FIELD_NEED[k]))
    return got


def mai_final(run, mid):
    """The Field West of Amherst: hunt until level 10, or until Mai's Orange Mushroom and
    Biggs's 10 shells + 1 cap are all in. Then (the user's call) hand Mai's in at A Split
    Road on the way, train there to level 10 if not there yet, and end in Southperry with
    Biggs's hand-in."""
    log = run.log
    lv = Level(log)
    seen = [lv.read(run.c.vision.frame()) or 0]
    sure = SureCounts()
    best = sure.best
    have_final = has_quest(run, "final")
    if not have_final or not has_quest(run, "biggs"):
        retick_quests(run, MAI, BIGGS)
        have_final = has_quest(run, "final")
    if not have_final:
        log("[get21] Mai's Final Training isn't listed - taking it as handed in")
        best["mush_handed"] = 1
    # where the stage stands comes from the game, not from how far this run got: a rest on
    # the way restarts the stage, and with both quests handed in the empty helper read as
    # "nothing collected" - it walked back to The Field West of Amherst to hunt again
    have_biggs = False
    for _ in range(3):                                   # (a single read can miss a line)
        if has_quest(run, "biggs"):
            have_biggs = True
            break
        time.sleep(0.3)
    if not have_final and not have_biggs:
        log("[get21] Mai's and Biggs's quests are both handed in - training on A Split Road "
            f"to level {STOP_LEVEL}, then Southperry")
        if seen[0] < STOP_LEVEL:
            if not go(run, mid, SPLIT_ROAD):
                return False
            mid = SPLIT_ROAD
            if not train_to(STOP_LEVEL)(run, SPLIT_ROAD):
                return False
        if not to_southperry(run, mid):
            return False
        log("[get21] in Southperry at level 10")
        return True

    def update():
        q = read_helper(run)
        sure.add(q, field_counts(q))

    def all_in():
        return all(best.get(k, 0) >= n for k, n in FIELD_NEED.items()
                   if not (k == "mush" and "mush_handed" in best))

    def level_up():
        v = lv.read(run.c.vision.frame())
        if v is not None and v > seen[0]:
            seen[0] = v
        return seen[0] >= STOP_LEVEL

    last = [None]

    def done():
        if level_up():
            return True
        update()
        snap = {k: v for k, v in best.items() if k in FIELD_NEED}
        if snap != last[0]:
            last[0] = snap
            log(f"  [get21] field quests: {snap} (need {FIELD_NEED})")
        return all_in()

    for _ in range(6):            # (one read after a restart missed the Cap: off to the field)
        update()
        if all_in():
            break
        time.sleep(0.5)
    log(f"  [get21] field quests at the start: { {k: v for k, v in best.items() if k in FIELD_NEED} }")
    if seen[0] < STOP_LEVEL and not all_in():
        if not go(run, mid, FIELD_WEST):
            return False
        mid = FIELD_WEST
        # (the user's call) only the Orange Mushroom floors: clear them, change channel for
        # fresh spawns, again - until both quests are in or level 10
        rounds = [0]

        def next_channel(hunter):
            rounds[0] += 1
            hunter.change_channel(f"round {rounds[0]} of the Orange Mushroom floors done")

        if not done() and not hunt_mobs(run, until=done, mobs_only={"Orange Mushroom"},
                                        on_round=next_channel):
            log("[get21] the hunt stopped before level 10 / the field quests")
            return False
        if seen[0] >= STOP_LEVEL:
            log(f"[get21] level {seen[0]} - done hunting here")
        else:
            log("[get21] Mai's mushroom and Biggs's items are in - back to hand them in")

    # Mai on A Split Road (on the way to Southperry)
    if best.get("mush", 0) >= 1 and "mush_handed" not in best:
        if not go(run, mid, SPLIT_ROAD):
            return False
        mid = SPLIT_ROAD
        talk_to_each("Mai")(run, SPLIT_ROAD)
    # Biggs in Southperry next (the user: hand both quests in, then train) - talking costs
    # nothing if it isn't complete. Skipped when his quest is gone from the helper already
    if has_quest(run, "biggs") or best.get("cap", 0) >= 1:
        if not go(run, mid, SOUTHPERRY):
            return False
        mid = SOUTHPERRY
        talk_to_each("Biggs")(run, SOUTHPERRY)
        time.sleep(1.0)
        log("[get21] Biggs's quest " + ("STILL listed" if has_quest(run, "biggs")
                                         else "handed in"))
    # not level 10 yet: back to A Split Road and train there until it is
    if not level_up():
        if not go(run, mid, SPLIT_ROAD):
            return False
        mid = SPLIT_ROAD
        log(f"[get21] training on A Split Road to level {STOP_LEVEL}")
        if not train_to(STOP_LEVEL)(run, SPLIT_ROAD):
            return False
    if not to_southperry(run, mid):
        return False
    log("[get21] in Southperry at level 10")
    return True


LITH_HARBOR = "010000000"     # Victoria Island, where Shanks's ship lands


def shanks_sail(run, mid):
    """Southperry: walk to Shanks, say YES to his ship (150 mesos) and wait to land in Lith
    Harbor on Victoria Island. His page has YES / NO buttons (templates/ui/npc_yes.png) - not
    the Accept page or blue choices the other NPCs use."""
    c, log = run.c, run.log
    # stage 11 isn't finished while Mai's or Biggs's quest is still listed (a restart in
    # Southperry mid-hand-in lands here): finish it first - it hands both in and trains to 10
    open_quest = False
    for _ in range(3):                                   # (a single read can miss a line)
        if has_quest(run, "biggs") or has_quest(run, "final"):
            open_quest = True
            break
        time.sleep(0.3)
    if open_quest:
        log("[get21] Biggs's or Mai's quest is still listed - finishing stage 11 first")
        if not mai_final(run, mid):
            return False
        mid, _ = _where_soon(run)
        mid = mid or SOUTHPERRY
    # only at level 10+ (the user's rule): under it, train on A Split Road first
    lv = Level(log)
    now = None
    for _ in range(5):
        now = lv.read(c.vision.frame())
        if now is not None:
            break
        time.sleep(0.3)
    if now is None:
        log("[get21] can't read the level - not sailing until it's known to be 10+")
        return False
    if now < STOP_LEVEL:
        log(f"[get21] level {now} - Shanks's ship waits for level {STOP_LEVEL}: "
            "training on A Split Road first")
        if not go(run, mid, SPLIT_ROAD):
            return False
        mid = SPLIT_ROAD
        if not train_to(STOP_LEVEL)(run, SPLIT_ROAD):
            return False
    if not go(run, mid, SOUTHPERRY):
        return False
    p = npc(SOUTHPERRY, "Shanks")
    n, e = run.nav()
    log("[get21] walking to Shanks for the ship to Victoria Island")
    if not run.goto(n, e, p["x"], p["y"], tol=2.0, why="Shanks", fight=False):
        log("[get21] couldn't reach Shanks")
        return False
    for attempt in range(3):
        time.sleep(0.4)
        park_mouse(c)
        c.tap(c.keys.get("npc", "n"))
        opened = False
        for _ in range(15):
            time.sleep(0.2)
            if ui_find(c.vision.frame(), "npc_endchat"):
                opened = True
                break
        if not opened:
            log("[get21] Shanks's chat didn't open - trying again")
            continue
        said_yes = False
        for i in range(12):
            time.sleep(1.0)                              # (the text types itself out)
            f = c.vision.frame()
            if not ui_find(f, "npc_endchat"):
                break                                    # chat closed (sailing, or done)
            run.shot(f"shanks{i}")
            yes = ui_find(f, "npc_yes")
            if yes:
                log("  [get21] Shanks: YES - sailing to Victoria Island")
                c.tap("y")
                time.sleep(0.8)
                if ui_find(c.vision.frame(), "npc_yes"):  # (Y didn't take: click the button)
                    sys.path.insert(0, str(ROOT / "tools"))
                    from mouse import Mouse
                    Mouse(vision=c.vision, focus_window=False).click(*yes, jitter=1)
                    time.sleep(0.5)
                    park_mouse(c)
                said_yes = True
            elif ui_find(f, "npc_accept"):
                c.tap("y")
            else:
                c.tap("enter")
        if not said_yes:
            log("[get21] Shanks's chat ended without a YES page - trying again")
            continue
        # the ship: a loading screen and Lith Harbor (or a ride first) - wait for the map
        log("[get21] waiting to land in Lith Harbor")
        end = time.time() + 120
        while time.time() < end:
            c.check_stop()
            time.sleep(2.0)
            got, name = _map_now()                       # (the ship's loading screen: nothing to read)
            if got == LITH_HARBOR:
                c.vision.minimap = None
                log("[get21] landed in Lith Harbor - Victoria Island")
                return True
            if got and got != SOUTHPERRY:
                log(f"  [get21] on {name} ({got}) - still on the way")
        log("[get21] didn't arrive in Lith Harbor within 2 minutes")
        return False
    return False


# ---- stage 13: Lith Harbor - quests, a scroll from Mina, Phil's taxi to Perion ---------------
LITH_STORE = "010000002"      # Lith Harbor Department Store (Mina's shop): no minimap box there
PERION = "010004000"
STORE_DOOR = (4247, 436)      # Lith Harbor portal in01 (world px)
STEPS_FILE = ROOT / "logs" / "get21_steps.json"   # which parts of a stage are done (restarts),
                                                  # by which character


def _steps(stage):
    try:
        d = json.loads(STEPS_FILE.read_text())
        mine = d.get("stage") == stage and d.get("who") == _char["name"]
        return set(d.get("done", [])) if mine else set()
    except (OSError, ValueError):
        return set()


def _step_done(stage, step):
    done = _steps(stage) | {step}
    try:
        STEPS_FILE.write_text(json.dumps({"stage": stage, "who": _char["name"], "done": sorted(done)}))
    except OSError:
        pass


def screen_lines(frame, box, scale=1.0):
    """OCR lines inside box (x0, y0, x1, y1): [(text, (x, y) screen centre, x left)]."""
    global _ocr
    if _ocr is None:
        from capture import make_ocr
        _ocr = make_ocr()
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    if scale != 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr(np.ascontiguousarray(crop[..., ::-1]))
    out = []
    for quad, text, _ in sorted(res or [], key=lambda r: r[0][0][1]):
        qx0 = min(p[0] for p in quad) / scale; qx1 = max(p[0] for p in quad) / scale
        qy0 = min(p[1] for p in quad) / scale; qy1 = max(p[1] for p in quad) / scale
        out.append((text, (int(x0 + (qx0 + qx1) / 2), int(y0 + (qy0 + qy1) / 2)), int(x0 + qx0)))
    return out


def _click(c, x, y, clicks=1):
    sys.path.insert(0, str(ROOT / "tools"))
    from mouse import Mouse
    Mouse(vision=c.vision, focus_window=False).click(x, y, clicks=clicks, jitter=0)
    time.sleep(0.15)
    park_mouse(c)


def _map_now():
    """where(), or (None, None) where there's no minimap box (the store's is only a title)."""
    try:
        return where()
    except RuntimeError:
        return None, None


def _where_soon(run, wait=15.0):
    """where(), looking again for up to `wait` s: a loading screen (after a revive, say) shows neither
    a minimap nor a title. (None, None) if it stays that way. With another window over it: once that's gone."""
    if travel._covered(getattr(run, "c", None)):
        travel._wait_uncovered(run.c, run.stop, run.log)
    end = time.time() + wait
    while True:
        got = _map_now()
        if got[0] or time.time() >= end or run.stopped():
            return got
        time.sleep(0.5)


def _bright(frame):
    return float(frame[100:600, 300:1080].mean()) > 40          # (a loading screen is black)


def _dark(frame):
    return float(frame[100:600, 300:1080].mean()) < 10


def through_door(run, door, nudge, what, hold=False, timeout=180):
    """Walk to a door (world px) and press Up once, `nudge` minimap px beside it. hold (that didn't
    take before): walk across it with Up held first (travel.walk_out). False if we didn't get to
    it. Whether we're in, the caller sees: these rooms have no minimap."""
    n, e = run.nav()
    if not run.goto(n, e, *door, tol=1.5, timeout=timeout, why=what, fight=True):
        return False
    _, cur = e.here()
    x = n.wz_tf.x(door[0])
    if not hold or cur is None or not travel.walk_out(run.c, n, x, (cur.x0, cur.x1)):
        run.c.move_to(x + nudge, tol=0.5, timeout=6)
        run.c.nudge_to(x + nudge, tol=0.5)
        time.sleep(0.2)
        run.c.tap("up", hold=0.35, after=0.1)
    return True


def lith_enter_store(run):
    """Walk to the store's door and press Up: True once inside (no minimap box, not loading).
    (travel's portal code waits for a minimap to come back - the store has none, so it pressed
    Up again inside, right on the way-out door, and walked back out.)"""
    c, log = run.c, run.log
    for tries, nudge in enumerate((0.0, 0.5, -0.5, 1.0)):
        if not through_door(run, STORE_DOOR, nudge, "the Department Store door", hold=tries > 0):
            continue
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.5)
            f = c.vision.frame()
            if _map_now()[0] in (None, LITH_STORE) and _bright(f):
                time.sleep(1.0)
                if _map_now()[0] in (None, LITH_STORE):
                    log("[get21] inside the Lith Harbor Department Store")
                    c.vision.minimap = None
                    return True
        log(f"  [get21] Up at the store door didn't take us in ({tries + 1}/4)")
    return False


COAST_PX = 21.0       # screen px still walked after we let go of the key (the picture is ~0.1 s old)
WALK_PX_S = 125.0     # screen px/s walking (game_physics.py)


def _walk_screen_x(run, goal, tol=6, timeout=8):
    """Indoors with no minimap: walk to the character's screen x = goal. The key is let go early,
    by what the character still walks on after that (measured every time); short taps do the
    rest. Returns where it stands now (screen x, y), or None if it can't be seen."""
    c = run.c
    end = time.time() + timeout
    me = run.player(c.vision.frame())
    while me and abs(goal - me[0]) > tol and time.time() < end:
        c.check_stop()
        d, s = ("right", 1) if goal > me[0] else ("left", -1)
        left = (goal - me[0]) * s
        if left <= 40:
            c.tap(d, hold=max(0.03, left / WALK_PX_S), after=0.0)
        else:
            coast, x = getattr(run, "coast", COAST_PX), None
            c.down(d)
            try:
                while time.time() < end and (x is None or (goal - x) * s > coast):
                    c.check_stop()
                    time.sleep(0.01)
                    me = run.player(c.vision.frame())
                    x = me[0] if me else x
            finally:
                c.up(d)
                c.release_all()
        time.sleep(0.35)                             # (until it stands, and the picture shows it)
        me = run.player(c.vision.frame())
        if me and left > 40 and x is not None and 0 <= (me[0] - x) * s <= 60:
            run.coast = 0.5 * coast + 0.5 * (me[0] - x) * s
    return me


def _walk_out_of_room(run, door_x, lo=-1e9, hi=1e9, hold=False):
    """Indoors with no minimap: stand on the door at screen x door_x and press Up once. hold (that
    didn't take before): first over it and back with Up held, until the screen goes black or the
    character is suddenly somewhere else, if there's room for it (lo, hi = the floor's ends)."""
    c, seen = run.c, [None]

    def look():
        seen[0] = c.vision.frame()
        return run.player(seen[0])
    moved = c.jumped(look(), 90, speed=150)
    if not hold or not c.walk_over(door_x, lambda p: _dark(seen[0]) or moved(p), lo, hi, where=look, unit=16.0,
                       coast=getattr(run, "coast", COAST_PX) + 3):
        _walk_screen_x(run, door_x)
        c.tap("up", hold=0.35, after=0.1)


def _mesos(frame):
    """Mesos shown in the shop's box (the right half), or None."""
    for t, _, _ in screen_lines(frame, (815, 290, 915, 307), scale=2.0):
        digits = re.sub(r"[^\d]", "", t)
        if digits:
            return int(digits)
    return None


# a room of one screen doesn't scroll: the game draws it in the middle of the window, so a place in
# it is always at the same screen x, wherever we stand (Mina on every picture of the store: 433)
ROOM_MID = 691                        # screen x of the room's world x 0
STORE_OUT = 300                       # world x of the store's way out (portal out01)
MINA_STAND = 42                       # px right of Mina we stand to talk to her
SHOP_LIST = (500, 352, 668, 592)      # Mina's buy list (screen px, shop open)
SHOP_DOWN = (677, 582)                # its down arrow
SHOP_BUY = (646, 268)                 # BUY ITEM


def buy_lith_scroll(run):
    """In the store: walk to Mina, open her shop, buy one Return Scroll to Lith Harbor (500
    mesos), leave the shop. True if the mesos went down by the price."""
    c, log = run.c, run.log
    me = run.player(c.vision.frame())
    if not me:
        log("[get21] can't see the character in the store")
        return False
    at_mina = ROOM_MID + npc(LITH_STORE, "Mina")["x"] + MINA_STAND
    log("[get21] walking to Mina")
    _walk_screen_x(run, at_mina)
    shop = None
    for _ in range(3):
        park_mouse(c)
        c.tap(c.keys.get("npc", "n"))
        for _ in range(15):
            time.sleep(0.2)
            shop = ui_find(c.vision.frame(), "shop_leave")
            if shop:
                break
        if shop:
            break
        _walk_screen_x(run, at_mina - 30)
    if not shop:
        log("[get21] Mina's shop didn't open")
        return False
    run.shot("shop")
    before = _mesos(c.vision.frame())
    row = None
    for _ in range(12):                    # the scroll is near the bottom of her list
        for t, xy, _ in screen_lines(c.vision.frame(), SHOP_LIST):
            if re.search(r"lith\s*harb", t, re.I) and "near" not in t.lower():
                row = xy
                break
        if row:
            break
        for _ in range(3):
            _click(c, *SHOP_DOWN)
            time.sleep(0.1)
    if not row:
        log("[get21] no Return Scroll to Lith Harbor in Mina's list")
        _click(c, *shop)
        return False
    log(f"[get21] buying a Return Scroll to Lith Harbor (have {before} mesos)")
    _click(c, *row)
    time.sleep(0.3)
    _click(c, *SHOP_BUY)
    time.sleep(0.8)
    ask = None
    for t, xy, x_left in screen_lines(c.vision.frame(), (560, 370, 820, 470)):
        if "how many" in t.lower():
            ask = (x_left, xy[1])
            break
    if ask:
        _click(c, ask[0] + 166, ask[1] + 69)      # its O.K. (the amount is already 1)
    else:
        c.tap("enter")
    time.sleep(1.0)
    after = _mesos(c.vision.frame())
    run.shot("shop_bought")
    log(f"  [get21] mesos {before} -> {after}")
    ok = before is not None and after is not None and 0 < before - after <= 600
    _click(c, *shop)                       # LEAVE STORE
    time.sleep(0.8)
    return ok


def _came_out(run, town, wait=8.0):
    """Up was pressed on the way out of a room: True once we're in `town`."""
    end = time.time() + wait
    while time.time() < end:
        time.sleep(0.5)
        if _map_now()[0] == town:
            run.c.vision.minimap = None
            run.log(f"[get21] back out in {wzmaps.index()[town]['name']}")
            return True
    return False


def lith_leave_store(run):
    """Walk onto the store's door (out01), from anywhere in the room, and go out to Lith Harbor."""
    if not run.player(run.c.vision.frame()):
        run.log("[get21] can't see the character in the store")
        return False
    for tries, off in enumerate((0, 8, -8)):
        _walk_out_of_room(run, ROOM_MID + STORE_OUT + off, hold=tries > 0)
        if _came_out(run, LITH_HARBOR):
            return True
    return False


def taxi(run, mid, who, to_word):
    """A town taxi on map `mid`: Phil ("Please take me somewhere else" -> the town -> YES) or
    a Regular Cab (an intro page -> the town -> YES). True once on the new map."""
    c, log = run.c, run.log
    n, e = run.nav()
    p = npc(mid, who)
    sx, sy = NPC_STAND.get((mid, who.lower()), (p["x"], p["y"]))
    if not run.goto(n, e, sx, sy, tol=2.0, why=who, fight=False):
        log(f"[get21] couldn't reach {who}")
        return False
    for attempt in range(3):
        park_mouse(c)
        c.tap(c.keys.get("npc", "n"))
        time.sleep(1.5)
        said_yes = False
        for i in range(8):
            f = c.vision.frame()
            box = dialog_box(f)
            if box is None:
                break
            run.shot(f"taxi{i}")
            yes = ui_find(f, "npc_yes")
            if yes:
                log(f"  [get21] {who}: YES - the taxi to {to_word.title()}")
                c.tap("y")
                time.sleep(0.8)
                if ui_find(c.vision.frame(), "npc_yes"):
                    _click(c, *yes)
                said_yes = True
                break
            lines = screen_lines(f, (box[0] + 150, box[1], box[2] - 20, box[3] - 60))
            pick = next((xy for t, xy, _ in lines if re.search(to_word, t, re.I)), None) or \
                next((xy for t, xy, _ in lines if re.search(r"somewhere\s*else", t, re.I)), None)
            if pick:
                _click(c, *pick)
                time.sleep(1.5)
                continue
            if any(re.search(r"job|towns", t, re.I) for t, _, _ in lines):
                log(f"  [get21] {who}'s menu without the taxi line read - trying again")
                c.tap("esc")
                break
            c.tap("enter")
            time.sleep(1.2)
        if not said_yes:
            time.sleep(0.8)
            continue
        end = time.time() + 30
        while time.time() < end:
            c.check_stop()
            time.sleep(1.0)
            got, name = _map_now()
            if got and got != mid:
                c.vision.minimap = None
                log(f"[get21] arrived in {name}")
                return True
        log(f"[get21] the taxi didn't leave {wzmaps.index()[mid]['name']}")
    return False


def lith_harbor(run, mid):
    """Lith Harbor (the user's list): take quests from Phil (and hand his Phil's Call straight
    back in - it's a talk-to-him quest), Teo and Olaf; buy a Return Scroll to Lith Harbor from
    Mina in the Department Store; then Phil's taxi to the town of the job picked on the app's page
    (JOBS). None picked: it stays here. Parts already done are noted in STEPS_FILE, so a restart
    (a rest on the way, a death) carries on where it was."""
    c, log = run.c, run.log
    run.fighter.log = log
    me = 13
    done = _steps(me)
    if _map_now()[0] in (None, LITH_STORE) and "scroll" not in done:
        # restarted inside the store
        if buy_lith_scroll(run):
            _step_done(me, "scroll")
        if not lith_leave_store(run):
            return False
        done = _steps(me)
    elif _map_now()[0] in (None, LITH_STORE):
        if not lith_leave_store(run):
            return False
    if "quests" not in done:
        if has_quest(run, "teo") and has_quest(run, "olaf"):
            log("[get21] Teo's and Olaf's quests are already listed")
        else:
            r = run.talk_to(LITH_HARBOR, "Phil", fight=False)
            log(f"[get21] Phil: {r}")
            if r == "accepted":                 # Phil's Call: handed in by talking again
                time.sleep(0.8)
                log(f"[get21] Phil again (hand in Phil's Call): {run.talk(accept=True)}")
            for nm in ("Teo", "Olaf"):
                if has_quest(run, nm.lower()):
                    continue
                r = run.talk_to(LITH_HARBOR, nm, fight=True)
                if r == "none":
                    log(f"[get21] no dialog with {nm} - stopping here")
                    return False
                if r != "accepted":
                    time.sleep(0.8)
                    log(f"[get21] {nm} again: {run.talk(accept=True)}")
        _step_done(me, "quests")
    if "scroll" not in _steps(me):
        if not lith_enter_store(run):
            log("[get21] couldn't get into the Department Store")
            return False
        bought = buy_lith_scroll(run)
        if bought:
            _step_done(me, "scroll")
        else:
            log("[get21] didn't see the scroll bought (mesos unchanged) - going on anyway")
        if not lith_leave_store(run):
            log("[get21] couldn't get out of the store")
            return False
    j = JOBS.get(load_job())
    if j is None or _is_beginner(c) is False:                   # (no job picked, or it has one already)
        return True
    return taxi(run, LITH_HARBOR, "Phil", j["city"].lower())


# ---- stage 14: the first job, in the town of the one picked on the app's page, then the cab to Henesys
JOB_STAGE = 13                # the last one before it: ends with the taxi there
JOB_FILE = ROOT / "logs" / "get21_job.txt"       # the job picked
SANCTUARY = "010004003"       # Warriors' Sanctuary (Dances with Balrog): no minimap box there
HENESYS = "010001000"
SANCTUARY_DOOR = (1984, -107)  # Perion portal in02, at the very top of the town (world px)
JOB_BOX = (372, 766, 500, 782)  # the job name beside the level, bottom left ("Beginner")
SANCT_TALK_X = 455            # Sanctuary screen x (one fixed screen): in front of his pedestal
SANCT_DOOR_X = 938            # ... and its door, on a platform (feet at y 538) over two steps (560, 582)
SANCT_TOP_Y = 549
SANCT_TOP = (897, 977)        # ... the platform's ends
ELLINIA = "010002000"
LIBRARY = "010002003"         # Magic Library (Grendel the Really Old): no minimap box either
LIBRARY_DOOR = (334, -3987)   # Ellinia portal jobin00, at the very top of the town (world px)
LIBRARY_OUT = 253             # world x of the library's way out (portal jobout00), on its one long floor,
LIBRARY_WALL = 339            # ... and of the wall right of it
GRENDEL = (684, 370)          # he floats over the middle of the floor (screen px)
CLIMB_S = 400                 # s for the way up a town to a door at its top


def job_name(frame):
    """The character's job as shown by the level ("Beginner", "Swordsman"), or None."""
    t = " ".join(x for x, _, _ in screen_lines(frame, JOB_BOX, scale=2.0)).strip()
    return t or None


def _job(c):
    """job_name(), looking a few times."""
    for _ in range(3):
        j = job_name(c.vision.frame())
        if j:
            return j.lower()
        time.sleep(0.3)
    return None


def _is_beginner(c):
    j = _job(c)
    return None if j is None else "begin" in j


def enter_indoor(run, door, inside, what):
    """Walk to a door (world px) and press Up: True once on `inside` (a room with no minimap box,
    told by its title bar - travel's portal code waits for a minimap that never comes)."""
    c, log = run.c, run.log
    missed = False
    for tries, nudge in enumerate((0.0, 0.5, -0.5, 1.0)):
        if not through_door(run, door, nudge, what, hold=missed, timeout=CLIMB_S):
            continue
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.5)
            if _map_now()[0] == inside and _bright(c.vision.frame()):
                log(f"[get21] inside {wzmaps.index()[inside]['name']}")
                c.vision.minimap = None
                return True
        missed = True
        log(f"  [get21] Up at the {what} didn't take us in ({tries + 1}/4)")
    return False


def ask_for_job(run, who, at=None, click=None):
    """In a job instructor's room (one fixed screen): YES to the job, read through, close the Skill
    window it opens. at: the screen x to walk to first, for the chat key. click: where the instructor is
    on screen, for a room where we can't see ourselves (leave_library) - a double click from the door,
    else the chat key, else that from below them. True if the job now isn't Beginner."""
    c, log = run.c, run.log
    if at is not None:
        if not run.player(c.vision.frame()):
            log(f"[get21] can't see the character in {who}'s room")
            return False
        log(f"[get21] walking to {who}")
        _walk_screen_x(run, at)
    for attempt in range(4):
        if click and attempt in (0, 3):
            log(f"[get21] clicking on {who}")
            _click(c, *click, clicks=2)
        else:
            if click and attempt == 2:
                _walk_blind(c, click[0] - ROOM_MID - LIBRARY_OUT)
            park_mouse(c)
            c.tap(c.keys.get("npc", "n"))
        time.sleep(1.5)
        if not ui_find(c.vision.frame(), "npc_endchat"):
            log(f"  [get21] no answer from {who}")
            if at is not None:
                _walk_screen_x(run, at - 30)
            continue
        for i in range(12):
            f = c.vision.frame()
            if not ui_find(f, "npc_endchat"):
                break
            run.shot(f"job{i}")
            if ui_find(f, "npc_yes"):
                log(f"  [get21] {who}: YES to the job")
                c.tap("y")
            elif ui_find(f, "npc_accept"):
                c.tap("y")
            else:
                c.tap("enter")
            time.sleep(1.8)
        break
    time.sleep(1.0)
    _click(c, 1251, 98)                     # the Skill window's X (it opens on the job change)
    time.sleep(0.5)
    j = _job(c)
    log(f"[get21] job now: {j}")
    return j is not None and "begin" not in j


def _walk_blind(c, px):
    """Walk px screen px (+ = right), by time."""
    end, key = time.time() + abs(px) / WALK_PX_S, "right" if px > 0 else "left"
    c.down(key)
    try:
        while time.time() < end:
            c.check_stop()
            time.sleep(0.01)
    finally:
        c.up(key)
    time.sleep(0.35)


def leave_library(run):
    """In the Magic Library the floor is so low on screen that the chat box and the quick slots cover our
    name tag nearly everywhere (12-26: "can't see the character", standing on the door). We come in on
    the way out: one Up right there. Didn't take: from the wall beside it back to it, by time."""
    c, door = run.c, ROOM_MID + LIBRARY_OUT
    for off in (None, 0, 8, -8):
        if off is not None:
            _walk_blind(c, 2 * LIBRARY_WALL + 40)
            _walk_blind(c, LIBRARY_OUT - LIBRARY_WALL + off)
            if any(run.player(c.vision.frame()) for _ in range(4)):     # (it does show now and then)
                _walk_screen_x(run, door + off)
        c.tap("up", hold=0.35, after=0.1)
        if _came_out(run, ELLINIA):
            return True
    return False


def leave_sanctuary(run):
    """The Sanctuary's door (out02) is on a platform two steps above the floor. The steps are
    right above each other: stand under the door, jump straight up onto them, and Up."""
    c, log = run.c, run.log
    up = lambda p: p is not None and p[1] < SANCT_TOP_Y
    for tries, nudge in enumerate((0, 0, 6, -6, 0)):
        me = _walk_screen_x(run, SANCT_DOOR_X + nudge)
        for _ in range(4):
            if up(me):
                break
            c.tap(c.keys["jump"])
            time.sleep(0.9)
            me = run.player(c.vision.frame())
        if not up(me):
            log(f"  [get21] couldn't get up to the door (at {me})")
            continue
        _walk_out_of_room(run, SANCT_DOOR_X + nudge, *SANCT_TOP, hold=tries > 0)
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.5)
            if _map_now()[0] == PERION:
                c.vision.minimap = None
                log("[get21] back out in Perion")
                return True
        log(f"  [get21] Up at the door didn't take us out (at {me}, the door is at x={SANCT_DOOR_X})")
    return False


# Each job of the picker on the app's page. at: where to stand for the instructor (screen x)
JOBS = {
    "warrior": {"city": "Perion", "town": PERION, "room": SANCTUARY, "door": SANCTUARY_DOOR,
                "who": "Dances with Balrog", "quests": (("Ayan", "stump horror"), ("Silas Irons", "silas")),
                # (him on a pedestal at the left: the ground in front of it is close enough to talk)
                "at": SANCT_TALK_X, "click": None, "leave": leave_sanctuary,
                "does": "Perion: Ayan's and Silas's quests, warrior job, cab to Henesys"},
    "mage": {"city": "Ellinia", "town": ELLINIA, "room": LIBRARY, "door": LIBRARY_DOOR,
             "who": "Grendel the Really Old", "quests": (), "at": None, "click": GRENDEL, "leave": leave_library,
             "does": "Ellinia: up to the Magic Library, mage job, cab to Henesys"},
}


def load_job():
    """The first job picked on the app's page: a key of JOBS, or None (not picked yet)."""
    try:
        job = JOB_FILE.read_text().strip().lower()
    except OSError:
        return None
    return job if job in JOBS else None


def save_job(job):
    JOB_FILE.parent.mkdir(exist_ok=True)
    JOB_FILE.write_text(job)


def use_job(job):
    """Stages 13 and 14 for this job: the taxi to its town, and the job itself (None: neither)."""
    j = JOBS.get(job)
    lith, first = STAGES[JOB_STAGE - 1], STAGES[JOB_STAGE]
    lith["to"] = j["town"] if j else LITH_HARBOR
    lith["name"] = "Lith Harbor: Phil/Teo/Olaf quests, a Lith Harbor scroll" + (
        f", taxi to {j['city']}" if j else "")
    first["maps"] = [j["town"], j["room"]] if j else []
    first["name"] = j["does"] if j else "The first job: pick it above"


def first_job(run, mid):
    """In the town of the job picked: the quests there (the user's list for Perion), the job from its
    instructor, in a room at the very top of the town, then the Regular Cab to Henesys."""
    c, log = run.c, run.log
    run.fighter.log = log
    me = JOB_STAGE + 1
    j = next(j for j in JOBS.values() if mid in (j["town"], j["room"]))
    town, room = j["town"], j["room"]
    place = wzmaps.index()[room]["name"]

    def inside():
        if _is_beginner(c) is not False:
            ask_for_job(run, j["who"], j["at"], j["click"])
        if j["leave"](run):
            return True
        log(f"[get21] couldn't get out of {place}")
        return False
    if mid == room or _map_now()[0] == room:
        if not inside():
            return False
    if "quests" not in _steps(me):
        for who, word in j["quests"]:
            if has_quest(run, word):
                log(f"[get21] {who}'s quest is already listed")
                continue
            r = run.talk_to(town, who, fight=True)
            log(f"[get21] {who}: {r}")
            if r == "none":
                return False
        _step_done(me, "quests")
    if _is_beginner(c) is not False:
        if not enter_indoor(run, j["door"], room, f"{place} door"):
            log(f"[get21] couldn't get into {place}")
            return False
        if not inside():
            return False
        if _is_beginner(c) is not False:
            log(f"[get21] still a Beginner after {j['who']} - stopping here (the first job takes level 10)")
            return False
    if taxi(run, town, "Regular Cab", "henesys"):
        return True
    log("[get21] no cab (not enough mesos?) - walking to Henesys")
    return go(run, town, HENESYS)


# ---- stage 15: Mushroom Garden (Henesys) to level 21, with potions and Power Strike --------
MUSHROOM_GARDEN = "010001021"     # (via Henesys Hunting Ground: not Maple Island's 000001003)
GARDEN_LEVEL = 21


def mushroom_garden(run, mid):
    """Travel to Mushroom Garden and hunt there until level 21 with the app profile's
    settings (PROFILE_NAME): potions, skill key, and what to hit (Training > Monsters) - set up as
    HP End < 50%, MP Page Down < 10%, skill C on Orange Mushrooms, plain attack on the rest. A
    Magician: the skill and range of the profile's mage class, whichever class it's set to."""
    run.cls = "mage" if "magic" in (_job(run.c) or "") else None
    apply_profile(run)
    if not go(run, mid, MUSHROOM_GARDEN):
        return False
    return train_to(GARDEN_LEVEL)(run, MUSHROOM_GARDEN)


STAGES += [
    {"name": "Leave the first map", "maps": ["000000001"], "do": "portal", "to": "000000010"},
    {"name": "Through Mushroom Town", "maps": ["000000010"], "do": "portal", "to": "000000020"},
    {"name": "To the East Entrance", "maps": ["000000020"], "do": "portal", "to": "000000030"},
    {"name": "Todd's How-to-Hunt", "maps": ["000000030"], "do": todd_quest, "to": "000000040"},
    {"name": "Sam's Suggestion", "maps": ["000000040"], "do": sam_quest, "to": "000000041"},
    # (training moved between II and III; III it is - the user's call. II's monsters were
    # thin and its little bridge hid the character's name tag)
    {"name": "On to Snail Hunting Ground III", "maps": ["000000041"], "do": "portal", "to": "000000042"},
    # (one stage per map - stage_for() picks a map's first: train, then walk on)
    {"name": "Train to level 6, then on to A Split Road", "maps": ["000000042"],
     "do": train_then(6, "000000050"), "to": "000000050"},
    # (the user said "Mia"; the game data's NPC here is Mai)
    {"name": "Talk to Maria and Mai, then on to Amherst", "maps": ["000000050"],
     "do": then_travel(talk_to_each("Maria", "Mai", once=8), "000001010"), "to": "000001010",
     "notes": {"Maria", "Mai"}},                 # (noted = only the way to `to` is left)
    # (Maria's Letter: hand it to Lucas in Amherst. The field between is on the way: a stop
    # there - a death, a restart - carries on to Amherst)
    {"name": "Maria's letter to Lucas, Rain's quiz, Pio's crates, back to A Split Road",
     "maps": ["000001010", "000001000"], "do": amherst, "to": "000000050", "notes": {"Pio"}},
    {"name": "Lucas's reply to Maria, Mai's Training", "maps": ["000000050"],
     "do": split_road_back, "to": FIELD_WEST, "notes": {"Biggs"}},
    # (ends in Southperry: a restart there finds stage 11 brought it there - done)
    {"name": "Field West of Amherst to level 10 / Mai's + Biggs's quests, end in Southperry",
     "maps": [FIELD_WEST, "000000050"], "do": mai_final, "to": SOUTHPERRY},
    {"name": "Shanks's ship to Victoria Island", "maps": [SOUTHPERRY],
     "do": shanks_sail, "to": LITH_HARBOR},
    # (13 and 14: names, maps and where they lead by the job picked - use_job)
    {"name": "", "maps": [LITH_HARBOR, LITH_STORE], "do": lith_harbor, "to": LITH_HARBOR},
    {"name": "", "maps": [], "do": first_job, "to": HENESYS},
    # (the garden first: a death walks back there; the Henesys maps on the way pick it too)
    {"name": "Mushroom Garden to level 21 (potions, skill and monsters from the profile)",
     "maps": [MUSHROOM_GARDEN, HENESYS, "010001010", "010001020"], "do": mushroom_garden,
     "to": None},
]
use_job(load_job())


def rest_here(r, hp):
    """Rest on the map we're on (HP ran low while travelling), then carry on."""
    from stage_brain import StageBrain
    r.log(f"[get21] HP {hp:.0%} on the way - resting before going on")
    n, e = r.nav()
    try:
        StageBrain(r, n, e, hunting=False).rest(hp)
    except Died:
        pass                                   # (the main loop reads the map again)


LEDGE_COST = {"climb": 12, "descend": 12}   # minimap px of walking a move is worth (others: 4)
SAFE_FAR = 90            # ... and a ledge is looked for up to this far away (13 s of walking)
ARRIVE_LOW = 60          # ... and arriving on a map with monsters with hardly any HP left


def safe_spots(e, cur, x, here, back, tf):
    """Where to run with low HP between two maps, nearest first: [(cost in minimap px, "ledge",
    floor) or (cost, "portal", map id)], up to SAFE_FAR away. A ledge: a floor nothing spawns on or
    can walk onto, a few moves from here at most. A portal: into a map without monsters, or - last,
    it died on arriving - into `back`, the map we're going to (None: busy on this map)."""
    import heapq
    spots, reach = [], e.spawn_reach()
    quiet = lambda q: not e.spawn_on.get(q.id) and not reach.get(q.id) and q.x1 - q.x0 >= 4
    done = {}                                       # floor id -> (cost to get there, x there)
    if cur is not None and e.spawn_on:
        heap = [(0.0, cur.id, x)]
        while heap:
            cost, pid, at = heapq.heappop(heap)
            if pid in done:
                continue
            done[pid] = (cost, at)
            p = e.graph.by_id[pid]
            if quiet(p):
                spots.append((cost, "ledge", p))
                continue
            for q, (kind, mx) in e.graph.allowed_moves(p):
                c = cost + abs(mx - at) + LEDGE_COST.get(kind, 4)
                if q.id not in done and c <= SAFE_FAR and not e.across_gap(p, q, kind) and e.graph.cost(p, q, kind, mx) is not None:
                    heapq.heappush(heap, (c, q.id, mx))
    for p, to in travel.graph().get(here, []):
        monsters = bool(wzmaps.load(to)["spawns"])
        px, py = tf.x(p["x"]), tf.y(p["y"]) - 6.5       # (positions are the minimap dot's: 6.5 up)
        on = min((q for q in e.graph.platforms if q.id in done and q.x0 - 1 <= px <= q.x1 + 1
                  and abs(q.level_at(px) - py) <= 4), key=lambda q: abs(q.level_at(px) - py), default=None)
        if on is not None and (to == back or not monsters):
            cost = done[on.id][0] + abs(px - done[on.id][1])
            if cost <= SAFE_FAR:
                spots.append((cost + (ARRIVE_LOW if monsters else 0), "portal", to))
    return sorted(spots, key=lambda s: s[0])


def recover(r, hp, back=None):
    """HP ran low on the way: run to a safe spot and rest there (else rest where the main loop
    would), then carry on. back: see safe_spots. False: the game's window didn't come back."""
    from controller import NotFocused
    try:
        if not run_for_safety(r, hp, back):
            rest_here(r, hp)
    except Died:
        pass                                   # (the main loop reads the map again)
    except NotFocused as ex:
        r.c.release_all()
        r.log(f"[get21] {ex}")
        return travel._wait_focus(r.c, r.stop, r.log)
    return True


def run_for_safety(r, hp, back):
    """HP ran low between two maps: run to the nearest safe spot without stopping to fight - a
    ledge nothing spawns on (rest there), or a portal to town (heal there). Walking on to a "safe"
    floor 1000 px away and fighting on the way got it killed twice on A Split Road (12-24, level
    3-4); running for the snail map's portal, it arrived with a few HP and a blue snail beside it.
    False = nothing like that here, or it didn't get there."""
    n, e = r.nav()
    e.observe()
    pos, cur = e.here()
    if not n.wz or pos is None:
        return False
    if not n.wz["spawns"]:
        heal_in_town(r)
        return True
    f, c = r.fighter, r.c
    for cost, kind, to in safe_spots(e, cur, pos[0], f"{n.wz['id']:09d}", back, n.wz_tf)[:2]:
        name = f"ledge {to.id}" if kind == "ledge" else f"the portal to {wzmaps.index()[to]['name']}"
        r.log(f"[get21] HP {hp:.0%} on the way - running for {name} ({cost:.0f} px)")
        f.flee = True
        try:
            if kind == "portal":
                if travel.travel(to, c=c, log=r.log, stop_event=r.stop, fight=True, max_hops=2):
                    heal_in_town(r)                    # (if it is one)
                    return True
                continue
            if not run_to_ledge(r, n, e, to):
                continue
        finally:
            f.flee = False
        from stage_brain import StageBrain
        StageBrain(r, n, e, hunting=False).rest(hp, here=True)
        return True
    return False


def run_to_ledge(r, n, e, ledge, timeout=25):
    """Onto that floor and to its middle, hitting nothing on the way. True when there."""
    f = r.fighter
    f.on_map(r.c, n, e)
    e.walk_tick = lambda pos, direction: r.stopped() or f.ahead(r.c, direction)
    end = time.time() + timeout
    while time.time() < end and not r.stopped():
        f.clear(r.c)                                   # (only looks whether we died)
        e.observe()
        p, cur = e.here()
        if cur is None:
            if not e.get_off():
                e.settle(timeout=1.0)
        elif cur.id != ledge.id:
            e.target = ledge
            if not e.go(cur, ledge):
                e.failed.pop(ledge.id, None)
                e.moves_to_target = 0
        else:
            if p is not None and abs(p[0] - ledge.cx) > 1.5:
                r.c.move_to(ledge.cx, tol=1.0, timeout=3)
            r.c.release_all()
            return True
    r.c.release_all()
    return False


def heal_in_town(r):
    """On a map with no monsters (a town, after reviving): stand still until HP is back up -
    walking out at the ~45% a revive gives, four red snails on A Split Road took it to 9%."""
    import types
    from nav import navigator
    r.c.vision.minimap = None              # (the last map's box: Southperry read as 239x68)
    try:
        n = navigator(types.SimpleNamespace(vision=r.c.vision))
        if n.wz and n.wz.get("spawns"):
            return
    except Exception:
        return
    hp = hp_fraction(r.c.vision.frame())
    if hp is None or hp >= REST_TO:
        return
    r.log(f"[get21] HP {hp:.0%} - healing up here before setting off (no monsters on this map)")
    end = time.time() + REST_MAX
    while time.time() < end and not r.stopped():
        hp = hp_fraction(r.c.vision.frame())
        if hp is not None and hp >= REST_TO:
            r.log(f"[get21] HP {hp:.0%} - setting off")
            return
        time.sleep(1.0)


CHAT_BOX = (380, 738, 822, 754)   # game-frame px: the chat input line (x0, y0, x1, y1)


def chat_has_text(frame):
    """Text typed in the chat input line? (Its box is white; typed letters are dark. Seen:
    the chat line got opened and the pickup key typed 'zzzz...' into it - every key went to
    the chat, the character stood still, and 'can't walk - blocked' looped.)"""
    x0, y0, x1, y1 = CHAT_BOX
    box = frame[y0:y1, x0:x1]
    if box.size == 0 or (box.min(axis=2) > 225).mean() < 0.5:     # (no white input line)
        return False
    return int((box.max(axis=2) < 90).sum()) > 40


class ChatGuard:
    """Watch the chat input line from a thread; when text shows up in it, the bot's own
    thread (at its next key press, via Controller.guard_hook) lets go of all keys, deletes
    the text with Backspace - never Enter, which would send it - and closes the line (Esc)."""

    def __init__(self, c, log, every=1.5):
        self.c, self.log, self.every = c, log, every
        self.seen = threading.Event()
        self.busy = False
        self.done = threading.Event()
        c.guard_hook = self.hook
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while not self.done.wait(self.every):
            try:
                if chat_has_text(self.c.vision.frame()):
                    self.seen.set()
            except Exception:
                pass

    def hook(self):
        if not self.seen.is_set() or self.busy:
            return
        self.busy = True
        try:
            import interception
            c = self.c
            c.release_all()
            self.log("[get21] text in the chat line (keys were typing into chat) - clearing it")
            for _ in range(10):
                for _ in range(25):
                    interception.key_down("backspace", delay=0)
                    time.sleep(0.02)
                    interception.key_up("backspace", delay=0)
                    time.sleep(0.02)
                if not chat_has_text(c.vision.frame()):
                    break
            interception.key_down("esc", delay=0)
            time.sleep(0.05)
            interception.key_up("esc", delay=0)
            time.sleep(0.2)
            still = chat_has_text(c.vision.frame())
            self.log("[get21] chat line " + ("STILL has text" if still else "cleared and closed"))
        finally:
            self.seen.clear()
            self.busy = False

    def close(self):
        self.done.set()
        if self.c.guard_hook == self.hook:
            self.c.guard_hook = None


def run(c=None, log=print, stop_event=None, jump=None, potion=None):
    """Run stages until one isn't written yet (or Stop). True if every stage that could run
    finished. A lie detector / mini game pop-up stops it (all keys let go) and alerts - the
    main bot's check: the player answers it, the bot never does."""
    import alert
    from controller import Controller
    stop_event = stop_event or (c.stop_event if c is not None else threading.Event())
    own = c is None                               # (made here: closed here, threads and all)
    c = c or Controller(keys=game_keys(jump, potion), stop_event=stop_event)
    flagged = []

    def popup(frame):
        flagged.append(frame)
        try:                                      # (to check afterwards what set it off)
            SHOTS.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(SHOTS / f"{time.strftime('%H%M%S')}_popup.png"), frame[..., ::-1])
        except Exception:
            pass
        log("[alert] lie detector / mini game pop-up on screen - stopping Get to 21")
        stop_event.set()
        c.stop_event.set()
        c.release_all()
        alert.alert("Lie detector / mini game pop-up on screen - Get to 21 stopped and let go "
                    "of all keys. Your turn to answer it.", frame)

    watch = alert.PopupWatch(c.vision.hwnd, popup)
    log("[get21] watching for the lie detector / mini game pop-up")
    chat = ChatGuard(c, log)
    from controller import Stopped
    from nav import NoMinimap
    try:
        ok = _run(c, log, stop_event)
    except Stopped:
        ok = False
        if not flagged:
            log("[get21] stopped")
    except NoMinimap as ex:                      # (it waited for it: nav.navigator)
        ok = False
        log(f"[get21] {ex} - stopping")
    finally:
        travel._fighter = None                   # (the app's own trips make theirs again)
        chat.close()
        watch.close()
        c.release_all()
        if own:
            c.close()
    if flagged:
        log("[get21] stopped for the pop-up - start it again once it's answered")
        return False
    return ok


def _run(c, log, stop_event):
    from controller import NotFocused
    _install_explorer()                  # (travel.py's planners in this process learn too)
    c.keys.setdefault("npc", "n")
    r = Run(c, log, stop_event)
    from capture import read_character_name
    got = None
    for _ in range(5):                   # (chat or a pop-up over the status bar: try again)
        got = read_character_name(c.vision.frame())
        if got:
            break
        time.sleep(0.3)
    if not got:
        set_character(None)
        log("[get21] can't read the character's name on the status bar - going by the map alone")
    else:
        set_character(got[0])
        who = current_character()
        last = load_progress(who)
        log(f"[get21] character {who}" + (f" (read as {got[0]})" if who != got[0] else "") + ": " + (f"last stage started {last}" if last
                                                else "new to Get to 21 - starting from its map"))
        if not (ROOT / "templates" / f"nametag_{who}.png").exists():
            # cut its name tag now (the detector does): without one the position tracker goes
            # by the minimap dot alone and walks back and forth past portals
            r.det
            set_character(who)
    r.fighter                            # get21's fighter for travel() too (death / low-HP checks)
    idx = wzmaps.index()
    done = set()
    while not r.stopped():
        try:
            check_dead(r)
        except Died:
            continue
        mid, name = _where_soon(r)
        if r.stopped():
            break
        if not mid:
            log("[get21] can't tell which map this is - stopping. Is the minimap open in the game? Folded up to its "
                "title bar it can't be read: press the + on it, then Start again")
            return False
        if r.revived:
            # (12-28: Henesys is on the last stage's own way, so it set off at 14% HP and crossed two
            # maps of monsters with 10%)
            r.revived = False
            heal_in_town(r)
            if r.stopped():
                break
        last = load_progress()
        if last and load_finished() < last <= len(STAGES):
            # everything the stage had to do is noted and we're where it leads - by dying or
            # running to town on the way there: done, not back to its first map
            was = STAGES[last - 1]
            if was.get("notes") and mid == was["to"] and was["notes"] <= _steps(last):
                log(f"[get21] stage {last} is done: on {name}, where it leads")
                save_progress(last, finished=True)
        last, fin, on = load_progress(), load_finished(), None
        if last and fin < last and no_way_back(mid, last):
            log(f"[get21] on {name}: no way back to stage {last} from here - taking it as done")
            save_progress(last, finished=True)
            fin = last
            if mid not in STAGES[last]["maps"]:
                on = STAGES[last]["maps"][0]
        use_job(load_job())                          # (picked while it runs: from the next stage on)
        lith, first = STAGES[JOB_STAGE - 1], STAGES[JOB_STAGE]
        if ((last == JOB_STAGE and fin >= last) or (last == JOB_STAGE + 1 and fin < last)) and mid not in first["maps"]:
            # between Lith Harbor and the job, but not in the job's town
            if _is_beginner(c) is False:             # it has one: on to the garden, from anywhere
                here = next((k for k, j in JOBS.items() if mid in (j["town"], j["room"])), None)
                if here:
                    use_job(here)                    # (by cab)
                else:
                    last, fin, on = JOB_STAGE + 1, JOB_STAGE + 1, MUSHROOM_GARDEN
            elif not first["maps"]:
                log(f"[get21] stage {JOB_STAGE} is done. Pick Warrior or Mage on the Get to 21 page, then press Start again")
                c.release_all()
                return False
            elif mid in lith["maps"]:
                last = fin = JOB_STAGE               # (Phil's taxi)
            else:
                on = first["maps"][0]
        n, st = stage_for(mid, last, fin)
        if st is None:
            if not on and last and 1 <= last <= len(STAGES) and STAGES[last - 1]["to"] == mid and fin >= last:
                # where the last stage took us: the stages written so far end here. (It took
                # this for "walked off the route" and went straight back to Snail Hunting
                # Ground III from A Split Road.)
                log(f"[get21] on {name} ({mid}) - stage {last} brought us here and no stage is "
                    "written for this map yet - done")
                c.release_all()
                return True
            if last and 1 <= last <= len(STAGES):
                # not on the way: revived in town after dying (or walked off) - go back to the
                # map of the stage we'd got to
                back = on or STAGES[last - 1]["maps"][0]
                hops = travel.plan(mid, back)
                if hops:
                    heal_in_town(r)
                    log(f"[get21] on {name} ({mid}) - " + ("on to " if on else
                        f"last stage reached was {last}: going back to ") + f"{idx[back]['name']} ({len(hops)} maps)")
                    try:
                        ok = travel.travel(back, c=c, log=log, stop_event=stop_event, fight=True,
                                           max_hops=len(hops) + 1)
                    except Died:
                        continue
                    except LowHP as ex:
                        if not recover(r, float(str(ex)), back):
                            return False
                        continue
                    except NotFocused as ex:
                        c.release_all()
                        log(f"[get21] {ex}")
                        if not travel._wait_focus(c, stop_event, log):
                            return False
                        continue
                    if not ok:
                        # (Southperry's minimap scrolls; once its position read went wrong and
                        # the walk "was blocked" for 10 min while really at the portal -
                        # starting the walk over reads it afresh)
                        tries_back = getattr(r, "tries_back", 0) + 1
                        r.tries_back = tries_back
                        if tries_back >= 3:
                            log(f"[get21] couldn't get to {idx[back]['name']} in 3 tries - stopping")
                            return False
                        log(f"[get21] didn't get to {idx[back]['name']} - trying again")
                    continue
            log(f"[get21] on {name} ({mid}) - no stage for this map yet, stopping here")
            return True
        if n in done:
            log(f"[get21] stage {n} ran but we're still on {name} - stopping")
            return False
        log(f"[get21] on {name} ({mid}): stage {n}/{len(STAGES)} - {st['name']}")
        save_progress(n)
        try:
            if st["do"] == "portal":
                ok = travel.travel(st["to"], c=c, log=log, stop_event=stop_event, fight=False,
                                   max_hops=len(travel.plan(mid, st["to"]) or []) + 1)
            else:
                ok = st["do"](r, mid)
        except Died:
            done.discard(n)                    # (the stage starts over once we're back)
            continue
        except LowHP as ex:
            if not recover(r, float(str(ex))):
                return False
            continue
        except NotFocused as ex:
            # the game lost focus (another window clicked): keys were released - wait for it
            # (bringing it back to the front after a few seconds), then read the map again
            # and carry on with whichever stage that is
            c.release_all()
            log(f"[get21] {ex}")
            if not travel._wait_focus(c, stop_event, log):
                log("[get21] MapleStory didn't come back to the front - stopping")
                return False
            continue
        if not ok:
            log(f"[get21] stage {n} didn't finish" +
                (f" ({idx[st['to']]['name']} not reached)" if st["to"] else "") + " - stopping")
            return False
        done.add(n)
        save_progress(n, finished=True)
        if st["to"] is None:
            log(f"[get21] stage {n}/{len(STAGES)} done - that's the last stage written so far")
            c.release_all()
            return True
        time.sleep(0.5)
    return False


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(errors="replace")
    args = sys.argv[1:]
    jump = next((a.split("=", 1)[1] for a in args if a.startswith("--jump=")), None)
    potion = next((a.split("=", 1)[1] for a in args if a.startswith("--potion=")), None)
    job = next((a.split("=", 1)[1].lower() for a in args if a.startswith("--job=")), None)
    if job:
        if job not in JOBS:
            sys.exit(f"--job= takes {' or '.join(JOBS)}")
        save_job(job)
    if "--where" in args:
        mid, name = where()
        n, st = stage_for(mid) if mid else (None, None)
        print(f"map {mid} {name}: " + (f"stage {n} - {st['name']}" if st else "no stage for this map yet"))
        sys.exit(0)
    stop = threading.Event()
    try:
        from capture import focus, Vision
        focus(Vision().hwnd)                 # keys only reach the game when it's in front
        time.sleep(0.5)
    except Exception:
        pass
    try:
        ok = run(log=lambda *a: print(*a, flush=True), stop_event=stop, jump=jump, potion=potion)
    except KeyboardInterrupt:
        stop.set()
        ok = False
    sys.exit(0 if ok else 1)
