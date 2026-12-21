"""Get to 21: take a brand-new character from the first map onward, one stage at a time.

    python bot/get21.py                 # work out where we are and carry on from there
    python bot/get21.py --jump=alt      # a different jump key than the profile's (default Space)
    python bot/get21.py --potion=delete # the key with HP potions (Eggs...) on it: drunk below 50% HP
    python bot/get21.py --where         # only say which map and stage this is, press nothing

Every stage belongs to one map (or a few). When it starts, the bot reads the map from the
screen (minimap title + the game's map data), picks the stage for that map and runs it; when a
stage ends on another map it reads again and picks the next one. So it can be stopped and
started anywhere along the way.

Keys on the character: jump Space, move with the arrows, NPC chat N.
NPC dialogs: N opens the chat with the nearest NPC, Enter = Next / OK / pick the first quest
in the list, Y = Accept. Which button is showing is told from small pictures of the buttons
(templates/ui/npc_*.png).

Stages so far:
  1. Mushroom Town - West Entrance (the first map): walk to the portal and go through.
  2. Mushroom Town (000000010): on to the next Mushroom Town map (000000020).
  3. Mushroom Town (000000020): east portal to East Entrance to Mushroom Town (000000030).
  4. East Entrance to Mushroom Town (000000030): quest "Todd's How-to-Hunt" (quest 1005) -
     take it from Todd, defeat 3 Tutorial Jr. Sentinels and pick up 3 Jr. Sentinel Shellpieces,
     hand them to Peter by the exit, then through the portal to Snail Hunting Ground I.
  5. Snail Hunting Ground I (000000040): quest "Sam's Suggestion" (1006) - take it from Sam,
     hitting snails on the way; on to Snail Hunting Ground II, hitting snails in the way (the
     quest wants 10 Snails, then NPC 11 on A Split Road).
  6. Snail Hunting Ground II (000000041): through to Snail Hunting Ground III.
  7. Snail Hunting Ground III (000000042): hunt until level 8 (no potions: rest on a floor no
     monster can walk onto). The level is read from the status bar (learned digit pictures,
     Level).

Dying: it clicks Revive in Town, heals up in town, and walks back to the map of the last stage
it reached (logs/get21_progress.json) - only hitting monsters within a step on the way, resting
partway if HP runs low.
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

import travel
import wzmaps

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
UNSEEN_STEP = 1.5        # s without seeing the character before taking a step to find it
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
    THR = 0.5

    def __init__(self, cls):
        self.t = []
        for p in sorted((SPRITES / cls).glob("*.png")):
            if p.stem.startswith("hit"):
                continue
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            for im in (img, img[:, ::-1]):            # facing either way
                m = (im[:, :, 3] > 128).astype(np.uint8) * 255
                self.t.append((np.ascontiguousarray(im[:, :, :3]), cv2.merge([m, m, m])))
        if not self.t:
            raise FileNotFoundError(f"no sprites for {cls} in {SPRITES} (python bot/wz_sprites.py)")

    def find(self, frame, top=40, bottom=650):
        f = frame[top:bottom]
        best = None
        for bgr, mask in self.t:
            r = cv2.matchTemplate(f, bgr, cv2.TM_CCOEFF_NORMED, mask=mask)
            r[~np.isfinite(r)] = 0
            best = r if best is None else np.maximum(best[:r.shape[0], :r.shape[1]], r[:best.shape[0], :best.shape[1]])
        h, w = self.t[0][0].shape[:2]
        hits = []
        for _ in range(8):
            _, mx, _, (x, y) = cv2.minMaxLoc(best)
            if mx < self.THR:
                break
            hits.append((x + w // 2, top + y + h, float(mx)))
            best[max(0, y - h):y + h, max(0, x - w):x + w] = -1
        return hits


QUEST_BOX = (1150, 128, 1378, 420)     # the Quest Helper, top right (window px; tall enough for 4-5 quests)
_ocr = None


def quest_helper(frame):
    """{"title": [...], "counts": [(have, need, what), ...]} read from the Quest Helper."""
    global _ocr
    if _ocr is None:
        from capture import make_ocr
        _ocr = make_ocr()
    x0, y0, x1, y1 = QUEST_BOX
    crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res, _ = _ocr(np.ascontiguousarray(crop[..., ::-1]))
    lines = [t for _, t, _ in sorted(res or [], key=lambda r: r[0][0][1])]
    counts = []
    for t in lines:
        # the OCR often reads the "/" of "0 / 3" as 1, l or |
        m = re.match(r"\s*(\d+)\s*[/|lI1]\s*(\d+)\s+(\D.*)", t)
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


# ---- HP ----------------------------------------------------------------------------------------
def hp_fraction(frame):
    """Fraction of the HP bar that is filled (0..1), or None. Like capture.hp_fraction (the
    main bot's, left as it is), but it also counts the pale pink (224,150,147) the bar flashes
    at low HP - the main reader sees "no bar" then, exactly when HP matters (11/66)."""
    from capture import HP_BAR
    x0, x1, y = HP_BAR
    if frame.shape[0] <= y or frame.shape[1] < x1:
        return None
    row = frame[y, x0:x1].astype(int)
    spread = row.max(1) - row.min(1)
    fill = ((row[:, 0] > 170) & (row[:, 1] < 90) & (row[:, 2] < 90)) | (spread > 40)
    grey = (abs(row[:, 0] - row[:, 1]) < 12) & (abs(row[:, 1] - row[:, 2]) < 12) & (row[:, 0] > 150)
    if (fill | grey).mean() < 0.9:
        return None
    return float(fill.mean())


# ---- the character's level --------------------------------------------------------------------
LV_AREA = (320, 760, 430, 805)    # window px (x0, y0, x1, y1) around the level's blue box
LV_DIR = UI / "level"             # learned pictures of each level number: <level>.png


def level_mask(frame):
    """The white strokes inside the level's blue box (a 0/1 array cut to the box), or None."""
    x0, y0, x1, y1 = LV_AREA
    reg = frame[y0:y1, x0:x1].astype(int)
    b, g, r = reg[..., 0], reg[..., 1], reg[..., 2]
    blue = (b > 200) & (r < 80) & (g > 80) & (g < 190)
    ys, xs = np.where(blue)
    if len(xs) < 20:
        return None
    box = reg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return (box.min(2) > 190).astype(np.uint8)


class Level:
    """Reads the level from the status bar. This client's level digits aren't the ones in
    UI.wz, so each number is learned from the screen: a picture never seen before means the
    level went up by one since the last one known (levels only go up). Pictures are kept in
    templates/ui/level/<n>.png; the first one ("2") was saved by hand."""

    def __init__(self, log=print):
        self.log = log
        self.known = {}
        LV_DIR.mkdir(parents=True, exist_ok=True)
        for f in LV_DIR.glob("*.png"):
            self.known[int(f.stem)] = (cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        self.last = None

    def _match(self, m):
        for lv, k in self.known.items():
            if k.shape == m.shape and np.count_nonzero(k != m) <= 2:
                return lv
        return None

    def read(self, frame):
        m = level_mask(frame)
        if m is None:
            return self.last
        lv = self._match(m)
        if lv is None and self.known:
            # a picture never seen: the number after the last one (levels only go up). Only
            # once it's the same on 3 reads in a row - a level-up effect or the mouse over the
            # box passes, a real new number stays. (This used to run only on a fresh start, so
            # a level-up mid-run was never learned and read as "unknown".)
            p = getattr(self, "_pending", None)
            if p is not None and p[0].shape == m.shape and np.count_nonzero(p[0] != m) <= 2:
                self._pending = (m, p[1] + 1)
            else:
                self._pending = (m, 1)
            if self._pending[1] < 3:
                return self.last
            self._pending = None
            base = self.last if self.last is not None else max(self.known)
            lv = base + 1
            if self.last is None:
                self.log(f"[get21] the level on the status bar is new to me - guessing it's {lv}")
            self.known[lv] = m
            cv2.imwrite(str(LV_DIR / f"{lv}.png"), m * 255)
            self.log(f"[get21] level {lv} (a new number on the status bar - learned it)")
        if lv is not None:
            if self.last is not None and lv > self.last:
                self.log(f"[get21] level up: {lv}")
            self.last = lv
        return lv


# ---- one run of the stages ------------------------------------------------------------------

# -- punching (get21's own; the main hunter's swing code is left alone) --
# Watching it: one swing, then it walked into the snail and took the touch damage. Two reasons:
#  * c.face() is an arrow tap - done before EVERY swing it walked the character a step in each
#    time. Now it only turns when it faces the wrong way.
#  * after a swing knocks the snail back it stepped in for up to 0.3 s aiming 8 px INSIDE reach;
#    with the slide after letting go and the snail crawling closer it ended up on top of it. Now
#    it steps in short of reach (STOP_AT), in short taps, and waits for the snail to come.
WALK_PX_S = 125       # screen px/s walking
SLIDE_PX = 8          # px it keeps sliding after the arrow is let go
STOP_AT = 36          # px: where a step in aims to stop (reach is hunt.ATTACK_RANGE, 45)
TOO_CLOSE = 18        # px: a snail this close is on top of us - back off a little first


class Puncher:
    """Remembers which way the character faces, so turning (an arrow tap = a step) happens only
    when needed."""

    def __init__(self, c):
        self.c = c
        self.facing = None
        self._step = None             # (time, gap, extra px) of the last step in

    def forget(self):
        """We walked somewhere: the facing is whatever the last move left."""
        self.stop_walk()
        self.facing = None
        self._step = None

    walking = None                    # the arrow held down by walk_in
    last_dx = None                    # fight(): the target's last offset from us, screen px

    def walk_in(self, dx):
        """Walk toward a monster dx px away (signed) with the arrow HELD, like a player - not
        tap, look, tap (it waddled up to snails). fight() lets go and swings once the
        predicted stop is in reach."""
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

    def step_in(self, dx):
        """Close a gap of dx screen px (signed) to about STOP_AT, short of the snail.
        A snail crawling away covers about what one short tap does: it trailed 46-56 px behind
        one for 10 s (16 steps), never in reach. So a step that gained < 6 px on the last one
        aims 15 px deeper next time (up to 30), and the tap is at least 0.07 s."""
        d = "right" if dx > 0 else "left"
        gap, now, extra = abs(dx), time.time(), 0.0
        st = self._step
        if st and now - st[0] < 0.8 and gap > st[1] - 6:
            extra = min(st[2] + 15.0, 30.0)
        self._step = (now, gap, extra)
        hold = (gap - STOP_AT - SLIDE_PX + extra) / WALK_PX_S / 1.2   # tap() adds up to +20%
        self.c.tap(d, hold=min(0.2, max(0.07 if extra else 0.03, hold)), after=0.1)
        self.facing = d

    def back_off(self, dx):
        d = "left" if dx > 0 else "right"
        self.c.tap(d, hold=0.08, after=0.05)
        self.facing = d

    def hit(self, dx, reach, wait=True):
        """One go at a monster dx px away (signed): step in, back off or swing.
        wait=False: press attack and return at once (the caller keeps watching and asks
        c.can_swing() for the next one). Returns True if it swung."""
        if abs(dx) > reach:
            self.step_in(dx)
            return False
        if abs(dx) < TOO_CLOSE and self.facing is not None:
            self.back_off(dx)
            return False
        d = "right" if dx > 0 else "left"
        if self.facing != d:
            self.c.face(d)
            self.facing = d
        if wait:
            self.c.attack(times=1)
        else:
            self.c.swing()
        return True


FIGHT_MAX = 12        # s on one monster at most
TRACK_PX = 70         # screen px: a detection this close to where the target was is the target
HOLD_SLACK = 20       # px beyond reach a monster may drift (hit knock-back) before we let go
                      # of the attack key and step in again
SWING_EVERY = 0.6     # s per swing while the key is held (only for counting)
NOT_CLOSING = 2.0     # s of stepping in without getting closer: it's out of reach, leave it
GONE_AFTER = 0.9      # s with neither the monster nor its HP bar in sight: dead (or gone).
                      # (0.5 ended fights on a knock-back blink: "1 swing, dead" with the
                      # snail still there)
EMPTY_FOR = 0.2       # s its HP bar must read empty to count as dead
# Where the run can count kills (run.kills(): the main bot reads the game's "EXP" messages),
# a death is believed only once one shows. Hunting octopuses, 33 of 69 fights ended "dead" or
# "bar empty" with the monster alive (a hit flash, a knock-back, another octopus's bar) and the
# bot walked off to the next one. Without the message: keep swinging, look for it a bit wider.
CONFIRM_S = 1.0       # s more to wait for the EXP message before believing it died anyway
GONE_EXP = 0.2        # s gone is enough once the EXP message has shown (it died - don't stand
                      # there GONE_AFTER s: 1.3 s still after every kill, the user saw "swing
                      # twice, pause")
REFIND_PX = 140       # screen px: lost from sight - a monster on our level this close is it
SWITCH_MARGIN = 15    # screen px a monster in the way must be nearer than ours to switch to it
SWITCH_HOLD = 0.5     # s a switched-to target is kept before switching again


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
    cls = s.get("profile") or "swordsman"
    skill = (((s.get("profiles") or {}).get(cls) or {}).get("skill") or "").strip().lower()
    rules = dict(s.get("mob_rules") or {})
    run.hp_pot = (hp_key, frac("hp_potion_at", 0.5)) if hp_key else None
    run.mp_pot = (mp_key, frac("mp_potion_at", 0.35)) if mp_key else None
    run.skill = (skill, rules) if skill else None
    run.mob_rules = rules
    run.use_profile = True
    sig = (run.hp_pot, run.mp_pot, skill, tuple(sorted(rules.items())))
    if sig != getattr(run, "_profile_sig", None):
        first = getattr(run, "_profile_sig", None) is None
        run._profile_sig = sig
        pots = ", ".join(f"{w} below {p[1]:.0%} ({p[0]})" for w, p in (("HP", run.hp_pot), ("MP", run.mp_pot)) if p) \
            or "no potions"
        sk = [k.replace("_", " ") for k, v in rules.items() if v == "skill"]
        skp = [k.replace("_", " ") for k, v in rules.items() if v == "skip"]
        run.log(f"[get21] settings {'from' if first else 'changed in'} profile '{s.get('_name')}': {pots}; "
                + (f"skill {skill} on everything except plain-attack ones"
                   + (f" (set to Skill: {', '.join(sk)})" if sk else "") if skill else "no skill")
                + (f"; skipping {', '.join(skp)}" if skp else ""))


def drink_pots(run, f, hp=None):
    """Potions set for this stage (run.hp_pot / run.mp_pot = (key, below this fraction)):
    drink when a bar is under its mark, at most once per DRINK_GAP s each. True if HP was
    drunk for."""
    if getattr(run, "use_profile", False):
        apply_profile(run)                     # (cheap: settings.json is re-read only on change)
    c = run.c
    now = time.time()
    hp_pot = getattr(run, "hp_pot", None)
    if hp_pot:
        hp = hp_fraction(f) if hp is None else hp
        if hp is not None and hp < hp_pot[1] and now - getattr(run, "_drank", 0) > DRINK_GAP:
            run.log(f"  [get21] HP {hp:.0%} - drinking ({hp_pot[0]})")
            c.tap(hp_pot[0])
            run._drank = now
            return True
    mp_pot = getattr(run, "mp_pot", None)
    if mp_pot:
        from capture import mp_fraction
        mp = mp_fraction(f)
        if mp is not None and mp < mp_pot[1] and now - getattr(run, "_drank_mp", 0) > DRINK_GAP:
            run.log(f"  [get21] MP {mp:.0%} - drinking ({mp_pot[0]})")
            c.tap(mp_pot[0])
            run._drank_mp = now
    return False


def use_rules(run, name, f):
    """Skill or plain attack on monster `name`, the main bot's way: run.skill = (key, {monster:
    "skill" | "attack"}) like settings "mob_rules" (others: plain attack). Sets the controller's
    skill key, MP and attack_mode, so c.hold_swing() picks - its _skill_ok() also checks there's
    MP and that the key really spends it. No run.skill: the old behaviour (attack key only)."""
    c = run.c
    if getattr(run, "use_profile", False):
        apply_profile(run)
    sk = getattr(run, "skill", None)
    if not sk:
        c.attack_mode = "attack"
        return
    from capture import mp_fraction
    from hunt import mob_key
    c.keys["skill"] = sk[0]
    mp = mp_fraction(f)
    if mp is not None:
        c.mp = mp
    # (with the app's settings: unlisted monsters get the skill, as in the main bot)
    default = getattr(run, "rule_default", None) or ("skill" if getattr(run, "use_profile", False) else "attack")
    c.attack_mode = None if sk[1].get(mob_key(name), default) == "skill" else "attack"


def fight(run, m, pu, reach, log=None, quit_low=True, on_look=None, walk_ok=None):
    """Stay on monster m until it dies. Watching it showed one swing then walking off with the
    snail on 1 hit: during the hit animation the detector sees nothing there, and the old loop
    took "nothing on our floor" as "go patrol". Now the swing doesn't block: until the next
    one is ready it keeps looking - for the monster (the detector) and for the HP bar the game
    draws over it once it's hit. Either one in sight = alive: hold ground and swing again.
    Both gone for GONE_AFTER s = dead. Returns (swings, "dead" / "bar empty" / "timeout").
    Also the main bot's fighting (hunt.Hunter.fight_target): on_look(frame, me, tx, near) after
    each look (its live view), walk_ok(dx, frame) False = don't walk that way (stay mode's floor
    end, a wall); run.dead_hook(frame) replaces get21's revive. pu.last_dx = the target's last
    offset from us (screen px) when it returns."""
    from hunt import SAME_LEVEL, looks_like_loot, mob_height
    from detect import monster_bars
    c = run.c
    tx = m.x
    top = max(110, mob_height(m.name) + 45)           # the bar floats over its head
    last_seen = time.time()
    end = time.time() + FIGHT_MAX
    swings = 0
    why = "timeout"
    held = None                                   # the attack key while it's held down
    swing_t = 0.0
    closing = None                                # (time, gap) when stepping in last got closer
    empty_since = None                            # since when its HP bar has read empty
    # walking in with the arrow held: let go (and swing) where it will be in reach by the
    # time the press lands - the walk covers WALK_PX_S x (one look + the key) and the learned
    # slide, less what the monster crawls away meanwhile (the movement's braking, for fights)
    loop_dt = 0.08                                # s per look (learned below)
    t_prev, tx_prev, mob_v = None, None, 0.0      # the monster's own speed, px/s (signed)
    slide_px = (getattr(c, "slide_s", None) or SLIDE_PX / WALK_PX_S) * WALK_PX_S
    kills = getattr(run, "kills", None)            # () -> kill count, or None
    k0 = kills() if kills else None
    if k0 is None:
        kills = None                              # (can't count them now: by sight alone)
    doubt_until = None                            # seemed dead, no EXP yet: believe it after this
    doubted = 0
    reach_t = 0.0                                 # when it was last in reach (being hit)
    switch_t = 0.0                                # when we last switched target
    target_ok = getattr(run, "target_ok", None)    # (x, my x) -> False: not one to go after
    switches = 0
    t_start, t_first = time.time(), None          # (timing for the log)

    def died():
        return kills is None or kills() != k0

    while time.time() < end and not run.stopped():
        f = c.vision.frame()
        me = run.player(f)
        if me is None:
            time.sleep(0.03)
            continue
        now = time.time()
        hp = hp_fraction(f)
        if hp is None or hp < 0.05:
            if held:
                c.up(held)
                held = None
            hook = getattr(run, "dead_hook", None)
            hook(f) if hook else check_dead(run, f)
        drink_pots(run, f, hp)
        # (with potions: stay in the fight down to POT_QUIT - the old marks were for resting)
        quit_at = POT_QUIT if getattr(run, "hp_pot", None) else \
            (STRONG_QUIT if m.name in STRONG_MOBS else REST_FLEE_BELOW)
        if quit_low and hp is not None and hp < quit_at:
            why = "HP low"
            break
        mobs = [x for x in run.det.monsters(f) if not looks_like_loot(x)
                and abs(x.y - (me[1] - 12)) < SAME_LEVEL]
        near = [x for x in mobs if abs(x.x - tx) <= TRACK_PX]
        if near:
            tx = min(near, key=lambda x: abs(x.x - tx)).x
            last_seen = now
        bars = monster_bars(f, (tx - 70, me[1] - top, tx + 70, me[1] + 10))
        if bars:
            b = min(bars, key=lambda b: abs((b[0] + b[1]) / 2 - tx))
            if b[3] <= 0.0:
                # (a knock-back or the hit flash reads as an empty bar for a frame: 1-swing
                # "bar empty" fights left snails alive. Empty for EMPTY_FOR s = dead)
                empty_since = empty_since or now
                if now - empty_since >= EMPTY_FOR:
                    if died():
                        why = "bar empty"
                        break
                    if doubt_until is None:
                        doubt_until, doubted = now + CONFIRM_S, doubted + 1
                    elif now >= doubt_until:
                        why = "bar empty"
                        break
            else:
                empty_since = None
            last_seen = now
            if not near:
                tx = (b[0] + b[1]) / 2
        gone = now - last_seen
        if gone > GONE_EXP and kills is not None and not near and not bars and died():
            why = "dead"                             # gone and the EXP message is in
            break
        if gone > GONE_AFTER:
            if died():
                why = "dead"
                break
            wide = [x for x in mobs if abs(x.x - tx) <= REFIND_PX]
            if wide:                                 # (knocked further than TRACK_PX, or the
                tx = min(wide, key=lambda x: abs(x.x - tx)).x     # detector lost it a while)
                last_seen, near = now, [x for x in wide if x.x == tx]
                doubted += doubt_until is None
                doubt_until = doubt_until or now + CONFIRM_S
            elif doubt_until is None:
                doubt_until, doubted = now + CONFIRM_S, doubted + 1
            elif now >= doubt_until:
                why = "dead"
                break
        elif bars or near:
            if doubt_until is not None and empty_since is None:
                doubt_until = None                   # it's back in sight, bar not empty: fight on
        if t_prev is not None:
            dt = now - t_prev
            if 0.0 < dt < 0.5:
                loop_dt += 0.2 * (dt - loop_dt)
                if near:
                    mob_v += 0.3 * ((tx - tx_prev) / dt - mob_v)
        t_prev, tx_prev = now, tx
        dx = tx - me[0]
        pu.last_dx = dx
        if on_look is not None:
            on_look(f, me, tx, near)
        d = "right" if dx > 0 else "left"
        if pu.walking:
            # where we'll be when the next press lands: closing at our speed less its crawl
            away = mob_v if dx > 0 else -mob_v           # + = it moves away from us
            lead = max(0.0, WALK_PX_S - away) * (loop_dt + 0.04) + slide_px
            in_reach = abs(dx) - lead <= reach - 4
        else:
            in_reach = abs(dx) <= reach + (HOLD_SLACK if held else 0)
        if not in_reach:
            # out of reach (still walking in, knocked back far, or it crawled off): walk in
            if held:
                c.up(held)
                held = None
            # ours is out of reach (walking in, or knocked back): go for a nearer monster on
            # our level instead (the user's call, 12-21: walking past monsters to a far one
            # soaks up their hits). Only one in reach (it's hitting us) or one in front of us,
            # between us and ours - never turn round for one not in reach yet: "always the
            # nearest" flipped between monsters on either side, 35 switches in 3 min and 17 of
            # 25 fights ended "out of reach". And a new target is kept SWITCH_HOLD s at least.
            if now - switch_t >= SWITCH_HOLD:
                d_t = abs(dx)
                for o in sorted((o for o in mobs if abs(o.x - tx) > TRACK_PX),
                                key=lambda o: abs(o.x - me[0])):
                    d_o = abs(o.x - me[0])
                    sw = ("in reach" if d_o <= reach + 10 else
                          "in the way" if (o.x - me[0]) * dx > 0 and d_o + SWITCH_MARGIN < d_t
                          and (target_ok is None or target_ok(o.x, me[0]))   # (not another
                          else None)                                         # chosen floor)
                    if sw:
                        if log:
                            log(f"  [get21] switching to a {o.name.replace('_', ' ')} {sw} "
                                f"({d_o:.0f} px, was after one {d_t:.0f} px away)")
                        m, tx, dx = o, o.x, o.x - me[0]
                        last_seen, closing, empty_since, doubt_until = now, None, None, None
                        k0 = kills() if kills else None
                        switches += 1
                        switch_t = now
                        break
            if closing is None or abs(dx) < closing[1] - 6:
                closing = (now, abs(dx))
            elif now - closing[0] > NOT_CLOSING:
                why = "out of reach"                 # walking in got no closer: another floor
                break
            if walk_ok is not None and not walk_ok(dx, f):
                why = "out of reach"                 # not walking that way (floor end, wall)
                break
            pu.walk_in(dx)
            time.sleep(0.01)
            continue
        reach_t = now
        pu.stop_walk()                               # (the swing stops the walk on the spot)
        if held and pu.facing != d:
            c.up(held)                               # it got behind us: turn round
            held = None
        if not held:
            if pu.facing != d:
                c.face(d)
                pu.facing = d
            # hold the attack key like a player standing next to it: the game swings again
            # by itself as each swing ends - no tap, look, step, tap stutter
            use_rules(run, m.name, f)
            held = c.hold_swing()
            if t_first is None:
                t_first = now
            pu._step = None                         # (in reach: the next chase starts fresh)
            swings += 1
            swing_t = now
        elif now - swing_t > SWING_EVERY:
            swings += 1                              # (counting the repeats)
            swing_t = now
        time.sleep(0.03)
    if held:
        c.up(held)
    pu.stop_walk()
    c.release_all()
    if log:
        note = ""
        if kills is not None and why in ("dead", "bar empty"):
            note = " (EXP message seen)" if died() else " (no EXP message - gave up waiting)"
        if doubted:
            note += f" - looked dead {doubted}x before"
        if switches:
            note += f" - switched target {switches}x"
        tm = f" [{time.time() - t_start:.1f}s" + \
            (f", first swing at {t_first - t_start:.1f}s" if t_first else "") + \
            (f", {run.gap_before:.1f}s after the last fight]"
             if getattr(run, "gap_before", None) is not None else "]")
        log(f"  [get21] {m.name.replace('_', ' ')}: {swings} swing(s), {why}{note}{tm}")
    return swings, why


class Get21Fighter(travel.Fighter):
    """travel.Fighter (clears monsters in the way while travelling) punching like the hunt does.
    light=True (set while walking between maps): only monsters within a step get hit, the rest
    are walked past - clearing everything within 160 px it fought 60 monsters crossing A Split
    Road and died there; a touch while walking costs far less than trading hits."""
    light = False
    LIGHT_REACH = 70      # screen px: while travelling, only monsters this close are fought

    def ahead(self, c, direction):
        if not self.light:
            return super().ahead(c, direction)
        keep, self.REACH = self.REACH, self.LIGHT_REACH
        try:
            return super().ahead(c, direction)
        finally:
            self.REACH = keep

    def clear(self, c):
        if self.d is None:
            return 0
        if time.time() - self.clean_at < 0.6:
            return 0
        from hunt import SAME_LEVEL, looks_like_loot
        f0 = c.vision.frame()
        hp = hp_fraction(f0)
        if hp is None or hp < 0.05:
            check_dead(self._run, f0)
        if getattr(self._run, "hp_pot", None):
            # potions set for this stage: drink on the way instead of stopping to rest
            drink_pots(self._run, f0, hp)
            if hp is not None and hp < POT_QUIT:
                return 0                              # (too low to trade hits: walk on)
        elif hp is not None and hp < TRAVEL_REST_AT and not getattr(self._run, "resting", False):
            c.release_all()
            raise LowHP(hp)
        pu = Puncher(c)
        end = time.time() + self.BUDGET
        swings = 0
        # On the way to rest with low HP it used to step after a snail, then fight() saw "HP
        # low" and quit without a swing, then it stepped after it again - following a snail
        # round without hitting it (31 times in a row). Then it fought one within a swing to
        # the end - and a red snail killed it at 32% on A Split Road. Low: don't fight at all,
        # walk on past (a touch costs less than trading hits); rest() deals with what follows.
        # And a chase that gets no closer in 1 s is given up.
        # (and on the way to the rest spot: nothing at all. With HP right at 35% the travel
        # fighter read 36% and went for a shroom, the fight read 34% and quit - over and over,
        # taking hits, until it died on A Split Road. A gap between the two lines now)
        low = hp is not None and hp < (POT_QUIT if getattr(self._run, "hp_pot", None) else rest_at())
        if low or getattr(self._run, "resting", False):
            return 0
        closing = None
        try:
            while time.time() < end:
                frame = c.vision.frame()
                if not self._char:
                    self.d.use_character(frame, log=lambda *a: None)
                    self._char = True
                p = self.d.player(frame)
                if p is None:
                    return swings
                reach = self.LIGHT_REACH if self.light else self.REACH
                near = [m for m in self.d.monsters(frame) if not looks_like_loot(m)
                        and abs(m.x - p[0]) <= reach and abs(m.y - (p[1] - 12)) < SAME_LEVEL]
                if not near:
                    return swings
                m = min(near, key=lambda m: abs(m.x - p[0]))
                if swings == 0:
                    self.log(f"  clearing a {m.name.replace('_', ' ')} out of the way")
                gap = abs(m.x - p[0])
                if gap > self.attack_range and low:
                    return swings
                closing = None
                swings += fight(self._run, m, pu, self.attack_range, log=self.log,
                                quit_low=not low)[0]
        finally:
            c.release_all()
        return swings


# -- dying --
PROGRESS_FILE = ROOT / "logs" / "get21_progress.json"   # the last stage reached (to go back to
                                                       # after reviving in town)


class Died(Exception):
    """The character died and was revived in town: start over from reading the map."""


class LowHP(Exception):
    """HP fell low while travelling: rest on this map, then carry on."""


TRAVEL_REST_AT = 0.45   # travelling with less HP than this: stop and rest first (it died on A
                        # Split Road clearing its 205th monster in a row, never resting)


# Kept per character (by the name on the status bar): one file for all of them made a new
# character (12-21) start at the old one's stage 15 of 15 on the very first map.
_char = {"name": None, "set": False}


def known_name(name):
    """A status-bar read matched to a character already seen (templates/nametag_<name>.png):
    the read drops a letter now and then - "SnailFan" came out "SnalFan", and with no name tag
    for that the position tracker fell back to the minimap dot and walked back and forth past
    every portal. No close match: the read as it is."""
    import difflib
    if not name:
        return name
    known = [q.stem[len("nametag_"):] for q in (ROOT / "templates").glob("nametag_*.png")]
    if name in known:
        return name
    best = max(known, key=lambda k: difflib.SequenceMatcher(None, k.lower(), name.lower()).ratio(),
               default=None)
    if best and difflib.SequenceMatcher(None, best.lower(), name.lower()).ratio() >= 0.8:
        return best
    return name


def set_character(name):
    """The character the stages are for (None: unknown - no saved stage is used)."""
    name = known_name(name)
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
    raise Died()

# -- ability points: all into STR --
STAT_KEY = "s"           # opens / closes the Character Stat window
STR_PLUS = (122, 0)      # the STR row's +1 button, from the middle of its "STR" label
STR_VALUE = (28, -7, 110, 8)   # the STR number's box, from the same place (x0, y0, x1, y1)
AP_VALUE = (56, 76, 86, 92)    # the ABILITY POINT number's box, from the same place


def add_str(run, max_clicks=60):
    """Open the stat window (S), click STR's +1 until the number stops going up (no points
    left), close it. The double-arrow button next to it is left alone (it may ask how many).
    Returns how many points went in."""
    c, log = run.c, run.log
    c.release_all()
    f = c.vision.frame()
    opened = ui_find(f, "stat_title", 0.8) is None
    if opened:
        c.tap(STAT_KEY)
        time.sleep(0.5)
        f = c.vision.frame()
    lab = ui_find(f, "stat_str", 0.8)
    if lab is None:
        log("[get21] can't find STR in the stat window - no points added")
        if opened and ui_find(f, "stat_title", 0.8) is not None:
            c.tap(STAT_KEY)
        return 0
    sys.path.insert(0, str(ROOT / "tools"))
    from mouse import Mouse
    mouse = Mouse(vision=c.vision, focus_window=False)
    bx, by = lab[0] + STR_PLUS[0], lab[1] + STR_PLUS[1]
    x0, y0, x1, y1 = (lab[0] + STR_VALUE[0], lab[1] + STR_VALUE[1],
                      lab[0] + STR_VALUE[2], lab[1] + STR_VALUE[3])

    a0, b0, a1, b1 = (lab[0] + AP_VALUE[0], lab[1] + AP_VALUE[1],
                      lab[0] + AP_VALUE[2], lab[1] + AP_VALUE[3])

    def boxes(frame):
        return (frame[y0:y1, x0:x1].astype(np.int16), frame[b0:b1, a0:a1].astype(np.int16))

    # (clicks 0.25 s apart: some were taken as double-clicks and did nothing - 3 of 15 went
    # in and it stopped. Now slower, and it stops only when 3 clicks in a row change
    # neither STR nor the points left)
    added, same = 0, 0
    before = boxes(f)
    for _ in range(max_clicks):
        mouse.click(bx, by, jitter=1)
        time.sleep(0.45)
        now = boxes(c.vision.frame())
        if any(np.abs(n - b).max() > 40 for n, b in zip(now, before)):
            added, same, before = added + 1, 0, now
        else:
            same += 1
            if same >= 3:
                break
    mouse.move_to(bx + 200, by - 250)                # (the cursor off the window)
    if ui_find(c.vision.frame(), "stat_title", 0.8) is not None:
        c.tap(STAT_KEY)
        time.sleep(0.3)
    log(f"[get21] put {added} ability point(s) into STR")
    return added


class Run:
    """What the stages share: the controller, the log, Stop, and (made when first needed) the
    player detector."""

    def __init__(self, c, log, stop_event):
        self.c, self.log, self.stop = c, log, stop_event
        self._det = None
        self.shots = 0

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
            self._det.use_character(self.c.vision.frame(), log=lambda *a: None)
            orig = self._det.monsters

            def monsters(frame, *a, **k):
                # monsters set to Skip in the app's Monsters tab aren't seen (stages that use
                # the profile's settings only: run.mob_rules is set by apply_profile)
                out = orig(frame, *a, **k)
                rules = getattr(self, "mob_rules", None) if getattr(self, "use_profile", False) else None
                if not rules:
                    return out
                from hunt import mob_key
                return [m for m in out if rules.get(mob_key(m.name)) != "skip"]
            self._det.monsters = monsters
        return self._det

    @property
    def fighter(self):
        """travel.py's Fighter (clears monsters in the way), with a Beginner's reach - the
        profile's attack range is for the main character's weapon. Shared with travel()."""
        if getattr(self, "_fighter", None) is None:
            from hunt import ATTACK_RANGE
            f = Get21Fighter(self.log)
            f._run = self
            f.attack_range = ATTACK_RANGE
            self._fighter = travel._fighter = f
        return self._fighter

    def player(self, frame=None):
        """The character on screen (x, y) or None."""
        p = self.det.player(frame if frame is not None else self.c.vision.frame())
        return (p[0], p[1]) if p else None

    # -- moving around a map --
    def nav(self):
        _install_explorer()
        from explore import Explorer
        from nav import Navigator
        n = Navigator(self.c)
        e = Explorer(self.c, n, climb_source=lambda f: [], verbose=True)
        e.log = self.log
        return n, e

    def goto(self, n, e, wx, wy, tol=1.5, timeout=180, why="", fight=False):
        """Walk (and climb/jump, with the explorer's planner) to world point (wx, wy): the floor
        under it, then along to x. fight: hit monsters in the way (stopping for one seen ahead
        while walking). True when there."""
        fighter = self.fighter if fight else None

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
        while time.time() < end and not self.stopped():
            e.observe()
            p, cur = e.here()
            if cur is not None and cur.id == target.id:
                if p is not None and abs(p[0] - px) <= tol:
                    self.c.release_all()
                    return True
                if fighter is not None:
                    fighter.clear(self.c)
                self.log(f"    on {cur.id} (the floor {why or 'it'} is on): walking from x={p[0]:.1f} to {px:.1f}")
                self.c.move_to(px, tol=tol * 0.7, timeout=6 + abs(px - p[0]) * 0.3,
                               on_tick=walk_tick if fighter is not None else None)
                continue
            if cur is None:
                if not n.get_off_climbable():
                    e.settle(timeout=1.0)
                continue
            e.target = target
            if fighter is not None:
                e.walk_tick = walk_tick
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
                # accident. Stages that want it say YES themselves (shanks_sail, phil_taxi)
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
        """Walk to NPC `name` on map `mid` (game data spot) and talk to it (fight: hitting
        monsters in the way)."""
        p = npc(mid, name)
        if p is None:
            self.log(f"  [get21] no NPC called {name} on this map in the game data")
            return "none"
        n, e = self.nav()
        sx, sy = NPC_STAND.get((f"{int(mid):09d}", name.lower()), (p["x"], p["y"]))
        self.log(f"[get21] walking to {name} (x={sx}, y={sy})")
        if not self.goto(n, e, sx, sy, tol=2.0, why=name, fight=fight):
            self.log(f"[get21] couldn't reach {name}")
            return "none"
        time.sleep(0.3)
        r = self.talk(accept=accept)
        self.log(f"[get21] talked to {name}: {r}")
        return r


# ---- stage 4: Todd's How-to-Hunt -------------------------------------------------------------
SENTINEL = "tutorial_jr_sentinel"
REACH = 42          # screen px between centres for a Beginner's punch
LEVEL_TOL = 45      # screen px: a monster's sprite bottom this close to the player's y = same floor


def todd_counts(run):
    """(kills, shellpieces) from the Quest Helper, or None when the quest isn't listed."""
    q = quest_helper(run.c.vision.frame())
    if not any("how-to-hunt" in t.lower().replace(" ", "") for t in q["lines"]):
        return None
    kills = next((h for h, _, w in q["counts"] if "tutorial" in w.lower()), 0)
    shells = next((h for h, _, w in q["counts"] if "shell" in w.lower()), 0)
    return kills, shells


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
    last_check = 0.0
    swings = 0
    pu = Puncher(c)
    while time.time() < end and not run.stopped():
        if time.time() - last_check > 4.0:
            pu.stop_walk()
            got = todd_counts(run)
            last_check = time.time()
            if got:
                log(f"  [get21] quest: {got[0]}/{want} Jr. Sentinels, {got[1]}/{want} Shellpieces")
                if got[0] >= want and got[1] >= want:
                    return True
        f = c.vision.frame()
        me = run.player(f)
        if me is None:
            time.sleep(0.2)
            continue
        hits = finder.find(f)
        same = [h for h in hits if abs(h[1] - me[1]) <= LEVEL_TOL]
        if same:
            # A Jr. Sentinel stands still and dies in 2 punches: walk up (arrow held), punch
            # twice, walk onto its spot and pick up the Shellpiece. (It used to tap its way in,
            # tap an arrow before every punch - a step each - punch once, lose sight of it in
            # the hit animation and wander off, and only loot once the floor was empty.)
            h = min(same, key=lambda h: abs(h[0] - me[0]))
            dx = h[0] - me[0]
            d = "right" if dx > 0 else "left"
            if abs(dx) > REACH - (SLIDE_PX + 6 if pu.walking else 0):
                pu.walk_in(dx)
                time.sleep(0.02)
                continue
            pu.stop_walk()
            if pu.facing != d:
                c.face(d)
                pu.facing = d
            c.attack(times=2, gap=0.55)
            swings += 2
            time.sleep(0.35)                     # (it falls over, the drop lands)
            hx = h[0]
            t_loot = time.time() + 2.5
            while time.time() < t_loot and not run.stopped():
                f = c.vision.frame()
                me = run.player(f)
                if me is None:
                    time.sleep(0.05)
                    continue
                if any(abs(x[0] - hx) < 25 and abs(x[1] - me[1]) <= LEVEL_TOL for x in finder.find(f)):
                    break                        # still standing: punch it again (loop above)
                gap = hx - me[0]
                if abs(gap) > 10:
                    pu.walk_in(gap)
                    time.sleep(0.02)
                    continue
                pu.stop_walk()
                for _ in range(3):
                    c.pickup()
                    time.sleep(0.12)
                break
            pu.stop_walk()
            continue
        # nothing on our floor: walk over the floor's drops, then go where they spawn
        pu.stop_walk()
        c.tap(c.keys["pickup"])
        if hits:
            h = min(hits, key=lambda h: abs(h[0] - me[0]) + abs(h[1] - me[1]))
            pm = n.pos()
            if pm:
                wx = tf.world_x(pm[0] + (h[0] - me[0]) / tf.k)
                wy = None
                # the floor under the monster: world y from the minimap dot's y
                wy_here = (pm[1] - tf.oy) * tf.k - tf.cy
                wy = wy_here + (h[1] - me[1])
                log(f"  [get21] a Jr. Sentinel on another floor (screen {h[0]},{h[1]}) - going there")
                run.goto(n, e, wx, wy, tol=3.0, timeout=40)
                pu.forget()                  # (facing: whatever the walk left)
                continue
        s = spawns[next_spawn % len(spawns)]
        next_spawn += 1
        log(f"  [get21] none in sight - to the spawn at x={s['x']}, y={s['y']}")
        run.goto(n, e, s["x"], s["y"], tol=3.0, timeout=60)
        pu.forget()
    pu.stop_walk()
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
LOW_HP = 0.3        # (kept for reference: the hunt now rests instead of stopping)
REST_HERE_BELOW = 0.2    # with less HP than this and nothing near, rest where we stand
REST_FLEE_BELOW = 0.35   # resting with less HP than this: back away from a monster, don't fight
REST_AT = 0.45      # no potion key: below this much HP, go and rest on a floor nothing spawns on
# monsters that hit a low Beginner hard: one Orange Mushroom fight took a level-8 character
# from ~90% to 16% and it died resting. Maps with them: rest sooner, quit their fights sooner
STRONG_MOBS = {"orange_mushroom"}
STRONG_REST_AT = 0.65
STRONG_QUIT = 0.45


def rest_at():
    """REST_AT, or STRONG_REST_AT on a map where a STRONG_MOBS monster lives."""
    import detect
    return STRONG_REST_AT if (detect.ALLOWED or set()) & STRONG_MOBS else REST_AT
REST_TO = 0.9       # ... until HP is back to this
REST_MAX = 240      # s: give up resting after this (HP doesn't regenerate on some maps?)
DRINK_AT = 0.5      # with a potion key (--potion=KEY): drink below this much HP
DRINK_GAP = 1.5     # s between drinks (the bar takes a moment to fill)
POT_QUIT = 0.2      # with HP potions set: leave a fight only below this (drinking meanwhile)


def home_floor(n, e, here=None):
    """(set of platform ids, x0, x1): the place to hunt - the walkable floor we're on (platform
    id `here`) if monsters spawn on it, else the one with the most spawns (game data)."""
    import mapgraph
    g, tf = e.graph, n.wz_tf
    per = {}
    for s in n.wz["spawns"]:
        q = g.at(tf.x(s["x"]), tf.y(s["y"]) - mapgraph.DOT_ABOVE_SURFACE)
        if q is not None:
            per[q.id] = per.get(q.id, 0) + 1
    best, seen = None, set()
    for pid in sorted(per, key=per.get, reverse=True):
        if pid in seen:
            continue
        grp = g.floor_group(g.by_id[pid], spawn_on=per)
        seen |= grp
        score = sum(per.get(i, 0) for i in grp)
        if here in grp and score >= 3:
            best = (1e9, grp)                     # standing on a busy floor: hunt this one
        if best is None or score > best[0]:
            best = (score, grp)
    if best is None:
        return None
    grp = set(best[1])
    # floors side by side with spawns, joined by a small drop / jump, count as one place to
    # hunt (Snail Hunting Ground II's bottom is two floors, 7 spawns each, the right one 45 px
    # lower)
    grown = True
    while grown:
        grown = False
        for q in g.platforms:
            if q.id in grp:
                continue
            for i in list(grp):
                r = g.by_id[i]
                if abs(q.x0 - r.x1) <= 0.6 and abs(q.level_at(q.x0) - r.level_at(r.x1)) <= STEP or \
                        abs(r.x0 - q.x1) <= 0.6 and abs(r.level_at(r.x0) - q.level_at(q.x1)) <= STEP:
                    if per.get(q.id):
                        grp.add(q.id)
                        grown = True
                        break
    return grp, min(g.by_id[i].x0 for i in grp), max(g.by_id[i].x1 for i in grp)


CHASE_BAN = 120     # s a floor is left out of the rotation after a trip there failed
STEP = 3.5          # minimap px: the biggest step between side-by-side floors hunted as one.
                    # (12 joined Snail Hunting Ground II's bottom halves - an 11.3 px drop one
                    # way - but the planner never found the jump back up: it looped climbing
                    # round. Each half is hunted on its own now.)


def hunt_mobs(run, until, timeout=3600, check_every=5.0, mobs_only=None, on_round=None):
    """Hunt with the monster detector until until() is True (looked at every check_every s).
    Monsters on our floor: punch them from the edge of reach. None: on through the spawn
    floors in rounds, each swept end to end once a round (nearest unvisited next). Low HP:
    rest (rest()).
    mobs_only: only the floors where these monsters spawn (game-data names, e.g. {"Orange
    Mushroom"}) are visited - anything met on the way is still fought. on_round(): called
    each time every floor has been visited (e.g. change channel for fresh spawns).
    Returns True when until() said so; False on timeout or Stop."""
    from hunt import SAME_LEVEL, ATTACK_RANGE, looks_like_loot
    c, log = run.c, run.log
    n, e = run.nav()
    tf = n.wz_tf
    e.observe()
    _, here = e.here()
    home = home_floor(n, e, here.id if here is not None else None)
    if home is None:
        log("[get21] no monster spawns on this map in the game data - nothing to hunt")
        return False
    ids, hx0, hx1 = home
    log(f"[get21] hunting on floor(s) {sorted(ids)} (x {hx0:.0f}-{hx1:.0f})")
    lo, hi = hx0 + 4.0, hx1 - 4.0                 # patrol turning points (minimap px)
    heading = "right"
    banned = {}                                   # floor id -> time a chase there is allowed again
    import mapgraph
    spawn_floors = set()
    for sp in n.wz["spawns"]:
        if mobs_only and sp.get("name") not in mobs_only:
            continue
        q = e.graph.at(tf.x(sp["x"]), tf.y(sp["y"]) - mapgraph.DOT_ABOVE_SURFACE)
        if q is not None:
            spawn_floors.add(q.id)
    if mobs_only:
        log(f"[get21] only the floors {sorted(mobs_only)} spawn on: {sorted(spawn_floors)}")
        if not spawn_floors:
            return False
    fighter = run.fighter
    pu = Puncher(c)
    visited = set()                               # spawn floors swept this round
    sweep_tries = {}                              # floor id -> sweeps started since it was last swept
    unseen = None                                 # since when the character is out of sight
    end = time.time() + timeout
    last_check = 0.0
    swings = 0
    seen_doing = {}
    said_at = [time.time()]

    def trace(what):
        # what the loop spends its time on, every 10 s (it once stood still for minutes
        # with snails both sides and nothing in the log said why)
        seen_doing[what] = seen_doing.get(what, 0) + 1
        if time.time() - said_at[0] > 10:
            log("  [get21] last 10 s: " + ", ".join(f"{k} x{v}" for k, v in
                                                  sorted(seen_doing.items(), key=lambda kv: -kv[1])[:4]))
            seen_doing.clear()
            said_at[0] = time.time()

    while time.time() < end and not run.stopped():
        if time.time() - last_check > check_every:
            last_check = time.time()
            if until():
                c.release_all()
                return True
            if time.time() - getattr(run, "_said", 0) > 60:
                run._said = time.time()
                q = [f"{h}/{w} {t}" for h, w, t in quest_helper(c.vision.frame())["counts"]]
                hp_now = hp_fraction(c.vision.frame())
                log(f"  [get21] hunting: {swings} swings so far, HP "
                    f"{'?' if hp_now is None else f'{hp_now:.0%}'}" + (f", quest {', '.join(q)}" if q else ""))
        f = c.vision.frame()
        hp = hp_fraction(f)
        if hp is None or hp < 0.05:
            check_dead(run, f)
        pot = c.keys.get("potion") or (getattr(run, "hp_pot", None) or ("",))[0]
        if getattr(run, "hp_pot", None) or getattr(run, "mp_pot", None):
            drink_pots(run, f, hp)
        elif hp is not None and pot and hp < DRINK_AT and time.time() - getattr(run, "_drank", 0) > DRINK_GAP:
            log(f"  [get21] HP {hp:.0%} - drinking ({pot})")
            c.tap(pot)
            run._drank = time.time()
        elif hp is not None and not pot and hp < rest_at():
            c.release_all()
            rest(run, n, e, hp)
            continue
        e.observe()
        pm, cur = e.here()
        if cur is None:
            trace("off any floor")
            if not n.get_off_climbable():
                e.settle(timeout=1.0)
            continue
        me = run.player(f)
        if me is None:
            trace("can't see the character")
            # it's found by its name tag; on Snail Hunting Ground II's little bridge the railing
            # hides the tag and it stood there unseen for minutes. Step along the floor (away
            # from the nearer end) to get it back in view; re-learn the tag if it keeps happening.
            unseen = unseen or time.time()
            if time.time() - unseen > UNSEEN_STEP:
                d = "left" if pm[0] - cur.x0 > cur.x1 - pm[0] else "right"
                c.tap(d, hold=0.4, after=0.1)
                pu.forget()
                if time.time() - unseen > UNSEEN_RELEARN:
                    run.det.use_character(c.vision.frame(), log=lambda *a: None)
                    unseen = time.time()
            else:
                time.sleep(0.15)
            continue
        unseen = None
        seen = [m for m in run.det.monsters(f) if not looks_like_loot(m)]
        mobs = [m for m in seen if abs(m.y - (me[1] - 12)) < SAME_LEVEL
                and cur.x0 - 2 <= pm[0] + (m.x - me[0]) / tf.k <= cur.x1 + 2]
        if seen and not mobs:
            x = min(seen, key=lambda x: abs(x.x - me[0]))
            trace(f"a {x.name} in sight but not on our floor (dx {x.x - me[0]:+.0f}, "
                  f"dy {x.y - (me[1] - 12):+.0f}, floor x {pm[0] + (x.x - me[0]) / tf.k:.0f} "
                  f"vs {cur.x0:.0f}-{cur.x1:.0f})")
        if mobs:
            m = min(mobs, key=lambda m: abs(m.x - me[0]))
            dx = m.x - me[0]
            trace(f"fighting (a {m.name} {dx:+.0f} px away)")
            n_sw, _ = fight(run, m, pu, ATTACK_RANGE, log)
            swings += n_sw
            # (no loot here: a fight that ended on a knock-back blink left the snail alive,
            # and the loot key in between cost a swing. Loot waits until nothing's on our floor)
            continue
        c.tap(c.keys["pickup"])                  # whatever dropped where we stand
        pu.forget()                               # whatever comes next walks somewhere
        # Nothing on our floor: rounds through every floor monsters spawn on. Each is swept
        # end to end once a round, going next to the nearest one not yet visited this round;
        # when all are done a new round starts. (It used to chase monsters seen on other
        # floors and, with everything "swept lately", patrol the home floor - walking floors
        # it had just emptied over and over. Alone on a map the game refills spawn points
        # map-wide, so visiting them all in turn is what finds the new ones.)
        g = e.graph
        if cur.id in spawn_floors and cur.id not in visited:
            trace(f"sweeping floor {cur.id}")
            end_x = cur.x1 - 2 if (cur.x1 - pm[0]) >= (pm[0] - cur.x0) else cur.x0 + 2
            c.move_to(end_x, tol=1.5, timeout=4 + abs(end_x - pm[0]) * 0.3,
                      on_tick=lambda pos, direction: run.stopped() or fighter.ahead(c, direction))
            c.release_all()
            after = n.pos()
            # (it only counted as swept on reaching the end: stopped short by a step or a
            # monster it swept the same floor over and over - 6 times in 10 s)
            sweep_tries[cur.id] = sweep_tries.get(cur.id, 0) + 1
            if after is None or abs(after[0] - end_x) <= 2.5 or abs(after[0] - pm[0]) < 0.5 \
                    or sweep_tries[cur.id] >= 2:
                visited.add(cur.id)
                sweep_tries[cur.id] = 0
            continue
        now = time.time()
        costs = g.costs_from(cur)
        cands = [g.by_id[i] for i in spawn_floors if i not in visited and i != cur.id
                 and i in costs and now >= banned.get(i, 0)]
        if not cands:
            if not visited:                          # nothing reachable at all (all banned)
                trace("no spawn floor reachable - waiting")
                time.sleep(1.0)
                continue
            visited.clear()                          # round done: start the next one
            log("  [get21] every spawn floor visited - starting a new round")
            if on_round is not None:
                if until():                          # (don't leave the channel for nothing)
                    c.release_all()
                    return True
                on_round()
                banned.clear()
                pu.forget()
            continue
        q = min(cands, key=lambda q: costs[q.id])
        trace(f"going to floor {q.id}")
        cx = (q.x0 + q.x1) / 2
        log(f"  [get21] floor {cur.id} is clear - on to floor {q.id} (~{costs[q.id]:.0f} s away, "
            f"{len(spawn_floors) - len(visited) - 1} more this round)")
        if not run.goto(n, e, tf.world_x(cx), (q.level_at(cx) - tf.oy) * tf.k - tf.cy,
                        tol=6.0, timeout=60, fight=True):
            banned[q.id] = time.time() + CHASE_BAN
            visited.add(q.id)                        # (skipped this round)
        else:
            # "arrived" but on another floor (a small step next to the one it stands on:
            # within goto's tolerance, so it went 10166 -> 10161 over and over without
            # moving) - count it as done this round; what's on it is in reach from here
            _, qa = e.here()
            if qa is None or qa.id != q.id:
                visited.add(q.id)
    c.release_all()
    return False


def change_channel(run, tries=3):
    """Game menu > Channel > next > OK (hunt.CC_KEYS: Esc, Enter, Right, Enter), then wait for
    the loading screen (the minimap goes away and comes back). The game won't change channel
    right after a fight, so first stand still until HP has stayed put for CC_CALM s."""
    from hunt import CC_KEYS, CC_CALM, CC_START_WAIT, CC_LOAD_WAIT
    from capture import find_minimap
    c, log = run.c, run.log
    for attempt in range(tries):
        c.release_all()
        calm_from, last_hp = time.time(), None
        give_up = time.time() + 20
        while time.time() - calm_from < CC_CALM and time.time() < give_up:
            c.check_stop()
            hp = hp_fraction(c.vision.frame())
            if hp is not None and last_hp is not None and hp < last_hp - 0.01:
                calm_from = time.time()                  # just got hit
            if hp is not None:
                last_hp = hp
            time.sleep(0.2)
        log(f"[get21] changing channel{' (again)' if attempt else ''}")
        for key, wait in CC_KEYS:
            c.tap(key)
            time.sleep(wait)
        pressed, gone = time.time(), False
        while time.time() < pressed + CC_START_WAIT + CC_LOAD_WAIT:
            c.check_stop()
            mm = find_minimap(c.vision.frame())
            if mm is None:
                gone = True
            elif gone:
                break
            elif time.time() > pressed + CC_START_WAIT:
                break
            time.sleep(0.25)
        if gone:
            time.sleep(1.5)                              # let the map finish drawing
            c.vision.minimap = find_minimap(c.vision.frame())
            log("[get21] new channel loaded")
            return True
        log("[get21] the channel didn't change - closing any menu")
        c.tap("esc")
        time.sleep(1.0)
    return False


def rest(run, n, e, hp):
    run.resting = True
    try:
        return _rest(run, n, e, hp)
    finally:
        run.resting = False


def _rest(run, n, e, hp):
    """Low HP and no potions: go to the nearest floor no monster spawns on (game data), stand
    still until HP is back to REST_TO, punching anything that comes up to us."""
    from hunt import SAME_LEVEL, ATTACK_RANGE, looks_like_loot
    import mapgraph
    c, log = run.c, run.log
    tf, g = n.wz_tf, e.graph
    dot = mapgraph.DOT_ABOVE_SURFACE
    spawn_floors = set()
    for s in n.wz["spawns"]:
        q = g.at(tf.x(s["x"]), tf.y(s["y"]) - dot)
        if q is not None:
            spawn_floors.add(q.id)
    pm = n.pos()

    def touches_spawns(q):
        # monsters walk their whole connected floor (and over small steps): a "spawn-free"
        # floor joined to a spawn floor isn't safe - it died resting on one, blue snails
        # walking up one after another
        grp = [g.by_id[i] for i in g.floor_group(q)]
        if any(r.id in spawn_floors for r in grp):
            return True
        for r in grp:
            for t in g.platforms:
                if t.id in spawn_floors and (
                        abs(t.x0 - r.x1) <= 1.0 and abs(t.level_at(t.x0) - r.level_at(r.x1)) <= 15 or
                        abs(r.x0 - t.x1) <= 1.0 and abs(r.level_at(r.x0) - t.level_at(t.x1)) <= 15):
                    return True
        return False

    bad_rest = run.__dict__.setdefault("bad_rest", set())   # floors a monster got to us on
    ok = [q for q in g.platforms if q.id not in spawn_floors and q.x1 - q.x0 >= 4
          and q.id not in bad_rest]
    safe = [q for q in ok if not touches_spawns(q)] or ok
    f0 = c.vision.frame()
    me0 = run.player(f0)
    nothing_near = me0 is not None and not any(
        abs(m.x - me0[0]) < 350 and abs(m.y - (me0[1] - 12)) < 120
        for m in run.det.monsters(f0) if not looks_like_loot(m))
    if hp < REST_HERE_BELOW and nothing_near:
        # too low to walk past monsters to a rest floor (it died on the way to one at 9%)
        pm = None
    here_p = g.at(*pm) if pm else None
    if here_p is not None:
        costs = g.costs_from(here_p)
        reach = [q for q in safe if q.id in costs]
        if reach:
            safe = sorted(reach, key=lambda q: costs[q.id])[:1]   # the quickest to get to
    if pm and safe:
        q = min(safe, key=lambda q: abs((q.x0 + q.x1) / 2 - pm[0]) + 2 * abs(q.level - pm[1]))
        cx = (q.x0 + q.x1) / 2
        wx, wy = tf.world_x(cx), (q.level_at(cx) - tf.oy) * tf.k - tf.cy
        log(f"[get21] HP {hp:.0%} - resting on floor {q.id} (nothing spawns there)")
        run.goto(n, e, wx, wy, tol=3.0, timeout=60, fight=True)
    else:
        log(f"[get21] HP {hp:.0%} - resting here")
    c.release_all()
    pu = Puncher(c)
    sitting = False                                  # on the chair (HP comes back faster)
    start = time.time()
    while time.time() - start < REST_MAX and not run.stopped():
        f = c.vision.frame()
        hp = hp_fraction(f)
        if hp is None or hp < 0.05:
            check_dead(run, f)
        if hp is not None and hp >= REST_TO:
            log(f"[get21] HP {hp:.0%} - back to hunting")
            return True
        me = run.player(f)
        if me is not None:
            near = [m for m in run.det.monsters(f) if not looks_like_loot(m)
                    and abs(m.y - (me[1] - 12)) < SAME_LEVEL and abs(m.x - me[0]) <= ATTACK_RANGE + 15]
            if near:
                m = min(near, key=lambda m: abs(m.x - me[0]))
                pm = n.pos()
                q = g.at(*pm) if pm else None
                away = "left" if m.x > me[0] else "right"
                room = q is not None and ((pm[0] - q.x0) if away == "left" else (q.x1 - pm[0])) > 3
                sitting = False                          # (moving or punching stands it up)
                if hp is not None and hp < REST_FLEE_BELOW and room:
                    # too low to trade hits: back away to the other end, let it come again
                    goal = q.x0 + 1.5 if away == "left" else q.x1 - 1.5
                    c.move_to(goal, tol=1.0, timeout=4)
                    c.release_all()
                    pu.forget()
                    continue
                # nowhere to back away to (or HP not that low): fight it out - standing still
                # and quitting every fight at once is how it died (15 "0 swings, HP low")
                if q is not None and q.id not in bad_rest:
                    bad_rest.add(q.id)
                    log(f"  [get21] a {m.name.replace('_', ' ')} got to the rest spot (floor {q.id}) "
                        "- not resting there again")
                fight(run, m, pu, ATTACK_RANGE, log, quit_low=False)
                continue
            # nothing within reach. Something on our level close by? look again soon (a 1 s
            # nap here was the gap between swings on a snail knocked back while resting).
            # Otherwise sit on the chair (it kept standing: "close" was 300 px, and something
            # that far was nearly always in sight) - the loop still looks 4x a second
            coming = [m for m in run.det.monsters(f) if not looks_like_loot(m)
                      and abs(m.y - (me[1] - 12)) < SAME_LEVEL and abs(m.x - me[0]) <= 120]
            if coming:
                time.sleep(0.1)
                continue
            if not sitting and c.keys.get("chair"):
                c.tap(c.keys["pickup"])                  # (loot first: the key would stand it up)
                time.sleep(0.2)
                c.tap(c.keys["chair"])
                sitting = True
                log("  [get21] sitting on the chair")
        time.sleep(0.25)
    log("[get21] rested as long as allowed - back to hunting")
    return False


# ---- stage 5: Sam's Suggestion ---------------------------------------------------------------
def quest_listed(run, *words):
    """True when the Quest Helper shows a line with all these words (lower case, no spaces)."""
    lines = [t.lower().replace(" ", "") for t in quest_helper(run.c.vision.frame())["lines"]]
    return any(all(w in t for w in words) for t in lines)


def sam_quest(run, mid):
    """Stage 5 (Snail Hunting Ground I). Take Sam's quest (defeat 10 Snails, then see the NPC
    on A Split Road - handed in at a later stage), hitting snails on the way, then on to Snail
    Hunting Ground II, still hitting what's in the way. Kills along the way count."""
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
        seen = [now]

        def done():
            # every level up: all the new ability points into STR (the hunt asks this every
            # few seconds, between fights)
            got = lv.read(run.c.vision.frame())
            if got is not None and got > seen[0]:
                seen[0] = got
                add_str(run)
            return (got or 0) >= level

        if now < level:
            if not hunt_mobs(run, until=done):
                log(f"[get21] the hunt stopped before level {level}")
                return False
        log(f"[get21] level {lv.last} - done training here")
        run.c.release_all()
        return True
    return train


def talk_to_each(*names):
    """A stage: walk to each NPC in turn and talk (accepting quests), hitting what's in the
    way. An NPC that can't be reached or opens no dialog stops the stage."""
    def stage(run, mid):
        run.fighter.log = run.log
        for nm in names:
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
            time.sleep(0.8)
        return True
    return stage


def then_travel(first, to):
    """A stage: do `first`, then travel to map `to` (lightly fighting what's in the way)."""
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
    run.fighter.light = True
    try:
        return travel.travel(to, c=run.c, log=run.log, stop_event=run.stop, fight=True,
                             max_hops=len(travel.plan(mid, to) or []) + 1)
    finally:
        run.fighter.light = False


def travel_then_talk(to, *names):
    """A stage: get to map `to` (if not there yet), then talk to each NPC there."""
    talk = talk_to_each(*names)

    def stage(run, mid):
        if not go(run, mid, to):
            return False
        return talk(run, to)
    return stage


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
    q = quest_helper(run.c.vision.frame())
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
    """A stage: train here to `level`, then travel to map `to` (fighting what's in the way)."""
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
    lines = [t.lower() for t in quest_helper(run.c.vision.frame())["lines"]]
    return any(all(w in t for w in words) for t in lines)


def amherst(run, mid):
    """Amherst: Maria's letter to Lucas, Rain's quiz, Pio's crates - then back to A Split
    Road with Lucas's reply. (Lucas's Reply in the Quest Helper = all three done before: Rain
    and Pio come after Lucas - straight back.)"""
    if not go(run, mid, "000001010"):
        return False
    mid = "000001010"
    if not has_quest(run, "lucas", "reply"):
        if not talk_to_each("Lucas")(run, mid):
            return False
        if not rain_quiz(run, mid):
            return False
        if pio_counts(run) is None:
            run.talk_to(mid, "Pio", accept=True)
        if not pio_quest(run, mid):
            return False
    return go(run, mid, "000000050")


def mai_counts(run):
    """{"blue": (have, need), "shroom": ..., "red": ...} for Mai's Training from the Quest
    Helper, or None when it isn't listed."""
    q = quest_helper(run.c.vision.frame())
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
    if mai_counts(run) is None:
        if has_quest(run, "final", "training"):          # (handed in already: on to the next)
            return biggs_then_field(run, mid)
        # handed in, but her next quest wasn't taken (once the pointer hid the ACCEPT button)
        log("[get21] neither Mai's Training nor her Final Training listed - asking Mai")
        return get_mai_final(run, mid)
    lv = Level(log)
    seen = [lv.read(run.c.vision.frame()) or 0]
    last = [0.0, None]
    best = {}

    def done():
        got = lv.read(run.c.vision.frame())
        if got is not None and got > seen[0]:
            seen[0] = got
            add_str(run)
        m = mai_counts(run)
        if m and m != last[1]:
            last[1] = m
            log(f"  [get21] Mai's Training: {m}")
        # keep the best count each monster has shown: a line misread or skipped on one
        # frame shouldn't hide that it already reached its target
        for k, (h, _) in (m or {}).items():
            if h <= MAI_NEED[k]:                         # (ignore misreads like 100/10)
                best[k] = max(best.get(k, 0), h)
        return all(best.get(k, 0) >= nd for k, nd in MAI_NEED.items())

    if not done():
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
        retick_quests(run)
        got = has_quest(run, "final", "training")
    if not got:
        log("[get21] couldn't get Mai's Final Training - stopping")
        return False
    log("[get21] Mai's Final Training taken")
    return biggs_then_field(run, mid)


def biggs_then_field(run, mid):
    """Before Mai's Final Training: west to Southperry for Biggs's quest (the user's call),
    then east to The Field West of Amherst for the Orange Mushroom."""
    if not go(run, mid, SOUTHPERRY):
        return False
    if not talk_to_each("Biggs")(run, SOUTHPERRY):
        return False
    return go(run, SOUTHPERRY, FIELD_WEST)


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


def retick_quests(run):
    """Quests drop out of the Quest Helper now and then: open the quest log (Q), In Progress,
    and tick every quest's box that isn't ticked (the user's way to get them back)."""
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
    for _ in range(2):
        mouse.move_to(ax + 450, ay + 400)                     # (the hand covers the boxes)
        time.sleep(0.3)
        f = c.vision.frame()
        x0, y0, x1, y1 = ax - 100, ay + 15, ax + 130, ay + 330
        res, _ = _ocr(np.ascontiguousarray(f[y0:y1, x0:x1, ::-1]))
        todo = []
        for quad, text, _ in res or []:
            if re.search(r"\(\d+\)\s*$", text):               # an area heading, not a quest
                continue
            cy = y0 + int(sum(p[1] for p in quad) / 4)
            if _red_tick(f, ax - 95, cy) < 4:
                todo.append((text, cy))
        if not todo:
            break
        for text, cy in todo:
            log(f"  [get21] ticking '{text}' in the quest log (back into the Quest Helper)")
            mouse.click(ax - 95, cy, jitter=0)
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


def field_counts(run):
    """{"mush"/"shell"/"cap": have} read off the Quest Helper this frame (only what reads)."""
    q = quest_helper(run.c.vision.frame())
    got = {}
    for have, need, what in q["counts"]:
        k = _field_key(what)
        if k:                     # (items count past the target: 16/10 shells = done)
            got[k] = max(got.get(k, 0), min(have, FIELD_NEED[k]))
    return got


def final_counts(run):
    """(have, need) of Orange Mushrooms for Mai's Final Training, or None if not listed."""
    if not has_quest(run, "final"):
        return None
    return field_counts(run).get("mush", 0), 1


def mai_final(run, mid):
    """The Field West of Amherst: hunt until level 10, or until Mai's Orange Mushroom and
    Biggs's 10 shells + 1 cap are all in. Then (the user's call) hand Mai's in at A Split
    Road on the way, train there to level 10 if not there yet, and end in Southperry with
    Biggs's hand-in."""
    log = run.log
    lv = Level(log)
    seen = [lv.read(run.c.vision.frame()) or 0]
    best = {}
    have_final = has_quest(run, "final")
    if not have_final:
        retick_quests(run)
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
        for k, h in field_counts(run).items():
            best[k] = max(best.get(k, 0), h)

    def all_in():
        return all(best.get(k, 0) >= n for k, n in FIELD_NEED.items()
                   if not (k == "mush" and "mush_handed" in best))

    def level_up():
        v = lv.read(run.c.vision.frame())
        if v is not None and v > seen[0]:
            seen[0] = v
            add_str(run)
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

        def next_channel():
            rounds[0] += 1
            log(f"[get21] round {rounds[0]} of the Orange Mushroom floors done - new channel")
            change_channel(run)

        if not done() and not hunt_mobs(run, until=done, mobs_only={"Orange Mushroom"},
                                        on_round=next_channel, timeout=4 * 3600):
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
        mid, _ = where()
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
            got, name = where()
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
STEPS_FILE = ROOT / "logs" / "get21_steps.json"   # which parts of a stage are done (restarts)


def _steps(stage):
    try:
        d = json.loads(STEPS_FILE.read_text())
        return set(d.get("done", [])) if d.get("stage") == stage else set()
    except (OSError, ValueError):
        return set()


def _step_done(stage, step):
    done = _steps(stage) | {step}
    try:
        STEPS_FILE.write_text(json.dumps({"stage": stage, "done": sorted(done)}))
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


def _click(c, x, y):
    sys.path.insert(0, str(ROOT / "tools"))
    from mouse import Mouse
    Mouse(vision=c.vision, focus_window=False).click(x, y, jitter=0)
    time.sleep(0.15)
    park_mouse(c)


def _map_now():
    """where(), or (None, None) where there's no minimap box (the store's is only a title)."""
    try:
        return where()
    except RuntimeError:
        return None, None


def _bright(frame):
    return float(frame[100:600, 300:1080].mean()) > 40          # (a loading screen is black)


def lith_enter_store(run):
    """Walk to the store's door and press Up: True once inside (no minimap box, not loading).
    (travel's portal code waits for a minimap to come back - the store has none, so it pressed
    Up again inside, right on the way-out door, and walked back out.)"""
    c, log = run.c, run.log
    for tries, nudge in enumerate((0.0, 0.5, -0.5, 1.0)):
        n, e = run.nav()
        if not run.goto(n, e, STORE_DOOR[0] + nudge * 16, STORE_DOOR[1], tol=1.0,
                        why="the Department Store door", fight=True):
            continue
        time.sleep(0.2)
        c.tap("up", hold=0.35, after=0.1)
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


def _walk_screen_x(run, goal, timeout=8):
    """Indoors with no minimap: walk until the character's screen x passes goal."""
    c = run.c
    me = run.player(c.vision.frame())
    if not me:
        return None
    d = "left" if goal < me[0] else "right"
    c.down(d)
    end = time.time() + timeout
    try:
        while time.time() < end:
            c.check_stop()
            me = run.player(c.vision.frame())
            if me and (me[0] <= goal if d == "left" else me[0] >= goal):
                break
            time.sleep(0.03)
    finally:
        c.up(d)
        c.release_all()
    time.sleep(0.4)
    return run.player(c.vision.frame())


def _mesos(frame):
    """Mesos shown in the shop's box (the right half), or None."""
    for t, _, _ in screen_lines(frame, (815, 290, 915, 307), scale=2.0):
        digits = re.sub(r"[^\d]", "", t)
        if digits:
            return int(digits)
    return None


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
    # we came in on the door (out01, world x 300) and the room is one screen: Mina's screen x
    shift = me[0] - 300
    mina = npc(LITH_STORE, "Mina")
    log("[get21] walking to Mina")
    _walk_screen_x(run, mina["x"] + shift + 60)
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
        _walk_screen_x(run, mina["x"] + shift + 30)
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


def lith_leave_store(run):
    """Walk right onto the store's door (out01) and go out to Lith Harbor."""
    c, log = run.c, run.log
    me = run.player(c.vision.frame())
    if not me:
        return False
    # we stand just right of Mina (her x + 60); the door (out01) is at world x 300
    mina = npc(LITH_STORE, "Mina")
    door = me[0] + (300 - (mina["x"] + 60))
    for _ in range(3):
        _walk_screen_x(run, door - 4)
        c.tap("up", hold=0.35, after=0.1)
        end = time.time() + 8
        while time.time() < end:
            time.sleep(0.5)
            if _map_now()[0] == LITH_HARBOR:
                c.vision.minimap = None
                log("[get21] back out in Lith Harbor")
                return True
        door += 8
    return False


def phil_taxi(run, to_word="perion"):
    return taxi(run, LITH_HARBOR, "Phil", to_word)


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
    Mina in the Department Store; then Phil's taxi to Perion. Parts already done are noted in
    STEPS_FILE, so a restart (a rest on the way, a death) carries on where it was."""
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
    return phil_taxi(run, "perion")


# ---- stage 14: Perion - Ayan's and Silas Irons's quests, warrior job, the cab to Henesys -----
SANCTUARY = "010004003"       # Warriors' Sanctuary (Dances with Balrog): no minimap box there
HENESYS = "010001000"
SANCTUARY_DOOR = (1984, -107)  # Perion portal in02, at the very top of the town (world px)
JOB_BOX = (372, 766, 500, 782)  # the job name beside the level, bottom left ("Beginner")
SANCT_TALK_X = 470            # Sanctuary screen x (one fixed screen): in front of his pedestal
SANCT_DOOR_X = 938            # ... and its door, on two steps above the floor


def job_name(frame):
    """The character's job as shown by the level ("Beginner", "Swordsman"), or None."""
    t = " ".join(x for x, _, _ in screen_lines(frame, JOB_BOX, scale=2.0)).strip()
    return t or None


def _is_beginner(c):
    for _ in range(3):
        j = job_name(c.vision.frame())
        if j:
            return "begin" in j.lower()
        time.sleep(0.3)
    return None


def enter_indoor(run, door, inside, what):
    """Walk to a door (world px) and press Up: True once on `inside` (a room with no minimap box,
    told by its title bar - travel's portal code waits for a minimap that never comes)."""
    c, log = run.c, run.log
    for tries, nudge in enumerate((0.0, 0.5, -0.5, 1.0)):
        n, e = run.nav()
        if not run.goto(n, e, door[0] + nudge * 16, door[1], tol=1.0, why=what, fight=True):
            continue
        time.sleep(0.2)
        c.tap("up", hold=0.35, after=0.1)
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.5)
            if _map_now()[0] == inside and _bright(c.vision.frame()):
                log(f"[get21] inside {wzmaps.index()[inside]['name']}")
                c.vision.minimap = None
                return True
        log(f"  [get21] Up at the {what} didn't take us in ({tries + 1}/4)")
    return False


def sanctuary_job(run):
    """In the Warriors' Sanctuary: walk to Dances with Balrog, YES to becoming a Warrior, read
    through, close the Skill window it opens. True if the job now isn't Beginner."""
    c, log = run.c, run.log
    me = run.player(c.vision.frame())
    if not me:
        log("[get21] can't see the character in the Sanctuary")
        return False
    # the room is one fixed screen: the door (out02) at screen x 938, him on a pedestal at the
    # left - the ground in front of it (x ~445-470) is close enough to talk
    goal = SANCT_TALK_X
    log("[get21] walking to Dances with Balrog")
    _walk_screen_x(run, goal)
    for attempt in range(3):
        park_mouse(c)
        c.tap(c.keys.get("npc", "n"))
        time.sleep(1.5)
        if not ui_find(c.vision.frame(), "npc_endchat"):
            _walk_screen_x(run, goal - 30)
            continue
        for i in range(12):
            f = c.vision.frame()
            if not ui_find(f, "npc_endchat"):
                break
            run.shot(f"job{i}")
            if ui_find(f, "npc_yes"):
                log("  [get21] Dances with Balrog: YES - becoming a Warrior")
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
    b = _is_beginner(c)
    log(f"[get21] job now: {job_name(c.vision.frame())}")
    return b is False


def leave_sanctuary(run):
    """The Sanctuary's door (out02) sits on two steps above the floor: from the left, hold
    right and jump up them, then Up on the door."""
    c, log = run.c, run.log
    me = run.player(c.vision.frame())
    if not me:
        return False
    door_x = SANCT_DOOR_X
    J = c.keys["jump"]
    for attempt in range(4):
        _walk_screen_x(run, door_x - 98)
        c.down("right")
        t0 = time.time()
        try:
            while time.time() - t0 < 1.6:
                c.check_stop()
                me = run.player(c.vision.frame())
                if me and me[1] < 565 and me[0] >= door_x - 13:
                    break
                if me and me[0] >= door_x - 70 and me[1] > 590:
                    c.tap(J, hold=0.08, after=0.0)
                    time.sleep(0.35)
                time.sleep(0.03)
        finally:
            c.up("right")
            c.release_all()
        time.sleep(0.5)
        me = run.player(c.vision.frame())
        if not me or me[1] >= 565:
            continue                                 # still at the bottom of the steps
        if abs(me[0] - door_x) > 10:
            _walk_screen_x(run, door_x)
        c.tap("up", hold=0.35, after=0.1)
        end = time.time() + 6
        while time.time() < end:
            time.sleep(0.5)
            if _map_now()[0] == PERION:
                c.vision.minimap = None
                log("[get21] back out in Perion")
                return True
    return False


def perion(run, mid):
    """Perion (the user's list): Ayan's quest, Silas Irons's quest, the warrior job from Dances
    with Balrog in the Warriors' Sanctuary, then the Regular Cab to Henesys."""
    c, log = run.c, run.log
    run.fighter.log = log
    me = 14
    if mid == SANCTUARY or _map_now()[0] == SANCTUARY:
        if _is_beginner(c) is not False:
            sanctuary_job(run)
        if not leave_sanctuary(run):
            log("[get21] couldn't get out of the Warriors' Sanctuary")
            return False
    if "quests" not in _steps(me):
        for who, word in (("Ayan", "stump horror"), ("Silas Irons", "silas")):
            if has_quest(run, word):
                log(f"[get21] {who}'s quest is already listed")
                continue
            r = run.talk_to(PERION, who, fight=True)
            log(f"[get21] {who}: {r}")
            if r == "none":
                return False
        _step_done(me, "quests")
    if _is_beginner(c) is not False:
        if not enter_indoor(run, SANCTUARY_DOOR, SANCTUARY, "Warriors' Sanctuary door"):
            log("[get21] couldn't get into the Warriors' Sanctuary")
            return False
        ok = sanctuary_job(run)
        if not leave_sanctuary(run):
            log("[get21] couldn't get out of the Warriors' Sanctuary")
            return False
        if not ok:
            log("[get21] still a Beginner after Dances with Balrog - stopping here")
            return False
    return taxi(run, PERION, "Regular Cab", "henesys")


# ---- stage 15: Mushroom Garden (Henesys) to level 21, with potions and Power Strike --------
MUSHROOM_GARDEN = "010001021"     # (via Henesys Hunting Ground: not Maple Island's 000001003)
GARDEN_LEVEL = 21


def mushroom_garden(run, mid):
    """Travel to Mushroom Garden and hunt there until level 21 with the app profile's
    settings (PROFILE_NAME): potions, skill key, and what to hit (Monsters tab) - set up as
    HP End < 50%, MP Page Down < 10%, skill C on Orange Mushrooms, plain attack on the rest."""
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
     "do": then_travel(talk_to_each("Maria", "Mai"), "000001010"), "to": "000001010"},
    # (Maria's Letter: hand it to Lucas in Amherst. The field between is on the way: a stop
    # there - a death, a restart - carries on to Amherst)
    {"name": "Maria's letter to Lucas, Rain's quiz, Pio's crates, back to A Split Road",
     "maps": ["000001010", "000001000"], "do": amherst, "to": "000000050"},
    {"name": "Lucas's reply to Maria, Mai's Training", "maps": ["000000050"],
     "do": split_road_back, "to": FIELD_WEST},
    # (ends in Southperry: a restart there finds stage 11 brought it there - done)
    {"name": "Field West of Amherst to level 10 / Mai's + Biggs's quests, end in Southperry",
     "maps": [FIELD_WEST, "000000050"], "do": mai_final, "to": SOUTHPERRY},
    {"name": "Shanks's ship to Victoria Island", "maps": [SOUTHPERRY],
     "do": shanks_sail, "to": LITH_HARBOR},
    {"name": "Lith Harbor: Phil/Teo/Olaf quests, a Lith Harbor scroll, Phil's taxi to Perion",
     "maps": [LITH_HARBOR, LITH_STORE], "do": lith_harbor, "to": PERION},
    {"name": "Perion: Ayan's + Silas Irons's quests, warrior job, Regular Cab to Henesys",
     "maps": [PERION, SANCTUARY], "do": perion, "to": HENESYS},
    # (the garden first: a death walks back there; the Henesys maps on the way pick it too)
    {"name": "Mushroom Garden to level 21 (potions, skill and monsters from the profile)",
     "maps": [MUSHROOM_GARDEN, HENESYS, "010001010", "010001020"], "do": mushroom_garden,
     "to": None},
]


def rest_here(r, hp):
    """Rest on the map we're on (HP ran low while travelling), then carry on."""
    r.log(f"[get21] HP {hp:.0%} on the way - resting before going on")
    n, e = r.nav()
    try:
        rest(r, n, e, hp)
    except (LowHP, Died):
        pass                                   # (the main loop reads the map again)


def heal_in_town(r):
    """On a map with no monsters (a town, after reviving): stand still until HP is back up -
    walking out at the ~45% a revive gives, four red snails on A Split Road took it to 9%."""
    import types
    from nav import Navigator
    try:
        n = Navigator(types.SimpleNamespace(vision=r.c.vision))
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
    try:
        ok = _run(c, log, stop_event, jump, potion)
    except Stopped:
        ok = False
        if not flagged:
            log("[get21] stopped")
    finally:
        chat.close()
        watch.close()
        c.release_all()
        if own:
            c.close()
    if flagged:
        log("[get21] stopped for the pop-up - start it again once it's answered")
        return False
    return ok


def _run(c, log, stop_event, jump, potion):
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
        mid, name = where()
        if not mid:
            log("[get21] can't tell which map this is - stopping")
            return False
        n, st = stage_for(mid, load_progress(), load_finished())
        if st is None:
            last = load_progress()
            if last and 1 <= last <= len(STAGES) and STAGES[last - 1]["to"] == mid \
                    and load_finished() >= last:
                # where the last stage took us: the stages written so far end here. (It took
                # this for "walked off the route" and went straight back to Snail Hunting
                # Ground III from A Split Road.)
                log(f"[get21] on {name} ({mid}) - stage {last} brought us here and no stage is "
                    "written for this map yet - done")
                c.release_all()
                return True
            if last and 1 <= last <= len(STAGES):
                # not on the way: revived in town after dying (or walked off) - go back to the
                # map of the stage we'd got to, fighting what's in the way
                back = STAGES[last - 1]["maps"][0]
                hops = travel.plan(mid, back)
                if hops:
                    heal_in_town(r)
                    log(f"[get21] on {name} ({mid}) - last stage reached was {last}: "
                        f"going back to {idx[back]['name']} ({len(hops)} maps)")
                    try:
                        r.fighter.light = True
                        try:
                            ok = travel.travel(back, c=c, log=log, stop_event=stop_event, fight=True,
                                               max_hops=len(hops) + 1)
                        finally:
                            r.fighter.light = False
                    except Died:
                        continue
                    except LowHP as ex:
                        rest_here(r, float(str(ex)))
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
                            log(f"[get21] couldn't get back to {idx[back]['name']} in 3 tries - stopping")
                            return False
                        log(f"[get21] didn't get back to {idx[back]['name']} - trying again")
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
            rest_here(r, float(str(ex)))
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
