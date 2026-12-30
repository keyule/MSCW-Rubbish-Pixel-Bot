"""The hunting loop: look at the screen about 10 times a second and decide again each time.

One list decides, on every screenshot, and the same list decides while walking. (Until 12-24 a
fight, a walk and a loot sweep each ran their own loop until they were done, with their own idea
of which monsters count: 4 walks in 10 restarted within a second with no fight in between.)

    1. on a rope or mid-jump      finish it (potions still work: see _guard_loop)
    2. HP low                     drink, or go and rest
    3. a monster in reach         hit it
    4. a monster on this floor    walk to the nearest
    5. a drop nearby              pick it up
    6. nothing                    on to the next floor (explore.py plans the trip)

Two speeds:
    decide()    every LOOK_EVERY s, from a screenshot: WHAT to do
    between()   every ~10 ms until the next look, from the exact position: WHEN to let go of
                the arrow, swing, or stop short of the floor's end

Nothing here waits for something to finish: an arrow or the attack key stays held until a
later look changes the decision. Everything has a time limit, and every change of mind is
logged with its reason ([brain] lines); going back and forth between two things without
getting anything done is noticed and broken up (flip_flop).

Around it: seeing (detect.py), planning trips, jumps and ropes (explore.py, nav.py, moves.py),
resting, the chair, channel changes and kill counting (hunt.py). Get to 21's stages and the
fights on trips between maps run this same loop: stage_brain.py.
"""
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import abilities
import alert
import hunt
from capture import exp_fraction, find_minimap, hp_fraction, is_foreground, mp_fraction
from controller import SKILL_MP_MIN as SKILL_MP
from detect import monster_bars
from hunt import (AOE_MP_MIN, HP_CRITICAL, JUMP_HIT_UP, LowHP, MP_RESUME, MP_STOP, NotFocused, OFF_HOME_FIGHT, POT_FLOOR,
                  POT_MISSES, POT_RETRY, REST_CLEAR_TIME, SAME_LEVEL, looks_like_loot, mob_height, on_a_drop)

LOOK_EVERY = 0.10     # s from one look to the next
WALK_PX_S = 125.0     # screen px/s walking
SLIDE_PX = 11.0       # px it slides on after the arrow is let go (until it's been learned)
HIT_AT = 0.25         # s from pressing attack to the blow landing
SWING_EVERY = 0.6     # s per swing while the key is held (for counting)
TRACK_PX = 70         # screen px: a monster this close to where the target should be is the target
HOLD_SLACK = 20       # px past reach a monster may drift (knock-back) before we stop swinging
SHOT_UP, SHOT_LOW = 45, 17   # px: a bolt hits monsters standing at most this much higher than us, and whose
                      # head is at least this much above our feet (see clear_shot)
SLOPE_REACH = 12      # px: no clear shot at a monster - walk up to it until there is one
KEEP_TARGET = 0.5     # s a target is kept before going for a nearer one that isn't in reach
SWITCH_MARGIN = 15    # px nearer a monster in the way must be
SURE_LOOKS = 2        # looks in a row a monster must show up in before we walk to it (a one-look
                      # misreading used to stop walks). In reach: hit it at once
GONE_EXP = 0.2        # s out of sight is enough once the EXP message is in: it died
GONE_OTHER = 0.5      # s out of sight before we walk off to another monster (a hit flash or a
                      # knock-back hides it for less; leaving sooner left monsters on 1 hit)
GONE_AFTER = 0.9      # s out of sight with nothing else to do: it's gone
EMPTY_FOR = 0.2       # s its HP bar must read empty (a hit flash reads empty for a look)
EMPTY_SURE = 0.9      # ... and without an EXP message
FADE_S = 0.9          # s from its death a monster's fading picture is ignored ...
FADE_PX = 35          # ... this close to where it died
NOT_CLOSING = 2.0     # s of walking at a monster without getting closer: leave it
FIGHT_MAX = 25.0      # s on one monster
STAY_TURN = 45.0      # s on a chosen floor (stay mode) while another one is waiting its turn
BLOCK_S = 6.0         # s a side we couldn't get any further on is left alone
EDGE_STAY = 2.0       # minimap px: stay mode never chases closer than this to its floor's end
EDGE = 1.0            # ... other rotations
LOOT_RANGE = 400      # screen px: a drop further than this isn't worth turning round for
LOOT_SPARE = 2.0      # s on top of the walk to pick up one drop, then it's left for 20 s
LOOT_TAPS = 3
LOST_ME = 0.6         # s the name tag may be hidden before moving on by the minimap alone
KEEP_SLACK = 0.7      # minimap px: every limit is this much wider for the monster or drop we're
                      # already after. One lying right on a limit was in on one look and out on the
                      # next: start, stop, start...
ABOVE_LOST = 0.35     # s: keep at a monster above us this long after it was last seen...
ABOVE_TRIES = 3       # swings up at a monster above with no HP bar showing up over it (= no hit
                      # landed): leave them for 15 s, then 30, 60, 120
ABOVE_NEAR = 0.8      # ... or after it stepped just out of reach
DUD_SWINGS = 6        # swings in a row with no damage number, no HP lost and no EXP: they do nothing
DUD_OFF = 20.0        # s we then stay away from ...
DUD_NEAR = 8.0        # ... monsters within this many minimap px of where we stood
STILL_PX = 2.5        # minimap px: all those swings at one spot = scenery read as a monster
SURE_MOB = 0.80       # ... where from then on only detections this sure count (or an HP bar)
POT_SHOWS = 0.9       # s after a drink its HP/MP must be showing on the bar
MP_DRINK = 4.0        # s an MP potion gets before a mage rests for MP instead
QUIET_FOR = 0.3       # s with nothing left to fight before resting or walking on (fight_off)
LEVEL_EVERY = 2.0     # s between looks at the level on the status bar
ROPE_STILL = 4.0      # s of getting nowhere at the top of a rope: we hang on it
NO_GAME_STOP = 10.0   # s without HP bar, MP bar and minimap (login screen): stop the run
FAR_FOR = 0.5         # s to keep swinging at a monster just past reach before stepping closer
SWING_LEFT = 0.9         # s a swing can still be playing after the attack key is let go
TURN_PX = 3.0            # screen px moved the way the arrow points = we've turned
TURN_AGAIN = 3           # swings without a damage number of ours before turning to it once more
HURT_BY = 1.5            # s after a hit: a monster on our floor within ...
TOUCH_PX = 60            # ... this many px is real, whatever we thought of that spot
FLIP_WINDOW = 10.0     # s: A > B > A > B > A in this long, with no swing and nothing picked up


class Brain(hunt.Hunter):
    GUARD = True          # the potion thread (the simulator turns it off)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.explorer.walk_tick = self.on_walk       # asked while the explorer walks
        self.n.grab_check = self.on_rope             # asked between tries at a rope
        self.act = None                 # what we're doing: SimpleNamespace(kind, key, why, ...)
        self._atk = None                # the attack key while it's held down
        self._atk_at = 0.0
        self._carry = None              # the look that stopped a walk: decided on straight away
        self._drop = None               # the drop we're after
        self._changes = deque(maxlen=12)
        self._unsure = []               # deaths by sight still waiting for their EXP message
        self._exp_seen = None
        self._fight_end = 0.0
        self._last_look = 0.0
        self._above_n, self._above_at, self._above_wait = 0, 0.0, 15.0
        self._above_ok = 0.0            # when a monster above us was last in reach
        self._no_effect = 0             # swings since the last sign that one did anything
        self._no_dmg = 0                # ... since the last damage number of ours
        self._swing_till = 0.0          # a swing may still be playing until then
        self._doubt = None              # (direction, x): the arrow was pressed during a swing
        self._held_at = 0.0             # when the arrow now held was pressed
        self._dud_at = []               # ... and where the monsters stood that they were aimed at
        self._scenery = []              # misread scenery: [minimap x, y, score that still counts]
        self._duds = []                 # where swings did nothing: (minimap x, y, until)
        self._no_game_at = None         # since when the game's bars and minimap have been gone
        self._ghosts = []               # drops that were gone before we got to them: (x, when)
        self._parking = False           # the run is over: walking to a safe spot
        self._committed = False         # the explorer is moving us (rope, jump, walk)
        self._lv_look = 0.0
        self._here_only = False         # resting: nothing but fighting what's on this floor
        self._resting = False
        self._walk_dir = None
        self._pot_lock = threading.Lock()
        self._guard_stop = threading.Event()
        if k.get("helpers", True):
            print(f"[brain] deciding every {LOOK_EVERY:g} s from the screen")

    def run(self, duration):
        self.begin()
        try:
            super().run(duration)
        finally:
            self.end()

    def begin(self):
        """Set up for hunting on this map (end() puts it back)."""
        self.look_often()
        # (12-24: parking on Excavation Site I it jumped for a rope hanging 18 px up, fell off the
        # floor's end beside it with Up held - onto the portal below, into the next map)
        self.explorer.graph._moves.clear()
        if self.GUARD:
            threading.Thread(target=self._guard_loop, daemon=True, name="brain_guard").start()

    def end(self):
        self._guard_stop.set()
        for k in ("TICK_EVERY", "TICK_CLEAR"):
            self.c.__dict__.pop(k, None)

    def fight_off(self, budget, min_hp=0.0):
        """Fight what's near, nothing else - no loot, no trip - until nothing is left to fight for
        QUIET_FOR s. For resting (something came up to us) and for the way somewhere. Returns
        the number of swings."""
        start, end, quiet = self.stats["attacks"], time.time() + budget, None
        self.target, self._drop = None, None
        while time.time() < end:
            self.c.check_stop()
            look, self._carry = self._carry, None
            if look is None or time.time() - look.t > 0.2:
                look = self.sense(self.c.vision.frame())
            if self.hp is not None and self.hp < min_hp:
                break
            if look.ok:
                self.check_alive(look.frame, self.hp)
                self.drink(self.hp, self.mp)
            act = self.decide(look) if look.ok else None
            if act is None or act.kind not in ("fight", "above"):
                self.let_go()
                quiet = quiet or look.t
                if look.t - quiet > (QUIET_FOR if look.ok else LOST_ME):
                    break
                time.sleep(0.03)
                continue
            quiet = None
            self.note(act, look)
            self.do(act, look)
            self.between(look.t + LOOK_EVERY)
        self.let_go()
        self.act = None
        return self.stats["attacks"] - start

    def notes(self):
        """What to keep things on that must outlast a pause."""
        return self

    def rest(self, hp, for_mp=False, **k):
        try:
            super().rest(hp, for_mp=for_mp, **k)
        except NotFocused:                            # the game lost focus: rest on afterwards (ready). It jumped off
            self.notes().mp_rest = for_mp             # its ledge with 40% MP and had to go all the way round again
            raise

    def walk_to_rest(self, spot, on_tick):
        self._committed = True                        # (the HP watcher drinks on the way: a mage that ran straight
        try:                                          # there got to its ledge with 21% HP and 127 potions, 12-26)
            return super().walk_to_rest(spot, on_tick)
        finally:
            self._committed = False

    def clear_platform(self, rest_on, budget=REST_CLEAR_TIME, min_hp=HP_CRITICAL):
        """Hit while resting, or something came up to us: get up and beat every monster on this
        platform (never off it). Below min_hp: stop - the rest loop gets away instead."""
        if self.sitting:
            self.stand_up(self.facing or "right")
        keep, self._here_only = self._here_only, True
        try:
            return self.fight_off(budget, min_hp)
        finally:
            self._here_only = keep

    def park(self):
        self.let_go()
        self._parking = self._committed = True        # (committed: the HP watcher still drinks)
        self._last_look = 0.0
        try:
            super().park()
        finally:
            self._parking = self._committed = False

    def look_often(self):
        """Look all along a walk (set on this controller for this run only)."""
        self.c.TICK_EVERY, self.c.TICK_CLEAR = LOOK_EVERY, 0.15

    # ================================================================ one step
    def tick(self):
        self.c.check_stop()
        if self._atk and self._atk not in self.c.held:       # (all keys were let go: a pause)
            self._atk, self.c.swing_ready = None, time.time()
        look, self._carry = self._carry, None
        if look is None or time.time() - look.t > 0.2:
            look = self.sense(self.c.vision.frame())
            if not self.ready(look):
                return
        act = self.decide(look)
        if self.points_due and act.kind == "travel" and look.cur is not None and self.spend_points():
            return
        self.note(act, look)
        self.do(act, look)
        self.between(look.t + LOOK_EVERY)

    def spend_points(self):
        """After a level-up, with nothing to fight or pick up here: the ability points (the app's
        Character page). True if the stat window was opened."""
        self.points_due = False
        if not (self.stat_plan and self.stat_plan["on"]):
            return False
        self.let_go()
        self.set_intent("adding ability points")
        self._committed, self._last_look = True, 0.0         # (the HP watcher still drinks)
        try:
            abilities.spend(self.c, self.stat_plan, level=self.level, who=self.character)
        finally:
            self._committed = False
        return True

    # ================================================================ seeing
    def sense(self, frame):
        """One screenshot -> everything a decision needs. Presses nothing."""
        now = self._last_look = time.time()
        mm = self.c.vision.player(frame)              # (first: the position at the screenshot)
        # (behind a plant the name tag can't be read: on Snail Hunting Ground III it stood there
        # without fighting, a snail hitting it, and forgot what it was doing each time, 12-24)
        p = self.d.player(frame) or self.c.vision.me_on_screen()
        self.hp, self.mp, self.exp = hp_fraction(frame), mp_fraction(frame), exp_fraction(frame)
        self.c.mp = self.mp
        self.view = {"frame": frame, "player": p, "mobs": [], "loot": [], "target": None, "t": now}
        look = SimpleNamespace(t=now, frame=frame, p=p, mm=mm, ok=p is not None and mm is not None,
                               mobs=[], fight=[], items=[], cur=None, off_go=False)
        if not look.ok:
            return look
        px, feet = look.px, look.feet = p[0], p[1]
        self._stand = (px, mm)
        look.cur = self._here_plat = self.explorer.graph.at(*mm)
        self.note_hp(self.hp, mm)
        self.explorer.hp = self.hp
        if now - self._lv_look > LEVEL_EVERY:
            self._lv_look = now
            self.note_level(frame)
        items = self.matched_drops(self.d.items(frame), frame, px, feet, mm)
        mobs = [m for m in self.d.monsters(frame)
                if self.real_monster(m) and not looks_like_loot(m) and not on_a_drop(m, items)]
        self.view["mobs"] = mobs
        # Which floor a monster is on is told by its feet. Everything
        # reads its centre as "12 px above its floor": right for a snail, but a wooden mask (86 px)
        # has its centre 33 px up and counted as on the floor above in 93% of looks, and ghost
        # stumps (80 px) went back and forth over the 30 px limit (Excavation Site, 12-24).
        mobs = [replace(m, y=int(m.y + m.h / 2 - 12)) for m in mobs]
        if self.mob_rules:
            mobs = [m for m in mobs if self.mob_rule(m.name) != "skip"]
        nums = self.dmg_step(frame, px, feet, mm)
        if nums and any(k == "dealt" for k, _, _ in nums):
            self._no_dmg = 0
        if nums:                                      # a damage number isn't a drop
            self._no_effect = 0
            items = [it for it in items if not any(abs(it.x - x) < 45 and abs(it.y - y) < 30 for _, x, y in nums)]
        look.items = self.view["items"] = items
        self.count_kills(look)
        self.phantoms = [ph for ph in getattr(self, "phantoms", []) if ph[2] > now]
        self._duds = [d for d in self._duds if d[2] > now]
        if self.phantoms or self._duds or self._scenery:
            # spots we've stopped believing in - unless something there is hitting us
            hurt = now - getattr(self, "last_hurt", 0.0) < HURT_BY
            mobs = [m for m in mobs if (hurt and abs(m.x - px) < TOUCH_PX and abs(m.y - (feet - 12)) < SAME_LEVEL)
                    or not (self.at_phantom(m, px, feet, mm) or self.at_dud(m, look) or self.is_scenery(m, look))]
        self.dead_spots = [d for d in self.dead_spots if now - d[1] < 3.0]
        mobs = [m for m in mobs if not self.fading(m, look)]
        self.track(mobs, px, mm, now)                 # gives each its speed (m.vx) and m.seen
        look.mobs = mobs
        look.fight = self.worth(look, self.on_floor(look))
        if self.unarmed():
            look.fight = []
        return look

    def at_dud(self, m, look):
        mx = self.to_minimap_x(m.x, look.px, look.mm[0])
        my = look.mm[1] + (m.y + 12 - look.feet) / self.n.scale
        return any(abs(mx - x) <= DUD_NEAR and abs(my - y) <= 4 for x, y, _ in self._duds)

    def is_scenery(self, m, look):
        """A bush read as a ghost stump (Excavation Site I, x=107.5: score 0.64, real ones
        0.70-0.95). A monster walking past it still counts if it's surely one or has an HP bar."""
        mx = self.to_minimap_x(m.x, look.px, look.mm[0])
        my = look.mm[1] + (m.y + 12 - look.feet) / self.n.scale
        if not any(abs(mx - x) <= STILL_PX and abs(my - y) <= 4 and m.score < sure for x, y, sure in self._scenery):
            return False
        top = max(110, mob_height(m.name) + 45)
        return not monster_bars(look.frame, (m.x - 30, m.y + 12 - top, m.x + 30, m.y + 22))

    PICTURES = 10         # kept in logs/ per kind (the review folder for labelling fills up)

    def keep_picture(self, frame, why):
        try:
            import cv2
            out = Path(__file__).resolve().parents[1] / "logs"
            old = sorted(out.glob(f"{why}_*.png"))
            if len(old) < self.PICTURES:
                cv2.imwrite(str(out / f"{why}_{time.strftime('%Y%m%d_%H%M%S')}.png"),
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        except Exception as e:
            print(f"  (picture not saved: {e})")

    def give_up_spot(self, t, look):
        """Swing after swing with nothing to show for it: a monster that isn't really there, or a
        game that has stopped answering (12-24: 20 swings in 17 s, five "dead" ghost stumps, no
        EXP). Go elsewhere for a while, and keep a picture to tell which it was."""
        bar = f"HP bar at {t['bar_left']:.0%}" if "bar_left" in t else "no HP bar over it"
        print(f"  [brain] {self._no_effect} swings in a row did nothing (no damage, no EXP; {bar}) - "
              "trying elsewhere")
        self.stats["duds"] = self.stats.get("duds", 0) + 1
        self.keep_picture(look.frame, "dud")
        at = sorted(self._dud_at[-DUD_SWINGS:])
        if at and at[-1] - at[0] <= 2 * STILL_PX:         # monsters walk about; this never moved
            x, y = at[len(at) // 2], look.mm[1]
            known = next((s for s in self._scenery if abs(s[0] - x) <= STILL_PX and abs(s[1] - y) <= 4), None)
            if known:
                known[2] = 9.9                            # again: only an HP bar counts there now
            else:
                self._scenery.append([x, y, SURE_MOB])
            print(f"  [brain] it never moved from x={x:.1f}: scenery that looks like a monster - "
                  "leaving it alone from now on")
        else:
            self._duds.append((look.mm[0], look.mm[1], look.t + DUD_OFF))
        self._no_effect = 0
        self.done(t, "swings do nothing")

    def fading(self, m, look):
        """Is this the picture of a monster that has just died? Not if its HP bar shows HP left
        (then it wasn't dead after all)."""
        mx, level = self.to_minimap_x(m.x, look.px, look.mm[0]), look.feet - 12 + self.slope_dy(m.x, look.px, look.mm)
        if not any(look.t < w + FADE_S and abs(mx - x) * self.n.scale < FADE_PX for x, w, _ in self.dead_spots):
            return False
        top = max(110, mob_height(m.name) + 45)
        return not any(b[3] > 0 for b in monster_bars(look.frame, (m.x - 30, level + 12 - top, m.x + 30, level + 22)))

    def reach_of(self, m=None):
        """Screen px between centres at which a swing hits."""
        if self.reach:
            return self.reach["far"] - self.reach_slack + (getattr(m, "w", 0) or 36) / 2
        if m is not None and self.shoots() and not self.clear_shot(m):
            return SLOPE_REACH
        return self.attack_range

    def shoots(self):
        """A class that hits from afar (a mage's bolt)? No weapon reaches this far."""
        return not self.reach and self.attack_range > 120

    def clear_shot(self, m):
        """A bolt flies level: on a slope it goes into the hill, or over a monster further down. Measured
        in Mushroom Garden (12-26): it hits one standing up to ~50 px higher than us, and one lower down
        only if it's tall enough (an Orange Mushroom 46 px lower yes, a snail 19 px lower no)."""
        px, mm = self._stand or (None, None)
        if px is None:
            return True
        up = -self.slope_dy(m.x, px, mm)
        return up <= SHOT_UP and up + min(64, mob_height(hunt.mob_key(m.name)) or 34) >= SHOT_LOW

    _stand = None         # (our screen x, our place on the minimap) in the last look

    def edges(self, cur):
        """(lowest, highest) minimap x we chase or loot to on this floor, or None."""
        span = self.explorer.home_span(cur)
        if span is not None:
            e = EDGE_STAY if self.c.vision.exact() else hunt.STAY_EDGE
        elif cur is not None:
            span, e = (cur.x0, cur.x1), EDGE
        else:
            return None
        return (span[0] + e, span[1] - e) if span[1] - span[0] > 2 * e else ((span[0] + span[1]) / 2,) * 2

    def on_floor(self, look):
        """The monsters we could hit from this floor without leaving it. This is the only place
        that decides it: a monster that isn't in here never stops a walk either."""
        ex, sc, px, mm, cur = self.explorer, self.n.scale, look.px, look.mm, look.cur
        lim = self.edges(cur)
        b = self.blocked if self.blocked and look.t < self.blocked[2] \
            and abs(mm[0] - self.blocked[1]) <= hunt.BLOCK_NEAR else None
        out, t = [], self.target
        for m in look.mobs:
            dy = self.slope_dy(m.x, px, mm)          # the floor's slope between us and it
            if abs(m.y - (look.feet - 12 + dy)) >= SAME_LEVEL:
                continue
            mx, r = mm[0] + (m.x - px) / sc, self.reach_of(m) / sc
            if t is not None and abs(mx - t["mx"]) * sc <= TRACK_PX:
                r += KEEP_SLACK
            plat = ex.graph.at(mx, mm[1] + dy / sc)
            near = abs(m.x - px) <= self.reach_of(m) + 10
            if not (cur is None or plat is cur or (plat is None and abs(m.x - px) < 120)
                    or ex.same_home(cur, plat) or (ex.on_home(cur) and ex.on_home(plat) and near)):
                continue
            if lim and not near and not (lim[0] - r <= mx <= lim[1] + r):
                continue                              # out past the floor's end: can't get at it
            if b and not near:
                sign = 1 if b[0] == "right" else -1
                if (mx - b[1]) * sign > r:
                    continue                          # we couldn't get any further that way
            out.append(m)
        return out

    def worth(self, look, level):
        """Which of them to fight, given where we're going. Everything on the floor - except on
        the way to a chosen floor (stay mode), and with "rotate fast" on a trip."""
        ex, cur, px, leaving = self.explorer, look.cur, look.px, False
        if getattr(ex, "stay_mode", False) and cur is not None:
            ex.ensure_home(cur)
            # (a death still waiting for its EXP message isn't a confirmed kill yet)
            kills, waiting = self.stats["kills"], self._unsure and self.kill_count() is not None
            busy = bool(level or waiting or kills != getattr(self, "_home_kills", kills))
            self._home_kills = kills
            leaving = ex.home_turn(cur, look.t, STAY_TURN, busy)
        off_home = look.off_home = ex.off_home(cur)
        if off_home:
            if not getattr(self, "_off_home_said", False):
                self._off_home_said, self._off_home_since = True, look.t
                print(f"[brain] off the chosen floors (platform {cur.id}) - going back, "
                      f"only fighting what's in the way")
            if look.t - self._off_home_since > OFF_HOME_FIGHT:
                look.off_go = True                    # a busy floor always has one: go now
                return []
        elif cur is not None:
            self._off_home_said = False
        trip = ex.target is not None and cur is not None and ex.target.id != cur.id
        if off_home or leaving or (trip and not getattr(self, "clear_mode", False) and len(level) < hunt.FIGHT_HERE_AT):
            hx = getattr(ex, "heading_x", None)
            ahead = (hx - look.mm[0]) * self.n.scale if hx is not None else None
            t = self.target

            def in_way(m):
                d = m.x - px
                if abs(d) <= self.reach_of(m) + 40:
                    return True
                if t is not None and abs(self.to_minimap_x(m.x, px, look.mm[0]) - t["mx"]) * self.n.scale <= TRACK_PX:
                    return True                       # (already fighting it: finish it)
                return ahead is not None and d * ahead > 0 and abs(d) <= abs(ahead) + 60
            return [m for m in level if in_way(m)]
        return level

    # ================================================================ before deciding
    def ready(self, look):
        """What comes before any decision: finding ourselves, dying, potions, resting, channel
        changes, buffs. False = it was dealt with (or there's nothing to decide on)."""
        now = look.t
        if self.no_game(look):
            return False
        if not look.ok:
            return self.lost_me(look)
        self._lost_at = None
        self.explorer.observe(look.mm)
        if look.cur is None and self.hanging(look):
            return False
        if look.cur is not None and self.off_rope_top(look):
            return False
        stop = self.watcher.check(look.frame, self.c.vision.minimap)
        if stop:
            raise LowHP(stop)
        self.note_players(look.frame, look.mm)
        if self.cc_reason():
            self.let_go()
            self._resting = True
            try:
                if self.channel_check():
                    return False
            finally:
                self._resting = False
        need = self.upkeep()
        if getattr(self.notes(), "mp_rest", False):
            self.notes().mp_rest = False
            if not need and self.skill_only and self.mp is not None and self.mp < MP_RESUME:
                need = "mp"
        if need:
            self.let_go()
            self._resting = True
            try:
                self.rest(self.hp, **({"for_mp": True} if need == "mp" else {}))
            finally:
                self._resting = False
            return False
        if not self._atk:
            self.buff_step()                          # (it waits for can_swing itself)
        elif self.timers and any(now >= self.timer_next.get(t["name"], 0.0) for t in self.timers):
            self.release_attack()                     # one is due: next look, between swings
        self.bookkeeping(look)
        return True

    def no_game(self, look):
        """No HP bar, no MP bar and no minimap: a loading screen - or the login screen after a
        lost connection. Press nothing; if it stays, stop and tell the player."""
        if self.hp is not None or self.mp is not None or find_minimap(look.frame) is not None:
            self._no_game_at = None
            return False
        if self._no_game_at is None:
            self._no_game_at = look.t
            self.let_go()
            print("[brain] no HP bar and no minimap on screen - pressing nothing until they're back")
        elif look.t - self._no_game_at > NO_GAME_STOP:
            alert.alert("The game isn't showing a character any more (disconnected?). The bot stopped.")
            raise LowHP("no HP bar and no minimap for "
                        f"{NO_GAME_STOP:.0f} s (disconnected, login screen?) - stopping")
        time.sleep(0.1)
        return True

    def lost_me(self, look):
        """The name tag or the minimap dot isn't readable. For a moment that's a damage number
        or scenery: hold still. Longer: move on by the minimap."""
        self._lost_at = getattr(self, "_lost_at", None) or look.t
        self._blind_at = look.t
        self.stop_moving()
        if look.t - self._lost_at < LOST_ME:
            time.sleep(0.03)
            return False
        self.let_go()
        if look.t - getattr(self, "_lost_log", 0) > 3:
            self._lost_log = look.t
            print(f"can't see the {'character on screen' if look.p is None else 'minimap dot'} (minimap pos "
                  f"{look.mm})" + (" - moving on by the minimap" if look.mm else " - waiting"))
        if look.mm is not None:
            self.explorer.observe(look.mm)
            self.travel(look)
        else:
            time.sleep(0.2)
        return False

    def hanging(self, look):
        """Not on any known floor: mid-air, or on a rope. True if it was dealt with."""
        ex, n = self.explorer, self.n
        if not getattr(ex, "stay_mode", False):
            self.let_go()
            return ex.get_off()
        if n.on_climbable(look.mm) is not None:
            # stay mode: mid-jump beside a rope looks like hanging on it. Let it land; only if
            # it really hangs there climb (it leads home) or jump off
            self.let_go()
            self.c.release_all()
            time.sleep(0.5)
            now = n.pos()
            rope = n.on_climbable(now) if now else None
            if rope is not None and ex.graph.at(*now) is None:
                home = [ex.graph.by_id[i] for i in ex.home_ids() if i in ex.graph.by_id]
                if any(abs(q.level_at(min(max(rope["x"], q.x0), q.x1)) - rope["top"]) <= 3
                       and q.x0 - 3 <= rope["x"] <= q.x1 + 3 for q in home):
                    n.get_off_climbable()
                    return True
                mid = (min(q.x0 for q in home) + max(q.x1 for q in home)) / 2 if home else now[0]
                print(f"[brain] hanging on the rope at x={rope['x']:.1f} - jumping off")
                n.leave_rope("left" if mid < now[0] else "right")
        return True

    def off_rope_top(self, look):
        """Hanging just under the top of a rope reads as standing on the floor there, but arrows and attacks do
        nothing (12-26: 113 s of swinging like that, after landing on the top of one with Down held). Told by the
        height; or, as that can be read wrong after a while, by getting nowhere with it: ROPE_STILL s on the same
        spot, swinging or an arrow held, and no kill. Up first, then a jump off it. True if it did something."""
        n, (x, y), s = self.n, look.mm, self._rope_spot
        if n.rope_top_at(look.mm) is None:
            self._rope_spot = None
            return False
        kills, swings, level = self.stats["kills"], self.stats["attacks"], look.cur.level_at(x)
        if s is None or abs(x - s.x) > 0.3 or kills != s.kills:
            s = self._rope_spot = SimpleNamespace(x=x, kills=kills, swings=swings, t=look.t, low=None, tries=0)
        s.low = (s.low or look.t) if n.hangs_under(look.mm, level) else None
        low = s.low is not None and look.t - s.low >= 0.2
        busy = swings - s.swings >= 3 or {"left", "right"} & set(self.c.held)
        if not low and not (busy and look.t - s.t >= ROPE_STILL):
            return False
        s.t, s.low, s.swings, s.tries = look.t, None, swings, s.tries + 1
        self.let_go()
        self.c.release_all()
        up = s.tries % 2 == 1 and n.climb_last_bit(level if low else None)
        if not up:
            n.leave_rope("right" if look.cur.x1 - x > x - look.cur.x0 else "left")
        print(f"  [brain] {'hanging under' if low else 'getting nowhere at'} the top of the rope at x={x:.1f} "
              f"(height {y - level:+.1f}) - {'Up' if up else 'jumped off it'}")
        self.stats["rope_tops"] = self.stats.get("rope_tops", 0) + 1
        return True

    _rope_spot = None

    def upkeep(self):
        """Potions (they stop nothing). Returns "hp" / "mp" when only a rest will do."""
        self.drink(self.hp, self.mp)
        hp, now = self.hp, time.time()
        pots = self.potion_key and now >= self.pots_out_until
        if hp is not None and ((not pots and hp < self.rest_at)
                               or (pots and 0 < hp < min(POT_FLOOR, 0.6 * self.hp_potion_at))):
            return "hp"
        if not self.skill_only or self.mp is None or self.mp >= MP_STOP:
            self._dry_since = None
            return None
        if self.mp_potion_key and now >= self.mp_pots_out_until:     # (drinking: a rest only if that doesn't help)
            self._dry_since = self._dry_since or now
            if now - self._dry_since < MP_DRINK:
                return None
        return "mp"

    _dry_since = None
    _pot_keys = None              # the potion keys that "out of potions" was found with

    def drink(self, hp, mp, press=None):
        """HP / MP potions when a bar is under its mark, and noticing when they've run out
        (HP not going up after POT_MISSES drinks with no hit in between)."""
        press = press or (lambda k: self.c.tap(k, after=0.0))
        with self._pot_lock:
            now = time.time()
            if (self.potion_key, self.mp_potion_key) != self._pot_keys:      # (another key picked: try that at once)
                self._pot_keys = (self.potion_key, self.mp_potion_key)
                self.pots_out_until = self.mp_pots_out_until = 0.0
                self._pot_miss, self._mp_pot_miss, self._pot_check, self._mp_pot_check = 0, 0, None, None
            pc = self._pot_check
            # (before the next one, 1.0 s on: at 1.2 s every new drink threw the check away, and it
            # went on drinking every second with nothing happening)
            if hp is not None and pc and now - pc[0] >= POT_SHOWS:
                self._pot_check = None
                if hp > pc[1] + 0.02:
                    self._pot_miss = 0
                elif getattr(self, "last_hurt", 0) < pc[0]:
                    self._pot_miss += 1
                if self._pot_miss >= POT_MISSES:
                    self._pot_miss, self.pots_out_until = 0, now + POT_RETRY
                    print(f"HP didn't go up after pressing '{self.potion_key}' {POT_MISSES} times - out of potions, or are "
                          f"they on another key in the game? Resting instead; trying again in {POT_RETRY // 60} min")
            if (hp is not None and 0 < hp < self.hp_potion_at and self.potion_key
                    and now >= self.pots_out_until and now > self.potion_ready):
                press(self.potion_key)
                self.potion_ready, self._pot_check = now + 1.0, (now, hp)
                print(f"HP {hp:.0%}: drinking potion")
            pc = self._mp_pot_check
            if mp is not None and pc and now - pc[0] >= POT_SHOWS:
                self._mp_pot_check = None
                self._mp_pot_miss = 0 if mp > pc[1] + 0.02 else self._mp_pot_miss + 1
                if self._mp_pot_miss >= POT_MISSES:
                    self._mp_pot_miss, self.mp_pots_out_until = 0, now + POT_RETRY
                    print(f"MP didn't go up after pressing '{self.mp_potion_key}' {POT_MISSES} times - out of MP potions, or "
                          f"are they on another key in the game? Trying again in {POT_RETRY // 60} min, or while resting")
            if (mp is not None and mp < self.mp_potion_at and self.mp_potion_key
                    and now >= self.mp_pots_out_until and now > self.mp_potion_ready):
                press(self.mp_potion_key)
                self.mp_potion_ready, self._mp_pot_check = now + 1.0, (now, mp)
                self.stats["mp_potions"] = self.stats.get("mp_potions", 0) + 1
                print(f"MP {mp:.0%}: drinking MP potion")

    def _guard_loop(self):
        """Ropes and jumps are done in one go (the loop doesn't look meanwhile): this watches
        HP and MP during them and drinks."""
        from controller import _send

        def press(key):
            _send(True, key)
            time.sleep(0.05)
            _send(False, key)
        while not self._guard_stop.wait(0.15):
            try:
                if (not self._committed or time.time() - self._last_look < 0.4
                        or self.c.stop_event.is_set() or not is_foreground(self.c.vision.hwnd)):
                    continue
                f = self.c.vision.frame()
                self.drink(hp_fraction(f), mp_fraction(f), press)
            except Exception as e:
                if not getattr(self, "_guard_err", False):
                    self._guard_err = True
                    print(f"[brain] watching HP during a climb failed: {e}")

    def bookkeeping(self, look):
        """What the map learns from a look."""
        f, mm, ex = look.frame, look.mm, self.explorer
        self.misread_check(f)
        look.plats = self.monster_platforms(look.mobs, look.px, look.feet, mm)
        ex.saw_monsters(look.plats)
        self.save_kill_frame_due(f)
        self.missed_check(f, look.mobs, look.t)
        plats = self.view["platforms"] = self.d.platforms(f)
        if getattr(self.d, "knows_climbables", False):
            self.view["ropes"] = self.d.climbables(f)
        ex.see_platforms(plats, look.p, mm, f.shape[1], f.shape[0],
                         enabled=getattr(self.d, "knows_platforms", False))
        ex.note_time(look.cur)

    # ================================================================ kills
    def kill_count(self):
        L = getattr(self, "loot", None)
        if L is None or not getattr(L, "ok", False) or getattr(L, "_ocr", None) is None:
            return None
        return L.exp_events

    def count_kills(self, look):
        """EXP messages come ~0.3-0.8 s after the death, often when we're on the next monster:
        credit each to the death that's waiting for one, else to the target."""
        n, now, t = self.kill_count(), look.t, self.target
        self._unsure = [d for d in self._unsure if now - d["dead"] < 2.5]
        credit = None
        if n is not None:
            new = n - self._exp_seen if self._exp_seen is not None else 0
            if new > 0:
                self._no_effect = 0
            self._exp_seen = n
            for _ in range(new):
                if self._unsure:
                    credit = self._unsure.pop(0)
                elif t is not None:
                    t["exp_in"] = now
                    credit = credit or t
        # (check_kill books the kill on self.target and clears it)
        self.target = credit
        if credit is None and getattr(self, "last_target_name", None) is None and self._unsure:
            self.last_target_name = self._unsure[-1]["name"]
        self.check_kill(self.exp, look.mm)
        self.target = t

    # ================================================================ deciding
    def decide(self, look):
        if self.unarmed():
            self.target = None
        t = self.pick(look)
        if t is not None:
            d = abs(self.offset(t, look))
            return SimpleNamespace(kind="fight", key=("fight", t["id"]), t=t,
                                   why=f"{t['name'].replace('_', ' ')} {d:.0f} px away, {t['why']}")
        if self._here_only:
            return SimpleNamespace(kind="travel", key=("travel",), why="nothing to fight on this floor")
        if not look.off_go and self.above(look):
            return SimpleNamespace(kind="above", key=("above",), why="a monster just above in reach")
        drop = self.pick_drop(look)
        if drop is not None:
            d = abs(drop["mx"] - look.mm[0]) * self.n.scale
            return SimpleNamespace(kind="loot", key=("loot", drop["id"]), drop=drop,
                                   why=f"a drop {d:.0f} px away, nothing to fight")
        return SimpleNamespace(kind="travel", key=("travel",), why="nothing to fight or pick up here")

    def offset(self, t, look=None, now=None, my=None):
        """Screen px from us to the target: at the look, or predicted for now."""
        sc = self.n.scale
        if look is not None:
            now, my = look.t, look.mm[0]
        v = max(-120.0, min(120.0, t.get("vx", 0.0)))
        return (t["mx"] - my) * sc + v * min(0.3, max(0.0, now - t["last"]))

    def pick(self, look):
        """The monster to go for: the one we're on until it's dead - unless another is in reach
        and it isn't, or another stands in the way. None: nothing worth fighting."""
        now, t = look.t, self.follow(look)
        px = look.px
        cands = sorted((m for m in look.fight if not self.fading(m, look)), key=lambda m: abs(m.x - px))
        if t is not None:
            dx = self.offset(t, look)
            gone = now - t["last"]
            r = t["reach"] + (HOLD_SLACK if self._atk else 0)
            if abs(dx) <= r and gone < 0.15:
                return t                               # in reach: hit it till it's dead
            for m in cands:
                if abs((m.x - px) - dx) <= TRACK_PX and gone < GONE_OTHER:
                    continue                           # (that's the one we're on)
                d = abs(m.x - px)
                if d <= self.reach_of(m):
                    why = "in reach"
                elif gone >= GONE_OTHER:
                    why = "the last one is gone"
                elif (now - t["since"] >= KEEP_TARGET and m.seen >= SURE_LOOKS
                        and (m.x - px) * dx > 0 and d + SWITCH_MARGIN < abs(dx)):
                    why = "in the way"
                else:
                    continue
                self.stats["switches"] = self.stats.get("switches", 0) + 1
                self.done(t, "switched")
                return self.start(m, look, why)
            return t
        for m in cands:
            if abs(m.x - px) <= self.reach_of(m):
                # several in reach: the side with more of them (they get hit together)
                side = [o for o in cands if abs(o.x - px) <= self.reach_of(o)]
                right = sum(1 for o in side if o.x > px)
                if len(side) > 1 and right * 2 != len(side):
                    m = next(o for o in side if (o.x > px) == (right * 2 > len(side)))
                return self.start(m, look, "in reach")
        for m in cands:
            if m.seen >= SURE_LOOKS:
                return self.start(m, look, "the nearest on this floor")
        return None

    def start(self, m, look, why):
        now = look.t
        self._tid = getattr(self, "_tid", 0) + 1
        # (mx, last, since, name, hit, swings: read by hunt.py's helpers too)
        self.target = {"id": self._tid, "mx": self.to_minimap_x(m.x, look.px, look.mm[0]), "last": now,
                       "since": now, "name": m.name, "vx": getattr(m, "vx", 0.0), "swings": 0, "why": why,
                       "reach": self.reach_of(m), "best": (now, abs(m.x - look.px)),
                       "gap": max(0.0, now - self._fight_end)}
        return self.target

    def follow(self, look):
        """Where the target is in this look, and whether it's dead: seen by the detector or by
        the HP bar over it = alive."""
        t, now = self.target, look.t
        if t is None:
            return None
        if self._no_effect >= DUD_SWINGS and self.kill_count() is not None:
            self.give_up_spot(t, look)
            return None
        px, feet, mm, sc = look.px, look.feet, look.mm, self.n.scale
        x = px + self.offset(t, look)
        level = feet - 12 + self.slope_dy(x, px, mm)
        near = [m for m in look.mobs if abs(m.y - level) < SAME_LEVEL + 10 and abs(m.x - x) <= TRACK_PX]
        if near:
            m = min(near, key=lambda m: abs(m.x - x))
            x = m.x
            t.update(mx=self.to_minimap_x(x, px, mm[0]), last=now, vx=getattr(m, "vx", 0.0),
                     reach=self.reach_of(m))
            if m in look.fight:
                t.pop("bad", None)
            elif now - t.setdefault("bad", now) > 0.3:
                self.done(t, "can't get at it from here")   # (another floor, past the end)
                return None
        top = max(110, mob_height(t["name"]) + 45)
        bars = monster_bars(look.frame, (x - TRACK_PX, level + 12 - top, x + TRACK_PX, level + 22))
        if bars:
            b = min(bars, key=lambda b: abs((b[0] + b[1]) / 2 - x))
            if b[3] < t.get("bar_left", 1.0) - 0.03:
                self._no_effect = 0                   # it's losing HP
            t["bar_seen"], t["bar_left"] = now, b[3]
            t["last"] = now
            if b[3] > 0.0:
                t.pop("empty", None)
            else:
                t.setdefault("empty", now)
            if not near:
                x = (b[0] + b[1]) / 2
                t.update(mx=self.to_minimap_x(x, px, mm[0]), vx=0.0)
        self.view["target"] = (x, level)
        gone, exp = now - t["last"], "exp_in" in t
        blind = self.kill_count() is None               # can't read EXP messages: by sight alone
        empty = now - t["empty"] if "empty" in t else 0.0
        others = any(abs(m.x - x) > TRACK_PX for m in look.fight)
        if (empty >= EMPTY_FOR and (exp or blind or others)) or empty >= EMPTY_SURE:
            self.done(t, "dead", exp)               # (with others about, don't wait for the
            return None                               # message: if it lives, its bar says so)
        if gone > GONE_EXP and exp:
            self.done(t, "dead", True)
            return None
        if gone > GONE_AFTER:
            if t.get("swings"):
                self.done(t, "dead", exp)
            else:
                self.done(t, "lost sight of it")
                if now - getattr(self, "_blind_at", 0.0) > gone + 0.5:    # (not if we were the ones
                    self.lost_unhit(t, mm, now, look.frame)               # who couldn't see)
            return None
        if now - t["since"] > FIGHT_MAX:
            self.blocked = ("right" if t["mx"] > mm[0] else "left", mm[0], now + BLOCK_S)
            self.done(t, f"{FIGHT_MAX:.0f} s without a kill")
            return None
        return t

    def done(self, t, why, exp=False):
        """This target is over: book it and log it."""
        now = time.time()
        if why == "dead":
            t["dead"] = now
            self.dead_spots.append((t["mx"], max(t.get("empty", t["last"]), now - FADE_S + 0.3), bool(exp)))
            self.last_target_name = t["name"]
            if not exp:
                self._unsure.append(t)
        if t["swings"]:
            self._fight_end = now
        if t["swings"] or why not in ("switched",):
            first = f", first swing at {t['first'] - t['since']:.1f}s" if t.get("first") else ""
            gap = f", {t['gap']:.1f}s after the last fight" if t["gap"] < 5 else ""
            print(f"  [brain] {t['name'].replace('_', ' ')}: {t['swings']} swing(s), {why}"
                  + (" (EXP message seen)" if why == "dead" and exp else "")
                  + f" [{now - t['since']:.1f}s{first}{gap}]")
        if self.target is t:
            self.target = None

    def above(self, look):
        """A monster a step or ledge above, in reach of a (jump) swing from here. Once we're at
        it, a look that misses it or finds it just past a limit doesn't end it: it went swing up,
        go for a drop, swing up, go for a drop... 4 times in 1.5 s."""
        if look.t < (getattr(self, "above_off", 0) or 0) or self.unarmed():
            return False
        on = self.act is not None and self.act.kind == "above"
        near = False
        for m in look.mobs:
            up = (look.feet - 12 + self.slope_dy(m.x, look.px, look.mm)) - m.y
            d = abs(m.x - look.px) - self.attack_range - 5
            if SAME_LEVEL <= up <= JUMP_HIT_UP and d <= 0 and (on or m.seen >= SURE_LOOKS):
                self._above_ok = look.t
                return True
            near = near or (SAME_LEVEL - 8 <= up <= JUMP_HIT_UP + 8 and d <= HOLD_SLACK)
        return on and look.t - self._above_ok < (ABOVE_NEAR if near else ABOVE_LOST)

    def above_useless(self, look):
        """True once a few swings up have hit nothing. A hit monster shows an HP bar."""
        if self._above_n and look.t - self._above_at > 20:
            self._above_n = 0
        reach = self.attack_range + 5 + HOLD_SLACK
        for m in look.mobs:
            up = (look.feet - 12 + self.slope_dy(m.x, look.px, look.mm)) - m.y
            if SAME_LEVEL <= up <= JUMP_HIT_UP and abs(m.x - look.px) <= reach:
                top = max(110, mob_height(m.name) + 45)
                if monster_bars(look.frame, (m.x - TRACK_PX, m.y + 12 - top, m.x + TRACK_PX, m.y + 22)):
                    self._above_n, self._above_wait = 0, 15.0        # they land: carry on
                    return False
        if self._above_n < ABOVE_TRIES or look.t - self._above_at < 0.6:
            return False
        print(f"  [brain] {self._above_n} swings up at monsters above hit nothing - leaving them for "
              f"{self._above_wait:.0f} s")
        self.above_off, self.above_since, self._above_n = look.t + self._above_wait, None, 0
        self._above_wait = min(120.0, self._above_wait * 2)
        return True

    def pick_drop(self, look):
        """The drop to walk to: the one we're after, else the nearest on our own floor."""
        now, px, mm, cur = look.t, look.px, look.mm, look.cur
        if cur is None or look.off_home:
            self._drop = None
            return None
        self.item_ignore = [(x, w) for x, w in getattr(self, "item_ignore", []) if w > now]
        lim, seen, d = self.edges(cur), [], self._drop
        for it in look.items:
            mx = self.to_minimap_x(it.x, px, mm[0])
            keep = KEEP_SLACK if d is not None and abs(mx - d["mx"]) < 1.0 else 0.0
            if (abs(it.y - (look.feet - 10 + self.slope_dy(it.x, px, mm))) > 28 + 8 * (keep > 0)
                    or abs(it.x - px) > LOOT_RANGE + keep * 60):
                continue
            # (not past the limit: a drop right on the floor's end walked us off it - live, 12-24)
            if not (lim[0] - keep <= mx <= lim[1] + keep) or any(abs(mx - x) < 1.5 for x, _ in self.item_ignore):
                continue
            seen.append(mx)
        if d is not None:
            same = [x for x in seen if abs(x - d["mx"]) < 1.0]
            if same:
                d.update(mx=min(same, key=lambda x: abs(x - d["mx"])), last=now)
            if now - d["last"] > 0.3:
                if d["taps"]:
                    self.stats["items_seen_picked"] = self.stats.get("items_seen_picked", 0) + 1
                    self._changes.clear()             # (got something done)
                elif abs(d["mx"] - mm[0]) * self.n.scale > 60:
                    # gone before we got there. Once can be a missed look; the same spot twice is
                    # something that only looks like a drop from afar - it turned back for one
                    # every 2 s, seeing it from 320 px and losing it on the way (live, 12-24)
                    self._ghosts = [(x, w) for x, w in self._ghosts if now - w < 60]
                    if any(abs(x - d["mx"]) < 2.0 for x, _ in self._ghosts):
                        self.item_ignore.append((d["mx"], now + 60))
                        seen = [x for x in seen if abs(x - d["mx"]) >= 1.5]
                    self._ghosts.append((d["mx"], now))
                self._drop = d = None                 # picked up (or gone)
            elif now - d["since"] > d["limit"] or d["taps"] >= LOOT_TAPS:
                self.item_ignore.append((d["mx"], now + 20))
                seen = [x for x in seen if abs(x - d["mx"]) >= 1.5]
                self._drop = d = None
        if d is None and seen:
            mx = min(seen, key=lambda x: abs(x - mm[0]))
            walk = abs(mx - mm[0]) * self.n.scale / WALK_PX_S
            self._tid = getattr(self, "_tid", 0) + 1
            d = self._drop = {"id": self._tid, "mx": mx, "since": now, "last": now, "taps": 0, "limit": LOOT_SPARE + 1.5 * walk}
        return d

    # ================================================================ noting what we decided
    def note(self, act, look):
        """Log every change of mind with its reason, and break up going back and forth."""
        old, self.act = self.act, act
        if old is not None and old.key == act.key:
            return
        self._changes.append((look.t, act.key, act.why, self.stats["attacks"]))
        if old is None or old.kind != act.kind or act.kind == "fight":
            print(f"  [brain] {act.kind}: {act.why}")
        self.set_intent({"fight": f"fighting a {act.why}", "above": "attacking a monster above",
                         "loot": "picking up a drop"}.get(act.kind, "exploring"))
        self.flip_flop(act, look)

    def flip_flop(self, act, look):
        last = list(self._changes)[-5:]
        kinds = [k if k[0] != "fight" else ("fight",) for _, k, _, _ in last]
        if (len(last) < 5 or look.t - last[0][0] > FLIP_WINDOW or last[-1][3] != last[0][3]
                or len(set(kinds)) != 2 or any(a == b for a, b in zip(kinds, kinds[1:]))):
            return
        self.stats["flip_flops"] = self.stats.get("flip_flops", 0) + 1
        print(f"[brain] going back and forth without doing anything ({' > '.join(k[0] for k in kinds)} in "
              f"{look.t - last[0][0]:.1f} s; reasons: {last[-2][2]} / {last[-1][2]}) - leaving that one alone")
        self._changes.clear()
        if self._drop is not None:
            self.item_ignore.append((self._drop["mx"], look.t + 20))
            self._drop = None
        if ("above",) in kinds:
            self.above_off, self.above_since = look.t + 15, None
        t = self.target
        if t is not None:
            self.blocked = ("right" if t["mx"] > look.mm[0] else "left", look.mm[0], look.t + BLOCK_S)
            self.done(t, "back and forth")

    # ================================================================ doing
    def do(self, act, look):
        if act.kind == "fight":
            if not self.aoe(look):
                self.fight_step(act.t, self.offset(act.t, look), look.mm[0], look)
        elif act.kind == "above":
            self.release_attack()
            if self.above_useless(look):
                self.travel(look)
                return
            swings = self.stats["attacks"]
            hit = self.hit_above(look.mobs, look.fight, None, look.px, look.feet, look.mm, look.t)
            if self.stats["attacks"] > swings:
                self._above_n, self._above_at = self._above_n + 1, look.t
            if not hit:
                if look.t < (getattr(self, "above_off", 0) or 0):
                    self.travel(look)              # (given up on it)
                else:
                    self.stop_moving()             # a step out of reach for a moment: wait for it
        elif act.kind == "loot":
            self.release_attack()
            self.loot_walk(act.drop, look.mm[0])
        else:
            self.travel(look)

    def let_go(self):
        self.release_attack()
        self.stop_moving()

    def release_attack(self):
        if self._atk:
            self.c.up(self._atk)
            self._atk = None
            # hold_swing() locks other swings out for 10 s while its key is down: unlock
            self.c.swing_ready = time.time() + 0.1
            self._swing_till = time.time() + SWING_LEFT

    # The game ignores the arrows while a swing is playing. Letting go of attack and tapping the
    # arrow 0.1 s later looked like turning round, but wasn't: it swung the wrong way 10 times in a
    # row with the snail hitting it from behind (12-24). So an arrow pressed during a swing is held
    # until we've really moved that way.
    def walk(self, direction):
        now = time.time()
        if self.held != direction:
            self._held_at = now
        if self.facing != direction:
            busy = now < max(self._swing_till, getattr(self.c, "last_attack", 0.0) + SWING_LEFT)
            self._doubt = (direction, self.x_now()) if busy else None
        super().walk(direction)

    def x_now(self):
        """Our minimap x right now if it's exact, else None."""
        p = self.c.vision.player_ahead(0.0) if self.c.vision.exact() else None
        return p[0] if p else None

    def turned(self, d):
        """With the arrow held: have we really turned to d?"""
        if self._doubt is None or self._doubt[0] != d:
            return True
        x0, x, now = self._doubt[1], self.x_now(), time.time()
        moved = x is not None and x0 is not None and (x - x0) * (1 if d == "right" else -1) * self.n.scale >= TURN_PX
        if self.held == d and (moved or now >= max(self._swing_till, self._held_at) + 0.04):
            self._doubt = None
            return True
        return False

    def slide(self):
        return self.c.slide_s * WALK_PX_S if getattr(self.c, "slide_s", None) else SLIDE_PX

    def in_reach(self, t, dx):
        """Would a swing pressed now land? Allows for our slide and for the monster's walk until
        the blow comes down (one coming at us walks into it)."""
        toward = -t.get("vx", 0.0) * (1 if dx > 0 else -1)          # + = it's coming
        toward = max(-120.0, min(120.0, toward))
        if self._atk:
            if abs(dx) <= t["reach"]:
                t["far"] = None
            elif t.get("far") is None:
                t["far"] = time.time()
            # a little past reach is fine for the swing that's already going - not for good: it
            # stood 66 px from a snail with a reach of 50 and swung 8 times at nothing (live, 12-24)
            return abs(dx) <= t["reach"] + HOLD_SLACK and (t["far"] is None or time.time() - t["far"] < FAR_FOR)
        t["far"] = None
        if self.held:
            return abs(dx) - self.slide() - toward * HIT_AT <= t["reach"] - 4
        return abs(dx) - max(0.0, toward) * HIT_AT <= t["reach"]

    def fight_step(self, t, dx, my, look=None):
        """One moment of a fight: swing if it lands, else walk at it. From a look (10 a second)
        and, between looks, from the exact position."""
        d = "right" if dx > 0 else "left"
        if self.in_reach(t, dx):
            self.swing_at(t, d, abs(dx))
            return
        self.release_attack()
        now = time.time()
        if look is not None:                          # (progress is judged once a look)
            if abs(dx) < t["best"][1] - 6:
                t["best"] = (now, abs(dx))
            elif now - t["best"][0] > NOT_CLOSING:
                self.blocked = (d, my, now + BLOCK_S)
                self.stop_moving()
                self.done(t, "not getting any closer - leaving it")
                return
        lim = self.edges(getattr(self, "_here_plat", None))
        if lim and (my >= lim[1] if d == "right" else my <= lim[0]):
            self.stop_moving()                        # the floor's end: it can come to us
            if self.facing != d and self.c.can_swing() and now >= self._swing_till:
                self.c.face(d)
                self.facing, self._doubt = d, None
            return
        self.walk(d)

    def swing_at(self, t, d, dist):
        """Hold the attack key (between() keeps sending it): each swing starts as the last one
        ends. It stays down from one monster to the next while they're on the same side."""
        now = time.time()
        if self._no_dmg >= TURN_AGAIN and dist > 12:
            self.facing, self._doubt, self._no_dmg = None, None, 0     # facing the wrong way after all?
        turn = (self.facing != d or self._doubt is not None) and (dist > 12 or self.facing is None)
        if turn and (self._atk or now < self._swing_till):
            self.release_attack()
            self.walk(d)
            if not self.turned(d):
                return                                # (between looks: asked again every 10 ms)
            turn = False
        self.stop_moving()
        plain = self.mob_rule(t["name"]) == "attack"
        if self._atk:
            out_of_mp = (self._atk == self.c.keys.get("skill") and self.c.mp is not None
                         and self.c.mp <= SKILL_MP)
            # (and back from the plain attack once there's MP again)
            again = (self._atk != self.c.keys.get("skill") and self.c.keys.get("skill") and not plain
                     and not getattr(self.c, "skill_off", False)
                     and self.c.mp is not None and self.c.mp > SKILL_MP + 0.04)
            if turn or plain != self._atk_plain or out_of_mp or again:
                self.release_attack()
        if not self._atk:
            if not self.c.can_swing():
                return
            if turn:
                self.c.face(d)
                self.facing, self._doubt = d, None
            self.attack_with(t["name"])
            self._atk, self._atk_plain = self.c.hold_swing(), plain
            now = time.time()
            self._atk_at = 0.0                        # (counted just below; "now - SWING_EVERY" rounds
                                                      # to a hair less at times: swing not counted)
        if now - self._atk_at >= SWING_EVERY:
            self._atk_at = now
            self.stats["attacks"] += 1
            t["swings"] += 1
            self._no_effect += 1
            self._no_dmg += 1
            self._dud_at = self._dud_at[-DUD_SWINGS:] + [t["mx"]]
            t.setdefault("first", now)
        t["hit"] = now
        t["best"] = (now, 1e9)                        # (the next chase starts afresh)

    def aoe(self, look):
        """Enough monsters bunched together: the AoE skill instead."""
        if (not self.c.keys.get("aoe") or getattr(self, "aoe_off", False)
                or (self.mp is not None and self.mp < AOE_MP_MIN)
                or len(self.aoe_group(look.fight, look.px)[1]) < max(2, int(self.aoe_count or 4))):
            return False
        self.release_attack()
        return self.aoe_step(look.fight, look.px, look.mm, look.t)

    def loot_walk(self, drop, my):
        dx = (drop["mx"] - my) * self.n.scale
        if abs(dx) > 14 + (self.slide() if self.held else 0):
            self.c.loot_fast_until = time.time() + 0.6    # (pickup is tapped while walking, too)
            self.walk("right" if dx > 0 else "left")
            return
        self.stop_moving()
        if time.time() - drop.get("tap", 0.0) > 0.15:
            self.c.pickup()
            drop["taps"] += 1
            drop["tap"] = time.time()

    def travel(self, look):
        """Nothing to do here: the explorer's next step. Its walks ask on_walk() all along."""
        self.let_go()
        t = self.explorer.target
        self.set_intent(f"exploring - heading to platform {t.id}" if t is not None else "exploring")
        self._committed, self._walk_dir = True, None
        try:
            self.explorer.step(getattr(look, "plats", set()), frame=look.frame, player_screen=look.p)
        finally:
            self._committed = False
        self.facing = self._walk_dir                  # (known if a look stopped the walk)

    def between(self, until):
        """The fast half: until the next look is due, let go of the arrow or swing at the right
        moment, from the exact position (between looks we walk ~12 px)."""
        while True:
            now = time.time()
            if self._atk and self._atk in self.c.held:
                self.c.keep_swinging(self._atk)
            if now >= until:
                return
            act = self.act
            if self.held and act is not None and act.kind in ("fight", "loot"):
                pos = self.c.vision.player_ahead(0.0) if self.c.vision.exact() else None
                if pos is not None:
                    if act.kind == "loot":
                        if self._drop is not None:
                            self.loot_walk(self._drop, pos[0])
                    elif self.target is act.t:
                        self.fight_step(act.t, self.offset(act.t, now=now, my=pos[0]), pos[0])
            time.sleep(min(0.01, max(0.001, until - now)))

    # ================================================================ asked while moving
    def on_walk(self, pos, direction):
        """The explorer is walking with the arrow held: look, and stop it only if the decision
        is something else than walking on. That look is then acted on straight away."""
        if self.c.stop_event.is_set():
            return True
        if self._parking:
            return False                              # (stopping for monsters restarted it 5x a second)
        try:
            look = self.sense(self.c.vision.frame())
            need = self.upkeep()
            if self._resting:
                return False                          # on the way to a rest spot: just get there
            if need:
                return True
            if not look.ok or look.off_go or look.cur is None:
                return False
            act = self.decide(look)
        except LowHP:
            raise
        except Exception as e:
            print(f"  (look while walking failed: {type(e).__name__}: {e})")
            return False
        if act.kind == "travel":
            return False
        look.plats = set()
        self._carry, self._walk_dir = look, direction
        return True

    def on_rope(self):
        """Between tries at grabbing a rope: fight what's at us first - at most 3 times in 40 s
        (one it can't get at mustn't keep it off the rope for good)."""
        now = time.time()
        if now < getattr(self, "_rope_look_next", 0) or self.c.stop_event.is_set() or self._resting or self._parking:
            return False
        self._rope_look_next = now + 0.25
        self._rope_aborts = [w for w in getattr(self, "_rope_aborts", []) if now - w < 40]
        if len(self._rope_aborts) >= 3:
            return False
        look = self.sense(self.c.vision.frame())
        if not look.ok or not any(abs(m.x - look.px) <= self.reach_of(m) + 40 for m in look.fight):
            return False
        self._rope_aborts.append(now)
        self.stats["rope_fights"] = self.stats.get("rope_fights", 0) + 1
        return True



