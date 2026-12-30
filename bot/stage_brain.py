"""The hunting loop (brain.py) run for an errand on one map:

    MapBrain      trips: the fights on the way to a portal, a floor or an NPC. Whoever leads the way
                  (travel.py, get21.Run.goto) asks in_the_way() while it walks, and calls
                  fight_off() when the answer is yes
    StageBrain    Get to 21: training until a stage is done (hunt), and resting (rest) - with the
                  stage's potions, skill and monster rules, reviving in town after a death

Same eyes and same decisions as the main hunt; only what counts as worth fighting differs.
"""
import contextlib
import time

import brain
import hunt
import weapon_reach
from capture import hp_fraction


STRONG_NEAR = (45, 25)  # minimap px (across, up or down) from where a strong monster spawns
REST_DASH = 40          # minimap px to the rest ledge: this close, walk there without fighting
REST_FIGHT = 8.0          # s at most on what comes up to us while resting, before looking again


class MapBrain(brain.Brain):
    within = 160          # screen px: on a trip, monsters this close on our floor are fought

    def __init__(self, c, n, e, detector, helpers=False):
        super().__init__(controller=c, nav=n, explorer=e, detector=detector, helpers=helpers)
        self.trip = self._here_only = not helpers     # a trip: no loot, no floors, only what's in the way
        self.going = None                             # +1 / -1: the way we're walking
        self.look_often()

    def worth(self, look, level):
        if not self.trip:
            return super().worth(look, level)
        look.off_home, t, sc = False, self.target, self.n.scale

        def near(m):
            d = m.x - look.px
            if abs(d) <= self.reach_of(m) + 10:
                return True
            if t is not None and abs(self.to_minimap_x(m.x, look.px, look.mm[0]) - t["mx"]) * sc <= brain.TRACK_PX:
                return True                           # (already fighting it: finish it)
            return abs(d) <= self.within and (self.going is None or d * self.going > 0)
        return [m for m in level if near(m)]

    def matched_drops(self, items, *a):
        return items if self.trip else super().matched_drops(items, *a)

    def in_the_way(self, direction):
        """One look while walking (the arrow stays held): anything to stop and fight for?"""
        self.going = 1 if direction == "right" else -1
        self.target = self.act = None                 # (not the last fight's, out of sight by now)
        try:
            look = self.sense(self.c.vision.frame())
            self.drink(self.hp, self.mp)
            if not look.ok or self.decide(look).kind != "fight":
                return False
            self._carry = look                        # (fight_off starts from it)
            return True
        finally:
            self.going = None


class StageBrain(MapBrain):
    def __init__(self, run, n, e, hunting=True):
        self.stage = run                              # get21.Run
        super().__init__(run.c, n, e, run.det, helpers=hunting)
        import get21
        self.g21 = get21
        if self.popups is not None:                   # (get21.run() watches for pop-ups itself)
            self.popups.close()
            self.popups = None
        # not the profile's reach: that one is for the main character's weapon. The shortest
        # starter weapon's hit box (it used a fixed 45 px between centres, though a swing lands
        # from ~80: snails were let come right up to us - 26 hits taken for 20 kills, 12-24)
        far = weapon_reach.reach("swordOS")
        self.weapon = (far["far"] + 4 if far else hunt.ATTACK_RANGE), far
        self.rest_to = get21.REST_TO
        self.chair_key()
        self._settings_at = self._dead_since = self._strong_at = self._dry_since = None
        self._dash = False
        self.rest_at, self.quit_at = get21.rest_at(), get21.quit_at()
        self._lost_since = None
        self.settings()

    def chair_key(self):
        """Pio's chair comes at CHAIR_STAGE: no chair key before (just stand). The stages share one
        controller, so the key is put back after it - it stayed off until a restart."""
        r, key = self.stage, self.c.keys.get("chair")
        if self.g21.load_finished() < self.g21.CHAIR_STAGE:
            r.chair_later = key or getattr(r, "chair_later", None)
            self.c.keys = {**self.c.keys, "chair": ""}
        elif not key and getattr(r, "chair_later", None):
            self.c.keys = {**self.c.keys, "chair": r.chair_later}

    # ---- the stage's settings ------------------------------------------------------------------
    def settings(self):
        """Potions, skill and monster rules: the app profile's where the stage uses it (changes
        in the app apply within 2 s), else none."""
        now, r = time.time(), self.stage
        if self._settings_at is not None and now - self._settings_at < 2.0:
            return
        self._settings_at = now
        if r.use_profile:
            self.g21.apply_profile(r)
        own = self.c.keys.get("potion")               # (--potion=KEY on the command line)
        self.potion_key, at = r.hp_pot or ((own, self.g21.DRINK_AT) if own else (None, None))
        self.hp_potion_at = at or self.hp_potion_at
        self.mp_potion_key, at = r.mp_pot or (None, None)
        self.mp_potion_at = at or self.mp_potion_at
        self.c.keys["skill"], self.mob_rules = r.skill or "", r.mob_rules
        # a mage: the skill from afar, and a rest when MP runs out. (skill_off: the key does nothing)
        spell = None if getattr(self.c, "skill_off", False) else getattr(r, "spell_range", None)
        self.attack_range, self.reach = (spell, None) if spell else self.weapon
        self.skill_only = bool(spell)

    def sense(self, frame):
        self.settings()
        look = super().sense(frame)
        level = getattr(self.stage, "level", None)
        strong = any(self.g21.strong_now(m.name, level) for m in getattr(look, "fight", None) or ())
        # the careful numbers of a map with Orange Mushrooms only count where they live: among the
        # snails below it sat down at 64% every minute (12-24)
        near = strong or self.strong_near(look)
        self.rest_at = self.g21.STRONG_REST_AT if near else min(self.g21.rest_at(), self.g21.REST_AT)
        self.quit_at = self.g21.STRONG_QUIT if near else min(self.g21.quit_at(), self.g21.QUIT_AT)
        return look

    def strong_near(self, look):
        """One of STRONG_MOBS in sight, or where they spawn within STRONG_NEAR minimap px."""
        if any(m.name in self.g21.STRONG_MOBS for m in look.mobs):
            return True
        if self._strong_at is None:
            tf = self.n.wz_tf
            self._strong_at = [(tf.x(s["x"]), tf.y(s["y"])) for s in (self.n.wz or {}).get("spawns", ())
                               if s.get("name", "").lower().replace(" ", "_") in self.g21.STRONG_MOBS]
        return look.mm is not None and any(abs(x - look.mm[0]) <= STRONG_NEAR[0] and abs(y - look.mm[1]) <= STRONG_NEAR[1]
                                           for x, y in self._strong_at)

    def upkeep(self):
        need = super().upkeep()
        if need == "hp" and self._atk and not self.potion_key and self.hp >= self.quit_at:
            return None                               # mid-fight and not that low: finish it first
        return need

    # ---- dying: revive in town, start over from reading the map ------------------------------------
    def check_alive(self, frame, hp):
        """Raises get21.Died once it has revived us."""
        if hp is not None and hp >= 0.05:
            self._dead_since = None
            return
        self.g21.check_dead(self.stage, frame)
        self._dead_since = self._dead_since or time.time()

    def ready(self, look):
        self.check_alive(look.frame, self.hp)
        if self.hp == 0 and time.time() - self._dead_since < 20:
            self.let_go()                             # (dead, the "You have died" box isn't up yet)
            time.sleep(0.2)
            return False
        return super().ready(look)

    def lost_me(self, look):
        # found by its name tag: a railing or a bush can hide that (moving on helps), and a new
        # character's tag may have been cut badly - learn it again if it stays lost
        if look.p is None:
            self._lost_since = self._lost_since or look.t
            if look.t - self._lost_since > self.g21.UNSEEN_RELEARN:
                self._lost_since = look.t
                self.d.use_character(look.frame, log=lambda *a: None)
        else:
            self._lost_since = None
        return super().lost_me(look)

    # ---- resting -------------------------------------------------------------------------------------
    def notes(self):
        return self.stage                             # (after a pause a stage starts over, with a new brain)

    def rest(self, hp, here=False, **k):
        """here: we're on a safe spot already (get21.run_for_safety)."""
        self.let_go()
        self._resting, trip, self.trip = True, self.trip, False
        try:
            if here or (hp is not None and hp < self.g21.REST_HERE_BELOW and self.alone()):
                print(f"[get21] HP {hp:.0%} - resting right here" + ("" if here else ": too low to walk anywhere"))
                if self.rest_here() == "done":
                    return
            super().rest(hp, **k)
        except hunt.LowHP as e:                       # (it stops the main bot; a stage carries on)
            if self.map_changed_stop:
                raise self.g21.MapChanged(str(e))
            print(f"[get21] {e}")
        finally:
            self._resting, self.trip = False, trip
            self.let_go()

    # A Beginner without potions can't outrun or sit out a floor of snails: walking past them to the
    # rest spot, or backing away from one at low HP, costs a touch every 1-2 s; killing it costs
    # half a touch. (Simulated on A Split Road, 12-24: set off at 45%, got there at 21%, backed away
    # from one monster until dead.) So: hit what's in the way and what comes up to us, no further.
    # Unless the ledge is close: then straight there. A few seconds' walk is a touch or two, the
    # fights on it were three Orange Mushrooms at 20% HP a touch, 3 px from the ledge: dead
    # (The Field West of Amherst, 12-24).
    def rest_picked(self, cur, spot):
        px, at = 0.0, self.n.pos()
        at = at[0] if at else (cur.x0 + cur.x1) / 2
        for _, (kind, x) in self.explorer.plan(cur, spot) or []:
            px, at = px + abs(x - at) + self.g21.LEDGE_COST.get(kind, 4), x
        self._dash = px <= REST_DASH or self.rest_for_mp     # (a mage without MP: nothing to fight with)

    def on_walk(self, pos, direction):
        if not self._resting or self._parking:
            return super().on_walk(pos, direction)
        if self._dash:
            return False
        with self.only_near(self.g21.Get21Fighter.LIGHT_REACH):
            return self.in_the_way(direction)

    def rest_trip_check(self):
        if self._carry is not None:                   # on_walk stopped for a monster
            with self.only_near(self.g21.Get21Fighter.LIGHT_REACH):
                self.fight_off(REST_FIGHT)
        frame = self.c.vision.frame()
        hp = hp_fraction(frame)
        self.check_alive(frame, hp)
        self.trip_aborted = hp is not None and hp < hunt.TRIP_ABORT_MIN and not self._dash
        self.trip_abort_why = "" if hp is None else f"HP {hp:.0%}"
        return self.trip_aborted

    def clear_platform(self, rest_on, budget=REST_FIGHT, min_hp=0.0):
        with self.only_near(MapBrain.within):
            return super().clear_platform(rest_on, budget=REST_FIGHT, min_hp=0.0)

    def retreat(self, mobs, px):
        self.clear_platform(None)

    @contextlib.contextmanager
    def only_near(self, px):
        keep = self.trip, self.within
        self.trip, self.within = True, px
        try:
            yield
        finally:
            self.trip, self.within = keep

    def alone(self):
        frame = self.c.vision.frame()
        p = self.d.player(frame)
        return p is not None and not any(
            abs(m.x - p[0]) < 350 and abs(m.y + m.h / 2 - p[1]) < 120
            for m in self.d.monsters(frame) if not hunt.looks_like_loot(m))

    # ---- training ------------------------------------------------------------------------------------
    def hunt(self, until, timeout=None, check_every=5.0, mobs_only=None, on_round=None):
        """Hunt here in rounds: every floor monsters spawn on, nearest first, each cleared and
        walked end to end - everything met on the way fought too. until() is asked every
        check_every s, between fights. mobs_only: only the floors where these spawn (game-data
        names). on_round(self): after each round. True once until() says so, False on timeout,
        Stop or a hunt that can't go on. No timeout unless given: a limit of an hour ended a hunt at
        level 11 and left the character among the monsters with nobody drinking or reviving (12-28)."""
        r, ex, log = self.stage, self.explorer, self.stage.log
        floors = self.spawn_floors(mobs_only)
        if not floors:
            log("[get21] no monster spawns " + (f"for {sorted(mobs_only)} " if mobs_only else "") +
                "on this map in the game data - nothing to hunt")
            return False
        log(f"[get21] hunting on the floors " + (f"{sorted(mobs_only)} spawn on" if mobs_only else
                                                 "monsters spawn on") + f": {sorted(floors)}")
        ex.stay_mode = ex.lap_mode = False
        ex.clear_mode = self.clear_mode = True
        ex.start_rounds(floors)
        self._until, self._on_round, self._finished = until, on_round, False
        self._wanted = {n.lower().replace(" ", "_") for n in mobs_only or ()}
        self._went, ex.retry_failed = {}, bool(mobs_only)
        r.reader = self.g21.QuestReader()
        end, ask, said = time.time() + (timeout or float("inf")), 0.0, time.time()
        gaps, was = [], None                          # s between looks while fighting, for the log
        self.begin()
        try:
            while time.time() < end and not r.stopped():
                now, busy = time.time(), self.act is not None and self.act.kind in ("fight", "above")
                if busy and was is not None:
                    gaps.append(now - was)
                was = now if busy else None
                if now >= ask + (2 * check_every if busy else 0):
                    keys = set(self.c.held)
                    if until():
                        return True
                    if set(self.c.held) != keys:              # (it opened a window: start afresh)
                        self.let_go()
                    ask = time.time() + check_every
                    if now - said > 60:
                        said = now
                        log(f"  [get21] hunting: {self.stats['kills']} kills, {self.stats['attacks']} swings, "
                            f"HP {'?' if self.hp is None else f'{self.hp:.0%}'}{r.quest_line()}" +
                            (f" | fighting: {len(gaps) / sum(gaps):.1f} looks/s, longest wait {max(gaps):.2f} s"
                             if gaps and sum(gaps) > 0 else ""))
                        gaps = []
                if self.n.map_changed():
                    raise self.g21.MapChanged("the map changed")
                self.tick()
                if self._finished:
                    return True
                self.watchdog()
            return False
        except hunt.LowHP as e:
            log(f"[get21] {e}")
            return False
        finally:
            ex.retry_failed = False
            r.reader.stop()
            r.reader = None
            self.end()
            self.close()

    def wanted_floor(self, look):
        """The floor a monster we came for stands on, in sight but not on ours. (12-24: with an
        Orange Mushroom one step up in plain sight it changed channel, its round being over.)"""
        here, sc = look.cur.id if look.cur is not None else None, self.n.scale
        if not self._wanted or not look.ok or not sc:
            return None
        for m in sorted(look.mobs, key=lambda m: abs(m.x - look.px)):
            if m.name not in self._wanted:
                continue
            q = self.explorer.graph.at(look.mm[0] + (m.x - look.px) / sc,
                                       look.mm[1] + (m.y + 12 - look.feet) / sc)
            if q is not None and q.id != here and self._went.get(q.id, 0) < 2:
                return q
        return None

    def spawn_floors(self, only=None):
        """Ids of the floors monsters (or just the kinds in `only`) spawn on, from the game data."""
        import mapgraph
        tf, out = self.n.wz_tf, set()
        for s in self.n.wz["spawns"]:
            if only and s.get("name") not in only:
                continue
            q = self.explorer.graph.at(tf.x(s["x"]), tf.y(s["y"]) - mapgraph.DOT_ABOVE_SURFACE)
            if q is not None:
                out.add(q.id)
        return out

    def travel(self, look):
        ex, q = self.explorer, self.wanted_floor(look)
        if q is not None and (ex.target is None or ex.target.id != q.id):
            self._went[q.id] = self._went.get(q.id, 0) + 1
            ex.log(f"  [get21] {' / '.join(sorted(self._wanted)).replace('_', ' ')} on platform {q.id} - going there")
            ex.failed.pop(q.id, None)
            ex.swept.discard(q.id)
            ex.target, ex.sweep_to, ex.moves_to_target = q, None, 0
            ex.target_why, ex.target_since, ex.round_over = "what we came for is there", time.time(), False
        super().travel(look)
        if not self.explorer.round_over:
            return
        if self._on_round is not None:
            self.let_go()
            if self._until():                         # (don't leave the channel for nothing)
                self._finished = True
                return
            self._on_round(self)
        self._went = {}
        self.explorer.next_round()
