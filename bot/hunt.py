"""What the hunt stands on: finding ourselves, telling real monsters from misreadings, counting
kills, potions' keys, buffs, resting on a safe floor, the chair, changing channel, parking.

The loop itself - look, decide, act, about 10 times a second - is brain.py (Brain, a Hunter).
stage_brain.py runs that same loop for Get to 21's stages and for the fights on trips between
maps. Start it from the app, or without a window: python app.py --minutes=10
"""
import json
import random
import sys
import threading
import time

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from capture import GameGone, exp_fraction, hp_fraction, mp_fraction
import character
import files
import mapgraph
from controller import SKILL_MP_MIN, Controller, NotFocused, Stopped
from detect import Detection, Detector, YoloDetector, monster_bars
import get21 as _get21            # get21's movement (staircases in one run, jumping up against
_get21._install_explorer()        # a wall, learning to take off further back) - for every bot
from explore import Explorer
import alert
from watch import Watcher
from nav import navigator

ATTACK_RANGE = 45     # screen px between player and monster centres (a Beginner swing is short);
                      # the default - settings.json "attack_range" overrides it (Hunter.attack_range)
SAME_LEVEL = 30       # vertical screen px for "same platform"
OFF_HOME_FIGHT = 4.0  # s: knocked off the chosen floor, fight what's at us this long, then just go back up
STAY_EDGE = 3.0      # minimap px: stay mode never walks after a monster closer than this to the floor's end
SIT_AFTER_HIT = 10    # s after taking damage before the game lets you sit on a chair
REST_CLEARS_MAX = 3   # hit while resting: clear the platform of monsters, at most this many times a
                      # rest - hit again after that and the spot is given up
REST_CLEAR_TIME = 25  # s at most per clearing
SIT_RETRY_MAX = 30    # s: chair tries that fail back off 3, 6, 12, 24 s ... up to this
OFF_CHAIR_READS = 3   # "not on the chair" readings in a row before believing it (one misread
                      # used to make the bot press the key again - and stand itself up)
PHANTOM_AFTER = 2     # a never-hit target lost this often at one spot ...
PHANTOM_WINDOW = 180  # ... within this many s is scenery the detector misreads (a blue plant on
PHANTOM_IGNORE = 300  # The Tree That Grew I read as "dark_stump": the bot walked at it and back
PHANTOM_NEAR = 3.0    # for minutes) - detections within this many minimap px are ignored a while
REVIEW_CAP = 400      # frames kept in dataset_raw/review for labelling (python training/label_tool.py
                      # dataset_raw/review): the detector's mistakes, to retrain it on
BLOCK_NEAR = 8.0     # minimap px: a blocked side (wall, floor end) counts while we're this near
SURE_NEW_KIND = 0.7   # a never-killed kind counts once the detector is this sure of it
SURE_SIGHTINGS = 8    # ... in this many separate seconds (a look-alike player or pet rarely gets there)
KNOWN_KIND_KILLS = 20  # kills of a kind on any one map that make it a known real monster everywhere
KNOWN_KIND_CONF = 0.6  # ... trusted on a new map at this detector confidence or more
REACH_SLACK = 14      # px: with the weapon's reach from the game data, close in this far inside
                      # its edge (a monster drifting a step away mid-swing is still hit)
DMG_EVERY = 0.2       # s between damage-number looks (small areas: ~10-20 ms each)
SWING_SHOWS = 0.9     # s after a swing its damage number must have shown up
TRACK_MATCH = 45      # screen px: same monster as last look if within this of where it should be
MAX_MOB_SPEED = 220   # px/s: faster "movement" is a detection jump (hit knock-back, mix-up)
DEAD_UNSURE = 1.2     # s: a death called from the HP bar alone, with no EXP gain in this
                      # long, was wrong - the monster is alive, stop ignoring its spot. On The
                      # Tree That Grew I only 1 in 4 "HP bar gone" calls was a kill: the bot
                      # stood next to live slimes it was ignoring
SWING_UP = 40         # screen px a monster's centre may sit above "same level" and a plain
                      # swing still reaches it (a slope, a small step up)
JUMP_HIT_UP = 100     # ... and up to this, a jump then a swing in the air reaches it
ABOVE_GIVE_UP = 8.0   # s of swinging up at monsters without a kill: they're out of reach
HP_STOP = 0.55        # below this, rest (no potion key set) - leaves margin to reach a safe spot
HP_RESUME = 0.85      # resting ends here
MP_STOP = 0.10        # skill-only profiles (mage): below this MP, rest - the skill is the only attack
MP_REST_FIGHT = 0.20  # ... resting for MP: below this, monsters are left alone (no shots on the way there)
MP_RESUME = 0.85      # ... and resting for MP ends here (with HP at HP_RESUME too)
HP_CRITICAL = 0.35    # resting with a monster on us below this: escape up a rope or back away (0.25 was too late)
REST_NO_GAIN = 40     # s resting with HP not rising (monsters keep hitting): go somewhere else
REST_MAX = 180        # seconds
REST_MAX_MP = 600     # ... for MP: on the chair it comes back at 13% a minute (level 13, 12-26)
TRIP_ABORT_DROP = 0.15  # on the way to a rest spot: HP fell this much since the rest began - stop
TRIP_ABORT_MIN = 0.15   # ... or fell below this at all - stop and defend where we are
GAME_GONE_WAIT = 10   # s without a MapleStory window before calling it a crash
FOCUS_WAIT = 120      # seconds to wait for the game to be active again before stopping
STUCK_AFTER = 20      # watchdog: seconds without horizontal progress or attacks before unsticking
CC_KEYS = (("esc", 1.0), ("enter", 1.2), ("right", 0.7), ("enter", 0.5))   # game menu > Channel > next > OK
CC_START_WAIT = 10    # s after the last key for the loading screen to show up
CC_MIN_GAP = 30       # s between channel changes at least
CC_PLAYERS_WAIT = 5   # s another player must stay on the map before we change channel
CC_LOAD_WAIT = 15     # s to wait for the new channel to load
CC_SIT_WAIT = 30      # s at the rest spot without managing to sit: change channel standing
CC_CALM = 4.0         # s without attacking or being hit first ("You can't do that during battle")
CC_CALM_MAX = 12      # s to wait for that calm before giving up for now
CC_GONE_SURE = 3.0    # s the map must stay free of other players to call off a change made for them
POT_MISSES = 3        # drinks in a row with HP not going up = out of potions
POT_RETRY = 600       # s before trying potions again after they ran out
POT_FLOOR = 0.30      # with potions, HP still below this: stop fighting and rest / escape
MP_POT_TRY = 20       # s between tries of the MP potion key while resting for MP ("out of them" can be wrong)
MP_POT_GIVES = 0.08   # ... it worked if MP jumps this much right after (the chair gives ~2% at a time)
POT_EMERGENCY = 0.35  # resting and HP below this: drink anyway (the "out of potions" call can be wrong)
HP_POTION_KEY = None  # e.g. "delete" if an HP potion is on that hotkey; then it drinks instead
HP_POTION_AT = 0.50
FIGHT_HERE_AT = 2      # this many monsters on our floor while heading elsewhere: fight them first
AOE_NEAR = 100        # px past the attack range: the nearest monster of a group must be this close
AOE_REACH = 320       # px: every monster of the group within this of us
AOE_TOUCH = 60        # px: most space between neighbouring monsters' edges ("sort of touching")
AOE_MP_MIN = 0.08     # MP below this: no AoE (the key would do nothing)
MP_POTION_AT = 0.35   # MP below this: drink an MP potion (settings "mp_potion_key")


class LowHP(RuntimeError):
    pass


class Hunter:
    def __init__(self, use_yolo=False, weights=None, keys=None, stop_event=None, potion_key=None,
                 characters=None, controller=None, detector=None, nav=None, explorer=None, helpers=True):
        """controller: the app travels to the hunting map with it first. detector, nav, explorer:
        the ones a trip or a Get to 21 stage already has for this map (stage_brain.py).
        helpers=False: no pickup-message reader and no pop-up watch (a trip needs neither)."""
        self.c = controller or Controller(keys=keys, stop_event=stop_event)
        self.map_changed_stop = False   # the run ended because the map changed
        self.attack_range = ATTACK_RANGE  # screen px: swing once a monster is this close (settings)
        self.reach = None                 # the weapon's hit box from the game data (weapon_reach.py),
                                          # set with attack range "auto": swing by the monster's edge
        self.potion_key = potion_key if potion_key is not None else HP_POTION_KEY
        if detector is not None:
            self.d = detector
        elif use_yolo:
            self.d = YoloDetector(weights=str(weights)) if weights else YoloDetector()
        else:
            self.d = Detector()
        # whose name tag to follow (a detector passed in knows already)
        self.character = getattr(detector, "character", None) or self.d.wait_for_character(self.c.vision)
        own = (characters or {}).get(self.character or "", {})
        self.own_keys = {k: v for k, v in own.items() if k in ("chair", "skill", "attack")}
        if own:                        # this character's own keys (chair on J for one, N for another...)
            self.c.keys.update(self.own_keys)
            print(f"keys for {self.character}: " + ", ".join(f"{k} = {v or 'none'}" for k, v in own.items()))
        self.chair = load_chair(self.character)   # what this character's chair looks like (learned)
        if nav is None:
            for _ in range(40):        # the minimap can be hidden for a moment (mouse, tooltip)
                if self.c.vision.player() is not None:
                    break
                time.sleep(0.25)
            else:
                raise SystemExit("can't find the minimap or the character's dot on it - "
                                 "move the mouse off the minimap and try again")
            nav = navigator(self.c)
            nav.calibrate_scale()
        self.n = nav
        if explorer is None:
            source = self.d.climbables if getattr(self.d, "knows_climbables", False) else None
            explorer = Explorer(self.c, self.n, climb_source=source)
            print("ropes/ladders from:", "trained model (one pass with monsters)" if source
                  else "rope template detector")
        self.explorer = explorer
        self.explorer.find_player = self.d.player       # for lining up with ropes on screen
        self.watcher = Watcher()
        self.sitting = False         # on the chair (resting)
        self.skill_only = False      # profile: attack only with the skill, rest when out of MP
        self.mob_rules = {}          # settings "mob_rules": {monster: "skill" | "attack" | "skip"}
        self.aoe_count = 4           # profile "aoe_count": monsters bunched up by us to use the AoE key
        self.cc_players = False      # change channel when other players are on the map
        self.cc_every = 0            # change channel every this many minutes (0 = never)
        self.cc_last = time.time()   # last channel change (or the start)
        self.cc_next_ok = 0.0
        self.cc_hops = []            # times of recent changes made because of other players
        self._players_since = None
        self._pot_check = None       # (time, HP) of the last drink, to see if it worked
        self._pot_miss = 0
        self.pots_out_until = 0.0
        self.mp_potion_key = None     # settings "mp_potion_key" (app.apply_range sets it)
        self.hp_potion_at = HP_POTION_AT   # settings "hp_potion_at" / "mp_potion_at" (sliders)
        self.mp_potion_at = MP_POTION_AT
        self.timers = []             # settings "timers": [{"name", "key", "every" (s)}] - buffs
        self.timer_next = {}         # name -> when it's next due
        self.reach_slack = REACH_SLACK
        self.mp_potion_ready = 0.0
        self._mp_pot_check = None
        self._mp_pot_miss = 0
        self.mp_pots_out_until = 0.0
        self.rest_for_mp = False     # the current rest is (also) for MP
        self.rest_for_cc = False     # the current rest is to sit down and change channel
        self.cc_pending = None       # why a channel change is waiting for us to sit
        self._players_gone = None    # since when the player(s) a pending change is for have been gone
        self.rest_at, self.rest_to = HP_STOP, HP_RESUME    # no potions: rest below / until this much HP
        # mini game pop-up -> stop (keys released) and call the player; it's theirs to answer
        self.popups = alert.PopupWatch(self.c.vision.hwnd, self.mini_event) if helpers else None
        self.held = None
        self.facing = None
        self.target = None          # last attacked monster (screen x, y)
        self.level = None           # the level on the status bar (note_level)
        self._lv_read = None
        self.stat_plan = None       # where ability points go (abilities.plan_of); None: not our job
        self.points_due = False     # a level-up whose points aren't spent yet
        self.until_level = None     # stop when this level is reached
        self.goal_reached = False
        self.trip_aborted = False
        self.blocked = None         # (direction, x, until): monsters that way aren't reachable
        self.last_exp = None
        self.dead_spots = []        # (minimap x, time, EXP-confirmed): monsters seen dying
        self.stats = {"attacks": 0, "kills": 0, "rests": 0, "unsticks": 0}
        self.potion_ready = 0
        # live state for the desktop app (app.py)
        self.intent = "starting"
        self.view = None            # dict: frame, player, mobs, loot, target (screen px)
        self.hp = self.mp = self.exp = None
        self.exp_gained = 0.0       # levels' worth of EXP gained this session (1.0 = a level)
        self.levelups = 0
        self.started = time.time()
        if helpers:
            from loot import LootLog
            # reads the pickup messages (OCR, own thread) on the frames this loop grabs
            self.loot = LootLog(lambda: self.view["frame"] if self.view else None, every=0.15)
        else:
            self.loot = SimpleNamespace(ok=False, _ocr=None, exp_events=0, items={}, mesos=0, pickups=0,
                                        stop=lambda: None)

    def use_settings(self, s):
        """Attack range, potions and the monster rules from the app's settings (app.py,
        and travel.py for the fights on the way)."""
        self.mob_rules = dict(s.get("mob_rules") or {})
        self.mp_potion_key = s.get("mp_potion_key") or None
        try:
            self.hp_potion_at = min(0.95, max(0.05, float(s.get("hp_potion_at", 0.5))))
            self.mp_potion_at = min(0.95, max(0.0, float(s.get("mp_potion_at", 0.35))))
        except (TypeError, ValueError):
            pass
        rng = s.get("attack_range")
        if str(rng).strip().lower() in ("auto", "", "none"):
            import weapon_reach
            kind = weapon_reach.weapon_for(s.get("weapon"), s.get("profile"))
            r = weapon_reach.reach(kind)
            if r:
                self.reach = r
                self.attack_range = weapon_reach.distance(kind)
                return f"attack reach from the game data ({kind}): a swing hits a monster whose edge is " \
                       f"within {r['far']} px"
            rng = ATTACK_RANGE
        self.reach = None
        try:
            self.attack_range = max(10.0, float(rng))
        except (TypeError, ValueError):
            pass
        return None

    def set_intent(self, s):
        """What the bot is doing (shown in the app) - and timed per kind, for the run's
        "time:" line (where a run's minutes go: fighting, walking, looting...)."""
        now = time.time()
        cat = intent_kind(s)
        prev = getattr(self, "_intent_at", None)
        if prev is not None:
            tb = self.__dict__.setdefault("time_by", {})
            tb[prev[0]] = tb.get(prev[0], 0.0) + min(2.0, now - prev[1])
        self._intent_at = (cat, now)
        self.intent = s

    def stop_moving(self):
        if self.held:
            self.c.up(self.held)
            self.held = None

    def mini_event(self, frame):
        
        print("[alert] Mini Event pop-up on screen - stopping the bot")
        self.stop_reason = "stopped for the mini Event"
        self.c.stop_event.set()                  # every loop stops at its next key press/check
        self.c.release_all()
        alert.alert("Mini Event pop-up on screen - the bot stopped and released all keys. "
                    "Your turn to answer it. Recording the next minute to recordings/.", frame)

        def rec():
            try:
                from record_clip import record
                record(60, 30, log=lambda s: print(f"[alert] {s}"))
            except Exception as e:
                print(f"[alert] couldn't record the mini event: {e}")
        threading.Thread(target=rec, daemon=True).start()

    def walk(self, direction):
        if self.held != direction:
            self.stop_moving()
            self.held = direction
        self.c.down(direction)
        self.facing = direction

    def to_minimap_x(self, screen_x, player_screen_x, player_mm_x):
        return player_mm_x + (screen_x - player_screen_x) / self.n.scale

    def note_level(self, frame):
        """The level on the status bar (believed once two reads agree): points to spend after a
        level-up, and the "Stop at level" goal."""
        lv = character.read_level(frame)
        same, self._lv_read = lv is not None and lv == self._lv_read, lv
        if not same or lv == self.level:
            return
        before, self.level = self.level, lv
        if before is None:
            print(f"level {lv}")
            if self.until_level and lv >= self.until_level:
                print(f"already past the goal of level {self.until_level} - no level to stop at")
                self.until_level = None
        elif lv > before:
            print(f"now level {lv}")
            self.points_due = True
            if self.until_level and lv >= self.until_level:
                print(f"reached level {lv} - finishing up")
                self.goal_reached = True

    def check_kill(self, exp, mm):
        """A kill is confirmed by the EXP bar going up (or wrapping on level-up)."""
        L = self.loot
        events = L.ok and L._ocr is not None
        if exp is None:
            if not events:
                return
            exp = self.last_exp                       # bar not read this time: the messages still count
        if exp is None:
            return
        if self.last_exp is None:
            self.last_exp = exp
            return
        levelled = self.last_exp - exp > 0.5          # the bar wrapped back to 0: level up
        gained = exp - self.last_exp > 0.004 or levelled
        new = 1
        if events:
            # the "You received EXP" message is the kill signal: a snail is ~1 px of the EXP
            # bar, so the bar often only moves after the next kill (or two)
            seen = getattr(self, "_exp_events_seen", None)
            if seen is None:
                seen = self._exp_events_seen = L.exp_events
            new = L.exp_events - seen                 # one message per kill - a skill or a crowd
            gained = new > 0                          # can kill several between two checks
            self._exp_events_seen = L.exp_events
        if levelled:
            self.exp_gained += exp + (1 - self.last_exp)
            self.levelups += 1
        elif exp > self.last_exp:
            self.exp_gained += exp - self.last_exp
        self.last_exp = exp
        if levelled:
            print("*** LEVEL UP ***")
        if not gained:
            return
        if new > 1:                                   # the others died alongside the target
            self.stats["kills"] += new - 1
            self.stats["multi_kills"] = self.stats.get("multi_kills", 0) + new - 1
            try:
                for _ in range(new - 1):
                    self.explorer.note_kill(getattr(self, "_here_plat", None))
            except AttributeError:
                pass
        self.stats["kills"] += 1
        try:
            self.explorer.note_kill(getattr(self, "_here_plat", None))
        except AttributeError:
            pass
        name = self.target["name"] if self.target else getattr(self, "last_target_name", None)
        if name:
            self.tally_kill(name)
            self.last_target_name = None
        recent = [x for x, w, _ in self.dead_spots if time.time() - w < 3]
        unsure = [i for i, (x, w, sure) in enumerate(self.dead_spots)
                  if not sure and time.time() - w < DEAD_UNSURE + 0.5]
        if unsure:                            # EXP came in: the latest unsure death was real
            i = max(unsure, key=lambda i: self.dead_spots[i][1])
            x, w, _ = self.dead_spots[i]
            self.dead_spots[i] = (x, w, True)
        spot = self.target["mx"] if self.target else (recent[-1] if recent else mm[0])
        print(f"kill #{self.stats['kills']} confirmed by EXP ({exp:.1%}) near x={spot:.1f}")
        self.save_kill_frame()
        self.target = None

    # ---- which monsters live on this map (false detections never die) -------------------
    def _tally_path(self):
        return Path(__file__).resolve().parents[1] / "layouts" / f"{self.n.layout.key}_mobs.json"

    def tally(self):
        if getattr(self, "_tally", None) is None:
            import json
            try:
                self._tally = json.loads(self._tally_path().read_text())
            except (OSError, ValueError):
                self._tally = {}
        return self._tally

    def tally_kill(self, name):
        import json
        t = self.tally()
        t[name] = t.get(name, 0) + 1
        try:
            self._tally_path().write_text(json.dumps(t, indent=1))
        except OSError:
            pass

    def real_monster(self, m):
        """After 15 kills on this map, a kind of monster that never died here is a false
        detection (meso coins read as orange mushrooms...): ignore it - unless the detector is
        sure of it, so a kind that turns up later (slimes after a model upgrade) can still get
        its first kill and come off the list."""
        t = self.tally()
        total = sum(t.values())
        # (on a well-hunted map a kind with only a kill or two was most likely credited for a
        # mislabelled frame - "octopus" for another player - so that's no proof it's real)
        if total < 15 or t.get(m.name, 0) >= (3 if total >= 100 else 1):
            return True
        if m.name in self.trusted_kinds():
            return True
        # a kind killed plenty on other maps is a real monster here too (a slime is a slime):
        # on a new map the first 15 kills used to lock out every other kind for minutes
        if m.score >= KNOWN_KIND_CONF and m.name in known_kinds():
            return True
        # seen clearly again and again (not one look-alike player or pet): trust the kind,
        # and remember that for this map (a kind the bot hasn't killed yet - slimes up on a
        # floor it hasn't reached - mustn't be forgotten again next run)
        seen = self.__dict__.setdefault("sure_sightings", {})
        last = self.__dict__.setdefault("sure_last", {})
        if (m.score >= SURE_NEW_KIND and seen.get(m.name, 0) < SURE_SIGHTINGS
                and time.time() - last.get(m.name, 0) >= 1.0):      # one per second at most
            last[m.name] = time.time()
            seen[m.name] = seen.get(m.name, 0) + 1
            if seen[m.name] == SURE_SIGHTINGS:
                print(f"  trusting {m.name.replace('_', ' ')} on this map (seen clearly {SURE_SIGHTINGS} times)")
                self.trust_kind(m.name)
        return seen.get(m.name, 0) >= SURE_SIGHTINGS

    def _trusted_path(self):
        return Path(__file__).resolve().parents[1] / "layouts" / f"{self.n.layout.key}_trusted.json"

    def trusted_kinds(self):
        if getattr(self, "_trusted", None) is None:
            import json
            try:
                self._trusted = set(json.loads(self._trusted_path().read_text()))
            except (OSError, ValueError):
                self._trusted = set()
        return self._trusted

    def trust_kind(self, name):
        import json
        self.trusted_kinds().add(name)
        try:
            self._trusted_path().write_text(json.dumps(sorted(self._trusted)))
        except OSError:
            pass

    # ---- learning from the detector's mistakes ------------------------------------------
    def lost_unhit(self, t, mm, now, frame):
        """A target we never hit (no HP bar ever) went out of sight. Again and again at one
        spot: it's scenery the model mistakes for a monster - ignore that spot a while and keep
        the frame for labelling."""
        lost = [(x, y, w) for x, y, w in getattr(self, "_unhit_lost", []) if now - w < PHANTOM_WINDOW]
        lost.append((t["mx"], mm[1], now))
        self._unhit_lost = lost
        same = [1 for x, y, _ in lost if abs(x - t["mx"]) <= PHANTOM_NEAR and abs(y - mm[1]) <= 4]
        if len(same) < PHANTOM_AFTER:
            return
        self.phantoms = getattr(self, "phantoms", []) + [(t["mx"], mm[1], now + PHANTOM_IGNORE)]
        self._unhit_lost = [(x, y, w) for x, y, w in lost
                            if not (abs(x - t["mx"]) <= PHANTOM_NEAR and abs(y - mm[1]) <= 4)]
        self.stats["phantoms"] = self.stats.get("phantoms", 0) + 1
        print(f"  the {t['name'].replace('_', ' ')} at x={t['mx']:.1f} keeps vanishing and was never hit - "
              f"probably scenery the detector misreads: ignoring that spot for {PHANTOM_IGNORE // 60} min")
        self.save_review(frame, "phantom")

    def at_phantom(self, m, px, feet, mm):
        mx = self.to_minimap_x(m.x, px, mm[0])
        my = mm[1] + (m.y + 12 - feet) / self.n.scale
        return any(abs(mx - x) <= PHANTOM_NEAR and abs(my - y) <= 4 for x, y, _ in self.phantoms)

    MISREAD_EVERY = 120   # s: one frame per misread kind this often (they come in bursts)

    def misread_check(self, frame):
        """The model saw a monster that doesn't live here ("ignoring 'pig': it doesn't spawn
        on this map"): keep the frame for the Learn page."""
        try:
            from detect import take_misreads
            names = take_misreads()
        except Exception:
            return
        now = time.time()
        last = self.__dict__.setdefault("_misread_saved", {})
        fresh = [n for n in sorted(names) if now - last.get(n, 0) > self.MISREAD_EVERY]
        if fresh:
            for n in fresh:
                last[n] = now
            self.stats["misreads_saved"] = self.stats.get("misreads_saved", 0) + 1
            self.save_review(frame, "misread_" + "-".join(fresh)[:40])

    def missed_check(self, frame, mobs, now):
        """A monster HP bar on screen with no detection under it: a monster the model missed.
        Looked for every few seconds (a whole-screen bar search) and the frame kept."""
        if now - getattr(self, "_missed_look", 0) < 4.0:
            return
        self._missed_look = now
        try:
            bars = monster_bars(frame)
        except Exception:
            return
        for x0, x1, y, _ in bars:
            cx = (x0 + x1) / 2
            if not any(abs(m.x - cx) < 70 and 0 < m.y - y < 120 for m in mobs):
                self.stats["missed_seen"] = self.stats.get("missed_seen", 0) + 1
                self.save_review(frame, "missed")
                return

    def save_review(self, frame, why):
        """Keep a frame the detector got wrong in dataset_raw/review (capped)."""
        try:
            import cv2
            out = Path(__file__).resolve().parents[1] / "dataset_raw" / "review"
            out.mkdir(parents=True, exist_ok=True)
            if sum(1 for _ in out.glob("*.png")) >= REVIEW_CAP:
                return
            if time.time() - getattr(self, "_review_last", 0) < 2.0:
                return
            self._review_last = time.time()
            cv2.imwrite(str(out / f"{why}_{int(time.time() * 1000)}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        except Exception:
            pass

    def save_kill_frame(self):
        """Keep a screenshot from just after each kill (drops are on the ground then), to train
        an on-screen drop detector later. Capped so it can't fill the disk. Taken 0.25 s later
        (drops land) by save_kill_frame_due - sleeping here stopped the bot after every kill."""
        self._kill_frame_at = time.time() + 0.25

    def save_kill_frame_due(self, frame):
        due = getattr(self, "_kill_frame_at", None)
        if due is None or time.time() < due:
            return
        self._kill_frame_at = None
        try:
            import cv2
            out = Path(__file__).resolve().parents[1] / "dataset_raw" / "kills"
            out.mkdir(parents=True, exist_ok=True)
            if sum(1 for _ in out.glob("*.png")) >= 500:
                return
            f = frame
            cv2.imwrite(str(out / f"{int(time.time() * 1000)}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        except Exception:
            pass

    def rest_picked(self, cur, spot):
        """About to walk from floor cur to rest on floor spot (Get to 21's StageBrain uses it)."""

    _mp_try_at = 0.0

    def mp_potion_works(self, mp):
        """Resting for MP: press the potion key now and then. True if that filled MP up."""
        if mp is None or mp >= MP_RESUME or not self.mp_potion_key or time.time() - self._mp_try_at < MP_POT_TRY:
            return False
        self.c.tap(self.mp_potion_key)
        time.sleep(0.9)                                  # (the bar blinks for 0.7 s; sitting down takes longer still)
        self._mp_try_at, self.mp = time.time(), mp_fraction(self.c.vision.frame())
        return self.mp is not None and self.mp >= mp + MP_POT_GIVES

    def walk_to_rest(self, spot, on_tick):
        return self.explorer.travel(spot, on_tick=on_tick)

    def rest(self, hp, for_mp=False, for_cc=False):
        """Low HP (or, skill-only, low MP): go to a safe platform (stood on before, no monsters
        lately, not a rope), stand in its middle and wait for HP (and MP) to come back.
        Monsters that walk up get fought; if they keep coming, move on to the next safe one."""
        self.rest_for_mp = for_mp
        self.rest_for_cc = for_cc
        self.rest_start_hp = hp
        if for_cc:
            print(f"changing channel ({self.cc_pending}): going to a rest spot to sit down first")
        elif for_mp:
            print(f"MP {self.mp:.0%}: resting until {MP_RESUME:.0%}")
        else:
            print(f"HP {hp:.0%}: resting until {self.rest_to:.0%}")
        self.set_intent(("resting for MP" if for_mp else f"resting (HP {hp:.0%})") + " - looking for a safe platform")
        self.stop_moving()
        self.target = None
        if self.n.get_off_climbable():
            print("  was hanging on a rope/ladder - climbed off at the top")
        avoid = set()
        chosen = set()           # every rest spot picked so far: landing on any of them will do
        fails = {}
        for _ in range(5):
            p, cur = self.explorer.here()
            if cur is None:
                self.explorer.settle(timeout=1.0)
                p, cur = self.explorer.here()
            if cur is not None and cur.id in chosen:
                spot, why = cur, "an earlier pick - landed here on the way"
            else:
                spot, why = self.explorer.safe_platform(cur, avoid) if cur else (None, None)
            if spot is not None and spot.id != cur.id:
                print(f"  going to rest on platform {spot.id} (x {spot.x0:.0f}-{spot.x1:.0f}): {why}")
                self.set_intent(f"going to rest on platform {spot.id}: {why}")
                chosen.add(spot.id)
                self.rest_picked(cur, spot)

                def tick_check(chosen=chosen, spot=spot):
                    if self.rest_trip_check():
                        return True
                    _, now_on = self.explorer.here()
                    return now_on is not None and now_on.id in chosen and now_on.id != spot.id

                if not self.walk_to_rest(spot, tick_check):
                    _, now_on = self.explorer.here()
                    if now_on is not None and now_on.id in chosen and not self.trip_aborted:
                        print(f"  standing on platform {now_on.id}, an earlier pick - resting here")
                        spot = now_on
                    elif self.trip_aborted:
                        print(f"  HP too low to keep travelling ({getattr(self, 'trip_abort_why', '?')}) - "
                              "resting and defending right here")
                        break
                    else:
                        # each failed move teaches the map something (a floor that goes on,
                        # a move that doesn't work), so the next plan differs: two goes each
                        fails[spot.id] = fails.get(spot.id, 0) + 1
                        if fails[spot.id] >= 2:
                            print(f"  couldn't get to platform {spot.id} - trying another")
                            avoid.add(spot.id)
                            d = self.explorer.world.plats.get(spot.id)
                            if d is not None:          # remembered: next rest, try it later
                                d["rest_unreachable"] = d.get("rest_unreachable", 0) + 1
                                self.explorer.world.dirty = True
                        else:
                            print(f"  couldn't get to platform {spot.id} - trying another way there")
                        chosen.discard(spot.id)
                        continue
            elif spot is not None:
                print(f"  resting right here on platform {cur.id}: {why}")
            else:
                print("  no safe platform reachable - resting at the quiet end of this floor")
            p, cur = self.explorer.here()
            if spot is None:
                self.quiet_end(cur)
            elif cur is not None and cur.x1 - cur.x0 >= 6:
                self.c.move_to(cur.cx, tol=1.5, timeout=4)    # away from the edges (not on ledges)
            result = self.rest_here()
            if result == "done":
                return
            if cur is not None:
                avoid.add(cur.id)
            print("  monsters keep coming here - moving to another safe platform" if result == "busy"
                  else f"  rested {(REST_MAX_MP if for_mp else REST_MAX) // 60} min here and still not done - trying another spot")
        for _ in range(3):
            if self.rest_here(stay=True) == "done":
                return
            hp = hp_fraction(self.c.vision.frame())
            if hp is not None and hp >= 0.40:
                # monsters kept coming the whole time, but we're holding our own: carry on
                # hunting rather than stopping the bot
                print(f"  HP still {hp:.0%} after {REST_MAX // 60} min of resting - back to hunting")
                return
            print(f"  HP {hp:.0%} - resting longer" if hp is not None else "  resting longer")
        raise LowHP("HP did not recover after a long rest - stopping")

    def quiet_end(self, cur):
        """Nowhere safe to go: at least get away from the monsters on this floor - walk to its
        end furthest from them (from the middle of the fight is where resting failed)."""
        if cur is None or cur.x1 - cur.x0 < 8:
            return
        frame = self.c.vision.frame()
        p, pos = self.d.player(frame), self.c.vision.player(frame)
        if not p or not pos:
            return
        mobs = [m for m in self.d.monsters(frame) if self.real_monster(m) and not looks_like_loot(m)]
        if mobs:
            away = "left" if sum(m.x for m in mobs) / len(mobs) > p[0] else "right"
        else:
            away = "left" if pos[0] - cur.x0 > cur.x1 - pos[0] else "right"   # nearer end
        x = cur.x0 + 2 if away == "left" else cur.x1 - 2
        print(f"  walking {away} to x={x:.1f}, away from {len(mobs)} monster(s)")
        self.c.move_to(x, tol=1.5, timeout=6)

    def note_hp(self, hp, mm):
        """Each HP loss marks the platform we're on as dangerous; a death marks it heavily."""
        last = getattr(self, "last_hp", None)
        self.last_hp = hp
        if hp is not None and last is not None and hp < last - 0.01:
            self.last_hurt = time.time()             # (the chair can't be used for 10 s after)
        if hp is None or last is None or mm is None:
            return
        if hp == 0 and last > 0:
            self.explorer.hurt_at(mm, amount=10)
        elif hp < last - 0.03:
            self.explorer.hurt_at(mm)

    def wait_for_focus(self, limit=FOCUS_WAIT):
        """The game lost focus (a notification, another window): keys are already released.
        Wait for MapleStory to be the active window again, then carry on."""
        from capture import is_foreground
        print(f"  paused - waiting up to {limit // 60} min for MapleStory to be the active window")
        end = time.time() + limit
        self.set_intent("paused - MapleStory is not the active window")
        gone_since = None
        while time.time() < end:
            self.c.check_stop()
            if not game_window_alive(self.c.vision.hwnd):
                # the game window closed (crash, or quit): waiting is pointless
                gone_since = gone_since or time.time()
                if time.time() - gone_since > GAME_GONE_WAIT:
                    self.game_gone()
            else:
                gone_since = None
            if is_foreground(self.c.vision.hwnd):
                time.sleep(1.0)                   # let the click/alt-tab settle
                print("  MapleStory is active again - resuming")
                return True
            time.sleep(0.5)
        print("  MapleStory stayed in the background - stopping")
        return False

    def game_gone(self):
        """The MapleStory window is gone (the game crashed or was closed): stop, and tell the
        player (sound + Discord) - the bot used to sit "paused" logging errors."""
        self.c.release_all()
        self.stop_reason = "MapleStory closed or crashed"
        alert.alert("MapleStory's window is gone - the game crashed or was closed. The bot stopped.")
        raise LowHP("MapleStory's window is gone (crashed or closed) - stopping")

    def park(self):
        """End of the session: walk to the safest platform (same choice as for resting) and
        stand in its middle, so the idle character isn't left where monsters roam."""
        self.stop_moving()
        self.target = None
        self.n.get_off_climbable()
        p, cur = self.explorer.here()
        if cur is None:
            self.explorer.settle(timeout=1.0)
            p, cur = self.explorer.here()
        if cur is None:
            print("time's up - not on a known platform, staying put")
            return
        avoid = set()
        for _ in range(3):
            spot, why = self.explorer.safe_platform(cur, avoid)
            if spot is None:
                print("time's up - no safe platform known, staying here")
                return
            if spot.id != cur.id:
                print(f"time's up - parking on platform {spot.id} (x {spot.x0:.0f}-{spot.x1:.0f}): {why}")
                self.set_intent(f"parking on platform {spot.id}")
                if not self.explorer.travel(spot, on_tick=self.dead_check):
                    print(f"  couldn't get to platform {spot.id} - trying another")
                    avoid.add(spot.id)
                    p, cur = self.explorer.here()
                    if cur is None:
                        return
                    continue
            else:
                print(f"time's up - already on a safe platform ({spot.id}): {why}")
            p, cur = self.explorer.here()
            if cur is not None and cur.x1 - cur.x0 >= 6:
                self.c.move_to(cur.cx, tol=1.5, timeout=4)
            self.explorer.confirm_here()
            print("  parked")
            return

    def rest_trip_check(self):
        """Between moves on the way to a rest spot: stop the trip if HP is getting low."""
        frame = self.c.vision.frame()
        hp = hp_fraction(frame)
        self.check_alive(frame, hp)
        # Walk to the safe spot even when the rest starts low (with potions it starts around
        # 30-40%, under the old fixed 45% limit, so the bot always rested in the middle of the
        # fight); give up on the trip only if HP keeps falling on the way there.
        start = getattr(self, "rest_start_hp", None) or 1.0
        self.trip_aborted = hp is not None and (hp < start - TRIP_ABORT_DROP or hp < TRIP_ABORT_MIN)
        if self.trip_aborted:
            self.trip_abort_why = f"HP {hp:.0%}, the rest began at {start:.0%}"
        return self.trip_aborted

    def escape_up_rope(self):
        """Low HP with a monster on us: climb a nearby known rope/ladder from this platform to
        its top - monsters can't climb after us. True if we got up."""
        pos, cur = self.explorer.here()
        if cur is None:
            return False
        ropes = [c for c in self.n.layout.climbables
                 if mapgraph.usable_rope(c) and cur.contains(c["x"], c["bottom"], tol=3)]
        if not ropes:
            return False
        rope = min(ropes, key=lambda c: abs(c["x"] - pos[0]))
        if abs(rope["x"] - pos[0]) > 8:
            return False                     # too far to reach with a monster on us
        print(f"  escaping up the rope at x={rope['x']:.1f} - monsters can't follow")
        self.stop_moving()
        # line up with it on screen (the minimap is too coarse to grab reliably) and climb
        # all the way up, away from what's down here
        got = self.explorer.climb_visible(rope["x"], timeout=4.0)
        if got is None:
            got = self.n.hang_on(rope["x"], bounds=(cur.x0, cur.x1), climb_for=0.6)
        if not got:
            print("  couldn't grab it")
            return False
        self.n.get_off_climbable()
        print("  made it up the rope")
        return True

    def dead_check(self):
        frame = self.c.vision.frame()
        self.check_alive(frame, hp_fraction(frame))
        return False

    def check_alive(self, frame, hp):
        """Stop the run if the character died (Get to 21 revives it instead: stage_brain.py)."""
        if hp == 0 and self.really_dead():
            raise LowHP("the character died - stopping")

    def really_dead(self):
        """HP 0 on three reads in a row (a nearly empty HP bar can read as 0 once)."""
        for _ in range(3):
            if hp_fraction(self.c.vision.frame()) != 0:
                return False
            time.sleep(0.15)
        return True

    def rest_here(self, stay=False):
        """Wait for HP on the spot. Returns "done", or "busy" if monsters keep showing up."""
        end = time.time() + (REST_MAX_MP if self.rest_for_mp else REST_MAX)
        busy = 0.0
        self.set_intent("resting - waiting for HP")
        start = time.time()
        start_hp = None
        self.explorer.confirm_here()                 # resting on it = standing on it
        _, rest_on = self.explorer.here()
        self.sitting = False
        self._sit_tries, self._sit_next = 0, 0.0      # (a fresh go at the chair each rest)
        try:
            return self._rest_loop(end, busy, start, start_hp, rest_on, stay)
        finally:
            if self.sitting:                         # done (or stopping): off the chair
                self.stand_up(self.facing or "right")

    def _rest_loop(self, end, busy, start, start_hp, rest_on, stay):
        self.note_hp(hp_fraction(self.c.vision.frame()), None)      # (HP lost on the way here, not looked at till now)
        seen_hurt = getattr(self, "last_hurt", 0.0)   # hits before this rest don't count
        hits = 0                                        # hits taken resting on this platform
        clears = 0                                      # times the platform was cleared
        if rest_on is not None:                         # got here after all: reachable
            d = self.explorer.world.plats.get(rest_on.id)
            if d is not None and d.get("rest_unreachable"):
                d["rest_unreachable"] = 0
                self.explorer.world.dirty = True
        while time.time() < end:
            self.c.check_stop()
            if self.goal_reached:
                print("  finishing up - stopped resting")
                return "done"
            frame = self.c.vision.frame()
            hp = hp_fraction(frame)
            mp = mp_fraction(frame)
            gauge = mp if self.rest_for_mp else hp      # what the rest is waiting for
            if start_hp is None:
                start_hp = gauge
            _, on = self.explorer.here()
            if rest_on is not None and on is not None and on.id != rest_on.id:
                print(f"  moved to platform {on.id} while resting (was {rest_on.id}) - resting there")
                self.explorer.confirm_here()
                rest_on = on
                self._sit_tries, self._sit_next = 0, 0.0     # a fresh go at the chair here
                hits = 0
            cc_rest = getattr(self, "rest_for_cc", False) and getattr(self, "cc_pending", None)
            if not stay and not cc_rest and gauge is not None and start_hp is not None and \
                    time.time() - start > REST_NO_GAIN and gauge <= start_hp + 0.03:
                what = "MP" if self.rest_for_mp else "HP"
                print(f"  {what} not going up here ({start_hp:.0%} -> {gauge:.0%} in {REST_NO_GAIN}s)")
                return "busy"
            self.hp, self.mp = hp, mp
            fresh = getattr(self, "settings", None)      # (Get to 21: a potion key changed in the app)
            if callable(fresh):
                fresh()
            if self.rest_for_mp and self.mp_potion_works(mp):
                print(f"  the MP potion on '{self.mp_potion_key}' works (MP {self.mp:.0%}) - back to hunting")
                self.rest_for_mp, self.mp_pots_out_until = False, 0.0
                return "done"
            if (self.potion_key and hp is not None and 0 < hp < POT_EMERGENCY
                    and time.time() > self.potion_ready):
                # resting with monsters still about and HP sliding: drink even if potions were
                # judged "out" (that call can be wrong in a fight) - a key press costs nothing
                self.c.tap(self.potion_key)
                self.potion_ready = time.time() + 1.0
                print(f"  HP {hp:.0%} while resting: drinking a potion anyway")
            self.c.mp = self.mp
            p = self.d.player(frame)
            self.note_hp(hp, self.c.vision.player(frame))
            if getattr(self, "last_hurt", 0.0) > seen_hurt:
                seen_hurt = self.last_hurt
                hits += 1
                if rest_on is not None:                 # remembered per map: a bad rest spot
                    d = self.explorer.world.plats.get(rest_on.id)
                    if d is not None:
                        d["rest_hurt"] = d.get("rest_hurt", 0) + 1
                        self.explorer.world.dirty = True
                if self.unarmed():                      # a mage without MP: nothing to fight back with
                    self._sit_tries, self._sit_next = 0, 0.0
                    if not stay:
                        print("  hit while resting, and no MP to fight - going to rest somewhere else")
                        return "busy"
                elif hp is None or hp >= HP_CRITICAL:
                    clears += 1
                    if clears > REST_CLEARS_MAX and not stay:
                        print(f"  hit again after clearing platform {getattr(rest_on, 'id', '?')} "
                              f"{REST_CLEARS_MAX}x - not safe, going to rest somewhere else")
                        if self.sitting:
                            self.stand_up(self.facing or "right")
                        return "busy"
                    print(f"  hit while resting (HP {hp:.0%}) - clearing the platform "
                          f"({clears}/{REST_CLEARS_MAX})" if hp is not None else
                          f"  hit while resting - clearing the platform ({clears}/{REST_CLEARS_MAX})")
                    n_hit = self.clear_platform(rest_on)
                    print(f"  platform clear ({n_hit} swing{'s' if n_hit != 1 else ''}) - back to resting")
                    seen_hurt = getattr(self, "last_hurt", seen_hurt)   # hits taken while clearing
                    busy = 0.0
                    self._sit_tries, self._sit_next = 0, 0.0           # sit down again
                    continue
            mm = self.c.vision.player(frame)
            if mm is not None:
                self.check_kill(exp_fraction(frame), mm)       # kills while resting count too
            if self.n.map_changed():
                self.map_changed_stop = True
                raise LowHP("map changed while resting - stopping for safety")
            self.check_alive(frame, hp)
            self.watcher.check(frame, self.c.vision.minimap)   # (other players, while resting too)
            if cc_rest and "player" in self.cc_pending:
                # on the way to the rest spot / sitting down, the other player(s) left: the
                # change was for them - it's not needed any more (it went ahead anyway before)
                if self.watcher.players > 0:
                    self._players_gone = None
                elif self._players_gone is None:
                    self._players_gone = time.time()
                elif time.time() - self._players_gone >= CC_GONE_SURE:
                    print("  the other player(s) left the map - no need to change channel")
                    self.cc_pending, self._players_gone, self._players_since = None, None, None
                    cc_rest = None
                    if hp is None or hp >= self.rest_at:
                        self.rest_for_cc = False
                        return "done"
                    self.rest_for_cc = False         # (HP is low anyway: carry on resting)
            if cc_rest:
                pass                                 # here to change channel: not done till then
            elif getattr(self, "rest_for_cc", False):
                # channel changed: done, unless HP needs the rest anyway
                if hp is None or hp >= self.rest_at:
                    print("  changed channel - back to hunting")
                    return "done"
                self.rest_for_cc = False
            elif hp is not None and hp >= self.rest_to and (not self.rest_for_mp or (mp is not None and mp >= MP_RESUME)):
                if hits == 0 and rest_on is not None:     # a quiet rest here: clear a bad mark
                    d = self.explorer.world.plats.get(rest_on.id)
                    if d is not None and d.get("rest_hurt"):
                        d["rest_hurt"] -= 1
                        self.explorer.world.dirty = True
                print(f"  rested to {hp:.0%} HP" + (f", {mp:.0%} MP" if self.rest_for_mp else ""))
                self.stats["rests"] += 1
                self.rest_for_mp = False
                return "done"
            if p:
                close = [m for m in self.d.monsters(frame) if not looks_like_loot(m)
                         and abs(m.x - p[0]) < 200 and abs(m.y + m.h / 2 - p[1]) < SAME_LEVEL]   # (by its feet)
                near = 60 if self.skill_only else self.attack_range     # (a spell costs the MP we're resting for)
                touching = [m for m in close if abs(m.x - p[0]) <= near + 15]
                if self.unarmed():                      # stay seated until something really hits us
                    if touching and hp is not None and hp < HP_CRITICAL and self.escape_up_rope():
                        continue
                    close = touching = []
                if touching and self.sitting:
                    self.stand_up("right" if touching[0].x > p[0] else "left")
                if not touching and not self.sitting:
                    self.sit()
                if self.cc_while_resting(touching, start):
                    start = time.time()              # (a fresh rest on the new channel)
                    continue
                elif self.sitting:
                    if on_chair(frame, p, self.chair) is False:
                        self._chair_misses = getattr(self, "_chair_misses", 0) + 1
                        if self._chair_misses >= OFF_CHAIR_READS:
                            print("  not on the chair any more (knocked off?) - will sit again")
                            self.sitting, self._chair_misses = False, 0
                    else:
                        self._chair_misses = 0
                if touching and hp is not None and hp < HP_CRITICAL:
                    # too low to trade hits. Monsters can't climb: get up a rope/ladder on this
                    # platform if there is one; otherwise back away.
                    if self.escape_up_rope():
                        continue
                    print(f"  HP {hp:.0%} with a monster on us - backing away")
                    self.retreat(touching, p[0])
                    continue
                if touching:
                    # it's on us: walking away just gets us hit from behind, and standing
                    # still lets it keep hitting - fight it (snails go down in a few hits)
                    busy += 0.5 * max(1, self.clear_platform(rest_on))
                    if busy >= 8 and not stay:      # fighting off one after another: leave
                        return "busy"
                    continue
                if close:
                    busy += 1.0
                    if busy >= 8 and not stay:
                        return "busy"
            time.sleep(1.0)
        return "timeout"

    def cc_reason(self):
        """Why a channel change is due now (other players on the map a few seconds, or the
        cc_every timer), or None. Only decides - the change itself happens sitting on the
        chair at a rest spot (see rest_cc)."""
        now = time.time()
        if self.cc_players and self.watcher.players > 0:
            if self._players_since is None:
                self._players_since = now
            self.cc_hops = [t for t in self.cc_hops if now - t < 240]
            if len(self.cc_hops) >= 4:               # busy everywhere: stay put for a while
                if now - self.cc_hops[-1] < 300:
                    return None
                self.cc_hops = []
            if now - self._players_since >= CC_PLAYERS_WAIT and now >= self.cc_next_ok:
                n = self.watcher.players
                return f"{n} other player{'s' if n > 1 else ''} on the map"
        else:
            self._players_since = None
        if self.cc_every and now - self.cc_last >= self.cc_every * 60 and now >= self.cc_next_ok:
            return f"every {self.cc_every:g} min"
        return None

    def channel_check(self):
        """A channel change is due: go to a rest spot, sit on the chair, change channel there.
        True if it handled it (the tick should start over)."""
        why = self.cc_reason()
        if not why:
            return False
        self.cc_pending = why
        try:
            self.rest(self.hp or 1.0, for_cc=True)
        finally:
            self.rest_for_cc = False
            self.cc_pending = None
        return True

    def cc_while_resting(self, touching, start):
        """In the rest loop: change channel if one is due (pending, or players / timer now) and
        we're sitting - or, with no chair (or it won't let us sit), after CC_SIT_WAIT s standing
        quietly at the spot. True if the channel changed."""
        why = getattr(self, "cc_pending", None) or self.cc_reason()
        if not why or touching:
            return False
        if (not self.sitting and self.c.keys.get("chair") and time.time() - start < CC_SIT_WAIT
                and not getattr(self, "cc_chain", False)):
            return False                             # sit first (that's the point)
        where = (" - straight away" if getattr(self, "cc_chain", False) else
                 " - sitting at the rest spot" if self.sitting else " - at the rest spot (couldn't sit)")
        if not self.change_channel(why + where):
            return False
        if "player" in why:
            self.cc_hops.append(time.time())
        self.sitting = False                         # (the new channel loads us standing)
        self._sit_tries, self._sit_next = 0, 0.0
        self.cc_pending, self.cc_chain = None, False
        if self.cc_players:
            # look before going back to hunting: players on this channel too means another
            # change right away - not a few minutes of hunting first and then the same trip
            n = self.players_now()
            now = time.time()
            self.cc_hops = [t for t in self.cc_hops if now - t < 240]
            if n and len(self.cc_hops) >= 4:
                print(f"  {n} other player(s) here too - but {len(self.cc_hops)} changes in 4 min: "
                      "busy everywhere, hunting here anyway")
            elif n:
                print(f"  {n} other player{'s' if n > 1 else ''} on this channel too - changing again right away")
                self.cc_pending = f"{n} other player{'s' if n > 1 else ''} on the new channel too"
                self.cc_chain = True                 # (no sitting down first this time)
                self.cc_next_ok = now                # (the usual gap between changes doesn't apply)
                self.rest_for_cc = True
        return True

    def players_now(self, looks=5, gap=0.5):
        """Other players on the map right now: the most seen over a few looks (their dots can
        take a moment to show up on a freshly loaded minimap)."""
        most = 0
        for _ in range(looks):
            self.c.check_stop()
            self.watcher.check(self.c.vision.frame(), self.c.vision.minimap)
            most = max(most, self.watcher.players)
            time.sleep(gap)
        return most

    def change_channel(self, why):
        """Game menu > Channel > next channel > OK (Esc, Enter, Right, Enter), then wait for the
        new channel to load: the minimap goes away during loading and comes back after."""
        from capture import find_minimap
        now = time.time()
        if now < self.cc_next_ok:
            return False
        self.cc_next_ok = now + CC_MIN_GAP
        print(f"changing channel: {why}")
        self.set_intent(f"changing channel ({why})")
        self.stop_moving()
        self.c.release_all()
        self.target = None
        # the game refuses to change channel for a couple of seconds after any fighting:
        # stand still until nothing has been attacked and nothing has hit us for CC_CALM s
        give_up = time.time() + CC_CALM_MAX
        while True:
            self.c.check_stop()
            frame = self.c.vision.frame()
            hp = hp_fraction(frame)
            self.note_hp(hp, self.c.vision.player(frame))
            if hp is not None and hp < self.rest_at:
                print("  HP too low to stand around - not changing channel now")
                self.cc_next_ok = time.time() + 10
                return False
            busy = max(getattr(self.c, "last_attack", 0.0), getattr(self, "last_hurt", 0.0))
            if time.time() - busy >= CC_CALM:
                break
            if time.time() > give_up:
                print("  still being hit - not changing channel now")
                self.cc_next_ok = time.time() + 10
                return False
            time.sleep(0.2)
        if "player" in why:
            self.watcher.check(self.c.vision.frame(), self.c.vision.minimap)   # (updates .players)
        if "player" in why and self.watcher.players == 0:
            # last look before opening the menu: the reason may have walked off meanwhile
            print("  the other player(s) left the map - not changing channel after all")
            self.cc_pending = self._players_since = None
            return False
        for key, wait in CC_KEYS:
            self.c.tap(key)
            time.sleep(wait)
        pressed = time.time()
        gone, end = False, pressed + CC_LOAD_WAIT + CC_START_WAIT
        while time.time() < end:
            self.c.check_stop()
            mm = find_minimap(self.c.vision.frame())
            if mm is None:
                gone = True
            elif gone:
                break
            elif time.time() > pressed + CC_START_WAIT:   # never went to a loading screen
                break
            time.sleep(0.25)
        if not gone:
            print("  the channel didn't change (menu didn't open, or the game said no) - "
                  "closing any menu, trying again in 10 s")
            self.c.tap("esc")
            time.sleep(0.4)
            self.cc_next_ok = time.time() + 10
            return False
        time.sleep(1.5)                              # let the map finish drawing
        self.c.vision.minimap = find_minimap(self.c.vision.frame())
        self.n._odd_since = None                     # (the loading screen isn't a map change)
        self.watcher.players = 0
        self.dead_spots = []
        self.cc_last = time.time()
        self._players_since = None
        self.stats["channel_changes"] = self.stats.get("channel_changes", 0) + 1
        print("  new channel loaded")
        try:
            self.explorer.new_channel()
        except Exception as e:
            print(f"  (floor visits not reset: {e})")
        return True

    def sit(self):
        """Sit on the chair (keys.chair, if set) - HP comes back faster sitting. The game won't
        let you sit for SIT_AFTER_HIT s after taking damage, so wait that long since the last
        hit, press it, and check the chair is really under us; if not, try again later."""
        key = self.c.keys.get("chair")
        now = time.time()
        if not key or self.sitting or now < getattr(self, "_sit_next", 0):
            return
        if now - getattr(self, "last_hurt", 0) < SIT_AFTER_HIT:
            return
        self.stop_moving()
        # The chair key toggles: pressed while already sitting (the check missed it) it stands
        # the character up. So step first - that stands it up if it was sitting, and does
        # nothing much if not - and the press that follows always means "sit". (Learning a
        # chair also needs a true "standing" picture to compare with.)
        self.c.tap(self.facing or "right", hold=0.08)
        time.sleep(1.5)        # (just off a chair, the game won't let it sit again for a moment)
        frame = self.c.vision.frame()
        before = self.d.player(frame)
        before_crop = chair_crop(frame, before)
        self.c.tap(key, hold=0.12)                  # (a quick tap was missed in testing)
        seated = None
        if self.chair is None:
            # first time for this character: what changes under the name tag when it sits IS
            # the chair (and the sitting pose). Remember that and check against it from now on.
            time.sleep(1.0)
            frame = self.c.vision.frame()
            now_p = self.d.player(frame)
            after_crop = chair_crop(frame, now_p)
            time.sleep(0.4)                          # a second look: the chair stays put,
            frame2 = self.c.vision.frame()           # clouds / monsters / damage numbers don't
            p2 = self.d.player(frame2)
            after2 = chair_crop(frame2, p2)
            still = lambda a, b: a and b and abs(a[0] - b[0]) <= 3 and abs(a[1] - b[1]) <= 3
            seated = False
            if before_crop is not None and after_crop is not None and after2 is not None \
                    and still(now_p, before) and still(p2, before):
                self.chair = learn_chair(self.character, before_crop, after_crop, after2)
                seated = self.chair is not None
                if seated:
                    print(f"  learned {self.character}'s chair (saved as templates/chair_{self.character}.png)")
        else:
            for _ in range(3):                       # the sitting pose takes a moment to show
                time.sleep(0.5)
                frame = self.c.vision.frame()
                seated = on_chair(frame, self.d.player(frame), self.chair)
                if seated:
                    break
        if seated is False:
            # The game refuses while monsters are about (combat), so keep trying for the whole
            # rest - giving up after 2 tries left whole 3-minute rests chairless - but wait a
            # little longer each time: 3, 6, 12, 24, then every 30 s.
            self._sit_tries = getattr(self, "_sit_tries", 0) + 1
            wait = min(SIT_RETRY_MAX, 3 * 2 ** (self._sit_tries - 1))
            if self._sit_tries <= 2 or self._sit_tries % 4 == 0:
                print(f"  pressed the chair key but not sitting (monsters about?) - try {self._sit_tries}, "
                      f"again in {wait:.0f} s")
            self._sit_next = time.time() + wait
            return
        self.sitting = True
        self._sit_tries, self._chair_misses = 0, 0
        print("  sitting on the chair" + ("" if seated else " (can't confirm it on screen)"))

    def stand_up(self, direction):
        """Get off the chair before fighting or moving (a step key stands you up)."""
        if not self.sitting:
            return
        self.sitting = False
        self.c.tap(direction, hold=0.08)              # (0.03 s didn't always stand it up)
        self.facing = direction
        time.sleep(0.1)

    def slope_dy(self, sx, px, mm):
        """Screen px the floor we stand on is lower (+) or higher (-) at screen x sx than
        under us. Floors aren't flat: the top three of The Tree That Grew I dip ~125 game px
        in the middle, and stumps up the slope looked "too high - another floor" from the
        bottom of the dip, so the bot walked off and left them. 0 off the floor's ends or
        with no floor known."""
        p = getattr(self, "_here_plat", None)
        if p is None or not self.n.scale:
            return 0.0
        mx = mm[0] + (sx - px) / self.n.scale
        mx = min(max(mx, p.x0), p.x1)
        return (p.level_at(mx) - p.level_at(mm[0])) * self.n.scale

    # (off only once wrong guesses outnumber kills: 16 wrong / 31 kills on Northern Top switched
    # it off at 0.5 and kills fell from ~19 to 6.4/min; fog on Excavation Site I: 8 wrong / 1 kill)

    def note_players(self, frame, mm):
        """Which floors other players are on (their red minimap dots): those get cleared by
        them, so a trip there finds little (explore.waiting)."""
        dots = getattr(self.watcher, "dots", None)
        if not dots or mm is None:
            return
        from capture import player_position
        raw = player_position(frame, self.c.vision.minimap)
        if raw is None:
            return
        ox, oy = mm[0] - raw[0], mm[1] - raw[1]       # (scrolling minimaps: same shift as ours)
        now = time.time()
        on = self.explorer.__dict__.setdefault("others_on", {})
        for x, y in dots:
            q = self.explorer.graph.at(x + ox, y + oy)
            if q is not None:
                on[q.id] = now

    def track(self, mobs, px, mm, now):
        """Give every monster a speed (m.vx, screen px/s; + = moving right). Positions are kept
        in map coordinates (minimap x * scale), so the camera following us doesn't look like
        monster movement."""
        sc = self.n.scale
        old = getattr(self, "tracks", [])
        new = []
        for m in mobs:
            wx = mm[0] * sc + (m.x - px)
            m.vx, m.seen = 0.0, 1
            best = None
            for o in old:
                if o["name"] != m.name or any(n.get("_from") is o for n in new):
                    continue
                guess = o["wx"] + o["vx"] * (now - o["t"])
                if abs(wx - guess) < TRACK_MATCH and (best is None or abs(wx - guess) < best[0]):
                    best = (abs(wx - guess), o)
            if best:
                o = best[1]
                dt = now - o["t"]
                if dt > 0.03:
                    v = (wx - o["wx"]) / dt
                    m.vx = o["vx"] if abs(v) > MAX_MOB_SPEED else 0.5 * o["vx"] + 0.5 * v
                else:
                    m.vx = o["vx"]
                m.seen = o["seen"] + 1
            new.append({"name": m.name, "wx": wx, "vx": m.vx, "t": now, "seen": m.seen,
                        "_from": best[1] if best else None})
        for n in new:
            n.pop("_from", None)
        self.tracks = new

    def aoe_group(self, level, px):
        """(side, [monsters]): the biggest bunch on one side of us - starting at the nearest
        (within reach of a swing), each next one touching the one before, all close to us."""
        best = (None, [])
        for side, sign in (("right", 1), ("left", -1)):
            near = sorted((m for m in level if (m.x - px) * sign >= -20), key=lambda m: abs(m.x - px))
            group = []
            for m in near:
                d = abs(m.x - px)
                if d > AOE_REACH:
                    break
                if not group:
                    if d - getattr(m, "w", 0) / 2 > self.attack_range + AOE_NEAR:
                        break                          # the nearest is too far off
                else:
                    o = group[-1]
                    gap = abs(m.x - o.x) - (getattr(m, "w", 0) + getattr(o, "w", 0)) / 2
                    if gap > AOE_TOUCH:
                        break                          # a gap: the bunch ends here
                group.append(m)
            if len(group) > len(best[1]):
                best = (side, group)
        return best

    def aoe_step(self, level, px, mm, now):
        """aoe_count+ monsters bunched together by us: the AoE skill key (profile "aoe")."""
        key = self.c.keys.get("aoe")
        n = max(2, int(self.aoe_count or 4))
        if not key or len(level) < n or getattr(self, "aoe_off", False):
            return False
        if self.mp is not None and self.mp < AOE_MP_MIN:
            return False
        side, group = self.aoe_group(level, px)
        if len(group) < n:
            return False
        self.stop_moving()
        if not self.c.can_swing():
            return True                                # last swing still playing: wait for it
        if self.facing != side:
            self.c.face(side)
            self.facing = side
        # (the key really is a skill: MP goes down. Six casts without that - it isn't one here)
        top = getattr(self, "_aoe_mp", None)
        if self.mp is not None:
            if top is None or self.mp > top:
                self._aoe_mp, self._aoe_tries = self.mp, 0
            elif self.mp < top - 0.01:
                self._aoe_mp, self._aoe_tries = self.mp, -10 ** 6
            self._aoe_tries = getattr(self, "_aoe_tries", 0) + 1
            if self._aoe_tries > 6:
                self.aoe_off = True
                print(f"AoE key {key!r}: 6 casts and MP never went down - not a skill here; "
                      f"not using it this run")
                return False
        self.c.tap(key, after=0.0)
        self.c.last_attack = now
        self.c.swing_ready = now + self.c.SWING_GAP * 1.4
        self.stats["aoe"] = self.stats.get("aoe", 0) + 1
        self.stats["attacks"] += 1
        if now > getattr(self, "_aoe_note", 0):
            self._aoe_note = now + 5
            names = ", ".join(sorted({m.name.replace("_", " ") for m in group}))
            print(f"  {len(group)} monsters bunched up on the {side} ({names}): AoE skill")
        if self.target is None:
            m = group[0]
            self.target = {"mx": self.to_minimap_x(m.x, px, mm[0]), "last": now, "since": now, "name": m.name}
        self.target["hit"] = now
        return True

    def mob_rule(self, name):
        """The choice under Training > Monsters for this monster: "skill" (default), "attack" or "skip"."""
        rule = self.mob_rules.get(mob_key(name), "skill")
        return "skill" if rule == "attack" and self.skill_only else rule

    def attack_with(self, name):
        """Plain attack or skill for this monster (settings "mob_rules"). A mage: never the plain attack."""
        self.c.attack_mode = "skill" if self.skill_only else "attack" if self.mob_rule(name) == "attack" else None

    def unarmed(self):
        """A mage with too little MP for its spell. Its normal hits do next to nothing, so it leaves every
        monster alone until it has MP again ("just run to a resting point", 12-26)."""
        if not self.skill_only:
            return False
        mp, resting = self.c.mp, self.rest_for_mp and getattr(self, "_resting", False)
        if mp is not None:
            self._dry = mp <= SKILL_MP_MIN or (self._dry or resting) and mp < (MP_REST_FIGHT if resting else MP_STOP)
        return self._dry

    _dry = False

    def hit_above(self, mobs, level, t, px, feet, mm, now):
        """A monster a little above us (up a slope, on a step or the ledge next to us) and in
        reach sideways: swing at it from here - jumping first when it's higher than a plain
        swing reaches. Walking at it isn't possible (another floor), and ignoring it left the
        bot standing under monsters it could hit. Not while one on our level is in reach."""
        reach = self.attack_range + 10
        if any(abs(m.x - px) <= reach for m in level):
            return False
        if t is not None and abs(px + (t["mx"] - mm[0]) * self.n.scale - px) <= reach:
            return False
        if now < getattr(self, "above_off", 0):
            return False
        up = [m for m in mobs if SAME_LEVEL <= (feet - 12 + self.slope_dy(m.x, px, mm)) - m.y <= JUMP_HIT_UP
              and abs(m.x - px) <= self.attack_range + 5]
        if not up:
            self.above_since = None
            return False
        kills = self.stats.get("kills", 0)
        if getattr(self, "above_since", None) is None or kills != self.above_kills:
            self.above_since, self.above_kills = now, kills
        elif now - self.above_since > ABOVE_GIVE_UP:
            print(f"  {ABOVE_GIVE_UP:.0f}s of swinging up at monsters above without a kill - "
                  "they're out of reach from here, leaving them for 15 s")
            self.above_off, self.above_since = now + 15, None
            return False
        m = min(up, key=lambda m: abs(m.x - px))
        dy = (feet - 12 + self.slope_dy(m.x, px, mm)) - m.y
        jump = dy > SWING_UP
        self.view["target"] = (m.x, m.y)
        self.set_intent(f"{'jump-' if jump else ''}attacking a {m.name.replace('_', ' ')} above")
        self.attack_with(m.name)
        self.stop_moving()
        if not self.c.can_swing():
            return True                      # last swing still playing: keep watching
        want = "right" if m.x > px else "left"
        if abs(m.x - px) > 8 and self.facing != want:
            self.c.face(want)
            self.facing = want
        if jump:
            self.c.jump()                    # (~0.1 s: already rising) - swing near the top
            time.sleep(random.uniform(0.06, 0.1))
            self.stats["jump_attacks"] = self.stats.get("jump_attacks", 0) + 1
        self.c.swing()
        self.stats["attacks"] += 1
        return True

    def monster_platforms(self, mobs, px, feet, mm):
        """Platforms (learned map) the visible monsters are standing on."""
        out = set()
        for m in mobs:
            mx = mm[0] + (m.x - px) / self.n.scale
            my = mm[1] + (m.y + 12 - feet) / self.n.scale   # monster centre -> dot-level y
            plat = self.explorer.graph.at(mx, my)
            if plat:
                out.add(plat)
        return out

    def retreat(self, mobs, px):
        """Walk away from the nearest monster (used when HP is low) - unless that way runs
        out of floor: backed into a corner it can only keep hitting us, so fight instead."""
        self.stop_moving()
        nearest = min(mobs, key=lambda m: abs(m.x - px)) if mobs else None
        away = "left" if nearest is None or nearest.x > px else "right"
        pos, cur = self.explorer.here()
        if cur is not None and pos is not None:
            room = (pos[0] - cur.x0) if away == "left" else (cur.x1 - pos[0])
            if room < 5:
                print(f"  only {room:.0f} px of floor to back away into - fighting instead")
                self.clear_platform(cur, budget=5.0, min_hp=0.0)
                return
            walk_for = min(1.5, max(0.3, (room - 3) / 7.0))   # ~7 minimap px/s; stop short
        else:
            walk_for = 1.0
        self.c.down(away)
        time.sleep(walk_for)
        self.c.up(away)

    def dmg_step(self, frame, px, feet, mm):
        """Damage numbers (dmg_numbers.py), looked for in two small areas a few times a second:
        - above the target: ours (orange / pink crit) = that swing landed, and the target is a
          real monster (not scenery the detector misreads)
        - above us: violet = we were hit."""
        now = time.time()
        if now - getattr(self, "_dmg_at", 0.0) < DMG_EVERY:
            return getattr(self, "_dmg_last", [])
        self._dmg_at = now
        import dmg_numbers
        found = []
        try:
            t = self.target
            if t is not None:
                self._dmg_mx = (t["mx"], now)
            last = getattr(self, "_dmg_mx", None)
            if last is not None and now - last[1] < SWING_SHOWS + 0.3 and self.n.scale:
                tx = px + (last[0] - mm[0]) * self.n.scale
                found += dmg_numbers.find(frame, (tx - 110, feet - 230, tx + 110, feet + 10), kinds=("dealt",))
            found += dmg_numbers.find(frame, (px - 90, feet - 230, px + 90, feet - 50), kinds=("taken",))
        except Exception as e:
            if not getattr(self, "_dmg_err", False):
                self._dmg_err = True
                print(f"[dmg] damage numbers can't be read ({e})")
            return []
        from detect import UI_MASKS
        found = [n for n in found if not any(x0 <= n[1] <= x1 and y0 <= n[2] <= y1 for x0, y0, x1, y1 in UI_MASKS)]
        self._dmg_last = found
        if any(k == "dealt" for k, _, _ in found):
            self.stats["hits_seen"] = self.stats.get("hits_seen", 0) + 1
            if self.target is not None:
                self.target["hit"] = now
        if any(k == "taken" for k, _, _ in found):
            if now - getattr(self, "last_hurt", 0.0) > 0.5:
                self.stats["hits_taken"] = self.stats.get("hits_taken", 0) + 1
            self.last_hurt = now
        return found

    def buff_step(self):
        """Timed keys (Settings: buffs): each one every so many seconds, between
        swings - one per tick, so two due together don't cancel each other's cast."""
        now = time.time()
        if not self.timers or not self.c.can_swing():
            return
        for t in self.timers:
            if now < self.timer_next.get(t["name"], 0.0):
                continue
            self.c.tap(t["key"])
            self.c.swing_ready = now + 0.8        # (a cast: no swing over its animation)
            # a bit random (150 s -> 140-160 s): the exact same gap every time is easy to spot
            jit = max(2.0, t["every"] * 0.067)
            self.timer_next[t["name"]] = now + max(1.0, t["every"] + random.uniform(-jit, jit))
            self.stats["buffs"] = self.stats.get("buffs", 0) + 1
            said = self.__dict__.setdefault("_timer_said", set())
            if t["name"] not in said:
                said.add(t["name"])
                print(f"{t['name'].lower()} ({t['key']}): every {t['every']:g} s, give or take "
                      f"{max(2.0, t['every'] * 0.067):.0f} s")
            return


    def matched_drops(self, items, frame, px, feet, mm):
        """Add drops found by their exact game image (drop_match.py) to the model's: mesos
        always, and every item picked up on this map before (the pickup messages name them).
        The search runs in its own thread on a recent frame; its hits are moved by how far
        we've walked since (map x), then merged with the model's (one per spot)."""
        key = self.n.layout.key
        dm = getattr(self, "drops", None)
        if dm is None or dm.key != key:
            if dm is not None:
                dm.stop()
            from drop_match import DropMatcher
            dm = self.drops = DropMatcher(key)
            dm.key = key
            dm.start(lambda: getattr(self, "_drop_state", None))
        n = len(self.loot.items)
        if n != getattr(self, "_drops_learned", -1):
            self._drops_learned = n
            dm.learn(list(self.loot.items))
        self._drop_state = (frame, feet, time.time(), px, mm[0], mm[1])
        r = dm.latest()
        if not r or not self.n.scale:
            return items
        when, found, line_y, (px_then, mx_then, my_then) = r
        out = list(items)
        # (up or down since: a drop of the floor above isn't on this one. Heights are whole minimap px)
        rise = (mm[1] - my_then) * self.n.scale if abs(mm[1] - my_then) >= 1.0 else 0.0
        for name, x, y, w, h, diff in found:
            # where it is on screen now: same map x, seen from where we stand now
            x = px + (mx_then + (x - px_then) / self.n.scale - mm[0]) * self.n.scale
            y += feet - line_y - rise
            if any(abs(it.x - x) < max(w, it.w) * 0.7 and abs(it.y - y) < max(h, it.h) * 0.7 for it in out):
                continue
            out.append(Detection("item", int(x), int(y), int(w), int(h), 1.0 - diff / 255, ""))
            self.stats["drops_matched"] = self.stats.get("drops_matched", 0) + 1
        return out

    def unstick(self):
        """Watchdog fired: abandon the current goal and move somewhere else."""
        t = self.explorer.target
        print(f"[watchdog] no progress for {STUCK_AFTER}s at {self.c.vision.player()} "
              f"(target platform {t.id if t else None}, doing: {getattr(self, 'intent', '?')}) - unsticking")
        self.stats["unsticks"] += 1
        self.stop_moving()
        self.n.get_off_climbable()
        if t is not None:
            self.explorer.failed[t.id] = time.time() + 90
        self.explorer.target, self.explorer.sweep_to = None, None
        self.target = None
        d = random.choice(["left", "right"])
        self.c.down(d)
        time.sleep(0.4)
        self.c.jump()
        time.sleep(0.8)
        self.c.up(d)

    def tick(self):
        raise NotImplementedError("the loop is in brain.py: use brain.Brain")

    def watchdog(self):
        """Called between looks: a status line every 2 s, and unstick() after STUCK_AFTER s
        without moving sideways or swinging."""
        now, pos = time.time(), self.c.vision.player()
        if not pos:
            return
        h = self._history = [x for x in getattr(self, "_history", []) if now - x[0] <= STUCK_AFTER]
        h.append((now, pos, self.stats["attacks"]))
        if now - getattr(self, "_status_at", 0) > 2:
            self._status_at = now
            t, cur = self.explorer.target, self.explorer.graph.at(*pos)
            print(f"[status] pos=({pos[0]:.1f},{pos[1]:.1f}) platform={cur.id if cur else None} "
                  f"target={t.id if t else None} {self.stats}")
        if now - h[0][0] >= STUCK_AFTER - 0.5:
            xs = [x[1][0] for x in h]
            # judge by sideways travel: bobbing up and down a rope isn't progress
            if max(xs) - min(xs) < 4 and h[-1][2] == h[0][2]:
                self.unstick()
                self._history = []

    def close(self):
        """Stop what runs beside the loop, let go of the keys and save what the map taught us."""
        self.loot.stop()
        if getattr(self, "drops", None) is not None:
            self.drops.stop()
        if self.popups is not None:
            self.popups.close()
        self.stop_moving()
        self.c.release_all()
        self.explorer.world.save(force=True)

    def run(self, duration):
        end = time.time() + duration
        try:
            while time.time() < end and not self.goal_reached:
                try:
                    if self.n.map_changed():
                        print("map changed - stopping for safety")
                        self.map_changed_stop = True
                        break
                    self.tick()
                    self.watchdog()
                except (NotFocused, GameGone) as e:
                    print(e)
                    self.stop_moving()
                    if not self.wait_for_focus():
                        raise
                    self._history = []
            else:
                if self.goal_reached or not getattr(self, "no_park", False):
                    self.park()      # time's up: don't leave the character standing among monsters
        except (NotFocused, GameGone, LowHP) as e:
            print(e)
        except Stopped:
            print(f"{getattr(self, 'stop_reason', None) or 'stopped by the user'} - keys released")
        finally:
            self.set_intent("stopped")
            self.close()
            self.explorer.draw(every=0)
            print(f"learned map saved; picture in {Path(__file__).resolve().parents[1] / 'logs' / 'live_map.png'}")
        print("stats:", self.stats, "| skill uses:", self.c.skill_uses)
        tb = getattr(self, "time_by", {})
        if tb:
            tot = sum(tb.values())
            print("time: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in sorted(tb.items(), key=lambda kv: -kv[1])))
        print(f"loot: {self.loot.items} | mesos {self.loot.mesos}")


# A shell lying on the ground (loot) looks like its snail to the model now and then, and the
# bot swung at it. Shells are ~20-26 px; every living snail pose is 35+ px wide (sprites).
# Mushroom Spores look like small Shrooms the same way (live Shrooms: 42x35 px or bigger, 9 in 10).
LOOT_SIZED = {"snail": 30, "blue_snail": 30, "red_snail": 30, "shroom": 30}


def looks_like_loot(m):
    limit = LOOT_SIZED.get(m.name)
    return limit is not None and m.w and m.h and m.w < limit and m.h < limit


_known = (0.0, set())


def game_window_alive(hwnd):
    """Is the MapleStory window still there (and not zero-sized)?"""
    import ctypes
    from capture import window_rect
    try:
        if not ctypes.windll.user32.IsWindow(hwnd):
            return False
        l, tp, r, b = window_rect(hwnd)
        return r - l > 50 and b - tp > 50
    except Exception:
        return False


def known_kinds():
    """Monster kinds killed KNOWN_KIND_KILLS+ times on some map (layouts/*_mobs.json),
    re-read at most once a minute."""
    global _known
    if time.time() - _known[0] < 60:
        return _known[1]
    kinds = set()
    for f in (Path(__file__).resolve().parents[1] / "layouts").glob("*_mobs.json"):
        try:
            kinds |= {k for k, n in json.loads(f.read_text()).items() if n >= KNOWN_KIND_KILLS}
        except (OSError, ValueError):
            pass
    _known = (time.time(), kinds)
    return kinds


CHAIRS = Path(__file__).resolve().parents[1] / "templates"
CHAIR_BOX = (50, 45, 2)       # crop under the name tag: +-50 px wide, 45 px up to 2 px down
CHAIR_SOLID = 400            # learning: solid changed px in the lower half to call it a chair
CHAIR_MATCH = 0.6             # learned chair: correlation on its pixels (seated ~0.98, standing ~0.0)


def chair_crop(frame, p):
    if frame is None or p is None:
        return None
    w, up, down = CHAIR_BOX
    x, y = int(p[0]), int(p[1])
    if x - w < 0 or y - up < 0 or x + w > frame.shape[1] or y + down > frame.shape[0]:
        return None
    return frame[y - up:y + down, x - w:x + w].copy()


def learn_chair(name, standing, seated, seated2=None):
    """The pixels that change when the character sits = its chair (and sitting pose).
    Saves templates/chair_<name>.png + _mask.png; returns (picture, mask) or None if it
    doesn't look like the character sat down.

    A change only counts if it's still there in a second look (seated2) - a drifting cloud
    or a passing monster isn't - and it has to sit around the character's lower half: the
    first "chair" learned for one character was a cloud and the outline of the character
    standing (the game had refused the sit), and every check failed after that."""
    s, a = seated.astype(np.int16), standing.astype(np.int16)
    mask = np.abs(s - a).max(axis=2) > 40
    if seated2 is not None:
        mask &= np.abs(seated2.astype(np.int16) - s).max(axis=2) <= 25
    h, w = mask.shape
    n = int(mask.sum())
    if n < 300 or n > 0.6 * mask.size:
        return None
    # a chair is a solid block in the lower half; the character shifting a pixel only gives
    # thin outlines (a deck chair: 1181 solid px down there, the bad one: 75)
    solid = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if solid[h // 2:].sum() < CHAIR_SOLID:
        return None
    if name:
        cv2.imwrite(str(CHAIRS / f"chair_{name}.png"), cv2.cvtColor(seated, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(CHAIRS / f"chair_{name}_mask.png"), mask.astype(np.uint8) * 255)
    return seated, mask


def load_chair(name):
    a, b = CHAIRS / f"chair_{name}.png", CHAIRS / f"chair_{name}_mask.png"
    if not name or not a.exists() or not b.exists():
        return None
    return cv2.cvtColor(cv2.imread(str(a)), cv2.COLOR_BGR2RGB), cv2.imread(str(b), 0) > 127


def _masked_corr(a, b, mask):
    a, b = a[mask].astype(float), b[mask].astype(float)
    a -= a.mean()
    b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def on_chair(frame, p, chair=None):
    """True/False: is the character sitting on its chair? None = can't tell (not seen).
    With a learned chair (chair_<name>.png), compare the pixels that change when it sits,
    facing either way. Without one, the old check for the blue chair."""
    if chair is not None:
        crop = chair_crop(frame, p)
        if crop is None:
            return None
        pic, mask = chair
        return max(_masked_corr(crop, pic, mask),
                   _masked_corr(crop, pic[:, ::-1], mask[:, ::-1])) >= CHAIR_MATCH
    return on_blue_chair(frame, p)


def on_blue_chair(frame, p):
    """True/False: is the character sitting on the blue chair? None = can't tell (not seen).
    The chair fills the box under the name tag with both its pale blue (bbeeff/99ddff) and its
    deeper blue (2288cc/115599): sitting gave 213 + 169 such pixels, while 194 standing frames
    (blue sky, blue snails, other players) never had 60 of both."""
    if frame is None or p is None:
        return None
    x, y = int(p[0]), int(p[1])
    reg = frame[max(0, y - 32):y + 2, max(0, x - 25):x + 25].astype(np.int16)
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    deep = ((r < 70) & (b > 140) & (b - g > 40)).sum()
    pale = ((b > 230) & (g > 200) & (r < 200) & (b - r > 50)).sum()
    return bool(deep >= 80 and pale >= 70)


def on_a_drop(m, items):
    """A 'monster' box that is really a drop: it sits on an item box and is about its size
    (a live monster standing over loot has a box much bigger than the item's)."""
    for it in items:
        ix = min(m.x + m.w / 2, it.x + it.w / 2) - max(m.x - m.w / 2, it.x - it.w / 2)
        iy = min(m.y + m.h / 2, it.y + it.h / 2) - max(m.y - m.h / 2, it.y - it.h / 2)
        if ix > 0 and iy > 0 and ix * iy > 0.5 * it.w * it.h and m.w * m.h < 2.5 * it.w * it.h:
            return True
    return False


def intent_kind(s):
    """"fighting a shroom (out of sight)" -> "fighting" etc. (Hunter.set_intent's timing)."""
    s = (s or "").lower()
    for key, kind in (("looks dead", "waiting for kill message"), ("attacking", "attacking above"),
                      ("fighting", "fighting"), ("looting", "looting"), ("picking up", "picking up"),
                      ("exploring", "walking, nothing to fight"), ("rest", "resting"),
                      ("parking", "parking"), ("channel", "changing channel"), ("paused", "paused")):
        if key in s:
            return kind
    return "other"


def mob_key(name):
    """"Orange Mushroom" / "orange_mushroom" -> "orange_mushroom" (game data and detector names)."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")


_HEIGHTS = {}


def mob_height(name):
    """The monster's tallest standing/walking sprite in px (the game's own images), 0 if
    unknown. Its HP bar floats over its head: a fixed 120 px search missed the bars of tall
    monsters (stone golems ~155 px) - and a missing bar reads as "it died"."""
    if not name:
        return 0
    if name not in _HEIGHTS:
        import glob
        h = 0
        d = Path(__file__).resolve().parents[1] / "templates" / "wz_sprites" / name
        for f in glob.glob(str(d / "stand_*.png")) + glob.glob(str(d / "move_*.png")):
            im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if im is not None and im.ndim == 3 and im.shape[2] == 4:
                ys = np.nonzero(im[..., 3] > 20)[0]
                if len(ys):
                    h = max(h, int(ys.max() - ys.min() + 1))
        _HEIGHTS[name] = h
    return _HEIGHTS[name]


def newest_models(runs):
    """Trained model folders, newest version first (maple5, maple4, ..., maple)."""
    import re
    found = [p.name for p in runs.glob("maple*") if re.fullmatch(r"maple\d*[a-z]?", p.name)]
    # (maple13a: a variant of 13 - counts as newer than maple13)
    return sorted(found, key=lambda n: (int(re.sub(r"\D", "", n) or 1), n), reverse=True)


def pick_weights(runs, model=None):
    names = [model] if model else newest_models(runs)
    return next((runs / f"{n}/weights/best.pt" for n in names
                 if (runs / f"{n}/weights/best.pt").exists()
                 and (model or (runs / n / "results.png").exists())), None)


class Tee:
    """Mirror stdout into a timestamped log file under logs/."""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout
        self.lines, self.lock = files.WholeLines(), threading.RLock()

    def write(self, s):
        # (stamp whole lines only, or the time lands in the middle of a line)
        with self.lock:
            self.out.write(s)
            for line in self.lines.add(s):
                self.f.write((f"{datetime.now():%H:%M:%S.%f}"[:-3] + " " + line if line.strip() else line) + "\n")
            self.f.flush()

    def flush(self):
        self.out.flush()
