"""Keyboard control of the MapleStory character via the Interception driver.

Positions are in minimap pixels (see capture.Vision.player).
"""
import atexit
import random
import threading
import time
import collections

import interception

from capture import Vision, focus, is_foreground

DEFAULT_KEYS = {"jump": "space", "attack": "ctrl", "pickup": "z"}  # verified in game
SKILL_MP_MIN = 0.06    # below this MP the skill key does nothing: plain attacks instead


LOOT_GAP = (0.45, 0.55)      # s between pickup taps while just walking (random in this range)
LOOT_GAP_FAST = (0.27, 0.33)  # ... while walking to a drop to pick it up


class NotFocused(RuntimeError):
    pass


class Stopped(BaseException):
    """The user pressed Stop (app hotkey/button). A BaseException so that no
    `except Exception` on the way swallows it."""


# One key event at a time. The pickup thread (_loot_spam) taps its key while the bot's own
# thread presses and lets go of arrows: both called the driver at once, and an arrow's key-up
# could go missing - on East Entrance to Mushroom Town the character kept running left (and
# jumping) after the bot had let go of both keys, straight off the floor, 20+ times.
_KEY_LOCK = threading.Lock()
KEY_TRAIL = collections.deque(maxlen=4000)    # (time, key, True = down) - logged on a fall


def _send(down, key):
    with _KEY_LOCK:
        (interception.key_down if down else interception.key_up)(key, delay=0)
        KEY_TRAIL.append((time.time(), key, down))


def recent_keys(secs=6.0, skip=()):
    """[(s ago, key, down)] key events over the last secs (keys in skip left out)."""
    now = time.time()
    out, state = [], {}
    for t, k, d in list(KEY_TRAIL):
        if k in skip:
            continue
        if state.get(k) == d:
            continue                         # (a held key re-sent: not a change)
        state[k] = d
        if now - t <= secs:
            out.append((now - t, k, d))
    return out


class Controller:
    def __init__(self, keys=None, vision=None, stop_event=None):
        interception.auto_capture_devices(keyboard=True, mouse=False)
        self.keys = {**DEFAULT_KEYS, **(keys or {})}
        self.release_leftovers()
        self.vision = vision or Vision()
        self.held = set()
        self.mp = None            # set by the hunter from the MP bar
        self.skill_uses = 0
        self.attack_mode = None    # the hunter sets it per monster: "attack" / "skill" = only that
        self.stop_event = stop_event or threading.Event()
        atexit.register(self.release_all)
        if not focus(self.vision.hwnd):
            raise NotFocused("could not focus MapleStory")
        self.loot_while_walking = True
        self.loot_fast_until = 0.0     # set while walking to loot on purpose: tap pickup faster
        self.closed = threading.Event()
        threading.Thread(target=self._loot_spam, daemon=True, name="loot_spam").start()
        atexit.register(lambda: _send(False, self.keys["pickup"]))

    def release_leftovers(self):
        """Send key-up for every key the bot ever holds. A bot that was killed outright (Task
        Manager, closing the console, a crash) never ran its exit clean-up: a walk key it was
        holding stays down as far as Windows and the game know, until that key is pressed
        again. An extra key-up for a key that isn't down does nothing."""
        names = {"left", "right", "up", "down", "esc", "enter"} | {k for k in self.keys.values() if k}
        for k in names:
            try:
                _send(False, k)
            except Exception:
                pass                      # (a key name the driver doesn't know: skip it)

    def _loot_spam(self):
        """Tap pickup about every 0.5 s while a walk key is held, so items are picked up in
        passing (every ~0.1 s was a machine-gun of Z presses; every 1 s walked past too much)."""
        key = self.keys["pickup"]
        while not self.closed.is_set():
            try:
                walking = "left" in self.held or "right" in self.held
                key = self.keys["pickup"]          # (can be changed in the app)
                if (self.loot_while_walking and walking and not self.stop_event.is_set()
                        and is_foreground(self.vision.hwnd)):
                    _send(True, key)
                    time.sleep(random.uniform(0.03, 0.04))
                    _send(False, key)
                    # ~0.5 s from press to press walking about; ~0.3 s while walking to loot
                    fast = time.time() < self.loot_fast_until
                    time.sleep(random.uniform(*(LOOT_GAP_FAST if fast else LOOT_GAP)) - 0.035)
                else:
                    time.sleep(0.03)
            except Exception:
                time.sleep(0.1)

    def close(self):
        """Done with this controller: stop its pickup thread and the screen tracker on its
        Vision. Every run makes a new controller, and each one's threads ran on for good - after
        a few starts and stops several trackers grabbed the screen nonstop at once (lag, failed
        screen grabs, 2+ GB)."""
        self.closed.set()
        try:
            self.release_all()
        except Exception:
            pass
        tr = getattr(self.vision, "tracker", None)
        if tr is not None:
            tr.close()

    # --- low level -------------------------------------------------------
    def check_stop(self):
        if self.stop_event.is_set():
            self.release_all()
            raise Stopped("stopped by the user")

    guard_hook = None     # optional callable run before every key press (get21: chat-box fix)

    def _guard(self):
        self.check_stop()
        if self.guard_hook is not None:
            self.guard_hook()
        if not is_foreground(self.vision.hwnd):
            self.release_all()
            import ctypes
            u = ctypes.windll.user32
            h = u.GetForegroundWindow()
            buf = ctypes.create_unicode_buffer(256)
            u.GetWindowTextW(h, buf, 256)
            raise NotFocused(f"MapleStory lost focus to window '{buf.value}'; released all keys")

    def down(self, key):
        self._guard()
        _send(True, key)
        self.held.add(key)

    def up(self, key):
        _send(False, key)
        self.held.discard(key)

    def release_all(self):
        for k in list(self.held):
            self.up(k)

    def tap(self, key, hold=0.06, after=0.05):
        # +-20% jitter on every hold and pause (as auto-maple does) so timing isn't machine-exact
        self.down(key)
        time.sleep(hold * random.uniform(0.8, 1.2))
        self.up(key)
        time.sleep(after * random.uniform(0.8, 1.2))

    # --- actions ---------------------------------------------------------
    def jump(self):
        self.tap(self.keys["jump"])

    def attack(self, times=1, gap=0.45):
        """Swing - with the skill key (Slash Blast) while there's MP for it, else the plain
        attack. The hunter keeps self.mp up to date from the MP bar."""
        for _ in range(times):
            use = self._use_skill()
            self.tap(self.keys["skill"] if use else self.keys["attack"], after=gap)
            self.last_attack = time.time()
            if use:
                self.skill_uses += 1

    SWING_GAP = 0.45      # s from one swing to the next (attack/skill animation; 0.30 tested: same kills, presses ignored)

    def swing(self):
        """One swing (skill while MP lasts) that doesn't wait out the animation: the hunter
        keeps watching the screen meanwhile and swings again once can_swing() says so.
        attack() used to sleep 0.45 s after every swing - most of the time it was blind."""
        use = self._use_skill()
        self.tap(self.keys["skill"] if use else self.keys["attack"], after=0.0)
        self.last_attack = time.time()
        if use:
            self.skill_uses += 1
        self.swing_ready = time.time() + self.SWING_GAP * random.uniform(0.95, 1.05)

    def hold_swing(self):
        """Press and HOLD the swing key (skill while MP lasts). Call keep_swinging(key) all the
        while: the next swing then starts as soon as each one ends. Tapping instead gets ignored
        mid-windup (a slow weapon's swing is longer than SWING_GAP). Returns the key - let go
        with up(key)."""
        use = self._use_skill()
        key = self.keys["skill"] if use else self.keys["attack"]
        self.down(key)
        self.last_attack = self._pressed = time.time()
        if use:
            self.skill_uses += 1
        self.swing_ready = time.time() + 10.0        # (nothing else swings while it's held)
        return key

    KEY_REPEAT = 0.05    # s: a held key on a real keyboard is sent again and again

    def keep_swinging(self, key):
        """The held key once more, as a keyboard sends it: a swing starts on a press, not on the
        key being down. (Pressed once and held for 5 s: one swing. Sent again: 6, back to back;
        tested live 12-24. The bot stood in front of a snail until it was hit.)"""
        if time.time() - self._pressed >= self.KEY_REPEAT:
            self.down(key)
            self._pressed = time.time()

    SKILL_PROOF = 15     # skill presses with MP never going down = the key isn't a skill here
                         # (6 was too few: presses while climbing or being hit cast nothing -
                         # a Fighter lost Slash Blast 30 s into a run on Excavation Site I)
    SKILL_RETRY = 90     # s before trying the skill key again after giving up on it

    def _use_skill(self):
        """The skill key or the plain attack? (attack_mode: see hunt.attack_with)"""
        return self.attack_mode != "attack" and (self._skill_ok() or self.attack_mode == "skill")

    def _skill_ok(self):
        """Use the skill key? Only while there's MP for it - and only if pressing it really
        spends MP. A character without that skill (a Beginner: no Slash Blast) would
        otherwise "swing" with a key that does nothing (29 swings, 1 kill)."""
        skill = self.keys.get("skill")
        if getattr(self, "skill_off", False) and time.time() >= getattr(self, "_skill_retry_at", float("inf")):
            self.skill_off = False                        # try it again: the give-up may be wrong
            self._skill_mp_top, self._skill_tries = None, 0
        if not skill or self.mp is None or self.mp <= SKILL_MP_MIN or getattr(self, "skill_off", False):
            return False
        if getattr(self, "_skill_proven", None) == skill:
            return True                                   # seen spending MP: it's a skill for good
        top = getattr(self, "_skill_mp_top", None)
        if top is None or self.mp > top + 0.02:          # (MP regenerated: start counting again)
            self._skill_mp_top, self._skill_tries = self.mp, 0
        elif self.mp < top - 0.01:                        # it spends MP: it's a real skill
            self._skill_mp_top, self._skill_tries = self.mp, -10 ** 6
            self._skill_proven = skill
        self._skill_tries = getattr(self, "_skill_tries", 0) + 1
        if self._skill_tries > self.SKILL_PROOF and self.attack_mode == "skill":
            print(f"skill key {skill!r}: {self.SKILL_PROOF} presses and MP never went down - is the spell on that key?")
            self._skill_tries = -5 * self.SKILL_PROOF     # (say so again a good while later)
        elif self._skill_tries > self.SKILL_PROOF:
            self.skill_off = True
            self._skill_retry_at = time.time() + self.SKILL_RETRY
            print(f"skill key {skill!r}: {self.SKILL_PROOF} presses and MP never went down - "
                  "this character doesn't have that skill there; attacking with "
                  f"{self.keys['attack']!r} instead (trying it again in {self.SKILL_RETRY} s)")
            return False
        return True

    def can_swing(self):
        return time.time() >= getattr(self, "swing_ready", 0.0)

    def pickup(self):
        self.tap(self.keys["pickup"])

    def face(self, direction):
        """Turn left/right without (meaningfully) moving."""
        self.tap(direction, hold=0.03)

    NUDGE_TOL_EXACT = 0.25   # minimap px (~4 screen px) once the position is exact: a 0.05 s
                             # tap moves 2-7 px, so this window is always reachable

    def nudge_to(self, target_x, tol=0.6, max_taps=12):
        """Fine positioning with short taps (walking overshoots by 1-2 minimap px).
        With the exact position it learns as it goes: how far the last walk slid after the key
        was let go (-> slide_s, so the next walk brakes in the right place) and how far a tap
        moves this character (-> shorter taps for the last bit, instead of hopping across the
        spot from side to side)."""
        exact = self.vision.exact()
        if exact:
            tol = min(tol, self.NUDGE_TOL_EXACT)
            time.sleep(0.1)                   # (let a walk's slide finish before measuring)
            self._learn_slide()
        for _ in range(max_taps):
            pos = self.position()
            if pos is None:
                return False
            dx = target_x - pos[0]
            if abs(dx) <= tol:
                return True
            hold = 0.05
            if exact and self.tap_px:
                # a tap moves ~tap_px; for less than that hold it shorter (0.03 s barely moves)
                hold = min(0.05, max(0.03, 0.05 * abs(dx) / self.tap_px))
            self.tap("right" if dx > 0 else "left", hold=hold, after=0.12)
            if exact and hold >= 0.05:
                q = self.position()
                if q is not None:
                    moved = abs(q[0] - pos[0])
                    if 0.1 < moved < 3.0:
                        self.tap_px = moved if not self.tap_px else 0.7 * self.tap_px + 0.3 * moved
        return False

    slide_s = None      # learned seconds of walking speed slid after letting go (None: SLIDE_S)
    tap_px = None       # learned minimap px a 0.05 s tap moves
    _brake = None       # (time, x at let-go, speed, direction) of move_to's last early let-go

    def _learn_slide(self):
        """After a braked walk has come to rest: compare where it stopped with where it let go."""
        b, self._brake = self._brake, None
        if not b or time.time() - b[0] > 0.8 or b[2] < 3.0:
            return
        pos = self.position()
        if pos is None:
            return
        slid = (pos[0] - b[1]) * b[3]                   # px further on after letting go
        s = min(max(slid / b[2], 0.0), 0.3)
        cur = self.slide_s if self.slide_s is not None else self.SLIDE_S
        self.slide_s = 0.6 * cur + 0.4 * s

    def position(self):
        return self.vision.player()

    SLIDE_S = 0.09     # s of walking speed the character slides on after a walk key is let go
    TICK_EVERY = 0.3   # s between on_tick looks while walking (brain.py: 0.1)
    TICK_CLEAR = 0.5   # s of walking left: no on_tick checks this close (they're blind time)
    JUMP_RISE = 6.5    # minimap px a jump climbs at most (it rises ~5.5 - mapgraph.JUMP_UP):
                       # a wall rising higher than this from our feet isn't worth jumping at
    HOP_EVERY = (3.0, 10.0)   # s of walking between random hops (a person hops now and then);
                              # counted across walks, so a trip of short walks hops too
    HOP_MIN_LEFT = 14.0       # minimap px still to walk: no hop closer to the goal than this

    # ---- portals and doors
    OVER = (1.0, 1.0, 2.0, 2.0, 3.25, 3.25)   # minimap px walked past the portal, each way in turn
    COAST = 2.0        # minimap px kept from ledges and ropes: ~1.5 are still walked after we decide to stop
    UP_ZONE = 4.5      # minimap px from the portal: Up is held from here on

    def walk_over(self, x, gone, lo=-1e9, hi=1e9, where=None, unit=1.0, coast=None):
        """When one press of Up on the portal at x didn't take (never as the first try: with Up held it
        went on through the next portal, where one sets you down on another): walk across it and
        back, a bit further each time, with Up held (and sent again on every look) until
        gone(position) says it took us. The keys are let go at once then: with Up still down on
        the other side it could take us straight back.
        lo, hi: where Up may be held and the floor is ours (nav.up_room). where(): our (x, y), the
        minimap position if not given. unit: what a minimap px is in the units of x (indoors x is
        in screen px). False: not taken, or no room to walk about - the caller lines up instead."""
        where = where or self.position
        coast = self.COAST * unit if coast is None else coast
        lo, hi = lo + coast, hi - coast
        p = where()
        if gone(p):
            return True
        if p is None or not lo <= x <= hi:
            return False
        at = p[0]
        side = 1 if x - at > 0.3 * unit or (abs(x - at) <= 0.3 * unit and hi - x >= x - lo) else -1
        try:
            for over in self.OVER:
                goal = min(hi, max(lo, x + side * over * unit))
                d, other = ("right", "left") if side > 0 else ("left", "right")
                self.up(other)
                end = time.time() + 1.0 + abs(goal - at) / (5.0 * unit)
                while (goal - at) * side > 0 and time.time() < end:
                    if abs(at - x) <= self.UP_ZONE * unit and lo - coast <= at <= hi + coast:
                        self.down("up")
                    self.down(d)
                    time.sleep(0.015)
                    p = where()
                    if gone(p):
                        self.up("up")
                        self.up(d)
                        time.sleep(0.12)               # (a second look: one misread isn't a portal)
                        if gone(where()):
                            return True
                    at = p[0] if p is not None else at
                self.up(d)
                side = -side
            return False
        finally:
            for k in ("up", "left", "right"):
                self.up(k)

    @staticmethod
    def jumped(p0, far, speed=9.0):
        """gone() for walk_over: we're suddenly more than `far` away from where we were (walking
        makes `speed` a second), so a portal put us there."""
        last = [p0, time.time()]

        def gone(p):
            now = time.time()
            if p is None or last[0] is None:
                last[:] = [p or last[0], now]
                return False
            if max(abs(p[0] - last[0][0]), abs(p[1] - last[0][1])) > far + speed * (now - last[1]):
                return True
            last[:] = [p, now]
            return False
        return gone

    # the map's geometry from the game data (set by nav.Navigator; None = unknown map):
    # walls [(x, top, bottom)] and floors [(x0, y0, x1, y1)] in minimap px at grass level
    geo_walls = None
    geo_floors = None

    def _dot(self):
        import mapgraph
        return mapgraph.DOT_ABOVE_SURFACE

    def wall_ahead(self, pos, direction, reach=2.5):
        """How far (minimap px) the wall right ahead rises above our feet, or None if there's
        no wall there (or no game data). Stacked wall pieces count as one wall."""
        if not self.geo_walls or pos is None:
            return None
        x, y = pos
        feet = y + self._dot()
        s = 1 if direction == "right" else -1
        best = None
        for wx, top, bot in self.geo_walls:
            d = (wx - x) * s
            if -0.5 <= d <= reach and top < feet - 0.5 and bot >= feet - 3:
                best = max(best or 0.0, feet - top)
        return best

    def maybe_hop(self, pos, direction, left):
        """Walking with `direction` held, `left` minimap px still to go: hop now and then (the
        key stays down - it's a running hop). Only counts walking time; True if it hopped."""
        now = time.time()
        last = getattr(self, "_hop_seen", 0.0)
        self._hop_seen = now
        due = getattr(self, "_hop_due", None)
        if due is None:
            due = self._hop_due = random.uniform(*self.HOP_EVERY)
        if now - last < 0.5:
            self._hop_due = due = due - (now - last)          # (only time spent walking counts)
        if (due > 0 or not getattr(self, "random_hops", True) or left <= self.HOP_MIN_LEFT
                or not self.hop_ok(pos, direction)):
            return False
        self.jump()
        self._hop_due = random.uniform(*self.HOP_EVERY)
        return True

    def hop_ok(self, pos, direction, span=9.0):
        """A random hop here lands back on this floor: no wall ahead within the hop and no
        floor just overhead (a jump goes up through one-way floors and lands on them)."""
        if self.geo_floors is None or pos is None:
            return False                      # unknown map: don't risk it
        x, y = pos
        feet = y + self._dot()
        s = 1 if direction == "right" else -1
        lo, hi = sorted((x - 2 * s, x + span * s))
        for wx, top, bot in self.geo_walls or []:
            if lo <= wx <= hi and top < feet + 1 and bot > feet - 12:
                return False
        for x0, y0, x1, y1 in self.geo_floors:
            if x1 < lo or x0 > hi:
                continue
            for fx in (max(lo, x0), min(hi, x1)):
                fy = y0 + (y1 - y0) * (fx - x0) / (x1 - x0) if x1 > x0 else y0
                if feet - 9.0 < fy < feet - 1.0:
                    return False
        return True

    def move_to(self, target_x, tol=1.5, timeout=None, stuck_after=0.5, max_jumps=3, verbose=False,
                on_tick=None, tick_every=None, brake=True):
        """Walk horizontally until the player's minimap x is within tol of target_x.

        If progress stalls (a step or ledge in the way), jumps while still holding
        the direction, up to max_jumps times.
        on_tick(pos, direction) is called every tick_every s with the key still held (the
        character keeps walking while it looks, e.g. for monsters ahead); if it returns
        True the walk stops there and self.interrupted is set.
        Returns True on arrival, False on timeout / stuck / lost player dot / interrupted.
        """
        self.interrupted = False
        tick_every = self.TICK_EVERY if tick_every is None else tick_every
        exact = self.vision.exact()
        if timeout is None:
            pos = self.position()
            dist = abs(target_x - pos[0]) if pos else 50
            timeout = 4 + dist * 0.3  # walking is ~7 px/s, slower over steps
        start = time.time()
        last_x, last_change = None, time.time()
        held_dir = None
        jumps = 0
        hist = []                 # (t, x) over the last ~0.4 s: walking speed
        next_tick = time.time() + tick_every
        try:
            while time.time() - start < timeout:
                pos = self.position()
                if pos is None:
                    if verbose:
                        print("  player dot not found")
                    return False
                x = pos[0]
                now = time.time()
                hist.append((now, x))
                while len(hist) > 2 and now - hist[0][0] > 0.4:
                    hist.pop(0)
                dx = target_x - x
                speed = 0.0
                if held_dir and len(hist) >= 3 and now - hist[0][0] > 0.15:
                    v = (x - hist[0][1]) / (now - hist[0][0])
                    if (v > 0) == (dx > 0):          # still heading for it
                        speed = min(abs(v), 12.0)
                # with an exact position (screenpos.py) let go early by the slide: after the key
                # is released the character still slides ~12 px (0.09 s) at full walking speed
                slide_s = self.slide_s if self.slide_s is not None else self.SLIDE_S
                slide = speed * slide_s if exact and brake else 0.0
                if abs(dx) <= tol + slide:
                    if slide > 0:
                        self._brake = (now, x, speed, 1 if dx > 0 else -1)
                    return True
                want = "right" if dx > 0 else "left"
                if held_dir != want:
                    if held_dir:
                        self.up(held_dir)
                    held_dir = want
                    hist = hist[-1:]
                self.down(want)  # re-send like keyboard autorepeat
                if on_tick is not None and now >= next_tick and abs(dx) > tol + max(speed, 7.0) * self.TICK_CLEAR:
                    # the key stays down while this runs: the character keeps walking
                    if on_tick(pos, want):
                        self.interrupted = True
                        return False
                    next_tick = time.time() + tick_every
                    last_change = time.time()       # (blind time isn't being stuck)
                    continue
                if not jumps and self.maybe_hop(pos, want, abs(dx)):
                    last_change = time.time()       # (a hop on the way, still walking)
                    continue
                if jumps and abs(x - jump_x) >= 3:
                    jumps = 0  # cleared the obstacle: only count consecutive failed jumps
                if last_x is None or abs(x - last_x) >= 0.5:
                    last_x, last_change = x, time.time()
                elif time.time() - last_change > stuck_after:
                    rise = self.wall_ahead(pos, want)
                    if rise is not None and rise > self.JUMP_RISE:
                        # the game data says a wall stands here, too high to jump: jumping at
                        # it only looks odd - give up on this walk at once
                        if verbose or not getattr(self, "_wall_said", None) == round(x):
                            print(f"  a wall {rise:.0f} px high blocks the way {want} at x={x:.1f} - "
                                  "too high to jump, not trying")
                            self._wall_said = round(x)
                        return False
                    if jumps >= max_jumps:
                        if verbose:
                            print(f"  stuck at x={x:.1f} after {jumps} jumps")
                        return False
                    jumps += 1
                    jump_x = x
                    if verbose:
                        print(f"  blocked at x={x:.1f}, jumping ({jumps}/{max_jumps})")
                    self.jump()
                    last_change = time.time()
                time.sleep(0.015)
            return False
        finally:
            if held_dir:
                self.up(held_dir)
