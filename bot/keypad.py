"""Playing with the mouse only: what the buttons of the on-screen keys do (ui/keypad.py draws them).

A button holds its keys as long as the mouse button is down, sent through the same driver as the
bot's. Combos are the bot's own moves: Down + jump to drop, a run and jump with Up
to catch a rope. A plain key can also be locked down (right-click), to walk while clicking another.
No window in here, and the game is only reached through `Pad`'s functions: the tests swap them.
"""
import ctypes
import queue
import threading
import time

ARROWS = {"left": "right", "right": "left", "up": "down", "down": "up"}     # each with its opposite
SHORTEST = 0.10        # s a key is down at least: a quick click is over before the game looks
REPEAT_AFTER, REPEAT = 0.30, 0.05    # s: a held key is sent again and again, as a keyboard does (an
                                     # attack key pressed once and held gives one swing)
CROUCH = 0.12          # s of Down before the jump, or it's a normal jump (nav._drop_once)
TAP = 0.07             # s the jump key is down inside a combo
FLIGHT = 0.55          # s a jump holds its direction: let go before a caught rope's top, or it walks off there


def moves(keys):
    """{button: steps}. A step is "+key" (down), "-key" (up) or seconds to wait; keys still down after the
    last step stay down until the mouse button is let go. keys: {"jump": its key, ...}."""
    jump = keys["jump"]
    hop = [f"+{jump}", TAP, f"-{jump}"]
    return {
        "jump_left": ["+left", 0.02, f"+{jump}"], "jump_right": ["+right", 0.02, f"+{jump}"],
        "rope_up": [*hop, "+up"],
        "rope_left": ["+left", 0.02, *hop, "+up", FLIGHT, "-left"],
        "rope_right": ["+right", 0.02, *hop, "+up", FLIGHT, "-right"],
        "drop": ["+down", CROUCH, *hop, "-down"],
    }


def _game():
    import capture
    return capture.find_window()


def _in_front(hwnd):
    import capture
    return capture.is_foreground(hwnd)


def _to_front(hwnd):
    import capture
    return capture.focus(hwnd)


def _mouse_down():
    """Is a mouse button really down? (The window can miss it being let go.)"""
    state = ctypes.windll.user32.GetAsyncKeyState
    return bool((state(1) | state(2)) & 0x8000)


def _driver():
    """The bot's way of sending a key: send(down, key)."""
    import interception
    from controller import _KEY_LOCK
    interception.auto_capture_devices(keyboard=True, mouse=False)

    def send(down, key):                  # (not controller._send: that notes every key for the log of a fall,
        with _KEY_LOCK:                   # and what someone types here is nobody's business)
            (interception.key_down if down else interception.key_up)(key, delay=0)
    return send


class Pad:
    """Presses the keys, in a thread of its own (the combos take time). say(text): for the user, "" =
    all well. busy(): True while the bot plays - two of them would fight over the keys."""

    def __init__(self, keys, say=lambda text: None, busy=lambda: False, send=None, game=_game, in_front=_in_front,
                 to_front=_to_front, mouse_down=_mouse_down):
        self.keys, self.say, self.busy, self.send = keys, say, busy, send
        self.game, self.in_front, self.to_front, self.mouse_down = game, in_front, to_front, mouse_down
        self.moves = moves(keys)
        self.down = []                    # keys down now, the last pressed at the end
        self.locked = []                  # ... of them the ones locked down
        self.once = set()                 # ... and of those the ones that wait for the next key only
        self.hwnd = None
        self.todo = queue.Queue()
        self.let_go = threading.Event()
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name="keypad")
        self.thread.start()

    # ---- from the window --------------------------------------------------------------------------
    def press(self, name):
        """The mouse button went down on this button (a combo, or a key's name)."""
        self.let_go = threading.Event()   # (each press its own: a click right after isn't let go by the last)
        self.todo.put((name, False, self.let_go))

    def release(self):
        self.let_go.set()

    def lock(self, key, once=False):
        """Down until locked again (or pressed). once: only for the next key, as Shift is for typing."""
        self.todo.put((key, "once" if once else True, None))

    def close(self):
        self.closed.set()
        self.let_go.set()
        self.todo.put(None)
        self.thread.join(timeout=2)
        self.all_up()

    # ---- the keys ---------------------------------------------------------------------------------
    def key(self, down, name):
        if down:
            other = ARROWS.get(name)
            if other in self.down:
                self.key(False, other)
            self.send(True, name)
            if name not in self.down:
                self.down.append(name)
        else:
            self.send(False, name)
            self.down = [k for k in self.down if k != name]
            self.locked = [k for k in self.locked if k != name]
            self.once.discard(name)

    def all_up(self):
        for k in list(self.down):
            self.key(False, k)

    def ready(self):
        """The game is in front to take the keys (brought there if it isn't)."""
        if self.busy():
            self.say("The bot is playing. Stop it first.")
            return False
        try:
            if self.send is None:
                self.send = _driver()
            self.hwnd = self.game()
            if not self.in_front(self.hwnd) and not self.to_front(self.hwnd):
                self.say("Click into MapleStory once, then try again.")
                return False
        except Exception as e:
            self.say("MapleStory isn't open." if type(e).__name__ == "GameGone" else f"Can't press keys: {e}")
            return False
        self.say("")
        return True

    def lost(self):
        """Another window came to the front, or the bot started: nothing may stay down."""
        if self.busy() or not self.in_front(self.hwnd):
            self.all_up()
            return True
        return False

    def run(self):
        while not self.closed.is_set():
            try:
                job = self.todo.get(timeout=REPEAT if self.locked else None)
            except queue.Empty:
                if not self.lost() and self.locked[-1] not in ARROWS and self.locked[-1] not in self.once:
                    self.send(True, self.locked[-1])          # (a locked attack key keeps swinging)
                continue
            if job is None:
                break
            name, lock, let_go = job
            try:
                if name in self.locked:                       # (either mouse button unlocks it)
                    self.key(False, name)
                elif self.ready():
                    if lock:
                        self.key(True, name)
                        self.locked.append(name)
                        if lock == "once":
                            self.once.add(name)
                    else:
                        self.play(name, let_go)
                        for k in list(self.once):
                            self.key(False, k)
            except Exception as e:
                self.all_up()
                self.say(f"Can't press keys: {e}")
            finally:
                self.todo.task_done()

    def play(self, name, let_go):
        """One button, from the press until the mouse button is let go."""
        before, start, last = list(self.locked), time.time(), None
        for step in self.moves.get(name, [f"+{name}"]):
            if isinstance(step, float):
                time.sleep(step)
                if self.lost():
                    return
            else:
                self.key(step[0] == "+", step[1:])
                if step[0] == "+":
                    last, start = step[1:], time.time()
        again = time.time() + REPEAT_AFTER
        while time.time() < start + SHORTEST or not (let_go.is_set() or self.closed.is_set()):
            time.sleep(0.01)
            if self.lost():
                return
            if time.time() >= start + SHORTEST and not self.mouse_down():
                break
            if time.time() >= again and last in self.down and last not in ARROWS:
                self.send(True, last)
                again = time.time() + REPEAT
        for k in list(self.down):
            if k not in before:
                self.key(False, k)
