"""The on-screen keys: the game played with the mouse alone. bot/keypad.py presses them.

The window never takes the focus - clicked like any other, it would take it from the game, which then
gets no keys (widgets.leave_front). Beside the moves there's a whole keyboard for
typing, hidden until it's asked for."""
import ctypes
import json
import tkinter as tk
from ctypes import wintypes

import keypad
from keypad import ARROWS
from ui import config, widgets
from ui import theme as t

PLACE = config.ROOT / "logs" / "keypad.json"      # where the window was left
NAMES = {"left": "←", "right": "→", "up": "↑", "down": "↓", "pageup": "PgUp", "pagedown": "PgDn", "insert": "Ins",
         "delete": "Del", "backspace": "⌫", "capslock": "Caps", "space": "Space"}
SPARE = ("enter", "esc", "shift", "alt", "insert", "home", "pageup", "delete", "end", "pagedown")
KEY_W, KEY_H, GAP = 74, 46, 5
UNIT, ROW_H = 44, 36                               # px of the whole keyboard: a letter key with its gap, a row
BOARD = (("esc", *(f"f{i}" for i in range(1, 13)), ("delete", 2)),              # a key, or (key, its width in letters)
         (*"`1234567890-=", ("backspace", 2)),
         (("tab", 1.5), *"qwertyuiop[]", ("\\", 1.5)),
         (("capslock", 1.75), *"asdfghjkl;'", ("enter", 2.25)),
         (("shift", 2.5), *"zxcvbnm,./", ("up", 1), ("pageup", 1.5)),
         (("ctrl", 1.5), ("alt", 1.5), ("space", 7.5), "left", "down", "right", ("pagedown", 1.5)))
SHIFTED = dict(zip("`1234567890-=[]\\;',./", '~!@#$%^&*()_+{}|:"<>?'))
WAITING = ("shift", "ctrl", "alt")                 # on the whole keyboard: one click, and they wait for the next key


def shown(key):
    return NAMES.get(key, key.capitalize() if len(key) > 1 else key.upper())


def keys_of(s):
    """The keys to press, from the app's settings (blank there: the game's usual ones)."""
    cls = (s.get("profiles") or {}).get(s.get("profile"), {})
    k = {**{"jump": "space", "attack": "ctrl", "pickup": "z"}, **{n: v for n, v in (s.get("keys") or {}).items() if v}}
    return {**k, "skill": cls.get("skill") or "c", "chair": cls.get("chair") or "j", "npc": k.get("npc") or "n",
            "hp": s.get("potion_key") or "end", "mp": s.get("mp_potion_key") or "pagedown"}


def layout(k):
    """Two blocks of rows and the row under them: [(button, big text, small text)]. A button is a combo of
    keypad.moves() or a key."""
    j, one = shown(k["jump"]), lambda name, note: (k[name], shown(k[name]), note)
    move = [[("rope_left", "Rope ←", f"{j} ↑ ←"), ("rope_up", "Rope ↑", f"{j} ↑"), ("rope_right", "Rope →", f"{j} ↑ →")],
            [("jump_left", "Jump ←", f"{j} ←"), one("jump", "jump"), ("jump_right", "Jump →", f"{j} →")],
            [("left", "←", ""), ("up", "↑", ""), ("right", "→", "")],
            [("drop", "Drop", f"↓ {j}"), ("down", "↓", ""), one("pickup", "pick up")]]
    single = [one("attack", "attack"), one("skill", "skill"), one("hp", "HP potion"), one("mp", "MP potion"),
              one("npc", "talk"), one("chair", "chair"), *((n, shown(n), "") for n in SPARE)]
    seen, keys = {k["jump"], k["pickup"], *ARROWS}, []
    for b in single:                                           # (two uses on one key: one button)
        if b[0] not in seen:
            seen.add(b[0])
            keys.append(b)
    act, rest = [keys[i:i + 2] for i in range(0, 8, 2)], keys[8:]
    return move, act, rest


class Key(widgets.Drawn):
    """One key. It lights up while it's down."""
    own = dict(text="", note="", width=KEY_W, height=KEY_H, lit=False)

    def paint(self, w, h):
        o = self.o
        fill = t.SPARK if o["lit"] else t.HOVER if self.over else t.RAISED
        widgets.rounded(self, (0, 0, w, h), widgets.px(6), fill, self.behind)
        big, note = t.font(13, True), o["note"]
        self.create_text(w // 2, h // 2 - (widgets.px(7) if note else 0), text=o["text"], font=widgets.pixels(big), fill=t.FG)
        if note:
            self.create_text(w // 2, h // 2 + widgets.px(10), text=note, font=widgets.pixels(t.font(10)),
                             fill=t.FG if o["lit"] else t.MIST)


class Keypad:
    def __init__(self, root, settings, busy, on_close=lambda: None):
        self.on_close, self.said, self.keys, self.typing = on_close, "", {}, []
        keys = keys_of(settings)
        self.pad = keypad.Pad(keys, say=lambda text: setattr(self, "said", text), busy=busy)
        self.held = None                                       # the button the mouse is down on
        self.win = win = tk.Toplevel(root, bg=t.CARBON)
        win.withdraw()
        win.fill = t.CARBON
        win.title("Mesos Watch keys")
        win.overrideredirect(True)
        pad = self.main = t.clear_frame(win)
        pad.grid(row=0, column=1, sticky="n")
        bar = t.clear_frame(pad)
        bar.pack(fill="x", padx=10, pady=(6, 4))
        name = t.label(bar, "Click keys", 13, True)
        name.pack(side="left")
        t.button(bar, "✕", self.close, "ghost", width=28, height=24).pack(side="right")
        self.btn_board = t.button(bar, "Keyboard", self.toggle_board, height=24)
        self.btn_board.pack(side="right", padx=(0, 4))
        self.note = t.label(bar, self.HINT, 11, color=t.MIST)
        self.note.pack(side="left", padx=(10, 0))
        self.drag(win, pad, bar, name, self.note)
        move, act, rest = layout(keys)
        body = t.clear_frame(pad)
        body.pack(padx=10)
        for n, block in enumerate((move, act)):
            f = t.clear_frame(body)
            f.pack(side="left", padx=(0 if n == 0 else 14, 0))
            for r, row in enumerate(block):
                for c, (button, text, small) in enumerate(row):
                    self.add(f, button, text, small).grid(row=r, column=c, padx=(0, GAP if c < len(row) - 1 else 0), pady=(0, GAP))
        f = t.clear_frame(pad)
        f.pack(fill="x", padx=10, pady=(6, 10))
        for c, (button, text, small) in enumerate(rest):
            f.columnconfigure(c, weight=1)
            self.add(f, button, text, small, width=40, height=30).grid(row=0, column=c, sticky="ew",
                                                                       padx=(0, GAP if c < len(rest) - 1 else 0))
        self.board, self.left = None, 0                       # the whole keyboard, and its px left of the moves
        self.at, open_ = self.place()
        if open_:
            self.build_board()
        self.put()
        h, u = widgets.handle(win), widgets._user32
        u.SetWindowLongPtrW(h, -20, u.GetWindowLongPtrW(h, -20) | widgets.TOOLWINDOW)           # (not on the taskbar)
        widgets.leave_front(win)
        win.deiconify()
        win.attributes("-topmost", True)
        self.refresh()

    HINT = "hold, or right-click to lock"

    def add(self, parent, button, text, note, **size):
        k = self.keys[button] = Key(parent, text=text, note=note, **size)
        self.wire(k, button)
        return k

    def wire(self, k, button, once=False):
        """What the mouse does on the key. once: a click makes it wait for the next key."""
        k.name = button
        k.bind("<ButtonPress-1>", lambda e: self.pad.lock(button, once=True) if once else self.press(k))
        k.bind("<ButtonRelease-1>", lambda e: self.release())
        k.bind("<ButtonPress-3>", lambda e: self.press(k) if button in self.pad.moves else self.pad.lock(button))
        k.bind("<ButtonRelease-3>", lambda e: self.release())

    # ---- the whole keyboard -------------------------------------------------------------------------
    def build_board(self):
        f = self.board = t.clear_frame(self.win)
        bar = t.clear_frame(f)
        bar.pack(fill="x", padx=10, pady=(6, 4))
        name = t.label(bar, "Keyboard", 13, True)
        name.pack(side="left")
        note = t.label(bar, "Shift, Ctrl and Alt wait for the next key", 11, color=t.MIST, height=24)
        note.pack(side="left", padx=(10, 0))
        self.drag(f, bar, name, note)
        rows = t.clear_frame(f, width=15 * UNIT - GAP, height=len(BOARD) * (ROW_H + GAP) - GAP)
        rows.pack(padx=10, pady=(0, 10))
        for r, row in enumerate(BOARD):
            x = 0
            for key in row:
                key, wide = key if isinstance(key, tuple) else (key, 1)
                k = Key(rows, text=shown(key), width=1, height=1)
                k.place(x=widgets.px(x * UNIT), y=widgets.px(r * (ROW_H + GAP)), width=widgets.px(wide * UNIT - GAP),
                        height=widgets.px(ROW_H))
                self.wire(k, key, once=key in WAITING)
                self.typing.append(k)
                x += wide

    def toggle_board(self):
        """Show or hide the whole keyboard. The moves stay where they are."""
        self.release()
        if self.board:
            self.board.destroy()
            self.board, self.typing = None, []
        else:
            self.build_board()
        self.put()
        self.remember()

    def press(self, k):
        self.held = k
        self.pad.press(k.name)
        self.light()

    def release(self):
        if self.held:
            self.held = None
            self.pad.release()
            self.light()

    def light(self):
        locked = self.pad.locked
        for k in (*self.keys.values(), *self.typing):
            on = k is self.held or k.name in locked
            text = k.o["text"]
            if k.name in SHIFTED:
                text = SHIFTED[k.name] if "shift" in locked else shown(k.name)
            if k.o["lit"] != on or k.o["text"] != text:
                k.configure(lit=on, text=text)

    def refresh(self):
        self.light()
        t.put(self.note, text=self.said or self.HINT, text_color=t.EMBER if self.said else t.MIST)
        self.job = self.win.after(120, self.refresh)

    # ---- where it is ------------------------------------------------------------------------------
    def place(self):
        """((x, y) of the moves or None, is the whole keyboard open): how it was left."""
        try:
            x, y, *more = json.loads(PLACE.read_text())
            return (int(x), int(y)), bool(more and more[0])
        except (OSError, ValueError, TypeError):
            return None, False

    @staticmethod
    def screen(x, y):
        """(left, top, right, bottom) of the screen nearest to a spot, without the taskbar."""
        class Info(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("all", wintypes.RECT), ("work", wintypes.RECT), ("flags", wintypes.DWORD)]
        u = ctypes.WinDLL("user32")
        u.MonitorFromPoint.restype, u.MonitorFromPoint.argtypes = ctypes.c_void_p, (wintypes.POINT, wintypes.DWORD)
        u.GetMonitorInfoW.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        i = Info(ctypes.sizeof(Info))
        u.GetMonitorInfoW(u.MonitorFromPoint(wintypes.POINT(x, y), 2), ctypes.byref(i))
        return i.work.left, i.work.top, i.work.right, i.work.bottom

    def put(self):
        """The moves where they were left (at first: at the bottom right), the whole keyboard on the side with
        room for it, all of it on one screen."""
        self.win.update_idletasks()
        w, h = self.main.winfo_reqwidth(), self.main.winfo_reqheight()
        x, y = self.at or (self.win.winfo_screenwidth() - w - 24, self.win.winfo_screenheight() - h - 72)
        x0, y0, x1, y1 = self.screen(x + w // 2, y + h // 2)
        x, y = min(max(x, x0), x1 - w), min(max(y, y0), y1 - h)
        more = self.left = 0
        if self.board:
            more = self.board.winfo_reqwidth()
            if x + w + more > x1 and x - x0 > x1 - x - w:     # (no room at the right, and more at the left)
                self.left = more
            self.board.grid(row=0, column=0 if self.left else 2, sticky="n")
        self.win.update_idletasks()
        self.at = x, y
        self.win.geometry(f"+{max(x0, min(x - self.left, x1 - w - more))}+{y}")

    def drag(self, *parts):
        for w in parts:
            w.bind("<ButtonPress-1>", self.grab)
            w.bind("<B1-Motion>", self.move)
            w.bind("<ButtonRelease-1>", lambda e: self.moved())

    def grab(self, e):
        self.hold = e.x_root - self.win.winfo_x(), e.y_root - self.win.winfo_y()

    def move(self, e):
        self.win.geometry(f"+{e.x_root - self.hold[0]}+{e.y_root - self.hold[1]}")

    def moved(self):
        self.at = self.win.winfo_x() + self.left, self.win.winfo_y()
        self.remember()

    def remember(self):
        try:
            PLACE.parent.mkdir(exist_ok=True)
            PLACE.write_text(json.dumps([*self.at, int(self.board is not None)]))
        except OSError:
            pass

    def close(self):
        self.pad.close()
        self.win.after_cancel(self.job)
        self.win.destroy()
        self.on_close()
