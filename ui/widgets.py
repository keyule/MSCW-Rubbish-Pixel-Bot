"""The window's controls: rounded panels, buttons, switches, sliders... Drawn with Tkinter, which comes
with Python, so the window needs no other package (it was built on CustomTkinter until 12-26).
Sizes are for a screen at 100%; SCALE makes them fit the size Windows is set to."""
import ctypes
import time
import tkinter as tk
import tkinter.font as tkfont

from PIL import Image, ImageDraw, ImageTk

SCALE = 1.0
FADED = "#999999"              # text of a control that's switched off


def px(n):
    return int(round(n * SCALE))


def pixels(font):
    """(face, size, ...) with the size in screen pixels (Tk: a negative number)."""
    return (font[0], -px(font[1]), *font[2:])


def fill_of(w):
    """The colour behind a control that stands on `w`."""
    try:
        return getattr(w, "fill", None) or w.cget("bg")
    except tk.TclError:                                        # (a ttk frame has no colour of its own)
        return "#1a1a1a"


# ---- pictures: kept per window, or every hover would draw them anew ----------------------------------
def kept(w, key, make):
    store = w._root().__dict__.setdefault("_kept", {})
    if key not in store:
        store[key] = ImageTk.PhotoImage(make(), master=w._root())
    return store[key]


def corner(w, r, bw, fill, border, behind, right, low):
    """One rounded corner, r px big."""
    def make(k=8):
        im = Image.new("RGB", (r * k, r * k), behind)
        x, y, d = -r * k * right, -r * k * low, ImageDraw.Draw(im)
        for inset, colour in ((0, border if bw else fill), (bw, fill)):
            d.ellipse((x + inset * k, y + inset * k, x + (2 * r - inset) * k - 1, y + (2 * r - inset) * k - 1), fill=colour)
        return im.resize((r, r), Image.BOX)
    return kept(w, ("corner", r, bw, fill, border, behind, right, low), make)


def rounded(cv, box, r, fill, behind, border=None, bw=0, tag="shape"):
    """A rounded rectangle on the canvas `cv`. behind: the colour outside it, or one for each corner
    (left top, right top, right bottom, left bottom)."""
    x0, y0, x1, y1 = box
    r = min(r, (x1 - x0) // 2, (y1 - y0) // 2)
    if bw:
        cv.create_rectangle(x0, y0, x1, y1, fill=border, outline="", tags=tag)
    cv.create_rectangle(x0 + bw, y0 + bw, x1 - bw, y1 - bw, fill=fill, outline="", tags=tag)
    if r > 0:
        behind = (behind,) * 4 if isinstance(behind, str) else behind
        for (right, low), c in zip(((0, 0), (1, 0), (1, 1), (0, 1)), behind):
            cv.create_image(x1 - r if right else x0, y1 - r if low else y0, anchor="nw", tags=tag,
                            image=corner(cv, r, bw, fill, border, c, right, low))


def disc(w, size, colour):
    """A round knob."""
    def make(k=8):
        im = Image.new("RGBA", (size * k, size * k), colour + "00")
        ImageDraw.Draw(im).ellipse((0, 0, size * k - 1, size * k - 1), fill=colour)
        return im.resize((size, size), Image.BOX)
    return kept(w, ("disc", size, colour), make)


def arrow(w, size, colour):
    """The small v on a picker."""
    def make(k=8):
        n, line = size * k, size * k // 4
        im = Image.new("RGBA", (n, n), colour + "00")
        d, pts = ImageDraw.Draw(im), ((line / 2, n * .36), (n / 2, n * .64), (n - line / 2, n * .36))
        d.line(pts, fill=colour, width=line, joint="curve")
        for x, y in pts:
            d.ellipse((x - line / 2, y - line / 2, x + line / 2, y + line / 2), fill=colour)
        return im.resize((size, size), Image.BOX)
    return kept(w, ("arrow", size, colour), make)


class Picture:
    """A picture for a button, `size` px wide and high."""

    def __init__(self, im, size):
        self.im, self.size = im, size

    def on(self, w):
        n = px(self.size)
        return kept(w, ("picture", self, n), lambda: self.im.resize((n, n)))


# ---- the window --------------------------------------------------------------------------------------
def dark_title(win):
    """Windows' own title bar in black."""
    try:
        win.update_idletasks()
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.windll.user32.GetParent(win.winfo_id()), 20,
                                                   ctypes.byref(ctypes.c_int(1)), 4)
    except Exception:                                          # (an older Windows: a light one)
        pass


_user32 = ctypes.WinDLL("user32")               # (our own: the argument types below are for these calls only)
_Answer = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t)
for _name, _back, _args in (("GetParent", ctypes.c_void_p, (ctypes.c_void_p,)), ("GetForegroundWindow", ctypes.c_void_p, ()),
                            ("SetForegroundWindow", ctypes.c_int, (ctypes.c_void_p,)),
                            ("GetWindowLongPtrW", ctypes.c_ssize_t, (ctypes.c_void_p, ctypes.c_int)),
                            ("SetWindowLongPtrW", ctypes.c_ssize_t, (ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t)),
                            ("CallWindowProcW", ctypes.c_ssize_t, (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                                                   ctypes.c_size_t, ctypes.c_ssize_t))):
    _f = getattr(_user32, _name)
    _f.restype, _f.argtypes = _back, _args
_quiet = {}                    # {window handle: [the function that answers for it, on?]} (kept: Windows calls it)
MOUSEACTIVATE, TITLE_PRESSED, GONE, NOT_ME, INSIDE = 0x21, 0xa1, 0x82, 3, 1
NOACTIVATE, TOOLWINDOW, APPWINDOW = 0x08000000, 0x80, 0x40000


def handle(win):
    """Windows' handle of a whole window."""
    return _user32.GetParent(win.winfo_id()) or win.winfo_id()


def in_front():
    """The window in front: None for a moment while Windows changes it."""
    return _user32.GetForegroundWindow()


def leave_front(win, on=True):
    """While `on`, a click into `win` leaves the window in front where it is: the keys go on to that one. (A click on
    its title bar still brings it to the front.) It takes two things: the style, or Windows takes the front away from
    the other window before it even asks; and "no" to that question, where Tk always says yes."""
    hwnd = handle(win)
    if hwnd not in _quiet:
        before = _user32.GetWindowLongPtrW(hwnd, -4)
        now = _quiet[hwnd] = [None, on]

        def answer(h, msg, w, more):                           # (no Tk calls in here: Tk may be in the middle of one)
            if now[1] and msg == MOUSEACTIVATE and more & 0xffff == INSIDE:
                return NOT_ME
            if now[1] and msg == TITLE_PRESSED:
                _user32.SetForegroundWindow(h)
            elif msg == GONE:
                _quiet.pop(h, None)                            # (its handle may be used again)
            return _user32.CallWindowProcW(before, h, msg, w, more)
        now[0] = _Answer(answer)
        _user32.SetWindowLongPtrW(hwnd, -4, ctypes.cast(now[0], ctypes.c_void_p).value)
    _quiet[hwnd][1] = on
    style = _user32.GetWindowLongPtrW(hwnd, -20)
    want = style | NOACTIVATE if on else style & ~NOACTIVATE
    if not style & TOOLWINDOW:
        want |= APPWINDOW                                      # (or the style takes it off the taskbar)
    if want != style:
        _user32.SetWindowLongPtrW(hwnd, -20, want)


def take_keys(w):
    """`w` is about to be typed into: its window has to be the one in front after all."""
    if w.winfo_viewable() and in_front() != handle(w.winfo_toplevel()):
        w.focus_force()


class Window(tk.Tk):
    """Stays hidden until mainloop(), so it comes up finished."""

    def __init__(self, fg_color):
        super().__init__()
        self.withdraw()
        self.fill = fg_color
        self.configure(bg=fg_color)
        dark_title(self)
        for kind in ("Entry", "TEntry", "TCombobox", "Text"):
            self.bind_class(kind, "<Button-1>", lambda e: take_keys(e.widget), add="+")

    def mainloop(self, n=0):
        self.deiconify()
        super().mainloop(n)


def ask(root, title, text, button, colours):
    """A small window that asks for a line of text: the text, or None. colours: fg_color, entry_fg_color,
    entry_border_color."""
    win, got = tk.Toplevel(root, bg=colours["fg_color"]), []
    win.withdraw()
    win.title(title)
    win.resizable(False, False)
    win.transient(root)
    win.columnconfigure((0, 1), weight=1)
    font = ("Segoe UI", 13)
    Label(win, text=text, width=300, font=font, wraplength=300).grid(row=0, column=0, columnspan=2, padx=20, pady=20,
                                                                     sticky="ew")
    e = Entry(win, width=230, font=font, fg_color=colours["entry_fg_color"], border_color=colours["entry_border_color"],
              border_width=2)
    e.grid(row=1, column=0, columnspan=2, padx=20, pady=(0, 20), sticky="ew")

    def ok(_e=None):
        got.append(e.get())
        win.destroy()
    for i, (name, do) in enumerate((("Ok", ok), ("Cancel", win.destroy))):
        Button(win, text=name, command=do, width=100, font=font, **button).grid(
            row=2, column=i, padx=(20, 10) if i == 0 else (10, 20), pady=(0, 20), sticky="ew")
    e.bind("<Return>", ok)
    win.bind("<Escape>", lambda _e: win.destroy())
    dark_title(win)
    win.geometry(f"+{root.winfo_rootx() + max(0, root.winfo_width() - win.winfo_reqwidth()) // 2}"
                 f"+{root.winfo_rooty() + max(0, root.winfo_height() - win.winfo_reqheight()) // 3}")
    win.deiconify()
    win.attributes("-topmost", True)
    win.grab_set()
    e.focus_force()
    root.wait_window(win)
    return got[0] if got else None


# ---- what they share ---------------------------------------------------------------------------------
class Spaced:
    """The space around it grows with the screen's scale."""

    @staticmethod
    def spaced(k):
        for name in ("padx", "pady"):
            if name in k:
                v = k[name]
                k[name] = tuple(px(x) for x in v) if isinstance(v, (tuple, list)) else px(v)
        return k

    def pack(self, **k):
        super().pack(**self.spaced(k))

    def grid(self, **k):
        super().grid(**self.spaced(k))


class Frame(Spaced, tk.Frame):
    """A panel: plain, or rounded with a border. "transparent" = the colour of what it stands on."""

    def __init__(self, parent, width=200, height=200, corner_radius=0, fg_color="transparent", border_width=0,
                 border_color=None):
        self.behind = fill_of(parent)
        self.fill = self.behind if fg_color == "transparent" else fg_color
        super().__init__(parent, width=px(width), height=px(height), bg=self.fill)
        self.look = [px(corner_radius), px(border_width), border_color]
        self.back = None
        if corner_radius or border_width:                      # (made first: it lies under everything put on it)
            self.back = tk.Canvas(self, highlightthickness=0, bd=0, bg=self.fill)
            self.back.place(x=0, y=0, relwidth=1, relheight=1)
            self.back.bind("<Configure>", lambda e: self.draw())

    def draw(self):
        w, h = self.back.winfo_width(), self.back.winfo_height()
        if w > 1 and h > 1:
            r, bw, border = self.look
            self.back.delete("all")
            rounded(self.back, (0, 0, w, h), r, self.fill, self.behind, border, bw)

    def configure(self, **k):
        for name in ("width", "height"):
            if name in k:
                k[name] = px(k[name])
        super().configure(**k)


class Label(Spaced, tk.Label):
    """Text. width, height: at least that many px (an invisible picture under the text holds the space,
    and makes Tk count in px)."""

    def __init__(self, parent, text="", width=0, height=28, font=("Segoe UI", 13), text_color="#ffffff",
                 fg_color="transparent", wraplength=0, **k):
        self.fill = fill_of(parent) if fg_color == "transparent" else fg_color
        super().__init__(parent, bd=0, padx=0, pady=0, highlightthickness=0, compound="center", bg=self.fill, **k)
        self.least, self.face = width, None
        n = px(height)
        super().configure(image=kept(self, ("strut", n), lambda: Image.new("RGBA", (1, n))))
        self.configure(text=text, font=font, text_color=text_color, wraplength=wraplength)

    def configure(self, **k):
        if "text_color" in k:
            k["fg"] = k.pop("text_color")
        if "font" in k:
            k["font"] = self.face = pixels(k["font"])
        if "wraplength" in k:
            k["wraplength"] = px(k["wraplength"])
        super().configure(**k)
        if self.least > 1 and ("text" in k or "font" in k):
            f = tkfont.Font(self, font=self.face)
            super().configure(width=max(px(self.least), *(f.measure(line) for line in self.cget("text").split("\n"))))


class Drawn(Spaced, tk.Canvas):
    """A control that draws itself. `own`: its options, and what they are unless given."""
    own = {}

    def __init__(self, parent, **k):
        if set(k) - set(self.own):
            raise TypeError(f"{type(self).__name__} has no {', '.join(sorted(set(k) - set(self.own)))}")
        self.behind = fill_of(parent)
        super().__init__(parent, highlightthickness=0, bd=0, bg=self.behind)
        self.o, self.over, self.traced = {**self.own, **k}, False, None
        self.bind("<Configure>", lambda e: self.draw())
        self.bind("<Enter>", lambda e: self.hover(True))
        self.bind("<Leave>", lambda e: self.hover(False))
        self.bind("<Destroy>", lambda e: self.follow(None))
        self.fit()

    def least(self):
        """(width, height) in screen px that it needs."""
        return px(self.o["width"]), px(self.o["height"])

    def fit(self):
        w, h = self.least()
        off = self.o.get("state") == "disabled"
        super().configure(width=w, height=h, cursor="arrow" if off or "command" not in self.o else "hand2")
        self.draw()

    def draw(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.delete("all")
            self.paint(w, h)

    def paint(self, w, h):
        raise NotImplementedError

    def hover(self, on):
        self.over = on
        self.draw()

    def text_width(self, text):
        return tkfont.Font(self, font=pixels(self.o["font"])).measure(text)

    def follow(self, var):
        """Redraw when `var` changes (None: no longer)."""
        if self.traced:
            v, name = self.traced
            self.traced = None
            try:
                v.trace_remove("write", name)
            except tk.TclError:
                pass
        if var is not None:
            self.traced = var, var.trace_add("write", lambda *a: self.changed())

    def changed(self):
        self.draw()

    def configure(self, **k):
        mine = {name: k.pop(name) for name in list(k) if name in self.o}
        if k:
            super().configure(**k)
        if mine:
            self.o.update(mine)
            self.fit()

    def cget(self, name):
        return self.o[name] if name in self.o else super().cget(name)


# ---- the controls ------------------------------------------------------------------------------------
class Button(Drawn):
    own = dict(text="", command=None, width=140, height=28, corner_radius=6, font=("Segoe UI", 13), image=None,
               anchor="center", border_spacing=2, border_width=0, border_color=None, fg_color="#262626",
               hover_color="#333333", text_color="#ffffff", state="normal", corners=None)

    def __init__(self, parent, **k):
        self.down = False
        super().__init__(parent, **k)
        self.bind("<ButtonPress-1>", lambda e: self.press(True))
        self.bind("<ButtonRelease-1>", self.release)

    def inside(self):
        """(space at the sides, width of what's on it)"""
        o = self.o
        side = px(max(o["corner_radius"], o["border_width"] + 1, o["border_spacing"]))
        text = self.text_width(o["text"]) + 2 if o["text"] else 0
        im = px(o["image"].size + 4) if o["image"] else 0
        return side, im + (px(6) if im and text else 0) + text

    def least(self):
        w, h = super().least()
        side, content = self.inside()
        return max(w, 2 * side + content), h

    def paint(self, w, h):
        o, off = self.o, self.o["state"] == "disabled"
        fill = o["hover_color"] if self.over and not self.down and not off else o["fg_color"]
        if fill == "transparent":
            fill = self.behind
        rounded(self, (0, 0, w, h), px(o["corner_radius"]), fill, o["corners"] or self.behind, o["border_color"],
                px(o["border_width"]))
        side, content = self.inside()
        x = side if o["anchor"] == "w" else (w - content) // 2
        if o["image"]:
            self.create_image(x + px(2), h // 2, anchor="w", image=o["image"].on(self))
            x += px(o["image"].size + 4) + px(6)
        if o["text"]:
            self.create_text(x + 1, (h - 1) // 2, anchor="w", text=o["text"], font=pixels(o["font"]),
                             fill=FADED if off else o["text_color"])

    def press(self, on):
        self.down = on
        self.draw()

    def release(self, e):
        was, self.down = self.down, False
        self.draw()
        if was and 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height():
            self.invoke()

    def invoke(self):
        if self.o["state"] != "disabled" and self.o["command"]:
            self.o["command"]()


class Segmented(Frame):
    """A row of buttons, one of them picked. command(its name)"""

    def __init__(self, parent, values, command=None, font=("Segoe UI", 13), height=28, corner_radius=6,
                 fg_color="#262626", hover_color="#333333", picked_color="#5c5c5c", text_color="#ffffff"):
        super().__init__(parent, width=1, height=height, fg_color=fg_color)
        self.command, self.value, self.buttons = command, None, {}
        self.looks = (dict(fg_color=fg_color, hover_color=hover_color),
                      dict(fg_color=picked_color, hover_color=picked_color))
        out, last = self.behind, len(values) - 1
        for i, v in enumerate(values):
            left, right = out if i == 0 else fg_color, out if i == last else fg_color
            b = Button(self, text=v, command=lambda v=v: self.picked(v), width=0, height=height, font=font,
                       corner_radius=corner_radius, border_width=3, border_color=fg_color, text_color=text_color,
                       corners=(left, right, right, left), **self.looks[0])
            self.columnconfigure(i, weight=1, minsize=px(height))
            b.grid(row=0, column=i, sticky="nsew")
            self.buttons[v] = b

    def set(self, value):
        for v in (self.value, value):
            if v in self.buttons:
                self.buttons[v].configure(**self.looks[v == value])
        self.value = value

    def get(self):
        return self.value

    def picked(self, value):
        self.set(value)
        if self.command:
            self.command(value)


class Picker(Drawn):
    """Shows the value of `variable`; click to pick another. command(value)"""
    own = dict(variable=None, values=(), command=None, width=140, height=28, corner_radius=6, font=("Segoe UI", 13),
               fg_color="#262626", hover_color="#333333", text_color="#ffffff", state="normal")

    def __init__(self, parent, **k):
        super().__init__(parent, **k)
        self.closed, o = 0.0, self.o
        self.menu = tk.Menu(self, tearoff=False, relief="flat", bd=px(4), activeborderwidth=px(4), bg=o["fg_color"],
                            fg=o["text_color"], activebackground=o["hover_color"], activeforeground=o["text_color"],
                            font=pixels(o["font"]), cursor="hand2")
        self.follow(o["variable"])
        self.bind("<Button-1>", lambda e: self.open())

    def least(self):
        w, h = super().least()
        return max(w, px(6) + self.text_width(self.o["variable"].get()) + h + px(3)), h

    def changed(self):
        self.fit()

    def paint(self, w, h):
        o, r = self.o, px(self.o["corner_radius"])
        rounded(self, (0, 0, w, h), r, o["fg_color"], self.behind)
        if self.over and o["state"] != "disabled":
            rounded(self, (w - h, 0, w, h), r, o["hover_color"], (o["fg_color"], self.behind, self.behind, o["fg_color"]))
        ink = FADED if o["state"] == "disabled" else o["text_color"]
        self.create_text(r + 1, (h - 1) // 2, anchor="w", text=o["variable"].get(), font=pixels(o["font"]), fill=ink)
        self.create_image(w - h // 2, h // 2, image=arrow(self, h // 3, ink))

    def open(self):
        if self.o["state"] == "disabled" or not self.o["values"] or time.monotonic() - self.closed < 0.2:
            return                                             # (the click that closed the menu)
        self.menu.delete(0, "end")
        for v in self.o["values"]:
            self.menu.add_command(label=v.ljust(18), command=lambda v=v: self.pick(v))
        self.menu.post(self.winfo_rootx(), self.winfo_rooty() + self.winfo_height() + px(3))     # (waits till it closes)
        self.closed = time.monotonic()

    def pick(self, value):
        self.o["variable"].set(value)
        if self.o["command"]:
            self.o["command"](value)


class Entry(Frame):
    """A line to type in. A hint shows while it's empty (only without a textvariable)."""

    def __init__(self, parent, textvariable=None, width=140, height=28, corner_radius=6, fg_color="#0f0f0f",
                 border_color="#2a2a2a", border_width=1, font=("Segoe UI", 13), text_color="#ffffff", justify="left",
                 placeholder_text="", placeholder_text_color="#8f8f8f"):
        super().__init__(parent, width, height, corner_radius, fg_color, border_width, border_color)
        self.pack_propagate(False)
        self.text_color, self.hint, self.hint_color, self.hinting = text_color, placeholder_text, placeholder_text_color, False
        self.line = tk.Entry(self, textvariable=textvariable, width=1, bd=0, highlightthickness=0, relief="flat",
                             bg=fg_color, fg=text_color, insertbackground=text_color, font=pixels(font), justify=justify,
                             disabledbackground=fg_color, disabledforeground=text_color)
        self.line.pack(fill="both", expand=True, padx=px(max(6, corner_radius)), pady=(px(border_width), px(border_width + 1)))
        if placeholder_text and textvariable is None:
            self.line.bind("<FocusIn>", lambda e: self.show_hint(False), add="+")
            self.line.bind("<FocusOut>", lambda e: self.show_hint(not self.line.get()), add="+")
            self.show_hint(True)

    def show_hint(self, on):
        if on != self.hinting:
            self.hinting = on
            self.line.delete(0, "end")
            self.line.configure(fg=self.hint_color if on else self.text_color)
            if on:
                self.line.insert(0, self.hint)

    def get(self):
        return "" if self.hinting else self.line.get()

    def configure(self, **k):
        line = {name: k.pop(name) for name in ("state",) if name in k}
        if line:
            self.line.configure(**line)
        if k:
            super().configure(**k)

    def bind(self, sequence=None, func=None, add=None):
        if sequence in ("<Configure>", "<Destroy>"):
            return super().bind(sequence, func, add)
        return self.line.bind(sequence, func, "+")

    def focus_set(self):
        self.line.focus_set()


class Switch(Drawn):
    """On or off, with its name beside it."""
    own = dict(text="", variable=None, command=None, width=100, height=24, font=("Segoe UI", 13), text_color="#ffffff",
               fg_color="#5c5c5c", progress_color="#f97316", button_color="#ffffff", state="normal")
    WIDE, HIGH, EDGE, GAP = 36, 18, 3, 6

    def __init__(self, parent, **k):
        super().__init__(parent, **k)
        self.follow(self.o["variable"])
        self.bind("<Button-1>", lambda e: self.toggle())

    def least(self):
        w, h = super().least()
        return max(w, px(self.WIDE) + px(self.GAP) + self.text_width(self.o["text"])), h

    def paint(self, w, h):
        o, on = self.o, bool(self.o["variable"].get())
        wide, high, edge = px(self.WIDE), px(self.HIGH), px(self.EDGE)
        y = (h - high) // 2
        rounded(self, (edge, y + edge, wide - edge, y + high - edge), high, o["progress_color" if on else "fg_color"], self.behind)
        self.create_image(wide - high if on else 0, y, anchor="nw", image=disc(self, high, o["button_color"]))
        self.create_text(wide + px(self.GAP), (h - 1) // 2, anchor="w", text=o["text"], font=pixels(o["font"]),
                         fill=FADED if o["state"] == "disabled" else o["text_color"])

    def toggle(self):
        if self.o["state"] != "disabled":
            self.o["variable"].set(not self.o["variable"].get())
            if self.o["command"]:
                self.o["command"]()


class Slider(Drawn):
    """A whole number from `low` to `high` in `variable`. command(it), while it's dragged."""
    own = dict(variable=None, low=0, high=100, command=None, width=150, height=16, fg_color="#2a2a2a",
               progress_color="#5c5c5c", button_color="#f97316", hover_color="#fb923c")

    def __init__(self, parent, **k):
        super().__init__(parent, **k)
        self.follow(self.o["variable"])
        for ev in ("<Button-1>", "<B1-Motion>"):
            self.bind(ev, self.drag)

    def paint(self, w, h):
        o, edge = self.o, px(6)
        part = (o["variable"].get() - o["low"]) / (o["high"] - o["low"])
        x = int(round(h / 2 + (w - h) * min(1.0, max(0.0, part))))
        for x1, colour in ((w - edge, o["fg_color"]), (max(x, edge + 2), o["progress_color"])):
            rounded(self, (edge, edge, x1, h - edge), h, colour, self.behind)
        self.create_image(x - h // 2, 0, anchor="nw", image=disc(self, h, o["hover_color" if self.over else "button_color"]))

    def drag(self, e):
        o, h = self.o, self.winfo_height()
        part = min(1.0, max(0.0, (e.x - h / 2) / max(1, self.winfo_width() - h)))
        n = int(round(o["low"] + part * (o["high"] - o["low"])))
        if n != o["variable"].get():
            o["variable"].set(n)
            if o["command"]:
                o["command"](n)


class Progress(Drawn):
    """How far something is, 0 to 1."""
    own = dict(width=200, height=8, corner_radius=4, fg_color="#2a2a2a", progress_color="#f97316")
    part = 0.0

    def set(self, part):
        if part != self.part:
            self.part = part
            self.draw()

    def paint(self, w, h):
        o, r = self.o, px(self.o["corner_radius"])
        rounded(self, (0, 0, w, h), r, o["fg_color"], self.behind)
        if self.part > 0:
            x = max(2 * r, int(w * min(1.0, self.part)))
            end = self.behind if x >= w else o["fg_color"]
            rounded(self, (0, 0, x, h), r, o["progress_color"], (self.behind, end, end, self.behind))


class Scrollbar(Drawn):
    """command: the yview of what it scrolls."""
    own = dict(command=None, width=16, height=200, button_color="#262626", hover_color="#333333")
    EDGE, SHORTEST = 4, 20
    part, held = (0.0, 1.0), 0.0

    def __init__(self, parent, **k):
        super().__init__(parent, **k)
        tk.Canvas.configure(self, cursor="arrow")
        self.bind("<Button-1>", self.grab_at)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<MouseWheel>", lambda e: self.o["command"]("scroll", -1 if e.delta > 0 else 1, "units"))

    def set(self, low, high):
        part = float(low), float(high)
        if part != self.part:
            self.part = part
            self.draw()

    def thumb(self):
        """(top, bottom) in px of the part to drag."""
        room = self.winfo_height() - 2 * px(self.EDGE)
        size = max(px(self.SHORTEST), room * (self.part[1] - self.part[0]))
        hidden = 1.0 - (self.part[1] - self.part[0])
        top = px(self.EDGE) + (room - size) * (self.part[0] / hidden if hidden > 0 else 0.0)
        return int(top), int(top + size)

    def paint(self, w, h):
        top, bottom = self.thumb()
        rounded(self, (px(self.EDGE), top, w - px(self.EDGE), min(h, bottom)), w,
                self.o["hover_color" if self.over else "button_color"], self.behind)

    def grab_at(self, e):
        top, bottom = self.thumb()
        self.held = e.y - top if top <= e.y <= bottom else (bottom - top) / 2
        self.drag(e)

    def drag(self, e):
        top, bottom = self.thumb()
        room = self.winfo_height() - 2 * px(self.EDGE) - (bottom - top)
        hidden = 1.0 - (self.part[1] - self.part[0])
        if room > 0 and hidden > 0:
            self.o["command"]("moveto", min(1.0, max(0.0, (e.y - self.held - px(self.EDGE)) / room)) * hidden)


class ScrollFrame(Frame):
    """A page longer than the window. Put things on it as on a Frame; pack and grid place its outside."""

    def __init__(self, parent, button_color="#262626", hover_color="#333333"):
        self.outer = Frame(parent)
        self.outer.rowconfigure(0, weight=1)
        self.outer.columnconfigure(0, weight=1)
        self.cv = tk.Canvas(self.outer, highlightthickness=0, bd=0, width=px(200), height=px(200), bg=self.outer.fill,
                            yscrollincrement=1)
        self.cv.fill = self.outer.fill
        self.cv.grid(row=0, column=0, sticky="nsew")
        bar = Scrollbar(self.outer, command=self.cv.yview, button_color=button_color, hover_color=hover_color)
        bar.grid(row=0, column=1, sticky="ns", padx=(0, 1))
        self.cv.configure(yscrollcommand=bar.set)
        super().__init__(self.cv)
        inside = self.cv.create_window(0, 0, window=self, anchor="nw")
        tk.Frame.bind(self, "<Configure>", lambda e: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.cv.bind("<Configure>", lambda e: self.cv.itemconfigure(inside, width=e.width))
        self.cv.wheel = self.wheel
        root = self._root()
        if not getattr(root, "_wheels", False):                # (one for the window: pages are built anew)
            root._wheels = True
            root.bind_all("<MouseWheel>", turn, add="+")

    def wheel(self, e):
        if self.cv.yview() != (0.0, 1.0):
            self.cv.yview("scroll", -int(e.delta / 6), "units")

    def pack(self, **k):
        self.outer.pack(**k)

    def grid(self, **k):
        self.outer.grid(**k)

    def grid_remove(self):
        self.outer.grid_remove()


def turn(e):
    """The mouse wheel: scrolls the page the mouse is over, unless a list or text in between does."""
    w = e.widget
    while isinstance(w, tk.Misc):
        if isinstance(w, (tk.Listbox, tk.Text)):
            return
        if hasattr(w, "wheel"):
            w.wheel(e)
            return
        w = w.master
