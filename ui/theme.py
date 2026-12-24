"""How the window looks: colours, fonts, and the small controls every page is built from."""
import ctypes
import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont

# (CustomTkinter would switch this program to another screen-scaling mode. The bot runs in it and
# reads the screen in the mode capture.py sets - so that stays, and the scale is set once here.)
ctk.deactivate_automatic_dpi_awareness()
ctk.set_appearance_mode("dark")

VOID, CARBON, BORDER = "#0f0f0f", "#1a1a1a", "#2a2a2a"
FG, MIST, DIM = "#ffffff", "#8f8f8f", "#5c5c5c"
SPARK, EMBER = "#f97316", "#fb923c"            # the accent: the one thing to press, and what's picked
RAISED, HOVER = "#262626", "#333333"           # buttons, fields under the mouse
GREEN, RED, BLUE, YELLOW, PINK = "#3ddc84", "#ff5c5c", "#5cb8ff", "#ffd43b", "#ff4fd8"
STOP, STOP_HOVER = "#7a2424", "#963030"
WARN = "#4a2408"
FACE = "Segoe UI"


def font(size=13, bold=False):
    return (FACE, size, "bold") if bold else (FACE, size)


def set_scale():
    """The size Windows is set to (100%, 125%, ...)."""
    try:
        k = ctypes.windll.user32.GetDpiForSystem() / 96
    except Exception:
        k = 1.0
    ctk.set_widget_scaling(k)
    return k


def ttk_style(root):
    """The few classic widgets left (lists, tables, the box editor) in the same colours."""
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=CARBON, foreground=FG, fieldbackground=VOID, bordercolor=BORDER,
                 lightcolor=BORDER, darkcolor=BORDER, troughcolor=CARBON, font=(FACE, 9))
    st.configure("TFrame", background=CARBON)
    st.configure("Panel.TFrame", background=CARBON)
    st.configure("TLabel", background=CARBON, foreground=FG)
    st.configure("Panel.TLabel", background=CARBON)
    st.configure("Muted.TLabel", background=CARBON, foreground=MIST)
    st.configure("TButton", background=RAISED, foreground=FG, padding=(8, 3), borderwidth=0)
    st.map("TButton", background=[("active", HOVER)])
    st.configure("Small.TButton", padding=(4, 1), font=(FACE, 8))
    st.configure("Go.TButton", background=SPARK)
    st.map("Go.TButton", background=[("active", EMBER)])
    st.configure("Stop.TButton", background=STOP)
    st.map("Stop.TButton", background=[("active", STOP_HOVER)])
    st.configure("Treeview", background=VOID, fieldbackground=VOID, foreground=FG, rowheight=22, borderwidth=0)
    st.configure("Treeview.Heading", background=CARBON, foreground=MIST, borderwidth=0, font=(FACE, 8, "bold"))
    st.map("Treeview", background=[("selected", HOVER)], foreground=[("selected", FG)])
    st.map("Treeview.Heading", background=[("active", CARBON)])
    st.configure("TEntry", fieldbackground=VOID, foreground=FG, insertcolor=FG)
    st.configure("TCombobox", fieldbackground=VOID, foreground=FG, arrowcolor=FG, background=RAISED)
    st.map("TCombobox", fieldbackground=[("readonly", VOID)], foreground=[("readonly", FG)],
           selectbackground=[("readonly", VOID)], selectforeground=[("readonly", FG)])
    for w in ("Vertical", "Horizontal"):
        st.configure(f"{w}.TScrollbar", background=RAISED, arrowcolor=MIST, borderwidth=0)
        st.map(f"{w}.TScrollbar", background=[("active", HOVER), ("disabled", CARBON)])
    root.option_add("*TCombobox*Listbox.background", VOID)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", HOVER)


# ---- icons (Windows' own icon font) --------------------------------------------------------------
ICONS = {"home": "\ue80f", "train": "\ue707", "person": "\ue77b", "flag": "\ue7c1", "gear": "\ue713",
         "tools": "\ue90f", "up": "\ue70e", "down": "\ue70d", "remove": "\ue711", "add": "\ue710",
         "more": "\ue712", "pin": "\ue819", "search": "\ue721"}


def icon(name, size=16, color=FG):
    """A picture of the icon, or None without the font (the text beside it says it all)."""
    try:
        f = ImageFont.truetype("segmdl2.ttf", size * 3)
    except OSError:
        return None
    im = Image.new("RGBA", (size * 3, size * 3))
    ImageDraw.Draw(im).text((size * 1.5, size * 1.5), ICONS[name], font=f, fill=color, anchor="mm")
    return ctk.CTkImage(im, size=(size, size))


# ---- building blocks -------------------------------------------------------------------------------
def put(widget, **kw):
    """configure(), but only what changed (a redraw of every label four times a second adds up)."""
    seen = widget.__dict__.setdefault("_put", {})
    new = {k: v for k, v in kw.items() if seen.get(k, seen) != v}
    if new:
        seen.update(new)
        widget.configure(**new)


def label(parent, text="", size=13, bold=False, color=FG, **k):
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color, height=k.pop("height", size + 7), **k)


def wrapped(parent, text="", size=12, color=MIST, **k):
    """Text of any length, as wide as its parent. (It follows the parent's width, not its own:
    wrapping changes its own, which would wrap it again, for ever.)"""
    w = label(parent, text, size, color=color, anchor="w", justify="left", width=1, height=size + 7, **k)

    def fit(e):
        room = int((e.width - 4) / ctk.ScalingTracker.get_widget_scaling(w))
        if abs(room - getattr(w, "_room", 0)) > 3:
            w._room = room
            w.configure(wraplength=max(120, room))
    parent.bind("<Configure>", fit, add="+")
    return w


def caps(parent, text):
    """A small heading over a group."""
    return label(parent, text.upper(), 11, True, MIST)


def clear_frame(parent, **k):
    return ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0, **k)


def button(parent, text, command, kind="plain", width=0, height=30, **k):
    look = {"plain": dict(fg_color=RAISED, hover_color=HOVER, text_color=FG),
            "go": dict(fg_color=SPARK, hover_color=EMBER, text_color=FG),
            "stop": dict(fg_color=STOP, hover_color=STOP_HOVER, text_color=FG),
            "ghost": dict(fg_color="transparent", hover_color=HOVER, text_color=MIST)}[kind]
    return ctk.CTkButton(parent, text=text, command=command, width=width or max(56, 8 * len(text) + 24), height=height,
                         corner_radius=6, font=font(13, kind in ("go", "stop")), **{**look, **k})


BUTTON_LOOKS = {"go": dict(fg_color=SPARK, hover_color=EMBER), "stop": dict(fg_color=STOP, hover_color=STOP_HOVER)}


def segmented(parent, values, command, value=None):
    s = ctk.CTkSegmentedButton(parent, values=values, command=command, font=font(13), height=30, corner_radius=6,
                               fg_color=RAISED, unselected_color=RAISED, unselected_hover_color=HOVER,
                               selected_color=DIM, selected_hover_color=DIM, text_color=FG)
    s.set(value or values[0])
    return s


def picker(parent, var, values, command=None, width=140):
    return ctk.CTkOptionMenu(parent, variable=var, values=values, command=command, width=width, height=30,
                             corner_radius=6, fg_color=RAISED, button_color=RAISED, button_hover_color=HOVER,
                             dropdown_fg_color=RAISED, dropdown_hover_color=HOVER, font=font(13), dropdown_font=font(13),
                             text_color=FG)


def entry(parent, var, width=70, **k):
    return ctk.CTkEntry(parent, textvariable=var, width=width, height=30, corner_radius=6, fg_color=VOID,
                        border_color=BORDER, border_width=1, font=font(13), text_color=FG, **k)


def switch(parent, text, var, command=None):
    return ctk.CTkSwitch(parent, text=text, variable=var, command=command, font=font(13), text_color=FG,
                         progress_color=SPARK, fg_color=DIM, button_color=FG, button_hover_color=FG,
                         onvalue=True, offvalue=False)


class Tip:
    """A small hover tooltip for a widget."""

    def __init__(self, widget, text, wrap=280, only=None):
        self.w, self.text, self.wrap, self.only, self.win = widget, text, wrap, only, None
        for ev, f in (("<Enter>", self.show), ("<Leave>", self.hide), ("<ButtonPress>", self.hide),
                      ("<Destroy>", self.hide)):
            widget.bind(ev, f, add="+")

    def show(self, _e=None):
        if self.win or (self.only and not self.only()):
            return
        x, y = self.w.winfo_rootx(), self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.win = tk.Toplevel(self.w)
        self.win.wm_overrideredirect(True)
        self.win.attributes("-topmost", True)
        tk.Label(self.win, text=self.text, bg=RAISED, fg=FG, font=(FACE, 9), justify="left", wraplength=self.wrap,
                 padx=10, pady=7, highlightthickness=1, highlightbackground=DIM).pack()
        self.win.update_idletasks()
        x = min(x, self.w.winfo_vrootx() + self.w.winfo_vrootwidth() - self.win.winfo_width() - 8)
        self.win.geometry(f"+{x}+{y}")

    def hide(self, _e=None):
        if self.win:
            self.win.destroy()
            self.win = None


def info(parent, text):
    """An (i) that explains on hover."""
    w = label(parent, "ⓘ", 13, color=DIM, cursor="question_arrow")
    Tip(w, text)
    return w


class Card(ctk.CTkFrame):
    """A titled panel. Its contents go into .body; .side is the right end of the title line."""

    def __init__(self, parent, title=None, tip=None, pad=14):
        super().__init__(parent, fg_color=CARBON, corner_radius=8, border_width=1, border_color=BORDER)
        if title:
            top = clear_frame(self)
            top.pack(fill="x", padx=pad, pady=(pad - 4, 0))
            label(top, title, 14, True).pack(side="left")
            if tip:
                info(top, tip).pack(side="left", padx=(6, 0))
            self.side = clear_frame(top, height=1, width=1)
            self.side.pack(side="right")
        self.body = clear_frame(self)
        self.body.pack(fill="both", expand=True, padx=pad, pady=(6 if title else pad - 4, pad - 2))


class Rows:
    """Label on the left, control on the right, one line each."""

    def __init__(self, parent):
        self.f, self.n, self.names = parent, 0, {}
        parent.columnconfigure(0, weight=1)

    def add(self, text, make, tip=None):
        """make(parent) -> the control."""
        left = clear_frame(self.f)
        left.grid(row=self.n, column=0, sticky="w", pady=4)
        label(left, text).pack(side="left")
        if tip:
            info(left, tip).pack(side="left", padx=(5, 0))
        w = make(self.f)
        w.grid(row=self.n, column=1, sticky="e", pady=4, padx=(10, 0))
        self.names[w] = left
        self.n += 1
        return w

    def wide(self, w, pady=4):
        w.grid(row=self.n, column=0, columnspan=2, sticky="ew", pady=pady)
        self.n += 1
        return w

    def show(self, w, on):
        """Show or hide the line of the control `w` (add and wide return it)."""
        for x in (w, self.names.get(w)):
            if x is not None:
                x.grid() if on else x.grid_remove()


class Stepper(ctk.CTkFrame):
    """[-] number [+]"""

    def __init__(self, parent, var, command=None, step=1, low=0, high=600, unit=None, width=44):
        super().__init__(parent, fg_color="transparent")
        self.var, self.command, self.step, self.low, self.high = var, command, step, low, high
        side = dict(kind="plain", width=26, height=28)
        button(self, "−", lambda: self.move(-1), **side).pack(side="left")
        e = entry(self, var, width, justify="center")
        e.configure(height=28)
        e.pack(side="left", padx=3)
        button(self, "+", lambda: self.move(1), **side).pack(side="left")
        for ev in ("<Return>", "<FocusOut>"):
            e.bind(ev, lambda _e: self.command and self.command())
        if unit:
            label(self, unit, 12, color=MIST).pack(side="left", padx=(6, 0))

    def move(self, d):
        try:
            v = float(self.var.get() or 0)
        except ValueError:
            v = self.low
        self.var.set(f"{min(self.high, max(self.low, v + d * self.step)):g}")
        if self.command:
            self.command()


KEY_NAMES = {"pageup": "Page Up", "pagedown": "Page Down", "ctrl": "Ctrl", "esc": "Esc", "scrolllock": "Scroll Lock"}


def key_name(k):
    return KEY_NAMES.get(k) or (k.upper() if len(k) <= 2 or (k[0] == "f" and k[1:].isdigit()) else k.capitalize())


class KeyButton(ctk.CTkFrame):
    """Shows a key; click it and press another one. Esc: leave it. x: none (where that's allowed)."""

    def __init__(self, parent, var, to_key, optional=False, command=None, width=96):
        super().__init__(parent, fg_color="transparent")
        self.var, self.to_key, self.command, self.waiting = var, to_key, command, False
        if optional:
            self.x = button(self, "✕", self.clear, "ghost", width=24, height=28)
            self.x.pack(side="left", padx=(0, 2))
            Tip(self.x, "No key")
        self.b = button(self, "", self.listen, width=width, height=28, border_width=1, border_color=BORDER)
        self.b.pack(side="left")
        self.b.bind("<Key>", self.pressed)
        self.b.bind("<FocusOut>", lambda e: self.done())
        self._trace = var.trace_add("write", lambda *a: self.show())
        self.bind("<Destroy>", self.gone, add="+")
        self.show()

    def gone(self, e):
        if e.widget is self and self._trace:
            self.var.trace_remove("write", self._trace)
            self._trace = None

    def show(self):
        k = self.var.get()
        put(self.b, text="Press a key…" if self.waiting else key_name(k) if k else "Set key",
            text_color=SPARK if self.waiting else FG if k else MIST, border_color=SPARK if self.waiting else BORDER)

    def listen(self):
        self.waiting = True
        self.b.focus_set()
        self.show()

    def done(self):
        self.waiting = False
        if self.winfo_exists():
            self.show()

    def pressed(self, e):
        if not self.waiting:
            return None
        k = self.to_key(e)
        if e.keysym != "Escape" and k is None:
            return "break"                               # (a key the bot can't press: keep waiting)
        self.waiting = False
        if e.keysym != "Escape" and k != self.var.get():
            self.var.set(k)
            if self.command:
                self.command()
        self.show()
        return "break"

    def clear(self):
        self.waiting = False
        self.var.set("")
        if self.command:
            self.command()


class Bar(tk.Canvas):
    """A named meter: HP, MP, EXP."""

    def __init__(self, parent, name, color, digits=0):
        super().__init__(parent, height=30, width=60, bg=CARBON, highlightthickness=0)
        self.name, self.color, self.digits, self.v = name, color, digits, None
        self.bind("<Configure>", lambda e: self.draw())

    def set(self, v):
        if v != self.v:
            self.v = v
            self.draw()

    def draw(self):
        w = self.winfo_width()
        self.delete("all")
        self.create_text(0, 8, text=self.name, anchor="w", fill=MIST, font=(FACE, 8, "bold"))
        self.create_text(w - 1, 8, text="–" if self.v is None else f"{self.v:.{self.digits}%}", anchor="e", fill=FG,
                         font=(FACE, 9, "bold"))
        self.create_rectangle(0, 20, w, 27, fill=BORDER, outline="")
        if self.v:
            self.create_rectangle(0, 20, w * min(1.0, self.v), 27, fill=self.color, outline="")


def scroll(parent, w):
    """Fill `parent` with the scrolling widget `w` and a dark scrollbar."""
    bar = ctk.CTkScrollbar(parent, command=w.yview, width=13, fg_color="transparent", button_color=RAISED,
                           button_hover_color=HOVER)
    w.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    w.pack(side="left", fill="both", expand=True)


def listbox(parent, **k):
    return tk.Listbox(parent, bg=VOID, fg="#d8d8d8", relief="flat", font=(FACE, 9), selectbackground=DIM,
                      selectforeground=FG, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER,
                      exportselection=False, activestyle="none", **k)
