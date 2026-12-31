"""Mesos Watch: the bot's window.

    python app.py -u        the window
    python app.py           the bot alone, no window (less CPU)

Always on top of the page: who is playing, their level and map, HP / MP / EXP, what Start will do,
and Start / Stop. The pages (ui/): Home, Training, Character, Get to 21, Settings, Advanced.
Settings save themselves to settings.json.

Keep this window off the game window: the bot reads the screen, so anything covering the
game covers what it sees.
"""
import ctypes
import json
import queue
import sys
import threading
import time
import tkinter as tk
from ctypes import wintypes
from datetime import datetime
from pathlib import Path
from tkinter import messagebox

from ui import config, theme as t, widgets
from ui.advanced import AdvancedPage
from ui.config import (CC_OVERRIDE, PROFILES, apply_cc, apply_ignored, apply_range, find_profile, game_keys,
                       load_settings, only_skill, profile_names, profile_opts, use_class, use_profile)
from ui.get21page import Get21Page
from ui.home import HomePage, level_in, to_level
from ui.keypad import Keypad
from ui.person import CharacterPage
from ui.settings import SettingsPage
from ui.training import TrainingPage

import character                                    # (the bot's modules: config.py puts them on the path)
import files
import session
from expmeter import ExpMeter
from capture import GameGone, exp_fraction, find_minimap, find_window, grab, hp_fraction, mp_fraction, uncovered, window_rect

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs/detect/runs"
APP_TITLE = "Mesos Watch"


# ---- global hotkeys (RegisterHotKey: works while the game has focus, no keyboard hook) ----
VK = {**{f"f{i}": 0x6F + i for i in range(1, 25)}, "pause": 0x13, "scrolllock": 0x91,
      "insert": 0x2D, "delete": 0x2E, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
      **{c: ord(c.upper()) for c in "abcdefghijklmnopqrstuvwxyz0123456789"}}
MODS = {"alt": 1, "ctrl": 2, "shift": 4}
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012


class Hotkeys:
    def __init__(self, bindings, on_fire, log):
        """bindings: {name: "f9" or "ctrl+f9"}; on_fire(name) is called from the hotkey thread."""
        self.bindings, self.on_fire, self.log = bindings, on_fire, log
        self.thread_id = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        u = ctypes.windll.user32
        self.thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        ids = {}
        for i, (name, combo) in enumerate(self.bindings.items(), start=1):
            parts = [p.strip() for p in combo.lower().split("+") if p.strip()]
            mods = sum(MODS.get(p, 0) for p in parts[:-1]) | 0x4000      # MOD_NOREPEAT
            vk = VK.get(parts[-1]) if parts else None
            if vk is None or not u.RegisterHotKey(None, i, mods, vk):
                self.log(f"[app] couldn't register hotkey {combo!r} for {name} "
                         "(unknown key, or another program already uses it)")
                continue
            ids[i] = name
        msg = wintypes.MSG()
        while u.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY and msg.wParam in ids:
                self.on_fire(ids[msg.wParam])
        for i in ids:
            u.UnregisterHotKey(None, i)

    def close(self):
        if self.thread_id:
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)


# ---- stdout -> log queue + file --------------------------------------------------------------
class LogPipe:
    def __init__(self, q):
        self.q = q
        self.f = None
        self.lines, self.lock = files.WholeLines(), threading.RLock()     # (many threads print)

    def new_file(self):
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        path = logs / f"hunt_{datetime.now():%Y%m%d_%H%M%S}.log"
        with self.lock:
            if self.f:
                self.f.close()
            self.f = open(path, "w", encoding="utf-8")
        return path

    def write(self, s):
        for line in self.lines.add(s):
            with self.lock:
                stamp = f"{datetime.now():%H:%M:%S.%f}"
                if self.f and line.strip():
                    self.f.write(stamp[:-3] + " " + line + "\n")
                    self.f.flush()
                self.q.put((stamp[:8], line))

    def flush(self):
        pass


class App(HomePage, TrainingPage, CharacterPage, Get21Page, SettingsPage, AdvancedPage):
    PAGES = (("Home", "home"), ("Training", "train"), ("Character", "person"), ("Get to 21", "flag"),
             ("Settings", "gear"), ("Advanced", "tools"))

    def __init__(self):
        self.s = load_settings()
        self.q = queue.Queue()
        self.pipe = LogPipe(self.q)
        self.hunter = self.worker = self.hotkeys = self.rec_stop = self.ended = self._save_job = None
        self.stop_event = threading.Event()
        self.state = "idle"             # training: idle / loading / running / stopping
        self.todo = queue.Queue()       # what threads want done in the window (later)
        self.meter = ExpMeter()         # how fast the EXP bar fills, whoever plays
        self.keypad = None              # the on-screen keys, while they're open
        self.who = {}                   # who is on screen: name, job, level, map, hp, mp, exp (watch_game)
        self.page = "Home"
        self.built = self.closing = False
        self.to_key = config.tk_key

        t.set_scale()
        self.root = widgets.Window(t.VOID)                 # (hidden until run())
        self.root.title(APP_TITLE)
        self.root.iconbitmap(default=str(ROOT / "ui" / "icon.ico"))
        t.ttk_style(self.root)
        self.build()
        self.place_window()
        sys.stdout = sys.stderr = self.pipe      # (only now: an error before this shows in the console)
        self.register_hotkeys()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<Enter>", lambda e: self.mind_front(), add="+")         # (before a click)
        self.root.after(100, self.poll_todo)
        self.root.after(200, self.poll)
        self.root.after(300, self.poll_view)
        self.root.after(1000, self.poll_map)
        threading.Thread(target=self.watch_game, daemon=True, name="watch_game").start()
        print("[app] ready - open MapleStory and press Start (or the hotkey)")
        if config.UNREADABLE:
            print(f"[app] {config.UNREADABLE}")
            self.say(config.UNREADABLE, error=True, stay=True)

    # ================================================================ layout
    def build(self):
        self.built = False
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.build_sidebar()
        self.build_header()
        self.lbl_warn = t.label(self.root, "This window covers the game, and the bot reads the screen. Move it off "
                                           "the MapleStory window.", 13, True, height=32, fg_color=t.WARN)
        area = t.clear_frame(self.root)
        area.grid(row=2, column=1, sticky="nsew", padx=10, pady=(8, 0))
        area.rowconfigure(0, weight=1)
        area.columnconfigure(0, weight=1)
        self.pages = {}
        for (name, _ic), make, scrolls in zip(self.PAGES, (self.build_home, self.build_training, self.build_character,
                                                          self.build_get21, self.build_settings, self.build_advanced),
                                              (False, False, True, False, True, False)):
            p = widgets.ScrollFrame(area, t.RAISED, t.HOVER) if scrolls else t.clear_frame(area)
            make(p)
            self.pages[name] = p
        foot = t.clear_frame(self.root)
        foot.grid(row=3, column=1, sticky="ew", padx=14, pady=5)
        self.lbl_keys = t.label(foot, "", 12, color=t.MIST)
        self.lbl_keys.pack(side="right", padx=(10, 0))
        self.lbl_say = t.label(foot, "", 12, color=t.MIST, anchor="w", width=1)
        self.lbl_say.pack(side="left", fill="x", expand=True)
        self.show(self.page)
        self.narrow = None
        self.root.bind("<Configure>", self.fit_width)
        self.apply_top()
        self.built = True

    def build_sidebar(self):
        bar = self.sidebar = widgets.Frame(self.root, width=136, fg_color=t.CARBON)
        bar.grid(row=0, column=0, rowspan=4, sticky="ns")
        bar.grid_propagate(False)
        bar.pack_propagate(False)
        name = t.clear_frame(bar)
        name.pack(fill="x", padx=14, pady=(14, 12))
        self.side_title = t.label(name, "Mesos Watch", 14, True)
        self.side_title.pack(side="left")
        t.label(name, "●", 9, color=t.SPARK, height=14).pack(side="left", anchor="s", padx=(2, 0))
        self.nav = {}
        for page, ic in self.PAGES:
            b = t.button(bar, page, lambda p=page: self.show(p), "ghost", height=36, anchor="w",
                         image=t.icon(ic, 15, t.MIST), border_spacing=6)
            b.icons = (t.icon(ic, 15, t.MIST), t.icon(ic, 15, t.SPARK))
            b.pack(fill="x", padx=8, pady=1)
            b.tip = t.Tip(b, page, only=lambda: self.narrow)
            self.nav[page] = b
        t.clear_frame(bar, height=9).pack()
        b = self.btn_keys = t.button(bar, "Click keys", self.toggle_keypad, "ghost", height=36, anchor="w",
                                     image=t.icon("keys", 15, t.MIST), border_spacing=6)
        b.pack(fill="x", padx=8, pady=1)
        t.Tip(b, "Play with the mouse only: a small keyboard to click, on top of the game. It never takes the game's "
                 "place in front. Not while the bot plays.")
        prof = self.side_profile = t.clear_frame(bar)
        prof.pack(side="bottom", fill="x", padx=10, pady=12)
        top = t.clear_frame(prof)
        top.pack(fill="x")
        self.side_caps = t.caps(top, "Profile")
        self.side_caps.pack(side="left")
        more = t.button(top, "", self.profile_menu, "ghost", width=26, height=22, image=t.icon("more", 12, t.MIST))
        if t.icon("more") is None:
            more.configure(text="…")
        more.pack(side="right")
        self.btn_profile = more
        t.Tip(more, "New, rename or delete")
        self.v_named = tk.StringVar(value=config.ACTIVE_PROFILE)
        self.cb_named = t.picker(prof, self.v_named, profile_names(), self.pick_profile, 116)
        self.cb_named.pack(fill="x", pady=(4, 0))
        t.Tip(self.cb_named, "Each profile keeps all its own settings: keys, potions, stat goals, training plan and "
                             "monsters.")

    NARROW = 640            # px of window below which the sidebar shows only its icons

    def fit_width(self, e):
        if e.widget is not self.root:
            return
        narrow = e.width < widgets.px(self.NARROW)
        if narrow == self.narrow:
            return
        self.narrow = narrow
        self.sidebar.configure(width=52 if narrow else 136)
        t.put(self.side_title, text="M" if narrow else "Mesos Watch")
        for page, b in self.nav.items():
            b.configure(text="" if narrow else page, anchor="center" if narrow else "w")
        self.btn_keys.configure(text="" if narrow else "Click keys", anchor="center" if narrow else "w")
        if narrow:                                         # (profiles: from the "…" menu then)
            self.cb_named.pack_forget()
            self.side_caps.pack_forget()
        else:
            self.side_caps.pack(side="left")
            self.cb_named.pack(fill="x", pady=(4, 0))

    def build_header(self):
        c = t.Card(self.root, pad=12)
        c.grid(row=0, column=1, sticky="ew", padx=10, pady=(10, 0))
        b = c.body
        b.columnconfigure(0, weight=1)
        left = t.clear_frame(b)
        left.grid(row=0, column=0, sticky="ew")
        line = t.clear_frame(left)
        line.pack(fill="x")
        self.lbl_name = t.label(line, "", 18, True)
        self.lbl_name.pack(side="left")
        self.lbl_level = t.label(line, "", 14, color=t.SPARK)
        self.lbl_level.pack(side="left", padx=(8, 0))
        self.lbl_map = t.label(left, "", 13, color=t.MIST, anchor="w", width=1)
        self.lbl_map.pack(fill="x")
        right = t.clear_frame(b)
        right.grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.btn_finish = t.button(right, "Finish", self.finish, height=36)
        t.Tip(self.btn_finish, "Finishes the fight, walks to a safe spot and stops.")
        self.btn_start = t.button(right, "Start", self.start_or_stop, "go", width=84, height=36)
        self.btn_start.pack(side="right")
        bars = t.clear_frame(b)
        bars.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 4))
        self.bars = {}
        for i, (k, name, col, digits) in enumerate((("hp", "HP", t.RED, 0), ("mp", "MP", t.BLUE, 0), ("exp", "EXP", t.YELLOW, 1))):
            bars.columnconfigure(i, weight=1, uniform="bars")
            self.bars[k] = t.Bar(bars, name, col, digits)
            self.bars[k].grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 12, 0))
        self.lbl_exp = t.label(b, "", 13, color=t.MIST, anchor="w", width=1)
        self.lbl_exp.grid(row=2, column=0, columnspan=2, sticky="ew")
        foot = t.clear_frame(b)
        foot.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.lbl_state = t.label(foot, "", 13, True)
        self.lbl_state.pack(side="left")
        self.lbl_plan = t.label(foot, "", 13, color=t.MIST, anchor="w", width=1)      # (never widens it)
        self.lbl_plan.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.lbl_plan.bind("<Button-1>", lambda e: (self.show("Training"), self.show_training("Maps")))
        self.lbl_plan.configure(cursor="hand2")

    def show(self, page):
        self.page = page
        for name, p in self.pages.items():
            if name == page:
                p.grid(row=0, column=0, sticky="nsew")
            else:
                p.grid_remove()
        for name, b in self.nav.items():
            on = name == page
            b.configure(fg_color=t.RAISED if on else "transparent", text_color=t.FG if on else t.MIST, image=b.icons[on])
        if page == "Character":
            self.goals_shown()
        elif page == "Get to 21":
            self.refresh_get21()
        elif page == "Advanced" and self.map_state:
            self.root.after_idle(self.draw_map)

    # ================================================================ who is playing
    def watch_game(self):
        """Who is on screen, also while nothing runs: a look every 2 s. The slower reads (name,
        map) only when their pixels changed."""
        reader, title = character.Reader(), None
        while not self.closing:
            try:
                w = find_window()
                if not uncovered(w):                               # (we'd be reading another window)
                    self.who = {**self.who, "seen": True}
                    time.sleep(1.0)
                    continue
                f = grab(w)
                reader.look(f)
                new = {"seen": True, "name": reader.name, "job": reader.job, "level": reader.level,
                       "hp": hp_fraction(f), "mp": mp_fraction(f), "exp": exp_fraction(f), "map": self.who.get("map")}
                self.meter.add(new["name"], new["exp"], time.time())
                mm = find_minimap(f)
                if mm is not None and self.driving() is None:      # (else the bot itself says where it is)
                    x0, y0, x1, _y1 = mm
                    top = f[max(0, y0 - 45):max(1, y0 - 4), x0:x1].min(axis=2) > 200
                    if title is None or top.shape != title.shape or (top != title).sum() > 12:
                        from capture import read_map_title
                        import wzmaps
                        got = read_map_title(f, mm)
                        if got:
                            title = top
                            mid = wzmaps.find(got[1], got[0], (mm[2] - mm[0], mm[3] - mm[1]))
                            new["map"] = session.map_name(mid) if mid else got[1]
                            if mid:
                                self.later(self.set_travel_here, mid)
                self.who = new
            except Exception:                                      # (no game window, or it's minimised)
                self.who = {**self.who, "seen": False, "hp": None, "mp": None, "exp": None}
            time.sleep(2.0)

    def driving(self):
        """What is playing the character now: "train", "get21", "travel", "learn", "points" or None.
        (Each of the last four is found by its name: <name>_thread, stopped with <name>_stop.)"""
        if self.state != "idle":
            return "train"
        for name in ("get21", "travel", "learn", "points"):
            th = getattr(self, f"{name}_thread", None)
            if th is not None and th.is_alive():
                return name
        return None

    def free_to_drive(self):
        """One thing drives at a time. False (and says so) if something else does."""
        now = self.driving()
        if now:
            self.say(f"Stop first: {self.DOING[now].lower()}.", error=True)
        return now is None

    DOING = {"train": "Training", "get21": "Get to 21", "travel": "Walking to a map", "learn": "Watching you play",
             "points": "Adding stat points"}

    # ================================================================ named profiles
    def _profile_busy(self):
        if self.driving() is not None:
            self.v_named.set(config.ACTIVE_PROFILE)
            self.say("Stop the bot first: profiles can't change while it runs.", error=True)
            return True
        return False

    def profile_menu(self):
        m = tk.Menu(self.root, tearoff=0, bg=t.RAISED, fg=t.FG, activebackground=t.HOVER, activeforeground=t.FG,
                    relief="flat", font=(t.FACE, 9))
        if self.narrow:
            for name in profile_names():
                m.add_command(label=("● " if name == config.ACTIVE_PROFILE else "    ") + name,
                              command=lambda n=name: (self.v_named.set(n), self.pick_profile(n)))
            m.add_separator()
        m.add_command(label="New profile…", command=self.new_profile)
        m.add_command(label="Rename…", command=self.rename_profile)
        m.add_command(label="Delete…", command=self.delete_profile)
        b = self.btn_profile
        m.tk_popup(b.winfo_rootx() + b.winfo_width(), b.winfo_rooty())

    def _ask_name(self, title, prompt):
        name = widgets.ask(self.root, title, prompt, dict(fg_color=t.SPARK, hover_color=t.EMBER),
                           dict(fg_color=t.CARBON, entry_fg_color=t.VOID, entry_border_color=t.BORDER))
        if name is None:
            return None
        name = " ".join(name.split())
        if not name or len(name) > 40:
            self.say("A profile name has 1 to 40 characters.", error=True)
            return None
        return name

    def pick_profile(self, name):
        if name == config.ACTIVE_PROFILE:
            return
        if self._profile_busy() or not self.save_settings():
            self.v_named.set(config.ACTIVE_PROFILE)          # (invalid fields: stay put)
            return
        self.s = use_profile(name)
        self.rebuild_ui()
        print(f"[app] profile: {name}")

    def new_profile(self):
        if self._profile_busy():
            return
        name = self._ask_name("New profile", "Name for the new profile. It starts as a copy of this one.")
        if name is None:
            return
        if find_profile(name):
            self.say(f"There's already a profile called {find_profile(name)}.", error=True)
            return
        if not self.save_settings():
            return
        config.PROFILE_STORE[name] = json.loads(json.dumps(config._plain(self.s)))
        self.s = use_profile(name)
        self.rebuild_ui()
        print(f"[app] new profile {name!r} (a copy of the last one) - now in use")

    def rename_profile(self):
        if self._profile_busy():
            return
        old = config.ACTIVE_PROFILE
        name = self._ask_name("Rename profile", f"New name for {old}:")
        if name is None or name == old:
            return
        clash = find_profile(name)
        if clash and clash != old:
            self.say(f"There's already a profile called {clash}.", error=True)
            return
        config.PROFILE_STORE[name] = config.PROFILE_STORE.pop(old)
        config.ACTIVE_PROFILE = name
        self.store()
        self.cb_named.configure(values=profile_names())
        self.v_named.set(name)
        print(f"[app] profile {old!r} renamed to {name!r}")

    def delete_profile(self):
        if self._profile_busy():
            return
        if len(config.PROFILE_STORE) < 2:
            self.say("This is the only profile: make another one first.", error=True)
            return
        old = config.ACTIVE_PROFILE
        if not messagebox.askyesno("Delete profile", f"Delete the profile {old!r} and all its settings?\n"
                                                     "This can't be undone."):
            return
        config.PROFILE_STORE.pop(old)
        self.s = use_profile(profile_names()[0])
        self.rebuild_ui()
        print(f"[app] profile {old!r} deleted - now using {config.ACTIVE_PROFILE!r}")

    def rebuild_ui(self):
        """Every page shows the settings it was built with: build them all again for the
        profile now in use (only while idle)."""
        log, keys = self.log.get("1.0", "end-1c"), self.keypad is not None
        if keys:
            self.keypad.close()
        for w in self.root.winfo_children():
            w.destroy()
        self.build()
        self.log.insert("end", log)
        self.log.see("end")
        self.register_hotkeys()
        if keys:
            self.toggle_keypad()                 # (again, with this profile's keys)

    # ================================================================ window
    def toggle_keypad(self):
        """The on-screen keys (ui/keypad.py), with the keys of the settings as they are now."""
        if self.keypad:
            self.keypad.close()
            return

        def closed():
            self.keypad = None
            self.btn_keys.configure(fg_color="transparent", text_color=t.MIST, image=t.icon("keys", 15, t.MIST))
        self.keypad = Keypad(self.root, self.s, busy=lambda: self.driving() not in (None, "learn"), on_close=closed)
        self.btn_keys.configure(fg_color=t.RAISED, text_color=t.FG, image=t.icon("keys", 15, t.SPARK))

    def mind_front(self):
        """While the game is in front, clicks in this window leave it there: the bot plays on, and so do you."""
        front = widgets.in_front()
        if front:                                  # (none: it's changing just now)
            try:
                widgets.leave_front(self.root, front == find_window())
            except GameGone:
                widgets.leave_front(self.root, False)

    def apply_top(self):
        self.root.attributes("-topmost", bool(self.v_top.get()))

    def register_hotkeys(self):
        if self.hotkeys:
            self.hotkeys.close()
        hot = self.s["hotkeys"]
        t.put(self.lbl_keys, text=f"{t.key_name(hot['start_stop'])} start / stop   ·   "
                                  f"{t.key_name(hot['finish'])} finish")
        self.hotkeys = Hotkeys(dict(self.s["hotkeys"]), lambda name: self.later(self.on_hotkey, name), print)

    def on_hotkey(self, name):
        if name == "start_stop":
            self.start_or_stop()
        elif name == "finish":
            self.finish()

    def place_window(self):
        """Open beside the game window, never on top of it."""
        w, h = 780, 860
        try:
            gl, gt, gr, _gb = window_rect(find_window())
            u = ctypes.windll.user32
            vx, vy = u.GetSystemMetrics(76), u.GetSystemMetrics(77)
            vw = u.GetSystemMetrics(78)
            pw, ph = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
            h = min(h, ph - 80)
            if gl >= pw or gr <= 0:                    # game on another monitor: use the primary
                x, y = 20, 20
                w = min(w, pw - 40)
            elif vx + vw - gr >= 500:                   # room to the right of the game
                x, y = gr + 8, max(vy, gt)
                w = min(w, vx + vw - gr - 16)
            elif gl - vx >= 500:
                w = min(w, gl - vx - 16)
                x, y = gl - w - 8, max(vy, gt)
            else:
                x, y = 20, 20
        except Exception:
            x, y = 20, 20
            h = min(h, self.root.winfo_screenheight() - 80)
        self.root.minsize(480, 560)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def covers_game(self):
        try:
            gl, gt, gr, gb = window_rect(find_window())
        except Exception:
            return False
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        w, h = self.root.winfo_width(), self.root.winfo_height()
        return x < gr and x + w > gl and y < gb and y + h > gt and self.root.state() != "iconic"

    # ================================================================ running the bot
    def start_or_stop(self):
        """The one big button: stops whatever plays the character, else starts training."""
        now = self.driving()
        if now is None:
            self.start()
        elif now == "train":
            self.stop()
        else:
            getattr(self, f"{now}_stop").set()
            print(f"[app] stopping: {self.DOING[now].lower()}")

    def start(self):
        if not self.free_to_drive() or not self.save_settings():
            return
        self.stop_event.clear()
        self.state, self.ended = "loading", None
        path = self.pipe.new_file()
        print(f"[app] starting - log file {path.name}")
        self.worker = threading.Thread(target=self.run_bot, daemon=True)
        self.worker.start()

    def run_bot(self):
        try:
            build = make_build(self.s, self.stop_event)

            def started(h):
                self.hunter = h
                self.state = "running"
            session.hunt_with_travel(self.s, self.stop_event, float(self.s["minutes"] or 0), build,
                                     game_keys(self.s), on_hunter=started)
        except BaseException as e:            # NotFocused, Stopped, window not found...
            self.stopped_by("app", e)
        finally:
            self.state, self.ended = "idle", time.time()

    def stopped_by(self, tag, e):
        """(from a thread) What drove the character ended with the error `e`: in the log and at the
        bottom of the window; a real bug with where it happened."""
        kind = type(e).__name__
        if kind in ("Stopped", "KeyboardInterrupt"):
            print(f"[{tag}] stopped")
            return
        plain = kind in ("NotFocused", "NoMinimap", "SystemExit") or "window not found" in str(e)
        print(f"[{tag}] stopped: {e}" if plain else f"[{tag}] stopped: {kind}: {e}")
        if not plain:
            import traceback
            traceback.print_exception(e)
        self.later(self.say, "Stopped: " + ("MapleStory isn't open." if "window not found" in str(e) else str(e)), True)

    def stop(self):
        if self.state in ("running", "loading"):
            self.state = "stopping"
            self.stop_event.set()
            print("[app] stopping - releasing keys")

    def finish(self):
        h = self.hunter
        if self.state == "running" and h is not None:
            h.goal_reached = True              # the run loop then parks on a safe platform
            print("[app] finishing: walking to a safe platform, then stopping")

    def on_close(self):
        self.closing = True
        if self.keypad:
            self.keypad.close()                  # (lets go of its keys)
        if self._save_job:
            self.save_settings()
        if self.driving():
            self.start_or_stop()
        for th in (self.worker, *(getattr(self, f"{n}_thread", None) for n in ("get21", "travel", "learn", "points"))):
            if th is not None and th.is_alive():
                th.join(timeout=5)
        if self.hotkeys:
            self.hotkeys.close()
        self.root.destroy()

    # ================================================================ refreshing
    def poll(self):
        try:
            self.mind_front()
            self.drain_log()
            self.forget_said()
            self.refresh_header()
            if self.page == "Home":
                self.refresh_home()
        except Exception as e:                 # never let a drawing glitch kill the UI loop
            self.log_line(time.strftime("%H:%M:%S"), f"[app] display error: {type(e).__name__}: {e}")
        self.root.after(250, self.poll)

    def later(self, f, *args):
        """For threads: run f(*args) in the window's own thread (Tk isn't thread-safe)."""
        self.todo.put((f, args))

    def poll_todo(self):
        while not self.todo.empty():
            f, args = self.todo.get_nowait()
            try:
                f(*args)
            except Exception as e:
                print(f"[app] {type(e).__name__}: {e}")
        if not self.closing:
            self.root.after(40, self.poll_todo)          # (the hotkeys come this way: no waiting)

    def drain_log(self):
        for _ in range(300):
            try:
                stamp, line = self.q.get_nowait()
            except queue.Empty:
                break
            self.log_line(stamp, line)

    def refresh_header(self):
        if not self.built:
            return
        h, who, now = self.hunter, self.who, self.driving()
        live = h if now == "train" and self.state == "running" else None
        if live is not None:
            who = {**who, "seen": True, "name": h.character or who.get("name"), "level": h.level or who.get("level"),
                   "hp": h.hp, "mp": h.mp, "exp": h.exp}
        name = who.get("name")
        t.put(self.lbl_name, text=name or "No character yet", text_color=t.FG if name else t.MIST)
        t.put(self.lbl_level, text="  ".join(p for p in (f"Lv {who['level']}" if who.get("level") else "",
                                                         who.get("job") or "") if p))
        ms = self.map_state or {}
        here = (ms.get("live") or {}).get("wz_name") if now and (ms.get("live_age") or 99) < 15 else None
        t.put(self.lbl_map, text=here or who.get("map") or "Map not known yet" if who.get("seen") else
              "MapleStory isn't open" if who else "Looking for MapleStory…")
        for k, b in self.bars.items():
            b.set(who.get(k))
        if live is not None:
            el = time.time() - h.started
            rate, gained = h.exp_gained / el * 3600 if el > 60 else None, h.exp_gained       # (as on Home)
        else:
            rate, gained = self.meter.read()
        left = to_level(rate, who.get("exp"))
        t.put(self.lbl_exp, text="" if who.get("exp") is None else "Measuring EXP per hour…" if rate is None else "   ·   ".join(
            [f"{rate * 100:.1f}% EXP / hour", f"Next level in {level_in(left)}", f"+{gained * 100:.1f}% so far"]))

        col, text = t.MIST, "Ready"
        if now == "train":
            col, text = {"loading": (t.YELLOW, "Starting…"), "running": (t.GREEN, "Training"),
                         "stopping": (t.EMBER, "Stopping…")}.get(self.state, (t.MIST, "Ready"))
            if live is not None and h.intent.startswith("paused"):
                col, text = t.EMBER, "Paused: the game isn't in front"
        elif now:
            col, text = t.GREEN, self.DOING[now]
        t.put(self.lbl_state, text=f"●  {text}", text_color=col)
        turn = getattr(live, "turn", None)
        if turn:
            left = max(0, turn["until"] - time.time())
            plan = f"{int(left // 60)}:{int(left % 60):02d} left here, then {turn['next']}"
        elif now and now != "train":
            plan = ""
        else:
            plan = session.plan_text(self.s, self._tidx)
        t.put(self.lbl_plan, text=plan)
        t.put(self.btn_start, text="Stop" if now else "Start", state="disabled" if self.state == "stopping" else "normal",
              **t.BUTTON_LOOKS["stop" if now else "go"])
        if (self.state == "running") != bool(self.btn_finish.winfo_manager()):
            if self.state == "running":
                self.btn_finish.pack(side="right", padx=(0, 6))
            else:
                self.btn_finish.pack_forget()
        # the buttons that start something on their page
        t.put(self.btn_go, text="Stop walking" if now == "travel" else "Walk there now")
        t.put(self.btn_points, text="Stop" if now == "points" else "Add points now")
        t.put(self.btn_learn, text="Stop" if now == "learn" else "Start")
        t.put(self.btn_rec, text="Stop recording" if self.rec_stop is not None else "Record")
        if self.g21 is not None:
            t.put(self.btn_g21, text="Stop" if now == "get21" else "Start Get to 21",
                  **t.BUTTON_LOOKS["stop" if now == "get21" else "go"])

        # the banner only comes or goes after 2 s the same way: it moves the page when shown
        cover = self.covers_game()
        if cover != getattr(self, "_cover_raw", None):
            self._cover_raw, self._cover_since = cover, time.time()
        if time.time() - self._cover_since >= 2.0 and cover != bool(self.lbl_warn.winfo_manager()):
            if cover:
                self.lbl_warn.grid(row=1, column=1, sticky="ew", padx=10, pady=(8, 0))
            else:
                self.lbl_warn.grid_remove()

    def poll_map(self):
        try:
            import maphints
            self.map_state = maphints.state()
            live = self.map_state.get("live") or {}
            if live.get("wz_id") is not None and (self.map_state.get("live_age") or 99) < 15:
                self.set_travel_here(f"{int(live['wz_id']):09d}")
            if self.page == "Advanced":
                self.draw_map()
            self.refresh_mobs(live.get("wz_id"))
            self.refresh_rotation()
            if self.page == "Get to 21" and self.driving() == "get21":
                self.refresh_get21()
        except Exception as e:
            self.map_info.configure(text=f"map not available: {e}")
        self.root.after(2000, self.poll_map)

    def run(self):
        self.root.mainloop()


def make_build(s, stop):
    """Load what a session needs once; returns build(controller) -> a Hunter set up by the settings."""
    from brain import Brain
    from hunt import pick_weights
    weights = pick_weights(RUNS, None if s["model"] == "auto" else s["model"])
    print("monster detector:", f"trained model {weights.parent.parent.name}" if weights else "template matching")
    apply_ignored(s)
    prof = profile_opts(s)
    print(f"class: {s.get('profile')} (skill key: {prof.get('skill') or 'none'}"
          + (", skill only - rests when out of MP" if only_skill(s) else "") + ")")
    if s.get("until_level"):
        print(f"goal: stop at level {s['until_level']}")

    def build(c):
        h = Brain(use_yolo=weights is not None, weights=weights, keys=game_keys(s), stop_event=stop,
                  potion_key=s["potion_key"] or None, characters=s.get("characters"), controller=c)
        h.skill_only = only_skill(s)
        apply_cc(h, s)
        apply_range(h, s)
        h.until_level = int(s.get("until_level") or 0) or None
        return h
    return build


HEADLESS_PID = ROOT / "logs" / "headless.pid"     # a windowless bot is running (its pid)
HEADLESS_STOP = ROOT / "logs" / "headless.stop"   # ask it to stop (it checks every second)


def close_previous(titles=(APP_TITLE, "Maple bot"), wait=8.0):
    """Close any bot already running - windows (the normal way: it stops, releases keys, saves
    the map) and a windowless one (asked to stop through HEADLESS_STOP) - so starting a new one
    never leaves several running."""
    if HEADLESS_PID.exists():
        try:
            import psutil
            alive = psutil.pid_exists(int(HEADLESS_PID.read_text()))
        except Exception:
            alive = False
        if alive:
            HEADLESS_STOP.write_text("stop")
            end = time.time() + wait
            while HEADLESS_PID.exists() and time.time() < end:
                time.sleep(0.2)
            print("[app] stopped the windowless bot that was running")
        HEADLESS_PID.unlink(missing_ok=True)
        HEADLESS_STOP.unlink(missing_ok=True)
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        buf = ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, buf, 64)
        if buf.value in titles:                 # (the old name too: one still open from before)
            found.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    for h in found:
        user32.PostMessageW(h, 0x0010, 0, 0)          # WM_CLOSE
    end = time.time() + wait
    while found and time.time() < end and any(user32.IsWindow(h) for h in found):
        time.sleep(0.2)
    if found:
        print(f"[app] closed {len(found)} bot window(s) that were already open")


def run_headless(minutes, profile=None, hunt_map=None):
    """The bot without the window (python app.py): no live view to draw, so
    less CPU. Output goes to the console and logs/hunt_<time>.log. Stop with the start/stop
    hotkey (F9), Ctrl+C, or by starting another copy; the finish hotkey (F10) parks first.
    hunt_map: a map id, or several separated by ';' (a plan to go round)."""
    import os
    from hunt import Tee
    s = load_settings()
    if config.UNREADABLE:
        sys.exit(f"[app] {config.UNREADABLE}")
    if profile:
        use_class(s, profile)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"hunt_{datetime.now():%Y%m%d_%H%M%S}.log"
    sys.stdout = Tee(path)
    hk = s["hotkeys"]
    print(f"[app] starting without the window - log file {path.name}\n"
          f"      {hk['start_stop'].upper()} or Ctrl+C = stop, {hk['finish'].upper()} = finish & park"
          f" (python app.py -u opens the window instead)")
    stop = threading.Event()
    box = {}

    def fire(name):
        if name == "start_stop":
            print("[app] stopping - releasing keys")
            stop.set()
        elif name == "finish" and box.get("h") is not None:
            box["h"].goal_reached = True
            print("[app] finishing: walking to a safe platform, then stopping")

    keys = Hotkeys(dict(hk), fire, print)
    HEADLESS_PID.write_text(str(os.getpid()))
    HEADLESS_STOP.unlink(missing_ok=True)

    def watch_stop_file():
        while not stop.is_set():
            if HEADLESS_STOP.exists():
                print("[app] another copy is starting - stopping this one")
                stop.set()
            time.sleep(1.0)
    threading.Thread(target=watch_stop_file, daemon=True).start()

    h = None
    try:
        if hunt_map:
            s["hunt_plan"] = [m for m in hunt_map.split(";") if m]          # (this run only)
        h = session.hunt_with_travel(s, stop, minutes, make_build(s, stop), game_keys(s),
                                     on_hunter=lambda hh: box.__setitem__("h", hh))
    except KeyboardInterrupt:
        stop.set()
        print("[app] Ctrl+C - stopped")
    except BaseException as e:            # NotFocused, Stopped, window not found...
        print(f"[app] stopped: {type(e).__name__}: {e}")
    finally:
        stop.set()
        if h is not None:
            h.c.release_all()
        keys.close()
        HEADLESS_PID.unlink(missing_ok=True)
        HEADLESS_STOP.unlink(missing_ok=True)


if __name__ == "__main__":
    # python app.py [--minutes=N]          run the bot right away, no window (less CPU)
    # python app.py -u [--start] [--minutes=N] [--exit]
    #                                      the window (--start: begin hunting at once,
    #                                      --exit: close the window when the run is over)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")    # (a profile called "Night ★" can't crash a print)
        except Exception:
            pass
    close_previous()
    minutes_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--minutes=")), None)
    profile_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--profile=")), None)
    # --hunt-map="Kerning City Middle Forest II" (or a map id): travel there, then hunt
    # --hunt-map="A;B": several maps = rotate between them (hunt_minutes on each)
    huntmap_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--hunt-map=")), None)
    if huntmap_arg:
        import travel as _travel
        _ids = []
        for _name in huntmap_arg.split(";"):
            _mid = _travel.resolve(_name.strip())
            if _mid is None:
                sys.exit(f"--hunt-map: no map called {_name.strip()!r}")
            _ids.append(_mid)
        huntmap_arg = ";".join(_ids)
    cc_every_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--cc-every=")), None)
    if "--cc-players" in sys.argv or cc_every_arg is not None:
        CC_OVERRIDE.update({"when_players": True} if "--cc-players" in sys.argv else {})
        CC_OVERRIDE.update({"every_minutes": float(cc_every_arg)} if cc_every_arg is not None else {})
    if profile_arg:
        load_settings()
        if config.UNREADABLE:
            sys.exit(f"[app] {config.UNREADABLE}")
        named = find_profile(profile_arg)
        if named:
            use_profile(named)                  # a named profile: all its settings
            profile_arg = None
        elif profile_arg.lower() not in PROFILES:
            sys.exit(f"--profile must be a profile ({', '.join(profile_names())}) "
                     f"or a class ({', '.join(PROFILES)})")
        else:
            profile_arg = profile_arg.lower()
    if "-u" not in sys.argv:
        run_headless(float(minutes_arg) if minutes_arg is not None else float(load_settings()["minutes"] or 0),
                     profile_arg, hunt_map=huntmap_arg)
        sys.exit(0)
    app = App()
    if profile_arg:
        profile_arg = profile_arg.lower()
        app.v_profile.set(profile_arg)
        use_class(app.s, profile_arg)
        app.load_class_fields()
    if minutes_arg is not None:
        app.v_minutes.set(minutes_arg)
    if huntmap_arg:
        app.s["hunt_plan"] = huntmap_arg.split(";")
        app.s["hunt_map"] = ""
        app.show_plan()
    if "--start" in sys.argv:
        app.root.after(1500, app.start)
    if "--exit" in sys.argv:
        # --exit: close the window once the run is over (tests / scheduled runs). A run
        # restarted from the window in the meantime keeps it open until that one ends too.
        def exit_when_done():
            if app.worker is not None and not app.worker.is_alive():
                app.on_close()
                return
            app.root.after(1000, exit_when_done)
        app.root.after(5000, exit_when_done)
    app.run()
