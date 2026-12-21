"""Desktop control panel for the hunting bot.

    python app.py

- Start / stop the bot (button or global hotkey, default F9), "finish" = walk to a safe
  platform and stop (default F10).
- Live view of what the bot sees (the game frame with its detections and target), what it's
  trying to do, HP / MP / EXP bars, EXP per hour, kills, loot picked up.
- Log, learned map (click platforms/ropes to correct it, same as the old web UI), settings
  (attack / loot / jump / potion keys, hotkeys, run length) saved to settings.json.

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
from tkinter import ttk, scrolledtext, messagebox

import cv2
from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent / "bot"))   # the bot's modules
from capture import grab

ROOT = Path(__file__).parent
SETTINGS = ROOT / "settings.json"
RUNS = ROOT / "runs/detect/runs"
DEFAULTS = {
    "keys": {"attack": "ctrl", "pickup": "z", "jump": "space"},
    # per class: skill key (blank = never use a skill), chair key (blank = none), and
    # skill_only = attack only with the skill and rest when MP runs out (later, for the mage)
    "change_channel": {"when_players": False, "every_minutes": 0},   # 0 = no timed changes
    "ignore_monsters": ["evil_eye", "copper_drake"],  # kinds the model mistakes things for (maple9 sees
                                                    # "copper_drake" over the minimap corner)
    "profile": "swordsman",
    "profiles": {"swordsman": {"skill": "c", "chair": "n", "skill_only": False},
                 "mage": {"skill": "", "chair": "", "skill_only": False}},
    "potion_key": "",
    "mp_potion_key": "",          # MP potions' quick-slot key (blank = none)
    "hp_potion_at": 0.50,         # drink an HP potion below this much HP (Settings slider)
    "mp_potion_at": 0.35,         # drink an MP potion below this much MP
    "buff_key": "",               # (old single buff - moved into "timers" as Buff 1)
    "buff_every": 0,
    "timers": [],                 # keys pressed every so many s: [{"name", "key", "every"}] -
                                  # Buff 1-3 and Pet food (see timers_of)
    "hotkeys": {"start_stop": "f9", "finish": "f10"},
    "minutes": 0,                 # 0 = until stopped
    "until_level": 0,             # 0 = no goal
    "model": "maple13a",
    "on_top": False,
    "hunt_map": "",               # (old: one map id - read as a one-map plan)
    "hunt_plan": [],              # map ids to hunt on: [] = where the character is; one = travel there
                                  # and stay; several = hunt each hunt_rotate_min minutes, in turn
    "hunt_rotate_min": 20,
    "rotation": True,             # hunt in laps over the spawn floors (game data), a varied order
    "rotation_style": "fast",     # "fast": move on once the floor looks empty, fight only what's in
                                  # the way on the trip; "clear": fight everything met, sweep each floor
    "attack_range": "auto",       # "auto": the weapon's hit box from the game data (by the
                                  # monster's edge); or screen px between you and a monster's centre
    "weapon": "auto",             # weapon kind for "auto" range (swordOS, swordTL, spear, ... -
                                  # weapon_reach.py); "auto" = the shortest sword
}

APP_TITLE = "Mesos Watch"


class Tip:
    """A small hover tooltip for a widget."""
    def __init__(self, widget, text, wrap=240):
        self.w, self.text, self.wrap, self.win = widget, text, wrap, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def show(self, _e=None):
        if self.win:
            return
        x, y = self.w.winfo_rootx() + 14, self.w.winfo_rooty() + self.w.winfo_height() + 2
        self.win = tk.Toplevel(self.w)
        self.win.wm_overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.geometry(f"+{x}+{y}")
        tk.Label(self.win, text=self.text, bg="#2d313a", fg=FG, font=("Segoe UI", 8), justify="left",
                 wraplength=self.wrap, padx=6, pady=4, relief="solid", bd=1).pack()

    def hide(self, _e=None):
        if self.win:
            self.win.destroy()
            self.win = None
BG, PANEL, FG, MUTED, LINE = "#16181d", "#20232a", "#e6e6e6", "#9aa0a6", "#33373f"
WZ_COL = "#b9a7ff"     # floors known from the game data, not stood on yet
GREEN, RED, BLUE, ORANGE, YELLOW, PINK, GREY = ("#3ddc84", "#ff5c5c", "#5cb8ff", "#ffa94d",
                                                 "#ffd43b", "#ff4fd8", "#a0a4ab")
ROPE_COL = "#c08cff"        # ropes/ladders the model sees (violet)
MOB_COLOURS = {"snail": "#7cd67c", "blue_snail": BLUE, "red_snail": RED, "shroom": ORANGE,
               "orange_mushroom": "#ffd27a", "slime": "#9cff57", "stump": "#c8955a", "dark_stump": "#8a7a6a",
               "green_mushroom": "#7fbf6a"}


# Named profiles: each one is a complete set of settings (keys, buffs, rotation, maps...).
# settings.json keeps the active profile's settings at the top level - what the bot and its
# helpers (alert.py, travel.py, tools/sim_stay.py) read - plus every profile under
# "_profiles" and the active one's name under "_active".
PROFILE_STORE = {}            # name -> settings dict
ACTIVE_PROFILE = None


def _with_defaults(s):
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in s.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def _plain(s):
    return {k: v for k, v in s.items() if k not in ("_profiles", "_active")}


def load_settings():
    """The active profile's settings (DEFAULTS filled in). Settings from before named profiles
    become one profile, named after the class they were set up for."""
    global PROFILE_STORE, ACTIVE_PROFILE
    try:
        raw = json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        raw = {}
    store = raw.get("_profiles") if isinstance(raw.get("_profiles"), dict) else {}
    active = raw.get("_active")
    flat = _plain(raw)
    if not store:
        active = (flat.get("profile") or "swordsman").capitalize()
        store = {active: flat}
    elif active not in store:
        active = next(iter(store))
        flat = store[active]
    PROFILE_STORE = {n: _plain(v) for n, v in store.items()}
    PROFILE_STORE[active] = flat          # (the top level is the live copy of the active one)
    ACTIVE_PROFILE = active
    if "_profiles" not in raw and raw:
        try:
            write_settings(flat)              # older settings: saved as the first profile now
        except OSError:
            pass
    return _with_defaults(flat)


def write_settings(s):
    """Save the active profile's settings `s` (and keep every other profile)."""
    PROFILE_STORE[ACTIVE_PROFILE] = json.loads(json.dumps(_plain(s)))
    out = dict(_plain(s))
    out["_active"] = ACTIVE_PROFILE
    out["_profiles"] = PROFILE_STORE
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(SETTINGS)                     # (never a half-written settings file)


def profile_names():
    return sorted(PROFILE_STORE, key=str.lower)


def use_profile(name):
    """Make `name` the active profile; its settings (DEFAULTS filled in)."""
    global ACTIVE_PROFILE
    ACTIVE_PROFILE = name
    s = _with_defaults(PROFILE_STORE[name])
    write_settings(s)
    return s


def find_profile(name):
    """The profile called `name` (case ignored), or None."""
    want = (name or "").strip().lower()
    return next((n for n in PROFILE_STORE if n.lower() == want), None)


PROFILES = ("swordsman", "mage")


def profile_opts(s, name=None):
    """The settings of a class profile (the selected one by default)."""
    name = name or s.get("profile") or "swordsman"
    p = dict(DEFAULTS["profiles"].get(name, {}))
    p.update(s.get("profiles", {}).get(name, {}))
    return p


TIMER_NAMES = ("Buff 1", "Buff 2", "Buff 3", "Pet food")


def timers_of(s):
    """The timed keys, one per TIMER_NAMES row: from settings "timers", or (older settings)
    the single buff_key / buff_every as Buff 1."""
    saved = {t.get("name"): t for t in s.get("timers") or []}
    if not saved and s.get("buff_key"):
        saved = {"Buff 1": {"key": s.get("buff_key"), "every": s.get("buff_every") or 0}}
    out = []
    for name in TIMER_NAMES:
        t = saved.get(name) or {}
        try:
            every = max(0.0, float(t.get("every") or 0))
        except (TypeError, ValueError):
            every = 0.0
        out.append({"name": name, "key": (t.get("key") or "").strip().lower(), "every": every})
    return out


def game_keys(s, profile=None):
    """The keys the bot presses: the shared ones plus the profile's skill and chair keys."""
    k = dict(s["keys"])
    p = profile_opts(s, profile)
    k["skill"], k["chair"] = p.get("skill", ""), p.get("chair", "")
    k["aoe"] = p.get("aoe", "")
    return k


CC_OVERRIDE = {}      # from the command line (--cc-players, --cc-every=N): this run only


def apply_ignored(s):
    """Monster kinds the bot should never see (settings "ignore_monsters")."""
    import detect
    detect.IGNORED = {k.strip().lower().replace(" ", "_") for k in s.get("ignore_monsters") or []}
    if detect.IGNORED:
        print("ignoring monsters: " + ", ".join(sorted(k.replace("_", " ") for k in detect.IGNORED)))


def apply_range(h, s):
    try:
        h.aoe_count = max(2, int(profile_opts(s).get("aoe_count") or 4))
    except (TypeError, ValueError):
        h.aoe_count = 4
    h.mob_rules = dict(s.get("mob_rules") or {})          # (Monsters tab)
    h.mp_potion_key = s.get("mp_potion_key") or None     # (applied with the range: same callers)
    h.mob_hits = dict(s.get("mob_hits") or {})            # (Monsters tab: hits in a row)
    try:
        h.hp_potion_at = min(0.95, max(0.05, float(s.get("hp_potion_at", 0.5))))
        h.mp_potion_at = min(0.95, max(0.0, float(s.get("mp_potion_at", 0.35))))
    except (TypeError, ValueError):
        pass
    h.timers = [t for t in timers_of(s) if t["key"] and t["every"] > 0]
    rng = s.get("attack_range")
    if str(rng).strip().lower() in ("auto", "", "none"):
        import weapon_reach
        kind = weapon_reach.weapon_for(s.get("weapon"), s.get("profile"))
        r = weapon_reach.reach(kind)
        if r:
            h.reach = r
            h.attack_range = r["far"] + 18          # centre distance to a typical (snail-sized) monster
            if getattr(h, "_reach_said", None) != kind:
                h._reach_said = kind
                print(f"attack reach from the game data ({kind}): a swing hits a monster whose edge is "
                      f"within {r['far']} px")
            return _apply_rotation(h, s)
        rng = 45
    h.reach = None
    try:
        h.attack_range = max(10.0, float(rng))
    except (TypeError, ValueError):
        pass
    _apply_rotation(h, s)


def _apply_rotation(h, s):
    style = s.get("rotation_style") or "fast"
    stay = style == "stay" and bool(s.get("rotation", True))
    clear = style in ("clear", "stay")
    ex = getattr(h, "explorer", None)
    if ex is not None:
        ex.lap_mode = bool(s.get("rotation", True)) and not stay     # laps over the spawn floors
        floors = {k: list(v) for k, v in (s.get("stay_floors") or {}).items()}
        if stay and (not getattr(ex, "stay_mode", False) or getattr(ex, "stay_floors", None) != floors):
            ex.home = None                       # (re)pick the floors from now
        ex.stay_floors = floors
        ex.stay_mode = stay
    said = "stay" if stay else ("clear" if clear else "fast")
    if getattr(h, "_rot_said", None) != said:
        h._rot_said = said
        print("rotation: " + {"stay": "stay on the chosen floors (or the start floor) - fight "
                                       "everything, walk them in turn, fight back if knocked off",
                              "clear": "clear each floor - fight every monster met, sweep each "
                                       "floor before moving on",
                              "fast": "rotate fast"}[said])
    h.clear_mode = clear
    if ex is not None:
        ex.clear_mode = clear


def apply_cc(h, s):
    """Channel-change options from the settings (and the command line) onto a Hunter."""
    cc = {**(s.get("change_channel") or {}), **CC_OVERRIDE}
    h.cc_players = bool(cc.get("when_players"))
    h.cc_every = float(cc.get("every_minutes") or 0)
    if h.cc_players or h.cc_every:
        print("change channel: " + ", ".join(
            (["when other players are on the map"] if h.cc_players else [])
            + ([f"every {h.cc_every:g} min"] if h.cc_every else [])))


def valid_key(name):
    """Is this a key name the input driver can press?"""
    try:
        from interception._keycodes import get_key_information
        get_key_information(name)
        return True
    except Exception:
        return False


TK_TO_KEY = {"control_l": "ctrl", "control_r": "ctrl", "alt_l": "alt", "alt_r": "alt",
             "shift_l": "shift", "shift_r": "shift", "space": "space", "delete": "delete",
             "insert": "insert", "home": "home", "end": "end", "prior": "pageup", "next": "pagedown",
             "return": "enter", "tab": "tab", "escape": "esc", "backspace": "backspace",
             "up": "up", "down": "down", "left": "left", "right": "right", "pause": "pause",
             "scroll_lock": "scrolllock", "minus": "-", "equal": "=", "comma": ",", "period": ".",
             "semicolon": ";", "apostrophe": "'", "bracketleft": "[", "bracketright": "]",
             "slash": "/", "backslash": "\\", "grave": "`"}


def tk_key(event):
    k = event.keysym.lower()
    if k in TK_TO_KEY:
        return TK_TO_KEY[k]
    if len(k) == 1 or (k.startswith("f") and k[1:].isdigit()):
        return k
    return None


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
        self.buf = ""

    def new_file(self):
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        if self.f:
            self.f.close()
        path = logs / f"hunt_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.f = open(path, "w", encoding="utf-8")
        return path

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            stamp = f"{datetime.now():%H:%M:%S}"
            if self.f and line.strip():
                self.f.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + " " + line + "\n")
                self.f.flush()
            self.q.put((stamp, line))

    def flush(self):
        pass


class App:
    def __init__(self):
        self.s = load_settings()
        self.q = queue.Queue()
        self.pipe = LogPipe(self.q)
        sys.stdout = self.pipe
        sys.stderr = self.pipe
        self.hunter = None
        self.worker = None
        self.stop_event = threading.Event()
        self.state = "idle"             # idle / loading / running / stopping
        self.last_result = ""
        self.map_sel = {"a": None, "b": None, "rope": None, "portal": None}
        self.map_state = None
        self.map_scale = 3

        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self.root.configure(bg=BG)
        self.style()
        self.build()
        self.place_window()
        self.hotkeys = None
        self.register_hotkeys()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(200, self.poll)
        self.root.after(300, self.poll_view)
        self.root.after(1000, self.poll_map)
        print("[app] ready - press Start (or the hotkey) with MapleStory open on the hunting map")

    # ---------------------------------------------------------------- layout
    def style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor=LINE,
                     font=("Segoe UI", 8))
        st.configure("TFrame", background=BG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Panel.TLabel", background=PANEL)
        st.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        st.configure("Big.TLabel", background=PANEL, font=("Segoe UI", 11, "bold"))
        st.configure("Head.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 7, "bold"))
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(6, 2))
        st.map("TNotebook.Tab", background=[("selected", "#2d313a")], foreground=[("selected", FG)])
        st.configure("TButton", background="#2d313a", foreground=FG, padding=(6, 2))
        st.map("TButton", background=[("active", "#3a3f4a")])
        st.configure("Go.TButton", background="#1f6b45")
        st.map("Go.TButton", background=[("active", "#26875a")])
        st.configure("Stop.TButton", background="#7a2a2a")
        st.map("Stop.TButton", background=[("active", "#963434")])
        st.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=16)
        st.configure("Treeview.Heading", background="#2d313a", foreground=FG)
        st.configure("TCheckbutton", background=PANEL, foreground=FG)
        st.configure("TEntry", fieldbackground="#15171b", foreground=FG, insertcolor=FG)
        st.configure("TCombobox", fieldbackground="#15171b", foreground=FG, arrowcolor=FG)
        st.map("TCombobox", fieldbackground=[("readonly", "#15171b")], foreground=[("readonly", FG)],
               selectbackground=[("readonly", "#15171b")], selectforeground=[("readonly", FG)])
        st.configure("Small.TButton", padding=(3, 0), font=("Segoe UI", 7))

    def build(self):
        pbar = ttk.Frame(self.root, style="Panel.TFrame", padding=(6, 3))
        pbar.pack(fill="x")
        ttk.Label(pbar, text="PROFILE", style="Head.TLabel").pack(side="left")
        self.v_named = tk.StringVar(value=ACTIVE_PROFILE)
        self.cb_named = ttk.Combobox(pbar, textvariable=self.v_named, state="readonly",
                                     values=profile_names(), width=22)
        self.cb_named.pack(side="left", padx=(6, 4))
        self.cb_named.bind("<<ComboboxSelected>>", lambda e: self.pick_profile(self.v_named.get()))
        Tip(self.cb_named, "Each profile keeps all its own settings: keys, buffs, potions, rotation, "
                           "maps, monsters. Switching saves the current one first.")
        for text, cmd in (("New", self.new_profile), ("Rename", self.rename_profile),
                          ("Delete", self.delete_profile)):
            ttk.Button(pbar, text=text, style="Small.TButton", command=cmd, width=7).pack(side="left", padx=1)
        top = ttk.Frame(self.root, padding=(6, 4))
        top.pack(fill="x")
        self.btn_start = ttk.Button(top, text="Start", style="Go.TButton", command=self.toggle, width=6)
        self.btn_start.pack(side="left")
        self.btn_finish = ttk.Button(top, text="Finish", command=self.finish, width=6)
        self.btn_finish.pack(side="left", padx=3)
        self.btn_learn = ttk.Button(top, text="Learn", command=self.toggle_learn, width=6)
        self.btn_learn.pack(side="left", padx=3)
        self.btn_rec = ttk.Button(top, text="Rec 1m", command=self.toggle_record, width=6)
        self.btn_rec.pack(side="left")
        self.lbl_state = ttk.Label(top, text="", font=("Segoe UI", 9, "bold"))
        self.lbl_state.pack(side="left", padx=6)
        self.lbl_hot = ttk.Label(top, text="", foreground=MUTED)
        self.lbl_hot.pack(side="right")
        self.lbl_warn = tk.Label(self.root, text="", bg="#5a1f1f", fg=FG, anchor="w", padx=10)
        planrow = ttk.Frame(self.root, padding=(6, 0, 6, 2))
        planrow.pack(fill="x")
        ttk.Button(planrow, text="Change", style="Small.TButton",
                   command=lambda: self.nb.select(self.travel_tab)).pack(side="right", padx=(6, 0))
        self.lbl_plan = ttk.Label(planrow, text="", foreground=MUTED, width=1)   # (never widens it)
        self.lbl_plan.pack(side="left", fill="x", expand=True)

        body = ttk.Frame(self.root, padding=(6, 0, 6, 6))
        body.pack(fill="both", expand=True)
        # uniform: the columns split the width by weight alone, never by what's in them -
        # otherwise the "On screen: ..." line changing length resized the live view every frame
        body.columnconfigure(0, weight=5, uniform="cols")
        body.columnconfigure(1, weight=2, uniform="cols", minsize=175)
        body.rowconfigure(1, weight=1)

        # live view
        left = ttk.Frame(body, style="Panel.TFrame", padding=4)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        ttk.Label(left, text="WHAT THE BOT SEES", style="Head.TLabel").pack(anchor="w")
        holder = tk.Frame(left, bg="#000", height=190)
        holder.pack(fill="x", pady=(2, 3))
        holder.pack_propagate(False)                     # fixed height: the image fits into it
        self.view = tk.Label(holder, bg="#000", fg=MUTED, text="Not running - press Start",
                             font=("Segoe UI", 8))
        self.view.pack(fill="both", expand=True)
        self.view_holder = holder
        self.lbl_intent = ttk.Label(left, text="Doing: -", style="Panel.TLabel",
                                    font=("Segoe UI", 9, "bold"), width=1)
        self.lbl_intent.pack(anchor="w", fill="x")
        self.lbl_intent.bind("<Configure>", lambda e: self.lbl_intent.configure(wraplength=max(200, e.width - 4)))
        self.lbl_seen = ttk.Label(left, text="", style="Muted.TLabel", width=1)   # width=1: never widens the panel
        self.lbl_seen.pack(anchor="w", fill="x")

        # stats
        right = ttk.Frame(body, style="Panel.TFrame", padding=5)
        right.grid(row=0, column=1, sticky="nsew")
        ttk.Label(right, text="CHARACTER", style="Head.TLabel").pack(anchor="w")
        self.bars = tk.Canvas(right, height=46, bg=PANEL, highlightthickness=0)
        self.bars.pack(fill="x", pady=(2, 4))
        self.lbl_session = ttk.Label(right, text="THIS SESSION", style="Head.TLabel")
        self.lbl_session.pack(anchor="w")
        grid = ttk.Frame(right, style="Panel.TFrame")
        grid.pack(fill="x", pady=2)
        self.stat = {}
        # short labels and short values: two pairs a row fit in ~175 px (long ones like
        # "Items picked up" / "4.6% of a level" pushed the second pair out of the window)
        rows = [("time", "Time"), ("levels", "Lv-ups"), ("exp_h", "EXP/h"), ("gained", "EXP +"),
                ("to_level", "Next lv"), ("rests", "Rests"), ("kills", "Kills"), ("kills_h", "Kills/h"),
                ("loot", "Items"), ("mesos", "Mesos"), ("platform", "Floor")]
        for c in (1, 3):
            grid.columnconfigure(c, weight=1)
        for i, (k, name) in enumerate(rows):
            ttk.Label(grid, text=name, style="Muted.TLabel").grid(row=i // 2, column=(i % 2) * 2,
                                                                  sticky="w", padx=(0, 3), pady=0)
            self.stat[k] = ttk.Label(grid, text="-", style="Panel.TLabel", font=("Segoe UI", 8, "bold"),
                                     width=1)          # (a long value is cut, never widens it)
            self.stat[k].grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="ew", padx=(0, 4), pady=0)

        # tabs
        nb = ttk.Notebook(body)
        nb.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(4, 0))
        self.nb = nb
        self.log = scrolledtext.ScrolledText(nb, bg="#111317", fg="#cfd3d8", insertbackground=FG,
                                             font=("Consolas", 8), relief="flat", height=9, wrap="word")
        self.log.tag_config("kill", foreground=GREEN)
        self.log.tag_config("loot", foreground=YELLOW)
        self.log.tag_config("warn", foreground=RED)
        self.log.tag_config("rest", foreground=BLUE)
        self.log.tag_config("app", foreground=PINK)
        nb.add(self.log, text="Log")
        self.show_status = tk.BooleanVar(value=False)

        lootf = ttk.Frame(nb, style="Panel.TFrame", padding=4)
        self.loot_tree = ttk.Treeview(lootf, columns=("n",), show="tree headings", height=8)
        self.loot_tree.heading("#0", text="Item")
        self.loot_tree.heading("n", text="Count")
        self.loot_tree.column("n", width=50, anchor="e")
        self.loot_tree.pack(side="left", fill="both", expand=True)
        self.loot_recent = tk.Listbox(lootf, bg="#111317", fg="#cfd3d8", relief="flat",
                                      font=("Consolas", 8), width=34)
        self.loot_recent.pack(side="left", fill="both", expand=True, padx=(8, 0))
        nb.add(lootf, text="Loot")

        self.build_map_tab(nb)
        self.build_travel_tab(nb)
        self.build_get21_tab(nb)
        self.build_rotation_tab(nb)
        self.build_settings_tab(nb)
        self.build_mobs_tab(nb)
        self.build_learn_tab(nb)
        self.show_hunt_map()

    MOB_CHOICES = {"Skill": "skill", "Attack": "attack", "Skip": "skip"}

    def build_mobs_tab(self, nb):
        """The monsters of the map the bot is on (game data), each set to Skill / Attack /
        Skip. Saved per monster (settings "mob_rules"), so a choice holds on every map."""
        f = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(f, text="Monsters")
        top = ttk.Frame(f, style="Panel.TFrame")
        top.pack(fill="x")
        self.mobs_title = ttk.Label(top, text="Start the bot on a map to see its monsters.",
                                    style="Panel.TLabel")
        self.mobs_title.pack(side="left")
        i = ttk.Label(top, text="ⓘ", style="Muted.TLabel", cursor="question_arrow")
        i.pack(side="left", padx=(6, 0))
        Tip(i, "Skill: the skill key while there's MP (else a plain attack). Attack: plain "
               "attacks only - saves MP on weak monsters. Skip: never fought or chased. "
               "Then hits: swings in a row once in reach, without stopping to check if it died "
               "in between (Auto: what its kills have usually taken this run). "
               "Applies right away; kept per monster, on every map.")
        self.mobs_rows = ttk.Frame(f, style="Panel.TFrame")
        self.mobs_rows.pack(fill="x", anchor="w", pady=(6, 0))
        self._mobs_map = None

    def refresh_mobs_tab(self, mid):
        """Rebuild the Monsters list when the map changes."""
        if mid == self._mobs_map or not hasattr(self, "mobs_rows"):
            return
        self._mobs_map = mid
        for w in self.mobs_rows.winfo_children():
            w.destroy()
        try:
            import wzmaps
            m = wzmaps.load(mid) if mid is not None else None
        except Exception:
            m = None
        if not m:
            self.mobs_title.configure(text="No game data for this map.")
            return
        from hunt import mob_key
        counts = {}
        for sp in m.get("spawns") or []:
            if sp.get("name"):
                counts[sp["name"]] = counts.get(sp["name"], 0) + 1
        self.mobs_title.configure(text=f"{m.get('name') or 'This map'}: {len(counts)} kinds of monster")
        if not counts:
            ttk.Label(self.mobs_rows, text="No monsters spawn here.", style="Muted.TLabel").grid(row=0, column=0)
            return
        rules = self.s.setdefault("mob_rules", {})
        back = {v: k for k, v in self.MOB_CHOICES.items()}
        for r, (name, n) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1])):
            key = mob_key(name)
            ttk.Label(self.mobs_rows, text=name, style="Panel.TLabel").grid(row=r, column=0, sticky="w", pady=1)
            ttk.Label(self.mobs_rows, text=f"{n} spawns", style="Muted.TLabel").grid(
                row=r, column=1, sticky="w", padx=(8, 8))
            v = tk.StringVar(value=back.get(rules.get(key, "skill"), "Skill"))
            cb = ttk.Combobox(self.mobs_rows, textvariable=v, state="readonly", width=8,
                              values=list(self.MOB_CHOICES))
            cb.grid(row=r, column=2, sticky="w", pady=1)
            cb.bind("<<ComboboxSelected>>", lambda e, k=key, v=v, nm=name: self.set_mob_rule(k, v.get(), nm))
            hv = tk.StringVar(value=str((self.s.get("mob_hits") or {}).get(key, "auto")).capitalize())
            hb = ttk.Combobox(self.mobs_rows, textvariable=hv, state="readonly", width=5,
                              values=["Auto", "1", "2", "3", "4"])
            hb.grid(row=r, column=3, sticky="w", padx=(6, 0), pady=1)
            hb.bind("<<ComboboxSelected>>", lambda e, k=key, v=hv, nm=name: self.set_mob_hits(k, v.get(), nm))

    def set_mob_hits(self, key, choice, name):
        """Swings in a row at this monster: 1-4, or Auto (what its kills have taken)."""
        hits = self.s.setdefault("mob_hits", {})
        if choice.lower() == "auto":
            hits.pop(key, None)                    # (the default)
        else:
            hits[key] = int(choice)
        write_settings(self.s)
        if self.hunter is not None:
            self.hunter.mob_hits = dict(hits)
        print(f"[app] {name}: hit {choice.lower()}{' times' if choice.isdigit() else ''} in a row")

    def set_mob_rule(self, key, choice, name):
        rule = self.MOB_CHOICES.get(choice, "skill")
        rules = self.s.setdefault("mob_rules", {})
        if rule == "skill":
            rules.pop(key, None)                   # (the default)
        else:
            rules[key] = rule
        write_settings(self.s)
        if self.hunter is not None:
            self.hunter.mob_rules = dict(rules)
        print(f"[app] {name}: {choice.lower()}")

    # ---------------------------------------------------------------- Get to 21
    def build_get21_tab(self, nb):
        """Get to 21 (bot/get21.py): takes a new character from Maple Island to level 21, one
        stage at a time. Its keys, potions, skill and what to hit come from the profile named
        get21.PROFILE_NAME (else the active one) - edit them in Settings / Monsters with that
        profile picked; they're re-read mid-run."""
        f = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(f, text="Get to 21")
        self.g21_tab = f
        try:
            import get21
            self.g21 = get21
        except Exception as e:
            self.g21 = None
            ttk.Label(f, text=f"Get to 21 couldn't load: {e}", style="Muted.TLabel").pack(anchor="w")
            return
        top = ttk.Frame(f, style="Panel.TFrame")
        top.pack(fill="x")
        self.btn_g21 = ttk.Button(top, text="Start Get to 21", style="Go.TButton", command=self.toggle_get21)
        self.btn_g21.pack(side="left")
        Tip(self.btn_g21, "Works out where the character is and carries on from that stage. "
                          f"{self.s['hotkeys']['start_stop'].upper()} stops it too.")
        self.lbl_g21 = ttk.Label(top, text="", style="Muted.TLabel")
        self.lbl_g21.pack(side="left", padx=8)
        self.lbl_g21_prof = ttk.Label(f, text="", style="Muted.TLabel", wraplength=560, justify="left")
        self.lbl_g21_prof.pack(anchor="w", fill="x", pady=(4, 2))
        self.g21_list = tk.Listbox(f, bg="#111317", fg="#cfd3d8", relief="flat", font=("Segoe UI", 8),
                                   height=8, selectbackground="#3a3f4b", exportselection=False,
                                   activestyle="none")
        self.g21_list.pack(fill="both", expand=True)
        # (rebuilt on a profile switch - allowed mid-run, to edit this profile's settings:
        # the run carries on and picks the edits up)
        self.g21_thread = getattr(self, "g21_thread", None)
        if self.get21_busy():
            self.btn_g21.configure(text="Stop Get to 21")
        self.refresh_get21()

    def get21_busy(self):
        t = getattr(self, "g21_thread", None)
        return bool(t and t.is_alive())

    def refresh_get21(self):
        """Stage list (the reached one marked) and which profile's settings it uses."""
        g = getattr(self, "g21", None)
        if g is None:
            return
        at = g.load_progress()
        self.g21_list.delete(0, "end")
        for i, st in enumerate(g.STAGES, 1):
            mark = "▶ " if at == i else ("✓ " if at and i < at else "   ")
            self.g21_list.insert("end", f"{mark}{i:2d}. {st['name']}")
            if at == i:
                self.g21_list.itemconfig(i - 1, fg=YELLOW)
        if at:
            self.g21_list.see(at - 1)
        g._profile_cache["mtime"] = None                 # (re-read: may have just been saved)
        s = g.profile_settings()
        name = s.get("_name")
        pots = ", ".join(f"{w} {s.get(k) or '-'} below {float(s.get(a, 0)):.0%}"
                         for w, k, a in (("HP", "potion_key", "hp_potion_at"),
                                         ("MP", "mp_potion_key", "mp_potion_at")) if s.get(k))
        cls = s.get("profile") or "swordsman"
        skill = ((s.get("profiles") or {}).get(cls) or {}).get("skill") or "none"
        hint = ("" if name == ACTIVE_PROFILE else
                f"  To change them, pick '{name}' in the PROFILE bar, edit Settings / Monsters, "
                f"then switch back.")
        self.lbl_g21_prof.configure(
            text=f"Settings from profile '{name}': {pots or 'no potions'}; skill key {skill}; "
                 f"what to hit per monster from its Monsters tab (used from the Mushroom Garden "
                 f"stage on - earlier stages rest instead of potting).{hint}")
        who = g.current_character()
        self.lbl_g21.configure(text="running" if self.get21_busy() else
                               (f"{who or '?'}: " if who else "") +
                               (f"at stage {at} of {len(g.STAGES)}" if at else "not started yet"))

    def toggle_get21(self):
        if self.get21_busy():
            self.g21_stop.set()
            print("[get21] stopping - releasing keys")
            return
        if self.state != "idle":
            print("[get21] stop the hunt first (one thing drives at a time)")
            return
        if getattr(self, "travel_thread", None) and self.travel_thread.is_alive():
            print("[get21] a trip from the Travel tab is running - stop it first")
            return
        if getattr(self, "learn_thread", None) and self.learn_thread.is_alive():
            print("[get21] 'Learn while I play' is on - stop it first")
            return
        self.g21_stop = threading.Event()
        path = self.pipe.new_file()
        print(f"[get21] starting - log file {path.name}")
        self.btn_g21.configure(text="Stop Get to 21")
        self.lbl_g21.configure(text="running")
        self.g21_thread = threading.Thread(target=self.run_get21, daemon=True)
        self.g21_thread.start()

    def run_get21(self):
        try:
            from capture import focus, Vision
            try:
                focus(Vision().hwnd)                 # keys only reach the game when it's in front
                time.sleep(0.5)
            except Exception:
                pass
            ok = self.g21.run(log=print, stop_event=self.g21_stop)
            print(f"[get21] {'finished every stage written so far' if ok else 'stopped'}")
        except BaseException as ex:
            print(f"[get21] stopped: {type(ex).__name__}: {ex}")
            if type(ex).__name__ not in ("NotFocused", "Stopped", "KeyboardInterrupt"):
                import traceback
                traceback.print_exc()
        finally:
            def done():
                self.btn_g21.configure(text="Start Get to 21")
                self.refresh_get21()
            self.root.after(0, done)

    def build_learn_tab(self, nb):
        """Check frames the detector got wrong and fix its boxes (learn_ui.py)."""
        try:
            from learn_ui import LearnPanel
            self.learn = LearnPanel(nb, model_name=lambda: self.s.get("model", "auto"),
                                    colours={"BG": BG, "PANEL": PANEL, "FG": FG, "MUTED": MUTED})
            nb.add(self.learn.frame, text="Learn")
        except Exception as e:
            print(f"[app] the Learn page couldn't load: {e}")

    def build_map_tab(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(f, text="Map")
        cv_wrap = ttk.Frame(f, style="Panel.TFrame")
        cv_wrap.pack(side="left", fill="both", expand=True)
        self.map_cv = tk.Canvas(cv_wrap, bg="#000", highlightthickness=0, width=440, height=190)
        xs = ttk.Scrollbar(cv_wrap, orient="horizontal", command=self.map_cv.xview)
        ys = ttk.Scrollbar(cv_wrap, orient="vertical", command=self.map_cv.yview)
        self.map_cv.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.map_cv.pack(side="left", fill="both", expand=True)
        self.map_cv.bind("<Button-1>", self.map_click)
        self.map_cv.bind("<Shift-Button-1>", lambda e: self.map_click(e, shift=True))
        side = ttk.Frame(f, style="Panel.TFrame", padding=(4, 0))
        side.pack(side="left", fill="y")
        self.map_info = ttk.Label(side, text="Click a platform or rope.\nShift-click a 2nd platform "
                                  "for moves between them.", style="Muted.TLabel", wraplength=190,
                                  justify="left")
        self.map_info.pack(anchor="w")
        self.map_btns = ttk.Frame(side, style="Panel.TFrame")
        self.map_btns.pack(anchor="w", fill="x", pady=6)
        legend = ("lilac = floor from the game data   green = stood on   grey = minimap guess\n"
                  "cyan ring = portal (label = where it goes)   red dot = monster spawn\n"
                  "cyan = seen on screen   red = not real / rope ends in mid-air\n"
                  "blue = rest spot   orange = avoid   yellow = rope/ladder\n"
                  "white = move that worked   pink = target   red ring = you")
        ttk.Label(side, text=legend, style="Muted.TLabel", font=("Segoe UI", 6), justify="left").pack(
            anchor="w", side="bottom")

    # ---------------------------------------------------------------- rotation tab
    ROT_STYLES = {"Rotate fast": "fast", "Clear each floor": "clear",
                  "Stay on chosen floors": "stay", "Off": "off"}
    ROT_TIPS = {
        "fast": "Lap over the spawn floors and move on as soon as a floor looks empty. On the way "
                "it fights only monsters in the way. Best where monsters are weak.",
        "clear": "Lap over the spawn floors, fight every monster met (also on floors passed "
                 "through) and walk each floor before moving on. Fewer hits from monsters left behind.",
        "stay": "Fight only on the floors clicked on the map, walked in that order (until each "
                "end is in view). None clicked: the floor it starts on. Knocked off, it fights "
                "its way back.",
        "off": "No laps: go wherever monsters are seen.",
    }

    def build_rotation_tab(self, nb):
        f = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(f, text="Rotation")
        side = ttk.Frame(f, style="Panel.TFrame", width=200)
        side.pack(side="right", fill="y", padx=(8, 0))
        side.pack_propagate(False)
        self.rot_cv = tk.Canvas(f, bg="#0d0f14", highlightthickness=1, highlightbackground=LINE,
                                width=460, height=230, cursor="hand2")
        self.rot_cv.pack(side="left", fill="both", expand=True)
        self.rot_cv.bind("<Button-1>", self.rot_click)
        self.rot_cv.bind("<Motion>", self.rot_hover)
        self.rot_cv.bind("<Leave>", lambda e: self.rot_hover(None))
        self.rot_cv.bind("<Configure>", lambda e: self.draw_rotation())

        ttk.Label(side, text="MAP", style="Head.TLabel").pack(anchor="w")
        self.v_rot_map = tk.StringVar(value=self.ROT_FOLLOW)
        self.rot_map_cb = ttk.Combobox(side, textvariable=self.v_rot_map, state="readonly", width=24,
                                       values=[self.ROT_FOLLOW], postcommand=self.rot_fill_maps)
        self.rot_map_cb.pack(anchor="w", fill="x", pady=(2, 6))
        self.rot_map_cb.bind("<<ComboboxSelected>>", lambda e: self.rot_pick_map())
        self._rot_maps = {}
        ttk.Label(side, text="ROTATION", style="Head.TLabel").pack(anchor="w")
        now_rot = "off" if not self.s.get("rotation", True) else (self.s.get("rotation_style") or "fast")
        self._rot_styles = self.ROT_STYLES
        self.v_rotation = tk.StringVar(value=next(k for k, v in self.ROT_STYLES.items() if v == now_rot))
        cb = ttk.Combobox(side, textvariable=self.v_rotation, state="readonly",
                          values=list(self.ROT_STYLES), width=24)
        cb.pack(anchor="w", fill="x", pady=(2, 4))
        cb.bind("<<ComboboxSelected>>", lambda e: self.set_rotation(self.ROT_STYLES[self.v_rotation.get()]))
        self.rot_desc = ttk.Label(side, text="", style="Muted.TLabel", wraplength=192, justify="left")
        self.rot_desc.pack(anchor="w", fill="x")
        ttk.Label(side, text="CHOSEN FLOORS", style="Head.TLabel").pack(anchor="w", pady=(10, 2))
        self.rot_list = ttk.Label(side, text="", style="Panel.TLabel", wraplength=192, justify="left")
        self.rot_list.pack(anchor="w", fill="x")
        ttk.Button(side, text="Clear (use start floor)", command=self.rot_clear).pack(anchor="w", pady=(6, 0))
        self.rot_saved = ttk.Label(side, text="Changes save by themselves.", style="Muted.TLabel")
        self.rot_saved.pack(anchor="w", side="bottom")
        self.rot_map = None            # floorpick data for the map shown
        self.rot_hover_id = None
        self._rot_loading = None
        self.rot_update_desc()

    def rot_update_desc(self):
        style = self.ROT_STYLES[self.v_rotation.get()]
        self.rot_desc.configure(text=self.ROT_TIPS[style])
        d = self.rot_map
        picked = (self.s.get("stay_floors") or {}).get(d["key"], []) if d else []
        if d is None:
            txt = "Waiting for a map with game data - start the bot once on the map."
        elif not picked:
            txt = f"{d['name']}: none - the bot stays on the floor it starts on."
        else:
            txt = f"{d['name']}:\n" + "\n".join(
                f"{n + 1}. {self._rot_span(d, i)}" for n, i in enumerate(picked))
            if style != "stay":
                txt += "\n(used only with Stay on chosen floors)"
        self.rot_list.configure(text=txt)

    def _rot_span(self, d, fid):
        g = sorted(i for i in d["groups"].get(fid, [fid]) if i in d["floors"])
        return "platform " + " + ".join(str(i) for i in g) if g else "?"

    ROT_FOLLOW = "The map the bot is on"

    def rot_fill_maps(self):
        import floorpick
        self._rot_maps = {name if name not in self._rot_maps else f"{name} ({key})": (key, mid)
                          for key, mid, name in floorpick.known_maps()}
        self.rot_map_cb.configure(values=[self.ROT_FOLLOW] + list(self._rot_maps))

    def rot_pick_map(self):
        choice = self.v_rot_map.get()
        if choice == self.ROT_FOLLOW:
            self.rot_map = None if self.rot_map is None else self.rot_map
            live = (getattr(self, "map_state", None) or {}).get("live") or {}
            if self.rot_map is not None and self.rot_map["key"] != live.get("key"):
                self.rot_map = None
            self.refresh_rotation()
            return
        key, mid = self._rot_maps.get(choice, (None, None))
        if key:
            self._rot_load(key, mid)

    def _rot_load(self, key, wz):
        if self._rot_loading == key:
            return
        self._rot_loading = key

        def work():
            import floorpick
            try:
                d = floorpick.load(key, wz)
            except Exception as e:
                print(f"[rotation] couldn't load the map: {e}")
                d = None
            self.root.after(0, lambda: self._rot_loaded(key, d))
        threading.Thread(target=work, daemon=True).start()

    def save_rotation_settings(self):
        write_settings(self.s)
        self.rot_saved.configure(text=f"Saved {datetime.now():%H:%M:%S}"
                                      + (" - the running bot uses it now" if self.hunter is not None else ""))
        if self.hunter is not None:
            _apply_rotation(self.hunter, self.s)
        self.rot_update_desc()
        self.draw_rotation()

    def set_rotation(self, style):
        self.s["rotation"] = style != "off"
        if style != "off":
            self.s["rotation_style"] = style
        name = next(k for k, v in self.ROT_STYLES.items() if v == style)
        if self.v_rotation.get() != name:
            self.v_rotation.set(name)
        print(f"[app] rotation: {name.lower()}")
        self.save_rotation_settings()

    def rot_clear(self):
        if self.rot_map:
            (self.s.setdefault("stay_floors", {})).pop(self.rot_map["key"], None)
            self.save_rotation_settings()

    def refresh_rotation(self):
        """Called with the map poll: (re)load the picker when the bot's map changes."""
        live = (getattr(self, "map_state", None) or {}).get("live") or {}
        key, wz = live.get("key"), live.get("wz_id")
        if key and wz:
            try:
                import floorpick
                floorpick.remember(key, wz)
            except OSError:
                pass
        cur = self.rot_map
        follow = getattr(self, "v_rot_map", None) is None or self.v_rot_map.get() == self.ROT_FOLLOW
        if follow and key and wz and (cur is None or cur["key"] != key):
            self._rot_load(key, wz)
        else:
            self.draw_rotation(player_only=True)

    def _rot_loaded(self, key, d):
        self._rot_loading = None
        if d is not None:
            self.rot_map = d
        self.rot_update_desc()
        self.draw_rotation()

    def _rot_xf(self):
        d = self.rot_map
        w, h = max(50, self.rot_cv.winfo_width()), max(50, self.rot_cv.winfo_height())
        x0, y0, x1, y1 = d["bounds"]
        pad = 16
        k = min((w - 2 * pad) / max(1, x1 - x0), (h - 2 * pad - 30) / max(1, y1 - y0))
        ox = (w - (x1 - x0) * k) / 2 - x0 * k
        oy = (h - 14 - (y1 - y0) * k) / 2 - y0 * k + 8
        return lambda x, y: (x * k + ox, y * k + oy), k

    def _rot_surface(self, f, x):
        pr = f["prof"]
        for (ax, ay), (bx, by) in zip(pr, pr[1:]):
            if ax <= x <= bx:
                return ay + (by - ay) * (x - ax) / max(1e-6, bx - ax)
        return None

    def _rot_hit(self, ev):
        d = self.rot_map
        if d is None or ev is None:
            return None
        xf, k = self._rot_xf()
        best = None
        for fid, f in d["floors"].items():
            if f["x1"] - f["x0"] < 20:
                continue
            for (ax, ay), (bx, by) in zip(f["prof"], f["prof"][1:]):
                (sx0, sy0), (sx1, sy1) = xf(ax, ay), xf(bx, by)
                if sx0 - 3 <= ev.x <= sx1 + 3:
                    t = 0 if sx1 == sx0 else min(1, max(0, (ev.x - sx0) / (sx1 - sx0)))
                    dy = ev.y - (sy0 + (sy1 - sy0) * t)
                    if -12 <= dy <= 10 and (best is None or abs(dy) < best[0]):
                        best = (abs(dy), fid)
        return best[1] if best else None

    def rot_hover(self, ev):
        fid = self._rot_hit(ev)
        g = self.rot_map["groups"].get(fid) if (fid and self.rot_map) else None
        if g != self.rot_hover_id:
            self.rot_hover_id = g
            self.draw_rotation()

    def rot_click(self, ev):
        fid = self._rot_hit(ev)
        d = self.rot_map
        if d is None or fid is None:
            return
        g = d["groups"].get(fid, frozenset([fid]))
        picked = list((self.s.get("stay_floors") or {}).get(d["key"], []))
        hit = [i for i in picked if i in g]
        if hit:
            picked = [i for i in picked if i not in g]
        else:
            if not any(d["floors"][i]["spawns"] for i in g if i in d["floors"]):
                print("[rotation] note: no monsters spawn on that floor (only ones walking over)")
            picked.append(min(g, key=lambda i: d["floors"][i]["x0"]))
        fl = self.s.setdefault("stay_floors", {})
        if picked:
            fl[d["key"]] = picked
        else:
            fl.pop(d["key"], None)
        if picked and self.ROT_STYLES[self.v_rotation.get()] != "stay":
            self.set_rotation("stay")             # picking floors means: fight there
        else:
            self.save_rotation_settings()

    def draw_rotation(self, player_only=False):
        cv = getattr(self, "rot_cv", None)
        d = getattr(self, "rot_map", None)
        if cv is None:
            return
        if d is None:
            cv.delete("all")
            cv.create_text(cv.winfo_width() / 2, cv.winfo_height() / 2, fill=MUTED,
                           text="No map yet - start the bot on the map you want to set up.",
                           font=("Segoe UI", 9))
            return
        xf, k = self._rot_xf()
        if not player_only:
            cv.delete("all")
            w, h = cv.winfo_width(), cv.winfo_height()
            for i in range(0, h, 4):                           # soft night-sky gradient
                c = int(13 + 10 * i / max(1, h))
                cv.create_rectangle(0, i, w, i + 4, fill=f"#{c:02x}{c + 2:02x}{c + 7:02x}", outline="")
            cv.create_text(8, 6, anchor="nw", fill="#cfd3dc", font=("Segoe UI", 9, "bold"),
                           text=d["name"])
            if d.get("street"):
                cv.create_text(8, 21, anchor="nw", fill=MUTED, font=("Segoe UI", 7), text=d["street"])
            picked = (self.s.get("stay_floors") or {}).get(d["key"], [])
            order = {}
            for n, i in enumerate(picked):
                for j in d["groups"].get(i, [i]):
                    order[j] = n + 1
            excluded = set()            # pieces of a picked floor left out (no spawns at an end)
            # ropes and ladders behind the floors
            for r in d["ropes"]:
                (x, t), (_, b) = xf(r["x"], r["top"]), xf(r["x"], r["bottom"])
                if r.get("ladder"):
                    cv.create_line(x - 3, t, x - 3, b, fill="#a68a2c", width=1)
                    cv.create_line(x + 3, t, x + 3, b, fill="#a68a2c", width=1)
                    for yy in range(int(t) + 3, int(b), 5):
                        cv.create_line(x - 3, yy, x + 3, yy, fill="#a68a2c")
                else:
                    cv.create_line(x, t, x, b, fill="#c9a43a", width=2, dash=(3, 2))
            slab = max(5, min(12, 10 * k * 3))
            for fid, f in d["floors"].items():
                pts = [xf(x, y) for x, y in f["prof"]]
                g = d["groups"].get(fid, frozenset([fid]))
                chosen = fid in order
                hover = self.rot_hover_id is not None and fid in self.rot_hover_id
                busy = f["spawns"] > 0 or any(d["floors"].get(i, {}).get("spawns") for i in g)
                top = ORANGE if chosen else ("#d7dcff" if hover else ("#8b93a7" if busy else "#4a4f5c"))
                body = "#5a3d1e" if chosen else ("#3a3f55" if hover else ("#2a2e38" if busy else "#1f222a"))
                poly = pts + [(x, y + slab) for x, y in reversed(pts)]
                cv.create_polygon(*[c for p in poly for c in p], fill=body, outline="")
                cv.create_line(*[c for p in pts for c in p], fill=top, width=3 if (chosen or hover) else 2,
                               capstyle="round", joinstyle="round")
            for fid in d["floors"]:
                if fid in order and min(i for i in order if order[i] == order[fid]) == fid:
                    g = [d["floors"][i] for i in d["groups"].get(fid, [fid])]
                    a = min(g, key=lambda f: f["x0"])
                    x, y = xf(a["x0"], a["prof"][0][1])
                    cv.create_oval(x - 8, y - 20, x + 8, y - 4, fill=ORANGE, outline="")
                    cv.create_text(x, y - 12, text=str(order[fid]), fill="#1a1a1a",
                                   font=("Segoe UI", 8, "bold"))
            for s in d["spawns"]:
                x, y = xf(s["x"], s["y"])
                cv.create_oval(x - 2, y - 5, x + 2, y - 1, fill=RED, outline="")
            for p in d["portals"]:
                x, y = xf(p["x"], p["y"])
                cv.create_oval(x - 5, y - 12, x + 5, y - 2, outline="#5ce0ff", width=2)
            items = [(ORANGE, "chosen"), ("#8b93a7", "floor"), ("#4a4f5c", "no spawns"),
                     ("#c9a43a", "rope"), (RED, "spawn"), ("#5ce0ff", "portal"), (PINK, "you")]
            x = 8
            for col, txt in items:
                cv.create_rectangle(x, h - 12, x + 9, h - 6, fill=col, outline="")
                t = cv.create_text(x + 12, h - 9, text=txt, anchor="w", fill=MUTED, font=("Segoe UI", 7))
                x = cv.bbox(t)[2] + 10
        cv.delete("player")
        live = (getattr(self, "map_state", None) or {}).get("live") or {}
        tf = d.get("tf")
        if tf is not None and live.get("key") == d["key"] and live.get("pos") and \
                time.time() - live.get("time", 0) < 30:
            mx, my = live["pos"]
            wx = tf.world_x(mx)
            wy = (my + (live.get("dot_offset") or 0) - tf.oy) * tf.k - tf.cy
            x, y = xf(wx, wy)
            cv.create_oval(x - 6, y - 14, x + 6, y - 2, outline=PINK, width=2, tags="player")
            cv.create_oval(x - 2, y - 10, x + 2, y - 6, fill=PINK, outline="", tags="player")

    def build_settings_tab(self, nb):
        """Two columns, Keys and Bot: short labels, the details in a hover tip (the i after
        each row), every field the same width so they all end in one line."""
        f = ttk.Frame(nb, style="Panel.TFrame", padding=5)
        nb.add(f, text="Settings")
        keys = ttk.Frame(f, style="Panel.TFrame")
        keys.grid(row=0, column=0, sticky="nw")
        bot = ttk.Frame(f, style="Panel.TFrame")
        bot.grid(row=0, column=1, sticky="nw", padx=(18, 0))
        FIELD = 118                                  # px: every field's width

        def head(parent, text, row):
            ttk.Label(parent, text=text.upper(), style="Head.TLabel").grid(
                row=row, column=0, columnspan=4, sticky="w", pady=(4 if row else 0, 2))

        def info(parent, row, tip):
            if tip:
                i = ttk.Label(parent, text="\u24d8", style="Muted.TLabel", cursor="question_arrow")
                i.grid(row=row, column=3, sticky="w", padx=(3, 0))
                Tip(i, tip)

        def row_of(parent, row, label, widget, tip, key_path=None):
            ttk.Label(parent, text=label, style="Panel.TLabel").grid(row=row, column=0, sticky="w", pady=1)
            widget.grid(row=row, column=1, sticky="ew", padx=(6, 2), pady=1)
            if key_path:
                b = ttk.Button(parent, text="\u2328", style="Small.TButton", width=2,
                               command=lambda: self.capture_key(key_path))
                b.grid(row=row, column=2, sticky="w")
                Tip(b, "Press the key to use")
            info(parent, row, tip)

        def check(parent, row, text, var, tip, command=None):
            ttk.Checkbutton(parent, text=text, variable=var, command=command).grid(
                row=row, column=0, columnspan=2, sticky="w", pady=1)
            info(parent, row, tip)

        for fr in (keys, bot):
            fr.columnconfigure(1, minsize=FIELD)

        # ---- keys
        head(keys, "Keys", 0)
        self.key_vars = {}
        rows = [("keys.attack", "Attack", "The game's attack key."),
                ("keys.pickup", "Pick up", "The game's loot key."),
                ("keys.jump", "Jump", "The game's jump key."),
                ("potion_key", "HP potion", "The quick-slot key of your HP potions. Blank: rest "
                 "when HP runs low instead of drinking."),
                ("mp_potion_key", "MP potion", "The quick-slot key of your MP potions: drunk when MP "
                 "drops below the MP potion level set below. Blank: none."),
                ("hotkeys.start_stop", "Start / stop", "Hotkey for the bot (works while MapleStory "
                 "is the active window). Pick a key the game doesn't use."),
                ("hotkeys.finish", "Finish & park", "Hotkey: finish the current fight, then park "
                 "somewhere safe and stop.")]
        r = 1
        for path, name, tip in rows:
            v = tk.StringVar(value=self.get_setting(path))
            self.key_vars[path] = v
            row_of(keys, r, name, ttk.Entry(keys, textvariable=v), tip, key_path=path)
            r += 1

        head(keys, "Class", r)
        r += 1
        self.v_profile = tk.StringVar(value=self.s.get("profile") or "swordsman")
        cb = ttk.Combobox(keys, textvariable=self.v_profile, state="readonly", values=list(PROFILES))
        cb.bind("<<ComboboxSelected>>", lambda e: self.switch_profile())
        row_of(keys, r, "Class", cb, "Your character's class: sets the weapon reach used with "
               "attack range auto. Each class keeps its own skill and chair keys in this profile.")
        self._shown_profile = self.v_profile.get()
        self.prof_vars = {"skill": tk.StringVar(), "chair": tk.StringVar(), "aoe": tk.StringVar()}
        self.v_aoe_count = tk.StringVar()
        row_of(keys, r + 1, "Skill", ttk.Entry(keys, textvariable=self.prof_vars["skill"]),
               "Attack skill key. Blank: normal attacks only.", key_path="profile.skill")
        row_of(keys, r + 2, "Chair", ttk.Entry(keys, textvariable=self.prof_vars["chair"]),
               "Chair key, to sit while resting. Blank: no chair.", key_path="profile.chair")
        row_of(keys, r + 3, "AoE skill", ttk.Entry(keys, textvariable=self.prof_vars["aoe"]),
               "Skill that hits a group (e.g. Slash Blast). Used when enough monsters are bunched "
               "up next to each other by you, on one side. Blank: none.", key_path="profile.aoe")
        row_of(keys, r + 4, "AoE at (mobs)", ttk.Entry(keys, textvariable=self.v_aoe_count),
               "How many monsters, touching each other and close to you, before the AoE skill "
               "is used. 2 or more.")
        self.v_skill_only = tk.BooleanVar()
        check(keys, r + 5, "Skill only", self.v_skill_only,
              "Attack with the skill only (no normal attacks); rest when MP runs out.")
        self.load_profile_fields()

        # ---- bot
        head(bot, "Bot", 0)
        self.v_minutes = tk.StringVar(value=str(self.s["minutes"]))
        row_of(bot, 1, "Run for (min)", ttk.Entry(bot, textvariable=self.v_minutes),
               "Stop after this many minutes. 0: run until stopped.")
        self.v_until = tk.StringVar(value=str(self.s["until_level"]))
        row_of(bot, 2, "Stop at level", ttk.Entry(bot, textvariable=self.v_until),
               "Stop on reaching this level. 0: no goal.")
        rng = self.s.get("attack_range")
        self.v_range = tk.StringVar(value="auto" if str(rng).strip().lower() in ("auto", "", "none")
                                    else f"{float(rng):g}")
        import weapon_reach
        self.v_weapon = tk.StringVar(value=self.s.get("weapon") or "auto")
        rng_row = ttk.Frame(bot, style="Panel.TFrame")
        rng_row.columnconfigure(1, weight=1)
        ttk.Entry(rng_row, textvariable=self.v_range, width=5).grid(row=0, column=0, sticky="w")
        ttk.Combobox(rng_row, textvariable=self.v_weapon, width=8, state="readonly",
                     values=["auto"] + sorted(weapon_reach.kinds())).grid(row=0, column=1, sticky="ew", padx=(3, 0))
        row_of(bot, 3, "Attack range", rng_row,
               "auto: the weapon's real reach from the game data, for the weapon kind picked next "
               "to it (Viking Sword = swordOL; auto = the shortest sword). Or a number: screen px "
               "between you and a monster before swinging.")
        from hunt import newest_models
        self.v_model = tk.StringVar(value=self.s["model"])
        row_of(bot, 4, "Model", ttk.Combobox(bot, textvariable=self.v_model, state="readonly",
                                             values=["auto"] + newest_models(RUNS)),
               "The detector the bot sees with. auto: the newest trained one.")
        head(bot, "Channel", 5)
        cc = self.s.get("change_channel") or {}
        self.v_cc_every = tk.StringVar(value=f"{float(cc.get('every_minutes') or 0):g}")
        row_of(bot, 6, "Change every (min)", ttk.Entry(bot, textvariable=self.v_cc_every),
               "Move to another channel this often. 0: never.")
        self.v_cc_players = tk.BooleanVar(value=bool(cc.get("when_players")))
        check(bot, 7, "Change if players are here", self.v_cc_players,
              "Move to another channel when other players are on the map.")
        head(bot, "Other", 8)
        self.v_top = tk.BooleanVar(value=self.s["on_top"])
        check(bot, 10, "Keep window on top", self.v_top, "Keep this window above the game.",
              command=self.apply_top)
        head(bot, "Potions", 11)
        def slider(row, label, key, default, tip):
            var = tk.IntVar(value=int(round(100 * float(self.s.get(key, default)))))
            box = ttk.Frame(bot, style="Panel.TFrame")
            box.columnconfigure(0, weight=1)
            shown = ttk.Label(box, text=f"{var.get()}%", style="Panel.TLabel", width=4)
            ttk.Scale(box, from_=5, to=95, variable=var, orient="horizontal",
                      command=lambda _v: (var.set(int(float(_v))), shown.configure(text=f"{var.get()}%"))
                      ).grid(row=0, column=0, sticky="ew")
            shown.grid(row=0, column=1, sticky="e")
            row_of(bot, row, label, box, tip)
            return var
        self.v_hp_at = slider(12, "HP potion at", "hp_potion_at", 0.5,
                              "Drink an HP potion when HP drops below this.")
        self.v_mp_at = slider(13, "MP potion at", "mp_potion_at", 0.35,
                              "Drink an MP potion when MP drops below this.")
        head(bot, "Buffs & pet food", 14)
        self.timer_vars = []
        for i, t in enumerate(timers_of(self.s)):
            kv = tk.StringVar(value=t["key"])
            ev = tk.StringVar(value=f"{t['every']:g}")
            self.timer_vars.append((t["name"], kv, ev))
            box = ttk.Frame(bot, style="Panel.TFrame")
            ttk.Entry(box, textvariable=kv, width=7).pack(side="left")
            b = ttk.Button(box, text="\u2328", style="Small.TButton", width=2,
                           command=lambda i=i: self.capture_key(f"timer.{i}"))
            b.pack(side="left", padx=(2, 4))
            Tip(b, "Press the key to use")
            ttk.Entry(box, textvariable=ev, width=4).pack(side="left")
            ttk.Label(box, text="s", style="Panel.TLabel").pack(side="left", padx=(2, 0))
            pet = t["name"] == "Pet food"
            row_of(bot, 15 + i, t["name"], box,
                   "Key of the pet food in your quick slots, and how often to feed the pet "
                   "(seconds). Blank or 0: never." if pet else
                   "A buff skill's key, and how often to cast it (seconds) - a little under the "
                   "buff's duration. Blank or 0: never. One more buff? Use the next row.")
        save = ttk.Frame(bot, style="Panel.TFrame")
        save.grid(row=19, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Button(save, text="Save", style="Go.TButton", command=self.save_settings).pack(side="left")
        i = ttk.Label(save, text="\u24d8", style="Muted.TLabel", cursor="question_arrow")
        i.pack(side="left", padx=(6, 0))
        Tip(i, "Changes apply right away, even while the bot is running.")
        self.apply_top()

    def load_profile_fields(self):
        p = profile_opts(self.s, self.v_profile.get())
        self.prof_vars["skill"].set(p.get("skill", ""))
        self.prof_vars["chair"].set(p.get("chair", ""))
        self.prof_vars["aoe"].set(p.get("aoe", ""))
        self.v_aoe_count.set(str(p.get("aoe_count") or 4))
        self.v_skill_only.set(bool(p.get("skill_only")))
        self._shown_profile = self.v_profile.get()

    def keep_profile_fields(self):
        """Remember what is typed for the profile on show (written to disk by Save)."""
        self.s.setdefault("profiles", {})[self._shown_profile] = {
            "skill": self.prof_vars["skill"].get().strip().lower(),
            "chair": self.prof_vars["chair"].get().strip().lower(),
            "aoe": self.prof_vars["aoe"].get().strip().lower(),
            "aoe_count": self.v_aoe_count.get().strip(),
            "skill_only": bool(self.v_skill_only.get())}

    def switch_profile(self):
        self.keep_profile_fields()
        self.load_profile_fields()

    def get_setting(self, path):
        cur = self.s
        for p in path.split("."):
            cur = cur.get(p, "") if isinstance(cur, dict) else ""
        return cur or ""

    def set_setting(self, path, value):
        parts = path.split(".")
        cur = self.s
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def capture_key(self, path):
        win = tk.Toplevel(self.root)
        win.configure(bg=PANEL)
        win.title("Press a key")
        win.geometry(f"+{self.root.winfo_rootx() + 200}+{self.root.winfo_rooty() + 200}")
        tk.Label(win, text="Press the key to use (Esc to cancel)", bg=PANEL, fg=FG,
                 font=("Segoe UI", 11), padx=30, pady=24).pack()
        win.grab_set()
        win.focus_force()

        def on_key(e):
            if e.keysym == "Escape":
                win.destroy()
                return
            k = tk_key(e)
            if k:
                if path.startswith("timer."):
                    self.timer_vars[int(path[6:])][1].set(k)
                else:
                    (self.prof_vars[path[8:]] if path.startswith("profile.") else self.key_vars[path]).set(k)
                win.destroy()
        win.bind("<Key>", on_key)

    def save_settings(self):
        new = {}
        for path, v in self.key_vars.items():
            val = v.get().strip().lower()
            if path.startswith("keys.") and not valid_key(val):
                messagebox.showerror("Settings", f"'{val}' isn't a key name the bot can press ({path}).")
                return
            if path in ("potion_key", "mp_potion_key") and val and not valid_key(val):
                messagebox.showerror("Settings", f"'{val}' isn't a key name the bot can press.")
                return
            new[path] = val
        try:
            minutes, until = float(self.v_minutes.get() or 0), int(self.v_until.get() or 0)
            cc_every = float(self.v_cc_every.get() or 0)
            timers = [{"name": n, "key": kv.get().strip().lower(), "every": max(0.0, float(ev.get() or 0))}
                      for n, kv, ev in self.timer_vars]
            rng = self.v_range.get().strip().lower()
            attack_range = "auto" if rng in ("auto", "") else max(10.0, float(rng))
        except ValueError:
            messagebox.showerror("Settings", "Minutes, level, channel-change minutes and buff / pet seconds must be numbers; attack range a number or auto.")
            return
        self.s["change_channel"] = {"when_players": bool(self.v_cc_players.get()), "every_minutes": cc_every}
        self.keep_profile_fields()
        prof = self.s["profiles"][self._shown_profile]
        try:
            prof["aoe_count"] = max(2, int(prof.get("aoe_count") or 4))
        except ValueError:
            messagebox.showerror("Settings", "AoE at must be a whole number of monsters (2 or more).")
            return
        for k in ("skill", "chair", "aoe"):
            if prof[k] and not valid_key(prof[k]):
                messagebox.showerror("Settings", f"'{prof[k]}' isn't a key name the bot can press ({k} key).")
                return
        for t in timers:
            if t["key"] and not valid_key(t["key"]):
                messagebox.showerror("Settings", f"'{t['key']}' isn't a key name the bot can press ({t['name']}).")
                return
        hk = [new["hotkeys.start_stop"], new["hotkeys.finish"]]
        game = {new["keys.attack"], new["keys.pickup"], new["keys.jump"], new["potion_key"], new["mp_potion_key"], *(t["key"] for t in timers if t["key"]), prof["skill"], prof["chair"], prof["aoe"]}
        if any(h in game for h in hk):
            messagebox.showerror("Settings", "A hotkey can't also be a key the bot presses in the game.")
            return
        for path, val in new.items():
            self.set_setting(path, val)
        self.s.update(minutes=minutes, until_level=until, model=self.v_model.get(), on_top=self.v_top.get(),
                      profile=self.v_profile.get(), attack_range=attack_range, weapon=self.v_weapon.get(),
                      rotation=self._rot_styles[self.v_rotation.get()] != "off",
                      rotation_style=(self._rot_styles[self.v_rotation.get()]
                                      if self._rot_styles[self.v_rotation.get()] != "off"
                                      else self.s.get("rotation_style") or "fast"),
                      timers=timers, buff_key="", buff_every=0,
                      hp_potion_at=self.v_hp_at.get() / 100, mp_potion_at=self.v_mp_at.get() / 100)
        write_settings(self.s)
        self.register_hotkeys()
        h = self.hunter
        if h is not None:                      # apply to the running bot too
            h.c.keys.update(game_keys(self.s))
            h.c.skill_off = False                # (re-check the new skill key)
            p = profile_opts(self.s)
            h.skill_only = bool(p.get("skill_only") and p.get("skill"))
            h.potion_key = self.s["potion_key"] or None
            apply_cc(h, self.s)
            apply_range(h, self.s)
        print(f"[app] settings saved (profile {ACTIVE_PROFILE})")
        return True

    # ---------------------------------------------------------------- named profiles
    def _profile_busy(self):
        if self.state != "idle" or getattr(self, "learn_stop", None) is not None and \
                not self.learn_stop.is_set():
            messagebox.showinfo("Profiles", "Stop the bot first - profiles can't change while it runs.")
            return True
        return False

    def _ask_name(self, title, prompt, initial=""):
        from tkinter import simpledialog
        name = simpledialog.askstring(title, prompt, initialvalue=initial, parent=self.root)
        if name is None:
            return None
        name = " ".join(name.split())
        if not name:
            messagebox.showerror(title, "The name can't be empty.")
            return None
        if len(name) > 40:
            messagebox.showerror(title, "Keep the name to 40 characters or fewer.")
            return None
        return name

    def pick_profile(self, name):
        if name == ACTIVE_PROFILE:
            return
        if self._profile_busy() or not self.save_settings():
            self.v_named.set(ACTIVE_PROFILE)          # (unsaved/invalid fields: stay put)
            return
        self.s = use_profile(name)
        self.rebuild_ui()
        print(f"[app] profile: {name}")

    def new_profile(self):
        if self._profile_busy():
            return
        name = self._ask_name("New profile", "Name for the new profile (any name).\n"
                                             "It starts as a copy of the current one.")
        if name is None:
            return
        if find_profile(name):
            messagebox.showerror("New profile", f"There's already a profile called {find_profile(name)!r}.")
            return
        if not self.save_settings():
            return
        PROFILE_STORE[name] = json.loads(json.dumps(_plain(self.s)))
        self.s = use_profile(name)
        self.rebuild_ui()
        print(f"[app] new profile {name!r} (a copy of the last one) - now in use")

    def rename_profile(self):
        global ACTIVE_PROFILE
        if self._profile_busy():
            return
        old = ACTIVE_PROFILE
        name = self._ask_name("Rename profile", f"New name for {old!r}:", old)
        if name is None or name == old:
            return
        clash = find_profile(name)
        if clash and clash != old:
            messagebox.showerror("Rename profile", f"There's already a profile called {clash!r}.")
            return
        PROFILE_STORE[name] = PROFILE_STORE.pop(old)
        ACTIVE_PROFILE = name
        write_settings(self.s)
        self.cb_named.configure(values=profile_names())
        self.v_named.set(name)
        print(f"[app] profile {old!r} renamed to {name!r}")

    def delete_profile(self):
        if self._profile_busy():
            return
        if len(PROFILE_STORE) < 2:
            messagebox.showinfo("Delete profile", "This is the only profile - make another one first.")
            return
        old = ACTIVE_PROFILE
        if not messagebox.askyesno("Delete profile", f"Delete the profile {old!r} and all its settings?\n"
                                                     "This can't be undone."):
            return
        PROFILE_STORE.pop(old)
        self.s = use_profile(profile_names()[0])
        self.rebuild_ui()
        print(f"[app] profile {old!r} deleted - now using {ACTIVE_PROFILE!r}")

    def rebuild_ui(self):
        """Every tab shows the settings it was built with: build them all again for the
        profile now in use (only while idle)."""
        tab = None
        try:
            tab = self.nb.index(self.nb.select())
        except Exception:
            pass
        for w in self.root.winfo_children():
            w.destroy()
        self.build()
        if tab is not None:
            try:
                self.nb.select(tab)
            except Exception:
                pass
        self.register_hotkeys()

    def apply_top(self):
        self.root.attributes("-topmost", bool(self.v_top.get()))

    def register_hotkeys(self):
        if self.hotkeys:
            self.hotkeys.close()
        hk = self.s["hotkeys"]
        self.hotkeys = Hotkeys(dict(hk), lambda name: self.root.after(0, self.on_hotkey, name), print)
        self.lbl_hot.configure(text=f"{hk['start_stop'].upper()}/{hk['finish'].upper()}")

    def on_hotkey(self, name):
        if name == "start_stop" and self.get21_busy():
            self.toggle_get21()                  # (stops Get to 21; never starts it)
        elif name == "start_stop":
            self.toggle()
        elif name == "finish":
            self.finish()

    def place_window(self):
        """Open beside the game window, never on top of it."""
        w, h = 600, 800                 # (640 until the potion sliders and buff rows: the Settings columns ran off the bottom)
        try:
            from capture import find_window, window_rect
            gl, gt, gr, gb = window_rect(find_window())
            u = ctypes.windll.user32
            vx, vy = u.GetSystemMetrics(76), u.GetSystemMetrics(77)
            vw, vh = u.GetSystemMetrics(78), u.GetSystemMetrics(79)
            pw, ph = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
            if gl >= pw or gr <= 0:                    # game on another monitor: use the primary
                x, y = 20, 20
                w, h = min(w, pw - 40), min(h, ph - 80)
            elif vx + vw - gr >= 500:                   # room to the right of the game
                x, y = gr + 8, max(vy, gt)
                w = min(w, vx + vw - gr - 16)
            elif gl - vx >= 500:
                w = min(w, gl - vx - 16)
                x, y = gl - w - 8, max(vy, gt)
            else:
                x, y = 20, 20
            self.root.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            self.root.geometry(f"{w}x{h}+20+20")

    def covers_game(self):
        try:
            from capture import find_window, window_rect
            gl, gt, gr, gb = window_rect(find_window())
        except Exception:
            return False
        x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
        w, h = self.root.winfo_width(), self.root.winfo_height()
        return x < gr and x + w > gl and y < gb and y + h > gt and self.root.state() != "iconic"

    # ---------------------------------------------------------------- running the bot
    # ---------------------------------------------------------------- learn while I play
    def toggle_learn(self):
        """You move the character; the bot only watches the minimap dot and learns every floor
        you stand or walk on (the minimap misses some, e.g. leafy branches in Ellinia). No keys
        are pressed. Then mark the ones you like as safe in the Map tab."""
        if getattr(self, "learn_thread", None) and self.learn_thread.is_alive():
            self.learn_stop.set()
            self.btn_learn.configure(text="Learn")
            return
        if self.state != "idle" or self.get21_busy():
            print("[learn] stop the bot first - learning only watches while you play")
            return
        self.learn_stop = threading.Event()
        self.btn_learn.configure(text="■ Learn")
        self.learn_thread = threading.Thread(target=self.run_learn, daemon=True)
        self.learn_thread.start()

    def run_learn(self):
        c = None
        try:
            from controller import Controller
            from explore import Explorer
            from nav import Navigator
            c = Controller(keys=self.s["keys"], stop_event=self.learn_stop)   # (presses nothing)
            n = Navigator(c)
            e = Explorer(c, n)
            known = sum(1 for d in e.world.plats.values() if d["confirmed"])
            print(f"[learn] watching you play on {n.layout.key}: stand still for a moment on each "
                  f"floor the bot should know ({known} known so far). Press the button again to stop.")
            last_draw = 0
            while not self.learn_stop.is_set():
                e.observe()
                if time.time() - last_draw > 3:
                    e.draw(every=0)
                    last_draw = time.time()
                time.sleep(0.08)
            e.world.save(force=True)
            now = sum(1 for d in e.world.plats.values() if d["confirmed"])
            print(f"[learn] stopped - {now - known} floor(s) learned, {now} known on this map")
        except BaseException as ex:
            print(f"[learn] stopped: {type(ex).__name__}: {ex}")
        finally:
            if c is not None:
                c.close()
            self.root.after(0, lambda: self.btn_learn.configure(text="Learn"))

    def toggle(self):
        if self.state in ("running", "loading"):
            self.stop()
        elif self.state == "idle":
            self.start()

    def start(self):
        if getattr(self, "travel_thread", None) and self.travel_thread.is_alive():
            print("[app] a trip from the Travel tab is running - stop it first (one thing drives at a time)")
            return
        if getattr(self, "learn_thread", None) and self.learn_thread.is_alive():
            print("[app] 'Learn while I play' is on - stop it first")
            return
        if self.get21_busy():
            print("[app] Get to 21 is running - stop it first")
            return
        try:
            minutes = float(self.v_minutes.get() or 0)
            until = int(self.v_until.get() or 0)
        except ValueError:
            minutes, until = self.s["minutes"], self.s["until_level"]
        self.stop_event.clear()
        self.state = "loading"
        path = self.pipe.new_file()
        print(f"[app] starting - log file {path.name}")
        self.worker = threading.Thread(target=self.run_bot, args=(minutes, until), daemon=True)
        self.worker.start()

    def run_bot(self, minutes, until):
        try:
            from hunt import Hunter, pick_weights
            model = None if self.s["model"] == "auto" else self.s["model"]
            weights = pick_weights(RUNS, model)
            print("monster detector:", f"trained model {weights.parent.parent.name}" if weights
                  else "template matching")
            apply_ignored(self.s)
            prof = profile_opts(self.s)
            print(f"profile: {self.s.get('profile')} (skill key: {prof.get('skill') or 'none'}"
                  + (", skill only - rests when out of MP" if prof.get("skill_only") else "") + ")")
            if until:
                print(f"goal: stop at level {until} (needs the current level to count: "
                      "it counts level-ups from here)")

            def build(c):
                h = Hunter(use_yolo=weights is not None, weights=weights, keys=game_keys(self.s),
                           stop_event=self.stop_event, potion_key=self.s["potion_key"] or None,
                           characters=self.s.get("characters"), controller=c)
                h.skill_only = bool(prof.get("skill_only") and prof.get("skill"))
                apply_cc(h, self.s)
                apply_range(h, self.s)
                h.model_name = weights.parent.parent.name if weights else "templates"
                h.until_level = until or None
                return h

            def started(h):
                self.hunter = h
                self.state = "running"
            hunt_with_travel(self.s, self.stop_event, minutes, build, on_hunter=started)
            self.last_result = "finished"
        except SystemExit as e:
            print(f"[app] couldn't start: {e}")
        except BaseException as e:            # NotFocused, Stopped, window not found...
            print(f"[app] stopped: {type(e).__name__}: {e}")
            if not isinstance(e, KeyboardInterrupt) and type(e).__name__ not in ("NotFocused", "Stopped"):
                import traceback
                traceback.print_exc()              # a real bug: where it happened
        finally:
            self.state = "idle"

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
        self.stop()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=5)
        if self.hotkeys:
            self.hotkeys.close()
        self.root.destroy()

    # ---------------------------------------------------------------- refresh
    def poll(self):
        try:
            self.drain_log()
            self.refresh_state()
        except Exception as e:                 # never let a drawing glitch kill the UI loop
            self.log_line(time.strftime("%H:%M:%S"), f"[app] display error: {e}")
        self.root.after(250, self.poll)

    VIEW_EVERY = 66        # ms between live-view frames (~15 fps)

    def toggle_record(self):
        """Save a 1-minute .mp4 of the game window to recordings/ (press again to stop early)."""
        if getattr(self, "rec_stop", None) is not None:
            self.rec_stop.set()
            return
        from record_clip import record
        self.rec_stop = threading.Event()
        self.btn_rec.configure(text="■ Rec")

        def say(line):
            self.q.put((time.strftime("%H:%M:%S"), f"[app] {line}"))

        def run():
            try:
                record(60, 30, stop=self.rec_stop, log=say)
            except Exception as e:
                say(f"recording failed: {e}")
            finally:
                self.rec_stop = None
                self.root.after(0, lambda: self.btn_rec.configure(text="Rec 1m"))

        threading.Thread(target=run, daemon=True).start()

    def poll_view(self):
        """The live view grabs its own frames (~8 ms each) instead of showing the last one the
        bot looked at: the bot only looks between moves, so during a climb or a jump its
        frame is seconds old and the picture froze. The boxes drawn are the bot's latest."""
        t = time.time()
        try:
            self.refresh_view()
        except Exception as e:
            self.log_line(time.strftime("%H:%M:%S"), f"[app] display error: {e}")
        spent = int((time.time() - t) * 1000)
        self.root.after(max(15, self.VIEW_EVERY - spent), self.poll_view)

    def log_line(self, stamp, line):
        if "[status]" in line and not self.show_status.get():
            return
        tag = None
        low = line.lower()
        if "kill #" in low or "level up" in low:
            tag = "kill"
        elif line.startswith("[loot]") or "looted" in low:
            tag = "loot"
        elif "rest" in low and "hp" in low:
            tag = "rest"
        elif any(w in low for w in ("died", "error", "stopping", "couldn't", "lost focus", "traceback")):
            tag = "warn"
        elif line.startswith("[app]"):
            tag = "app"
        at_end = self.log.yview()[1] > 0.98
        self.log.insert("end", f"{stamp}  {line}\n", tag)
        if int(self.log.index("end-1c").split(".")[0]) > 3000:
            self.log.delete("1.0", "500.0")
        if at_end:
            self.log.see("end")

    def drain_log(self):
        for _ in range(300):
            try:
                stamp, line = self.q.get_nowait()
            except queue.Empty:
                break
            self.log_line(stamp, line)

    def refresh_state(self):
        st = self.state
        h = self.hunter
        # the banner only comes or goes after 2 s the same way: it shifts the whole window
        # down when shown, so flickering on and off made the view jump
        now_cover = self.covers_game()
        if now_cover != getattr(self, "_cover_raw", None):
            self._cover_raw, self._cover_since = now_cover, time.time()
        cover = getattr(self, "_cover_shown", False)
        if time.time() - self._cover_since >= 2.0:
            cover = self._cover_shown = now_cover
        if cover:
            self.lbl_warn.configure(text="This window is covering the game - the bot reads the screen. "
                                         "Move it off the MapleStory window.")
            if not self.lbl_warn.winfo_ismapped():
                self.lbl_warn.pack(fill="x", after=self.root.winfo_children()[0])
        elif self.lbl_warn.winfo_ismapped():
            self.lbl_warn.pack_forget()
        label = {"idle": ("Stopped", MUTED), "loading": ("Starting…", YELLOW),
                 "running": ("Running", GREEN), "stopping": ("Stopping…", ORANGE)}[st]
        if st == "running" and h is not None and h.intent.startswith("paused"):
            label = ("Paused (game not active)", ORANGE)
        self.lbl_state.configure(text=label[0], foreground=label[1])
        self.btn_start.configure(text="Stop" if st in ("running", "loading") else "Start",
                                 style="Stop.TButton" if st in ("running", "loading") else "Go.TButton",
                                 state="disabled" if st == "stopping" else "normal")
        self.btn_finish.configure(state="normal" if st == "running" else "disabled")
        if h is None:
            return
        self.lbl_intent.configure(text=f"Doing: {h.intent}" if st != "idle" else f"Last: {h.intent}")
        self.draw_bars(h.hp, h.mp, h.exp)
        el = max(1.0, (time.time() - h.started))
        hours = el / 3600
        rate = h.exp_gained / hours if el > 60 else None
        k = h.stats
        mmss = time.strftime('%M:%S', time.gmtime(el))
        self.stat["time"].configure(text=f"{int(el // 3600)}:{mmss}" if el >= 3600 else mmss)
        self.stat["exp_h"].configure(text=f"{rate * 100:.1f}%" if rate else "…")
        if rate and h.exp is not None and rate > 0:
            left = (1 - h.exp) / rate * 3600
            self.stat["to_level"].configure(text=short_time(left) if left < 86400 * 2 else "days")
        else:
            self.stat["to_level"].configure(text="-")
        self.stat["gained"].configure(text=f"{h.exp_gained * 100:.1f}%")
        self.stat["kills"].configure(text=str(k["kills"]))
        self.stat["kills_h"].configure(text=f"{k['kills'] / hours:.0f}" if el > 60 else "-")
        L = h.loot
        self.stat["loot"].configure(text=str(sum(L.items.values())) if L.ok else "no OCR")
        self.stat["mesos"].configure(text=short_num(L.mesos))
        self.stat["rests"].configure(text=str(k["rests"]))
        self.stat["levels"].configure(text=str(h.levelups))
        t = h.explorer.target
        self.stat["platform"].configure(text=str(t.id) if t is not None else "-")
        self.lbl_session.configure(text=f"THIS SESSION · {getattr(h, 'model_name', '-')}")
        self.refresh_loot(L)

    def refresh_loot(self, L):
        sig = (tuple(sorted(L.items.items())), L.mesos, len(L.recent))
        if sig == getattr(self, "_loot_sig", None):
            return
        self._loot_sig = sig
        self.loot_tree.delete(*self.loot_tree.get_children())
        self.loot_tree.insert("", "end", text="Mesos", values=(f"{L.mesos:,}",))
        for name, n in sorted(L.items.items(), key=lambda kv: -kv[1]):
            self.loot_tree.insert("", "end", text=name, values=(n,))
        self.loot_recent.delete(0, "end")
        for t, text in reversed(L.recent):
            self.loot_recent.insert("end", f"{time.strftime('%H:%M:%S', time.localtime(t))}  {text}")

    def draw_bars(self, hp, mp, exp):
        c = self.bars
        c.delete("all")
        W = max(120, c.winfo_width() - 4)
        for i, (name, v, col) in enumerate((("HP", hp, RED), ("MP", mp, BLUE), ("EXP", exp, YELLOW))):
            y = 2 + i * 15
            c.create_text(0, y + 6, text=name, fill=MUTED, anchor="w", font=("Segoe UI", 7, "bold"))
            c.create_rectangle(28, y, W - 48, y + 11, fill="#2a2d34", outline="")
            if v is not None:
                c.create_rectangle(28, y, 28 + (W - 76) * max(0.0, min(1.0, v)), y + 11, fill=col, outline="")
            c.create_text(W - 44, y + 6, text="-" if v is None else f"{v:.1%}" if name == "EXP" else f"{v:.0%}",
                          fill=FG, anchor="w", font=("Segoe UI", 8, "bold"))

    def refresh_view(self):
        h = self.hunter
        v = h.view if h is not None else None
        if not v:
            return
        # (redrawn every refresh, not once per frame: the bot fills in the monsters and the
        # target a moment after it grabs the frame)
        frame = v["frame"]
        if not v.get("stopped"):
            try:                               # the live picture, not the bot's last look
                live = grab(h.c.vision.hwnd)
                if live.shape == frame.shape:
                    frame = live
            except Exception:
                pass
        H, W = frame.shape[:2]
        box_w = max(320, self.view_holder.winfo_width() - 4)
        box_h = max(200, self.view_holder.winfo_height() - 4)
        s = min(box_w / W, box_h / H)
        # cv2's resize is ~5x faster than PIL's for a full game frame
        img = Image.fromarray(cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA))
        d = ImageDraw.Draw(img)
        names = {}
        for x0, x1, surf, score in v.get("platforms") or []:
            d.line([x0 * s, surf * s, x1 * s, surf * s], fill="#3fe0ff", width=3)
        for r in v.get("ropes") or []:
            d.rectangle([r.x * s - 5, r.top * s, r.x * s + 5, r.bottom * s], outline=ROPE_COL, width=2)
            d.text((r.x * s + 7, r.top * s + 2), "rope", fill=ROPE_COL)
        if v.get("ropes"):
            names["rope/ladder"] = len(v["ropes"])
        for it in v.get("items") or []:
            hw, hh = it.w * s / 2 + 1, it.h * s / 2 + 1
            d.rectangle([it.x * s - hw, it.y * s - hh, it.x * s + hw, it.y * s + hh], outline=YELLOW, width=2)
        if v.get("items"):
            names["drop"] = len(v["items"])
        for m in v.get("mobs") or []:
            col = MOB_COLOURS.get(m.name, ORANGE)
            mw, mh = (m.w or 40) * s / 2, (m.h or 30) * s / 2
            d.rectangle([m.x * s - mw, m.y * s - mh, m.x * s + mw, m.y * s + mh], outline=col, width=2)
            d.text((m.x * s - mw, m.y * s - mh - 11), f"{m.name.replace('_', ' ')} {m.score:.2f}", fill=col)
            names[m.name] = names.get(m.name, 0) + 1
        t = v.get("target")
        if t:
            x, y = t[0] * s, t[1] * s
            d.ellipse([x - 22, y - 22, x + 22, y + 22], outline=PINK, width=3)
            d.text((x - 18, y - 36), "target", fill=PINK)
        p = v.get("player")
        if p:
            x, y = p[0] * s, p[1] * s
            d.rectangle([x - 34 * s, y - 70 * s, x + 34 * s, y], outline=GREEN, width=2)
            d.text((x - 10, y + 2), "you", fill=GREEN)
        self._view_img = ImageTk.PhotoImage(img)
        self.view.configure(image=self._view_img, text="")
        seen = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(names.items())) or "no monsters"
        self.lbl_seen.configure(text=f"On screen: {seen}" + ("" if p else "   (can't see the character)"))

    # ---------------------------------------------------------------- learned map tab
    def poll_map(self):
        try:
            import maphints as ui
            self.map_state = ui.state()
            self.draw_map()
            self.refresh_mobs_tab((self.map_state.get("live") or {}).get("wz_id"))
            self.refresh_rotation()
        except Exception as e:
            self.map_info.configure(text=f"map not available: {e}")
        self.root.after(2000, self.poll_map)

    def lvl_at(self, p, x):
        pr = p.get("profile") or []
        if not pr:
            return p["level"]
        if x <= pr[0][0]:
            return pr[0][1]
        for (x0, y0), (x1, y1) in zip(pr, pr[1:]):
            if x <= x1:
                return y0 + (y1 - y0) * (x - x0) / max(1e-6, x1 - x0)
        return pr[-1][1]

    def plat(self, pid):
        return next((p for p in self.map_state["platforms"] if p["id"] == pid), None)

    def draw_map(self):
        st = self.map_state
        cv = self.map_cv
        cv.delete("all")
        if not st or not st.get("key"):
            cv.create_text(20, 20, text="No map learned yet - run the bot once on a map.", fill=MUTED, anchor="nw")
            return
        S = self.map_scale
        D = st["dot_offset"]
        mm = ROOT / "logs" / "live_minimap.png"
        W, H = 1000, 600
        if mm.exists():
            try:
                im = Image.open(mm).convert("RGB")
                W, H = im.width * S, im.height * S
                im = Image.blend(Image.new("RGB", im.size), im, 0.45).resize((W, H), Image.NEAREST)
                self._map_img = ImageTk.PhotoImage(im)
                cv.create_image(0, 0, image=self._map_img, anchor="nw")
            except OSError:
                pass
        cv.configure(scrollregion=(0, 0, W, H))
        hints = st["hints"].get("platforms", {}) if st.get("hints") else {}
        for e in st["edges"]:
            if not e.get("ok"):
                continue
            a, b = self.plat(e["a"]), self.plat(e["b"])
            if not a or not b or a.get("dead") or b.get("dead"):
                continue
            cv.create_line(e["x"] * S, (self.lvl_at(a, e["x"]) + D) * S, (b["x0"] + b["x1"]) / 2 * S,
                           (b["level"] + D) * S, fill="#c8c8c8", arrow="last", width=1)
        rope_hints = st["hints"].get("ropes", []) if st.get("hints") else []
        sel = self.map_sel
        for r in st["climbables"]:
            dead = r.get("dead") or any(abs(hh["x"] - r["x"]) <= 1.5 and hh["verdict"] == "dead" for hh in rope_hints)
            col = RED if dead else (YELLOW if r.get("verified") else
                                    "#6a6a6a" if r.get("doubted") else "#8a7a2a")
            wd = 5 if sel["rope"] and abs(sel["rope"]["x"] - r["x"]) < 0.01 else 3
            # game-data ropes: the rope itself (bottom/top are the floors it joins)
            rb, rt = r.get("rope_bottom", r["bottom"]), r.get("rope_top", r["top"])
            cv.create_line(r["x"] * S, (rb + D) * S, r["x"] * S, (rt + D) * S, fill=col, width=wd)
        for p in st["platforms"]:
            h = hints.get(str(p["id"]))
            col = RED if p.get("dead") else (WZ_COL if p.get("wz") else GREEN if p.get("confirmed") else
                                             "#3fe0ff" if p.get("source") == "seen" else GREY)
            col = BLUE if h == "safe" else ORANGE if h == "avoid" else col
            chosen = p["id"] in (sel["a"], sel["b"])
            steps = max(2, int(round(p["x1"] - p["x0"])))
            pts = []
            for i in range(steps + 1):
                x = p["x0"] + (p["x1"] - p["x0"]) * i / steps
                pts += [x * S, (self.lvl_at(p, x) + D) * S]
            cv.create_line(*pts, fill=col, width=6 if chosen else 3, dash=(6, 4) if p.get("dead") else None)
            cv.create_text(p["x0"] * S, (self.lvl_at(p, p["x0"]) + D) * S - 8, text=str(p["id"]), fill=col,
                           anchor="w", font=("Segoe UI", 8))
        live = st.get("live") or {}
        self.draw_wz(cv, live, W, H, S)
        self.draw_lap(cv, live, S, D)
        if live.get("wz_id") is not None:
            cv.create_text(6, 6, anchor="nw", fill=WZ_COL, font=("Segoe UI", 9),
                           text=f"game data: {live.get('wz_name')} (map {live['wz_id']:09d})")
        if live.get("target") is not None:
            t = self.plat(live["target"])
            if t:
                cv.create_rectangle(t["x0"] * S - 5, (t["level"] + D) * S - 12, t["x1"] * S + 5,
                                    (t["level"] + D) * S + 6, outline=PINK, width=2)
        if live.get("pos") and (st.get("live_age") or 99) < 15:
            x, y = live["pos"][0] * S, live["pos"][1] * S
            cv.create_oval(x - 7, y - 7, x + 7, y + 7, outline="#ff3030", width=2)

    def draw_lap(self, cv, live, S, D):
        """The current hunting lap: purple stops in order, numbered; the ones done are dimmer."""
        lap, left = live.get("lap") or [], set(live.get("lap_left") or [])
        pts = []
        for i, pid in enumerate(lap):
            p = self.plat(pid)
            if p:
                cx = (p["x0"] + p["x1"]) / 2
                pts.append((i + 1, pid, cx * S, (self.lvl_at(p, cx) + D) * S - 10))
        LAP, DONE = "#9b6bff", "#5a4a80"
        for a, b in zip(pts, pts[1:]):
            cv.create_line(a[2], a[3], b[2], b[3], fill=LAP if b[1] in left else DONE, width=3)
        for n, pid, x, y in pts:
            col = LAP if pid in left else DONE
            cv.create_oval(x - 8, y - 8, x + 8, y + 8, fill=col, outline="#e8dcff" if pid in left else col)
            cv.create_text(x, y, text=str(n), fill="white", font=("Segoe UI", 8, "bold"))

    # ---- the game's map data on the map tab: portals, spawns, walls; travel ----------------
    def wz_map(self, live, W, H, S):
        """(map data, Transform) for the map the bot is on, or (None, None)."""
        mid = live.get("wz_id")
        if mid is None:
            return None, None
        import wzmaps
        if getattr(self, "_wz", (None,))[0] != mid:
            self._wz = (mid, wzmaps.load(mid))
        m = self._wz[1]
        return (m, wzmaps.Transform(m, (W / S, H / S))) if m else (None, None)

    def draw_wz(self, cv, live, W, H, S):
        m, tf = self.wz_map(live, W, H, S)
        self._wz_tf = tf
        if m is None:
            return
        import wzmaps
        idx = wzmaps.index()
        for x, a, b in wzmaps.walls(m, tf):
            cv.create_line(x * S, a * S, x * S, b * S, fill="#7a7f8c", width=1)
        for sp in m["spawns"]:
            x, y = tf.x(sp["x"]) * S, tf.y(sp["y"]) * S
            cv.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#ff6b6b", outline="")
        for p in m["portals"]:
            if p["type"] not in (1, 2, 3) or p["to_map"] == 999999999:
                continue
            x, y = tf.x(p["x"]) * S, tf.y(p["y"]) * S
            sel = self.map_sel.get("portal") is p
            cv.create_oval(x - 7, y - 14, x + 7, y, outline="#3fe0ff", width=3 if sel else 2)
            name = idx.get(f"{p['to_map']:09d}", {}).get("name", p["to_map"])
            cv.create_text(x, y - 18, text=f"\u2192 {name}", fill="#3fe0ff", font=("Segoe UI", 8), anchor="s")
        if live.get("wz_id") is not None and (st_age := (self.map_state or {}).get("live_age")) is not None \
                and st_age < 15:
            self.set_travel_here(f"{int(live['wz_id']):09d}")

    def portal_at(self, mx, my):
        live = (self.map_state or {}).get("live") or {}
        wz = getattr(self, "_wz", (None, None))
        m = wz[1] if wz[0] == live.get("wz_id") else None
        tf = getattr(self, "_wz_tf", None)
        if m is None or tf is None:
            return None
        best = None
        for p in m["portals"]:
            if p["type"] in (1, 2, 3) and p["to_map"] != 999999999:
                d = abs(tf.x(p["x"]) - mx) + abs(tf.y(p["y"]) - 0.5 - my)
                if d < 2.5 and (best is None or d < best[0]):
                    best = (d, p)
        return best and best[1]

    # ---------------------------------------------------------------- travel tab
    def build_travel_tab(self, nb):
        """Every map joined by portals, as a graph (positions from the in-game world map), a
        searchable list, and travel along the shortest portal route to the one picked."""
        f = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(f, text="Travel")
        self.travel_tab = f
        left = ttk.Frame(f, style="Panel.TFrame")
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Search maps:", style="Muted.TLabel").pack(anchor="w")
        self.v_tsearch = tk.StringVar()
        ent = ttk.Entry(left, textvariable=self.v_tsearch, width=28)
        ent.pack(anchor="w", fill="x")
        self.v_tsearch.trace_add("write", lambda *a: self.fill_travel_list())
        # the bottom part (route, buttons, hunting plan) is packed first, so it always keeps its
        # room; the map list gets what's left (a long plan pushed the buttons out of view)
        bottom = ttk.Frame(left, style="Panel.TFrame")
        bottom.pack(side="bottom", fill="x")
        self.travel_list = tk.Listbox(left, bg="#111317", fg="#cfd3d8", relief="flat", font=("Segoe UI", 8),
                                      width=34, height=8, selectbackground="#3a3f4b", exportselection=False)
        self.travel_list.pack(anchor="w", fill="both", expand=True, pady=4)
        self.travel_list.bind("<<ListboxSelect>>", self.on_travel_pick)
        self.travel_list.bind("<Double-Button-1>", lambda e: self.toggle_travel())
        self.lbl_travel = ttk.Label(bottom, text="", style="Muted.TLabel", wraplength=210, justify="left")
        self.lbl_travel.pack(anchor="w", fill="x")
        row = ttk.Frame(bottom, style="Panel.TFrame")
        row.pack(anchor="w", fill="x", pady=4)
        ttk.Button(row, text="Where am I?", command=self.travel_locate).pack(side="left")
        self.btn_go = ttk.Button(row, text="Travel there", command=self.toggle_travel)
        self.btn_go.pack(side="left", padx=4)
        # the hunting plan - what Start does (the only button that starts hunting)
        ttk.Label(bottom, text="Hunting plan (used by Start):", style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        self.plan_list = tk.Listbox(bottom, bg="#111317", fg="#cfd3d8", relief="flat", font=("Segoe UI", 8),
                                    height=3, selectbackground="#3a3f4b", exportselection=False)
        self.plan_list.pack(anchor="w", fill="x")
        row2 = ttk.Frame(bottom, style="Panel.TFrame")
        row2.pack(anchor="w", fill="x", pady=2)
        ttk.Button(row2, text="Add map", style="Small.TButton", command=self.plan_add).pack(side="left")
        ttk.Button(row2, text="Remove", style="Small.TButton", command=self.plan_remove).pack(side="left", padx=2)
        ttk.Button(row2, text="Hunt here", style="Small.TButton", command=self.plan_clear).pack(side="left")
        ttk.Label(row2, text=" min each:", style="Muted.TLabel").pack(side="left")
        self.v_rotate = tk.StringVar(value=str(self.s.get("hunt_rotate_min", 20)))
        sp = ttk.Spinbox(row2, from_=1, to=600, width=4, textvariable=self.v_rotate, command=self.plan_save)
        sp.pack(side="left")
        sp.bind("<FocusOut>", lambda e: self.plan_save())
        self.travel_cv = tk.Canvas(f, bg="#14161c", highlightthickness=0, width=420, height=200)
        self.travel_cv.pack(side="left", fill="both", expand=True, padx=(6, 0))
        # drag with either button to pan (it moves the drawing's offset, so it works at any
        # zoom); a left click that doesn't drag picks a map
        for b in ("1", "3"):
            self.travel_cv.bind(f"<ButtonPress-{b}>", self.travel_press)
            self.travel_cv.bind(f"<B{b}-Motion>", self.travel_drag)
        self.travel_cv.bind("<ButtonRelease-1>", self.travel_release)
        self.travel_cv.bind("<MouseWheel>", self.travel_zoom)
        self.travel_cv.bind("<Configure>", self.travel_resized)
        self.travel_here = None
        self.travel_dest = None
        self.travel_zoomf = 0.75
        self.travel_rows = []
        try:
            import travel
            import wzmaps
            self._tidx = wzmaps.index()
            self._tpos = travel.layout()
            self._tedges = travel.edges()
            self.fill_travel_list()
            self.draw_travel()
        except Exception as e:
            self.lbl_travel.configure(text=f"map data not available: {e}\n(run: python bot/wzmaps.py export)")

    # ---- the hunting plan (Start follows it) ---------------------------------------------
    def plan_save(self):
        try:
            self.s["hunt_rotate_min"] = max(1.0, float(self.v_rotate.get()))
        except (ValueError, AttributeError):
            pass
        self.s["hunt_map"] = ""                          # (the old single-map setting)
        write_settings(self.s)     # (unknown keys are kept)
        self.show_hunt_map()

    def plan_add(self):
        if not self.travel_dest:
            print("[travel] pick a map first (search the list, or click it on the graph)")
            return
        plan = hunt_plan(self.s)
        if self.travel_dest in plan:
            return
        self.s["hunt_plan"] = plan + [self.travel_dest]
        self.plan_save()

    def plan_remove(self):
        sel = self.plan_list.curselection()
        plan = hunt_plan(self.s)
        if sel and sel[0] < len(plan):
            del plan[sel[0]]
            self.s["hunt_plan"] = plan
            self.plan_save()

    def plan_clear(self):
        self.s["hunt_plan"] = []
        self.plan_save()

    def show_hunt_map(self):
        idx = getattr(self, "_tidx", {})
        plan = hunt_plan(self.s)
        if hasattr(self, "plan_list"):
            self.plan_list.delete(0, "end")
            for i, mid in enumerate(plan, 1):
                self.plan_list.insert("end", f"{i}. {idx.get(mid, {}).get('name', mid)}")
            if not plan:
                self.plan_list.insert("end", "(empty: hunt where the character is)")
        if hasattr(self, "lbl_plan"):
            self.lbl_plan.configure(text=plan_text(self.s, idx))

    def set_travel_here(self, mid):
        if mid != self.travel_here:
            self.travel_here = mid
            self.fill_travel_list()
            self.draw_travel()

    def travel_locate(self):
        def run():
            try:
                import travel
                mid = travel.current_map()
                self.root.after(0, lambda: self.set_travel_here(mid))
                print(f"[travel] you're on {self._tidx.get(mid, {}).get('name', 'an unknown map')}")
            except Exception as e:
                print(f"[travel] couldn't read the map: {e}")
        threading.Thread(target=run, daemon=True).start()

    def fill_travel_list(self):
        import travel
        q = self.v_tsearch.get().strip().lower()
        hops = travel.hops_from(self.travel_here) if self.travel_here else {}
        rows = []
        for mid in self._tpos:
            v = self._tidx.get(mid, {})
            name, street = v.get("name", ""), v.get("street", "")
            if q and q not in name.lower() and q not in street.lower():
                continue
            h = hops.get(mid)
            rows.append((h if h is not None else 999, name, street, mid))
        rows.sort()
        self.travel_rows = rows
        self.travel_list.delete(0, "end")
        for h, name, street, mid in rows:
            tag = "you are here" if h == 0 else (f"{h} portal{'s' if h != 1 else ''}" if h < 999 else
                                                 ("no route" if self.travel_here else ""))
            self.travel_list.insert("end", f"{name}  -  {street}   [{tag}]" if tag else f"{name}  -  {street}")
            if h == 999 and self.travel_here:
                self.travel_list.itemconfig("end", fg="#6a6f7a")

    def on_travel_pick(self, _e=None):
        sel = self.travel_list.curselection()
        if sel:
            self.pick_travel(self.travel_rows[sel[0]][3])

    def pick_travel(self, mid):
        import travel
        self.travel_dest = mid
        name = self._tidx.get(mid, {}).get("name", mid)
        if self.travel_here:
            steps = travel.plan(self.travel_here, mid)
            if steps is None:
                txt = f"{name}: no portal route from here (ship, NPC or a one-way area)"
            elif not steps:
                txt = f"You're on {name}."
            else:
                names = [self._tidx[b]["name"] for _, _, b in steps]
                shown = " > ".join(names if len(names) <= 4 else names[:2] + ["..."] + names[-2:])
                txt = f"{name}: {len(steps)} portal(s)" + chr(10) + shown
        else:
            txt = f"{name}\n(press 'Where am I?' or start the bot to plan a route)"
        self.lbl_travel.configure(text=txt)
        self.draw_travel()

    def travel_xy(self, mid):
        x, y = self._tpos[mid]
        z = self.travel_zoomf
        ox, oy = getattr(self, "_tofs", (40, 40))
        return x * z + ox, y * z + oy

    def fit_travel(self):
        """Zoom and shift so the whole graph fits the canvas (once it has a size)."""
        cw, ch = self.travel_cv.winfo_width(), self.travel_cv.winfo_height()
        if cw < 100 or ch < 100:
            return False
        xs = [p[0] for p in self._tpos.values()]
        ys = [p[1] for p in self._tpos.values()]
        z = min((cw - 120) / max(1, max(xs) - min(xs)), (ch - 50) / max(1, max(ys) - min(ys)))
        self.travel_zoomf = z
        self._tofs = (30 - min(xs) * z, 25 - min(ys) * z)
        return True

    def draw_travel(self):
        cv = self.travel_cv
        cv.delete("all")
        if not getattr(self, "_tpos", None):
            return
        if not getattr(self, "_tfitted", False):
            self._tfitted = self.fit_travel()
        import travel
        path = []
        if self.travel_here and self.travel_dest:
            steps = travel.plan(self.travel_here, self.travel_dest) or []
            path = [self.travel_here] + [b for _, _, b in steps]
        on_path = set(zip(path, path[1:])) | set(zip(path[1:], path))
        for a, b in self._tedges:
            if a in self._tpos and b in self._tpos:
                hot = (a, b) in on_path
                cv.create_line(*self.travel_xy(a), *self.travel_xy(b), fill=ORANGE if hot else "#3a3f4c",
                               width=2 if hot else 1)
        towns = {"Henesys", "Ellinia", "Perion", "Kerning City", "Lith Harbor", "Sleepywood", "Nautilus Harbor",
                 "Amherst", "Southperry"}
        for mid in self._tpos:
            x, y = self.travel_xy(mid)
            name = self._tidx.get(mid, {}).get("name", "")
            if mid == self.travel_here:
                col, r = GREEN, 5
            elif mid == self.travel_dest:
                col, r = PINK, 5
            elif mid in path:
                col, r = ORANGE, 3
            elif name in towns:
                col, r = YELLOW, 3
            else:
                col, r = WZ_COL, 1.5
            cv.create_oval(x - r, y - r, x + r, y + r, fill=col, outline="", tags=("node", mid))
            if mid in (self.travel_here, self.travel_dest) or name in towns:
                cv.create_text(x + 5, y - 5, text=name, fill=col, anchor="w", font=("Segoe UI", 7))

    def travel_resized(self, e):
        size = (e.width, e.height)
        if size != getattr(self, "_tcv_size", None):       # (not on every re-layout: keeps the zoom)
            self._tcv_size = size
            if not getattr(self, "_tuser_view", False):
                self._tfitted = False
            self.draw_travel()

    def travel_press(self, e):
        self._tdrag = (e.x, e.y, getattr(self, "_tofs", (40, 40)), False)

    def travel_drag(self, e):
        d = getattr(self, "_tdrag", None)
        if d is None:
            return
        x0, y0, (ox, oy), moved = d
        if not moved and abs(e.x - x0) + abs(e.y - y0) < 4:
            return
        self._tdrag = (x0, y0, (ox, oy), True)
        self._tofs = (ox + e.x - x0, oy + e.y - y0)
        self._tfitted = self._tuser_view = True           # keep the user's view
        self.draw_travel()

    def travel_release(self, e):
        d = getattr(self, "_tdrag", None)
        self._tdrag = None
        if d is not None and not d[3]:
            self.travel_click(e)                          # a click, not a drag

    def travel_zoom(self, e):
        f = 1.15 if e.delta > 0 else 1 / 1.15
        z0 = self.travel_zoomf
        z1 = min(6.0, max(0.2, z0 * f))
        ox, oy = getattr(self, "_tofs", (40, 40))
        mx, my = self.travel_cv.canvasx(e.x), self.travel_cv.canvasy(e.y)
        # zoom about the mouse pointer
        self._tofs = (mx - (mx - ox) * z1 / z0, my - (my - oy) * z1 / z0)
        self.travel_zoomf = z1
        self._tfitted = self._tuser_view = True
        self.draw_travel()

    def travel_click(self, e):
        x, y = self.travel_cv.canvasx(e.x), self.travel_cv.canvasy(e.y)
        best = min(self._tpos, key=lambda m: (self.travel_xy(m)[0] - x) ** 2 + (self.travel_xy(m)[1] - y) ** 2)
        bx, by = self.travel_xy(best)
        if (bx - x) ** 2 + (by - y) ** 2 <= 12 ** 2:
            self.pick_travel(best)
            for i, row in enumerate(self.travel_rows):
                if row[3] == best:
                    self.travel_list.selection_clear(0, "end")
                    self.travel_list.selection_set(i)
                    self.travel_list.see(i)
                    break

    def toggle_travel(self, dest=None):
        if getattr(self, "travel_thread", None) and self.travel_thread.is_alive():
            self.travel_stop.set()
            print("[travel] stopping")
            return
        dest = dest or self.travel_dest
        if not dest:
            print("[travel] pick a map first (search the list, or click it on the graph)")
            return
        if self.state != "idle" or self.get21_busy():
            print("[travel] stop the hunt / Get to 21 first")
            return
        self.travel_stop = threading.Event()
        self.btn_go.configure(text="Stop travelling")
        self.travel_thread = threading.Thread(target=self.run_travel, args=(dest,), daemon=True)
        self.travel_thread.start()

    def run_travel(self, dest):
        c = None
        try:
            import travel
            from controller import Controller
            c = Controller(keys=game_keys(self.s), stop_event=self.travel_stop)
            ok = travel.travel(dest, c=c, log=print, stop_event=self.travel_stop,
                               on_map=lambda mid: self.root.after(0, lambda: self.set_travel_here(mid)))
            print(f"[travel] {'arrived' if ok else 'stopped'}")
        except BaseException as ex:
            print(f"[travel] stopped: {type(ex).__name__}: {ex}")
        finally:
            if c is not None:
                c.close()
            self.root.after(0, lambda: self.btn_go.configure(text="Travel there"))

    def map_click(self, ev, shift=False):
        st = self.map_state
        if not st or not st.get("key"):
            return
        S, D = self.map_scale, st["dot_offset"]
        mx, my = self.map_cv.canvasx(ev.x) / S, self.map_cv.canvasy(ev.y) / S
        portal = self.portal_at(mx, my)
        if portal is not None:
            self.map_sel.update(portal=portal, rope=None, a=None, b=None)
            self.draw_map()
            self.map_panel()
            return
        self.map_sel["portal"] = None
        best, bd = None, 2.2
        for p in st["platforms"]:
            if p["x0"] - 1 <= mx <= p["x1"] + 1:
                d = abs(my - (self.lvl_at(p, mx) + D))
                if d < bd:
                    best, bd = p, d
        rope = next((r for r in st["climbables"] if abs(mx - r["x"]) < 1.2
                     and r["top"] + D - 1 < my < r["bottom"] + D + 1), None)
        sel = self.map_sel
        if best:
            sel["rope"] = None
            if shift and sel["a"] is not None and best["id"] != sel["a"]:
                sel["b"] = best["id"]
            else:
                sel["a"], sel["b"] = best["id"], None
        elif rope:
            sel.update(rope=rope, a=None, b=None)
        else:
            sel.update(rope=None, a=None, b=None)
        self.draw_map()
        self.map_panel()

    def hint(self, h):
        import maphints as ui
        try:
            ui.add_hint(h)
            print(f"[app] map hint saved: {h}")
        except Exception as e:
            messagebox.showerror("Map", str(e))
        self.map_state = ui.state()
        self.draw_map()
        self.map_panel()

    def map_panel(self):
        for w in self.map_btns.winfo_children():
            w.destroy()
        st, sel = self.map_state, self.map_sel
        B = lambda text, h: ttk.Button(self.map_btns, text=text, command=lambda: self.hint(h)).pack(
            anchor="w", fill="x", pady=1)
        if sel.get("portal"):
            import wzmaps
            p = sel["portal"]
            to = wzmaps.index().get(f"{p['to_map']:09d}", {})
            kind = {2: "visible", 1: "hidden", 3: "touch"}.get(p["type"], p["type"])
            how = "walk into it" if p["type"] == 3 else "stand on it and press Up"
            self.map_info.configure(text=f"Portal {p['name']} ({kind})\n"
                                         f"goes to {to.get('name', p['to_map'])}\n({to.get('street', '')})\n{how}")

            def go(mid=f"{p['to_map']:09d}"):
                self.pick_travel(mid)
                self.nb.select(self.travel_tab)
                self.toggle_travel(mid)
            ttk.Button(self.map_btns, text=f"Go to {to.get('name', '?')}", command=go).pack(
                anchor="w", fill="x", pady=1)
            return
        if sel["rope"]:
            r = sel["rope"]
            if r.get("wz"):
                where = ("from the game data" + (" (ladder)" if r.get("ladder") else " (rope)")
                         + ("" if r.get("top_exit", True) else " - ends in mid-air at the top"))
            else:
                where = "climbed by the bot" if r.get("verified") else "not climbed yet"
            self.map_info.configure(text=f"Rope/ladder at x={r['x']:.1f}\nlevel {r['bottom']:.1f} up to "
                                         f"{r['top']:.1f}\n{where}\n"
                                         f"model saw it {r.get('det_seen', 0)} of "
                                         f"{r.get('det_seen', 0) + r.get('det_missed', 0)} times in view"
                                         f"{' - doubted' if r.get('doubted') and not r.get('verified') else ''}")
            B("Leads nowhere / can't climb", {"type": "rope", "x": r["x"], "verdict": "dead"})
            B("It works", {"type": "rope", "x": r["x"], "verdict": "ok"})
            return
        a = self.plat(sel["a"]) if sel["a"] is not None else None
        if a is None:
            self.map_info.configure(text="Click a platform or rope.\nShift-click a 2nd platform for moves between them.")
            return
        if sel["b"] is None:
            mark = (st["hints"].get("platforms", {}) or {}).get(str(a["id"]))
            self.map_info.configure(
                text=f"Platform {a['id']}: x {a['x0']:.0f}-{a['x1']:.0f}, level {a['level']:.1f}\n"
                     f"{'not real' if a.get('dead') else 'stood on' if a.get('confirmed') else 'game data floor' if a.get('wz') else 'minimap guess'}"
                     f" · monsters seen {a.get('mob_seen', 0)}x · hurt {a.get('hurt', 0)}x"
                     + (f"\nyour mark: {mark}" if mark else ""))
            for text, mk in (("Good rest spot", "safe"), ("Avoid", "avoid"), ("Not a real platform", "fake"),
                             ("Clear mark", "clear")):
                B(text, {"type": "platform", "id": a["id"], "mark": mk})
            return
        b = self.plat(sel["b"])
        rows = [e for e in st["edges"] if {e["a"], e["b"]} == {a["id"], b["id"]}]
        self.map_info.configure(text=f"Moves between {a['id']} and {b['id']}" +
                                ("" if rows else "\nnone recorded yet"))
        for e in rows:
            fr = ttk.Frame(self.map_btns, style="Panel.TFrame")
            fr.pack(anchor="w", fill="x", pady=1)
            ttk.Label(fr, text=f"{e['a']}→{e['b']} {e['kind']} x={e['x']}  ok {e['ok']} / fail {e['fail']}",
                      style="Panel.TLabel", font=("Segoe UI", 8)).pack(side="left")
            for txt, verdict in (("works", "works"), ("doesn't", "broken")):
                ttk.Button(fr, text=txt, style="Small.TButton", command=lambda e=e, v=verdict: self.hint(
                    {"type": "move", "a": e["a"], "b": e["b"], "kind": e["kind"], "x": e["x"], "verdict": v})
                ).pack(side="left", padx=2)
        side = "right" if (b["x0"] + b["x1"]) > (a["x0"] + a["x1"]) else "left"
        fr = ttk.Frame(self.map_btns, style="Panel.TFrame")
        fr.pack(anchor="w", fill="x", pady=(8, 1))
        kind = tk.StringVar(value=f"jump_{side}")
        ttk.Combobox(fr, textvariable=kind, width=10, state="readonly",
                     values=["walk", "jump_left", "jump_right", "jump_up", "climb", "descend", "drop",
                             "walk_off"]).pack(side="left")
        xv = tk.StringVar(value=f"{a['x1'] - 0.5 if side == 'right' else a['x0'] + 0.5:.1f}")
        ttk.Entry(fr, textvariable=xv, width=6).pack(side="left", padx=4)
        ttk.Button(fr, text="Teach", command=lambda: self.hint(
            {"type": "move", "a": a["id"], "b": b["id"], "kind": kind.get(), "x": float(xv.get()),
             "verdict": "works"})).pack(side="left")

    def run(self):
        self.root.mainloop()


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


MAX_RETURNS = 5      # times a run travels back to the hunting map after the map changed


def hunt_plan(s, override=None):
    """The hunting plan: a list of map ids ([] = hunt where the character is)."""
    if override is not None:
        return list(override)
    plan = [m for m in (s.get("hunt_plan") or []) if m]
    if not plan and s.get("hunt_map"):
        plan = [s["hunt_map"]]
    return plan


def short_time(sec):
    """47m / 1h 05m"""
    m = int(sec // 60)
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


def short_num(n):
    """950 / 12.3k / 4.1M"""
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e4 else f"{n:,}"


def plan_text(s, idx=None):
    """One line for the main window: where Start will hunt."""
    plan = hunt_plan(s)
    if not plan:
        return "Hunting where the character is"
    if idx is None:
        try:
            import wzmaps
            idx = wzmaps.index()
        except Exception:
            idx = {}
    names = [idx.get(m, {}).get("name", m) for m in plan]
    if len(names) == 1:
        return f"Hunting on {names[0]} (travels there first)"
    return f"Hunting {' -> '.join(names)}, {s.get('hunt_rotate_min', 20):g} min each, back and forth (starts on the nearest)"


def bounce_order(n, start, step):
    """Plan indices walked back and forth from `start`, first in direction `step` (+1/-1):
    n=4, start=3 -> [3, 2, 1, 0, 1, 2]. One full cycle; the hunt repeats it."""
    if n < 2:
        return [0]
    cycle = list(range(n)) + list(range(n - 2, 0, -1))      # 0 1 2 3 2 1
    # the place in the cycle that is `start` heading `step`
    pos = next(j for j, v in enumerate(cycle)
               if v == start and (cycle[(j + 1) % len(cycle)] - v) == step)
    return cycle[pos:] + cycle[:pos]


def plan_order(plan, c):
    """The order to hunt a plan of several maps in: begin on the map we're on (or the plan's
    map nearest to it) and go along the plan from there, back and forth - standing on the 4th
    of 4 maps it hunts 4, 3, 2, 1, 2, 3, 4 ... instead of walking all the way to the 1st first."""
    n = len(plan)
    start = 0
    try:
        import travel
        from nav import Navigator
        nv = Navigator(c)
        here = f"{nv.wz['id']:09d}" if nv.wz else None
        ids = [str(travel.resolve(m) or m) for m in plan]
        if here in ids:
            start = ids.index(here)
            print(f"[app] already on {nv.wz['name']}: starting the plan there")
        elif here:
            hops = [len(travel.plan(here, m) or [None] * 99) for m in ids]
            start = min(range(n), key=lambda j: hops[j])
            print(f"[app] the nearest map of the plan is {travel.wzmaps.index()[ids[start]]['name']} "
                  f"({hops[start]} portal(s) away): starting there")
    except Exception as e:
        print(f"[app] couldn't tell where we are ({e}) - starting the plan at its first map")
    # toward the far end first (from the 4th of 4: down to the 1st)
    step = -1 if start == n - 1 or (start > 0 and start >= n - 1 - start) else 1
    order = bounce_order(n, start, step)
    import wzmaps
    idx = wzmaps.index()
    names = [idx.get(str(plan[j]), {}).get("name", plan[j]) for j in order]
    print(f"[app] hunting order: {' -> '.join(names)} -> (and back again)")
    return order


def carry_session(old, new):
    """A new map gets a new Hunter - but the stats are for the whole session: kills, EXP,
    level-ups, loot and the run's start time carry over (they used to start from zero on every
    map of a walk-and-hunt plan). So does the channel-change timing."""
    if old is None or new is None:
        return
    for k, v in old.stats.items():
        if isinstance(v, (int, float)):
            new.stats[k] = new.stats.get(k, 0) + v
    new.exp_gained += old.exp_gained
    new.levelups += old.levelups
    new.started = old.started
    for k in ("cc_last", "cc_hops", "cc_next_ok"):
        if hasattr(old, k):
            setattr(new, k, getattr(old, k))
    lo, ln = getattr(old, "loot", None), getattr(new, "loot", None)
    if lo is not None and ln is not None:
        for name, n in lo.items.items():
            ln.items[name] = ln.items.get(name, 0) + n
        ln.mesos += lo.mesos
        ln.pickups += lo.pickups
        ln.exp_events += lo.exp_events


def hunt_with_travel(s, stop, minutes, build, on_hunter=None, plan=None):
    """_hunt_with_travel with one controller for the run, closed at the end (its threads)."""
    from controller import Controller
    c = Controller(keys=game_keys(s), stop_event=stop)
    try:
        return _hunt_with_travel(s, stop, minutes, build, on_hunter, plan, c)
    finally:
        c.close()


def _hunt_with_travel(s, stop, minutes, build, on_hunter, plan, c):
    """Hunt for `minutes` (0 = until stopped), following the hunting plan:
      no maps     hunt right here
      one map     travel there through portals (travel.py), hunt; if the map changes (a stray
                  portal, a death and a respawn in town) travel back - up to MAX_RETURNS times
      two or more hunt each for hunt_rotate_min minutes, travel to the next, round and round
    build(controller) -> Hunter. Returns the last Hunter (or None)."""
    end = time.time() + (minutes * 60 if minutes > 0 else 10 ** 9)
    plan = hunt_plan(s, plan)
    rotate = float(s.get("hunt_rotate_min") or 20) * 60 if len(plan) > 1 else None
    order = plan_order(plan, c) if len(plan) > 1 else list(range(len(plan)))
    h = None
    returns = 0
    i = 0
    while not stop.is_set():
        k = order[i % len(order)] if plan else None
        target = plan[k] if plan else None
        if target:
            import travel
            import wzmaps
            name = wzmaps.index().get(str(target), {}).get("name", target)
            print(f"[app] hunting map: {name}" + (f" ({k + 1} of {len(plan)})" if rotate else ""))
            if not travel.travel(target, c=c, log=print, stop_event=stop):
                if rotate and not stop.is_set():
                    print(f"[app] couldn't get to {name} - trying the next map in the plan")
                    i += 1
                    returns += 1
                    if returns > MAX_RETURNS:
                        print("[app] too many failed trips - stopping")
                        return h
                    continue
                print("[app] couldn't get to the hunting map - stopping")
                return h
            if stop.is_set():
                return h
        prev, h = h, build(c)
        carry_session(prev, h)
        if on_hunter:
            on_hunter(h)
        slice_end = min(end, time.time() + rotate) if rotate else end
        h.run(max(1.0, slice_end - time.time()))
        if stop.is_set() or h.goal_reached or time.time() >= end - 5:
            return h
        if h.map_changed_stop and target:
            returns += 1
            if returns > MAX_RETURNS:
                print(f"[app] the map changed {returns} times - stopping")
                return h
            print(f"[app] the map changed - travelling back to the hunting map ({returns}/{MAX_RETURNS})")
            time.sleep(1.0)
            continue
        if rotate and time.time() >= slice_end - 5:
            i += 1                                       # this map's turn is over: next one
            print(f"[app] {s.get('hunt_rotate_min', 20):g} min here - moving on")
            continue
        return h
    return h


def run_headless(minutes, profile=None, hunt_map=None):
    """hunt_map: a map id, or several separated by ';' (a plan to rotate through)."""
    """The bot without the control-panel window (python app.py): no live view to draw, so
    less CPU. Output goes to the console and logs/hunt_<time>.log. Stop with the start/stop
    hotkey (F9), Ctrl+C, or by starting another copy; the finish hotkey (F10) parks first."""
    import os
    from hunt import Hunter, Tee, pick_weights
    s = load_settings()
    if profile:
        s["profile"] = profile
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
        model = None if s["model"] == "auto" else s["model"]
        weights = pick_weights(RUNS, model)
        print("monster detector:", f"trained model {weights.parent.parent.name}" if weights
              else "template matching")
        apply_ignored(s)
        prof = profile_opts(s)
        print(f"profile: {s.get('profile')} (skill key: {prof.get('skill') or 'none'}"
              + (", skill only - rests when out of MP" if prof.get("skill_only") else "") + ")")
        def build(c):
            hh = Hunter(use_yolo=weights is not None, weights=weights, keys=game_keys(s),
                        stop_event=stop, potion_key=s["potion_key"] or None,
                        characters=s.get("characters"), controller=c)
            hh.skill_only = bool(prof.get("skill_only") and prof.get("skill"))
            apply_cc(hh, s)
            apply_range(hh, s)
            hh.model_name = weights.parent.parent.name if weights else "templates"
            return hh
        h = hunt_with_travel(s, stop, minutes, build, on_hunter=lambda hh: box.__setitem__("h", hh),
                             plan=[m for m in hunt_map.split(";") if m] if hunt_map else None)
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
    #                                      the control panel (--start: begin hunting at once,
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
    # --hunt-map="A;B": several maps = rotate between them (hunt_rotate_min each)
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
        app.s["profile"] = profile_arg
        app.load_profile_fields()
    if minutes_arg is not None:
        app.v_minutes.set(minutes_arg)
    if huntmap_arg:
        app.s["hunt_plan"] = huntmap_arg.split(";")
        app.s["hunt_map"] = ""
        app.show_hunt_map()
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
