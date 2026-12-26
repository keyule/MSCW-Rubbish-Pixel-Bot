"""Settings: the file, the named profiles, and putting them on a running bot (no window in here)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bot"))           # the bot's modules
import abilities                                                           # noqa: E402
import files                                                               # noqa: E402
import session                                                             # noqa: E402
from weapon_reach import MELEE, range_of                                   # noqa: E402,F401

SETTINGS = ROOT / "settings.json"
RUNS = ROOT / "runs/detect/runs"
DEFAULTS = {
    "keys": {"attack": "ctrl", "pickup": "z", "jump": "space"},
    # per class: skill key (blank = never use a skill), chair key (blank = none), and
    # skill_only = attack only with the skill and rest when MP runs out (a mage always does: only_skill)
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
                                  # Buff 1-3 (see timers_of)
    "hotkeys": {"start_stop": "f9", "finish": "f10"},
    "minutes": 0,                 # 0 = until stopped
    "until_level": 0,             # 0 = no goal
    "model": "maple13a",
    "on_top": False,
    "hunt_map": "",               # (old: one map id - read as a one-map plan)
    "hunt_plan": [],              # map ids to hunt on: [] = where the character is; one = travel there
                                  # and stay; several = in turn, clearing every floor
    "hunt_minutes": {},           # {map id: minutes} on that map (session.py)
    "hunt_rotate_min": 20,        # ... a map without its own
    "hunt_vary_min": 2,           # each turn is 1-2 min longer or shorter (0 = always the same)
    "stat_points": {"on": False, "key": "s", "goals": {}, "rest": "STR"},     # abilities.py
    "rotation": True,             # hunt in laps over the spawn floors (game data), a varied order
    "rotation_style": "fast",     # "fast": move on once the floor looks empty, fight only what's in
                                  # the way on the trip; "clear": fight everything met, sweep each floor
    "attack_range": "auto",       # "auto": the weapon's hit box from the game data (by the
                                  # monster's edge); or screen px between you and a monster's centre
    "weapon": "auto",             # weapon kind for "auto" range (swordOS, swordTL, spear, ... -
                                  # weapon_reach.py); "auto" = the shortest sword
}


# Named profiles: each one is a complete set of settings (keys, buffs, rotation, maps...).
# settings.json keeps the active profile's settings at the top level - what the bot and its
# helpers (alert.py, travel.py, tools/sim.py) read - plus every profile under
# "_profiles" and the active one's name under "_active".
PROFILE_STORE = {}            # name -> settings dict
ACTIVE_PROFILE = None
UNREADABLE = ""               # why settings.json couldn't be read, "" if it could. Nothing is saved then:
                              # the defaults in use would go over every profile, key and the webhook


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
    become one profile, named after the class they were set up for. A file that can't be read
    (locked, or a slip in an edit by hand): the defaults, and UNREADABLE says why."""
    global PROFILE_STORE, ACTIVE_PROFILE, UNREADABLE
    raw, UNREADABLE = {}, ""
    try:
        raw = files.load_json(SETTINGS)
    except (OSError, ValueError) as e:
        UNREADABLE = f"{SETTINGS.name} can't be read, so these are the default settings and nothing is saved. " \
                     f"Fix the file and start the app again. ({e})"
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
    """Save the active profile's settings `s` (and keep every other profile). False: not saved, the
    file that's there couldn't be read (UNREADABLE)."""
    global UNREADABLE
    PROFILE_STORE[ACTIVE_PROFILE] = json.loads(json.dumps(_plain(s)))
    out = dict(_plain(s))
    out["_active"] = ACTIVE_PROFILE
    out["_profiles"] = PROFILE_STORE
    if UNREADABLE and SETTINGS.exists():
        return False
    files.write_json(SETTINGS, out)
    UNREADABLE = ""
    return True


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


def only_skill(s):
    """Attack with the skill alone and rest when MP runs out? Ticked, or a mage (its normal hits do next to nothing)."""
    p = profile_opts(s)
    return bool(p.get("skill") and (p.get("skill_only") or (s.get("profile") or "swordsman") not in MELEE))


def use_class(s, cls):
    """Play as `cls` from now on, with its own attack range."""
    s["attack_range"], s["profile"] = range_of(s, cls), cls


TIMER_NAMES = ("Buff 1", "Buff 2", "Buff 3")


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
    """The settings a running hunt follows, onto the Hunter (again whenever they change)."""
    try:
        h.aoe_count = max(2, int(profile_opts(s).get("aoe_count") or 4))
    except (TypeError, ValueError):
        h.aoe_count = 4
    h.timers = [t for t in timers_of(s) if t["key"] and t["every"] > 0]
    h.stat_plan = abilities.plan_of(s)
    said = h.use_settings(s)
    if said and getattr(h, "_reach_said", None) != said:
        h._reach_said = said
        print(said)
    _apply_rotation(h, s)


def _apply_rotation(h, s):
    several = session.several(s)                 # from map to map: always clear every floor
    style = "clear" if several else s.get("rotation_style") or "fast"
    laps = several or bool(s.get("rotation", True))
    stay = style == "stay" and laps
    clear = style in ("clear", "stay")
    ex = getattr(h, "explorer", None)
    if ex is not None:
        ex.lap_mode = laps and not stay          # laps over the spawn floors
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
    said = (h.cc_players, h.cc_every)
    if any(said) and getattr(h, "_cc_said", None) != said:
        h._cc_said = said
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
