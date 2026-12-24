"""Settings: keys, potions, buffs, when to stop or change channel. Everything saves itself a moment
after it's changed, if it makes sense - else it says what's wrong and keeps the last good settings."""
import time
import tkinter as tk
from datetime import datetime

import customtkinter as ctk

from ui import config
from ui import theme as t


class SettingsPage:
    SAVE_AFTER = 700        # ms without a change

    def build_settings(self, f):
        self.key_vars = {}

        def keys(card, rows):
            r = t.Rows(card.body)
            for path, name, optional, tip in rows:
                v = self.key_vars[path] = tk.StringVar(value=self.get_setting(path))
                r.add(name, lambda p, v=v, o=optional: t.KeyButton(p, v, self.to_key, o, self.changed), tip)
            return r

        c = t.Card(f, "Game keys", "Click a key, then press the one the game uses.")
        c.pack(fill="x")
        keys(c, [("keys.attack", "Attack", False, None), ("keys.pickup", "Pick up", False, None),
                 ("keys.jump", "Jump", False, None)])

        c = t.Card(f, "Potions", "Without a potion key it rests when HP runs low.")
        c.pack(fill="x", pady=(8, 0))
        r = keys(c, [("potion_key", "HP potion", True, "The quick-slot key your HP potions are on.")])
        self.v_hp_at = self.slider(r, "Drink HP below", "hp_potion_at", 0.5)
        v = self.key_vars["mp_potion_key"] = tk.StringVar(value=self.get_setting("mp_potion_key"))
        r.add("MP potion", lambda p: t.KeyButton(p, v, self.to_key, True, self.changed),
              "The quick-slot key your MP potions are on.")
        self.v_mp_at = self.slider(r, "Drink MP below", "mp_potion_at", 0.35)

        c = t.Card(f, "Buffs", "A buff's key and how often to cast it: a little less than it lasts. The time varies "
                               "a bit by itself. No key or 0 seconds: off.")
        c.pack(fill="x", pady=(8, 0))
        r = t.Rows(c.body)
        self.timer_vars = []
        for b in config.timers_of(self.s):
            kv, ev = tk.StringVar(value=b["key"]), tk.StringVar(value=f"{b['every']:g}")
            self.timer_vars.append((b["name"], kv, ev))

            def both(p, kv=kv, ev=ev):
                box = t.clear_frame(p)
                t.KeyButton(box, kv, self.to_key, True, self.changed).pack(side="left")
                t.label(box, "every", 12, color=t.MIST).pack(side="left", padx=6)
                t.Stepper(box, ev, self.changed, step=10, high=3600, unit="s").pack(side="left")
                return box
            r.add(b["name"], both)

        c = t.Card(f, "When to stop")
        c.pack(fill="x", pady=(8, 0))
        r = t.Rows(c.body)
        self.v_minutes = tk.StringVar(value=f"{float(self.s['minutes'] or 0):g}")
        r.add("After", lambda p: t.Stepper(p, self.v_minutes, self.changed, step=10, high=6000, unit="min"),
              "0: runs until you stop it.")
        self.v_until = tk.StringVar(value=str(self.s["until_level"]))
        r.add("At level", lambda p: t.Stepper(p, self.v_until, self.changed, high=200), "0: no level to stop at.")

        c = t.Card(f, "Change channel")
        c.pack(fill="x", pady=(8, 0))
        r = t.Rows(c.body)
        cc = self.s.get("change_channel") or {}
        self.v_cc_every = tk.StringVar(value=f"{float(cc.get('every_minutes') or 0):g}")
        r.add("Every", lambda p: t.Stepper(p, self.v_cc_every, self.changed, step=5, unit="min"), "0: never.")
        self.v_cc_players = tk.BooleanVar(value=bool(cc.get("when_players")))
        r.wide(t.switch(c.body, "When other players are on the map", self.v_cc_players, self.changed))

        c = t.Card(f, "This window")
        c.pack(fill="x", pady=(8, 4))
        r = keys(c, [("hotkeys.start_stop", "Start / stop hotkey", False,
                      "Works while the game is in front. Pick a key the game doesn't use."),
                     ("hotkeys.finish", "Finish hotkey", False, "Finishes the fight, walks to a safe spot and stops.")])
        self.v_top = tk.BooleanVar(value=self.s["on_top"])
        r.wide(t.switch(c.body, "Keep this window on top", self.v_top, self.changed))

    def slider(self, rows, text, key, default):
        var = tk.IntVar(value=int(round(100 * float(self.s.get(key, default)))))

        def make(p):
            box = t.clear_frame(p)
            shown = t.label(box, f"{var.get()}%", width=40, anchor="e")

            def moved(v):
                shown.configure(text=f"{int(v)}%")
                self.changed()
            ctk.CTkSlider(box, from_=5, to=95, number_of_steps=90, variable=var, command=moved, width=150, height=16,
                          button_color=t.SPARK, button_hover_color=t.EMBER, progress_color=t.DIM, fg_color=t.BORDER
                          ).pack(side="left")
            shown.pack(side="left")
            return box
        rows.add(text, make)
        return var

    # ================================================================ saving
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

    def changed(self, *_):
        """Something was set: save it once nothing else has changed for a moment."""
        if not self.built:
            return
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(self.SAVE_AFTER, self.save_settings)

    def say(self, text, error=False, stay=False):
        """One line at the bottom of the window, for a while (stay: until the next one)."""
        t.put(self.lbl_say, text=text, text_color=t.RED if error else t.MIST)
        self._said = None if stay else (text, time.time() + 10)

    def forget_said(self):
        text, until = getattr(self, "_said", None) or ("", 0)
        if text and time.time() > until:
            self.say("")

    def store(self):
        """Write self.s to disk (what's in it is right already)."""
        config.write_settings(self.s)
        self.say(f"Saved {datetime.now():%H:%M:%S}")

    def read_fields(self):
        """(every setting on the pages, None) or (None, what's wrong)."""
        new = {path: v.get().strip().lower() for path, v in self.key_vars.items()}
        num = lambda v: float(v.get() or 0)
        try:
            out = {"minutes": max(0.0, num(self.v_minutes)), "until_level": max(0, int(num(self.v_until))),
                   "change_channel": {"when_players": bool(self.v_cc_players.get()),
                                      "every_minutes": max(0.0, num(self.v_cc_every))},
                   "timers": [{"name": n, "key": kv.get().strip().lower(), "every": max(0.0, num(ev))}
                              for n, kv, ev in self.timer_vars]}
        except ValueError:
            return None, "Minutes, seconds and levels must be numbers."
        out["attack_range"] = self.range_set()
        if out["attack_range"] is None:
            return None, "Attack range must be a number of pixels."
        cls = self.class_fields()
        try:
            cls["aoe_count"] = max(2, int(float(cls["aoe_count"] or 4)))
        except ValueError:
            return None, "The group skill needs a whole number of monsters."
        points, wrong = self.stat_settings()
        if wrong:
            return None, wrong
        game = {"Attack": new["keys.attack"], "Pick up": new["keys.pickup"], "Jump": new["keys.jump"],
                "HP potion": new["potion_key"], "MP potion": new["mp_potion_key"], "Attack skill": cls["skill"],
                "Chair": cls["chair"], "Group skill": cls["aoe"], "Stat window": points["key"],
                **{b["name"]: b["key"] for b in out["timers"]}}
        hot = {"Start / stop hotkey": new["hotkeys.start_stop"], "Finish hotkey": new["hotkeys.finish"]}
        must = {"Attack", "Pick up", "Jump", "Stat window"}
        for name, k in {**game, **hot}.items():
            if not k and name in must | set(hot):
                return None, f"{name} needs a key."
            if k and not config.valid_key(k):
                return None, f"The bot can't press '{k}' ({name})."
        for name, k in hot.items():
            clash = next((n for n, g in game.items() if g == k), None)
            if clash:
                return None, f"{name} can't be the same key as {clash}."
        if hot["Finish hotkey"] == hot["Start / stop hotkey"]:
            return None, "The two hotkeys must be different."
        out.update(stat_points=points, on_top=bool(self.v_top.get()), model=self.v_model.get(),
                   profile=self.v_profile.get(), weapon=self.v_weapon.get(),
                   hp_potion_at=self.v_hp_at.get() / 100, mp_potion_at=self.v_mp_at.get() / 100,
                   buff_key="", buff_every=0)                    # (the old single buff: in "timers" now)
        return {"keys": new, "class": cls, "rest": out}, None

    def save_settings(self):
        """Save everything on the pages and put it on a running bot. False: something's wrong
        with it (said at the bottom of the window), nothing was saved."""
        if self._save_job:
            self.root.after_cancel(self._save_job)
            self._save_job = None
        got, wrong = self.read_fields()
        self.goals_shown()
        if wrong:
            self.say(f"Not saved: {wrong}", error=True, stay=True)
            return False
        hot = dict(self.s["hotkeys"])
        for path, val in got["keys"].items():
            self.set_setting(path, val)
        self.s.setdefault("profiles", {})[self._shown_profile] = got["class"]
        self.s.update(got["rest"])
        self.store()
        self.apply_top()
        if self.s["hotkeys"] != hot:
            self.register_hotkeys()
        h = self.hunter
        if h is not None:                      # apply to the running bot too
            h.c.keys.update(config.game_keys(self.s))
            h.c.skill_off = False                # (re-check the new skill key)
            p = config.profile_opts(self.s)
            h.skill_only = bool(p.get("skill_only") and p.get("skill"))
            h.potion_key = self.s["potion_key"] or None
            config.apply_cc(h, self.s)
            config.apply_range(h, self.s)
        return True
