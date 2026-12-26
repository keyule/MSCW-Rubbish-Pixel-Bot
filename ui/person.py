"""Character: where ability points go, and the class with its skills."""
import threading
import tkinter as tk

import abilities
import character
from ui import config
from ui import theme as t

PER_LEVEL = 5          # ability points a level-up gives


class CharacterPage:
    MODES = {"No goal": "", "Up to": "to", "Level +": "level"}
    KEEP = "Keep them"

    def build_character(self, f):
        self.build_points(f)
        self.build_class(f)

    # ================================================================ ability points
    def build_points(self, f):
        c = t.Card(f, "Stat points", "Where the points of every level-up go. Goals are filled first, from the top; "
                   "what's left goes where you say below. It counts the stat without your equipment's bonus.")
        c.pack(fill="x")
        self.lbl_stats_read = t.label(c.side, "", 12, color=t.MIST)
        self.lbl_stats_read.pack()
        p = abilities.plan_of(self.s)
        self.v_stat_on = tk.BooleanVar(value=p["on"])
        t.switch(c.body, "Add points after a level-up", self.v_stat_on, self.changed).pack(anchor="w", pady=(2, 0))
        t.label(c.body, "Only while training. Get to 21 never adds any.", 12, color=t.MIST).pack(anchor="w", padx=46)
        g = t.clear_frame(c.body)
        g.pack(fill="x", pady=(10, 0))
        g.columnconfigure(1, weight=1)
        for i, (text, col) in enumerate((("STAT", 0), ("NOW", 1), ("GOAL", 2))):
            t.label(g, text, 11, True, t.MIST).grid(row=0, column=col, sticky="w", padx=(0, 16), columnspan=1 + (col == 2))
        self.stat_vars, self.lbl_now = {}, {}
        back = {v: k for k, v in self.MODES.items()}
        for i, k in enumerate(abilities.STATS, 1):
            mode, n = p["goals"].get(k, ("", 0))
            v_mode, v_n = tk.StringVar(value=back[mode]), tk.StringVar(value=f"{n}" if mode else "")
            self.stat_vars[k] = (v_mode, v_n)
            t.label(g, k, 14, True).grid(row=i, column=0, sticky="w", padx=(0, 16), pady=3)
            self.lbl_now[k] = t.label(g, "–", 14)
            self.lbl_now[k].grid(row=i, column=1, sticky="w")
            t.picker(g, v_mode, list(self.MODES), lambda _v, k=k: self.goal_picked(k), 104).grid(row=i, column=2)
            e = t.entry(g, v_n, 56, justify="center")
            e.grid(row=i, column=3, padx=(6, 0))
            v_n.trace_add("write", lambda *a: self.changed())
            v_n.entry = e
        t.label(g, "Everything else").grid(row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.v_rest = tk.StringVar(value=p["rest"] or self.KEEP)
        t.picker(g, self.v_rest, [*abilities.STATS, self.KEEP], lambda _v: self.changed(), 166).grid(
            row=5, column=2, columnspan=2, sticky="e", pady=(8, 0))
        self.lbl_next = t.wrapped(c.body, size=13, color=t.EMBER)
        self.lbl_next.pack(fill="x", pady=(10, 0))
        low = t.clear_frame(c.body)
        low.pack(fill="x", pady=(8, 0))
        t.label(low, "Stat window key").pack(side="left")
        self.v_stat_key = tk.StringVar(value=p["key"])
        t.KeyButton(low, self.v_stat_key, self.to_key, command=self.changed).pack(side="left", padx=8)
        self.btn_points = t.button(low, "Add points now", self.points_now)
        self.btn_points.pack(side="right")
        t.Tip(self.btn_points, "Opens the stat window in the game, spends the points you have by these goals and "
                               "closes it. Points can't be taken back.")
        self.goals_shown()

    def goal_picked(self, k):
        mode, n = self.stat_vars[k]
        if mode.get() == "Level +" and not n.get():
            n.set("0")
        self.goals_shown()
        self.changed()

    def goals_shown(self):
        """Number boxes only where there's a goal, the last numbers read, and what happens next."""
        for k, (mode, n) in self.stat_vars.items():
            n.entry.configure(state="normal" if mode.get() != "No goal" else "disabled")
        who = self.who.get("name")
        known = character.recall(who)
        have = known.get("stats") or {}
        for k, w in self.lbl_now.items():
            t.put(w, text=str(have[k]) if have.get(k) is not None else "–")
        t.put(self.lbl_stats_read, text=f"{who}, read {known['at']}" if have else "")
        self.lbl_next.configure(text=self.next_points(known, have))

    def next_points(self, known, have):
        s = {"stat_points": self.stat_settings()[0]}
        p = abilities.plan_of(s)
        words = abilities.describe(p)
        if not have or None in have.values():
            return f"Plan: {words}. The numbers show after the next time the stat window is read."
        level = self.who.get("level") or known.get("level")
        out = abilities.split(PER_LEVEL, have, p, level + 1 if level else None)
        gives = ", ".join(f"+{n} {k}" for k, n in out) or "nothing, all points kept"
        return f"Next level-up: {gives}. Plan: {words}."

    def stat_settings(self):
        """(settings "stat_points", what's wrong with it)"""
        goals, wrong = {}, None
        for k, (mode, n) in self.stat_vars.items():
            m = self.MODES[mode.get()]
            if m:
                try:
                    goals[k] = {"mode": m, "n": int(n.get())}
                except ValueError:
                    wrong = f"The goal for {k} must be a whole number."
        rest = self.v_rest.get()
        return {"on": bool(self.v_stat_on.get()), "key": self.v_stat_key.get(), "goals": goals,
                "rest": None if rest == self.KEEP else rest}, wrong

    def points_now(self):
        if self.driving() == "points":
            self.points_stop.set()
            return
        if not self.save_settings() or not self.free_to_drive():
            return
        self.points_stop = threading.Event()

        def run():
            c = None
            try:
                from controller import Controller
                c = Controller(keys=config.game_keys(self.s), stop_event=self.points_stop)
                f = c.vision.frame()
                abilities.spend(c, abilities.plan_of(self.s), print, level=character.read_level(f),
                                who=self.who.get("name"))
            except BaseException as e:
                self.stopped_by("stats", e)
            finally:
                if c is not None:
                    c.close()
                self.later(self.goals_shown)
        self.points_thread = threading.Thread(target=run, daemon=True)
        self.points_thread.start()

    # ================================================================ class and skills
    def build_class(self, f):
        import weapon_reach
        c = t.Card(f, "Class and skills")
        c.pack(fill="x", pady=(8, 0))
        rows = self.class_rows = t.Rows(c.body)
        self.v_profile = tk.StringVar(value=self.s.get("profile") or "swordsman")
        rows.add("Class", lambda p: t.picker(p, self.v_profile, list(config.PROFILES), lambda _v: self.switch_class()),
                 "Each class keeps its own attack range, skill and chair keys.")
        self._shown_profile = self.v_profile.get()
        self.v_weapon = tk.StringVar(value=self.s.get("weapon") or "auto")
        self.row_weapon = rows.add(
            "Weapon", lambda p: t.picker(p, self.v_weapon, ["auto"] + sorted(weapon_reach.kinds()),
                                         lambda _v: self.range_changed()),
            "Only its reach matters here, from the game's own data (Viking Sword = swordOL). auto: the shortest sword.")
        self.v_range, self.v_range_auto, self._own_range = tk.StringVar(), tk.BooleanVar(), None
        rows.add("Attack range", lambda p: t.Stepper(p, self.v_range, self.changed, step=5, low=10, unit="px"),
                 "How close a monster must be before it swings, in screen pixels from your middle to the monster's. "
                 "Too long: it swings at air. Too short: it walks right up to them and gets hit more.")
        self.sw_range = rows.wide(t.switch(c.body, "", self.v_range_auto, self.range_switched))
        self.lbl_range = rows.wide(t.wrapped(c.body, size=12, color=t.MIST), pady=(0, 6))
        self.v_range.trace_add("write", self.range_typed)
        self.prof_vars = {k: tk.StringVar() for k in ("skill", "chair", "aoe")}
        self.v_aoe_count, self.v_skill_only = tk.StringVar(), tk.BooleanVar()
        key = lambda name: lambda p: t.KeyButton(p, self.prof_vars[name], self.to_key, True, self.changed)
        rows.add("Attack skill", key("skill"), "No key: normal attacks only.")
        self.sw_skill_only = rows.wide(t.switch(c.body, "Use only the skill (rest when MP runs out)", self.v_skill_only,
                                                self.changed))
        rows.add("Group skill", key("aoe"), "A skill that hits several monsters (Slash Blast). Used when enough are "
                                           "bunched up next to you, on one side.")
        rows.add("... from this many monsters", lambda p: t.Stepper(p, self.v_aoe_count, self.changed, low=2, high=15))
        rows.add("Chair", key("chair"), "Sits on it while resting: HP comes back faster.")
        self.load_class_fields()

    # ---- attack range: the weapon's own, or a number (a class without a melee weapon: always a number)
    def weapon_range(self):
        """(px, the weapon it's from) for the weapon picked."""
        import weapon_reach
        from hunt import ATTACK_RANGE
        kind = weapon_reach.weapon_for(self.v_weapon.get(), self.v_profile.get())
        name = "shortest sword" if self.v_weapon.get() == "auto" else kind
        return weapon_reach.distance(kind) or ATTACK_RANGE, name

    def range_set(self):
        """The attack range as it's saved: "auto", px, or None if it isn't a number."""
        if self.v_range_auto.get() and self._shown_profile in config.MELEE:
            return "auto"
        try:
            return max(10.0, float(self.v_range.get()))
        except ValueError:
            return None

    def range_typed(self, *_):
        """Another number than the weapon's: it's yours now."""
        if self.v_range.get() != f"{self.weapon_range()[0]:g}":
            self.v_range_auto.set(False)
            self._own_range = self.v_range.get()
        self.range_shown()

    def range_switched(self):
        if not self.v_range_auto.get() and self._own_range:
            self.v_range.set(self._own_range)
        self.range_changed()

    def range_changed(self):
        if self.v_range_auto.get():
            self.v_range.set(f"{self.weapon_range()[0]:g}")
        self.range_shown()
        self.changed()

    def range_shown(self):
        melee, (px, name) = self.v_profile.get() in config.MELEE, self.weapon_range()
        rows = self.class_rows
        rows.show(self.row_weapon, melee)
        rows.show(self.sw_range, melee)
        rows.show(self.sw_skill_only, melee)          # (a mage always does)
        self.sw_range.configure(text=f"Use the weapon's reach ({name}: {px:g} px)")
        rows.show(self.lbl_range, not (melee and self.v_range_auto.get()))
        t.put(self.lbl_range, text="Your own distance is used, so the weapon above changes nothing." if melee else
              "Set it to how far your attack skill reaches. It's all this class uses: when MP runs out, it rests.")

    def load_class_fields(self):
        rng = config.range_of(self.s, self.v_profile.get())
        auto = rng == "auto"
        self._own_range = None
        self.v_range.set(f"{self.weapon_range()[0] if auto else float(rng):g}")
        self.v_range_auto.set(auto)
        self.range_shown()
        p = config.profile_opts(self.s, self.v_profile.get())
        for k, v in self.prof_vars.items():
            v.set(p.get(k, ""))
        self.v_aoe_count.set(str(p.get("aoe_count") or 4))
        self.v_skill_only.set(bool(p.get("skill_only")))
        self._shown_profile = self.v_profile.get()

    def class_fields(self):
        return {**{k: v.get().strip().lower() for k, v in self.prof_vars.items()},
                "aoe_count": self.v_aoe_count.get().strip(), "skill_only": bool(self.v_skill_only.get()),
                "range": self.range_set()}

    def switch_class(self):
        old = self.s.setdefault("profiles", {})[self._shown_profile] = self.class_fields()
        self.s["attack_range"] = old["range"]
        config.use_class(self.s, self.v_profile.get())
        self.load_class_fields()
        self.changed()
