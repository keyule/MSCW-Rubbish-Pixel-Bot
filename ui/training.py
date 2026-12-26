"""Training: where (the plan of maps, how long on each), how it goes round a map, and what to
fight there."""
import threading
import time
import tkinter as tk

import session
from ui import config
from ui import theme as t

WZ_COL = "#b9a7ff"     # an ordinary map on the graph
TOWNS = {"Henesys", "Ellinia", "Perion", "Kerning City", "Lith Harbor", "Sleepywood", "Nautilus Harbor",
         "Amherst", "Southperry"}


class TrainingPage:
    def build_training(self, f):
        bar = t.segmented(f, ["Maps", "Floors", "Monsters"], self.show_training)
        bar.pack(anchor="w", pady=(0, 8))
        self.train_bar = bar
        self.train_tabs = {}
        for name, build in (("Maps", self.build_maps), ("Floors", self.build_rotation), ("Monsters", self.build_mobs)):
            p = self.train_tabs[name] = t.clear_frame(f)
            build(p)
        self.show_training("Maps")

    def show_training(self, name):
        self.train_bar.set(name)
        for k, p in self.train_tabs.items():
            if k == name:
                p.pack(fill="both", expand=True)
            else:
                p.pack_forget()

    # ================================================================ maps
    def build_maps(self, f):
        self.plan_card = t.Card(f, "Training plan", "What Start does. No map here: it trains where the character "
                                "stands. One map: it walks there and stays. Several: it goes from map to map, back "
                                "and forth, starting at the nearest.")
        self.plan_card.pack(fill="x")
        self.btn_plan_clear = t.button(self.plan_card.side, "Clear plan", self.plan_clear, "ghost", height=24)
        self.plan_rows = t.clear_frame(self.plan_card.body)
        self.plan_rows.pack(fill="x")
        self.plan_foot = t.clear_frame(self.plan_card.body)
        self.v_vary = tk.StringVar(value=f"{self.s.get('hunt_vary_min', session.VARY):g}")
        line = t.clear_frame(self.plan_foot)
        line.pack(fill="x", pady=(6, 0))
        t.label(line, "Vary each turn by ±").pack(side="left")
        t.Stepper(line, self.v_vary, self.plan_save, step=1, high=30, unit="min", width=40).pack(side="left", padx=8)
        t.info(line, "Every turn is a little longer or shorter than set, so it never leaves on the same minute. "
                     "± 2 means 1 to 2 minutes more or less, picked at random each time. 0: always the same.").pack(side="left")
        t.label(self.plan_foot, "Going from map to map it always clears every floor.", 12, color=t.MIST).pack(
            anchor="w", pady=(4, 0))
        self.plan_vars = {}

        add = t.Card(f, "Find a map")
        add.pack(fill="both", expand=True, pady=(8, 0))
        self.btn_go = t.button(add.side, "Walk there now", self.toggle_travel, height=26)
        self.btn_go.pack(side="right")
        t.Tip(self.btn_go, "Only walks to the picked map - no training.")
        self.btn_add = t.button(add.side, "Add to plan", self.plan_add, height=26)
        self.btn_add.pack(side="right", padx=6)
        body = add.body
        body.columnconfigure(0, weight=2, uniform="find")
        body.columnconfigure(1, weight=3, uniform="find")
        body.rowconfigure(1, weight=1)
        self.v_tsearch = tk.StringVar()
        e = t.entry(body, None, placeholder_text="Name or area…", placeholder_text_color=t.MIST)
        e.grid(row=0, column=0, sticky="ew")
        e.bind("<KeyRelease>", lambda _e: self.v_tsearch.set(e.get()))     # (a bound entry shows no hint)
        self.v_tsearch.trace_add("write", lambda *a: self.fill_travel_list())
        self.lbl_travel = t.label(body, "", 12, color=t.MIST, anchor="w", justify="left", width=1)
        self.lbl_travel.grid(row=0, column=1, sticky="ew", padx=(10, 0))
        lf = t.clear_frame(body)
        lf.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        self.travel_list = t.listbox(lf, height=6, width=10)
        t.scroll(lf, self.travel_list)
        self.travel_list.bind("<<ListboxSelect>>", self.on_travel_pick)
        self.travel_list.bind("<Double-Button-1>", lambda e: self.plan_add())
        self.travel_cv = tk.Canvas(body, bg=t.VOID, highlightthickness=1, highlightbackground=t.BORDER, width=200, height=120)
        self.travel_cv.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(6, 0))
        # drag with either button to pan (it moves the drawing's offset, so it works at any
        # zoom); a left click that doesn't drag picks a map
        for b in ("1", "3"):
            self.travel_cv.bind(f"<ButtonPress-{b}>", self.travel_press)
            self.travel_cv.bind(f"<B{b}-Motion>", self.travel_drag)
        self.travel_cv.bind("<ButtonRelease-1>", self.travel_release)
        self.travel_cv.bind("<MouseWheel>", self.travel_zoom)
        self.travel_cv.bind("<Configure>", self.travel_resized)
        self.travel_here = getattr(self, "travel_here", None)
        self.travel_dest = None
        self.travel_zoomf = 0.75
        self.travel_rows = []
        self._tidx, self._tpos, self._tedges = {}, {}, []
        self._tfitted = self._tuser_view = False
        try:
            import travel
            import wzmaps
            self._tidx, self._tpos, self._tedges = wzmaps.index(), travel.layout(), travel.edges()
            self.fill_travel_list()
        except Exception as e:
            self.lbl_travel.configure(text=f"No map data: {e} (python bot/wzmaps.py export)")
        self.show_plan()

    # ---- the plan
    def show_plan(self):
        """The plan's rows, built again when maps come, go or move."""
        plan = session.hunt_plan(self.s)
        for w in self.plan_rows.winfo_children():
            w.destroy()
        self.plan_vars = {}
        if plan:
            self.btn_plan_clear.pack(side="right")
        else:
            self.btn_plan_clear.pack_forget()
            t.label(self.plan_rows, "Trains right where the character stands.").pack(anchor="w")
            t.label(self.plan_rows, "To train somewhere else, pick a map below and press Add to plan.", 12,
                    color=t.MIST).pack(anchor="w")
        for i, mid in enumerate(plan):
            row = t.clear_frame(self.plan_rows)
            row.pack(fill="x", pady=2)
            row.columnconfigure(1, weight=1)
            t.label(row, str(i + 1), 13, True, t.SPARK, width=20, anchor="w").grid(row=0, column=0)
            v = self._tidx.get(str(mid), {})
            where = t.clear_frame(row)
            where.grid(row=0, column=1, sticky="ew")
            t.label(where, v.get("name") or str(mid)).pack(side="left")
            t.label(where, v.get("street") or "", 12, color=t.MIST, anchor="w", width=1).pack(
                side="left", fill="x", expand=True, padx=(8, 0))
            if len(plan) > 1:
                var = self.plan_vars[str(mid)] = tk.StringVar(value=f"{session.minutes_on(self.s, mid):g}")
                t.Stepper(row, var, self.plan_save, step=1, low=1, unit="min").grid(row=0, column=2, padx=(8, 6))
            else:
                t.label(row, "stays here", 12, color=t.MIST).grid(row=0, column=2, padx=8)
            for c, (ic, text, go, ok) in enumerate((
                    ("up", "↑", lambda i=i: self.plan_move(i, -1), i > 0),
                    ("down", "↓", lambda i=i: self.plan_move(i, 1), i < len(plan) - 1),
                    ("remove", "✕", lambda i=i: self.plan_remove(i), True))):
                if len(plan) == 1 and ic != "remove":
                    continue
                im = t.icon(ic, 11, t.FG if ok else t.DIM)
                t.button(row, "" if im else text, go, "ghost", width=26, height=26, image=im,
                         state="normal" if ok else "disabled").grid(row=0, column=3 + c)
        if len(plan) > 1:
            self.plan_foot.pack(fill="x")
        else:
            self.plan_foot.pack_forget()
        if hasattr(self, "rot_note"):
            self.rot_several()
        self.refresh_header()

    def plan_save(self):
        """The minutes typed, checked and saved."""
        mins = dict(self.s.get("hunt_minutes") or {})
        for mid, v in self.plan_vars.items():
            try:
                mins[mid] = min(600.0, max(1.0, float(v.get())))
            except ValueError:
                pass
            v.set(f"{mins.get(mid, session.minutes_on(self.s, mid)):g}")
        try:
            self.s["hunt_vary_min"] = min(30.0, max(0.0, float(self.v_vary.get() or 0)))
        except ValueError:
            pass
        self.v_vary.set(f"{self.s.get('hunt_vary_min', session.VARY):g}")
        self.s["hunt_minutes"] = mins
        self.store()

    def plan_set(self, plan):
        self.plan_save()
        self.s["hunt_plan"], self.s["hunt_map"] = plan, ""           # ("hunt_map": the old single-map setting)
        self.store()
        if self.driving() == "train":
            self.say("Saved. The new plan starts with the next Start.")
        self.show_plan()

    def plan_add(self):
        plan = session.hunt_plan(self.s)
        if not self.travel_dest:
            self.say("Pick a map in the list or on the graph first.", error=True)
        elif self.travel_dest in plan:
            self.say("That map is in the plan already.", error=True)
        else:
            self.plan_set(plan + [self.travel_dest])

    def plan_remove(self, i):
        plan = session.hunt_plan(self.s)
        self.plan_set(plan[:i] + plan[i + 1:])

    def plan_move(self, i, d):
        plan = session.hunt_plan(self.s)
        plan[i], plan[i + d] = plan[i + d], plan[i]
        self.plan_set(plan)

    def plan_clear(self):
        self.plan_set([])

    # ---- walking to a map
    def toggle_travel(self, dest=None):
        if self.driving() == "travel":
            self.travel_stop.set()
            print("[travel] stopping")
            return
        dest = dest or self.travel_dest
        if not dest:
            self.say("Pick a map in the list or on the graph first.", error=True)
            return
        if not self.free_to_drive():
            return
        self.travel_stop = threading.Event()
        self.travel_thread = threading.Thread(target=self.run_travel, args=(dest,), daemon=True)
        self.travel_thread.start()

    def run_travel(self, dest):
        c = None
        try:
            import travel
            from controller import Controller
            c = Controller(keys=config.game_keys(self.s), stop_event=self.travel_stop)
            ok = travel.travel(dest, c=c, log=print, stop_event=self.travel_stop,
                               on_map=lambda mid: self.later(lambda: self.set_travel_here(mid)))
            print(f"[travel] {'arrived' if ok else 'stopped'}")
        except BaseException as e:
            self.stopped_by("travel", e)
        finally:
            if c is not None:
                c.close()

    def set_travel_here(self, mid):
        if mid != self.travel_here:
            self.travel_here = mid
            self.fill_travel_list()
            self.draw_travel()

    # ---- the list and the graph of maps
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
        for h, name, _street, _mid in rows:
            far = "you are here" if h == 0 else f"{h} portal{'s' if h != 1 else ''}" if h < 999 else \
                "no route" if self.travel_here else ""
            self.travel_list.insert("end", f" {name}" + (f"   ·  {far}" if far else ""))
            if h == 999 and self.travel_here:
                self.travel_list.itemconfig("end", fg=t.DIM)

    def on_travel_pick(self, _e=None):
        sel = self.travel_list.curselection()
        if sel:
            self.pick_travel(self.travel_rows[sel[0]][3])

    def pick_travel(self, mid):
        import travel
        self.travel_dest = mid
        v = self._tidx.get(mid, {})
        name = v.get("name", mid)
        steps = travel.plan(self.travel_here, mid) if self.travel_here else None
        if not self.travel_here:
            txt = f"{name} · {v.get('street', '')}"
        elif steps is None:
            txt = f"{name}: no portal route (ship, taxi or one-way)"
        elif not steps:
            txt = f"You're on {name}"
        else:
            txt = f"{name} · {len(steps)} portal{'s' if len(steps) != 1 else ''} away"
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
        if cw < 100 or ch < 60:
            return False
        xs = [p[0] for p in self._tpos.values()]
        ys = [p[1] for p in self._tpos.values()]
        z = min((cw - 70) / max(1, max(xs) - min(xs)), (ch - 40) / max(1, max(ys) - min(ys)))
        self.travel_zoomf = z
        self._tofs = (20 - min(xs) * z, 20 - min(ys) * z)
        return True

    def draw_travel(self):
        cv = self.travel_cv
        cv.delete("all")
        if not self._tpos:
            return
        if not self._tfitted:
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
                cv.create_line(*self.travel_xy(a), *self.travel_xy(b), fill=t.SPARK if hot else "#3a3a3a",
                               width=2 if hot else 1)
        for mid in self._tpos:
            x, y = self.travel_xy(mid)
            name = self._tidx.get(mid, {}).get("name", "")
            if mid == self.travel_here:
                col, r = t.GREEN, 5
            elif mid == self.travel_dest:
                col, r = t.PINK, 5
            elif mid in path:
                col, r = t.SPARK, 3
            elif name in TOWNS:
                col, r = t.YELLOW, 3
            else:
                col, r = WZ_COL, 1.5
            cv.create_oval(x - r, y - r, x + r, y + r, fill=col, outline="", tags=("node", mid))
            if mid in (self.travel_here, self.travel_dest) or name in TOWNS:
                cv.create_text(x + 5, y - 5, text=name, fill=col, anchor="w", font=(t.FACE, 7))

    def travel_resized(self, e):
        size = (e.width, e.height)
        if size != getattr(self, "_tcv_size", None):       # (not on every re-layout: keeps the zoom)
            self._tcv_size = size
            if not self._tuser_view:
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
        z0 = self.travel_zoomf
        z1 = min(6.0, max(0.05, z0 * (1.15 if e.delta > 0 else 1 / 1.15)))
        ox, oy = getattr(self, "_tofs", (40, 40))
        # zoom about the mouse pointer
        self._tofs = (e.x - (e.x - ox) * z1 / z0, e.y - (e.y - oy) * z1 / z0)
        self.travel_zoomf = z1
        self._tfitted = self._tuser_view = True
        self.draw_travel()

    def travel_click(self, e):
        if not self._tpos:
            return
        far = lambda m: (self.travel_xy(m)[0] - e.x) ** 2 + (self.travel_xy(m)[1] - e.y) ** 2
        best = min(self._tpos, key=far)
        if far(best) <= 12 ** 2:
            self.pick_travel(best)
            self.travel_list.selection_clear(0, "end")
            for i, row in enumerate(self.travel_rows):
                if row[3] == best:
                    self.travel_list.selection_set(i)
                    self.travel_list.see(i)
                    break

    # ================================================================ floors
    ROT_STYLES = {"Rotate fast": "fast", "Clear each floor": "clear", "Stay on chosen floors": "stay", "Off": "off"}
    ROT_TIPS = {
        "fast": "Moves on as soon as a floor looks empty, and on the way fights only what's in the way. Best where "
                "monsters are weak.",
        "clear": "Fights every monster it meets and walks each floor to the end before moving on. Fewer hits from "
                 "monsters left behind.",
        "stay": "Fights only on the floors you click below, in that order. Moves on 1 second after the last kill, or "
                "after 45 seconds. None clicked: the floor it starts on. Knocked off, it fights its way back.",
        "off": "No rounds: goes wherever it sees monsters.",
    }
    ROT_FOLLOW = "The map the bot is on"

    def build_rotation(self, f):
        top = t.Card(f, "How it goes round a map")
        top.pack(fill="x")
        self.rot_note = t.wrapped(top.body, "Your plan has several maps, so it always clears each floor. This "
                                            "choice is for training on one map.", color=t.EMBER)
        now = "off" if not self.s.get("rotation", True) else (self.s.get("rotation_style") or "fast")
        back = {v: k for k, v in self.ROT_STYLES.items()}
        self.rot_bar = t.segmented(top.body, list(self.ROT_STYLES), lambda n: self.set_rotation(self.ROT_STYLES[n]),
                                   back.get(now, "Rotate fast"))
        self.rot_bar.pack(anchor="w")
        self.rot_desc = t.wrapped(top.body)
        self.rot_desc.pack(fill="x", pady=(6, 0))

        pick = t.Card(f, "Floors", "Click a floor to stay on it; click it again to leave it out. The numbers are the "
                                   "order it walks them in.")
        pick.pack(fill="both", expand=True, pady=(8, 0))
        self.v_rot_map = tk.StringVar(value=self.ROT_FOLLOW)
        self._rot_maps = {}
        self.rot_map_cb = t.picker(pick.side, self.v_rot_map, [self.ROT_FOLLOW], lambda v: self.rot_pick_map(), 200)
        self.rot_map_cb.pack(side="right")
        self.rot_map_cb.bind("<Enter>", lambda e: self.rot_fill_maps(), add="+")
        self.rot_cv = tk.Canvas(pick.body, bg=t.VOID, highlightthickness=1, highlightbackground=t.BORDER,
                                width=200, height=160, cursor="hand2")
        self.rot_cv.pack(fill="both", expand=True)
        self.rot_cv.bind("<Button-1>", self.rot_click)
        self.rot_cv.bind("<Motion>", self.rot_hover)
        self.rot_cv.bind("<Leave>", lambda e: self.rot_hover(None))
        self.rot_cv.bind("<Configure>", lambda e: self.draw_rotation())
        low = t.clear_frame(pick.body)
        low.pack(fill="x", pady=(6, 0))
        t.button(low, "Clear floors", self.rot_clear, "ghost", height=26).pack(side="right")
        self.rot_list = t.label(low, "", 12, color=t.MIST, anchor="w", width=1)
        self.rot_list.pack(side="left", fill="x", expand=True)
        self.rot_map = None            # floorpick data for the map shown
        self.rot_hover_id = None
        self._rot_loading = None
        self.rot_several()
        self.rot_update_desc()

    def rot_several(self):
        """The plan has several maps: the choice here waits for one map."""
        if session.several(self.s):
            self.rot_note.pack(fill="x", pady=(0, 6), before=self.rot_bar)
        else:
            self.rot_note.pack_forget()

    def _rot_style(self):
        return self.ROT_STYLES[self.rot_bar.get()]

    def rot_update_desc(self):
        style = self._rot_style()
        self.rot_desc.configure(text=self.ROT_TIPS[style])
        d = self.rot_map
        picked = (self.s.get("stay_floors") or {}).get(d["key"], []) if d else []
        if d is None:
            txt = "Shows the map once the bot has been on it."
        elif not picked:
            txt = "No floor chosen: it stays on the one it starts on." if style == "stay" else "No floor chosen."
        else:
            txt = "Chosen: " + ", ".join(self._rot_span(d, i) for i in picked)
            if style != "stay":
                txt += "  (used with Stay on chosen floors)"
        self.rot_list.configure(text=txt)

    def _rot_span(self, d, fid):
        g = sorted(i for i in d["groups"].get(fid, [fid]) if i in d["floors"])
        return " + ".join(str(i) for i in g) if g else "?"

    def rot_fill_maps(self):
        import floorpick
        self._rot_maps = {}
        for key, mid, name in floorpick.known_maps():
            self._rot_maps[name if name not in self._rot_maps else f"{name} ({key})"] = (key, mid)
        self.rot_map_cb.configure(values=[self.ROT_FOLLOW] + list(self._rot_maps))

    def rot_pick_map(self):
        choice = self.v_rot_map.get()
        if choice == self.ROT_FOLLOW:
            live = (self.map_state or {}).get("live") or {}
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
                print(f"[floors] couldn't load the map: {e}")
                d = None
            self.later(lambda: self._rot_loaded(d))
        threading.Thread(target=work, daemon=True).start()

    def _rot_loaded(self, d):
        self._rot_loading = None
        if d is not None:
            self.rot_map = d
        self.rot_update_desc()
        self.draw_rotation()

    def save_rotation_settings(self):
        self.store()
        if self.hunter is not None:
            config._apply_rotation(self.hunter, self.s)
        self.rot_update_desc()
        self.draw_rotation()

    def set_rotation(self, style):
        self.s["rotation"] = style != "off"
        if style != "off":
            self.s["rotation_style"] = style
        name = next(k for k, v in self.ROT_STYLES.items() if v == style)
        if self.rot_bar.get() != name:
            self.rot_bar.set(name)
        print(f"[app] floors: {name.lower()}")
        self.save_rotation_settings()

    def rot_clear(self):
        if self.rot_map:
            (self.s.setdefault("stay_floors", {})).pop(self.rot_map["key"], None)
            self.save_rotation_settings()

    def refresh_rotation(self):
        """Called with the map poll: (re)load the picker when the bot's map changes."""
        live = (self.map_state or {}).get("live") or {}
        key, wz = live.get("key"), live.get("wz_id")
        if key and wz:
            try:
                import floorpick
                floorpick.remember(key, wz)
            except OSError:
                pass
        cur = self.rot_map
        if self.v_rot_map.get() == self.ROT_FOLLOW and key and wz and (cur is None or cur["key"] != key):
            self._rot_load(key, wz)
        else:
            self.draw_rotation(player_only=True)

    def _rot_xf(self):
        d = self.rot_map
        w, h = max(50, self.rot_cv.winfo_width()), max(50, self.rot_cv.winfo_height())
        x0, y0, x1, y1 = d["bounds"]
        pad = 16
        k = min((w - 2 * pad) / max(1, x1 - x0), (h - 2 * pad - 30) / max(1, y1 - y0))
        ox = (w - (x1 - x0) * k) / 2 - x0 * k
        oy = (h - 14 - (y1 - y0) * k) / 2 - y0 * k + 8
        return lambda x, y: (x * k + ox, y * k + oy), k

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
                    k1 = 0 if sx1 == sx0 else min(1, max(0, (ev.x - sx0) / (sx1 - sx0)))
                    dy = ev.y - (sy0 + (sy1 - sy0) * k1)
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
                print("[floors] note: no monsters spawn on that floor (only ones walking over)")
            picked.append(min(g, key=lambda i: d["floors"][i]["x0"]))
        fl = self.s.setdefault("stay_floors", {})
        if picked:
            fl[d["key"]] = picked
        else:
            fl.pop(d["key"], None)
        if picked and self._rot_style() != "stay":
            self.set_rotation("stay")             # picking floors means: fight there
        else:
            self.save_rotation_settings()

    def draw_rotation(self, player_only=False):
        cv, d = self.rot_cv, self.rot_map
        if d is None:
            cv.delete("all")
            cv.create_text(cv.winfo_width() / 2, cv.winfo_height() / 2, fill=t.MIST,
                           text="No map yet: start the bot once on the map you want to set up.",
                           font=(t.FACE, 9))
            return
        xf, k = self._rot_xf()
        if not player_only:
            cv.delete("all")
            w, h = cv.winfo_width(), cv.winfo_height()
            cv.create_text(8, 6, anchor="nw", fill="#cfd3dc", font=(t.FACE, 9, "bold"),
                           text=d["name"])
            if d.get("street"):
                cv.create_text(8, 21, anchor="nw", fill=t.MIST, font=(t.FACE, 7), text=d["street"])
            picked = (self.s.get("stay_floors") or {}).get(d["key"], [])
            order = {}
            for n, i in enumerate(picked):
                for j in d["groups"].get(i, [i]):
                    order[j] = n + 1
            # ropes and ladders behind the floors
            for r in d["ropes"]:
                (x, y0), (_, b) = xf(r["x"], r["top"]), xf(r["x"], r["bottom"])
                if r.get("ladder"):
                    cv.create_line(x - 3, y0, x - 3, b, fill="#a68a2c", width=1)
                    cv.create_line(x + 3, y0, x + 3, b, fill="#a68a2c", width=1)
                    for yy in range(int(y0) + 3, int(b), 5):
                        cv.create_line(x - 3, yy, x + 3, yy, fill="#a68a2c")
                else:
                    cv.create_line(x, y0, x, b, fill="#c9a43a", width=2, dash=(3, 2))
            slab = max(5, min(12, 10 * k * 3))
            for fid, f in d["floors"].items():
                pts = [xf(x, y) for x, y in f["prof"]]
                g = d["groups"].get(fid, frozenset([fid]))
                chosen = fid in order
                hover = self.rot_hover_id is not None and fid in self.rot_hover_id
                busy = f["spawns"] > 0 or any(d["floors"].get(i, {}).get("spawns") for i in g)
                top = t.SPARK if chosen else ("#d7dcff" if hover else ("#8b93a7" if busy else "#4a4f5c"))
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
                    cv.create_oval(x - 8, y - 20, x + 8, y - 4, fill=t.SPARK, outline="")
                    cv.create_text(x, y - 12, text=str(order[fid]), fill="#1a1a1a",
                                   font=(t.FACE, 8, "bold"))
            for s in d["spawns"]:
                x, y = xf(s["x"], s["y"])
                cv.create_oval(x - 2, y - 5, x + 2, y - 1, fill=t.RED, outline="")
            for p in d["portals"]:
                x, y = xf(p["x"], p["y"])
                cv.create_oval(x - 5, y - 12, x + 5, y - 2, outline="#5ce0ff", width=2)
            items = [(t.SPARK, "chosen"), ("#8b93a7", "floor"), ("#4a4f5c", "no spawns"),
                     ("#c9a43a", "rope"), (t.RED, "spawn"), ("#5ce0ff", "portal"), (t.PINK, "you")]
            x = 8
            for col, txt in items:
                cv.create_rectangle(x, h - 12, x + 9, h - 6, fill=col, outline="")
                tx = cv.create_text(x + 12, h - 9, text=txt, anchor="w", fill=t.MIST, font=(t.FACE, 7))
                x = cv.bbox(tx)[2] + 10
        cv.delete("player")
        live = (self.map_state or {}).get("live") or {}
        tf = d.get("tf")
        if tf is not None and live.get("key") == d["key"] and live.get("pos") and \
                time.time() - live.get("time", 0) < 30:
            mx, my = live["pos"]
            wx = tf.world_x(mx)
            wy = (my + (live.get("dot_offset") or 0) - tf.oy) * tf.k - tf.cy
            x, y = xf(wx, wy)
            cv.create_oval(x - 6, y - 14, x + 6, y - 2, outline=t.PINK, width=2, tags="player")
            cv.create_oval(x - 2, y - 10, x + 2, y - 6, fill=t.PINK, outline="", tags="player")

    # ================================================================ monsters
    MOB_CHOICES = {"Skill": "skill", "Attack": "attack", "Skip": "skip"}

    def build_mobs(self, f):
        """The monsters of the map the bot is on (game data), each set to Skill / Attack /
        Skip. Saved per monster (settings "mob_rules"), so a choice holds on every map."""
        c = t.Card(f, "What to fight", "Skill: the skill key while there's MP (else a plain attack). Attack: plain "
                   "attacks only - saves MP on weak monsters. Skip: never fought or chased. Applies right away; kept "
                   "per monster, on every map.")
        c.pack(fill="x")
        self.mobs_title = t.label(c.side, "", 12, color=t.MIST)
        self.mobs_title.pack()
        self.mobs_rows = t.clear_frame(c.body)
        self.mobs_rows.pack(fill="x")
        self._mobs_map = -1
        self.refresh_mobs(None)

    def refresh_mobs(self, mid):
        """Rebuild the list when the map changes."""
        if mid == self._mobs_map:
            return
        self._mobs_map = mid
        for w in self.mobs_rows.winfo_children():
            w.destroy()
        try:
            import wzmaps
            m = wzmaps.load(mid) if mid is not None else None
        except Exception:
            m = None
        self.mobs_title.configure(text=(m or {}).get("name") or "")
        counts = {}
        for sp in (m or {}).get("spawns") or []:
            if sp.get("name"):
                counts[sp["name"]] = counts.get(sp["name"], 0) + 1
        if not counts:
            t.label(self.mobs_rows, "Monsters of the map the bot is on show up here." if not m else
                    "No monsters live on this map.", 12, color=t.MIST).pack(anchor="w")
            return
        from hunt import mob_key
        rules = self.s.setdefault("mob_rules", {})
        back = {v: k for k, v in self.MOB_CHOICES.items()}
        rows = t.Rows(self.mobs_rows)
        for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            key = mob_key(name)
            rows.add(f"{name}   ({n} on the map)", lambda p, key=key, name=name: t.segmented(
                p, list(self.MOB_CHOICES), lambda c, k=key, nm=name: self.set_mob_rule(k, c, nm),
                back.get(rules.get(key, "skill"), "Skill")))

    def set_mob_rule(self, key, choice, name):
        rule = self.MOB_CHOICES.get(choice, "skill")
        rules = self.s.setdefault("mob_rules", {})
        if rule == "skill":
            rules.pop(key, None)                   # (the default)
        else:
            rules[key] = rule
        self.store()
        if self.hunter is not None:
            self.hunter.mob_rules = dict(rules)
        print(f"[app] {name}: {choice.lower()}")
