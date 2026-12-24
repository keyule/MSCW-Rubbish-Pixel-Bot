"""Advanced: the map the bot learned (and your corrections), fixing what it sees, and tools."""
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from ui import config
from ui import theme as t

ROOT = config.ROOT
WZ_COL = "#b9a7ff"     # floors known from the game data, not stood on yet
ORANGE, GREY = "#ffa94d", "#a0a4ab"


class AdvancedPage:
    def build_advanced(self, f):
        self.adv_bar = t.segmented(f, ["Learned map", "Fix detections", "Tools"], self.show_advanced)
        self.adv_bar.pack(anchor="w", pady=(0, 8))
        self.adv_tabs = {}
        for name, build in (("Learned map", self.build_map), ("Fix detections", self.build_learn), ("Tools", self.build_tools)):
            p = self.adv_tabs[name] = t.clear_frame(f)
            build(p)
        self.show_advanced("Learned map")

    def show_advanced(self, name):
        self.adv_bar.set(name)
        for k, p in self.adv_tabs.items():
            if k == name:
                p.pack(fill="both", expand=True)
            else:
                p.pack_forget()

    # ================================================================ tools
    def build_tools(self, f):
        c = t.Card(f, "Learn while I play", "The minimap misses some floors (leafy branches in Ellinia). Play "
                   "yourself and stand still for a moment on each floor the bot should know. It presses nothing.")
        c.pack(fill="x")
        self.btn_learn = t.button(c.side, "Start", self.toggle_learn, height=26)
        self.btn_learn.pack()
        t.label(c.body, "You play, the bot watches and learns the floors you stand on.", 12, color=t.MIST).pack(anchor="w")

        c = t.Card(f, "Record a minute")
        c.pack(fill="x", pady=8)
        self.btn_rec = t.button(c.side, "Record", self.toggle_record, height=26)
        self.btn_rec.pack()
        t.label(c.body, "Films the game window into the recordings folder.", 12, color=t.MIST).pack(anchor="w")

        c = t.Card(f, "Fine tuning")
        c.pack(fill="x")
        r = t.Rows(c.body)
        from hunt import newest_models
        self.v_model = tk.StringVar(value=self.s["model"])
        r.add("Monster detector", lambda p: t.picker(p, self.v_model, ["auto"] + newest_models(ROOT / "runs/detect/runs"),
                                                     lambda _v: self.changed()),
              "The model it sees with. auto: the newest trained one. Used from the next start.")

    def toggle_learn(self):
        """You move the character; the bot only watches the minimap dot and learns every floor
        you stand or walk on. No keys are pressed."""
        if self.driving() == "learn":
            self.learn_stop.set()
            return
        if not self.free_to_drive():
            return
        self.learn_stop = threading.Event()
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
                  f"floor the bot should know ({known} known so far). Press Stop when done.")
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
        except BaseException as e:
            self.stopped_by("learn", e)
        finally:
            if c is not None:
                c.close()

    def toggle_record(self):
        """Save a 1-minute .mp4 of the game window to recordings/ (press again to stop early)."""
        if self.rec_stop is not None:
            self.rec_stop.set()
            return
        from record_clip import record
        self.rec_stop = threading.Event()

        def say(line):
            self.q.put((time.strftime("%H:%M:%S"), f"[app] {line}"))

        def run():
            try:
                record(60, 30, stop=self.rec_stop, log=say)
            except Exception as e:
                say(f"recording failed: {e}")
            finally:
                self.rec_stop = None
        threading.Thread(target=run, daemon=True).start()

    # ================================================================ fixing detections
    def build_learn(self, f):
        """Check frames the detector got wrong and fix its boxes (learn_ui.py)."""
        c = t.Card(f, "Fix detections", "Pictures where the bot mistook something for a monster, or missed one. Fixing "
                                        "them teaches the next model.", pad=10)
        c.pack(fill="both", expand=True)
        try:
            from learn_ui import LearnPanel
            holder = ttk.Frame(c.body)
            holder.pack(fill="both", expand=True)
            self.learn = LearnPanel(holder, model_name=lambda: self.s.get("model", "auto"),
                                    colours={"BG": t.VOID, "PANEL": t.CARBON, "FG": t.FG, "MUTED": t.MIST})
            self.learn.frame.pack(fill="both", expand=True)
        except Exception as e:
            print(f"[app] the detections page couldn't load: {e}")

    # ================================================================ the learned map
    def build_map(self, f):
        self.map_state = getattr(self, "map_state", None)
        self.map_sel = {"a": None, "b": None, "rope": None, "portal": None}
        self.map_scale = 3
        c = t.Card(f, "Learned map", "What the bot knows about this map. Click a floor, rope or portal to correct it "
                   "or go there. Shift-click a second floor to see the moves between the two.", pad=10)
        c.pack(fill="both", expand=True)
        wrap = ttk.Frame(c.body)
        wrap.pack(fill="both", expand=True)
        self.map_cv = tk.Canvas(wrap, bg="#000", highlightthickness=0, width=200, height=160)
        xs = ttk.Scrollbar(wrap, orient="horizontal", command=self.map_cv.xview)
        ys = ttk.Scrollbar(wrap, orient="vertical", command=self.map_cv.yview)
        self.map_cv.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        self.map_cv.pack(side="left", fill="both", expand=True)
        self.map_cv.bind("<Button-1>", self.map_click)
        self.map_cv.bind("<Shift-Button-1>", lambda e: self.map_click(e, shift=True))
        legend = t.clear_frame(c.body)
        legend.pack(fill="x", pady=(6, 0))
        for i, (col, text) in enumerate((
                (WZ_COL, "floor (game data)"), (t.GREEN, "stood on"), (GREY, "a guess"), (t.YELLOW, "rope / ladder"),
                (t.BLUE, "rest spot"), (ORANGE, "avoid"), (t.RED, "not real, spawn"), ("#3fe0ff", "portal"), (t.PINK, "target"))):
            t.label(legend, "■ " + text, 11, color=col).grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 18))
        self.map_info = t.label(c.body, self.MAP_HELP, 13, anchor="w", justify="left")
        self.map_info.pack(anchor="w", pady=(8, 0))
        self.map_btns = ttk.Frame(c.body)
        self.map_btns.pack(anchor="w", fill="x", pady=(4, 0))

    MAP_HELP = "Click a floor, rope or portal."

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
            cv.create_text(20, 20, text="No map learned yet - run the bot once on a map.", fill=t.MIST, anchor="nw")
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
            col = t.RED if dead else (t.YELLOW if r.get("verified") else
                                    "#6a6a6a" if r.get("doubted") else "#8a7a2a")
            wd = 5 if sel["rope"] and abs(sel["rope"]["x"] - r["x"]) < 0.01 else 3
            # game-data ropes: the rope itself (bottom/top are the floors it joins)
            rb, rt = r.get("rope_bottom", r["bottom"]), r.get("rope_top", r["top"])
            cv.create_line(r["x"] * S, (rb + D) * S, r["x"] * S, (rt + D) * S, fill=col, width=wd)
        for p in st["platforms"]:
            h = hints.get(str(p["id"]))
            col = t.RED if p.get("dead") else (WZ_COL if p.get("wz") else t.GREEN if p.get("confirmed") else
                                             "#3fe0ff" if p.get("source") == "seen" else GREY)
            col = t.BLUE if h == "safe" else ORANGE if h == "avoid" else col
            chosen = p["id"] in (sel["a"], sel["b"])
            steps = max(2, int(round(p["x1"] - p["x0"])))
            pts = []
            for i in range(steps + 1):
                x = p["x0"] + (p["x1"] - p["x0"]) * i / steps
                pts += [x * S, (self.lvl_at(p, x) + D) * S]
            cv.create_line(*pts, fill=col, width=6 if chosen else 3, dash=(6, 4) if p.get("dead") else None)
            cv.create_text(p["x0"] * S, (self.lvl_at(p, p["x0"]) + D) * S - 8, text=str(p["id"]), fill=col,
                           anchor="w", font=(t.FACE, 8))
        live = st.get("live") or {}
        self.draw_wz(cv, live, W, H, S)
        self.draw_lap(cv, live, S, D)
        if live.get("wz_id") is not None:
            cv.create_text(6, 6, anchor="nw", fill=WZ_COL, font=(t.FACE, 9),
                           text=f"game data: {live.get('wz_name')} (map {live['wz_id']:09d})")
        if live.get("target") is not None:
            aim = self.plat(live["target"])
            if aim:
                cv.create_rectangle(aim["x0"] * S - 5, (aim["level"] + D) * S - 12, aim["x1"] * S + 5,
                                    (aim["level"] + D) * S + 6, outline=t.PINK, width=2)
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
            cv.create_text(x, y, text=str(n), fill="white", font=(t.FACE, 8, "bold"))

    # ---- the game's map data on the map: portals, spawns, walls; travel ----------------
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
            cv.create_text(x, y - 18, text=f"\u2192 {name}", fill="#3fe0ff", font=(t.FACE, 8), anchor="s")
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
            side="left", padx=(0, 4))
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
                self.toggle_travel(mid)
            ttk.Button(self.map_btns, text=f"Go to {to.get('name', '?')}", command=go).pack(side="left")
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
            self.map_info.configure(text=self.MAP_HELP)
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
                      style="Panel.TLabel", font=(t.FACE, 8)).pack(side="left")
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
