"""Get to 21: a new character from the first map to level 21, one stage at a time (bot/get21.py)."""
import threading
import time
import tkinter as tk

from ui import config, widgets
from ui import theme as t


JOBS = {"warrior": "Warrior", "mage": "Mage"}        # get21.JOBS, as shown


class Get21Page:
    def build_get21(self, f):
        """Its keys, potions, skill and what to hit come from the profile named
        get21.PROFILE_NAME (else the active one); they're re-read mid-run."""
        try:
            import get21
            self.g21 = get21
        except Exception as e:
            self.g21 = None
            t.label(f, f"Get to 21 couldn't load: {e}", color=t.RED).pack(anchor="w")
            return
        c = t.Card(f, "Get to 21", "It works out where the character is and carries on from that stage, so you can "
                   "stop and start it anywhere. What's done is remembered per character.")
        c.pack(fill="x")
        t.wrapped(c.body, "Takes a new character through quests, training and travel, from the first map to level 21.",
                  13).pack(fill="x")
        row = t.clear_frame(c.body)
        row.pack(fill="x", pady=(10, 0))
        self.v_g21_job = tk.StringVar(value=JOBS.get(self.g21.load_job(), "Pick one"))
        t.Rows(row).add("First job", lambda p: t.picker(p, self.v_g21_job, list(JOBS.values()), self.pick_g21_job),
                        "At level 10, after Lith Harbor. Warrior: taxi to Perion, Dances with Balrog. Mage: taxi to "
                        "Ellinia, up to Grendel the Really Old. The game doesn't let you change it later. With none "
                        "picked it stops in Lith Harbor.")
        self.g21_bar = widgets.Progress(c.body, fg_color=t.BORDER, progress_color=t.SPARK)
        self.g21_bar.pack(fill="x", pady=(12, 4))
        row = t.clear_frame(c.body)
        row.pack(fill="x")
        self.lbl_g21 = t.label(row, "", anchor="w")
        self.lbl_g21.pack(side="left")
        self.btn_g21 = t.button(row, "Start Get to 21", self.toggle_get21, "go")
        self.btn_g21.pack(side="right")

        c = t.Card(f, "Stages")
        c.pack(fill="both", expand=True, pady=8)
        self.g21_list = t.listbox(c.body, height=8)
        self.g21_list.configure(font=(t.FACE, 10), highlightthickness=0)
        self.g21_list.pack(fill="both", expand=True)

        c = t.Card(f, "What it uses")
        c.pack(fill="x")
        self.lbl_g21_prof = t.wrapped(c.body)
        self.lbl_g21_prof.pack(fill="x")
        self.refresh_get21()

    def refresh_get21(self):
        """Stage list (the reached one marked) and which profile's settings it uses."""
        g = self.g21
        if g is None:
            return
        job = g.load_job()
        g.use_job(job)
        at, n = g.load_progress(), len(g.STAGES)
        self.g21_list.delete(0, "end")
        for i, st in enumerate(g.STAGES, 1):
            mark = "▶" if at == i else "✓" if at and i < at else "   "
            self.g21_list.insert("end", f" {mark}  {i}. {st['name']}")
            self.g21_list.itemconfig(i - 1, fg=t.SPARK if at == i else t.MIST if at and i < at else t.FG)
        if at:
            self.g21_list.see(at - 1)
        self.g21_bar.set((at - 1) / n if at else 0)
        who = g.current_character()
        t.put(self.lbl_g21, text=(f"{who}: " if who else "") + (f"stage {at} of {n}" if at else "not started yet"))
        g._profile_cache["mtime"] = None                 # (re-read: may have just been saved)
        s = g.profile_settings()
        name = s.get("_name")
        pots = ", ".join(f"{w} potion below {float(s.get(a, 0)):.0%}" for w, k, a in (
            ("HP", "potion_key", "hp_potion_at"), ("MP", "mp_potion_key", "mp_potion_at")) if s.get(k)) or "no potions"
        cls = "mage" if job == "mage" else s.get("profile") or "swordsman"
        skill = ((s.get("profiles") or {}).get(cls) or {}).get("skill")
        what = f"the skill on {skill.upper()}" if skill else "no skill"
        if cls == "mage":
            what += f" from {float(g.weapon_reach.range_of(s, cls)):g} px (its class mage)" if skill else " yet (its class mage)"
        t.put(self.lbl_g21_prof, text=(
            f"It adds no stat points: those are yours. From Mushroom Garden on (the last stage) it uses profile {name}: "
            f"{pots}, {what}, and its Monsters list; before that it rests instead."
            + ("" if name == config.ACTIVE_PROFILE else f" To change them, switch to the profile {name}.")))

    def pick_g21_job(self, shown):
        try:
            self.g21.save_job(next(k for k, v in JOBS.items() if v == shown))
        except OSError as e:
            self.say(f"Not saved: {e}", error=True, stay=True)
        self.refresh_get21()

    def toggle_get21(self):
        if self.driving() == "get21":
            self.get21_stop.set()
            print("[get21] stopping - releasing keys")
            return
        if not self.free_to_drive():
            return
        self.get21_stop = threading.Event()
        path = self.pipe.new_file()
        print(f"[get21] starting - log file {path.name}")
        self.get21_thread = threading.Thread(target=self.run_get21, daemon=True)
        self.get21_thread.start()

    def run_get21(self):
        try:
            from capture import focus, Vision
            try:
                focus(Vision().hwnd)                 # keys only reach the game when it's in front
                time.sleep(0.5)
            except Exception:
                pass
            ok = self.g21.run(log=print, stop_event=self.get21_stop)
            print(f"[get21] {'finished every stage written so far' if ok else 'stopped'}")
        except BaseException as e:
            self.stopped_by("get21", e)
        finally:
            self.later(self.refresh_get21)
