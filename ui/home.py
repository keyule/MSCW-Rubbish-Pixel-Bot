"""Home: the live picture, what it's doing, how the session goes, the log and the loot."""
import time
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageTk

from capture import grab
from ui import theme as t

MOB_COLOURS = {"snail": "#7cd67c", "blue_snail": t.BLUE, "red_snail": t.RED, "shroom": "#ffa94d",
               "orange_mushroom": "#ffd27a", "slime": "#9cff57", "stump": "#c8955a", "dark_stump": "#8a7a6a",
               "green_mushroom": "#7fbf6a"}
ROPE_COL = "#c08cff"        # ropes/ladders the model sees (violet)


def short_time(sec):
    """47m / 1h 05m"""
    m = int(sec // 60)
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


def short_num(n):
    """950 / 12.3k / 4.1M"""
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}k" if n >= 1e4 else f"{n:,}"


def to_level(rate, exp):
    """s to the next level at `rate` bars an hour, or None."""
    return (1 - exp) / rate * 3600 if rate and exp is not None else None


def level_in(left):
    return "–" if left is None else short_time(left) if left < 172800 else "days"


class HomePage:
    def build_home(self, f):
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=3)
        f.rowconfigure(2, weight=2)

        live = t.Card(f, pad=10)
        live.grid(row=0, column=0, sticky="nsew")
        holder = tk.Frame(live.body, bg="#000", height=200)
        holder.pack(fill="both", expand=True)
        holder.pack_propagate(False)                     # (the picture fits the panel, never sizes it)
        self.view = tk.Label(holder, bg="#000", fg=t.MIST, font=t.font(10),
                             text="The live picture shows here once the bot runs.")
        self.view.pack(fill="both", expand=True)
        self.view_holder = holder
        self.lbl_intent = t.label(live.body, "", 14, True, anchor="w", width=1)
        self.lbl_intent.pack(fill="x", pady=(6, 0))
        self.lbl_seen = t.label(live.body, "", 12, color=t.MIST, anchor="w", width=1)
        self.lbl_seen.pack(fill="x")

        tiles = t.clear_frame(f)
        tiles.grid(row=1, column=0, sticky="ew", pady=8)
        self.stat = {}
        for i, (k, name) in enumerate((("exp_h", "EXP / hour"), ("to_level", "Next level in"), ("kills_h", "Kills / hour"),
                                       ("mesos", "Mesos"))):
            tiles.columnconfigure(i, weight=1, uniform="tiles")
            c = t.Card(tiles, pad=10)
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0))
            t.label(c.body, name, 12, color=t.MIST, anchor="w", width=1).pack(fill="x")
            self.stat[k] = t.label(c.body, "–", 20, True, anchor="w", width=1)
            self.stat[k].pack(fill="x")
        self.lbl_more = t.label(tiles, "", 12, color=t.MIST, anchor="w", width=1)
        self.lbl_more.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 0), padx=2)

        low = t.Card(f, pad=10)
        low.grid(row=2, column=0, sticky="nsew")
        bar = t.clear_frame(low.body)
        bar.pack(fill="x", pady=(0, 6))
        t.segmented(bar, ["Log", "Loot"], self.show_low).pack(side="left")
        self.low = t.clear_frame(low.body)
        self.low.pack(fill="both", expand=True)
        self.low.rowconfigure(0, weight=1)
        self.low.columnconfigure(0, weight=1)
        self.logf = t.clear_frame(self.low)
        self.log = tk.Text(self.logf, bg=t.VOID, fg="#cfcfcf", insertbackground=t.FG, font=("Consolas", 9),
                           relief="flat", height=5, width=20, wrap="word", padx=8, pady=6)
        t.scroll(self.logf, self.log)
        for tag, col in (("kill", t.GREEN), ("loot", t.YELLOW), ("warn", t.RED), ("rest", t.BLUE), ("app", t.EMBER)):
            self.log.tag_config(tag, foreground=col)
        self.lootf = t.clear_frame(self.low)
        self.loot_tree = ttk.Treeview(self.lootf, columns=("n",), show="tree headings", height=4)
        self.loot_tree.heading("#0", text="ITEM", anchor="w")
        self.loot_tree.heading("n", text="COUNT", anchor="e")
        self.loot_tree.column("#0", width=140)
        self.loot_tree.column("n", width=70, anchor="e", stretch=False)
        self.loot_tree.pack(side="left", fill="both", expand=True)
        self.loot_recent = t.listbox(self.lootf, width=30, height=4)
        self.loot_recent.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self._loot_sig = None
        self.show_low("Log")

    def show_low(self, which):
        for w, name in ((self.logf, "Log"), (self.lootf, "Loot")):
            if name == which:
                w.grid(row=0, column=0, sticky="nsew")
            else:
                w.grid_remove()

    # ---- the numbers ---------------------------------------------------------------------------
    def refresh_home(self):
        h = self.hunter
        if h is None:
            return
        idle = self.state == "idle"
        t.put(self.lbl_intent, text=("Last: " if idle else "") + (h.intent[:1].upper() + h.intent[1:]))
        el = max(1.0, (getattr(self, "ended", None) or time.time()) - h.started)
        hours = el / 3600
        rate = h.exp_gained / hours if el > 60 else None
        k, L = h.stats, h.loot
        t.put(self.stat["exp_h"], text=f"{rate * 100:.1f}%" if rate is not None else "…")
        t.put(self.stat["to_level"], text=level_in(to_level(rate, h.exp)))
        t.put(self.stat["kills_h"], text=f"{k['kills'] / hours:.0f}" if el > 60 else "…")
        t.put(self.stat["mesos"], text=short_num(L.mesos) if L.ok else "–")
        n = lambda v, one: f"{v} {one}{'' if v == 1 else 's'}"
        t.put(self.lbl_more, text="   ·   ".join([
            f"{int(el // 3600)}:{int(el // 60) % 60:02d}:{int(el) % 60:02d}", n(k["kills"], "kill"),
            f"+{h.exp_gained * 100:.1f}% EXP", n(h.levelups, "level-up"), n(sum(L.items.values()), "item"),
            n(k["rests"], "rest")]))
        self.refresh_loot(L)

    def refresh_loot(self, L):
        sig = (tuple(sorted(L.items.items())), L.mesos, len(L.recent))
        if sig == self._loot_sig:
            return
        self._loot_sig = sig
        self.loot_tree.delete(*self.loot_tree.get_children())
        self.loot_tree.insert("", "end", text="Mesos", values=(f"{L.mesos:,}",))
        for name, n in sorted(L.items.items(), key=lambda kv: -kv[1]):
            self.loot_tree.insert("", "end", text=name, values=(n,))
        self.loot_recent.delete(0, "end")
        for at, text in reversed(L.recent):
            self.loot_recent.insert("end", f"{time.strftime('%H:%M:%S', time.localtime(at))}  {text}")

    # ---- the live picture ------------------------------------------------------------------------
    VIEW_EVERY = 66        # ms between live-view frames (~15 fps)

    def poll_view(self):
        """The live view grabs its own frames (~8 ms each) instead of showing the last one the
        bot looked at: the bot only looks between moves, so during a climb or a jump its
        frame is seconds old and the picture froze. The boxes drawn are the bot's latest."""
        at = time.time()
        try:
            if self.page == "Home" and self.root.state() != "iconic":      # (nobody sees it: no work)
                self.refresh_view()
        except Exception as e:
            self.log_line(time.strftime("%H:%M:%S"), f"[app] display error: {e}")
        spent = int((time.time() - at) * 1000)
        self.root.after(max(15, self.VIEW_EVERY - spent), self.poll_view)

    def refresh_view(self):
        h = self.hunter
        v = h.view if h is not None else None
        if not v or self.state == "idle":      # (stopped: the last picture stays)
            return
        # (redrawn every refresh, not once per frame: the bot fills in the monsters and the
        # target a moment after it grabs the frame)
        frame = v["frame"]
        try:                                   # the live picture, not the bot's last look
            live = grab(h.c.vision.hwnd, retry=0)     # (this is the window's own thread: no waiting.
            if live.shape == frame.shape:             # Closing the game froze Mesos Watch for good)
                frame = live
        except Exception:
            pass
        H, W = frame.shape[:2]
        s = min(max(200, self.view_holder.winfo_width()) / W, max(120, self.view_holder.winfo_height()) / H)
        # cv2's resize is ~5x faster than PIL's for a full game frame
        img = Image.fromarray(cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA))
        d = ImageDraw.Draw(img)
        names = {}
        for x0, x1, surf, _score in v.get("platforms") or []:
            d.line([x0 * s, surf * s, x1 * s, surf * s], fill="#3fe0ff", width=3)
        for r in v.get("ropes") or []:
            d.rectangle([r.x * s - 5, r.top * s, r.x * s + 5, r.bottom * s], outline=ROPE_COL, width=2)
            d.text((r.x * s + 7, r.top * s + 2), "rope", fill=ROPE_COL)
        if v.get("ropes"):
            names["rope/ladder"] = len(v["ropes"])
        for it in v.get("items") or []:
            hw, hh = it.w * s / 2 + 1, it.h * s / 2 + 1
            d.rectangle([it.x * s - hw, it.y * s - hh, it.x * s + hw, it.y * s + hh], outline=t.YELLOW, width=2)
        if v.get("items"):
            names["drop"] = len(v["items"])
        for m in v.get("mobs") or []:
            col = MOB_COLOURS.get(m.name, "#ffa94d")
            mw, mh = (m.w or 40) * s / 2, (m.h or 30) * s / 2
            d.rectangle([m.x * s - mw, m.y * s - mh, m.x * s + mw, m.y * s + mh], outline=col, width=2)
            d.text((m.x * s - mw, m.y * s - mh - 11), f"{m.name.replace('_', ' ')} {m.score:.2f}", fill=col)
            names[m.name] = names.get(m.name, 0) + 1
        aim = v.get("target")
        if aim:
            x, y = aim[0] * s, aim[1] * s
            d.ellipse([x - 22, y - 22, x + 22, y + 22], outline=t.PINK, width=3)
            d.text((x - 18, y - 36), "target", fill=t.PINK)
        p = v.get("player")
        if p:
            x, y = p[0] * s, p[1] * s
            d.rectangle([x - 34 * s, y - 70 * s, x + 34 * s, y], outline=t.GREEN, width=2)
            d.text((x - 10, y + 2), "you", fill=t.GREEN)
        self._view_img = ImageTk.PhotoImage(img)
        self.view.configure(image=self._view_img, text="")
        seen = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(names.items())) or "no monsters"
        t.put(self.lbl_seen, text=f"On screen: {seen}" + ("" if p else "   (can't see the character)"))

    # ---- the log ---------------------------------------------------------------------------------
    def log_line(self, stamp, line):
        if "[status]" in line:
            return
        tag = None
        low = line.lower()
        if "kill #" in low or "level up" in low or low.startswith("now level"):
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
