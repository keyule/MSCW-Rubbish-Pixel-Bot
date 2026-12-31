"""The app's "Learn" page: go through frames the detector got wrong and fix its boxes.

The bot drops frames into dataset_raw/review while it hunts (scenery it mistook for a monster,
a monster it missed). Each one opens here with the current model's boxes drawn on it:

  Correct     - the boxes are right: saved as training data as they are
  Wrong box   - deletes the selected box (or right-click a box)
  drag        - draw a new box of the class picked in the list
  click a box - select it; picking a class in the list then changes its class
  Save        - save with your fixes and go to the next frame
  Skip        - not used for training

Saved frames go to dataset/images|labels/train|val (every 5th to val), the same files the
label_tool.py window writes, so `python training/train.py` picks them up. "Pop out" opens the same page
in a big window, which is easier for drawing.
"""
import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "dataset_raw" / "review"
DATA = ROOT / "dataset"
YAML = DATA / "maple.yaml"
CONF = 0.35
CONF_KNOWN = 0.15             # ... on a picture whose monsters are known: a box too many is quicker to delete
COLOURS = ["#ff5c5c", "#3ddc84", "#5cb8ff", "#c08cff", "#ff8a3d", "#ffa94d", "#3fe0ff", "#ffd43b",
           "#ff4fd8", "#9cff57", "#ff9eb5", "#b0a0ff", "#ffe08a", "#7fffd4"]
SEL = "#ffffff"

_model_lock = threading.Lock()
_model = {"name": None, "yolo": None}


def read_classes():
    names = {}
    for line in YAML.read_text().split("names:", 1)[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            names[int(k.strip())] = v.strip()
    return [names[i] for i in sorted(names)]


def load_model(name):
    """The detector the boxes are pre-drawn with (one copy shared by every Learn page)."""
    with _model_lock:
        if _model["yolo"] is not None and _model["name"] == name:
            return _model["yolo"]
        from hunt import pick_weights                   # (first: detect.py's setting for the model's threads)
        from ultralytics import YOLO
        w = pick_weights(ROOT / "runs" / "detect" / "runs", None if name in (None, "auto") else name)
        if w is None:
            return None
        _model.update(name=name, yolo=YOLO(str(w)))
        return _model["yolo"]


def monsters_in(f, classes):
    """The monsters a picture was taken for, from its name (pig+ribbon_pig_1798662521968.png), or []."""
    names = f.stem.rpartition("_")[0].split("+")
    return names if all(n in classes for n in names) else []


class Queue:
    """Frames in dataset_raw/review not yet saved or skipped (shared state with label_tool)."""

    def __init__(self):
        self.state_path = REVIEW / "_labelled.json"

    def state(self):
        try:
            return json.loads(self.state_path.read_text())
        except Exception:
            return {}

    def pending(self):
        done = self.state()
        return [f for f in sorted(REVIEW.glob("*.png")) if f.name not in done]

    def mark(self, f, how):
        st = self.state()
        st[f.name] = how
        REVIEW.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(st))

    def n_saved(self):
        return sum(1 for v in self.state().values() if v.startswith("saved"))


class LearnPanel:
    def __init__(self, parent, model_name=lambda: "auto", colours=None, big=False):
        c = colours or {}
        self.BG, self.PANEL = c.get("BG", "#16181d"), c.get("PANEL", "#20232a")
        self.FG, self.MUTED = c.get("FG", "#e6e6e6"), c.get("MUTED", "#9aa0a6")
        self.model_name = model_name
        self.big = big
        self.q = Queue()
        self.classes = read_classes()
        self.f = None                 # the frame shown (Path)
        self.img = None               # RGB array
        self.boxes = []               # [cls, x0, y0, x1, y1] in image px
        self.sel = None               # index into boxes
        self.drag = None
        self.waiting = False          # the model is still looking for this frame's boxes
        self._found = {}              # frame -> boxes, from the model's threads
        self.history = []             # frames shown before (for Back)
        self.s = 1.0

        self.frame = ttk.Frame(parent, style="Panel.TFrame", padding=4)
        bar = ttk.Frame(self.frame, style="Panel.TFrame")
        bar.pack(fill="x")
        ttk.Button(bar, text="✓ Correct", style="Go.TButton", width=9,
                   command=self.correct).pack(side="left")
        ttk.Button(bar, text="✗ Wrong box", style="Stop.TButton", width=10,
                   command=self.delete_sel).pack(side="left", padx=(3, 0))
        ttk.Button(bar, text="Save", width=5, command=self.save).pack(side="left", padx=(3, 0))
        ttk.Button(bar, text="Skip", width=5, command=self.skip).pack(side="left", padx=(3, 0))
        ttk.Button(bar, text="Back", width=5, command=self.back).pack(side="left", padx=(3, 0))
        if not big:
            ttk.Button(bar, text="Pop out", width=7, command=self.pop_out).pack(side="right")
        bar2 = ttk.Frame(self.frame, style="Panel.TFrame")
        bar2.pack(fill="x", pady=(3, 0))
        ttk.Label(bar2, text="box class", style="Muted.TLabel").pack(side="left")
        self.v_cls = tk.StringVar(value="slime" if "slime" in self.classes else self.classes[0])
        self.cb = ttk.Combobox(bar2, textvariable=self.v_cls, values=self.classes, state="readonly",
                               width=16)
        self.cb.pack(side="left", padx=(4, 0))
        self.cb.bind("<<ComboboxSelected>>", self.class_picked)
        self.info = ttk.Label(bar2, text="", style="Muted.TLabel")
        self.info.pack(side="right")

        self.canvas = tk.Canvas(self.frame, bg="#0d0e11", highlightthickness=0, cursor="crosshair",
                                width=1100 if big else 380, height=660 if big else 200)
        self.canvas.pack(fill="both", expand=True, pady=(3, 0))
        ttk.Label(self.frame, style="Muted.TLabel",
                  text="drag: draw a box   click: select   right-click: delete   "
                       "Correct = all boxes right").pack(anchor="w")
        cv_ = self.canvas
        cv_.bind("<ButtonPress-1>", self.press)
        cv_.bind("<B1-Motion>", self.motion)
        cv_.bind("<ButtonRelease-1>", self.release)
        cv_.bind("<Button-3>", self.right_click)
        cv_.bind("<Configure>", lambda e: self.redraw())
        self.frame.after(300, self.next_frame)

    # ---- frames ---------------------------------------------------------------------------
    def refresh_count(self):
        n = len(self.q.pending())
        self.info.configure(text=f"{n} to check · {self.q.n_saved()} saved")

    def next_frame(self, f=None):
        if f is None:
            pend = [p for p in self.q.pending() if p != self.f]
            f = pend[0] if pend else None
        self.f, self.boxes, self.sel, self.waiting = f, [], None, False
        self.refresh_count()
        if f is None:
            self.img = None
            self.redraw("nothing to check yet - the bot saves frames here while it hunts")
            self.frame.after(15000, lambda: self.f is None and self.next_frame())
            return
        im = cv2.imread(str(f))
        if im is None:
            self.q.mark(f, "skipped")
            return self.next_frame()
        self.img = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        only = monsters_in(f, self.classes)
        if only and self.v_cls.get() not in only:
            self.v_cls.set(only[0])
        self._photo_src = None
        self.redraw("loading the model's boxes...")
        self.waiting = True
        self._found.pop(f, None)
        threading.Thread(target=self._predict, args=(f, self.img), daemon=True).start()
        self.frame.after(100, self._wait_boxes, f)

    def _wait_boxes(self, f):
        """(Tk isn't thread-safe: the model runs in a thread, the boxes are picked up here.) Until this
        frame's are there: another one's, late because it was skipped, once ended the wait for good."""
        if f != self.f or not self.waiting:
            return
        if f not in self._found:
            self.frame.after(100, self._wait_boxes, f)
            return
        self.waiting = False
        self._got_boxes(f, self._found.pop(f))

    def _predict(self, f, img):
        out = []
        try:
            m = load_model(self.model_name())
            if m is not None:
                only = monsters_in(f, self.classes)
                res = m.predict(img[..., ::-1], imgsz=960, conf=CONF_KNOWN if only else CONF, device="cpu",
                                agnostic_nms=bool(only), verbose=False)[0]
                for (x0, y0, x1, y1), c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist()):
                    name = m.names[int(c)]
                    if name in self.classes and (not only or name in only + ["player", "item"]):
                        out.append([self.classes.index(name), x0, y0, x1, y1])
        except Exception as e:
            print(f"[learn] couldn't run the model: {e}")
        self._found[f] = out

    def _got_boxes(self, f, out):
        if f == self.f and not self.boxes:
            self.boxes = out
            self.redraw()

    # ---- drawing --------------------------------------------------------------------------
    def redraw(self, msg=None):
        cv_ = self.canvas
        cv_.delete("all")
        W, H = max(cv_.winfo_width(), 50), max(cv_.winfo_height(), 50)
        if self.img is None:
            cv_.create_text(W // 2, H // 2, text=msg or "", fill=self.MUTED, width=W - 20)
            return
        ih, iw = self.img.shape[:2]
        self.s = min(W / iw, H / ih)
        key = (self.f, round(self.s, 4))
        if getattr(self, "_photo_src", None) != key:
            disp = Image.fromarray(self.img).resize((max(1, int(iw * self.s)), max(1, int(ih * self.s))),
                                                    Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(disp)
            self._photo_src = key
        cv_.create_image(0, 0, image=self.photo, anchor="nw")
        s = self.s
        for i, (k, x0, y0, x1, y1) in enumerate(self.boxes):
            col = SEL if i == self.sel else COLOURS[k % len(COLOURS)]
            cv_.create_rectangle(x0 * s, y0 * s, x1 * s, y1 * s, outline=col, width=3 if i == self.sel else 2)
            cv_.create_text(x0 * s + 2, y0 * s - 1, text=self.classes[k], fill=col, anchor="sw",
                            font=("Segoe UI", 9 if self.big else 7, "bold"))
        if msg:
            cv_.create_text(6, 6, text=msg, fill=self.FG, anchor="nw")

    def _at(self, x, y):
        """Index of the smallest box under canvas point (x, y), or None."""
        ix, iy = x / self.s, y / self.s
        hits = [i for i, (_, x0, y0, x1, y1) in enumerate(self.boxes) if x0 <= ix <= x1 and y0 <= iy <= y1]
        return min(hits, key=lambda i: (self.boxes[i][3] - self.boxes[i][1]) * (self.boxes[i][4] - self.boxes[i][2])) \
            if hits else None

    def press(self, e):
        if self.img is None:
            return
        self.drag = (e.x, e.y)
        self._rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=SEL, dash=(3, 2))

    def motion(self, e):
        if self.drag:
            self.canvas.coords(self._rect, self.drag[0], self.drag[1], e.x, e.y)

    def release(self, e):
        if not self.drag:
            return
        (ax, ay), self.drag = self.drag, None
        if abs(e.x - ax) < 4 and abs(e.y - ay) < 4:      # a click: select the box under it
            self.sel = self._at(e.x, e.y)
            if self.sel is not None:
                self.v_cls.set(self.classes[self.boxes[self.sel][0]])
            self.redraw()
            return
        k = self.classes.index(self.v_cls.get())
        s = self.s
        self.boxes.append([k, min(ax, e.x) / s, min(ay, e.y) / s, max(ax, e.x) / s, max(ay, e.y) / s])
        self.sel = len(self.boxes) - 1
        self.redraw()

    def right_click(self, e):
        i = self._at(e.x, e.y)
        if i is not None:
            self.boxes.pop(i)
            self.sel = None
            self.redraw()

    def class_picked(self, _e=None):
        if self.sel is not None and self.sel < len(self.boxes):
            self.boxes[self.sel][0] = self.classes.index(self.v_cls.get())
            self.redraw()

    def delete_sel(self):
        if self.sel is not None and self.sel < len(self.boxes):
            self.boxes.pop(self.sel)
            self.sel = None
            self.redraw()
        else:
            self.redraw("click a box first, then Wrong box (or right-click the box)")

    # ---- saving ---------------------------------------------------------------------------
    def correct(self):
        self.save()

    def save(self):
        if self.img is None or self.f is None:
            return
        if self.waiting:                      # (saved now, it would teach that nothing is there)
            self.redraw("still loading the model's boxes - one moment")
            return
        f = self.f
        pl = self.classes.index("player") if "player" in self.classes else None
        if pl is not None and not any(b[0] == pl for b in self.boxes) and getattr(self, "_warned", None) != f:
            # the bot finds the character with the model's "player" box: a frame saved without
            # one teaches the model that the character isn't a player
            self._warned = f
            self.v_cls.set("player")
            self.redraw("no box on your character - drag one around it (class: player), "
                        "or press Save again if it isn't on screen")
            return
        split = "val" if self.q.n_saved() % 5 == 4 else "train"
        H, W = self.img.shape[:2]
        lines = []
        for k, x0, y0, x1, y1 in self.boxes:
            x0, x1 = max(0.0, x0), min(float(W), x1)
            y0, y1 = max(0.0, y0), min(float(H), y1)
            if x1 - x0 >= 3 and y1 - y0 >= 3:
                lines.append(f"{k} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                             f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        stem = f"review_{f.stem}"
        img_out = DATA / "images" / split / f"{stem}.png"
        lab_out = DATA / "labels" / split / f"{stem}.txt"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        lab_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_out), cv2.cvtColor(self.img, cv2.COLOR_RGB2BGR))
        lab_out.write_text("\n".join(lines) + ("\n" if lines else ""))
        self.q.mark(f, f"saved:{split}")
        self.history.append(f)
        self.next_frame()

    def skip(self):
        if self.f is not None:
            self.q.mark(self.f, "skipped")
            self.history.append(self.f)
        self.next_frame()

    def back(self):
        if not self.history:
            return
        f = self.history.pop()
        st = self.q.state()
        how = st.pop(f.name, "")
        if how.startswith("saved:"):          # take the saved copy back out of the dataset
            split = how.split(":", 1)[1]
            for p in (DATA / "images" / split / f"review_{f.stem}.png",
                      DATA / "labels" / split / f"review_{f.stem}.txt"):
                p.unlink(missing_ok=True)
        self.q.state_path.write_text(json.dumps(st))
        self.next_frame(f)

    def pop_out(self):
        top = tk.Toplevel(self.frame)
        top.title("Mesos Watch - Learn")
        top.configure(bg=self.BG)
        p = LearnPanel(top, self.model_name, {"BG": self.BG, "PANEL": self.PANEL, "FG": self.FG,
                                               "MUTED": self.MUTED}, big=True)
        p.frame.pack(fill="both", expand=True)
        top.bind("<Return>", lambda e: p.save())
        top.bind("<Delete>", lambda e: p.delete_sel())
        top.bind("<Right>", lambda e: p.skip())
        top.bind("<Left>", lambda e: p.back())
