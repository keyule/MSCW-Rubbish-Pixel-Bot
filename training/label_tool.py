"""Hand-label screenshots for the detector: new monsters, ropes/ladders, platforms, drops.

Usage: python training/label_tool.py [folder]          (default dataset_raw/perion)

Each screenshot opens with the current model's guesses already drawn - fix them rather than
start from nothing:
  - pick a class: click its button, or press its number key (1-9, 0 = 10th)
  - left-drag:    draw a box of that class. For "platform", drag ALONG the top surface of
                  the floor (a flat drag is fine): the box is made the standard height
  - right-click:  delete the box under the mouse
  - middle-click: change the box under the mouse to the selected class
  - "+ class":    add a new monster type (e.g. stump, black_pig)
  - Enter / Space / Right: save and go to the next screenshot
  - Left:         back one       x: skip this one (not saved)       Ctrl+Z: undo last box
Label every monster, rope/ladder and platform top you can see, so the model also learns
what isn't one. Saved frames go to dataset/images|labels/train (every 5th to val).
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
YAML = DATA / "maple.yaml"
PLAT_ABOVE, PLAT_BELOW = 10, 14        # platform box: px above / below the surface line (as trained)
PRELABEL_CONF = 0.35
DUPLICATE_DIFF = 2.5                   # mean pixel difference below which a frame is a near-duplicate
COLOURS = ["#ff5c5c", "#3ddc84", "#5cb8ff", "#c08cff", "#ff8a3d", "#ffa94d", "#3fe0ff", "#ffd43b",
           "#ff4fd8", "#9cff57", "#ff9eb5", "#b0a0ff", "#ffe08a", "#7fffd4"]


def read_classes():
    names = {}
    for line in YAML.read_text().split("names:", 1)[1].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            names[int(k.strip())] = v.strip()
    return [names[i] for i in sorted(names)]


def write_classes(classes):
    head = YAML.read_text().split("names:", 1)[0]
    YAML.write_text(head + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)))


class Tool:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.state_path = self.folder / "_labelled.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.classes = read_classes()
        self.frames = self.pick_frames()
        self.i = next((k for k, f in enumerate(self.frames) if f.name not in self.state), 0)
        self.cls = self.classes.index("platform") if "platform" in self.classes else 0
        self.boxes, self.history, self.drag = [], [], None
        self.model = None
        try:
            from ultralytics import YOLO
            sys.path.insert(0, str(ROOT))
            from hunt import pick_weights
            w = pick_weights(ROOT / "runs" / "detect" / "runs")
            self.model = YOLO(str(w))
            self.model_names = self.model.names
        except Exception as e:
            print("no pre-labels (model didn't load):", e)

        self.root = tk.Tk()
        self.root.title("Maple labelling")
        self.root.configure(bg="#1e1f22")
        top = tk.Frame(self.root, bg="#1e1f22")
        top.pack(fill="x")
        self.class_bar = tk.Frame(top, bg="#1e1f22")
        self.class_bar.pack(side="left", padx=4, pady=4)
        self.info = tk.Label(top, bg="#1e1f22", fg="#d0d3d8", font=("Segoe UI", 10))
        self.info.pack(side="right", padx=8)
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        tk.Label(self.root, bg="#1e1f22", fg="#8a8f98", font=("Segoe UI", 9),
                 text="drag: draw box (platform: drag along the floor top)   right-click: delete   "
                      "middle-click: change class   Enter/Space/->: save & next   <-: back   "
                      "x: skip   Ctrl+Z: undo").pack(pady=2)
        self.build_class_bar()
        c = self.canvas
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<B1-Motion>", self.motion)
        c.bind("<ButtonRelease-1>", self.release)
        c.bind("<Button-3>", self.delete_at)
        c.bind("<Button-2>", self.relabel_at)
        for k in ("<Return>", "<space>", "<Right>"):
            self.root.bind(k, lambda e: self.save_next())
        self.root.bind("<Left>", lambda e: self.go(self.i - 1))
        self.root.bind("x", lambda e: self.skip())
        self.root.bind("<Control-z>", lambda e: self.undo())
        for n in range(10):
            self.root.bind(str((n + 1) % 10), lambda e, n=n: self.set_class(n))
        self.load()

    # ---- frames -----------------------------------------------------------------------------
    def pick_frames(self):
        """All screenshots minus near-duplicates (standing still gives many identical frames)."""
        out, last = [], None
        for f in sorted(self.folder.glob("*.png")):
            small = cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (172, 100)).astype(np.float32)
            if last is None or np.abs(small - last).mean() >= DUPLICATE_DIFF or f.name in self.state:
                out.append(f)
                last = small
        print(f"{len(out)} distinct screenshots in {self.folder}")
        return out

    def label_path(self, f, split):
        return DATA / "labels" / split / f"{self.folder.name}_{f.stem}.txt"

    def split_of(self, k):
        return "val" if k % 5 == 4 else "train"

    def load(self):
        if not self.frames:
            self.info.configure(text="no screenshots in this folder")
            return
        f = self.frames[self.i]
        self.img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        H, W = self.img.shape[:2]
        sw, sh = self.root.winfo_screenwidth() - 40, self.root.winfo_screenheight() - 160
        self.s = min(1.0, sw / W, sh / H)
        self.canvas.configure(width=int(W * self.s), height=int(H * self.s))
        disp = Image.fromarray(self.img).resize((int(W * self.s), int(H * self.s)), Image.BILINEAR)
        self.photo = ImageTk.PhotoImage(disp)
        lab = self.label_path(f, self.split_of(self.i))
        if lab.exists():                       # already labelled: show the saved labels
            self.boxes = []
            for line in lab.read_text().splitlines():
                c, x, y, w, h = line.split()
                x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                self.boxes.append([int(c), x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        else:
            self.boxes = self.prelabel()
        self.history = []
        self.redraw()

    def prelabel(self):
        if self.model is None:
            return []
        res = self.model.predict(self.img[..., ::-1], imgsz=960, conf=PRELABEL_CONF, device="cpu",
                                 verbose=False)[0]
        out = []
        for (x0, y0, x1, y1), c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist()):
            name = self.model_names[int(c)]
            if name in self.classes:
                out.append([self.classes.index(name), x0, y0, x1, y1])
        return out

    # ---- drawing ----------------------------------------------------------------------------
    def build_class_bar(self):
        for w in self.class_bar.winfo_children():
            w.destroy()
        for n, name in enumerate(self.classes):
            key = f"{(n + 1) % 10}:" if n < 10 else ""
            b = tk.Button(self.class_bar, text=f"{key}{name}", relief="flat", padx=6,
                          bg=COLOURS[n % len(COLOURS)] if n == self.cls else "#2b2d31",
                          fg="#111" if n == self.cls else COLOURS[n % len(COLOURS)],
                          command=lambda n=n: self.set_class(n))
            b.pack(side="left", padx=1)
        tk.Button(self.class_bar, text="+ class", relief="flat", bg="#2b2d31", fg="#d0d3d8",
                  command=self.add_class).pack(side="left", padx=6)

    def set_class(self, n):
        if n < len(self.classes):
            self.cls = n
            self.build_class_bar()

    def add_class(self):
        name = simpledialog.askstring("New class", "Name (e.g. stump, black_pig):", parent=self.root)
        if not name:
            return
        name = name.strip().lower().replace(" ", "_")
        if name and name not in self.classes:
            self.classes.append(name)
            write_classes(self.classes)
        self.cls = self.classes.index(name)
        self.build_class_bar()

    def redraw(self):
        c, s = self.canvas, self.s
        c.delete("all")
        c.create_image(0, 0, image=self.photo, anchor="nw")
        counts = {}
        for k, x0, y0, x1, y1 in self.boxes:
            col = COLOURS[k % len(COLOURS)]
            c.create_rectangle(x0 * s, y0 * s, x1 * s, y1 * s, outline=col, width=2)
            c.create_text(x0 * s + 2, y0 * s - 7, text=self.classes[k], fill=col, anchor="w",
                          font=("Segoe UI", 8))
            counts[self.classes[k]] = counts.get(self.classes[k], 0) + 1
        f = self.frames[self.i]
        done = sum(1 for v in self.state.values() if v == "saved")
        mark = {"saved": " (saved)", "skipped": " (skipped)"}.get(self.state.get(f.name), "")
        self.info.configure(text=f"{self.i + 1}/{len(self.frames)}{mark}   saved {done}   "
                                 + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))

    def press(self, e):
        self.drag = (e.x / self.s, e.y / self.s)

    def motion(self, e):
        if not self.drag:
            return
        self.redraw()
        x0, y0 = self.drag
        box = self.make_box(x0, y0, e.x / self.s, e.y / self.s)
        if box:
            s = self.s
            self.canvas.create_rectangle(box[0] * s, box[1] * s, box[2] * s, box[3] * s,
                                         outline=COLOURS[self.cls % len(COLOURS)], dash=(4, 2))

    def make_box(self, x0, y0, x1, y1):
        if abs(x1 - x0) < 4:
            return None
        if self.classes[self.cls] == "platform":
            surf = min(y0, y1)                 # the drag follows the floor's top edge
            return [min(x0, x1), surf - PLAT_ABOVE, max(x0, x1), surf + PLAT_BELOW]
        if abs(y1 - y0) < 4:
            return None
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    def release(self, e):
        if not self.drag:
            return
        box = self.make_box(*self.drag, e.x / self.s, e.y / self.s)
        self.drag = None
        if box:
            self.boxes.append([self.cls] + box)
            self.history.append(("add", self.boxes[-1]))
        self.redraw()

    def box_at(self, e):
        x, y = e.x / self.s, e.y / self.s
        hits = [b for b in self.boxes if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
        return min(hits, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])) if hits else None

    def delete_at(self, e):
        b = self.box_at(e)
        if b:
            self.boxes.remove(b)
            self.history.append(("del", b))
            self.redraw()

    def relabel_at(self, e):
        b = self.box_at(e)
        if b:
            self.history.append(("cls", b, b[0]))
            b[0] = self.cls
            self.redraw()

    def undo(self):
        if not self.history:
            return
        h = self.history.pop()
        if h[0] == "add" and h[1] in self.boxes:
            self.boxes.remove(h[1])
        elif h[0] == "del":
            self.boxes.append(h[1])
        elif h[0] == "cls":
            h[1][0] = h[2]
        self.redraw()

    # ---- saving -----------------------------------------------------------------------------
    def save_next(self):
        f = self.frames[self.i]
        split = self.split_of(self.i)
        H, W = self.img.shape[:2]
        lines = []
        for k, x0, y0, x1, y1 in self.boxes:
            x0, x1 = max(0.0, x0), min(float(W), x1)
            y0, y1 = max(0.0, y0), min(float(H), y1)
            if x1 - x0 >= 3 and y1 - y0 >= 3:
                lines.append(f"{k} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                             f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        img_out = DATA / "images" / split / f"{self.folder.name}_{f.stem}.png"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        self.label_path(f, split).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_out), cv2.cvtColor(self.img, cv2.COLOR_RGB2BGR))
        self.label_path(f, split).write_text("\n".join(lines) + ("\n" if lines else ""))
        self.state[f.name] = "saved"
        self.state_path.write_text(json.dumps(self.state))
        self.go(self.i + 1)

    def skip(self):
        f = self.frames[self.i]
        self.state[f.name] = "skipped"
        self.state_path.write_text(json.dumps(self.state))
        self.go(self.i + 1)

    def go(self, k):
        if 0 <= k < len(self.frames):
            self.i = k
            self.load()
        elif k >= len(self.frames):
            self.info.configure(text="all done - close this window")

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    Tool(sys.argv[1] if len(sys.argv) > 1 else ROOT / "dataset_raw" / "perion").run()
