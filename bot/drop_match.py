"""Find drops on the ground by their exact game image (no model).

A drop lies on the floor as its item's iconRaw image, 1:1, pixel for pixel, so plain template
matching finds it reliably - as long as we know which items to look for. Those are:
  - mesos (always: the 4 meso bags, every frame of their spin)
  - the items picked up on this map before: the pickup messages ("Red Snail Shell x1 earned")
    name them; the name is looked up in the game's strings for the item id, and the image comes
    from templates/wz_items (wz_items.py). Remembered in layouts/<map>_drops.json.
Only a band around our own floor is searched (the hunter only walks to drops on its level),
a few times a second, so it costs a few ms.
"""
import glob
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "Data"
ICONS = ROOT / "templates" / "wz_items"
MAX_DIFF = 25.0      # RMS colour difference (0-255) over the compared pixels to count as a match
TOP_PART = 0.55      # share of the image (from its top) compared: grass hides the rest
BAND = 40            # px above and below the drop line searched
EVERY = 1.0           # s between searches (the result is reused in between). Each takes ~0.18 s of a core
                      # with 33 pictures; the model looks for drops too, in every look
_names = None


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def item_names():
    """normalised game name -> item id (Etc, Use, equipment), from String.wz."""
    global _names
    if _names is None:
        import wzread
        s = wzread.WzFile(glob.glob(str(DATA / "String" / "String_0*.wz"))[0])
        out = {}

        def walk(node):
            for k, v in node.items():
                if isinstance(v, dict):
                    if k.isdigit() and isinstance(v.get("name"), str):
                        out.setdefault(norm(v["name"]), int(k))
                    else:
                        walk(v)
        for img in ("Etc.img", "Consume.img", "Eqp.img"):
            walk(s.image(img))
        _names = out
    return _names


def icon_path(item_id):
    pad = f"{item_id:08d}"
    for f in ICONS.glob(f"*/{pad}.png"):
        return f
    return None


def load_icon(path):
    """(rgb, mask, dx, dy, w, h): the compared part of the image (cut to its solid pixels and
    its top TOP_PART), where that part sits in the whole image, and the image's size."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[2] != 4:
        return None
    rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)         # hunter frames are RGB
    mask = (im[..., 3] > 200).astype(np.uint8)                  # solid pixels only (edges blend)
    ys, xs = np.nonzero(mask)
    if len(ys) < 60:
        return None
    # drops lie in the grass: blades in front hide their lower part more often than not, so
    # only the top part of the image is compared (cut to it: smaller is faster to search)
    y0, x0, x1 = ys.min(), xs.min(), xs.max() + 1
    y1 = y0 + max(6, int((ys.max() + 1 - y0) * TOP_PART))
    part, m = np.ascontiguousarray(rgb[y0:y1, x0:x1]), np.ascontiguousarray(mask[y0:y1, x0:x1])
    if m.sum() < 40:
        return None
    return part, m, int(x0), int(y0), im.shape[1], im.shape[0]


class DropMatcher:
    def __init__(self, map_key):
        self.path = ROOT / "layouts" / f"{map_key}_drops.json"
        self.known = {}                    # name -> item id
        try:
            self.known = json.loads(self.path.read_text())
        except (OSError, ValueError):
            pass
        self.templates = []                # (name, rgb, mask)
        for f in sorted((ICONS / "meso").glob("*.png")):
            t = load_icon(f)
            if t:
                self.templates.append(("mesos", *t))
        for name, iid in self.known.items():
            self._add(name, iid)
        self._last, self._found = 0.0, []

    def _add(self, name, iid):
        f = icon_path(iid)
        t = load_icon(f) if f else None
        if t:
            self.templates.append((name, *t))
            return True
        return False

    def learn(self, names):
        """Item names from the pickup messages: start looking for any new ones."""
        new = False
        for name in names:
            if name in self.known:
                continue
            try:
                iid = item_names().get(norm(name))
            except Exception:
                return
            if iid is None:
                continue                   # an OCR misspelling, or not an item we have images of
            self.known[name] = iid
            if self._add(name, iid):
                print(f"[drops] learned what {name} looks like on the ground (item {iid})")
                new = True
        if new:
            try:
                self.path.write_text(json.dumps(self.known, indent=1))
            except OSError:
                pass

    def find(self, frame, line_y, now=None):
        """Drops whose bottom sits near screen row line_y: [(name, x, y, w, h, diff)], x/y the
        whole image's centre. Throttled to every EVERY s (the last result in between)."""
        now = now or time.time()
        if now - self._last < EVERY:
            return self._found
        self._last = now
        self._found = self.search(frame, line_y)
        return self._found

    def search(self, frame, line_y):
        H, W = frame.shape[:2]
        tall = max((t[6] for t in self.templates), default=0)
        y0, y1 = max(0, int(line_y - BAND - tall)), min(H, int(line_y + BAND))
        band = np.ascontiguousarray(frame[y0:y1])
        found = []
        for name, rgb, mask, dx, dy, w, h in list(self.templates):
            ph, pw = rgb.shape[:2]
            if band.shape[0] < ph or band.shape[1] < pw:
                continue
            sq = cv2.matchTemplate(band, rgb, cv2.TM_SQDIFF, mask=mask)
            diff = np.sqrt(np.maximum(sq, 0) / (mask.sum() * 3))    # RMS colour difference
            for yy, xx in zip(*np.nonzero(diff < MAX_DIFF)):
                found.append((float(diff[yy, xx]), name, xx - dx + w / 2, y0 + yy - dy + h / 2, w, h))
        found.sort()
        keep = []
        for d, name, x, y, w, h in found:              # best first; one hit per spot
            if all(abs(x - k[1]) > max(w, k[3]) * 0.6 or abs(y - k[2]) > max(h, k[4]) * 0.6 for k in keep):
                keep.append((name, x, y, w, h, d))
        return keep

    # ---- in the background: the hunter's loop never waits for a search
    def start(self, get_state):
        """get_state() -> (frame, line_y, when, *extra) or None. Results: self.latest() -
        (when, drops, line_y, extra): extra is handed back as given (the caller's position)."""
        import threading
        self._state, self._stop = get_state, threading.Event()
        self._result = (0.0, [])
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                st = self._state()
                if st is not None and self.templates:
                    frame, line_y, when, *extra = st
                    self._result = (when, self.search(frame, line_y), line_y, tuple(extra))
            except Exception as e:
                print(f"[drops] search failed: {e}")
            self._stop.wait(max(0.02, EVERY - (time.time() - t)))

    def latest(self, max_age=EVERY + 0.5):
        """The last background result if its frame is recent: (when, drops, line_y, extra) or None."""
        r = getattr(self, "_result", None)
        if not r or len(r) < 4 or time.time() - r[0] > max_age:
            return None
        return r

    def stop(self):
        if getattr(self, "_stop", None):
            self._stop.set()
