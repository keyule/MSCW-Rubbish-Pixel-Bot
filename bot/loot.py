"""Loot recognition: read the game's pickup messages ("Blue Snail Shell x1 earned. (Etc)",
"You have gained mesos (+12)") from the bottom-right of the screen with OCR.

That says exactly what was picked up and when, so the hunter can count loot, show it in the
app, and keep sweeping a kill spot while things are still being picked up there.

Messages stack upward and fade, so each read is lined up with the previous one: only lines
below the overlap are new. Runs in its own thread on the latest frame the hunter grabbed
(OCR takes ~0.2 s, too slow for the main loop).
"""
import difflib
import re

import cv2
import numpy as np
import threading
import time

MSG_BOX = (1100, 520, 1380, 662)          # x0, y0, x1, y1 in window px (bottom-right message area)
ITEM = re.compile(r"^(.+?)\s*[xX×]\s*(\d+)\s*earned", re.I)
MESOS = re.compile(r"mesos\s*\(\+?\s*([\d,\.]+)\)", re.I)
EXP = re.compile(r"received\s*e\s*x\s*p", re.I)
TEXT_MIN, TEXT_GREY = 200, 30       # message letters: every channel >= 200, nearly grey


# drops on the early maps; OCR'd names snap to these when close (others are kept as read)
KNOWN = ["Snail Shell", "Blue Snail Shell", "Red Snail Shell", "Orange Mushroom Cap",
         "Green Mushroom Cap", "Red Potion", "Orange Potion", "White Potion", "Blue Potion",
         "Mana Elixir", "Squishy Liquid", "Leaf", "Tree Branch", "Pig's Head", "Pig's Ribbon",
         "Sera's Mirror", "Roger's Apple"]


def parse(line):
    """('item', name, n) | ('mesos', None, n) | ('exp', None, 0) | None for garbled/other lines."""
    m = ITEM.search(line)
    if m:
        name = m.group(1).strip()
        if sum(ch.isalpha() or ch in " '-." for ch in name) < 0.85 * len(name) or len(name) < 3:
            return None                    # garbled ("-J.:g x1 earned"): read again next time
        return ("item", name, int(m.group(2)))
    m = MESOS.search(line)
    if m and not re.search(r"a\s*[il1]\s*ned", line, re.I):
        return None                        # "Y:Jay :++:c mesos (+40)": a garbled copy of a pickup
    if m:
        try:
            return ("mesos", None, int(re.sub(r"[^\d]", "", m.group(1))))
        except ValueError:
            return None
    if EXP.search(line):
        return ("exp", None, 0)
    return None


def norm(text):
    """OCR drops and adds spaces and misreads a letter now and then: compare loosely."""
    return re.sub(r"[^a-z0-9+]", "", text.lower())


def same(a, b):
    a, b = norm(a), norm(b)
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):      # amounts must match exactly
        return False
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8


def new_lines(prev, now):
    """Lines in `now` that weren't in `prev`, with messages scrolling up and old ones fading:
    the longest tail of prev that matches the head of now is the overlap."""
    for k in range(min(len(prev), len(now)), 0, -1):
        if all(same(a, b) for a, b in zip(prev[-k:], now[:k])):
            return now[k:]
    return now


class LootLog:
    def __init__(self, get_frame, log=print, every=0.7):
        self.get_frame = get_frame          # () -> latest RGB frame or None
        self.log = log
        self.every = every
        self.items = {}                     # name -> count
        self.mesos = 0
        self.pickups = 0
        self.exp_events = 0                 # "You received EXP" lines: one per kill
        self.last_exp_event = 0.0
        self.recent = []                    # (time, text) newest last
        self.last_pickup = 0.0
        self._prev = []
        self._stop = threading.Event()
        self._ocr = None
        self.ok = True
        threading.Thread(target=self._run, daemon=True).start()

    def canonical(self, name):
        """Merge OCR spellings of the same item ("Blue Snail Shell" / "lueSrail Shell")."""
        ratio = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
        known = max(KNOWN, key=lambda k: ratio(k, name))
        if ratio(known, name) >= 0.75:
            return known
        best = max(self.items, key=lambda k: difflib.SequenceMatcher(None, norm(k), norm(name)).ratio(),
                   default=None)
        if best and difflib.SequenceMatcher(None, norm(best), norm(name)).ratio() >= 0.6:
            if name.count(" ") > best.count(" "):           # keep the better-spaced spelling
                self.items[name] = self.items.pop(best)
                return name
            return best
        return name

    KEEP = 1.5      # s a message is remembered after it was last read (one missed OCR read)

    def fresh(self, texts):
        """Which of the lines read now are new messages. A message stays on screen for
        several seconds and the OCR loses it now and then (a monster or bright background
        behind the text), so lines are matched against the messages read in the last few
        seconds: only copies beyond those already known count. Two kills in a row give two
        identical "You received EXP (+4)" lines - the second copy is new."""
        now = time.time()
        active = [m for m in getattr(self, "_active", []) if now - m["seen"] <= self.KEEP]
        out = []
        used = set()
        for text in texts:
            match = next((i for i, m in enumerate(active) if i not in used and same(m["text"], text)), None)
            if match is None:
                active.append({"text": text, "seen": now})
                used.add(len(active) - 1)
                out.append(text)
            else:
                used.add(match)
                active[match]["seen"] = now
        self._active = active
        return out

    def stop(self):
        self._stop.set()

    @staticmethod
    def text_only(crop):
        """The messages are light grey/white letters: keep only those, black on white, at 2x.
        On a bright background (the rock of Excavation Site I's bottom floor) the OCR found
        nothing in the plain picture - two runs counted 0 kills - but reads this at 0.9."""
        c = crop.astype(np.int16)
        lo, hi = c.min(axis=2), c.max(axis=2)
        img = np.full(crop.shape[:2], 255, np.uint8)
        img[(lo >= TEXT_MIN) & (hi - lo <= TEXT_GREY)] = 0
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        return np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))

    def read(self, frame, plain=False):
        """Message lines in the box. Reads the text-only picture; plain=True the picture as
        it is (white clouds behind the text can swallow letters in the text-only one)."""
        x0, y0, x1, y1 = MSG_BOX
        crop = frame[y0:y1, x0:x1]
        res, _ = self._ocr(np.ascontiguousarray(crop[..., ::-1]) if plain else self.text_only(crop))
        lines = []
        for box, text, score in sorted(res or [], key=lambda r: r[0][0][1]):   # top to bottom
            p = parse(text) if float(score) > 0.6 else None
            if p:
                lines.append((text.strip(), p))
        return lines

    def _run(self):
        try:
            from capture import make_ocr
            self._ocr = make_ocr()
        except Exception as e:                 # OCR not available: loot just isn't counted
            self.ok = False
            self.log(f"[loot] pickup messages can't be read ({e})")
            return
        while not self._stop.is_set():
            t = time.time()
            frame = self.get_frame()
            if frame is not None and frame.shape[0] >= MSG_BOX[3] and frame.shape[1] >= MSG_BOX[2]:
                self._n = getattr(self, "_n", 0) + 1
                try:
                    lines = self.read(frame, plain=self._n % 3 == 0)     # (mostly text-only)
                except Exception as e:
                    lines = None
                    if not getattr(self, "_err_said", False):
                        self._err_said = True
                        self.log(f"[loot] reading the messages failed: {e}")
                if lines is not None:
                    texts = [l[0] for l in lines]
                    for text in self.fresh(texts):
                        kind, name, n = dict(lines)[text]
                        if kind == "item":
                            name = self.canonical(name)
                            self.items[name] = self.items.get(name, 0) + n
                        elif kind == "mesos":
                            self.mesos += n
                        else:
                            self.exp_events += 1
                            self.last_exp_event = time.time()
                            continue
                        self.pickups += 1
                        self.last_pickup = time.time()
                        self.recent = (self.recent + [(time.time(), text)])[-30:]
                        self.log(f"[loot] {text}")
                    self._prev = texts
            self._stop.wait(max(0.05, self.every - (time.time() - t)))


if __name__ == "__main__":
    # self-test on saved screenshots: python bot/loot.py dataset_raw/drops/*.png
    import sys
    import cv2
    frames = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in sorted(sys.argv[1:])]
    it = iter(frames)
    box = {"f": True}

    def nxt():
        box["f"] = next(it, None)
        return box["f"]
    L = LootLog(nxt, every=0.0)
    while box["f"] is not None or not L._ocr:
        time.sleep(0.2)
    time.sleep(1)
    print("items:", L.items, "mesos:", L.mesos, "pickups:", L.pickups)
