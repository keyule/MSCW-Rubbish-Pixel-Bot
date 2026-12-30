"""On-screen detection: monsters (masked template matching) and the player (name tag).

Templates: templates/mobs/<mob>.png + <mob>_mask.png (white = sprite pixels),
and templates/nametag.png (the player's name-tag text). Mobs are matched facing both ways.
"""
import dataclasses
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# The model's helper threads sleep 1 ms after each look (read when torch loads, further down). By default
# they spin for 0.2 s, so with a look every 0.1 s all day: 7.2 cores for the model instead of 1.9, at the
# same speed (12-30; 0 = asleep at once was slower: 42 ms a look instead of 29).
os.environ.setdefault("KMP_BLOCKTIME", "1")

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"
MOBS = TEMPLATES / "mobs"
# Screen areas covered by UI, ignored when searching (window coords: x0, y0, x1, y1).
UI_MASKS = [(0, 0, 240, 240), (1140, 75, 1382, 245),            # minimap, quest helper
            (290, 660, 862, 762), (940, 655, 1094, 762), (290, 762, 1382, 807)]  # chat, hotkeys, status bar


@dataclass
class Detection:
    name: str
    x: int          # centre, window coords
    y: int
    w: int
    h: int
    score: float
    facing: str     # direction the sprite faces


def _load_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


class MobTemplate:
    def __init__(self, name):
        img = _load_rgb(MOBS / f"{name}.png")
        mask_path = MOBS / f"{name}_mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() \
            else np.full(img.shape[:2], 255, np.uint8)
        self.name = name.split("~")[0]     # "orange_mushroom~2.png": extra pose of the same mob
        # The captured sprite faces right; mirror it for left-facing mobs.
        self.variants = [("right", img, mask), ("left", img[:, ::-1].copy(), mask[:, ::-1].copy())]


SNAILS = ("snail", "blue_snail", "red_snail")


def shell_colour(rgb_patch):
    """Which snail a patch is, by its shell colour: the templates match shell *shape*, which is
    the same for all snails. Returns "snail" (green), "blue_snail", "red_snail" or None."""
    if rgb_patch.size == 0:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb_patch), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    vivid = (s > 110) & (v > 70)
    votes = {"red_snail": int(((h < 7) | (h > 165))[vivid].sum()),
             "blue_snail": int(((h >= 95) & (h <= 125))[vivid].sum()),
             "snail": int(((h >= 30) & (h <= 85))[vivid].sum())}
    best = max(votes, key=votes.get)
    return best if votes[best] >= 25 else None


def recolour(frame, dets):
    for d in dets:
        if d.name in SNAILS:
            c = shell_colour(frame[max(0, d.y - d.h // 2):d.y + d.h // 2, max(0, d.x - d.w // 2):d.x + d.w // 2])
            if c and c != "snail":       # green votes are often just grass behind the shell
                d.name = c
    return dets


def _nms(dets, overlap=0.4):
    dets = sorted(dets, key=lambda d: -d.score)
    keep = []
    for d in dets:
        if all(abs(d.x - k.x) > overlap * (d.w + k.w) or abs(d.y - k.y) > overlap * (d.h + k.h)
               for k in keep):
            keep.append(d)
    return keep


class Detector:
    def __init__(self, mobs=None, threshold=0.47):
        names = mobs or sorted(p.stem for p in MOBS.glob("*.png") if not p.stem.endswith("_mask"))
        self.mobs = [MobTemplate(n) for n in names]
        self.threshold = threshold
        # (private, so not in a fresh download: there it's cut off the screen by use_character)
        general = TEMPLATES / "nametag.png"
        self.tag = self._tag_mask(general) if general.exists() else None

    @staticmethod
    def _tag_mask(path):
        return ((_load_rgb(path).min(axis=2) > 225) * 255).astype(np.uint8)

    def wait_for_character(self, vision, tries=8, pause=1.0, log=print):
        """use_character, again for a while if it's the first time on this PC and the name can't be read. Without
        any name tag the bot could never find itself: it says so instead."""
        said = set()
        once = lambda text: None if text in said else (said.add(text), log(text))
        for i in range(tries):
            frame = vision.frame()
            who = self.use_character(frame, log=once)
            if self.tag is not None:
                return who
            if i + 1 < tries:
                time.sleep(pause)
        h, w = frame.shape[:2]
        size = "" if abs(w - 1382) <= 4 and abs(h - 806) <= 4 else (
            f" The game window is the wrong size ({w}x{h} with its frame, it should be 1382x806): choose "
            "1366x768 in the game's own options.")
        raise RuntimeError("can't read your character's name at the bottom left of the game, so the bot can't find you on "
                           "the screen. Log in with the character, close whatever covers that corner, and start again."
                           + size)

    character = None         # who use_character found (a new map's loop needn't ask again)

    def use_character(self, frame, log=print):
        """Match the name tag of whoever is logged in: read the name off the status bar and
        use templates/nametag_<name>.png - cut from the status bar's name the first time a
        character is seen (same font as the tag above the character; it matched at 0.98).
        A new character used to leave the bot blind (it only knew the first character's tag)."""
        from capture import read_character_name
        got = read_character_name(frame)
        last = TEMPLATES / "last_character.txt"
        if not got:
            # the read fails now and then (chat over it, a pop-up): the generic tag then never
            # matches, the bot can't find itself and doesn't swing once (runs 26, 30: 0 attacks).
            # Use the character from last time instead
            prev = last.read_text().strip() if last.exists() else ""
            path = TEMPLATES / f"nametag_{prev}.png"
            if not prev or not path.exists():
                tags = sorted(TEMPLATES.glob("nametag_*.png"), key=lambda q: q.stat().st_mtime)
                if not tags:
                    log("character: can't read the name on the status bar"
                        + (" - using templates/nametag.png" if self.tag is not None else " yet"))
                    return None
                path, prev = tags[-1], tags[-1].stem[len("nametag_"):]
            self.tag = self._tag_mask(path)
            self._last_player, self.character = None, prev
            log(f"character: can't read the name on the status bar - using the last one, {prev}")
            return prev
        name, (x0, y0, x1, y1) = got
        import difflib                          # (a dropped letter: "SnailFan" read "SnalFan")
        known = [q.stem[len("nametag_"):] for q in TEMPLATES.glob("nametag_*.png")]
        if name not in known and known:
            best = max(known, key=lambda k: difflib.SequenceMatcher(None, k.lower(), name.lower()).ratio())
            if difflib.SequenceMatcher(None, best.lower(), name.lower()).ratio() >= 0.8:
                name = best
        try:
            last.write_text(name)
        except OSError:
            pass
        path = TEMPLATES / f"nametag_{name}.png"
        if not path.exists():
            reg = frame[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3]
            ys, xs = np.nonzero(reg.min(axis=2) > 225)
            if len(xs) < 20:
                log(f"character {name}: couldn't cut its name tag"
                    + (" - using templates/nametag.png" if self.tag is not None else " yet"))
                return name
            cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(
                reg[ys.min():ys.max() + 1, xs.min():xs.max() + 1]), cv2.COLOR_RGB2BGR))
            log(f"character {name}: new - saved its name tag as {path.name}")
        self.tag = self._tag_mask(path)
        self._last_player = None
        log(f"character: {name}")
        self.character = name
        return name

    @staticmethod
    def _hide_ui(frame):
        frame = frame.copy()
        for x0, y0, x1, y1 in UI_MASKS:
            frame[y0:y1, x0:x1] = 0
        return frame

    knows_platforms = False

    def items(self, frame):
        return []                    # template matching doesn't look for drops

    def platforms(self, frame):
        return []

    def monsters(self, frame):
        frame = self._hide_ui(frame)
        dets = []
        for mob in self.mobs:
            for facing, img, mask in mob.variants:
                h, w = img.shape[:2]
                res = cv2.matchTemplate(frame, img, cv2.TM_CCOEFF_NORMED, mask=mask)
                res = np.nan_to_num(res, nan=0, posinf=0, neginf=0)
                ys, xs = np.nonzero(res >= self.threshold)
                for y, x in zip(ys, xs):
                    dets.append(Detection(mob.name, int(x + w // 2), int(y + h // 2), w, h,
                                          float(res[y, x]), facing))
        return recolour(frame, _nms(dets))

    def player(self, frame):
        """Screen position of the player (centre-x, feet-y) from the name tag, or None.

        Searches a window around the last position first (~5 ms), the whole frame if needed.
        """
        last = getattr(self, "_last_player", None)
        if last is not None:
            x, y = last[0], last[1]
            x0, y0 = max(0, x - 260), max(0, y - 160)
            sub = frame[y0:y + 200, x0:x + 260]
            found = self._player_full(sub, offset=(x0, y0))
            if found:
                self._last_player = found
                return found
        found = self._player_full(frame)
        self._last_player = found
        return found

    def _player_full(self, frame, offset=(0, 0)):
        if self.tag is None:
            return None
        if offset == (0, 0):
            frame = self._hide_ui(frame)
        else:
            frame = frame.copy()
            for x0, y0, x1, y1 in UI_MASKS:   # UI masks are in window coords
                ox, oy = offset
                frame[max(0, y0 - oy):max(0, y1 - oy), max(0, x0 - ox):max(0, x1 - ox)] = 0
        white = ((frame.min(axis=2) > 225) * 255).astype(np.uint8)
        h, w = self.tag.shape
        # Pad sideways so a tag cut off at the screen edge can still match.
        white = cv2.copyMakeBorder(white, 0, 0, w, w, cv2.BORDER_CONSTANT, value=0)
        res = cv2.matchTemplate(white, self.tag, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if score < 0.55:
            return None
        return int(x - w + w // 2 + offset[0]), int(y - 4 + offset[1]), float(score)


NOT_MONSTERS = ("player", "climbable", "platform", "item")
IGNORED = set()   # monster kinds to drop entirely (settings.json "ignore_monsters"): kinds the
                  # model sometimes wrongly sees on a map where they don't live (evil eye on HHG II)
ITEM_CONF = 0.3        # drops are small and half hidden in grass: they score lower
ALLOWED = None         # monster kinds that spawn on this map (game data, set_allowed); None = any
_dropped_seen = set()  # kinds already reported as filtered on this map


def set_allowed(kinds, log=print):
    """Only these monster kinds live on the current map (from its spawn list) - anything else
    the model reports is a misreading. None switches the filter off (no game data)."""
    global ALLOWED
    ALLOWED = set(kinds) if kinds is not None else None
    _dropped_seen.clear()
    if ALLOWED is not None:
        log(f"[detect] monsters on this map (game data): {', '.join(sorted(ALLOWED)) or 'none'}")


_misreads = set()


def take_misreads():
    """Kinds dropped as misreadings since the last call (the model saw a monster that doesn't
    live on this map: a frame worth labelling)."""
    out = set(_misreads)
    _misreads.clear()
    return out


def allowed_name(name):
    """The kind to use for a detection on this map, or None to drop it. A kind that doesn't
    spawn here but shares its family (last word) with one that does is renamed - a dark stump
    where only stumps live is a stump the model misnamed, still a monster to hit."""
    if ALLOWED is None or name in ALLOWED:
        return name
    fam = name.rsplit("_", 1)[-1]
    same = sorted(a for a in ALLOWED if a.rsplit("_", 1)[-1] == fam)
    if same:
        return same[0]
    _misreads.add(name)                     # picked up by the hunter: the frame goes to Learn
    if name not in _dropped_seen:
        _dropped_seen.add(name)
        print(f"[detect] ignoring '{name}': it doesn't spawn on this map (a misreading)")
    return None


class YoloDetector(Detector):
    """Monsters from the trained YOLO model; player still from the name tag."""

    def __init__(self, weights="runs/detect/runs/maple/weights/best.pt", conf=0.5, imgsz=960):
        from ultralytics import YOLO
        super().__init__()
        w = Path(weights)
        self.model = YOLO(str(w if w.is_absolute() else Path(__file__).resolve().parents[1] / w))
        self.conf = conf
        self.imgsz = imgsz

    def _detect(self, frame):
        """One model pass per frame, shared by monsters() and climbables()."""
        if getattr(self, "_cache_id", None) is frame:
            return self._cache
        res = self.model.predict(frame[..., ::-1], imgsz=self.imgsz, conf=min(self.conf, ITEM_CONF),
                                 device="cpu", verbose=False)[0]
        out = []
        # maple6 and older were trained with Shrooms labelled "orange_mushroom" (the real Orange
        # Mushroom is a different monster: big, white body, spotted cap)
        fix = {"orange_mushroom": "shroom"} if "shroom" not in res.names.values() else {}
        for (x0, y0, x1, y1), c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                                         res.boxes.conf.tolist()):
            if s < (ITEM_CONF if res.names[int(c)] == "item" else self.conf):
                continue
            name = fix.get(res.names[int(c)], res.names[int(c)])
            out.append((name, Detection(name, int((x0 + x1) / 2),
                        int((y0 + y1) / 2), int(x1 - x0), int(y1 - y0), float(s), "?"),
                        (int(x0), int(y0), int(x1), int(y1))))
        self._cache_id, self._cache = frame, out
        return out

    def player(self, frame):
        """Name tag first (exact, and it's only ours); if it's hidden (behind foreground
        trees, bushes, a dialog), the model's "player" box nearest where we last were - other
        players get "player" boxes too, so never jump far from the last known spot."""
        last = getattr(self, "_last_seen", None)
        found = super().player(frame)
        if found:
            self._last_seen = found
            return found
        if last is None:
            return None
        boxes = [b for name, _, b in self._detect(frame) if name == "player"]
        near = [b for b in boxes if abs((b[0] + b[2]) / 2 - last[0]) < 120 and abs(b[3] - last[1]) < 80]
        if not near:
            return None
        b = min(near, key=lambda b: abs((b[0] + b[2]) / 2 - last[0]))
        found = ((b[0] + b[2]) // 2, b[3] - 2, 0.5)
        self._last_seen = found
        return found

    @property
    def knows_climbables(self):
        return "climbable" in self.model.names.values()

    def monsters(self, frame):
        out = []
        for name, d, _ in self._detect(frame):
            if name in NOT_MONSTERS or name in IGNORED:
                continue
            kind = allowed_name(name)
            if kind is None:
                continue
            if kind != name:
                d = dataclasses.replace(d, name=kind)
            out.append(d)
        return out

    @property
    def knows_platforms(self):
        return "platform" in self.model.names.values()

    def items(self, frame):
        """Drops lying on the ground (mesos, shells, ...) as Detections (centre, size)."""
        return [d for name, d, _ in self._detect(frame) if name == "item"
                and not any(x0 <= d.x <= x1 and y0 <= d.y <= y1 for x0, y0, x1, y1 in UI_MASKS)]

    def platforms(self, frame):
        """Walkable platform tops seen on screen: [(x0, x1, surface_y, score)] in screen px.
        The training boxes run from ~10 px above the surface to ~14 px below it."""
        return [(b[0], b[2], b[1] + 10, d.score) for name, d, b in self._detect(frame) if name == "platform"]

    def climbables(self, frame):
        """Ropes and ladders as ropes.Rope (screen x centre, top, bottom)."""
        from ropes import Rope
        return [Rope((b[0] + b[2]) // 2, b[1], b[3])
                for name, _, b in self._detect(frame) if name == "climbable"]


def draw(frame, monsters, player=None):
    out = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for d in monsters:
        cv2.rectangle(out, (d.x - d.w // 2, d.y - d.h // 2), (d.x + d.w // 2, d.y + d.h // 2), (0, 0, 255), 2)
        cv2.putText(out, f"{d.name} {d.score:.2f}", (d.x - d.w // 2, d.y - d.h // 2 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    if player:
        cv2.circle(out, player[:2], 6, (0, 255, 0), -1)
        cv2.putText(out, "player", (player[0] + 8, player[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


if __name__ == "__main__":
    import sys
    import time

    from capture import Vision

    v = Vision()
    det = Detector()
    frame = v.frame()
    t = time.time()
    mobs = det.monsters(frame)
    p = det.player(frame)
    print(f"detect took {(time.time() - t) * 1000:.0f} ms")
    print("player:", p)
    for m in mobs:
        print(f"  {m.name} at ({m.x},{m.y}) score={m.score:.3f} facing {m.facing}")
    out = sys.argv[1] if len(sys.argv) > 1 else "detect.png"
    cv2.imwrite(out, draw(frame, mobs, p))
    print("saved", out)


def monster_bars(frame, region=None):
    """HP bars monsters show after being hit: a black-framed bar, pure green for HP left and
    dark red for HP lost. Returns [(x0, x1, y, fraction_left)] in window px. A bar that's
    gone, or empty, means the monster died. region=(x0, y0, x1, y1) limits the search."""
    x0, y0, x1, y1 = region or (0, 30, frame.shape[1], frame.shape[0] - 30)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    sub = frame[y0:int(y1), x0:int(x1)].astype(np.int16)
    if sub.size == 0:
        return []
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    green = (g >= 200) & (r <= 60) & (b <= 60)
    red = (r >= 90) & (r <= 200) & (g <= 30) & (b <= 30)
    dark = (r < 50) & (g < 50) & (b < 50)
    out = []
    for yy in range(1, sub.shape[0] - 1):
        fill = green[yy] | red[yy]
        if fill.sum() < 20:
            continue
        xs = np.nonzero(fill)[0]
        # split into runs, keep runs of 20+ px with a dark frame line just above or below
        breaks = np.nonzero(np.diff(xs) > 1)[0]
        for seg in np.split(xs, breaks + 1):
            if len(seg) < 20:
                continue
            a, c = seg[0], seg[-1] + 1
            framed = dark[yy - 1, a:c].mean() > 0.6 or dark[yy + 1, a:c].mean() > 0.6 \
                or (yy >= 2 and dark[yy - 2, a:c].mean() > 0.6)
            if not framed:
                continue
            frac = float(green[yy, a:c].sum()) / (c - a)
            bx0, by = a + x0, yy + y0
            if any(abs(bx0 - o[0]) < 6 and abs(by - o[2]) < 6 for o in out):
                continue                                  # same bar, next row down
            out.append((int(bx0), int(c + x0), int(by), round(frac, 3)))
    return out
