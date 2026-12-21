"""Read the map layout from the minimap and plan routes between platforms.

Platforms are found as grass tops: bright green minimap pixels with no terrain directly
above. Each platform is a horizontal run (x0, x1, surface y). The player dot sits a fixed
distance above the surface it stands on (DOT_ABOVE_SURFACE), so a platform's "level" is
directly comparable to the player's minimap y.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


def usable_rope(c):
    """A mapped rope/ladder worth planning with: not found to lead nowhere, and - unless the
    bot has climbed it - not doubted by the detector (in view many times, never detected)."""
    return not c.get("dead") and (c.get("verified") or not c.get("doubted"))


DOT_ABOVE_SURFACE = 6.5   # player dot centre is this many minimap px above the grass line
MIN_WIDTH = 4             # ignore grass runs narrower than this (decorations)


@dataclass(eq=False)   # identity equality: platforms go in sets / dicts
class Platform:
    id: int
    x0: float
    x1: float
    y: float                      # surface y in minimap px
    visits: int = 0
    last_visit: float = 0.0
    profile: tuple = ()           # ((x, surface y), ...) along the platform: slopes aren't flat

    @property
    def level(self):              # average player-dot y when standing here
        return self.y - DOT_ABOVE_SURFACE

    def level_at(self, x):
        """Player-dot y when standing at x (follows slopes)."""
        prof = self.profile
        if not prof:
            return self.level
        # (plain Python: np.interp on one value at a time was most of route planning's time -
        # ~50,000 calls after every move on Perion)
        if x <= prof[0][0]:
            y = prof[0][1]
        elif x >= prof[-1][0]:
            y = prof[-1][1]
        else:
            y = prof[-1][1]
            for (xa, ya), (xb, yb) in zip(prof, prof[1:]):
                if x <= xb:
                    y = ya if xb == xa else ya + (yb - ya) * (x - xa) / (xb - xa)
                    break
        return float(y) - DOT_ABOVE_SURFACE

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    def contains(self, x, dot_y, tol=2.5):
        return self.x0 - 1.5 <= x <= self.x1 + 1.5 and abs(dot_y - self.level_at(x)) <= tol


def grass_mask(mm):
    m = mm.astype(int)
    r, g, b = m[..., 0], m[..., 1], m[..., 2]
    return (g > 110) & (g > r + 25) & (g > b + 35)


LADDER_MIN = 6       # minimap px: shortest line under a platform taken as a ladder / rope
LADDER_CONTRAST = 6  # luminance difference from the background on both sides
LADDER_GAP = 14      # px below a platform's grass the line may start (the platform's own body)
LADDER_REACH = 7.5   # px a ladder's lower end may hang above the floor below (a jump grabs it)


def find_minimap_ladders(mm, platforms, icons=()):
    """Ladders and ropes drawn on the minimap: thin (1-3 px) vertical lines hanging under a
    platform, a few shades off the background on both sides (Kerning City Middle Forest II's
    ladder: a dark-grey 3 px column under a small platform - the trained model can't see
    ladders at all). Lines are looked for only *under* platforms: tree trunks stand on them.

    Returns [(x, top_platform, bottom_platform, reach)] in minimap px: climb from
    bottom_platform (its lower end hangs `reach` px above that floor) up to top_platform."""
    m = mm.astype(np.int16)
    lum = m.mean(axis=2)
    h, w = lum.shape
    blocked = np.zeros((h, w), bool)
    for (ix, iy) in icons:                      # player dot, NPCs, portals: not ladders
        blocked[max(0, int(iy) - 6):int(iy) + 7, max(0, int(ix) - 6):int(ix) + 7] = True
    side = np.zeros_like(lum)
    side[:, 2:-2] = (lum[:, :-4] + lum[:, 4:]) / 2
    flat = np.zeros((h, w), bool)
    flat[:, 2:-2] = np.abs(lum[:, :-4] - lum[:, 4:]) <= LADDER_CONTRAST   # same background both sides
    line = (np.abs(lum - side) >= LADDER_CONTRAST) & flat & ~blocked
    green = (m[..., 1] > 110) & (m[..., 1] > m[..., 0] + 25)
    line &= ~green & (lum < 180)               # not grass, not white tree trunks
    found = []
    for top in platforms:
        x0, x1, ys = int(top.x0), int(top.x1), int(round(top.y))
        for x in range(max(2, x0 + 1), min(w - 2, x1)):
            col = line[:, x]
            y = ys + 1
            while y < min(h, ys + LADDER_GAP) and not col[y]:
                y += 1
            y_start = y
            while y < h and col[y]:
                y += 1
            if y - y_start < LADDER_MIN or y_start >= ys + LADDER_GAP:
                continue
            y_end = y                            # first pixel below the line
            below = [q for q in platforms if q is not top and q.x0 - 1 <= x <= q.x1 + 1
                     and -1 <= q.y - y_end <= LADDER_REACH + 1]
            if not below:
                continue
            q = min(below, key=lambda q: q.y)
            found.append((x, top, q, max(0.0, q.y - y_end)))
    # a 2-3 px wide ladder gives a line per column: keep the middle one of each group
    found.sort(key=lambda f: (f[1].y, f[0]))
    out = []
    for f in found:
        if out and out[-1][-1][1] is f[1] and f[0] - out[-1][-1][0] <= 3:
            out[-1].append(f)
        else:
            out.append([f])
    return [g[len(g) // 2] for g in out]


def find_platforms(mm, icons=()):
    """Return a list of Platform from a minimap RGB crop."""
    grass = grass_mask(mm)
    # mask out marker icons (player dot, NPCs, portals) so they don't split or fake platforms
    for (ix, iy) in icons:
        grass[max(0, int(iy) - 5):int(iy) + 6, max(0, int(ix) - 5):int(ix) + 6] = False
    top = grass.copy()
    top[1:] &= ~grass[:-1]          # keep only the top edge of each grass band
    h, w = top.shape
    runs = []
    for y in range(h):
        xs = np.nonzero(top[y])[0]
        if len(xs) == 0:
            continue
        start = prev = xs[0]
        for x in list(xs[1:]) + [None]:
            if x is None or x - prev > 2:      # allow 1 px gaps in the grass
                if prev - start + 1 >= 2:
                    runs.append([start, prev, y])
                if x is not None:
                    start = x
            if x is not None:
                prev = x
    # merge runs that continue each other within 1 px of height (gentle slopes / noise)
    runs.sort(key=lambda r: (r[0], r[2]))
    merged = []
    for x0, x1, y in runs:
        for m in merged:
            if abs(m[2] - y) <= 1 and x0 <= m[1] + 3 and x1 >= m[0] - 3:
                m[0], m[1] = min(m[0], x0), max(m[1], x1)
                m[2] = y                      # follow the slope: compare the next run to this one
                m[3].append((x1 - x0 + 1, y))
                m[4].append((x0, x1, y))
                break
        else:
            merged.append([x0, x1, y, [(x1 - x0 + 1, y)], [(x0, x1, y)]])
    plats = []
    m = mm.astype(int)
    for x0, x1, _, parts, segs in merged:
        if x1 - x0 + 1 < MIN_WIDTH:
            continue
        y = sum(n * yy for n, yy in parts) / sum(n for n, _ in parts)
        # Real platforms have dirt under the grass; bush and tree tops are green all the way down.
        # check the first few rows under the grass: small ledges have only 1-2 px of dirt
        best = 0.0
        for dy in (1, 2, 3):
            below = m[min(h - 1, int(round(y)) + dy), int(x0):int(x1) + 1]
            dirt = (below[:, 0] >= below[:, 1] - 12) & (below[:, 0] > below[:, 2] + 8)
            best = max(best, dirt.mean())
        if best < 0.5:
            continue
        prof = tuple(sorted((float((a + b) / 2), float(yy)) for a, b, yy in segs))
        plats.append((float(x0), float(x1), float(y), prof))
    plats.sort(key=lambda p: (p[2], p[0]))
    return [Platform(i, x0, x1, y, profile=prof) for i, (x0, x1, y, prof) in enumerate(plats)]


def set_dot_offset(value):
    """The dot-to-surface gap differs per map (6.5 on Snail Hunting Ground I, ~9.3 on III)."""
    global DOT_ABOVE_SURFACE
    DOT_ABOVE_SURFACE = float(value)


def measure_dot_offset(platforms, x, dot_y):
    """Gap between the player dot and the surface of the nearest platform right under it,
    or None. Bush/tree tops were already filtered out of `platforms`."""
    best = None
    for p in platforms:
        if not (p.x0 - 1 <= x <= p.x1 + 1) or not p.profile:
            continue
        xs = [a for a, _ in p.profile]
        ys = [b for _, b in p.profile]
        surface = float(np.interp(x, xs, ys))
        gap = surface - dot_y
        if 3 <= gap <= 14 and (best is None or gap < best):
            best = gap
    return best


def platform_at(platforms, x, dot_y):
    hits = [p for p in platforms if p.contains(x, dot_y)]
    return min(hits, key=lambda p: abs(dot_y - p.level_at(x))) if hits else None


def draw_platforms(mm, platforms, scale=6, player=None, climbables=()):
    big = cv2.resize(cv2.cvtColor(mm, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    for p in platforms:
        y = int(p.y * scale)
        cv2.line(big, (int(p.x0 * scale), y), (int((p.x1 + 1) * scale), y), (255, 0, 255), 3)
        cv2.putText(big, str(p.id), (int(p.x0 * scale), y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1)
    for c in climbables:
        cv2.line(big, (int(c["x"] * scale), int((c["bottom"] + DOT_ABOVE_SURFACE) * scale)),
                 (int(c["x"] * scale), int((c["top"] + DOT_ABOVE_SURFACE) * scale)), (0, 255, 255), 3)
    if player:
        cv2.circle(big, (int(player[0] * scale), int(player[1] * scale)), 8, (0, 0, 255), 2)
    return big


class MapGraph:
    """Platforms plus the moves between them, for route planning.

    Moves: ("walk", x)      walk/jump along to an adjacent platform at about the same height
           ("climb", x)     climb a learned rope/ladder at x
           ("drop", x)      stand at x and drop through to the platform below
           ("walk_off", x)  walk past an edge at x and fall to a lower platform
    """

    STEP_UP = 7.5      # minimap px a jump can climb (ground-floor steps of ~7 were jumped in tests)
    GAP = 4            # horizontal gap (minimap px) a walk/jump can cross
    JUMP_UP = 4.3      # straight jump up through a one-way platform above: the jump rises
                       # 74-80 screen px (~4.6-5 px); 5.5 planned jumps that never made it
    JUMP_GAP = 9       # running jump across a gap (minimap px)
    BRIDGE_GAP = 16    # same-height gap worth trying to walk across (bridges aren't grass)

    def __init__(self, platforms, climbables=(), banned=()):
        self.platforms = list(platforms)
        self.banned = set(banned)     # (from id, to id, kind) moves that failed in practice
        self.climbables = [c for c in climbables
                           if c.get("top_known", True) and usable_rope(c)]
        # A rope seen standing on the floor right next to a known platform at the same height:
        # the floor continues to it (the minimap often doesn't draw big dirt/berry platforms as
        # grass, so we only know a narrow ledge of them). Extend the platform under the rope.
        for c in climbables:
            if not usable_rope(c):
                continue
            on = platform_at(self.platforms, c["x"], c["bottom"])
            if on:      # make sure there's room to stand on the rope's spot, not just near it
                on.x0, on.x1 = min(on.x0, c["x"] - 2), max(on.x1, c["x"] + 2)
                continue
            near = [p for p in self.platforms
                    if abs(p.level_at(min(max(c["x"], p.x0), p.x1)) - c["bottom"]) <= 2
                    and min(abs(c["x"] - p.x0), abs(c["x"] - p.x1)) <= 8]
            if near:
                p = min(near, key=lambda p: min(abs(c["x"] - p.x0), abs(c["x"] - p.x1)))
                p.x0, p.x1 = min(p.x0, c["x"] - 2), max(p.x1, c["x"] + 2)
        # every learned climbable top is a standable spot even if the minimap didn't show grass
        for c in self.climbables:
            on = platform_at(self.platforms, c["x"], c["top"])
            if on:      # you get off a rope a px or so to its side: include that spot
                on.x0, on.x1 = min(on.x0, c["x"] - 2), max(on.x1, c["x"] + 2)
            else:
                y = c["top"] + DOT_ABOVE_SURFACE
                self.platforms.append(Platform(len(self.platforms), c["x"] - 3, c["x"] + 3, y))

    def at(self, x, dot_y):
        return platform_at(self.platforms, x, dot_y)

    def moves(self, p):
        out = []
        rope_tops = [c["x"] for c in self.climbables if p.contains(c["x"], c["top"], tol=3)]
        for c in self.climbables:
            if p.contains(c["x"], c["top"], tol=3):
                q = platform_at(self.platforms, c["x"], c["bottom"])
                if q and q is not p:
                    out.append((q, ("descend", c["x"])))
        for c in self.climbables:
            if p.contains(c["x"], c["bottom"], tol=3):
                q = platform_at(self.platforms, c["x"], c["top"])
                if q and q is not p:
                    out.append((q, ("climb", c["x"])))
        for q in self.platforms:
            if q is p:
                continue
            lo, hi = max(p.x0, q.x0), min(p.x1, q.x1)
            overlap = hi - lo                            # > 0: one is above the other
            gap_right = q.x0 - p.x1                      # > 0: q starts right of p
            gap_left = p.x0 - q.x1                       # > 0: q ends left of p
            dy = q.level - p.level                       # > 0: q is lower
            if overlap >= 2:
                # stacked platforms
                if dy < 0 and -dy <= self.JUMP_UP:
                    out.append((q, ("jump_up", (lo + hi) / 2)))       # jump up through it
                elif dy > self.STEP_UP:
                    # pressing Down on a rope top grabs the rope, so drop away from ropes
                    spots = [lo + i * 0.5 for i in range(int(overlap * 2) + 1)]
                    spots = [x for x in spots if all(abs(x - r) > 3.5 for r in rope_tops)]
                    if spots:
                        mid = (lo + hi) / 2
                        out.append((q, ("drop", min(spots, key=lambda x: abs(x - mid)))))
                elif abs(dy) <= self.STEP_UP:
                    out.append((q, ("walk", (lo + hi) / 2)))
                continue
            # side by side
            gap, side = (gap_right, "right") if gap_right >= gap_left else (gap_left, "left")
            if gap <= 2 and -2.5 <= dy <= self.STEP_UP:
                # touching (minimap rendering leaves ~1 px seams): just walk over
                out.append((q, ("walk", q.x0 + 2.5 if side == "right" else q.x1 - 2.5)))
            elif gap <= self.JUMP_GAP and -self.JUMP_UP - 1 <= dy <= self.STEP_UP + 4:
                # a real gap, or a step up too high to walk: running jump across
                # running jump across the gap
                out.append((q, ("jump_" + side, p.x1 - 0.5 if side == "right" else p.x0 + 0.5)))
            elif gap <= self.BRIDGE_GAP and abs(dy) <= 1.5:
                # same height, wider gap: usually a bridge or floor the minimap doesn't draw as
                # grass. Try walking; if it's really a pit, the move fails and gets banned.
                out.append((q, ("walk", q.x0 + 2.5 if side == "right" else q.x1 - 2.5)))
            elif dy > self.STEP_UP and gap <= self.GAP + 6:
                out.append((q, ("walk_off", p.x1 + 3.5 if side == "right" else p.x0 - 3.5)))
        return out

    def allowed_moves(self, p):
        return [(q, mv) for q, mv in self.moves(p) if (p.id, q.id, mv[0]) not in self.banned]

    def route(self, src, dst):
        """Breadth-first list of (platform, move) steps from src to dst, or None."""
        if src is dst:
            return []
        prev = {src.id: None}
        queue = [src]
        while queue:
            p = queue.pop(0)
            for q, move in self.allowed_moves(p):
                if q.id in prev:
                    continue
                prev[q.id] = (p, q, move)
                if q is dst:
                    steps = []
                    node = q
                    while prev[node.id]:
                        a, b, mv = prev[node.id]
                        steps.append((b, mv))
                        node = a
                    return steps[::-1]
                queue.append(q)
        return None
