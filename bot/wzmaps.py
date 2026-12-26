"""Map database from the game's own data files (WZ), so the bot doesn't have to learn maps.

    python bot/wzmaps.py export [Data dir]    # read the WZ files once -> layouts/wz/*.json
    python bot/wzmaps.py find "Kerning City Middle Forest II"
    python bot/wzmaps.py show 010003051 [minimap w h]

What each map gives (layouts/wz/<id>.json, world coordinates = screen pixels):
  footholds  every floor/wall segment, chained into walkable platforms (`platforms()`)
  ropes      x, top, bottom, ladder or rope, and `uf`: whether you can step off at the top
             (uf=0 ropes just end - you have to jump off sideways)
  portals    position, kind, target map; spawns: where each monster kind appears
  minimap    how world coordinates map onto the minimap (`Transform`)

The minimap is the map scaled down by 2**mag (16 on every map seen so far) and centred in a
box with a minimum width, so a narrow map gets padding on both sides (30 px on Kerning City
Middle Forest II: 2308 world px -> 144 px, in a 204 px box).
"""
import difflib
import json
import re
import sys
from pathlib import Path

WZ_DIR = Path(__file__).resolve().parents[1] / "layouts" / "wz"
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "Data"

MIN_PLATFORM_PX = 24       # world px: shorter floors are steps / decorations


# ---- export (needs the WZ files) ------------------------------------------------------------
def export(data_dir=DEFAULT_DATA):
    import wzread
    data_dir = Path(data_dir)
    WZ_DIR.mkdir(parents=True, exist_ok=True)
    strings = wzread.WzFile(next((data_dir / "String").glob("String_0*.wz")))
    names = {}
    for region, maps in strings.image("Map.img").items():
        if isinstance(maps, dict):
            for mid, v in maps.items():
                if isinstance(v, dict) and v.get("mapName"):
                    names[int(mid)] = {"name": v["mapName"].strip(), "street": str(v.get("streetName", "")).strip(),
                                       "region": region}
    mobs = {}
    for mid, v in strings.image("Mob.img").items():
        if isinstance(v, dict) and v.get("name"):
            mobs[int(mid)] = v["name"]
    index = {}
    files = sorted((data_dir / "Map" / "Map").glob("Map*/Map*_0*.wz"))
    for f in files:
        wz = wzread.WzFile(f)
        for img in wz.names():
            mid = int(img.split(".")[0])
            try:
                m = wz.image(img)
                d = _convert(mid, m, mobs)
            except Exception as e:                       # one odd map shouldn't stop the export
                print(f"  {img}: skipped ({e})")
                continue
            if d is None:
                continue
            d.update(names.get(mid, {"name": "", "street": ""}))
            (WZ_DIR / f"{mid:09d}.json").write_text(json.dumps(d, separators=(",", ":")))
            index[f"{mid:09d}"] = {"name": d["name"], "street": d["street"],
                                   "size": [d["minimap"]["width"], d["minimap"]["height"]]}
        print(f"{f.name}: {len(wz.names())} maps")
    (WZ_DIR / "index.json").write_text(json.dumps(index, indent=0))
    print(f"exported {len(index)} maps to {WZ_DIR}")
    return index


def _convert(mid, m, mobs):
    info = m.get("info", {})
    mm = m.get("miniMap")
    if not isinstance(mm, dict) or "centerX" not in mm:
        left, top = info.get("VRLeft"), info.get("VRTop")
        if left is None:
            return None
        mm = {"centerX": -left, "centerY": -top, "mag": 4,
              "width": info["VRRight"] - left, "height": info["VRBottom"] - top}
    fh, no_drop = [], []
    for layer, groups in (m.get("foothold") or {}).items():
        if not isinstance(groups, dict):
            continue
        for g, segs in groups.items():
            if not isinstance(segs, dict):
                continue
            for i, s in segs.items():
                if isinstance(s, dict) and "x1" in s:
                    fh.append([int(i), int(layer), int(g), s["x1"], s["y1"], s["x2"], s["y2"],
                               s.get("prev", 0), s.get("next", 0)])
                    if s.get("forbidFallDown"):
                        no_drop.append([int(layer), int(i)])
    ropes = []
    for r in (m.get("ladderRope") or {}).values():
        if isinstance(r, dict) and "x" in r:
            ropes.append({"x": r["x"], "top": min(r["y1"], r["y2"]), "bottom": max(r["y1"], r["y2"]),
                          "ladder": bool(r.get("l")), "uf": bool(r.get("uf", 1))})
    portals = []
    for p in (m.get("portal") or {}).values():
        if isinstance(p, dict) and "x" in p:
            portals.append({"name": p.get("pn", ""), "type": p.get("pt", 0), "x": p["x"], "y": p["y"],
                            "to_map": p.get("tm", 999999999), "to_portal": p.get("tn", "")})
    spawns = []
    for v in (m.get("life") or {}).values():
        if isinstance(v, dict) and v.get("type") == "m" and "x" in v:
            spawns.append({"mob": int(v["id"]), "name": mobs.get(int(v["id"]), ""), "x": v["x"],
                           "y": v.get("cy", v.get("y")), "fh": v.get("fh", 0)})
    return {"id": mid, "minimap": {k: mm[k] for k in ("centerX", "centerY", "mag", "width", "height")},
            "town": bool(info.get("town")), "return_map": info.get("returnMap"),
            "footholds": fh, "ropes": ropes, "portals": portals, "spawns": spawns,
            **({"no_drop": no_drop} if no_drop else {})}


# ---- lookup ---------------------------------------------------------------------------------
_index = None


def index():
    global _index
    if _index is None:
        p = WZ_DIR / "index.json"
        _index = json.loads(p.read_text()) if p.exists() else {}
    return _index


def _norm(s):
    """Compare names the way OCR mangles them: letters/digits only, lower case, final !/l/1 = I."""
    s = s.strip()
    s = re.sub(r"[!|]$|(?<=[\sI])[l1]$", "I", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


_NUMERAL = re.compile(r"^(.*[a-z])(?:\s+([IVXl1!|]{1,4})|([IVX!|1][IVXl1!|]{0,3}))$")


def _split(name):
    """("kerningcitymiddleforest", "II") from "Kerning City Middle ForestI!": the base name, and
    the final Roman numeral with OCR's stand-ins (! | 1 l) straightened out ("" if none)."""
    s = name.strip()
    m = _NUMERAL.match(s)
    if not m:
        return _norm(s), ""
    num = re.sub(r"[l1!|]", "I", m.group(2) or m.group(3))
    return _norm(m.group(1)), num


SCROLLS_OVER = 144   # minimap px: maps up to this tall show their full height


def size_fits(map_size, minimap_size):
    """Does a minimap box of minimap_size (w, h) show a map of map_size world px (at 1/16)?
    Each direction on its own:
      sideways   the map is narrower than the box (centred, padded - boxes are 192-232 wide
                 around narrow maps), or wider, and then the box is a scrolling window of ~210
      up-down    the full height, or a scrolling window onto a taller map: always 112 tall (all 7
                 such maps visited). Any box over 100 used to pass for one: Snail Hunting Ground
                 III (101 tall), its name read as "Ground m", could have been I or II too - the
                 bot didn't know where it was and stopped (12-24). And only maps taller than
                 SCROLLS_OVER scroll: of 54 visited, those up to 143 tall showed all of it, those
                 from 156 a window. The Tree That Grew II (167) read as "I" passed for I (119):
                 the bot walked by the wrong map for 2 min
    A 51 px tall box isn't a window onto a 143 px tall map: that let The Forest East of
    Henesys pass for The Rain-Forest East of Henesys."""
    w, h = expected_minimap(map_size)
    W, H = minimap_size
    x_ok = w <= W + 2.5 or W >= 195
    y_ok = abs(h - H) <= 2.5 or (h > SCROLLS_OVER and abs(H - 112) <= 3)
    return x_ok and y_ok


EXPECT = None     # map id we should be on (travel sets it after a portal): breaks ties


def find(name, street="", minimap_size=None, verbose=False, minimap_rgb=None):
    """The map id for an OCR'd map name (and street), or None.

    The base name may be a little off ("Middlle"), but the Roman numeral at the end decides
    between "Forest I" / "II" / "III" - and OCR drops or mangles it, so the minimap's size has
    the last word: a map whose size doesn't fit is out. Returns None unless one map is clearly
    best."""
    idx = index()
    if not idx or not name:
        return None
    base, num = _split(name)
    whole = _norm(name)
    st = _norm(street)
    scored = []
    for mid, v in idx.items():
        vb, vn = _split(v["name"])
        r = max(difflib.SequenceMatcher(None, base, vb).ratio(),
                difflib.SequenceMatcher(None, whole, _norm(v["name"])).ratio() - 0.03)
        if r < 0.85:
            continue
        if num or vn:
            r += 0.1 if num == vn else (-0.05 if not num else -0.2)
        if _norm(name) == _norm(v["name"]):
            r += 0.2                                      # read exactly right
        if st and v["street"]:
            r += 0.05 * difflib.SequenceMatcher(None, st, _norm(v["street"])).ratio()
        if minimap_size:
            if not size_fits(v["size"], minimap_size):
                continue
            r += 0.15
        scored.append((round(r, 3), mid))
    scored.sort(reverse=True)
    if verbose:
        print([(s, m, idx[m]["name"]) for s, m in scored[:5]])
    if not scored:
        return None
    if minimap_rgb is not None:
        # "Forest III" is read as "Forest II" or "I" now and then - a clean misread wins on the
        # name alone. Sibling maps that differ only in the numeral and fit the minimap: the
        # minimap picture decides between them when it clearly can
        top_base = _split(idx[scored[0][1]]["name"])[0]
        sibs = [m for r, m in scored if _split(idx[m]["name"])[0] == top_base]
        if len(sibs) > 1:
            pick = pick_by_picture(minimap_rgb, sibs, verbose=verbose)
            if pick:
                return pick
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.03:
        # can't tell two maps apart from the name ("Forest I" read for "Forest III": both II
        # and III fit the minimap). The map we're expected to be on decides, if it's one of them
        tied = [m for r, m in scored if scored[0][0] - r < 0.03]
        if EXPECT and f"{int(EXPECT):09d}" in tied:
            return f"{int(EXPECT):09d}"
        if minimap_rgb is not None:
            return pick_by_picture(minimap_rgb, tied, verbose=verbose)   # what the minimap shows
        return None
    return scored[0][1]


def expected_minimap(size, mag=4):
    """Minimap map-area size (w, h) in px before padding, for a map of `size` world px."""
    return size[0] / 2 ** mag, size[1] / 2 ** mag


def load(mid):
    p = WZ_DIR / f"{int(mid):09d}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---- geometry -------------------------------------------------------------------------------
class Transform:
    """World (screen-pixel) coordinates <-> minimap pixels, for a minimap box of size (w, h)."""

    def __init__(self, m, minimap_size):
        mm = m["minimap"]
        self.k = 2 ** mm["mag"]
        self.cx, self.cy = mm["centerX"], mm["centerY"]
        w, h = minimap_size
        # narrow maps are centred in the box; on maps bigger than the box the minimap shows a
        # scrolling window and positions are full-map ones (minimapview.py): no padding
        self.ox = max(0.0, (w - mm["width"] / self.k) / 2)
        self.oy = max(0.0, (h - mm["height"] / self.k) / 2)

    def x(self, wx):
        return (wx + self.cx) / self.k + self.ox

    def y(self, wy):
        return (wy + self.cy) / self.k + self.oy

    def world_x(self, mx):
        return (mx - self.ox) * self.k - self.cx


def platforms(m, tf=None):
    """Walkable floors: runs of connected footholds going left to right (walls and ceilings cut
    them). [(id, x0, x1, [(x, surface y), ...])] in world px, or minimap px when `tf` is given.
    id = the id of the run's first (leftmost) foothold, + 10000 x its layer: stable across runs
    and game patches that don't touch the map, so learned moves stay attached to the right floor."""
    out = []
    for run in _floor_runs(m):
        x0, x1 = run[0][3], run[-1][5]
        prof = [(run[0][3], run[0][4])] + [(s[5], s[6]) for s in run]
        if tf:
            prof = [(round(tf.x(a), 2), round(tf.y(b), 2)) for a, b in prof]
            x0, x1 = tf.x(x0), tf.x(x1)
        out.append((run[0][1] * 10000 + run[0][0], x0, x1, prof))
    return out


def no_drop(m, tf):
    """The parts of each floor the game doesn't let us drop through (Down + jump): {floor id: [(x0, x1), ...]} in
    minimap px. (Ant Tunnel, dungeons: 70 maps have some.)"""
    marked, out = {tuple(f) for f in m.get("no_drop", ())}, {}
    for run in _floor_runs(m) if marked else ():
        for f in run:
            if (f[1], f[0]) in marked:
                out.setdefault(run[0][1] * 10000 + run[0][0], []).append((tf.x(f[3]), tf.x(f[5])))
    return out


def spawn_floors(m):
    """Monster spawn points (the red dots) per floor: {platform id: number of spawns}. A spawn
    sits on its foothold ("fh"); without one, on the first floor below it. Floors missing here
    have no spawns - only monsters walking over from a connected floor (or flying) get there."""
    owner = {}
    for run in _floor_runs(m):
        pid = run[0][1] * 10000 + run[0][0]
        for s in run:
            owner.setdefault(s[0], pid)
    out = {}
    for sp in m.get("spawns", ()):
        pid = owner.get(sp.get("fh"))
        if pid is None:
            best = None
            for run in _floor_runs(m):
                for f in run:
                    if f[3] <= sp["x"] <= f[5]:
                        fy = f[4] + (f[6] - f[4]) * (sp["x"] - f[3]) / (f[5] - f[3])
                        if fy >= sp["y"] - 8 and (best is None or fy < best[0]):
                            best = (fy, run[0][1] * 10000 + run[0][0])
            pid = best[1] if best else None
        if pid is not None:
            out[pid] = out.get(pid, 0) + 1
    return out


def _floor_runs(m):
    """Runs of connected floor footholds, left to right, long enough to stand on (cached per map).
    Where two branches grow out of one point, the piece before them leads on into only one of them: the
    other is a run of its own (12-26: Ellinia lost 91 pieces that way, and the bot stood on one of them
    "off the map"). Those come last, so the floors without them keep their shape and number."""
    cached = m.get("_runs")
    if cached is not None:
        return cached
    segs = {(f[1], f[0]): f for f in m["footholds"]}          # (layer, id) -> segment
    floor = lambda f: f[5] > f[3]                              # x2 > x1: walkable from above
    out, used = [], set()
    for forks in (False, True):
        for key, f in segs.items():
            if key in used or not floor(f):
                continue
            prev = segs.get((f[1], f[7]))
            if prev is not None and floor(prev) and prev[5] == f[3] and prev[6] == f[4] \
                    and not (forks and (prev[1], prev[0]) in used):
                continue                                       # not the start of its run
            run = []
            cur = f
            while cur is not None and floor(cur) and (cur[1], cur[0]) not in used:
                used.add((cur[1], cur[0]))
                run.append(cur)
                nxt = segs.get((cur[1], cur[8]))
                if nxt is None or nxt[3] != cur[5] or nxt[4] != cur[6]:
                    break
                cur = nxt
            if run[-1][5] - run[0][3] >= MIN_PLATFORM_PX:
                out.append(run)
    m["_runs"] = out
    return out


def walls(m, tf=None):
    """Vertical footholds - they block sideways movement: [(x, top y, bottom y)], world px or
    minimap px with `tf`."""
    out = []
    for f in m["footholds"]:
        if f[3] == f[5]:
            x, a, b = f[3], min(f[4], f[6]), max(f[4], f[6])
            out.append((tf.x(x), tf.y(a), tf.y(b)) if tf else (x, a, b))
    return out


def inner_portals(m, tf=None):
    """Portals that lead somewhere else on the same map (hidden "hide01" -> "tohide01" ones:
    stand on it, press Up): [(name, (x, floor y), (x, floor y))] - where to stand, and the floor
    it puts you on. World px, or minimap px with `tf`. One-way ones (no way back) count too."""
    by_name = {p["name"]: p for p in m["portals"]}
    out = []
    for p in m["portals"]:
        if p["type"] not in (1, 2, 3) or p["to_map"] != m["id"] or not p.get("to_portal"):
            continue
        d = by_name.get(p["to_portal"])
        if d is None:
            continue
        a = surface_below(m, p["x"], p["y"] - 10)
        b = surface_below(m, d["x"], d["y"] - 10)
        if a is None or b is None:
            continue
        if tf:
            out.append((p["name"], (tf.x(p["x"]), tf.y(a)), (tf.x(d["x"]), tf.y(b))))
        else:
            out.append((p["name"], (p["x"], a), (d["x"], b)))
    return out


def surface_below(m, x, y):
    """World y of the first floor at or below (x, y), or None."""
    best = None
    for f in m["footholds"]:
        if f[5] <= f[3] or not f[3] <= x <= f[5]:
            continue
        fy = f[4] + (f[6] - f[4]) * (x - f[3]) / (f[5] - f[3])
        if fy >= y - 2 and (best is None or fy < best):
            best = fy
    return best


def surface_above(m, x, y):
    """World y of the nearest floor at or above y at x (the floor a rope's top leads to)."""
    best = None
    for f in m["footholds"]:
        if f[5] <= f[3] or not f[3] <= x <= f[5]:
            continue
        fy = f[4] + (f[6] - f[4]) * (x - f[3]) / (f[5] - f[3])
        if fy <= y + 2 and (best is None or fy > best):
            best = fy
    return best


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "export"
    if cmd == "export":
        export(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DATA)
        export_minimaps(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DATA)
    elif cmd == "find":
        mid = find(sys.argv[2])
        print(mid, index().get(mid))
    elif cmd == "show":
        m = load(sys.argv[2])
        size = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else None
        tf = Transform(m, size) if size else None
        print(m["name"], "-", m["street"], m["minimap"])
        for fid, x0, x1, prof in platforms(m, tf):
            ys = [b for _, b in prof]
            print(f"  floor {fid:5d}: x {x0:7.1f} .. {x1:7.1f}  y {min(ys):7.1f} .. {max(ys):7.1f}")
        for r in m["ropes"]:
            x = tf.x(r["x"]) if tf else r["x"]
            print(f"  {'ladder' if r['ladder'] else 'rope'} x={x:.1f} top-exit={r['uf']}")


# ---- the game's own minimap pictures ---------------------------------------------------------
MINIMAP_DIR = WZ_DIR / "minimap"


def export_minimaps(data_dir=DEFAULT_DATA):
    """Decode every map's minimap picture (Map/Map/MapN/_Canvas) to layouts/wz/minimap/<id>.png
    (RGBA, transparent where the map has nothing). minimapview.py matches the on-screen
    minimap against these to know exactly which part of a big map is in view."""
    import cv2
    import wzread
    data_dir = Path(data_dir)
    MINIMAP_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted((data_dir / "Map" / "Map").glob("Map*/_Canvas/_Canvas_0*.wz")):
        wz = wzread.WzFile(f)
        for img in wz.names():
            try:
                c = (wz.image(img).get("miniMap") or {}).get("canvas")
                if not (isinstance(c, tuple) and c[0] == "canvas" and len(c) == 7):
                    continue
                rgba = wzread.decode_canvas(wz.data, c)
            except Exception as e:
                print(f"  {img}: {e}")
                continue
            if rgba is None:
                continue
            cv2.imwrite(str(MINIMAP_DIR / f"{int(img.split('.')[0]):09d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            n += 1
    print(f"exported {n} minimap pictures to {MINIMAP_DIR}")
    return n


def pick_by_picture(mm_rgb, mids, margin=0.15, verbose=False):
    """Of maps the name can't tell apart, the one whose minimap picture matches the minimap on
    screen (mm_rgb: the minimap box, RGB) clearly best - or None. Middle Forest III read as
    "Middle Forest I": III matched 0.87, II 0.54 - and another time 0.51 vs 0.26 (the dot, portal
    marks and the see-through box lower the score): the lead decides, the floor only rules out
    pictures that match nothing."""
    import cv2
    import numpy as np
    crop = np.ascontiguousarray(mm_rgb[..., :3])
    scores = []
    for mid in mids:
        pic = minimap_picture(mid)
        if pic is None or pic.shape[0] > crop.shape[0] or pic.shape[1] > crop.shape[1]:
            continue                 # (a scrolling map's picture is bigger than its window)
        r = cv2.matchTemplate(crop, np.ascontiguousarray(pic[..., :3]), cv2.TM_CCOEFF_NORMED)
        scores.append((float(r.max()), mid))
    scores.sort(reverse=True)
    if verbose:
        print("minimap picture match:", [(round(a, 3), m) for a, m in scores])
    if scores and scores[0][0] >= 0.4 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= margin):
        return scores[0][1]
    return None


def minimap_picture(mid):
    """The map's minimap picture as RGBA (h, w, 4), or None."""
    import cv2
    p = MINIMAP_DIR / f"{int(mid):09d}.png"
    if not p.exists():
        return None
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
