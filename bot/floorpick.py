"""Data for the floor picker (Training > Floors): a map's floors, ropes, portals and spawns from the
game data (world coordinates, for drawing), and which pieces make up one walkable floor - the
same grouping the bot uses (worldmap.Graph.floor_group), so what you pick is what it walks."""
import json
from pathlib import Path

import wzmaps

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "layouts"
_cache = {}


def load(key, wz_id):
    """{key, name, floors: {id: {x0,x1,prof,spawns}}, groups: {id: frozenset}, ropes, portals,
    spawns, bounds, tf} or None when there's no game data for the map."""
    if not key or not wz_id:
        return None
    ck = (key, int(wz_id))
    if ck in _cache:
        return _cache[ck]
    m = wzmaps.load(wz_id)
    if m is None:
        return None
    layout = json.loads((LAYOUTS / f"{key}.json").read_text()) if (LAYOUTS / f"{key}.json").exists() else {}
    size = layout.get("minimap_size")
    spawn_on = wzmaps.spawn_floors(m)
    floors = {}
    for fid, x0, x1, prof in wzmaps.platforms(m):
        floors[fid] = {"x0": x0, "x1": x1, "prof": prof, "spawns": spawn_on.get(fid, 0)}
    groups = {}
    tf = wzmaps.Transform(m, size) if size else None
    if tf is not None:
        try:
            groups = _groups(key, m, tf, layout, spawn_on)
        except Exception as e:                      # (picker still works, one piece at a time)
            print(f"[rotation] floor grouping failed: {e}")
    for fid in floors:
        groups.setdefault(fid, frozenset([fid]))
    xs = [x for f in floors.values() for x, _ in f["prof"]]
    ys = [y for f in floors.values() for _, y in f["prof"]]
    ys += [r["top"] for r in m.get("ropes", ())] + [r["bottom"] for r in m.get("ropes", ())]
    out = {"key": key, "name": m.get("name", key), "street": m.get("street", ""),
           "floors": floors, "groups": groups, "ropes": m.get("ropes", []),
           "portals": [p for p in m.get("portals", ()) if p.get("type") in (2, 3, 1) or
                       p.get("to_map", 999999999) != 999999999],
           "spawns": m.get("spawns", []), "bounds": (min(xs), min(ys), max(xs), max(ys)), "tf": tf}
    _cache[ck] = out
    return out


def _groups(key, m, tf, layout, spawn_on):
    import worldmap
    from mapgraph import Platform
    plats = []
    for fid, x0, x1, prof in wzmaps.platforms(m, tf):
        if x1 - x0 < 1.5:
            continue
        y = sum(b for _, b in prof) / len(prof)
        flat = max(b for _, b in prof) - min(b for _, b in prof) < 0.3
        plats.append(Platform(fid, x0, x1, y, profile=() if flat else tuple(prof)))
    world = worldmap.WorldMap(key, plats, log=lambda s: None, fixed=plats)
    world.dirty = False
    try:
        import moves
        phys = moves.load()
    except Exception:
        phys = None
    if not (phys or {}).get("variants"):
        import game_physics
        phys = {"variants": game_physics.variants()}
    g = world.graph([dict(c) for c in layout.get("climbables", [])], phys, layout.get("scale"))
    out = {}
    for p in g.platforms:
        if p.id not in out:
            grp = frozenset(g.floor_group(p, spawn_on))
            for i in grp:
                out.setdefault(i, grp)
            out[p.id] = grp
    return out


def known_maps():
    """[(key, wz id, name)] for every map the bot has a layout for and the game data knows,
    sorted by name - the floor picker's map list (set up floors on maps you're not on)."""
    import re
    try:
        index = json.loads((wzmaps.WZ_DIR / "index.json").read_text())
    except (OSError, ValueError):
        return []
    by_name = {}
    for mid, v in index.items():
        by_name.setdefault(re.sub(r"[^a-z0-9]", "", v["name"].lower()), []).append((mid, v))
    ids = _read_ids()
    out = []
    for p in sorted(LAYOUTS.glob("*.json")):
        key = p.stem
        if "_" in key or key in ("physics", "index") or not key:
            continue
        mid = ids.get(key)
        if mid is None:
            cands = by_name.get(key, [])
            if len(cands) > 1:
                try:
                    size = json.loads(p.read_text()).get("minimap_size")
                except (OSError, ValueError):
                    size = None
                if size:
                    cands = [c for c in cands if wzmaps.size_fits(c[1]["size"], size)] or cands
            mid = int(cands[0][0]) if cands else None
        if mid is not None and f"{int(mid):09d}" in index:
            out.append((key, int(mid), index[f"{int(mid):09d}"]["name"]))
    return sorted(out, key=lambda t: t[2].lower())


def _read_ids():
    try:
        return json.loads((LAYOUTS / "map_ids.json").read_text())
    except (OSError, ValueError):
        return {}


def remember(key, wz_id):
    """The bot told us (live.json) which game map a layout is: keep it for the map list."""
    ids = _read_ids()
    if key and wz_id and ids.get(key) != int(wz_id):
        ids[key] = int(wz_id)
        (LAYOUTS / "map_ids.json").write_text(json.dumps(ids, indent=0, sort_keys=True))
