"""What the app's Map tab shows and writes: the bot's current map (logs/live.json), its
learned platforms and moves, and your corrections. Corrections go to layouts/<map>_hints.json;
a running bot applies them within a couple of seconds (a stopped bot when it next starts on
that map). (This used to be a small web page, ui.py - the Map tab replaced it.)
"""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "layouts"
LOGS = ROOT / "logs"


def read_json(p, default):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def current_key():
    live = read_json(LOGS / "live.json", {})
    if live.get("key"):
        return live["key"], live
    worlds = sorted(LAYOUTS.glob("*_world.json"), key=lambda p: p.stat().st_mtime)
    return (worlds[-1].name[:-len("_world.json")] if worlds else None), live


def log_tail(n=30):
    logs = sorted(LOGS.glob("hunt_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return []
    lines = logs[-1].read_text(errors="replace").splitlines()
    lines = [l for l in lines if "[status]" not in l]
    return lines[-n:]


def state():
    key, live = current_key()
    if key is None:
        return {"key": None}
    world = read_json(LAYOUTS / f"{key}_world.json", {"platforms": [], "edges": []})
    layout = read_json(LAYOUTS / f"{key}.json", {})
    return {
        "key": key,
        "live": live,
        "live_age": time.time() - live.get("time", 0) if live else None,
        "dot_offset": live.get("dot_offset") or layout.get("dot_offset") or 0,
        "platforms": world.get("platforms", []),
        "edges": world.get("edges", []),
        "climbables": layout.get("climbables", []),
        "hints": read_json(LAYOUTS / f"{key}_hints.json", {}),
        "log": log_tail(),
    }


def add_hint(h):
    key, _ = current_key()
    if key is None:
        raise ValueError("no map yet")
    path = LAYOUTS / f"{key}_hints.json"
    hints = read_json(path, {})
    hints.setdefault("platforms", {})
    hints.setdefault("moves", [])
    hints.setdefault("ropes", [])
    if h["type"] == "platform":
        if h["mark"] in (None, "", "clear"):
            hints["platforms"][str(h["id"])] = None
        else:
            hints["platforms"][str(h["id"])] = h["mark"]
    elif h["type"] == "move":
        hints["moves"] = [m for m in hints["moves"]
                          if not (m["a"] == h["a"] and m["b"] == h["b"] and m["kind"] == h["kind"])]
        hints["moves"].append({k: h[k] for k in ("a", "b", "kind", "x", "verdict")})
    elif h["type"] == "rope":
        hints["ropes"] = [r for r in hints["ropes"] if abs(r["x"] - h["x"]) > 1.5]
        hints["ropes"].append({"x": h["x"], "verdict": h["verdict"]})
    else:
        raise ValueError("unknown hint")
    path.write_text(json.dumps(hints, indent=1))
    return hints
