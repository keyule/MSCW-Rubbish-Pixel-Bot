"""Ability points: where they should go (the app's Character page), and putting them there in the
game's Character Stat window.

The plan (settings "stat_points"):
    {"on": True, "key": "s", "goals": {"DEX": {"mode": "to", "n": 40}}, "rest": "STR"}
A goal is "to" (raise the stat to n) or "level" (keep it at the character's level + n). Goals are
filled first, in the order STR, DEX, INT, LUK; every point left goes to "rest" (blank: kept).
Stats are the ones you put points in - "153 (147+6)" counts as 147, without the equipment's 6.

A point can't be taken back. So with goals the numbers are read again after every click, and it
stops as soon as they don't add up. on: during normal hunting (Get to 21 adds none: the user's call, 12-26).
"""
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import character

ROOT = Path(__file__).resolve().parents[1]
STATS = ("STR", "DEX", "INT", "LUK")
KEY = "s"                # opens / closes the Character Stat window
# all from the middle of the window's "STR" label:
ROW = 18                 # px from one stat's row to the next
PLUS = 122               # the row's +1 button (the double arrow beside it is left alone: it may ask how many)
VALUE = (27, -9, 116, 9)      # a row's number (x0, y0, x1, y1)
POINTS = (57, 74, 86, 92)     # the ABILITY POINT number
SETTLE = 0.45            # s from a click to the new number (at 0.25 some clicks did nothing)


# ---- the plan ----------------------------------------------------------------------------------
def plan_of(s):
    """The stat plan in settings `s`, with anything missing or odd filled in."""
    p = s.get("stat_points") or {}
    goals = {}
    for k in STATS:
        g = (p.get("goals") or {}).get(k) or {}
        try:
            if g.get("mode") in ("to", "level"):
                goals[k] = (g["mode"], int(g.get("n") or 0))
        except (TypeError, ValueError):
            pass
    rest = p.get("rest", "STR")
    return {"on": bool(p.get("on")), "key": (p.get("key") or KEY).strip().lower(), "goals": goals,
            "rest": rest if rest in STATS else None}


def aim(goal, level):
    """The number a goal stands for, or None (level needed, not known)."""
    mode, n = goal
    return n if mode == "to" else None if level is None else level + n


def split(points, have, plan, level):
    """Where `points` go: [(stat, how many)], goals first. have: {stat: base value}."""
    out = []
    for k, goal in plan["goals"].items():
        want = aim(goal, level)
        n = min(points, max(0, want - have[k])) if want is not None else 0
        if n:
            out.append((k, n))
            points -= n
    if points and plan["rest"]:
        out.append((plan["rest"], points))
    return out


def describe(plan):
    """The plan in words."""
    g = [f"{k} to {n}" if mode == "to" else f"{k} at level{f' {n:+d}' if n else ''}"
         for k, (mode, n) in plan["goals"].items()]
    rest = f"the rest into {plan['rest']}" if plan["rest"] else "the rest kept"
    return ", ".join(g) + f", then {rest}" if g else rest.replace("the rest", "all points")


# ---- the stat window ---------------------------------------------------------------------------
def base_value(text):
    """The number without equipment: "153 (147+6)" -> 147, "12" -> 12. None if it can't be right."""
    t = text.replace(" ", "")
    m = re.fullmatch(r"(\d{1,4})\((\d{1,4})([+-]\d{1,3})\)", t)
    if m:
        return int(m[2]) if int(m[1]) == int(m[2]) + int(m[3]) else None
    return int(t) if re.fullmatch(r"\d{1,4}", t) else None


def _number(frame, x0, y0, x1, y1):
    from capture import _ocr_reader
    ocr = _ocr_reader()
    if ocr is None or x0 < 0 or y0 < 0 or y1 > frame.shape[0] or x1 > frame.shape[1]:
        return None
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1][..., ::-1])
    got = ocr.text_recognizer([cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)])[0]
    return base_value(got[0][0]) if got else None


def read_window(frame, label):
    """({stat: base value}, points left) from the open stat window; None for what can't be read."""
    x, y = label
    have = {k: _number(frame, x + VALUE[0], y + VALUE[1] + i * ROW, x + VALUE[2], y + VALUE[3] + i * ROW)
            for i, k in enumerate(STATS)}
    return have, _number(frame, x + POINTS[0], y + POINTS[1], x + POINTS[2], y + POINTS[3])


def _find(frame, name):
    from get21 import ui_find
    return ui_find(frame, name, 0.8)


def _mouse(c):
    sys.path.insert(0, str(ROOT / "tools"))
    from mouse import Mouse
    return Mouse(vision=c.vision, focus_window=False)


def spend(c, plan, log=print, level=None, who=None):
    """Open the stat window, put the unspent points where the plan says, close it. Returns
    {stat: points added}. level: the character's (for goals that follow it); who: its name."""
    c.release_all()
    f = c.vision.frame()
    opened = _find(f, "stat_title") is None
    if opened:
        c.tap(plan["key"])
        time.sleep(0.5)
        f = c.vision.frame()
    label = _find(f, "stat_str")
    added = {}
    try:
        if label is None:
            log(f"[stats] the stat window didn't open (key {plan['key'].upper()}) - no points added")
            return added
        mouse = _mouse(c)
        have, points = read_window(f, label)
        if points is None or None in have.values():
            have, points = _look_again(c, mouse, label)
        if points is not None and None not in have.values():
            before = have
            added = _spend_read(c, mouse, label, plan, level, have, points, log)
            have, points = read_window(c.vision.frame(), label)
            if points is None or None in have.values():
                have, points = _look_again(c, mouse, label)
            if None not in have.values():             # (what the window says went where, not what was clicked)
                added = {k: have[k] - before[k] for k in STATS if have[k] > before[k]}
        elif plan["goals"]:
            log("[stats] can't read the numbers in the stat window - no points added (a goal needs them)")
        elif plan["rest"]:
            added = _spend_blind(c, mouse, label, plan["rest"])
        _aside(mouse, label)
        if who and points is not None and None not in have.values():
            character.remember(who, stats=have, points=points, **({"level": level} if level else {}))
    finally:
        if (opened or added) and _find(c.vision.frame(), "stat_title") is not None:
            c.tap(plan["key"])
            time.sleep(0.3)
    if label is not None:
        log("[stats] " + (", ".join(f"+{n} {k}" for k, n in added.items()) if added else "no points to add")
            + (f" ({points} kept)" if points else ""))
    return added


def _aside(mouse, label):
    mouse.move_to(label[0] + PLUS + 200, label[1] - 250)           # (off the numbers)


def _look_again(c, mouse, label):
    """read_window with the pointer out of the way."""
    _aside(mouse, label)
    time.sleep(0.3)
    return read_window(c.vision.frame(), label)


def _spend_read(c, mouse, label, plan, level, have, points, log):
    """Click by click, reading the numbers after each. A click only follows one whose numbers were
    read: points can't be taken back, and one it couldn't read may have counted (DEX went to 31 of
    30 that way)."""
    added = {}
    for k, n in split(points, have, plan, level):
        x, y = label[0] + PLUS, label[1] + STATS.index(k) * ROW
        want, misses = have[k] + n, 0
        while have[k] < want and misses < 3:
            mouse.click(x, y, jitter=1)
            time.sleep(SETTLE)
            now, left = read_window(c.vision.frame(), label)
            for _ in range(3):
                if now[k] is not None and left is not None:
                    break
                now, left = _look_again(c, mouse, label)
            if now[k] is None or left is None:
                log(f"[stats] can't read {k} or the points left after a click - stopping, it may have counted")
                return added
            if now[k] == have[k] and left == points:          # (not taken)
                misses += 1
                continue
            if now[k] != have[k] + 1 or left != points - 1:
                log(f"[stats] {k} went from {have[k]} to {now[k]} with {left} point(s) left - that doesn't "
                    "add up, stopping")
                added[k] = added.get(k, 0) + 1
                return added
            have, points, misses = {**have, k: now[k]}, left, 0
            added[k] = added.get(k, 0) + 1
        if misses >= 3:
            return added
    return added


def _spend_blind(c, mouse, label, stat, most=60):
    """All points into one stat without reading a number: click until neither its number nor the
    points left change for 3 clicks."""
    x, y = label[0] + PLUS, label[1] + STATS.index(stat) * ROW
    dy = STATS.index(stat) * ROW
    boxes = [(VALUE[0], VALUE[1] + dy, VALUE[2], VALUE[3] + dy), POINTS]

    def look():
        f = c.vision.frame()
        return [f[label[1] + b:label[1] + d, label[0] + a:label[0] + e].astype(np.int16) for a, b, e, d in boxes]
    n, same, before = 0, 0, look()
    for _ in range(most):
        mouse.click(x, y, jitter=1)
        time.sleep(SETTLE)
        now = look()
        if any(np.abs(q - p).max() > 40 for q, p in zip(now, before)):
            n, same, before = n + 1, 0, now
        else:
            same += 1
            if same >= 3:
                break
    return {stat: n} if n else {}
