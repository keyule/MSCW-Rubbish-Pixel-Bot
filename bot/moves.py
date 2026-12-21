"""Measured movement: how far each kind of jump actually carries the character.

Instead of one hard-coded "running jump from the edge", there's a small set of jump
variants. calibrate() performs each a few times on open flat ground and records the path of
the minimap dot (~60 samples/s). From that, predict() says where a jump from a given spot lands
when the target platform is at a given height, so the planner can pick the variant and the
take-off spot whose landing falls inside the target - a short hop for a small ledge, a running
jump for a wide gap.

Measurements are stored in screen pixels (layouts/physics.json), so they carry over between
maps whose minimaps are scaled differently. Heights: y grows downward, like the minimap.
"""
import json
import time
from pathlib import Path

import numpy as np

PHYS = Path(__file__).resolve().parents[1] / "layouts" / "physics.json"

# name: (run-up in screen px before take-off, how long to keep holding the direction after
# take-off in seconds; None = until landing)
VARIANTS = {
    "hop0": (0, 0.0),       # straight up
    "hop1": (0, 0.12),      # standing jump, direction tapped
    "hop2": (0, 0.30),
    "hopF": (0, None),      # standing jump, direction held
    "run": (70, None),      # running jump
}
REPS = 3                    # jumps per variant and direction when calibrating


def _character_phys():
    """layouts/physics_<character>.json for the logged-in character: characters jump and run
    differently (a Fighter with speed gear vs a fresh Beginner), so each gets its own
    measurements. The shared physics.json is the fallback until it has been measured."""
    try:
        name = (PHYS.parents[1] / "templates" / "last_character.txt").read_text().strip()
    except OSError:
        name = ""
    return PHYS.with_name(f"physics_{name}.json") if name else PHYS


def load():
    """Shared measurements, with this character's own on top (a partial calibration of one
    character must not drop the jumps it didn't re-measure)."""
    out = None
    for path in (PHYS, _character_phys()):
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if out is None:
            out = d
        elif path != PHYS:
            out = {**out, **d, "variants": {**out.get("variants", {}), **d.get("variants", {})}}
    return out


def save(phys):
    PHYS.parent.mkdir(exist_ok=True)
    _character_phys().write_text(json.dumps(phys, indent=1))


# Running jumps went off too late: on East Entrance to Mushroom Town the run 10065 -> 10074
# planned from x=163.9 (it lands from 162.9-164.9) ran off the floor's end at 162.1 instead,
# again and again. Aim further ahead than the bare reaction time, and never let the run-up
# reach the end of the floor: jump EDGE_GUARD minimap px before it whatever the plan says.
LEAP_LEAD_S = 0.10    # s ahead the position is predicted when timing the take-off (was 0.05)
EDGE_GUARD = 0.9      # minimap px before the floor's end the run-up jumps at the latest


def leap(c, name, direction, x, scale, bounds=None, record=False, grab=False):
    """Do one jump variant so the take-off is at minimap x. Returns (p0, path) where path is
    [(t, x, y)] dot samples from take-off until landing (or None if it couldn't start)."""
    runup_px, hold = VARIANTS[name]
    sign = 1 if direction == "right" else -1
    runup = runup_px / scale
    lo, hi = (bounds[0] + 0.3, bounds[1] - 0.3) if bounds else (-1e9, 1e9)
    start = min(max(x - sign * runup, lo), hi)
    exact = c.vision.exact()
    p0 = c.position()
    if runup_px and exact and p0 and sign * (x - p0[0]) >= runup * 0.8 and lo <= p0[0] <= hi:
        # a running jump with room behind us already: run from here, no stop at the start
        # spot first (walk-stop-nudge-run looked like the bot hesitating before every jump)
        pass
    else:
        # (no jumping while positioning: the minimap dot updates in coarse steps, so short
        # walks often look "stuck" for a moment)
        c.move_to(start, tol=0.4 if exact else 0.6, timeout=6, stuck_after=1.2, max_jumps=0)
        if not exact or abs((c.position() or (start,))[0] - start) > 0.4:
            c.nudge_to(start, tol=0.5)
        time.sleep(0.05 if exact else 0.12)
        p0 = c.position()
    if p0 is None:
        return None, None
    jump = c.keys["jump"]
    held = False
    try:
        if runup_px:
            c.down(direction)
            held = True
            deadline = time.time() + 3.0
            # jump this far before the spot: the reading is a frame old and the key takes a
            # frame to land - ~0.04 s at a run. (Minimap dot alone: it lags anyway, -0.15.)
            edge = (hi if sign > 0 else lo) if bounds else None
            while time.time() < deadline:
                c.down(direction)
                # jump where we'll be when the key takes effect (exact position + speed)
                p = c.vision.player_ahead(LEAP_LEAD_S) if exact else c.position()
                if p and sign * (p[0] - x) >= (0 if exact else -0.15):
                    break
                if p and edge is not None and sign * (edge - p[0]) <= EDGE_GUARD:
                    break                        # about to run off the floor: jump now
                time.sleep(0.008)
        elif hold != 0:
            c.down(direction)
            held = True
        t0 = time.time()
        p0 = c.position() or p0
        c.down(jump)
        path = [(0.0, p0[0], p0[1])]
        ref_y = p0[1]
        released_jump = False
        last_change = 0.0
        while time.time() - t0 < 3.0:
            t = time.time() - t0
            if not released_jump and t > 0.06:
                c.up(jump)
                released_jump = True
                if grab:
                    c.down("up")                 # catch a rope on the way (held until the end)
            if held and hold is not None and t >= hold:
                c.up(direction)
                held = False
            elif held and hold is None:
                c.down(direction)            # keep re-sending, like key autorepeat
            p = c.position()
            if p and (abs(p[0] - path[-1][1]) > 0.01 or abs(p[1] - path[-1][2]) > 0.01):
                # the minimap dot only updates every ~0.1-0.2 s, in steps: keep the changes
                if abs(p[1] - ref_y) > 0.12:     # (an exact height wobbles a px or so)
                    last_change, ref_y = t, p[1]  # height changes only: with the direction
                path.append((round(t, 3), p[0], p[1]))   # held it keeps walking after landing
            # landed = the height hasn't changed for 0.35 s (longer than it holds still
            # mid-air, e.g. at the top of the jump)
            if t > 0.3 and t - last_change >= 0.35:
                break
            time.sleep(0.012)
    finally:
        c.up(jump)
        if held:
            c.up(direction)
        if grab:
            c.up("up")
    # the path ends at the landing (the last height change), not the walking after it
    path = [s for s in path if s[0] <= last_change + 1e-6]
    return p0, path


def summarize(paths, scale):
    """Average several measured paths (minimap px) into one in screen px, relative to take-off,
    plus a parabola fit for height so falls below the start can be extrapolated."""
    grid = np.arange(0, 3.0, 0.02)
    xs, ys, airtimes = [], [], []
    for p in paths:
        t = np.array([s[0] for s in p])
        dx = (np.array([s[1] for s in p]) - p[0][1]) * scale
        dy = (np.array([s[2] for s in p]) - p[0][2]) * scale
        land = t[-1]
        airtimes.append(land)
        g = grid[grid <= land]
        xs.append(np.interp(g, t, dx))
        ys.append(np.interp(g, t, dy))
    n = min(len(a) for a in xs)
    mx = np.mean([a[:n] for a in xs], axis=0)
    my = np.mean([a[:n] for a in ys], axis=0)
    tt = grid[:n]
    air = tt <= min(airtimes) - 0.05
    # y(t) = -v0 t + g t^2 / 2 while airborne
    A = np.stack([-tt[air], 0.5 * tt[air] ** 2], axis=1)
    (v0, g), *_ = np.linalg.lstsq(A, my[air], rcond=None)
    tail = max(3, n // 5)
    vx_end = float((mx[-1] - mx[-tail]) / max(1e-6, tt[-1] - tt[-tail])) if n > tail else 0.0
    return {"t": [round(float(v), 3) for v in tt], "dx": [round(float(v), 2) for v in mx],
            "dy": [round(float(v), 2) for v in my], "v0": round(float(v0), 1), "g": round(float(g), 1),
            "rise": round(float(-my.min()), 1), "reach": round(float(abs(mx[-1])), 1),
            "airtime": round(float(np.mean(airtimes)), 3), "vx_end": round(vx_end, 1), "samples": len(paths)}


def predict(v, dy):
    """Horizontal travel (screen px, along the jump direction) when the path comes back down to
    height dy (screen px, + = below take-off), or None if the jump can't get that high."""
    import game_physics
    t = game_physics.fall_time(dy, v["v0"], v["g"])        # descending crossing of height dy
    if t is None:
        return None
    ts, xs = v["t"], v["dx"]
    if t <= ts[-1]:
        return abs(float(np.interp(t, ts, xs)))
    # past the measured landing (falling to a lower floor): keep the last horizontal speed
    return abs(xs[-1]) + abs(v["vx_end"]) * (t - ts[-1])


def _flat_stretch(q, tol=0.15):
    """(x0, x1) of the widest part of floor q that is level to within tol minimap px."""
    import numpy as np
    xs = np.arange(q.x0, q.x1 + 1e-6, 0.25)
    ys = [q.level_at(x) for x in xs]
    best, i = (q.x0, q.x0), 0
    for i in range(len(xs)):
        j = i
        while j + 1 < len(xs) and abs(ys[j + 1] - ys[i]) <= tol:
            j += 1
        if xs[j] - xs[i] > best[1] - best[0]:
            best = (float(xs[i]), float(xs[j]))
    return best


def calibrate(c, explorer, scale, log=print, only=None):
    """Measure every jump variant on the widest flat platform at hand. ~2-3 minutes."""
    room = 300 / scale                        # minimap px of floor needed (a running jump + run-up)
    p, cur = explorer.here()
    flat = lambda q: _flat_stretch(q)
    if cur is None or flat(cur)[1] - flat(cur)[0] < room:
        costs = explorer.graph.costs_from(cur) if cur else {}
        wide = [q for q in explorer.graph.platforms if q.confirmed and (q.id in costs or cur is None)
                and flat(q)[1] - flat(q)[0] >= room]
        if not wide:
            log(f"calibrate: need a flat floor at least {room:.0f} minimap px wide - none known nearby")
            return None
        q = min(wide, key=lambda q: costs.get(q.id, 1e9))
        a, b = flat(q)
        log(f"calibrate: going to platform {q.id} (flat from x {a:.0f} to {b:.0f}) for room to jump")
        if not explorer.travel(q):
            log("calibrate: couldn't get there")
            return None
        p, cur = explorer.here()
    x0, x1 = flat(cur)            # (only the flat part: on a slope the landing height differs)
    log(f"calibrate: measuring {len(VARIANTS)} kinds of jump on platform {cur.id} "
        f"(flat from x {x0:.0f} to {x1:.0f}), {REPS} each way")
    phys = load() or {}
    variants = {}
    for name, (runup_px, _) in VARIANTS.items():
        if only and name not in only:
            continue
        runup = runup_px / scale
        paths = []
        for i in range(REPS * 2):
            from capture import hp_fraction
            hp = hp_fraction(c.vision.frame())
            if hp is not None and hp < 0.5:
                log(f"calibrate: HP {hp:.0%} - stopping (something is attacking; measure somewhere quiet)")
                return save_partial(phys, variants, log)
            direction = "right" if i % 2 == 0 else "left"
            sign = 1 if direction == "right" else -1
            # take off near one end so there's room to land toward the other
            # (2.5 px in from the ends: the learned ends are often right against a wall)
            x = (x0 + 2.5 + runup) if sign > 0 else (x1 - 2.5 - runup)
            p0, path = leap(c, name, direction, x, scale, bounds=(x0, x1))
            explorer.settle(timeout=1.0)
            if not path or len(path) < 3:
                continue
            end = path[-1]
            if abs(end[2] - p0[1]) > 0.6 or not (x0 - 0.5 <= end[1] <= x1 + 0.5):
                log(f"  {name} {direction}: didn't land back on the platform - not counted")
                continue
            paths.append([(t, p0[0] + sign * (px - p0[0]), py) for t, px, py in path])
        if len(paths) < 2:
            log(f"  {name}: not enough clean jumps - skipped")
            continue
        reach = sorted(abs(pp[-1][1] - pp[0][1]) for pp in paths)
        med = reach[len(reach) // 2]
        paths = [pp for pp in paths if abs(abs(pp[-1][1] - pp[0][1]) - med) <= max(0.6, 0.3 * med)]
        v = summarize(paths, scale)
        import game_physics
        if not game_physics.check(v, log, name):
            continue
        variants[name] = v
        log(f"  {name}: travels {v['reach']:.0f} screen px, rises {v['rise']:.0f}, "
            f"in the air {v['airtime']:.2f}s ({v['samples']} jumps)")
    return save_partial(phys, variants, log)


def save_partial(phys, variants, log=print):
    if not variants:
        return None
    phys["variants"] = {**phys.get("variants", {}), **variants}
    phys["calibrated_at"] = time.strftime("%Y-%m-%d %H:%M")
    save(phys)
    log(f"calibrate: saved {len(variants)} jump measurements to {_character_phys().name}")
    return phys


def learn_floor(c, e, n, span=24.0, step=3.0, depth=0):
    """Walk the floor we're standing on in small steps, right then left, so the learned map
    knows how far it goes (town floors are often stone, which the minimap doesn't draw as a
    platform). Stops at walls and edges."""
    for sign in (1, -1):
        start = n.pos()
        if start is None:
            return
        for _ in range(int(span / step) * (1 if sign > 0 else 2)):
            p = n.pos()
            if p is None:
                return
            nx = p[0] + sign * step
            # (walking over a portal is harmless: portals need Up, and measuring never presses it)
            c.move_to(nx, tol=0.6, timeout=2.0, stuck_after=1.2, max_jumps=0)
            e.settle(timeout=0.8)
            q = n.pos()
            if q is None or abs(q[1] - p[1]) > 0.5:
                e.settle(timeout=1.0)
                if depth < 2:
                    e.log("  floor: walked off an edge onto another floor - learning that one instead")
                    return learn_floor(c, e, n, span, step, depth + 1)
                break
            if abs(q[0] - p[0]) < 0.8:
                break                            # wall (the dot moves in ~0.5 px steps)
        e.log(f"  floor: walked {'right' if sign > 0 else 'left'} to x={n.pos()[0]:.1f}")
    e.rebuild()
    p, cur = e.here()
    if cur is not None:
        e.log(f"  floor learned: platform {cur.id}, x {cur.x0:.1f}-{cur.x1:.1f}")
        mid = (cur.x0 + cur.x1) / 2
        c.move_to(mid, tol=0.6, timeout=4)
        e.settle(timeout=0.8)


if __name__ == "__main__":
    # Measure jumps only (no hunting). Best in a town: wide flat ground and no monsters.
    import sys
    from controller import Controller
    from explore import Explorer
    from nav import Navigator
    c = Controller()
    for _ in range(40):                # the minimap can be hidden for a moment (mouse, tooltip)
        if c.vision.player() is not None:
            break
        time.sleep(0.25)
    n = Navigator(c)
    if not n.layout.scale:
        n.calibrate_scale()            # minimap -> screen px for this map, needed to convert
    e = Explorer(c, n)
    try:
        learn_floor(c, e, n)
        calibrate(c, e, n.scale, only=sys.argv[1:] or None)   # e.g. python bot/moves.py hopF run
    finally:
        c.release_all()
        e.world.save(force=True)
