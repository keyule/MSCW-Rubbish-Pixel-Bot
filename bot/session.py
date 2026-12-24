"""One training session: the maps of the training plan in turn, how long on each, and the trips
between them.

Settings: "hunt_plan" (map ids; none = where the character is), "hunt_minutes" ({map id: minutes};
a map without one gets "hunt_rotate_min") and "hunt_vary_min" (2: every turn is 1-2 minutes longer or
shorter, so it never leaves a map on the same minute)."""
import random
import time

VARY = 2.0           # min, when settings don't say


MAX_RETURNS = 5      # times a session travels back to the training map after the map changed


def hunt_plan(s):
    """The training plan: a list of map ids ([] = train where the character is)."""
    plan = [m for m in (s.get("hunt_plan") or []) if m]
    if not plan and s.get("hunt_map"):
        plan = [s["hunt_map"]]
    return plan


def several(s):
    """Training from map to map? (It then always clears every floor, whatever style is picked.)"""
    return len(hunt_plan(s)) > 1


def style_of(s):
    """How it goes round a map: "fast", "clear", "stay" or "off"."""
    if several(s):
        return "clear"
    return (s.get("rotation_style") or "fast") if s.get("rotation", True) else "off"


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def minutes_on(s, mid):
    """Minutes a turn on map `mid` lasts, before the random part."""
    base = _num(s.get("hunt_rotate_min"), 0) or 20.0
    return max(1.0, _num((s.get("hunt_minutes") or {}).get(str(mid)), base) or base)


def turn_minutes(s, mid, rnd=random):
    """How long this turn lasts: 10 +- 2 is 8-9 or 11-12 (never the same as set, and at most half
    a short turn)."""
    base = minutes_on(s, mid)
    vary = min(max(0.0, _num(s.get("hunt_vary_min"), VARY)), base / 2)
    return base + rnd.choice((-1, 1)) * rnd.uniform(vary / 2, vary)


def map_name(mid, idx=None):
    if idx is None:
        try:
            import wzmaps
            idx = wzmaps.index()
        except Exception:
            idx = {}
    return idx.get(str(mid), {}).get("name") or str(mid)


def plan_text(s, idx=None):
    """One line for the main window: what Start will do."""
    plan = hunt_plan(s)
    if not plan:
        return "Trains where the character stands"
    if len(plan) == 1:
        return f"Walks to {map_name(plan[0], idx)} and trains there"
    return f"{len(plan)} maps in turn: " + ", ".join(f"{map_name(m, idx)} {minutes_on(s, m):g} min" for m in plan)


def bounce_order(n, start, step):
    """Plan indices walked back and forth from `start`, first in direction `step` (+1/-1):
    n=4, start=3 -> [3, 2, 1, 0, 1, 2]. One full cycle; the hunt repeats it."""
    if n < 2:
        return [0]
    cycle = list(range(n)) + list(range(n - 2, 0, -1))      # 0 1 2 3 2 1
    # the place in the cycle that is `start` heading `step`
    pos = next(j for j, v in enumerate(cycle)
               if v == start and (cycle[(j + 1) % len(cycle)] - v) == step)
    return cycle[pos:] + cycle[:pos]


def plan_order(plan, c):
    """The order to hunt a plan of several maps in: begin on the map we're on (or the plan's
    map nearest to it) and go along the plan from there, back and forth - standing on the 4th
    of 4 maps it hunts 4, 3, 2, 1, 2, 3, 4 ... instead of walking all the way to the 1st first."""
    n = len(plan)
    start = 0
    try:
        import travel
        from nav import Navigator
        nv = Navigator(c)
        here = f"{nv.wz['id']:09d}" if nv.wz else None
        ids = [str(travel.resolve(m) or m) for m in plan]
        if here in ids:
            start = ids.index(here)
            print(f"[app] already on {nv.wz['name']}: starting the plan there")
        elif here:
            hops = [len(travel.plan(here, m) or [None] * 99) for m in ids]
            start = min(range(n), key=lambda j: hops[j])
            print(f"[app] the nearest map of the plan is {travel.wzmaps.index()[ids[start]]['name']} "
                  f"({hops[start]} portal(s) away): starting there")
    except Exception as e:
        print(f"[app] couldn't tell where we are ({e}) - starting the plan at its first map")
    # toward the far end first (from the 4th of 4: down to the 1st)
    step = -1 if start == n - 1 or (start > 0 and start >= n - 1 - start) else 1
    order = bounce_order(n, start, step)
    import wzmaps
    idx = wzmaps.index()
    names = [idx.get(str(plan[j]), {}).get("name", plan[j]) for j in order]
    print(f"[app] training order: {' -> '.join(names)} -> (and back again)")
    return order


def carry_session(old, new):
    """A new map gets a new Hunter - but the stats are for the whole session: kills, EXP,
    level-ups, loot and the run's start time carry over (they used to start from zero on every
    map of a walk-and-hunt plan). So does the channel-change timing."""
    if old is None or new is None:
        return
    for k, v in old.stats.items():
        if isinstance(v, (int, float)):
            new.stats[k] = new.stats.get(k, 0) + v
    new.exp_gained += old.exp_gained
    new.levelups += old.levelups
    new.started = old.started
    new.level, new.points_due = old.level, old.points_due
    for k in ("cc_last", "cc_hops", "cc_next_ok"):
        if hasattr(old, k):
            setattr(new, k, getattr(old, k))
    lo, ln = getattr(old, "loot", None), getattr(new, "loot", None)
    if lo is not None and ln is not None:
        for name, n in lo.items.items():
            ln.items[name] = ln.items.get(name, 0) + n
        ln.mesos += lo.mesos
        ln.pickups += lo.pickups
        ln.exp_events += lo.exp_events


def hunt_with_travel(s, stop, minutes, build, keys, on_hunter=None):
    """_session with one controller for all of it, closed at the end (its threads)."""
    from controller import Controller
    c = Controller(keys=keys, stop_event=stop)
    try:
        return _session(s, stop, minutes, build, on_hunter, c)
    finally:
        c.close()


def _session(s, stop, minutes, build, on_hunter, c):
    """Train for `minutes` (0 = until stopped), following the plan:
      no maps     right here
      one map     travel there through portals (travel.py) and stay; if the map changes (a stray
                  portal, a death and a respawn in town) travel back - up to MAX_RETURNS times
      two or more turn_minutes() on each, travel to the next, round and round
    build(controller) -> Hunter. Returns the last Hunter (or None)."""
    end = time.time() + (minutes * 60 if minutes > 0 else 10 ** 9)
    plan = hunt_plan(s)
    many = len(plan) > 1
    order = plan_order(plan, c) if many else list(range(len(plan)))
    h = turn_end = None              # turn_end: when this map's turn is over (None: not begun)
    returns = i = 0
    while not stop.is_set():
        k = order[i % len(order)] if plan else None
        target = plan[k] if plan else None
        name = map_name(target) if target else None
        if target:
            import travel
            print(f"[app] training map: {name}" + (f" ({k + 1} of {len(plan)})" if many else ""))
            if not travel.travel(target, c=c, log=print, stop_event=stop):
                if many and not stop.is_set():
                    print(f"[app] couldn't get to {name} - trying the next map in the plan")
                    i, turn_end = i + 1, None
                    returns += 1
                    if returns > MAX_RETURNS:
                        print("[app] too many failed trips - stopping")
                        return h
                    continue
                print("[app] couldn't get to the training map - stopping")
                return h
            if stop.is_set():
                return h
        prev, h = h, build(c)
        carry_session(prev, h)
        if many and turn_end is None:
            m = turn_minutes(s, target)
            turn_end = time.time() + m * 60
            print(f"[app] {m:.1f} minutes on {name} this time")
        if many:
            h.turn = {"until": turn_end, "next": map_name(plan[order[(i + 1) % len(order)]])}
        if on_hunter:
            on_hunter(h)
        until = min(end, turn_end) if many else end
        h.run(max(1.0, until - time.time()))
        if stop.is_set() or h.goal_reached or time.time() >= end - 5:
            return h
        if many and time.time() >= turn_end - 5:
            i, turn_end = i + 1, None                    # this map's turn is over: the next one
            print(f"[app] done on {name} - moving on")
            continue
        if h.map_changed_stop and target:
            returns += 1
            if returns > MAX_RETURNS:
                print(f"[app] the map changed {returns} times - stopping")
                return h
            print(f"[app] the map changed - travelling back to {name} ({returns}/{MAX_RETURNS})")
            time.sleep(1.0)
            continue
        return h
    return h
