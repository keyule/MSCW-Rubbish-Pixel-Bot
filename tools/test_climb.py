"""Live movement test: send the character round the current map's floors - highest first, with a
low floor in between so it has to climb back up - using the real explorer, and report how each
move kind went (leaps, climbs, jump-grabs onto ropes).

    python tools/test_climb.py [minutes]

Writes logs/test_climb_<time>.log. Fights nothing: use it on a map with no monsters (a town)."""
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bot"))

import detect                      # noqa: E402
from controller import Controller  # noqa: E402
from explore import Explorer       # noqa: E402
from nav import Navigator          # noqa: E402
import get21                       # noqa: E402

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
log_path = ROOT / "logs" / f"test_climb_{datetime.now():%Y%m%d_%H%M%S}.log"
logf = open(log_path, "w", encoding="utf-8")


def log(msg):
    line = f"{datetime.now():%H:%M:%S.%f}"[:-3] + " " + str(msg)
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


c = Controller(keys=get21.game_keys())
c.loot_while_walking = False
c.random_hops = False
frame = c.vision.frame()
c.vision.player(frame)
detect.Detector(mobs=[]).use_character(frame, log=log)
n = Navigator(c)
ex = Explorer(c, n, climb_source=None)
ex.log = log
ex.walk_tick = lambda pos, direction: False     # walks are one smooth walk (as when hunting)
time.sleep(0.5)
log(f"position exact from the screen: {c.vision.exact()}  scale {n.scale}")
map_key = n.size_key

plats = sorted(ex.graph.platforms, key=lambda p: p.level)
for _ in range(20):                       # (start on a floor, not mid-air or on a rope)
    p0, cur = ex.here()
    if cur is not None:
        break
    if n.on_climbable(p0) is not None:        # hanging on a rope: off it the explorer's way
        ex.off_rope(p0)
    else:
        c.tap(c.keys["jump"]); time.sleep(0.5)
    ex.settle()
p0, cur = ex.here()
reach = {cur.id} | set(ex.graph.costs_from(cur)) if cur else set()
high = [p for p in plats if p.id in reach and p.x1 - p.x0 >= 3][:6]
low = max((p for p in plats if p.id in reach), key=lambda p: p.level, default=None)
if all(i in ex.graph.by_id for i in (20104, 20110, 20113, 40481)):    # Perion: the top, the ground
    B = ex.graph.by_id
    high, low = [B[20104], B[20110], B[20113]], B[40481]
plan = high[:3] + [low] + high[:3]
log("targets: " + ", ".join(f"{p.id} (level {p.level:.0f})" for p in plan))

# pause meter: stretches standing still with no walk/jump key held, while a target is set
import threading
pauses, _pm_stop = [], threading.Event()


import sys, traceback
MAIN_ID = threading.main_thread().ident
pause_where = Counter()                # bot function the main thread was in while standing still

def _where():
    fr = sys._current_frames().get(MAIN_ID)
    stack = traceback.extract_stack(fr) if fr else []
    bot = [f"{Path(s.filename).stem}.{s.name}" for s in stack if "maple" in s.filename]
    # the innermost two bot frames, e.g. "explore.settle < explore.execute"
    return " < ".join(reversed(bot[-2:])) if bot else "?"

def _pause_meter():
    still_since, where = None, Counter()
    while not _pm_stop.is_set():
        tr = c.vision.tracker
        v = tr.velocity() if tr else None
        vertical = not c.vision.y_still(span=0.1, px=2.0)
        moving = (v is not None and abs(v) > 0.5) or vertical or \
            bool(c.held & {"left", "right", "up", "down"})
        now = time.time()
        if moving or target is None:
            if still_since is not None and now - still_since >= 0.3:
                pauses.append((still_since, now - still_since))
                for k, n_ in where.items():
                    pause_where[k] += n_ * 0.03
            still_since, where = None, Counter()
        else:
            if still_since is None:
                still_since = now
            where[_where()] += 1
        time.sleep(0.03)


reached, missed = [], []
end = time.time() + minutes * 60
i = 0
target, t_start = None, None
threading.Thread(target=_pause_meter, daemon=True).start()
y_samples = [0, 0]                     # how often height came from the screen
def _y_meter():
    while True:
        y_samples[0] += 1
        y_samples[1] += bool(c.vision.y_exact())
        time.sleep(0.2)
threading.Thread(target=_y_meter, daemon=True).start()
t_test = time.time()
try:
    while time.time() < end and i < len(plan):
        if n._map_key() != map_key:
            time.sleep(1.0)                    # (the read can flicker mid-drop on a big map)
            if n._map_key() != map_key:
                log("the map changed (a portal?) - stopping")
                break
        if target is None:
            target, t_start = plan[i], time.time()
            ex.target, ex.target_why, ex.moves_to_target = target, "test", 0
            log(f"=== going to platform {target.id} (level {target.level:.0f})")
        ex.observe()
        p, cur = ex.here()
        if p is None:
            time.sleep(0.1)
            continue
        if cur is not None and cur.id == target.id:
            log(f"=== reached {target.id} in {time.time() - t_start:.1f} s")
            reached.append((target.id, time.time() - t_start))
            target, i = None, i + 1
            continue
        if n.on_climbable(p) is not None and not any(
                q.x0 - 0.5 <= p[0] <= q.x1 + 0.5 and abs(q.level_at(p[0]) - p[1]) <= 1.0
                for q in ex.graph.platforms):         # (the explorer's own test: see step())
            ex.off_rope(p)
            continue
        if time.time() - t_start > 120 or cur is None and time.time() - t_start > 20:
            log(f"=== gave up on {target.id} after {time.time() - t_start:.0f} s")
            missed.append(target.id)
            target, i = None, i + 1
            continue
        if cur is None:
            ex.settle(timeout=0.5)
            continue
        if not ex.go(cur, target):
            time.sleep(0.2)
finally:
    c.release_all()
    st = c.vision.tracker.stats if c.vision.tracker else {}
    log(f"tracker: {st}")
    text = log_path.read_text(encoding="utf-8")
    kinds = Counter()
    for m in re.finditer(r"  (leap_\w+|jump_\w+|climb|descend|drop|walk_off|walk|ropechain|ropejump_\w+) "
                         r"(\d+) -> (\d+) at x=", text):
        kinds[re.sub(r"_(left|right)", "", m.group(1))] += 1
    log(f"moves tried: {dict(kinds)}")
    log(f"jump-grabs: {text.count('jump-grab caught')} caught, {text.count('jump-grab missed')} missed")
    log(f"failed moves: {text.count('move failed')}, landed elsewhere: {text.count('landed on ')}")
    log(f"targets reached {len(reached)}/{len(reached) + len(missed)}: {reached}  missed: {missed}")
    _pm_stop.set()
    total = time.time() - t_test
    long_ = sorted(pauses, key=lambda p: -p[1])[:8]
    log(f"height from the screen {y_samples[1]}/{y_samples[0]} of the time; readings: {c.vision.y_why}; minimap window corrected by the screen "
        f"{getattr(c.vision.view, 'screen_overrides', 0) if c.vision.view else '-'}x")
    log("time standing still, by what the bot was doing: " + "; ".join(
        f"{k} {v:.1f}s" for k, v in pause_where.most_common(12)))
    log(f"pauses (standing still 0.3 s+, no key held): {len(pauses)}, {sum(p[1] for p in pauses):.1f} s "
        f"of {total:.0f} s; longest: " + ", ".join(
            f"{datetime.fromtimestamp(a):%H:%M:%S} {d:.1f}s" for a, d in long_))
