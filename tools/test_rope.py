"""Live test of grabbing one rope: logs the position many times a second while the navigator
tries to grab and climb the rope at minimap x (from the floor we stand on).

    python tools/test_rope.py <rope x> [chain]

With "chain", runs the whole rope chain move the explorer would use from this floor (the rope,
then jumping off its top). Writes logs/test_rope_<time>.log. Fights nothing."""
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bot"))

import detect                      # noqa: E402
from controller import Controller  # noqa: E402
from explore import Explorer       # noqa: E402
from nav import Navigator          # noqa: E402
import get21                       # noqa: E402

rope_x = float(sys.argv[1])
chain = len(sys.argv) > 2 and sys.argv[2] == "chain"
log_path = ROOT / "logs" / f"test_rope_{datetime.now():%Y%m%d_%H%M%S}.log"
logf = open(log_path, "w", encoding="utf-8")
T0 = time.time()


def log(msg):
    line = f"{time.time() - T0:6.2f} " + str(msg)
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
time.sleep(0.5)
p0, cur = ex.here()
log(f"start pos {p0} floor {cur.id if cur else None} scale {n.scale} exact={c.vision.exact()}")
for r in n.layout.climbables:
    if abs(r["x"] - rope_x) <= 2:
        log(f"rope: { {k: r.get(k) for k in ('x', 'bottom', 'top', 'reach', 'rope_bottom', 'rope_top', 'ladder', 'jg_ok', 'jg_miss')} }")
log(f"portals near: {[p for p in n.portals if abs(p[0] - rope_x) < 8]}")

stop = threading.Event()
held = []


def watch():
    last = None
    while not stop.is_set():
        p = n.pos()
        keys = sorted(getattr(c, "_held", None) or getattr(c, "held", None) or [])
        s = (round(p[0], 1), round(p[1], 1)) if p else None
        if s != last:
            log(f"   pos {s} keys {keys}")
            last = s
        time.sleep(0.03)


threading.Thread(target=watch, daemon=True).start()
try:
    if chain and cur is not None:
        found = [(k, v) for k, v in ex.graph.chains.items() if len(k) == 2 and k[0] == cur.id
                 and abs(v[0] - rope_x) < 1]
        log(f"chains from here: {found}")
        if found:
            (a, b), xs = found[0]
            land = ex.graph.chains.get((a, b, "land"))
            ok = n.rope_chain(xs, bounds=(cur.x0, cur.x1), log=log, to=ex.graph.chains.get((a, b, "to")))
            log(f"rope_chain -> {ok}")
            if ok and land:
                n.jump_off_rope("right" if land > 0 else "left", land=ex.graph.by_id[b])
    else:
        ok = n.climb_at(rope_x, verbose=True, bounds=(cur.x0, cur.x1) if cur else None)
        log(f"climb_at -> {ok}")
    time.sleep(0.8)
    log(f"end pos {n.pos()}")
finally:
    stop.set()
    c.release_all()
    log(f"log: {log_path}")
