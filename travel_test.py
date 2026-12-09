"""Travel test: trips to random maps on Victoria Island, with a report.

    python travel_test.py [trips] [max minutes per trip]

Picks destinations reachable through portals from wherever the character is (field maps with
monsters mostly, a few towns and inside maps), travels there with travel.py, and writes
logs/travel_test_<time>.md: one row per trip (from, to, portals, result, time, where it ended,
why it stopped) plus a summary of maps reached and maps that failed. Each trip is cut off after
the time limit; the next trip starts from wherever the character ended up.
"""
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import travel
import wzmaps

ROOT = Path(__file__).parent


def victoria(mid):
    return mid.startswith("01") and not mid.startswith("0100000")   # (not Lith Harbor's island side)


def pick(here, tried, rng):
    """A destination 1-6 portals away: mostly maps with monsters, never one tried before."""
    idx = wzmaps.index()
    hops = travel.hops_from(here)
    cands = [m for m, h in hops.items() if 1 <= h <= 6 and m not in tried and victoria(m)]
    if not cands:
        cands = [m for m, h in hops.items() if 1 <= h and m not in tried]
    if not cands:
        return None
    fields = [m for m in cands if wzmaps.load(m)["spawns"]]
    pool = fields if fields and rng.random() < 0.8 else cands
    return rng.choice(pool)


def main(trips=12, minutes=10.0, seed=None):
    from controller import Controller
    idx = wzmaps.index()
    rng = random.Random(seed)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    report = ROOT / "logs" / f"travel_test_{stamp}.md"
    report.parent.mkdir(exist_ok=True)
    c = Controller()
    rows, tried = [], set()
    name = lambda m: idx.get(m, {}).get("name", m) if m else "?"

    def write():
        ok = [r for r in rows if r["ok"]]
        bad = [r for r in rows if not r["ok"]]
        lines = [f"# Travel test {stamp}", "",
                 f"{len(ok)} of {len(rows)} trips arrived.", "",
                 "| # | from | to | portals | result | time | ended on | why it stopped |",
                 "|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows, 1):
            lines.append(f"| {i} | {name(r['from'])} | {name(r['to'])} | {r['hops']} | "
                         f"{'arrived' if r['ok'] else 'FAILED'} | {r['secs'] / 60:.1f} min | {name(r['end'])} | "
                         f"{r['why'] if not r['ok'] else ''} |")
        lines += ["", "## Reached", ""] + [f"- {name(r['to'])} ({r['to']})" for r in ok]
        lines += ["", "## Failed", ""] + [f"- {name(r['to'])} ({r['to']}): stuck on {name(r['end'])} - {r['why']}"
                                          for r in bad]
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for k in range(trips):
        here = travel.current_map()
        if here is None:
            print("[test] can't tell which map we're on - stopping")
            break
        dst = pick(here, tried, rng)
        if dst is None:
            print("[test] nowhere left to go")
            break
        tried.add(dst)
        steps = travel.plan(here, dst) or []
        print(f"\n[test] trip {k + 1}/{trips}: {name(here)} -> {name(dst)} ({len(steps)} portals)")
        stop = threading.Event()
        timer = threading.Timer(minutes * 60, stop.set)
        timer.start()
        last = []

        def log(msg):
            print(msg)
            if msg.startswith("[travel]"):
                last.append(msg)
        t0 = time.time()
        try:
            ok = travel.travel(dst, c=c, log=log, stop_event=stop)
        except Exception as e:
            ok, last = False, last + [f"error: {type(e).__name__}: {e}"]
        timer.cancel()
        secs = time.time() - t0
        try:
            end = travel.current_map()
        except Exception:
            end = None
        why = "" if ok else ("time limit" if stop.is_set() else (last[-1].replace("[travel] ", "") if last else "?"))
        rows.append({"from": here, "to": dst, "hops": len(steps), "ok": ok, "secs": secs, "end": end, "why": why})
        print(f"[test] {'ARRIVED' if ok else 'FAILED'} in {secs / 60:.1f} min" + ("" if ok else f" - {why}"))
        write()
        c.release_all()
    print(f"\n[test] report: {report}")
    return report


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    mins = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    main(n, mins)
