"""A tour of towns (or any maps) through portals, with a report.

    python tour.py Ellinia Perion "Kerning City" Henesys

Each leg is tried up to ATTEMPTS times (each attempt re-plans from wherever the character is),
within LEG_MINUTES. logs/tour_<time>.md gets a row per attempt: from, to, result, time, where it
ended, and the last thing travel said - so a review shows where it gets stuck.
"""
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import travel
import wzmaps

ROOT = Path(__file__).parent
ATTEMPTS = 3
LEG_MINUTES = 25.0


def main(dests):
    from controller import Controller
    idx = wzmaps.index()
    name = lambda m: idx.get(m, {}).get("name", m) if m else "?"
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    report = ROOT / "logs" / f"tour_{stamp}.md"
    report.parent.mkdir(exist_ok=True)
    rows = []

    def write():
        lines = [f"# Tour {stamp}", "", "| leg | attempt | from | to | result | time | ended on | last message |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['leg']} | {r['try']} | {name(r['from'])} | {name(r['to'])} | "
                         f"{'arrived' if r['ok'] else 'FAILED'} | {r['secs'] / 60:.1f} min | {name(r['end'])} | {r['why']} |")
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    c = Controller()
    for leg, d in enumerate(dests, 1):
        dst = travel.resolve(d)
        if dst is None:
            print(f"[tour] no map called {d!r} - skipping")
            continue
        leg_end = time.time() + LEG_MINUTES * 60
        for attempt in range(1, ATTEMPTS + 1):
            here = travel.current_map()
            print(f"\n[tour] leg {leg}: {name(here)} -> {name(dst)} (attempt {attempt}) at {datetime.now():%H:%M:%S}")
            stop = threading.Event()
            timer = threading.Timer(max(30.0, leg_end - time.time()), stop.set)
            timer.start()
            last = []

            def log(msg):
                print(msg, flush=True)
                if msg.startswith("[travel]"):
                    last.append(msg.replace("[travel] ", ""))
            t0 = time.time()
            try:
                ok = travel.travel(dst, c=c, log=log, stop_event=stop)
            except Exception as e:
                ok = False
                last.append(f"error {type(e).__name__}: {e}")
            timer.cancel()
            c.release_all()
            try:
                end = travel.current_map()
            except Exception:
                end = None
            why = "" if ok else ("leg time limit" if stop.is_set() else (last[-1] if last else "?"))
            rows.append({"leg": leg, "try": attempt, "from": here, "to": dst, "ok": ok, "secs": time.time() - t0,
                         "end": end, "why": why.replace("|", "/")})
            write()
            print(f"[tour] leg {leg} attempt {attempt}: {'ARRIVED' if ok else 'FAILED - ' + why}", flush=True)
            if ok or time.time() >= leg_end:
                break
    print(f"\n[tour] done - report: {report}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["Ellinia", "Perion", "Kerning City", "Henesys"])
