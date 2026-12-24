"""Run all tests: every tests/test_*.py at the same time, each in a Python of its own (the fake
game swaps the clock and the screen reading of the whole bot). Takes about ten seconds.

    python tests/run.py                 # all
    python tests/run.py rounds quests   # only these files
    python tests/test_rounds.py -v      # one file, every test by name"""
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def one(f):
    r = subprocess.run([sys.executable, str(f)], cwd=HERE.parent, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"})
    n = re.search(r"Ran (\d+) test", r.stderr)
    skipped = re.search(r"skipped=(\d+)", r.stderr)
    return f, r.returncode == 0 and bool(n), int(n[1]) if n else 0, int(skipped[1]) if skipped else 0, r.stderr


def main():
    want = sys.argv[1:]
    files = [f for f in sorted(HERE.glob("test_*.py")) if not want or f.stem[5:] in want]
    if not files:
        sys.exit("no such test file: " + " ".join(want))
    t, total, bad, missed = time.time(), 0, [], 0
    with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        for f, ok, n, skipped, text in pool.map(one, files):
            total, missed = total + n, missed + skipped
            print(f"{'ok  ' if ok else 'FAIL'} {f.name:20} {n:3} tests" + (f", {skipped} skipped" if skipped else ""))
            if not ok:
                bad.append((f, text))
    for f, text in bad:
        print(f"\n==== {f.name}\n{text}")
    print(f"\n{total} tests in {time.time() - t:.0f} s" + (f", {missed} skipped (no game map data?)" if missed else "") +
          (f" - {len(bad)} file(s) FAILED" if bad else ", all passed" if not missed else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
