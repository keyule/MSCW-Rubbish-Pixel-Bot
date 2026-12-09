"""Save raw game screenshots for later labelling (no detection, so it doesn't slow the bot).

Usage: python training/grab_frames.py [seconds] [interval] [folder] [--any]
       (defaults 900, 1.0, dataset_raw/split; without --any only A Split Road frames are kept)
"""
import sys as _sys, pathlib as _pl  # (bot/ and training/ modules)
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1] / _d) for _d in ("bot", "training")]
import sys
import time
from pathlib import Path

import cv2

from capture import Vision, find_minimap

any_map = "--any" in sys.argv
argv = [a for a in sys.argv if a != "--any"]
secs = float(argv[1]) if len(argv) > 1 else 900
every = float(argv[2]) if len(argv) > 2 else 1.0
out = Path(__file__).resolve().parents[1] / (argv[3] if len(argv) > 3 else "dataset_raw/split")
out.mkdir(parents=True, exist_ok=True)
v = Vision()
end, n = time.time() + secs, 0
while time.time() < end:
    t = time.time()
    f = v.frame()
    m = find_minimap(f)
    if m is not None and (any_map or (m[2] - m[0], m[3] - m[1]) == (239, 68)):
        cv2.imwrite(str(out / f"{int(t * 1000)}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        n += 1
    time.sleep(max(0, every - (time.time() - t)))
print(f"saved {n} frames to {out}")
