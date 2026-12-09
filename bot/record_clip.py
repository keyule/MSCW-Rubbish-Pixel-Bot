"""Record a short gameplay clip of the MapleStory window to an .mp4.

Usage: python bot/record_clip.py [seconds] [fps]      (defaults 60 s, 30 fps)
       -> recordings/maple_YYYYmmdd_HHMMSS.mp4

Only the game window is captured (the same picture the bot reads), so it works with the bot
running or not, and with other windows beside it. Plays back at real speed: if a grab runs
late, the previous frame is repeated rather than the clip speeding up.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from capture import find_window, grab

OUT = Path(__file__).resolve().parents[1] / "recordings"


def record(seconds=60.0, fps=30, stop=None, log=print):
    """Returns the saved file's path. `stop` (a threading.Event) ends it early."""
    hwnd = find_window()
    if not hwnd:
        raise RuntimeError("MapleStory window not found")
    first = grab(hwnd)
    h, w = first.shape[:2]
    OUT.mkdir(exist_ok=True)
    path = OUT / f"maple_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    # mp4v: OpenCV's pip build has no working H.264 encoder (it claims avc1, then can't load it)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError("couldn't open the video writer")
    log(f"recording {seconds:.0f}s of gameplay to {path}")
    start, n, last = time.time(), 0, first
    try:
        while time.time() - start < seconds and not (stop and stop.is_set()):
            due = int((time.time() - start) * fps)       # frames the clip should have by now
            try:
                f = grab(hwnd)
                if f.shape[:2] == (h, w):                 # window resized mid-clip: keep the last
                    last = f
            except Exception:
                pass
            frame = cv2.cvtColor(last, cv2.COLOR_RGB2BGR)
            while n <= due:
                vw.write(frame)
                n += 1
            time.sleep(max(0.0, start + n / fps - time.time()))
    finally:
        vw.release()
    log(f"saved {n / fps:.0f}s clip ({path.stat().st_size / 1e6:.1f} MB): {path}")
    return path


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    rate = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    record(secs, rate)
