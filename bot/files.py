"""The bot's own small files: JSON that is never left half written, and log lines that stay whole
when several threads print at once."""
import json
import os
import threading
import time
from pathlib import Path


def write_json(path, data, indent=1):
    """Write `data` beside `path` and swap it in: closed or killed on the way, the old file is still
    there. (Written in place, a map saved every 5 s was cut off now and then, and couldn't be read
    again.) OSError if the file stays locked."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")     # (two may save at once)
    tmp.write_text(json.dumps(data, indent=indent))
    for wait in (0.02, 0.05, 0.1, 0.2, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:                  # (OneDrive, or someone reading it just now)
            if wait is None:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(wait)


def load_json(path, tries=5):
    """The dict in `path`, {} if there is no such file. It looks again for a moment if the file is
    locked or half written; then OSError (can't be opened) or ValueError (makes no sense)."""
    path = Path(path)
    for left in range(tries - 1, -1, -1):
        try:
            d = json.loads(path.read_text())
            if not isinstance(d, dict):
                raise ValueError("not a JSON object")
            return d
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            if not left:
                raise
        time.sleep(0.2)


def learned(path):
    """load_json for what the bot learned: a file that makes no sense counts as empty (it is learned
    again) and is kept as <name>.unreadable."""
    path = Path(path)
    try:
        return load_json(path)
    except ValueError as e:
        print(f"[map] {path.name} can't be read ({e}) - learning it again, the old one is kept as {path.name}.unreadable")
        try:
            path.with_name(path.name + ".unreadable").write_bytes(path.read_bytes())
        except OSError:
            pass
        return {}


class WholeLines:
    """print() hands a line over in pieces ("stats:", " ", "{...}", newline), and the bot, its watchers
    and the window print at the same time: each thread's pieces wait here until its line is whole."""

    def __init__(self):
        self._mine = threading.local()

    def add(self, s):
        """The lines that `s` completes, without their newlines."""
        *lines, self._mine.rest = (getattr(self._mine, "rest", "") + s).split("\n")
        return lines
