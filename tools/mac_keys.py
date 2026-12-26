"""Which ways of pressing a key does MapleStory take on a Mac? (The bot itself runs only on Windows.)

    python3 tools/mac_keys.py                      every way, one after the other: walk right, then left
    python3 tools/mac_keys.py --way 1 --key ctrl   one way, another key (left right up down space z ctrl alt shift)
    python3 tools/mac_keys.py --hold 2             hold each key for 2 s

Nothing to install. Run the game in a window (not full screen), put the character on flat ground with
room on both sides, check that the arrow keys walk it, and start this in Terminal. When it says so,
click on the game and leave the mouse and keyboard alone: a voice says the number of each way before
it is tried. Remember which numbers moved the character. After "done" go back to Terminal: it asks
for them and prints a report.

The first time, macOS asks whether Terminal may control the computer: say yes (System Settings >
Privacy & Security > Accessibility). Ctrl+C in Terminal stops it.
"""
import argparse
import ctypes
import platform
import subprocess
import sys
import time

FRAMEWORKS = "/System/Library/Frameworks/"
ARROW = 0x200000 | 0x800000                      # (a real arrow key carries the keypad and fn flags)
KEYS = {"left": (123, ARROW), "right": (124, ARROW), "down": (125, ARROW), "up": (126, ARROW), "space": (49, 0),
        "z": (6, 0), "ctrl": (59, 0x40000), "alt": (58, 0x80000), "shift": (56, 0x20000)}    # name: (code, flags)
MODIFIERS = {"ctrl": "control", "alt": "option", "shift": "shift"}    # (and what AppleScript calls them)
KEY_DOWN, KEY_UP, FLAGS_CHANGED = 10, 11, 12     # event types
REPEAT_AFTER, REPEAT = 0.25, 0.05                # s: a held key is sent again and again, as a keyboard does


def library(name, functions):
    """A system library. functions: {name: (result, arguments...)}"""
    lib = ctypes.CDLL(f"{FRAMEWORKS}{name}.framework/{name}")
    for f, (result, *arguments) in functions.items():
        getattr(lib, f).restype, getattr(lib, f).argtypes = result, arguments
    return lib


class Mac:
    """The parts of macOS this needs, called directly."""

    def __init__(self):
        ptr, u16, u32, i32 = ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint32, ctypes.c_int32
        yes, long = ctypes.c_bool, ctypes.c_long
        self.cg = library("CoreGraphics", {
            "CGEventSourceCreate": (ptr, i32),
            "CGEventSourceKeyState": (yes, i32, u16),
            "CGEventCreateKeyboardEvent": (ptr, ptr, u16, yes),
            "CGEventSetType": (None, ptr, u32),
            "CGEventSetFlags": (None, ptr, ctypes.c_uint64),
            "CGEventSetIntegerValueField": (None, ptr, u32, ctypes.c_int64),
            "CGEventPost": (None, u32, ptr),
            "CGEventPostToPid": (None, i32, ptr),
            "CGPreflightPostEventAccess": (yes,),
            "CGRequestPostEventAccess": (yes,),
            "CGWindowListCopyWindowInfo": (ptr, u32, u32)})
        self.cf = library("CoreFoundation", {
            "CFRelease": (None, ptr),
            "CFArrayGetCount": (long, ptr),
            "CFArrayGetValueAtIndex": (ptr, ptr, long),
            "CFDictionaryGetValue": (ptr, ptr, ptr),
            "CFNumberGetValue": (yes, ptr, long, ptr),
            "CFStringGetCString": (yes, ptr, ctypes.c_char_p, long, u32)})
        self.hid = None                          # (way 6 opens it)

    def front(self):
        """(process id, name) of the app whose window is in front, or None."""
        windows = self.cg.CGWindowListCopyWindowInfo(1 | 16, 0)        # on screen, without the desktop: front to back
        if not windows:
            return None
        try:
            for i in range(self.cf.CFArrayGetCount(windows)):
                w = self.cf.CFArrayGetValueAtIndex(windows, i)
                if self._number(w, "kCGWindowLayer") == 0:             # (0: a normal window, not a menu or the Dock)
                    return self._number(w, "kCGWindowOwnerPID"), self._text(w, "kCGWindowOwnerName")
        finally:
            self.cf.CFRelease(windows)
        return None

    def _value(self, window, key):
        return self.cf.CFDictionaryGetValue(window, ctypes.c_void_p.in_dll(self.cg, key))

    def _number(self, window, key):
        v, n = self._value(window, key), ctypes.c_int(-1)
        if v:
            self.cf.CFNumberGetValue(v, 9, ctypes.byref(n))            # 9: a C int
        return n.value

    def _text(self, window, key):
        v, buf = self._value(window, key), ctypes.create_string_buffer(256)
        if v:
            self.cf.CFStringGetCString(v, buf, len(buf), 0x08000100)   # UTF-8
        return buf.value.decode("utf-8", "replace") or "?"

    def is_down(self, code):
        """Does macOS itself think the key is down? (0: in this login, 1: at the hardware)"""
        return self.cg.CGEventSourceKeyState(0, code) or self.cg.CGEventSourceKeyState(1, code)

    # ---- the ways: each sends one key event ----------------------------------------------------
    def event(self, key, down, again, send, source):
        code, flags = KEYS[key]
        src = self.cg.CGEventSourceCreate(source)
        e = self.cg.CGEventCreateKeyboardEvent(src, code, down)
        if not e:
            raise OSError("macOS made no key event")
        if key in MODIFIERS:
            self.cg.CGEventSetType(e, FLAGS_CHANGED)
            flags = flags if down else 0
        self.cg.CGEventSetFlags(e, flags)
        if again:
            self.cg.CGEventSetIntegerValueField(e, 8, 1)               # 8: this is a repeat
        send(e)
        self.cf.CFRelease(e)
        if src:
            self.cf.CFRelease(src)

    def hardware(self, key, down, again, pid):
        self.event(key, down, again, lambda e: self.cg.CGEventPost(0, e), 1)

    def session(self, key, down, again, pid):
        self.event(key, down, again, lambda e: self.cg.CGEventPost(1, e), 0)

    def annotated(self, key, down, again, pid):
        self.event(key, down, again, lambda e: self.cg.CGEventPost(2, e), 0)

    def to_app(self, key, down, again, pid):
        self.event(key, down, again, lambda e: self.cg.CGEventPostToPid(pid, e), 0)

    def old_driver(self, key, down, again, pid):
        """IOHIDPostEvent: older than the others, and Apple may have switched it off."""
        code, flags = KEYS[key]
        if self.hid is None:
            self.hid = self._open_hid()
        io, port = self.hid
        data = (ctypes.c_uint16 * 128)()                               # (NXEventData, with room to spare)
        data[1], data[4] = int(again), code                            # repeat, keyCode
        kind = FLAGS_CHANGED if key in MODIFIERS else KEY_DOWN if down else KEY_UP
        flags = flags if down or key not in MODIFIERS else 0
        r = io.IOHIDPostEvent(port, kind, Point(0, 0), data, 2, flags, int(key in MODIFIERS))
        if r:
            raise OSError(f"macOS refused it (error {r & 0xffffffff:#x})")

    @staticmethod
    def _open_hid():
        ptr, u32, i32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32
        io = library("IOKit", {
            "IOServiceMatching": (ptr, ctypes.c_char_p),
            "IOServiceGetMatchingService": (u32, u32, ptr),
            "IOServiceOpen": (i32, u32, u32, u32, ptr),
            "IOHIDPostEvent": (i32, u32, u32, Point, ptr, u32, u32, u32)})
        service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"IOHIDSystem"))
        me = ctypes.c_uint32.in_dll(ctypes.CDLL(None), "mach_task_self_")
        port = ctypes.c_uint32()
        r = io.IOServiceOpen(service, me, 1, ctypes.byref(port)) if service else -1
        if r:
            raise OSError(f"macOS doesn't let us open it (error {r & 0xffffffff:#x})")
        return io, port


class Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int16), ("y", ctypes.c_int16)]


def applescript(text, timeout=60):
    """Runs it; raises OSError with what macOS said if it didn't work."""
    r = subprocess.run(["osascript", "-e", text], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise OSError(r.stderr.strip() or "AppleScript failed")
    return r.stdout.strip()


WAYS = [("Key event at the hardware level (what pynput and pyautogui do)", "hardware"),
        ("Key event at the login session level", "session"),
        ("Key event at the last step before the app", "annotated"),
        ("Key event straight to the game's process", "to_app"),
        ("AppleScript, through System Events (short taps, not a hold)", None),
        ("The old keyboard driver call, IOHIDPostEvent", "old_driver")]


def press(mac, way, key, hold, pid):
    """Hold the key for `hold` s. True if macOS itself saw it go down."""
    code = KEYS[key][0]
    if way is None:
        if key in MODIFIERS:
            name = MODIFIERS[key]
            lines = f"key down {name}\ndelay {hold}\nkey up {name}"
        else:
            lines = f"repeat {max(1, round(hold / REPEAT))} times\nkey code {code}\ndelay {REPEAT}\nend repeat"
        applescript(f'tell application "System Events"\n{lines}\nend tell')
        return None                              # (it is over before we could look)
    send, seen = getattr(mac, way), False
    start = time.time()
    try:
        send(key, True, False, pid)
        again = start + REPEAT_AFTER
        while time.time() < start + hold:
            time.sleep(0.01)
            seen = seen or mac.is_down(code)
            if time.time() >= again and key not in MODIFIERS:
                send(key, True, True, pid)
                again += REPEAT
    finally:
        send(key, False, False, pid)             # (also after Ctrl+C: never leave a key held)
    return seen


def say(text):
    try:
        subprocess.run(["say", text], timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def wait_for(mac, want, wait=120):
    """The app in front once want(it) is true; stops the test after `wait` s."""
    end = time.time() + wait
    while time.time() < end:
        app = mac.front()
        if app and want(app):
            return app
        time.sleep(0.2)
    sys.exit("The game didn't come to the front - stopping.")


def permissions(mac, numbers):
    """Ask macOS now for what the ways need: a question popping up later would cover the game."""
    if not mac.cg.CGPreflightPostEventAccess():
        mac.cg.CGRequestPostEventAccess()
        print("macOS has to allow Terminal to press keys: System Settings > Privacy & Security >\n"
              "Accessibility, and switch Terminal on. (If nothing moves later: quit Terminal, open it\n"
              "again and start this test again.)")
        input("Press Enter when it is on. ")
    if 5 in numbers:
        try:
            applescript('tell application "System Events" to get name')
        except (OSError, subprocess.TimeoutExpired) as ex:
            print(f"Way 5 will probably not work, macOS didn't allow it: {ex}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--way", type=int, action="append", choices=range(1, len(WAYS) + 1), help="only this one")
    ap.add_argument("--key", action="append", choices=list(KEYS), help="press this key (default: right, then left)")
    ap.add_argument("--hold", type=float, default=0.8, help="seconds to hold each key")
    a = ap.parse_args()
    if sys.platform != "darwin":
        sys.exit("This test is for a Mac.")
    numbers, keys = a.way or list(range(1, len(WAYS) + 1)), a.key or ["right", "left"]
    mac = Mac()
    permissions(mac, numbers)
    here = mac.front()
    print("\nNow click on the game, then leave the mouse and keyboard alone.")
    pid, name = game = wait_for(mac, lambda app: not here or app[0] != here[0])
    print(f"Sending keys to {name}.")
    time.sleep(2)

    what = {}
    for n in numbers:
        title, way = WAYS[n - 1]
        wait_for(mac, lambda app: app == game)
        print(f"  {n}  {title}")
        say(str(n))
        time.sleep(0.5)
        try:
            seen = []
            for key in keys:
                seen.append(press(mac, way, key, a.hold, pid))
                time.sleep(0.4)
            what[n] = ("" if None in seen or way == "to_app"           # (way 4 goes past macOS: nothing to see)
                       else "macOS saw the key" if all(seen) else "macOS did not see the key")
        except Exception as ex:                  # (a way this macOS no longer has: go on with the next)
            what[n] = f"error: {ex}"
            print(f"     {what[n]}")
        time.sleep(1.5)
    say("done")

    answer = input("\nWhich numbers moved the character? (for example: 1 3 - or just Enter for none) ")
    moved = {int(x) for x in answer.replace(",", " ").split() if x.isdigit()}
    print(f"\n---- report ----\nmacOS {platform.mac_ver()[0]}, {platform.machine()}, Python {platform.python_version()}"
          f"\napp: {name}, keys: {' '.join(keys)}, held {a.hold:g} s")
    for n in numbers:
        print(f"{n}  {'WORKED ' if n in moved else 'nothing'}  {WAYS[n - 1][0]}" + (f" - {what[n]}" if what[n] else ""))
    print("----------------")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")
