"""For test_app.py and test_pages.py: the Mesos Watch window, built hidden, with settings of its own
(never your settings.json)."""
import json
import sys
import tempfile
import tkinter
import types
import unittest
from pathlib import Path

import fake                                                                # noqa: F401  (blocks writes to the project)

sys.path.insert(0, str(fake.ROOT))
import app                                                                 # noqa: E402
import character                                                           # noqa: E402
from ui import config                                                      # noqa: E402

OLD = {"keys": {"attack": "ctrl", "pickup": "z", "jump": "space"}, "profile": "swordsman", "hunt_rotate_min": 10,
       "timers": [{"name": "Buff 1", "key": "f1", "every": 150}, {"name": "Pet food", "key": "f2", "every": 600}]}


class Window(unittest.TestCase):
    """One window for all tests of a class (building it takes a second): every test starts with
    the OLD settings and the fields as they were."""
    shown = False                                             # True: really on screen, but see-through
    first = json.dumps(OLD)                                   # settings.json when the window opens

    @classmethod
    def setUpClass(cls):
        try:
            tkinter.Tk().destroy()
        except tkinter.TclError as e:
            raise unittest.SkipTest(f"no screen to build a window on: {e}")
        folder = Path(tempfile.mkdtemp())
        cls.file, cls.hotkeys = folder / "settings.json", []
        cls.file.write_text(cls.first)
        out = sys.stdout, sys.stderr                          # (the window takes them for its log)
        cls.addClassCleanup(lambda: setattr(sys, "stdout", out[0]) or setattr(sys, "stderr", out[1]))
        for thing, name, value in ((config, "SETTINGS", cls.file), (character, "FILE", folder / "characters.json"),
                                   (app, "Hotkeys", lambda keys, *a: cls.hotkeys.append(keys) or
                                    types.SimpleNamespace(close=lambda: None)),
                                   (app.App, "watch_game", lambda self: None),
                                   (app.App, "covers_game", lambda self: False),
                                   (app.widgets.Window, "deiconify", app.widgets.Window.deiconify if cls.shown else lambda self: None)):
            cls.addClassCleanup(setattr, thing, name, getattr(thing, name))
            setattr(thing, name, value)
        cls.app = app.App()
        cls.addClassCleanup(cls.app.root.destroy)
        cls.fields = [(v, v.get()) for v in cls.variables(vars(cls.app))]

    @classmethod
    def variables(cls, x):
        if isinstance(x, tkinter.Variable):
            yield x
        elif isinstance(x, (dict, list, tuple)):
            for v in x.values() if isinstance(x, dict) else x:
                yield from cls.variables(v)

    def setUp(self):
        self.file.write_text(json.dumps(OLD))
        self.app.s, self.app.who = config.load_settings(), {}
        for v, value in self.fields:
            v.set(value)
        self.app.show_plan()
        self.app.say("")

    def saved(self):
        return json.loads(self.file.read_text())

    def says(self):
        return self.app.lbl_say.cget("text")
