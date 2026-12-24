"""Start: the window's settings, the training session and the hunting loop together, in the fake game."""
import json
import tempfile
import threading
import unittest
from pathlib import Path

import fake
import sim                                                                 # (fake.py puts tools/ and bot/ on the path)

fake.sys.path.insert(0, str(fake.ROOT))
import app                                                                 # noqa: E402
import brain                                                               # noqa: E402
import detect                                                              # noqa: E402
import session                                                             # noqa: E402
from ui import config                                                      # noqa: E402


class Start(fake.GameTest):
    def go(self, minutes, **settings):
        file = Path(tempfile.mkdtemp()) / "settings.json"
        file.write_text(json.dumps({"keys": {"attack": "ctrl", "pickup": "z", "jump": "space"}, **settings}))
        self.patch(config, "SETTINGS", file)
        self.patch(session, "time", sim.CLOCK)
        self.patch(detect, "IGNORED", set())
        g, real = self.game(style="clear"), brain.Brain
        self.patch(brain, "Brain", lambda use_yolo, weights, **k: real(
            detector=sim.Det(g.w), nav=g.nav, explorer=g.ex, **k))
        s, stop = config.load_settings(), threading.Event()
        return session._session(s, stop, minutes, app.make_build(s, stop), None, g.c)

    def test_it_hunts_by_the_windows_settings(self):
        h = self.go(1.5, rotation_style="clear", until_level=30, attack_range=45,
                    stat_points={"on": True, "key": "s", "goals": {"DEX": {"mode": "to", "n": 40}}, "rest": "STR"})
        self.assertGreater(h.stats["kills"], 3)
        self.assertEqual((h.until_level, h.stat_plan["goals"], h.clear_mode), (30, {"DEX": ("to", 40)}, True))


if __name__ == "__main__":
    unittest.main()
