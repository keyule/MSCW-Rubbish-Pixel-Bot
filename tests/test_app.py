"""Settings in the window: saved by themselves, nonsense refused. And the live picture."""
import json
import time
import types
import unittest
from unittest import mock

import numpy

from window import OLD, Window, app, config


class Settings(Window):
    def test_saves_what_is_set(self):
        self.app.key_vars["potion_key"].set("end")
        self.app.v_minutes.set("30")
        self.app.v_hp_at.set(65)
        self.assertTrue(self.app.save_settings(), self.says())
        s = self.saved()
        self.assertEqual((s["potion_key"], s["minutes"], s["hp_potion_at"]), ("end", 30, 0.65))

    def test_a_change_saves_itself(self):
        self.app.SAVE_AFTER = 1
        self.app.v_until.set("30")
        self.app.changed()
        end = time.time() + 5
        while self.app._save_job and time.time() < end:
            self.app.root.update()
        self.assertEqual(self.saved()["until_level"], 30)

    def test_buffs_are_kept_and_the_old_pet_food_is_dropped(self):
        self.assertTrue(self.app.save_settings(), self.says())
        self.assertEqual([(t["name"], t["key"], t["every"]) for t in self.saved()["timers"]],
                         [("Buff 1", "f1", 150), ("Buff 2", "", 0), ("Buff 3", "", 0)])

    def test_what_makes_no_sense_is_refused_and_nothing_changes(self):
        before = self.saved()
        for var, bad, word in ((self.app.key_vars["keys.attack"], "banana", "banana"),
                               (self.app.key_vars["keys.jump"], "", "Jump"),
                               (self.app.key_vars["hotkeys.finish"], "ctrl", "Attack"),
                               (self.app.v_minutes, "soon", "numbers"),
                               (self.app.v_range, "far", "range")):              # (typing turns "weapon's reach" off)
            with self.subTest(bad=bad):
                old = var.get()
                var.set(bad)
                self.assertFalse(self.app.save_settings())
                self.assertIn(word, self.says())
                self.assertEqual(self.saved(), before)
                var.set(old)
        self.assertTrue(self.app.save_settings(), self.says())

    def test_a_key_is_set_by_pressing_it(self):
        b = next(w for w in self.everything(self.app.pages["Settings"]) if isinstance(w, app.t.KeyButton))
        b.listen()
        b.pressed(types.SimpleNamespace(keysym="Prior"))
        self.assertEqual(b.var.get(), "pageup")
        b.listen()
        b.pressed(types.SimpleNamespace(keysym="Escape"))
        self.assertEqual((b.var.get(), b.waiting), ("pageup", False))

    def everything(self, w):
        for c in w.winfo_children():
            yield c
            yield from self.everything(c)

    def test_a_characters_own_keys_stay_while_it_trains(self):
        """(Any change of a setting put the profile's chair key back over them.)"""
        c = types.SimpleNamespace(keys={"chair": "k"}, skill_off=True)
        self.app.hunter = types.SimpleNamespace(c=c, own_keys={"chair": "k"}, use_settings=lambda s: None)
        self.addCleanup(setattr, self.app, "hunter", None)
        self.app.key_vars["keys.attack"].set("x")
        self.assertTrue(self.app.save_settings(), self.says())
        self.assertEqual((c.keys["chair"], c.keys["attack"]), ("k", "x"))
        self.app.hunter.own_keys = {}
        self.assertTrue(self.app.save_settings(), self.says())
        self.assertEqual(c.keys["chair"], "n")                   # (the profile's)

    def unreadable(self, text):
        self.file.write_text(text)
        self.app.s = config.load_settings()
        self.addCleanup(setattr, config, "UNREADABLE", "")

    def test_a_file_it_cannot_read_is_never_saved_over(self):
        """(A stray comma, or the file locked by OneDrive: every profile, key and the webhook were gone.)"""
        text = json.dumps({"_active": "Mine", "_profiles": {"Mine": OLD, "Other": OLD}})[:-1] + ",}"
        self.unreadable(text)
        self.app.v_minutes.set("30")
        self.app.save_settings()
        config.use_profile(config.ACTIVE_PROFILE)
        self.assertEqual(self.file.read_text(), text)
        self.assertIn("can't be read", self.says())

    def test_no_file_is_a_fresh_start(self):
        self.file.unlink()
        self.app.s = config.load_settings()
        self.assertEqual(config.UNREADABLE, "")
        self.assertTrue(self.app.save_settings(), self.says())
        self.assertTrue(self.file.exists())

    def test_deleting_the_bad_file_lets_it_save_again(self):
        self.unreadable("{")
        self.file.unlink()
        for minutes in ("30", "40"):
            self.app.v_minutes.set(minutes)
            self.app.save_settings()
            self.assertEqual(str(self.saved()["minutes"]).split(".")[0], minutes)

    def test_new_hotkeys_work_at_once(self):
        self.app.key_vars["hotkeys.start_stop"].set("f8")
        self.assertTrue(self.app.save_settings(), self.says())
        self.assertEqual(self.hotkeys[-1]["start_stop"], "f8")


class LivePicture(Window):
    """MapleStory closed while the live picture was on: the window hung until it was closed (12-25)."""

    def setUp(self):
        super().setUp()
        frame = numpy.zeros((768, 1366, 3), numpy.uint8)
        self.app.hunter = types.SimpleNamespace(
            view={"frame": frame, "player": None}, c=types.SimpleNamespace(vision=types.SimpleNamespace(hwnd=0x7FFFFFF0)))
        self.addCleanup(setattr, self.app, "hunter", None)
        self.addCleanup(setattr, self.app, "state", "idle")

    def shows(self):
        t = time.perf_counter()
        self.app._view_img = None
        self.app.refresh_view()
        self.assertLess(time.perf_counter() - t, 1.0)
        return self.app._view_img is not None

    def test_a_closed_game_does_not_hold_up_the_window(self):
        self.app.state = "running"
        self.assertTrue(self.shows(), "the bot's last look instead")

    def test_a_refused_grab_does_not_either(self):
        asked = []

        def refused(hwnd, retry=8.0):
            asked.append(retry)
            raise OSError("BitBlt failed")
        self.app.state = "running"
        with mock.patch("ui.home.grab", refused):
            self.assertTrue(self.shows())
        self.assertEqual(asked, [0])

    def test_no_new_pictures_once_stopped(self):
        self.app.state = "idle"
        self.assertFalse(self.shows())


class BadFile(Window):
    first = '{"keys": {"attack": "x",}'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.at_start = cls.app.lbl_say.cget("text"), cls.file.read_text()

    def test_the_window_says_so_when_it_opens(self):
        self.assertIn("settings.json can't be read", self.at_start[0])
        self.assertEqual(self.at_start[1], self.first)

    def test_without_the_window_it_does_not_start(self):
        self.file.write_text(self.first)
        self.addCleanup(setattr, config, "UNREADABLE", "")
        with self.assertRaisesRegex(SystemExit, "can't be read"):
            app.run_headless(1)


if __name__ == "__main__":
    unittest.main()
