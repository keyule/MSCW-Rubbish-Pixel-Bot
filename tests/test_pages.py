"""The window's other pages: stat goals, the training plan, the header, profiles."""
import threading
import time
import types
import unittest
from unittest import mock

from window import Path, Window, app, character


class Pages(Window):
    # ---- stat goals
    def test_stat_goals(self):
        mode, n = self.app.stat_vars["DEX"]
        mode.set("Up to")
        n.set("40")
        self.app.v_rest.set("STR")
        self.app.v_stat_on.set(True)
        self.assertTrue(self.app.save_settings(), self.says())
        p = self.saved()["stat_points"]
        self.assertEqual((p["on"], p["rest"], p["goals"]["DEX"]), (True, "STR", {"mode": "to", "n": 40}))
        n.set("many")
        self.assertFalse(self.app.save_settings())
        self.assertIn("DEX", self.says())

    def test_the_next_level_up_is_shown_ahead(self):
        character.remember("A", stats={"STR": 50, "DEX": 38, "INT": 4, "LUK": 4}, level=12)
        self.app.who = {"name": "A", "level": 12}
        mode, n = self.app.stat_vars["DEX"]
        mode.set("Up to")
        n.set("40")
        self.app.goals_shown()
        self.assertIn("+2 DEX, +3 STR", self.app.lbl_next.cget("text"))
        self.assertEqual(self.app.lbl_now["STR"].cget("text"), "50")

    # ---- attack range
    def shows(self, w):
        return bool(w.winfo_manager())

    def test_attack_range_from_the_weapon_or_your_own(self):
        a = self.app
        for weapon in ("axe", "spear"):
            a.v_weapon.set(weapon)
            a.range_changed()
            self.assertEqual(float(a.v_range.get()), a.weapon_range()[0])
        self.assertTrue(a.v_range_auto.get())
        self.assertFalse(self.shows(a.lbl_range))
        a.v_range.set("50")                                      # typed: the weapon doesn't count any more
        self.assertFalse(a.v_range_auto.get())
        self.assertTrue(self.shows(a.lbl_range))
        self.assertTrue(a.save_settings(), self.says())
        self.assertEqual((self.saved()["attack_range"], self.saved()["weapon"]), (50, "spear"))
        a.v_range_auto.set(True)
        a.range_switched()
        self.assertTrue(a.save_settings(), self.says())
        self.assertEqual((self.saved()["attack_range"], float(a.v_range.get())), ("auto", a.weapon_range()[0]))
        a.v_range_auto.set(False)                                # off again: your number is back
        a.range_switched()
        self.assertEqual(a.v_range.get(), "50")

    def test_a_mage_only_uses_its_skill(self):
        for cls, skill, ticked, only in (("mage", "c", False, True), ("mage", "", False, False),
                                         ("swordsman", "c", False, False), ("swordsman", "c", True, True)):
            s = {"profile": cls, "profiles": {cls: {"skill": skill, "skill_only": ticked}}}
            self.assertIs(app.only_skill(s), only, s)

    def test_a_mage_has_a_range_and_no_weapon_and_each_class_keeps_its_own(self):
        a = self.app
        a.v_range.set("50")
        for cls, weapon, first in (("mage", False, "300"), ("swordsman", True, "50"), ("mage", False, "240")):
            a.v_profile.set(cls)
            a.switch_class()
            self.assertEqual((self.shows(a.row_weapon), self.shows(a.sw_range), a.v_range.get()), (weapon, weapon, first))
            self.assertEqual(self.shows(a.sw_skill_only), weapon)       # (a mage always uses only its skill)
            if first == "300":
                a.v_range.set("240")
            self.assertTrue(a.save_settings(), self.says())
            self.assertEqual((self.saved()["profile"], self.saved()["attack_range"]), (cls, float(a.v_range.get())))
        a.v_profile.set("swordsman")
        a.switch_class()

    # ---- the training plan
    def test_minutes_for_every_map_of_the_plan(self):
        self.app.plan_set(["100000000", "101000000"])
        self.app.plan_vars["100000000"].set("25")
        self.app.v_vary.set("1")
        self.app.plan_save()
        s = self.saved()
        self.assertEqual((s["hunt_plan"], s["hunt_minutes"], s["hunt_vary_min"]),
                         (["100000000", "101000000"], {"100000000": 25, "101000000": 10}, 1))
        self.app.plan_move(0, 1)
        self.assertEqual(self.saved()["hunt_plan"], ["101000000", "100000000"])
        self.assertEqual(self.app.plan_vars["100000000"].get(), "25")
        self.app.plan_remove(0)
        self.assertEqual(self.saved()["hunt_plan"], ["100000000"])

    # ---- the header
    def test_the_header_says_who_and_where(self):
        self.app.who = {"seen": True, "name": "A", "level": 12, "job": "Fighter", "map": "Henesys", "hp": .5}
        self.app.refresh_header()
        self.assertEqual([w.cget("text") for w in (self.app.lbl_name, self.app.lbl_level, self.app.lbl_map)],
                         ["A", "Lv 12  Fighter", "Henesys"])
        self.assertEqual(self.app.btn_start.cget("text"), "Start")

    def test_one_button_stops_whatever_runs(self):
        self.app.travel_stop = threading.Event()
        self.app.travel_thread = threading.Thread(target=self.app.travel_stop.wait, args=(10,), daemon=True)
        self.app.travel_thread.start()
        self.app.refresh_header()
        self.assertEqual(self.app.btn_start.cget("text"), "Stop")
        self.assertFalse(self.app.free_to_drive())
        self.app.start_or_stop()
        self.app.travel_thread.join(5)
        self.assertIsNone(self.app.driving())

    def test_every_start_button_turns_into_stop(self):
        """(Get to 21 ran without the window knowing: no Stop, and a second press started it twice.)"""
        import capture
        import controller
        a, runs = self.app, []

        def play(*_a, stop_event=None, **_k):                  # (whatever would press keys waits for Stop)
            runs.append(stop_event)
            stop_event.wait(10)
            raise controller.Stopped("stopped by the user")
        for thing, name, new in ((controller, "Controller", play), (a.g21, "run", play), (a.pipe, "new_file", lambda: Path("test.log")),
                                 (capture, "focus", lambda *_: None), (capture, "Vision", lambda *_: types.SimpleNamespace(hwnd=0))):
            self.addCleanup(setattr, thing, name, getattr(thing, name))
            setattr(thing, name, new)
        for name, press, button in (("get21", a.toggle_get21, a.btn_g21), ("travel", lambda: a.toggle_travel("010004000"), a.btn_go),
                                    ("learn", a.toggle_learn, a.btn_learn), ("points", a.points_now, a.btn_points)):
            for again in (press, a.start_or_stop):             # its own button, and the big one (= the hotkey)
                with self.subTest(name=name, stopped_with=again.__name__):
                    runs.clear()
                    press()
                    end = time.time() + 20
                    while not runs and time.time() < end:
                        time.sleep(0.01)
                    a.refresh_header()
                    self.assertEqual(a.driving(), name)
                    self.assertIn("Stop", button.cget("text"))
                    self.assertEqual(a.btn_start.cget("text"), "Stop")
                    again()
                    getattr(a, f"{name}_thread").join(5)
                    a.refresh_header()
                    self.assertIsNone(a.driving())
                    self.assertEqual((len(runs), a.btn_start.cget("text")), (1, "Start"))
                    self.assertNotIn("Stop", button.cget("text"))

    def test_the_click_keys_open_and_close(self):
        with mock.patch.object(app, "Keypad", side_effect=lambda root, s, busy, on_close: types.SimpleNamespace(close=on_close)):
            self.app.btn_keys.invoke()
            self.assertIsNotNone(self.app.keypad)
            self.assertNotEqual(self.app.btn_keys.cget("fg_color"), "transparent")
            self.app.btn_keys.invoke()
        self.assertEqual((self.app.keypad, self.app.btn_keys.cget("fg_color")), (None, "transparent"))

    def test_the_exp_line(self):
        for i in range(5):
            self.app.meter.add("A", 0.10 + 0.01 * i, 1000 + 30 * i)
        self.app.who = {"seen": True, "name": "A", "exp": 0.14}
        self.app.refresh_header()
        self.assertEqual(self.app.lbl_exp.cget("text"), "120.0% EXP / hour   ·   Next level in 42m   ·   +4.0% so far")
        self.app.who = {}
        self.app.refresh_header()
        self.assertEqual(self.app.lbl_exp.cget("text"), "")

    def test_clicks_leave_only_the_game_in_front(self):
        for front, on in ((5, True), (6, False), (None, None)):
            with mock.patch.object(app.widgets, "in_front", return_value=front), mock.patch.object(app, "find_window", return_value=5), \
                    mock.patch.object(app.widgets, "leave_front") as leave:
                self.app.mind_front()
                self.assertEqual([c.args[1] for c in leave.call_args_list], [] if on is None else [on])

    def test_picking_the_first_job(self):
        a, g = self.app, self.app.g21
        self.addCleanup(lambda: g.use_job(g.load_job()))
        file = self.file.parent / "job.txt"
        self.addCleanup(setattr, g, "JOB_FILE", g.JOB_FILE)
        g.JOB_FILE = file
        a.refresh_get21()
        self.assertIn("pick it above", a.g21_list.get(13))
        for shown, job, town in (("Mage", "mage", "Ellinia"), ("Warrior", "warrior", "Perion")):
            a.pick_g21_job(shown)
            self.assertEqual((file.read_text(), g.load_job()), (job, job))
            self.assertIn(f"taxi to {town}", a.g21_list.get(12))
            self.assertIn(f"{town}: ", a.g21_list.get(13))
            self.assertEqual("class mage" in a.lbl_g21_prof.cget("text"), job == "mage")
        self.assertEqual(set(g.JOBS), {"warrior", "mage"})
        file.write_text("thief")                               # (a slip by hand)
        self.assertIsNone(g.load_job())

    def test_a_failed_start_says_why_on_every_page(self):
        def no_game(*a, **k):
            raise RuntimeError("MapleStory window not found")
        old = app.session.hunt_with_travel
        self.addCleanup(setattr, app.session, "hunt_with_travel", old)
        app.session.hunt_with_travel = no_game
        self.app.pipe.new_file = lambda: Path("test.log")
        self.app.start()
        self.app.worker.join(20)
        self.app.poll_todo()
        self.assertIn("isn't open", self.says())
        self.assertIsNone(self.app.driving())


class Profiles(Window):                                        # (switching builds the pages again)
    def test_profiles_keep_their_own_settings(self):
        self.app._ask_name = lambda *a: "Second"
        self.app.new_profile()
        self.app.v_minutes.set("45")
        self.app.pick_profile("Swordsman")
        self.assertEqual(self.app.v_minutes.get(), "0")
        self.app.pick_profile("Second")
        self.assertEqual(self.app.v_minutes.get(), "45")
        self.assertEqual(self.saved()["_active"], "Second")


if __name__ == "__main__":
    unittest.main()
