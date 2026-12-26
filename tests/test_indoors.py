"""Rooms without a minimap (the Warriors' Sanctuary, the store in Lith Harbor): walking to a spot by the character's place on
screen, and out through the door. The room is a fake one with the game's floors and jumps, and as
late as the real thing: seen walking on ~21 px after the bot lets go of the key."""
import json
import types
import unittest

import numpy as np

import fake
import controller
import game_physics
import get21
import sim

KEY = 0.06                      # s until a key works
SIDE, TOP = 691, 416            # world px -> screen px
DOOR = 12                       # px from its middle Up still takes the door (at 24 it didn't)


class Room:
    SEE = 0.11                  # s: how old the picture is
    WALL = 395
    MAP, OUT, TO = get21.SANCTUARY, "out02", get21.PERION      # the room, its door, and where that leads

    def __init__(self, x):
        fake.need_map(self.MAP)
        d = json.loads((fake.ROOT / "layouts" / "wz" / f"{self.MAP}.json").read_text())
        f = json.loads(d["footholds"]) if isinstance(d["footholds"], str) else d["footholds"]
        self.floors = [(a[3], a[4], a[5], a[6]) for a in f if a[3] < a[5]]
        self.door = next(p for p in d["portals"] if p["name"] == self.OUT)
        self.x, self.vy, self.map, self.keys, self.todo, self.past = x - SIDE, 0.0, self.MAP, set(), [], []
        self.y = max(y for y in self.under(self.x))
        self.ground, self.since = True, 0.0

    def under(self, x):
        return [y0 + (y1 - y0) * (x - x0) / (x1 - x0) for x0, y0, x1, y1 in self.floors if x0 <= x <= x1]

    def press(self, key, down):
        self.todo.append((sim.CLOCK.t + KEY, key, down))

    def step(self, dt):
        while self.todo and self.todo[0][0] <= sim.CLOCK.t:
            _, key, down = self.todo.pop(0)
            (self.keys.add if down else self.keys.discard)(key)
            if down and key == "alt" and self.ground:
                self.vy, self.ground = -game_physics.constants()["jumpSpeed"], False
        if ("up" in self.keys and self.ground and abs(self.x - self.door["x"]) <= DOOR
                and abs(self.y - self.door["y"]) < 10 and self.map != self.TO):
            self.map, self.since = self.TO, sim.CLOCK.t
        k = game_physics.constants()
        self.x = min(self.WALL, max(-self.WALL, self.x + k["walkSpeed"] * dt * (("right" in self.keys) - ("left" in self.keys))))
        if self.ground:
            near = [y for y in self.under(self.x) if abs(y - self.y) < 4]
            self.ground = bool(near)
            self.y = min(near, key=lambda y: abs(y - self.y)) if near else self.y
        if not self.ground:
            was, self.vy = self.y, min(k["fallSpeed"], self.vy + k["gravityAcc"] * dt)
            self.y += self.vy * dt
            land = [y for y in self.under(self.x) if was <= y <= self.y] if self.vy > 0 else []
            if land:
                self.y, self.vy, self.ground = min(land), 0.0, True
        self.past.append((sim.CLOCK.t, self.x, self.y))

    def seen(self, _frame=None):
        while len(self.past) > 1 and self.past[1][0] <= sim.CLOCK.t - self.SEE:
            self.past.pop(0)
        _, x, y = self.past[0] if self.past else (0, self.x, self.y)
        return round(x + SIDE), round(y + TOP)

    def frame(self):
        """Black while the next map loads."""
        sim.CLOCK.sleep(0.015)
        return np.full((807, 1382, 3), 0 if self.map == self.TO and sim.CLOCK.t - self.since > self.SEE else 90, np.uint8)


class Store(Room):
    MAP, OUT, TO = get21.LITH_STORE, "out01", get21.LITH_HARBOR


class Library(Room):
    MAP, OUT, TO = get21.LIBRARY, "jobout00", get21.ELLINIA
    WALL = 339

    def seen(self, _frame=None):
        """The chat box and the quick slots cover the name tag, but for a gap."""
        x, y = super().seen()
        return (x, y) if 885 <= x <= 915 else None


class Keys(controller.Controller):
    """The real one, its keys going to the fake room."""

    def __init__(self, room):
        self.room, self.held, self.keys = room, set(), {"jump": "alt"}
        self.vision = types.SimpleNamespace(frame=room.frame, minimap=None)

    def check_stop(self):
        pass

    def down(self, key):
        if key not in self.held or key != "alt":
            self.room.press(key, True)
        self.held.add(key)

    def up(self, key):
        self.held.discard(key)
        self.room.press(key, False)


class Indoors(fake.GameTest):
    def room(self, x, kind=Room):
        r = kind(x)
        sim.CLOCK.world = r
        for m in (get21, controller):
            self.patch(m, "time", sim.CLOCK)
        self.patch(get21, "_map_now", lambda: (r.map, None))

        r.run = types.SimpleNamespace(c=Keys(r), log=print, player=r.seen, stopped=lambda: False)
        return r

    def test_it_stops_where_it_wants_to(self):
        for start, goal in ((600, 455), (300, 800), (449, 938), (930, 938), (950, 938), (1040, 455)):
            with self.subTest(start=start, goal=goal):
                r = self.room(start)
                get21._walk_screen_x(r.run, goal)
                sim.CLOCK.sleep(0.5)
                self.assertLessEqual(abs(r.x + SIDE - goal), 9)

    def test_it_learns_how_late_the_picture_is(self):
        for see in (0.03, 0.2, 0.28):                                      # (a busy PC)
            with self.subTest(see=see):
                self.patch(Room, "SEE", see)
                r = self.room(449)
                for goal in (938, 455, 938, 455):
                    get21._walk_screen_x(r.run, goal)
                sim.CLOCK.sleep(0.5)
                self.assertLessEqual(abs(r.x + SIDE - goal), 9)
                self.assertTrue(get21.leave_sanctuary(r.run))

    def test_up_is_held_only_after_one_press_missed(self):
        for off in (0, 22):                                                # (the door isn't quite where we think)
            with self.subTest(off=off):
                r, ups = self.room(700), []
                self.patch(get21, "SANCT_DOOR_X", 938 + off)
                down = r.run.c.down
                r.run.c.down = lambda key: (key == "up" and ups.append(sim.CLOCK.t), down(key))
                self.assertTrue(get21.leave_sanctuary(r.run))
                self.assertEqual(len(ups) > 1, off > 0)
                self.assertEqual(r.run.c.held, set())

    def test_out_of_the_sanctuary(self):
        # from Dances with Balrog; from the far side; and from where it got stuck, on the door's platform
        for start, y in ((449, None), (700, None), (1050, None), (914, 122), (930, 144)):
            with self.subTest(start=start, y=y):
                r = self.room(start)
                r.y = y or r.y
                t = sim.CLOCK.t
                self.assertTrue(get21.leave_sanctuary(r.run), (r.x + SIDE, r.y + TOP))
                self.assertLess(sim.CLOCK.t - t, 12)


    def test_out_of_the_store_from_anywhere(self):
        """(After a restart in there it took wherever it stood for Mina's place, and walked past the door.)"""
        for start in (300, 475, 700, 975, 991, 1010, 1085):
            with self.subTest(start=start):
                r = self.room(start, Store)
                t = sim.CLOCK.t
                self.assertTrue(get21.lith_leave_store(r.run), r.x + SIDE)
                self.assertLess(sim.CLOCK.t - t, 12)

    def test_out_of_the_library_from_anywhere(self):
        """12-26: it stood on the way out and gave up, not seeing itself."""
        for start in (944, 370, 684, 900, 960, 1020):
            with self.subTest(start=start):
                r, ups = self.room(start, Library), []
                down = r.run.c.down
                r.run.c.down = lambda key: (key == "up" and ups.append(r.x + SIDE), down(key))
                self.assertTrue(get21.leave_library(r.run), r.x + SIDE)
                self.assertEqual(len(ups), 1 if start == 944 else 2)
                self.assertEqual(r.run.c.held, set())

    def test_the_wizard(self):
        """He's clicked from the door; if that does nothing the chat key, then the chat key right under him."""
        for answers, how in (("click", ["click"]), ("n", ["click", "n"]), ("under him", ["click", "n", "n"]),
                             (None, ["click", "n", "n", "click"])):
            with self.subTest(answers=answers):
                r, did = self.room(944, Library), []
                pages, job = [], ["beginner"]

                def asked(what):
                    did.append(what)
                    if what == answers or (answers == "under him" and what == "n" and abs(r.x + 7) < 25):
                        pages[:] = ["next", "yes", "next"]

                def tap(key, **k):
                    if key == "n":
                        asked("n")
                    elif key in ("y", "enter") and pages:
                        if (pages.pop(0) == "yes") != (key == "y"):
                            self.fail(f"{key} on the wrong page")
                        job[0] = "magician" if key == "y" else job[0]
                for name, value in (("_click", lambda c, x, y, clicks=1: clicks == 2 and asked("click")),
                                    ("park_mouse", lambda c: None), ("_job", lambda c: job[0]),
                                    ("ui_find", lambda f, name: {"npc_endchat": bool(pages), "npc_yes": pages[:1] == ["yes"]}.get(name))):
                    self.patch(get21, name, value)
                r.run.shot, r.run.c.tap = lambda name: None, tap
                j = get21.JOBS["mage"]
                self.assertEqual(get21.ask_for_job(r.run, j["who"], j["at"], j["click"]), answers is not None)
                self.assertEqual(did, how)

    def test_to_mina_from_anywhere(self):
        self.patch(get21, "npc", lambda mid, name: {"x": -258, "y": 182})             # (the game's data)
        self.patch(get21, "park_mouse", lambda c: None)
        self.patch(get21, "ui_find", lambda *a: None)                                 # (her shop never opens here)
        for start in (300, 475, 700, 991, 1085):
            with self.subTest(start=start):
                r, at = self.room(start, Store), []
                tap = r.run.c.tap
                r.run.c.tap = lambda key, **k: at.append(r.x) if key == "n" else tap(key, **k)
                self.assertFalse(get21.buy_lith_scroll(r.run))
                self.assertLess(abs(at[0] - (-258 + get21.MINA_STAND)), 10)


if __name__ == "__main__":
    unittest.main()
