"""Portals: Up once on the spot, and only if that misses across it with Up held. A fake floor with a
portal on it (minimap px), seen and steered as late as the real game. Up held too long on the other
side goes straight back through."""
import types
import unittest

import fake
import controller
import explore
import get21
import nav
import sim
import travel

SEE, KEY = 0.11, 0.06           # s: how old the picture is, how long a key takes to work
WALK, WIDE = 7.8, 0.75          # px a second, px either side of a portal where Up takes it


class Floor:
    def __init__(self, at, portal=50.0, x0=20.0, x1=80.0, ropes=(), inner=False, land=140.0):
        self.x, self.y, self.portal, self.x0, self.x1, self.ropes = at, 60.0, portal, x0, x1, ropes
        self.inner, self.land = inner, land
        self.keys, self.todo, self.past, self.black, self.trips, self.wrong = set(), [], [], 0.0, 0, []
        self.size, self.since, self.away = 200, 0.0, False

    def step(self, dt):
        t = sim.CLOCK.t
        while self.todo and self.todo[0][0] <= t:
            _, key, down = self.todo.pop(0)
            (self.keys.add if down else self.keys.discard)(key)
        if t < self.black:
            self.past.append((t, None))
            return
        self.x += WALK * dt * (("right" in self.keys) - ("left" in self.keys))
        if not self.away and not self.x0 <= self.x <= self.x1:
            self.wrong.append("fell off the floor")
        if "up" in self.keys and t - self.since > 0.3:            # (just through: it waits a moment)
            if not self.away and any(abs(self.x - r) < 0.6 for r in self.ropes):
                self.wrong.append("grabbed a rope")
            if abs(self.x - (self.land if self.away else self.portal)) < WIDE:
                self.trips, self.away = self.trips + 1, not self.away
                self.x, self.y = (self.land, 20.0) if self.away else (self.portal, 60.0)
                self.since = t
                if not self.inner:
                    self.black, self.size = t + 0.8, 160 if self.away else 200
                    self.since = self.black
        self.past.append((t, (self.x, self.y, self.size)))

    def seen(self):
        while len(self.past) > 1 and self.past[1][0] <= sim.CLOCK.t - SEE:
            self.past.pop(0)
        return self.past[0][1] if self.past else (self.x, self.y, self.size)


class Keys(controller.Controller):
    """The real one, its keys going to the fake floor."""
    random_hops = False

    def __init__(self, f):
        self.f, self.held, self.keys, self.interrupted = f, set(), {"jump": "alt", "pickup": "z"}, False
        self.ups = 0                                          # times Up was sent
        self.vision = types.SimpleNamespace(minimap=(0, 0, f.size, 100), exact=lambda: True, player=self.look)

    def look(self, _frame=None):
        sim.CLOCK.sleep(0.008)
        s = self.f.seen()
        self.vision.minimap = (0, 0, s[2], 100) if s else None
        return s and s[:2]

    def check_stop(self):
        pass

    def down(self, key):
        self.held.add(key)
        self.ups += key == "up"
        self.f.todo.append((sim.CLOCK.t + KEY, key, True))

    def up(self, key):
        self.held.discard(key)
        self.f.todo.append((sim.CLOCK.t + KEY, key, False))


class Portals(fake.GameTest):
    def floor(self, at, **k):
        f = Floor(at, **k)
        sim.CLOCK.world = f
        for m in (controller, explore, nav, travel):
            self.patch(m, "time", sim.CLOCK)
        self.patch(travel, "_portal_offsets", dict)
        self.patch(travel, "_save_portal_offset", lambda *a: None)
        c = Keys(f)
        n = types.SimpleNamespace(pos=c.position, wz=None,
                                  layout=types.SimpleNamespace(climbables=[{"x": r, "top": 10.0, "bottom": 59.0} for r in f.ropes]))
        n.up_room = lambda *a: nav.Navigator.up_room(n, *a)
        return f, c, n

    def through(self, f, c, n, x=50.0):
        t = sim.CLOCK.t
        self.assertTrue(travel.enter_portal(c, n, x, print, floor=(f.x0, f.x1)))
        took = sim.CLOCK.t - t
        sim.CLOCK.sleep(1.5)
        self.assertEqual((f.trips, f.wrong, c.held), (1, [], set()))
        return took

    def test_one_press_and_no_holding(self):
        for at in (40.0, 47.6, 49.9, 50.0, 52.4):
            with self.subTest(at=at):
                f, c, n = self.floor(at)
                self.through(f, c, n)
                self.assertEqual(c.ups, 1)

    def test_up_is_held_only_after_that_press_missed(self):
        for at in (47.6, 49.9, 50.0, 52.4):
            for off in (-1.5, 2.0, -3.0):                     # the portal isn't where the map data says
                with self.subTest(at=at, off=off):
                    self.lines.clear()
                    f, c, n = self.floor(at, portal=50.0 + off)
                    self.assertLess(self.through(f, c, n), 10)
                    self.assertGreater(c.ups, 1)
                    self.assertEqual(len(self.said("walking across it with Up held")), 1)
                    self.assertFalse(self.said("nudging"))    # (didn't have to try spot by spot)

    def test_no_walking_about_near_a_ledge_or_a_rope(self):
        for k in (dict(x1=50.9), dict(x0=49.2), dict(ropes=(51.6,)), dict(ropes=(48.5,)), dict(ropes=(53.0,))):
            with self.subTest(**k):
                self.through(*self.floor(49.9, **k))
        # ... nor when the portal isn't there and it goes back and forth for long
        for k in (dict(x1=52.5), dict(x0=47.5), dict(ropes=(52.8,)), dict(ropes=(47.2,)), dict(x0=47.0, ropes=(53.0,))):
            with self.subTest(gone=True, **k):
                f, c, n = self.floor(50.0, portal=500.0, **k)
                self.assertFalse(travel.walk_out(c, n, 50.0, (f.x0, f.x1)))
                self.assertEqual(f.wrong, [])

    def test_no_portal_there(self):
        f, c, n = self.floor(48.0, portal=70.0)
        self.assertFalse(travel.walk_out(c, n, 50.0, (f.x0, f.x1)))
        self.assertEqual((f.wrong, c.held), ([], set()))

    def test_a_portal_to_elsewhere_on_the_map(self):
        """(It can set us down right on the next portal: with Up held it went on through that one.)"""
        for at in (47.6, 50.0, 52.4):
            with self.subTest(at=at):
                f, c, n = self.floor(at, inner=True)
                ex = types.SimpleNamespace(c=c, n=n, log=print, _jiggle_portal=None)
                self.assertTrue(explore.Explorer.use_inner_portal(ex, 50.0, None))
                sim.CLOCK.sleep(1.0)
                self.assertEqual((f.trips, c.ups, c.held), (1, 1, set()))

    def test_the_map_changes_on_the_way(self):
        """A portal inside the map led on to another map: it walked on by the old map for minutes."""
        f, c, _ = self.floor(50.0)
        maps = {200: 1, 160: 2}
        at = types.SimpleNamespace(id=7, x0=20.0, x1=80.0, level_at=lambda x: 60.0)
        there = types.SimpleNamespace(id=8, x0=20.0, x1=80.0, level_at=lambda x: 20.0)

        def look(_frame=None):
            c.vision.minimap = (0, 0, f.size, 100)
            return f.x, f.y
        c.vision.player = look

        def nav_(_c):
            look()
            return types.SimpleNamespace(wz={"id": maps[f.size]}, wz_tf=types.SimpleNamespace(x=float, y=float), pos=look,
                                         off_rope_top=lambda: None, get_off_climbable=lambda: None)

        def go(cur, target):
            f.size = 160                                      # (through, and out of the map)
            sim.CLOCK.sleep(1.0)
            return True
        ex = types.SimpleNamespace(graph=types.SimpleNamespace(platforms=[at, there]), observe=lambda: None, draw=lambda: None,
                                   here=lambda: (look(), at), go=go, failed={}, rebuild=lambda: None, settle=lambda **k: None,
                                   world=types.SimpleNamespace())
        for thing, name, new in ((nav, "Navigator", nav_), (explore, "Explorer", lambda *a, **k: ex),
                                 (travel, "resolve", lambda d: d), (travel, "describe", lambda s: ["1 to 2"]),
                                 (travel, "plan", lambda a, b: [(a, {"x": 50.0, "y": 21.0, "name": "out", "type": 2}, b)]),
                                 (travel, "rope_through", lambda *a: None), (travel.wzmaps, "surface_below", lambda *a: 21.0),
                                 (travel.wzmaps, "index", lambda: {"000000001": {"name": "one"}, "000000002": {"name": "two"}}),
                                 (travel.wzmaps, "EXPECT", None)):
            self.patch(thing, name, new)
        c.attack = lambda **k: None
        t = sim.CLOCK.t
        self.assertTrue(travel.travel("000000002", c=c, log=print, fight=False))
        self.assertLess(sim.CLOCK.t - t, 12)
        self.assertTrue(self.said("the map changed on the way"))

    def test_a_door_into_a_room(self):
        for off, x1 in ((0.0, 80.0), (1.5, 80.0), (0.0, 50.8)):         # (the last: no room to walk about)
            with self.subTest(off=off, x1=x1):
                f, c, n = self.floor(47.0, portal=50.0 + off, x1=x1)
                n.wz_tf = types.SimpleNamespace(x=lambda x: x / 16)
                e = types.SimpleNamespace(here=lambda: (c.position(), types.SimpleNamespace(x0=f.x0, x1=f.x1)))
                run = types.SimpleNamespace(c=c, nav=lambda: (n, e), goto=lambda n, e, x, y, **k: c.move_to(x / 16, tol=1.0) or True)
                self.assertTrue(get21.through_door(run, (800, 0), 0.0, "the door"))
                sim.CLOCK.sleep(1.0)
                self.assertEqual((c.ups, f.trips), (1, 0 if off else 1))
                if off:                                       # (missed: now with Up held)
                    self.assertTrue(get21.through_door(run, (800, 0), 0.5, "the door", hold=True))
                    sim.CLOCK.sleep(1.0)
                self.assertEqual((f.trips, f.wrong, c.held), (1, [], set()))


class Names(fake.GameTest):
    """Which map it is, from the name read off the minimap and the minimap's size (sizes as seen in the game)."""
    SEEN = (("The Tree That Grew I", (163, 119)), ("The Tree That Grew II", (166, 112)), ("Perion", (204, 112)),
            ("3-Way Road-Split", (210, 112)), ("The Forest of Wisdom", (172, 112)), ("Snail Hunting Ground III", (200, 101)),
            ("Kerning City Middle Forest II", (204, 124)), ("Southperry", (210, 138)), ("Henesys", (210, 74)))

    def test_every_size_fits_its_own_map(self):
        for name, size in self.SEEN:
            with self.subTest(name=name):
                fake.need_map("010002061")
                self.assertEqual(travel.wzmaps.index()[travel.wzmaps.find(name, "", size)]["name"], name)

    def test_a_numeral_misread(self):
        fake.need_map("010002061")
        find = travel.wzmaps.find
        for expect in ("010002061", "010002060", None):       # (where the portal we took leads)
            self.patch(travel.wzmaps, "EXPECT", expect)
            for read in ("The Tree That Grew I", "The Tree That Grew !", "The Tree That Grew"):
                with self.subTest(expect=expect, read=read):  # (I and III aren't tall enough to scroll)
                    self.assertEqual(find(read, "Victoria Road", (166, 112)), "010002061")
            self.assertEqual(find("The Tree That Grew II", "Victoria Road", (166, 112)), "010002061")
            self.assertEqual(find("The Tree That Grew II", "Victoria Road", (163, 119)), "010002060")


class Trip(fake.GameTest):
    """travel() over three maps, 3 -> 1 -> 2, each with a minimap of its own width. The portals work at
    once: what counts here is what a trip makes of the minimap. Get to 21 gives it one hop to spare."""
    WIDTH = {1: 200, 2: 160, 3: 180}
    PORTALS = {(1, 2): [1, 2], (3, 2): [3, 1, 2]}

    def trip(self, hidden=lambda t: False, astray=False, max_hops=2, far=6, misread=False, looks=None):
        """hidden(s since the start): is something in front of the minimap? astray: a portal inside map 1
        leads to map 3 the first time. far: moves it takes to the portal's floor. misread: the first look
        at map 2 takes it for map 1 (nothing fits then). looks: what later looks at the name say (else the
        map it's on)."""
        w = types.SimpleNamespace(at=1, steps=0, astray=astray, misread=misread, lost=False)
        start = sim.CLOCK.t
        wid = lambda i: f"{i:09d}"

        def look(_frame=None):
            sim.CLOCK.sleep(0.01)
            c.vision.minimap = None if hidden(sim.CLOCK.t - start) else (0, 0, self.WIDTH[w.at], 100)
            return c.vision.minimap and (30.0 + 1.5 * w.steps, 60.0)
        c = types.SimpleNamespace(vision=types.SimpleNamespace(minimap=None, player=look), move_to=lambda x, **k: None,
                                  attack=lambda **k: None, check_stop=lambda: None, release_all=lambda: None,
                                  tap=lambda *a, **k: None, jump=lambda: None)

        def navigator(_c):
            look()
            if c.vision.minimap is None:
                raise nav.NoMinimap("can't see the minimap")
            w.lost = w.misread and w.at == 2
            w.misread = w.misread and not w.lost
            return types.SimpleNamespace(wz={"id": 1 if w.lost else w.at}, wz_tf=types.SimpleNamespace(x=float, y=float), pos=look,
                                         off_rope_top=lambda: None, get_off_climbable=lambda: None)

        def go(cur, target):
            sim.CLOCK.sleep(0.4)
            w.steps += 1
            if w.astray and w.steps == 3:
                w.at, w.steps, w.astray = 3, 0, False
            return True

        def enter(_c, _n, *a, **k):
            w.at, w.steps = {1: 2, 3: 1}[w.at], 0
            sim.CLOCK.sleep(1.0)
            return True
        at, there = (types.SimpleNamespace(id=i, x0=20.0, x1=500.0, level_at=lambda x, y=y: y) for i, y in ((7, 60.0), (8, 20.0)))
        ex = types.SimpleNamespace(graph=types.SimpleNamespace(platforms=[at, there]), observe=lambda: None, draw=lambda: None,
                                   here=lambda: ((39.0, 60.0), there if w.steps >= far and not w.lost else at), go=go, failed={},
                                   settle=lambda **k: None)
        plan = lambda a, b: [(wid(m), {"x": 39.0, "y": 21.0, "name": "out", "type": 2}, wid(n))
                             for m, n in zip(self.PORTALS[int(a), int(b)], self.PORTALS[int(a), int(b)][1:])]
        for m in (nav, travel):
            self.patch(m, "time", sim.CLOCK)
        for thing, name, new in ((nav, "Navigator", navigator), (explore, "Explorer", lambda *a, **k: ex),
                                 (travel, "enter_portal", enter), (travel, "resolve", lambda d: d),
                                 (travel, "_reads_as", lambda _c: wid(looks.pop(0) if looks else w.at)),
                                 (travel, "describe", lambda s: ["the route"]), (travel, "plan", plan),
                                 (travel, "rope_through", lambda *a: None), (travel.wzmaps, "surface_below", lambda *a: 21.0),
                                 (travel.wzmaps, "index", lambda: {wid(i): {"name": f"map {i}"} for i in self.WIDTH}),
                                 (travel.wzmaps, "EXPECT", None)):
            self.patch(thing, name, new)
        ok = travel.travel(wid(2), c=c, log=print, fight=False, max_hops=max_hops)
        return ok, w.at, sim.CLOCK.t - start

    def test_there_and_no_hop_to_spare(self):
        self.assertEqual(self.trip(max_hops=1)[:2], (True, 2))

    def test_the_minimap_hidden_for_a_moment(self):
        """(A tooltip or the pointer over it. It took the trip's spare hop: "too many hops" at the end.)"""
        self.assertEqual(self.trip(hidden=lambda t: 1.0 <= t < 1.8)[:2], (True, 2))
        self.assertTrue(self.said("still on map 1"))

    def test_led_astray_by_a_portal_inside_the_map(self):
        self.assertEqual(self.trip(astray=True)[:2], (True, 2))
        self.assertTrue(self.said("the map changed on the way"))

    def test_the_name_misread_on_arrival(self):
        """(The Tree That Grew II read as "I": it walked by map I's floors on II for 2 min.)"""
        ok, at, took = self.trip(misread=True)
        self.assertEqual((ok, at), (True, 2))
        self.assertTrue(self.said("this is map 2, not map 1"))
        self.assertLess(took, 40)

    def test_one_odd_look_at_the_name_changes_nothing(self):
        self.assertEqual(self.trip(far=120, looks=[3, 1, 1, 3, 3, 1])[:2], (True, 2))
        self.assertFalse(self.said("misread"))

    def test_it_gives_up_when_the_minimap_keeps_going_away(self):
        ok, at, took = self.trip(hidden=lambda t: t % 3 > 1.5, far=9999)
        self.assertEqual((ok, at), (False, 1))
        self.assertTrue(self.said("too many hops"))
        self.assertLess(took, 200)

    def test_the_minimap_is_not_there_yet(self):
        self.assertEqual(self.trip(hidden=lambda t: t < 6)[:2], (True, 2))

    def test_no_minimap_at_all(self):
        ok, _, took = self.trip(hidden=lambda t: True)
        self.assertFalse(ok)
        self.assertTrue(self.said("can't see the minimap - stopping"))
        self.assertLess(took, 20)

    def test_a_navigator_without_a_minimap_says_so(self):
        """(It was a TypeError, which nothing catches.)"""
        v = types.SimpleNamespace(minimap=None, view=None, frame=lambda: None, player=lambda f=None: None)
        with self.assertRaises(nav.NoMinimap):
            nav.Navigator(types.SimpleNamespace(vision=v))


if __name__ == "__main__":
    unittest.main()
