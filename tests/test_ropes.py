"""Up ropes, from rope to rope and off them onto a ledge, in a small copy of the game's physics."""
import types
import unittest

from fake import GARDEN, HILL, SITE, GameTest, sim
import brain
import nav

STEP = 0.005


class Body:
    """The character: clock, keys (they take a moment, LAG), physics and what the bot reads of it (x fresh, heights
    only every 0.1 s, as live)."""
    WALK, AIR, CLIMB, NEAR, LAG = 160.0, 187.0, 106.0, 12.0, 0.06        # px/s; px a rope is caught from; s

    def __init__(self, graph, x, ground):
        self.g, self.S, self.t, self.keys = graph, graph.scale, 100.0, set()
        self.ground = self.floor = next(p for p in graph.platforms if p.id == ground)
        self.x, self.y, self.vx, self.vy, self.rope, self.left = x, self.floor.level_at(x), 0.0, 0.0, None, None
        self.through = None                           # (the floor we drop through)
        self.seen_y, self.seen_t, self.caught, self.falls, self.sent, self.held = self.y, self.t, [], 0, [], set()

    time = lambda self: self.t

    def sleep(self, s):
        for _ in range(max(1, round(s / STEP))):
            self.step()

    def step(self):
        self.t += STEP
        while self.sent and self.sent[0][0] <= self.t:
            self.act(*self.sent.pop(0)[1:])
        way = ("right" in self.keys) - ("left" in self.keys)
        if self.rope:
            self.y += (("down" in self.keys) - ("up" in self.keys)) * self.CLIMB * STEP / self.S
            if self.y <= self.rope["rope_top"]:
                self.y = self.rope["rope_top"]
                if self.rope["top_exit"]:
                    self.floor = self.g.at(self.x, self.rope["top"])
                    self.y, self.rope = self.floor.level_at(self.x), None
        elif self.floor and "down" in self.keys and self.top_here():       # (steps onto the rope that starts here)
            self.rope, self.floor = self.top_here(), None
            self.x, self.y, self.hung = self.rope["x"], self.rope["rope_top"] + 0.4, True
        elif self.floor:
            self.x += way * self.WALK * STEP / self.S
            self.y = self.floor.level_at(self.x)
            if not self.floor.x0 <= self.x <= self.floor.x1:
                self.floor, self.vx, self.vy = None, way * self.WALK, 0.0
        else:
            self.vx = way * max(abs(self.vx), 60.0) if way else self.vx * 0.9         # (let go: the drift dies)
            self.vy = min(self.vy + 1950 * STEP, 670)
            y = self.y + self.vy * STEP / self.S
            self.x += self.vx * STEP / self.S
            for r in self.g.wz_ropes if "up" in self.keys else ():
                if abs(r["x"] - self.x) * self.S <= self.NEAR and r["rope_top"] <= y <= r["rope_bottom"] + 0.3:     # (saved to 0.3 px)
                    self.rope, self.x, self.vx = r, r["x"], 0.0
                    self.caught.append(round(r["x"]))
            for p in self.g.platforms if self.vy > 0 and not self.rope else ():
                if p is not self.through and p.x0 <= self.x <= p.x1 and self.y <= p.level_at(self.x) + 1e-6 <= y + 1e-6:
                    self.floor, y, self.landed = p, p.level_at(self.x), self.x
                    self.falls += p is self.ground
            self.y = y
        if self.t - self.seen_t >= 0.1:
            self.seen_y, self.seen_t = round(self.y * 2) / 2, self.t

    def top_here(self):
        return next((r for r in self.g.wz_ropes if r["top_exit"] and abs(r["x"] - self.x) * self.S <= self.NEAR
                     and abs(r["top"] - self.y) <= 0.5), None)

    def act(self, down, key):
        if not down:
            return self.keys.discard(key)
        if key == "space" and key not in self.keys:
            way = ("right" in self.keys) - ("left" in self.keys)
            if self.rope and way:
                self.rope, self.vx, self.vy = None, way * self.AIR, -250.0
            elif self.floor and "down" in self.keys:                       # (a small hop, then through the floor)
                self.through, self.floor, self.vx, self.vy = self.floor, None, 0.0, -196.0
            elif self.floor and not self.rope:
                self.floor, self.vx, self.vy = None, way * self.WALK, -555.0
        self.keys.add(key)

    def down(self, key):
        if key not in self.held:
            self.sent.append((self.t + self.LAG, True, key))
        self.held.add(key)

    def up(self, key):
        self.sent.append((self.t + self.LAG, False, key))
        self.held.discard(key)

    def tap(self, key, hold=0.06, after=0.05):
        self.down(key); self.sleep(hold); self.up(key); self.sleep(after)

    def move_to(self, x, tol=1.0, **k):
        self.sleep(0.1)
        self.t += abs(x - self.x) * self.S / self.WALK
        self.x = x
        self.y = self.seen_y = self.floor.level_at(x)

    nudge_to = move_to


class Ropes(GameTest):
    def body(self, x, where=GARDEN, ground=10029):
        g = self.game(**where)
        g.graph.moves(g.floor(ground))
        b = Body(g.graph, x, ground)
        for key, value in (("time", b), ("print", lambda *a: None)):
            if hasattr(nav, key):
                self.patch(nav, key, value)
        n = nav.Navigator.__new__(nav.Navigator)
        n.c = types.SimpleNamespace(keys={"jump": "space"}, down=b.down, up=b.up, tap=b.tap, move_to=b.move_to, nudge_to=b.nudge_to,
                                    jump=lambda: b.tap("space"))
        ahead = lambda: (b.x + (("right" in b.keys) - ("left" in b.keys)) * b.LAG * b.WALK / b.S, b.seen_y)
        n.v = types.SimpleNamespace(player=lambda: (b.x, b.seen_y), exact=lambda: True, player_ahead=ahead, map_dx=0.0)
        for r in g.graph.wz_ropes:                    # (not what the bot has learned about them)
            for key in [k for k in r if k.startswith("jg_") or k == "x_caught"]:
                del r[key]
        n.layout = types.SimpleNamespace(climbables=g.graph.wz_ropes, save=lambda: None, map_dx=0.0, map_dx_n=9)
        n.portals, n.scale, n.wz = [], b.S, {}
        return g, b, n

    def go(self, x, to, **where):
        g, b, n = self.body(x, **where)
        chains, a = g.graph.chains, b.ground.id
        ok = n.rope_chain(chains[(a, to)], bounds=(b.floor.x0, b.floor.x1), log=self.lines.append, to=chains[(a, to, "to")])
        side = chains.get((a, to, "land"))
        if ok and side:
            n.jump_off_rope("right" if side > 0 else "left", land=g.floor(to))
        b.sleep(1.0)
        return b

    def test_from_the_ground_to_every_rest_ledge(self):
        for to, ropes in ((10072, [89]), (10077, [107]), (10082, [15]), (10087, [56, 64])):
            for x in (20.0, 60.0, 100.0):
                with self.subTest(to=to, x=x):
                    b = self.go(x, to)
                    self.assertEqual((b.floor and b.floor.id, b.caught), (to, ropes), self.lines[-4:])
                    self.assertEqual(b.keys, set())
                    self.assertLess(abs(b.x - b.landed), 2.3, "let go of the arrow on landing")

    def test_from_rope_to_rope_up_to_the_top_floor(self):
        b = self.go(45.0, 10068)
        self.assertEqual((b.floor.id, b.caught), (10068, [56, 64]))

    def test_up_to_the_gardens_door(self):
        for x in (80.0, 112.0):
            b = self.go(x, 10340, where=HILL, ground=10242)
            self.assertEqual((b.floor and b.floor.id, b.caught), (10340, [101]), self.lines[-4:])

    def test_gets_off_a_rope_that_ends_in_mid_air(self):
        """12-26: it hung at the end of the rope at 101 on A Hill West of Henesys, on no floor and "on no rope"."""
        g, b, n = self.body(90.0, HILL, 10242)
        rope = next(c for c in g.graph.wz_ropes if abs(c["x"] - 100.8) < 0.3 and c["rope_top"] < 30)
        for above in (0.0, -0.5, 0.8):                # (what it reads there is up to 0.8 px higher)
            b.floor, b.rope, b.x, b.y = None, rope, rope["x"], rope["rope_top"]
            b.sleep(0.2)
            real = n.v.player
            n.v.player = lambda: (b.x, b.seen_y - above * bool(b.rope))
            g.ex.n, g.ex.c, g.ex.settle = n, n.c, lambda **k: b.sleep(0.8)
            n.c.release_all, n.c.jump = lambda: [b.up(k) for k in list(b.held)], lambda: b.tap("space")
            self.assertTrue(g.ex.get_off())
            self.assertEqual(b.floor and b.floor.id, 10340, above)
            self.assertFalse(g.ex.get_off(), "it stands on a floor")
            n.v.player = real

    def test_a_drop_does_not_end_on_a_rope(self):
        """12-26: it let go of Down only after landing, on top of the rope at 134.5, and hung there for 113 s."""
        for i in range(12):                           # (readings come every 0.1 s: at any moment of that)
            _, b, n = self.body(133.7 + i % 3 * 0.8, SITE, 30054)
            b.sleep(i * 0.01)
            self.assertTrue(n.drop_down(), i)
            b.sleep(0.5)
            self.assertEqual((b.floor and b.floor.id, getattr(b, "hung", False)), (40042, False), i)

    def test_a_drop_that_did_end_on_one(self):
        """However it got there: right after a drop it climbs the last bit."""
        g, b, n = self.body(133.7, SITE, 30054)
        g.ex.n, g.ex.c, g.ex.log, g.ex.walk_tick = n, n.c, self.lines.append, None
        rope = next(r for r in b.g.wz_ropes if r["x"] == 134.5)
        n.v.player = lambda: (b.x, b.y)
        n.v.minimap, n.size_key, n._map_key = (0, 0, 1, 1), "m", lambda: "m"
        n.c.vision = n.v
        g.ex.settle, g.ex.here = lambda **k: b.sleep(0.3), lambda: ((b.x, b.y), g.graph.at(b.x, b.y))
        g.ex.rope_done, g.ex._hp, g.ex.world = lambda *a: False, lambda: 1.0, g.graph.world

        def drop_down():
            b.floor, b.rope, b.x, b.y = None, rope, rope["x"], g.floor(40042).level_at(rope["x"]) + 0.4     # (as measured)

        n.drop_down, g.ex.world.record = drop_down, lambda *a, **k: None
        self.real_execute(g.ex, g.floor(30054), g.floor(40042), "drop", 133.7)
        self.assertEqual((b.rope, b.floor.id), (None, 40042))
        self.assertTrue(self.said("caught the rope"))

    def real_execute(self, ex, *move):
        import explore
        return explore.Explorer.execute(ex, *move)

    def hunter(self, height, up_works=True):
        """The hunt with the character hanging at the top of the rope at 134.5, its height read `height` px too low."""
        g = self.game(**{**SITE, "floors": [40042], "minutes": 1, "style": "stay"})
        w, floor = g.w, g.floor(40042)
        rope = next(r for r in g.graph.ropes if r["x"] == 134.5)
        self.patch(brain.Brain, "rest", lambda *a, **k: None)
        h = brain.Brain(controller=g.c, detector=sim.Det(w), nav=g.nav, explorer=g.ex)
        real = nav.Navigator.__new__(nav.Navigator)
        real.layout, real.c, real.v, real.portals = g.nav.layout, g.c, g.c.vision, []
        g.c.vision.exact = lambda: True
        self.patch(nav, "time", sim.CLOCK)
        real.pos, state = lambda: g.c.vision.player(), types.SimpleNamespace(hung=True, by=None)
        g.nav.rope_top_at, g.nav.hangs_under = real.rope_top_at, real.hangs_under

        def off(by, ok):
            sim.CLOCK.sleep(0.4)
            if ok and state.hung:
                state.hung, state.by, state.t = False, by, sim.CLOCK.t
            return True

        g.nav.climb_last_bit = lambda level=None: off("up", up_works)
        g.nav.leave_rope = lambda side: off("jump", True)
        step = w.step

        def hung_step(dt):
            if not state.hung:
                return step(dt)
            w.x, w.y, w.trip = rope["x"], floor.level_at(rope["x"]) + height, True
            step(dt)
            w.trip = False

        w.step = hung_step
        w.x = rope["x"]
        return g, h, state

    def test_hanging_at_the_top_of_a_rope(self):
        """Read 0.4 px too low: Up within a second. Read as standing there (the end of those 113 s): after a few
        seconds of swinging at nothing. And if Up doesn't do it, a jump."""
        for height, up_works, by, within in ((0.4, True, "up", 1.0), (0.0, True, "up", 7.0), (0.4, False, "jump", 2.5),
                                             (0.0, False, "jump", 12.0)):
            with self.subTest(height=height, up_works=up_works):
                g, h, state = self.hunter(height, up_works)
                t = sim.CLOCK.t
                h.run(20)
                self.assertFalse(state.hung, self.lines[-5:])
                self.assertEqual(state.by, by)
                self.assertLess(state.t - t, within)

    def test_standing_at_the_top_of_a_rope(self):
        """Killing monsters from there, it's left alone."""
        g, h, state = self.hunter(0.0)
        state.hung = False
        h.run(60)
        self.assertGreater(h.stats["kills"], 5)
        self.assertEqual(h.stats.get("rope_tops", 0), 0)
        floor = g.floor(40042)
        for kills, done in ((True, 0), (False, 2)):   # (standing still for 12 s, a swing every 0.6 s)
            h._rope_spot, h.stats["rope_tops"], t = None, 0, sim.CLOCK.t
            for i in range(120):
                look = types.SimpleNamespace(t=t + i / 10, mm=(134.5, floor.level_at(134.5)), cur=floor)
                h.stats["attacks"] += i % 6 == 0
                h.stats["kills"] += kills and i % 20 == 0
                h.off_rope_top(look)
            self.assertEqual(h.stats["rope_tops"], done, kills)

    def test_grabs_a_rope_on_the_run(self):
        """Its end 59, 62 and 73 px up: a running jump gets there, no lining up under it first."""
        for x, at in ((55.6, 40.0), (89.4, 100.0), (106.6, 90.0)):
            _, b, n = self.body(at)
            t = b.t
            self.assertTrue(n.jump_grab(x, (0, 156), log=self.lines.append, to=45.0), x)
            self.assertEqual((b.caught, b.falls), ([round(x)], 0))
            self.assertAlmostEqual(b.y, 45.0, delta=1.0)
            self.assertLess(b.t - t, 6.0)

    def test_a_wrong_saved_spot_is_ignored(self):
        """12-26: false catches had moved the left rope's spot from 14.8 to 4.5; it jumped at that."""
        _, b, n = self.body(40.0)
        rope = next(r for r in b.g.wz_ropes if abs(r["x"] - 14.8) < 0.3)
        rope["x_caught"] = 4.5
        self.assertTrue(n.jump_grab(14.8, (0, 156), log=self.lines.append, to=40.0))
        self.assertEqual((b.caught, round(rope["x_caught"], 1)), ([15], rope["x"]))

    def test_hangs_under_the_top_to_jump_off(self):
        """At the top of a rope that lets us off, we'd be standing: that jump goes nowhere."""
        _, b, n = self.body(40.0)
        for r in b.g.wz_ropes:
            self.assertAlmostEqual(b.g._rope_top(r) - r["rope_top"], 2.5 if r["top_exit"] else 0.0)

    def test_stops_where_it_should_on_a_rope(self):
        _, b, n = self.body(20.0)
        b.floor, b.rope, b.x, b.y = None, b.g.wz_ropes[2], b.g.wz_ropes[2]["x"], 40.0
        for y in (30.0, 35.0, 24.0):
            n.climb_to(y)
            self.assertAlmostEqual(b.y, y, delta=0.8)
        n.climb_to(None)
        self.assertEqual((b.y, b.held), (b.rope["rope_top"], set()))
        t = b.t
        n.climb_to(10.0)                             # (higher than the rope goes: doesn't hang there pushing Up)
        self.assertLess(b.t - t, 2.0)


if __name__ == "__main__":
    unittest.main()
