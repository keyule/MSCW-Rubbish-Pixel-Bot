"""Planning ways over the maps Get to 21 walks."""
import time
import types
import unittest

from fake import SITE, FIELD, GARDEN, HILL, GameTest, explore, get21, need_map, sim
import game_physics
import nav
import worldmap
import wzmaps

MAPS = {"asplitroad": "000000050", "thefieldwestofamherst": "000001000", "snailhuntinggroundiii": "000000042"}


class Routes(GameTest):
    def test_every_floor_with_monsters_can_be_reached(self):
        for key, wz in MAPS.items():
            g = self.game(map=key, wz=wz)
            start = g.graph.at(g.w.x, g.w.y)
            costs = g.graph.costs_from(start)
            with self.subTest(map=key):
                self.assertFalse([i for i, n in g.ex.spawn_on.items() if n and i in g.graph.by_id and i not in costs])

    def test_ropes_hanging_too_high_are_left_out(self):
        """12-24: it stood jumping under a rope 8.2 minimap px up until it died there."""
        for key, wz in MAPS.items():
            G = self.game(map=key, wz=wz).graph
            climbs = lambda: {(p.id, q.id): G._hangs(p, x) for p in G.platforms for q, (kind, x) in G.moves(p)
                              if kind == "climb"}
            for way, up in climbs().items():
                self.assertLessEqual(up, G.world.max_reach, (key, way))
            if key == "thefieldwestofamherst":
                self.assertNotIn((10115, 10291), climbs())    # 10.2 px up
                G.world.edges[(10115, 10291, "climb")] = {"x": 217.5, "ok": 5, "fail": 0}
                G._moves.clear()
                self.assertIn((10115, 10291), climbs(), "but it has worked before")

    def garden(self):
        """Mushroom Garden: ropes at 14.8, 64.2 and 106.6 go up to the top floor, its four rest ledges hang under that."""
        g = self.game(**GARDEN)
        g.ex.world, g.nav.layout.save = g.graph.world, lambda: None
        g.ex.world.edges = {(10029, 10068, "climb"): {"x": 14.8, "ok": 275, "fail": 33},
                            (10068, 10087, "drop"): {"x": 71.9, "ok": 203, "fail": 0}}
        g.graph._moves.clear()
        return g, g.floor(10029), g.floor(10068)

    def test_takes_the_nearest_rope(self):
        """12-26: it walked to the left one every time, 34 s to a ledge right above it."""
        g, ground, top = self.garden()
        self.assertEqual([round(x) for x in sorted(g.graph.ropes_between(ground, top, "climb"))], [15, 64, 107])

        def rope(x):
            self.patch(g.nav, "pos", lambda: (x, ground.level_at(x)))
            (_, (kind, at)), = g.ex.plan(ground, top)
            self.assertEqual(kind, "climb")
            return round(at)
        self.assertEqual([rope(x) for x in (10, 40, 75, 90, 112, 150)], [15, 15, 107, 107, 107, 107],
                         "the one at 64 ends 98 px over the ground: a jump doesn't get there")
        g.ex.rope_done(ground, top, "climb", 64.2, True)
        self.assertEqual([rope(x) for x in (10, 55, 75, 112)], [15, 64, 64, 107], "but it did")

        # one that was missed is left alone a while, then tried again
        self.assertTrue(g.ex.rope_done(ground, top, "climb", 64.2, False))
        self.assertEqual(rope(80), 107)
        self.assertTrue(g.ex.rope_done(ground, top, "climb", 106.6, False))
        self.assertFalse(g.ex.rope_done(ground, top, "climb", 14.8, False), "all three missed: now it counts")
        for r in (64.2, 106.6):
            g.ex.rope_at(r)["climbed"] = int(r == 64.2)
        sim.CLOCK.sleep(2 * g.ex.world.FORGIVE)
        self.assertEqual([g.ex.rope_misses(x) for x in (64.2, 106.6)], [0, 1], "one that has worked is forgiven sooner")
        self.assertEqual(rope(80), 64)
        sim.CLOCK.sleep(6 * g.ex.world.FORGIVE)
        self.assertEqual(g.ex.rope_misses(106.6), 0)

    def test_jumps_off_a_rope_onto_a_rest_ledge(self):
        """The user, 12-26: up the rope at 56, jump to the one at 64 (too high to grab from the ground), then
        off that one onto the ledge."""
        g, ground, top = self.garden()
        ways = {q: (g.graph.chains[(10029, q)], g.graph.chains[(10029, q, "land")]) for q in (10072, 10077, 10082, 10087)
                if g.graph.moves(ground)}
        self.assertEqual({q: ([round(x) for x in xs], side) for q, (xs, side) in ways.items()},
                         {10072: ([89], -1), 10077: ([107], -1), 10082: ([15], 1), 10087: ([56, 64], 1)})
        self.assertNotIn((10029, 10068, "land"), g.graph.chains, "the top floor is over the short rope's end")
        for x, first in ((60, ("ropechain", 56)), (105, ("climb", 107))):
            self.patch(g.nav, "pos", lambda: (x, ground.level_at(x)))
            _, (kind, at) = g.ex.plan(ground, g.floor(10087))[0]
            self.assertEqual((kind, round(at)), first, x)

    def test_rests_on_the_ledge_nearest_to_where_it_stands(self):
        g, ground, _ = self.garden()
        g.ex.spawn_on = {10029: 20, 10068: 14}
        for floor in g.ex.world.plats.values():       # (not where the bot has been hurt)
            for key in ("hurt", "rest_hurt", "rest_unreachable", "mob_seen"):
                floor.pop(key, None)
        for x, ledges in ((20.0, (10082,)), (52.0, (10087,)), (100.0, (10077, 10072)), (112.0, (10077, 10072))):
            self.patch(g.nav, "pos", lambda: (x, ground.level_at(x)))
            self.assertIn(g.ex.safe_platform(ground)[0].id, ledges, x)

    def test_no_drop_onto_a_ledge_that_is_not_below(self):
        """12-26: "drop 10068 -> 10077 at x=83" (2 of 6 worked, the ledge starts at 95) came before every rest."""
        g, _, top = self.garden()

        def drops(ok, fail):
            g.graph.world.edges[(10068, 10077, "drop")] = {"x": 83.1, "ok": ok, "fail": fail}
            g.graph._moves.clear()
            return [round(x, 1) for q, (kind, x) in g.graph.moves(top) if q.id == 10077 and kind == "drop"]
        for record in ((2, 4), (6, 0)):
            self.assertEqual([95 < x < 106 for x in drops(*record)], [True], record)

    def test_plans_the_same_on_a_rebuilt_map(self):
        """12-26: the map is rebuilt after every move; the moves kept from before led to the old map's floors, so
        it no longer saw the way up two ropes and off onto the ledge beside them."""
        g, ground, _ = self.garden()
        self.patch(g.nav, "pos", lambda: (60.0, ground.level_at(60.0)))
        for _ in range(3):
            cur, ledge = g.ex.graph.by_id[10029], g.ex.graph.by_id[10087]
            self.assertEqual([(q.id, kind) for q, (kind, _) in g.ex.plan(cur, ledge)], [(10087, "ropechain")])
            for floor in g.ex.graph.platforms:
                for q, _ in g.ex.graph.moves(floor):
                    self.assertIs(q, g.ex.graph.by_id[q.id])
            old = g.ex.graph
            g.ex.graph = g.graph.world.graph(g.nav.layout.climbables, old.phys, old.scale)
            self.assertIsNot(g.ex.graph, old)

    def test_drops_down_instead_of_climbing_down(self):
        """12-26: "it climbs ropes down when going down platforms": it knew one spot to drop to the ground from, over
        a rest ledge (22 of 46 missed), and a rope down counted as 2 s."""
        g, ground, top = self.garden()
        g.graph.world.edges[(10068, 10029, "drop")] = {"x": 71.9, "ok": 24, "fail": 22, "t": round(time.time())}
        g.graph.world.edges[(10068, 10029, "descend")] = {"x": 64.2, "ok": 9, "fail": 0}
        g.graph._moves.clear()

        def down(x, to=ground):
            self.patch(g.nav, "pos", lambda: (x, top.level_at(x)))
            (q, (kind, at)), = g.ex.plan(top, to)
            self.assertEqual((q.id, kind), (to.id, "drop"), x)
            self.assertIs(g.graph._first_below(top, at), to, x)
            for rope in (14.8, 64.2, 106.6):
                self.assertGreater(abs(at - rope), 3.4, "Down on top of a rope climbs down it")
            return abs(at - x)
        self.assertLess(max(down(x) for x in (30, 40, 50, 58, 92, 114)), 0.6, "right where it stands")
        self.assertLess(max(down(x) for x in range(12, 117, 4)), 17, "or a few steps on")
        self.assertLess(down(73, g.floor(10087)), 0.6)
        g.graph.world.edges[(10068, 10029, "drop")] = {"x": 50.0, "ok": 0, "fail": 1, "t": round(time.time())}
        g.graph._moves.clear()
        self.assertLess(down(50), 0.6, "one refusal (it was still casting) is no reason to climb")

    def test_no_drop_onto_the_top_of_a_rope(self):
        """12-26: from 30054 it dropped at x=133.7, onto the top of the rope at 134.5."""
        g = self.game(**SITE)
        upper, lower = g.floor(30054), g.floor(40042)
        spots = g.graph.drop_spots(upper, lower)
        self.assertGreater(len(spots), 10)
        self.assertFalse([x for x in spots if abs(x - 134.5) < 3])
        for at in (131.0, 134.0, 137.0):
            self.assertLess(abs(g.graph.drop_at(upper, lower, at, None) - at), 4.0)

    def test_drops_down_small_steps_too(self):
        """90 px down in Lith Harbor, with a rope beside it: it only knew the rope."""
        need_map("010000000")
        g = self.game(map="lithharbor", wz="010000000", floors=[107])
        for floor in g.graph.platforms:
            for i, spots in g.graph._drop_map(floor).items():
                q = g.graph.by_id[i]
                if q.level_at(spots[0]) - floor.level_at(spots[0]) > 3 and q.level_at(spots[-1]) - floor.level_at(spots[-1]) > 3:
                    self.assertIn((i, "drop"), [(r.id, kind) for r, (kind, _) in g.graph.moves(floor)], floor.id)

    def test_where_no_drop_is_possible(self):
        """Floors the game marks (Ant Tunnel), and ones too far down: 900 px and more never worked."""
        g, ground, top = self.garden()
        world = g.graph.world
        world._drop_cache, world._fixed_moves_cache, world.no_drop = {}, {}, {10068: [(0.0, 156.0)]}
        g.graph._moves.clear()
        world.edges.clear()
        self.assertEqual(g.graph.drop_spots(top, ground), [])
        self.assertNotIn("drop", [kind for _, (kind, _) in g.graph.moves(top)])
        world._drop_cache, world.no_drop = {}, {}
        cost = lambda: g.graph.cost(top, ground, "drop", 50.0, at=50.0)
        near = cost()
        self.patch(worldmap, "DROP_MAX", 500)
        self.assertGreater(cost(), 1.9 * near)

    def test_down_a_rope_is_not_up_it(self):
        """12-26: climbed down the rope 98 px over the ground, it took that for one it can catch from there."""
        g, ground, top = self.garden()
        g.ex.rope_done(top, ground, "descend", 64.2, True)
        self.assertFalse(g.ex.rope_at(64.2).get("climbed"))
        g.ex.rope_done(ground, top, "climb", 64.2, True)
        self.assertEqual(g.ex.rope_at(64.2).get("climbed"), 1)

    def test_no_walk_over_a_gap(self):
        """12-26: the rest ledges 10077 and 10087 (18 px of air between them) counted as joined by a walk."""
        g, _, _ = self.garden()
        for floor in g.graph.platforms:
            for q, (kind, _) in g.graph.moves(floor):
                if kind == "walk":
                    self.assertLess(max(q.x0 - floor.x1, floor.x0 - q.x1), 0.7, (floor.id, q.id))

    def test_the_way_to_the_gardens_door(self):
        """A Hill West of Henesys, 12-26: up the rope at 101, then it hung at its end for two minutes. The jump off it
        wasn't planned (screen px per minimap px measured 24% too big), only remembered as a move that had worked."""
        g = self.game(**HILL)
        low, ledge, learned = g.floor(10242), g.floor(10340), {(10242, 10340, "ropechain"): {"x": 100.8, "ok": 2, "fail": 19}}
        for scale, planned in ((16.0, True), (30.0, False)):
            graph = g.graph.world.graph(g.graph.wz_ropes, g.graph.phys, scale)
            graph.world.edges = learned
            kinds = [kind for q, (kind, _) in graph.moves(low) if q.id == ledge.id]
            self.assertEqual("ropechain" in kinds, planned, scale)
            self.assertEqual(graph.chains.get((10242, 10340, "land")), 1 if planned else None)

    def test_the_game_data_knows_the_scale(self):
        for saved, tf, scale in ((19.88, types.SimpleNamespace(k=16), 16), (None, types.SimpleNamespace(k=16), 16), (15.9, None, 15.9),
                                 (None, None, 16)):
            layout = types.SimpleNamespace(scale=saved)
            self.assertEqual(nav.map_scale(layout, tf), scale)
            self.assertEqual(layout.scale, scale if tf else saved)

    def test_climbs_the_near_rope_to_its_rest_ledge(self):
        for x, way, most in ((100.0, [("climb", 107), ("drop", 76)], 15), (50.0, [("ropechain", 56)], 8)):
            g, ground, _ = self.garden()
            g.ex.walk_tick, went = None, []
            g.w.x, g.w.y = x, ground.level_at(x)
            start, real = sim.CLOCK.t, g.ex.execute
            g.ex.execute = lambda cur, nxt, kind, x: went.append((kind, round(x))) or real(cur, nxt, kind, x)
            self.assertTrue(g.ex.travel(g.floor(10087)))
            self.assertEqual(list(dict.fromkeys(went)), way)
            self.assertLess(sim.CLOCK.t - start, most)

    def test_a_walk_across_a_gap_is_only_a_guess(self):
        g = self.game(**FIELD)
        a, b = g.floor(10255), g.floor(10260)
        self.assertGreater(b.x0 - a.x1, 0.6)
        self.assertTrue(g.ex.across_gap(a, b, "walk"))
        self.assertFalse(g.ex.across_gap(a, b, "leap_right_hop1"))
        self.assertFalse(g.ex.across_gap(g.floor(10271), g.floor(10273), "walk"))
        g.ex.world.edges[(a.id, b.id, "walk")] = {"ok": 3}
        self.assertFalse(g.ex.across_gap(a, b, "walk"), "it worked before")

    def test_up_ellinia_and_down_to_the_cab(self):
        """The way of a mage-to-be: from wherever the taxi sets us down to the library's door, at the very top."""
        need_map(get21.ELLINIA)
        ex = explore.Explorer.__new__(explore.Explorer)
        m = wzmaps.load(get21.ELLINIA)
        tf = wzmaps.Transform(m, [m["minimap"][k] / 16 for k in ("width", "height")])
        lay = types.SimpleNamespace(key="ellinia", climbables=[], save=lambda: None)
        ex.verbose, ex.n = False, types.SimpleNamespace(wz=m, wz_tf=tf, layout=lay, scale=tf.k)
        floors = ex.wz_platforms()
        ex.sync_wz_ropes()
        world = worldmap.WorldMap("ellinia", floors, log=lambda *a: None, fixed=floors)
        world.edges = {}
        world.walls = [(x, a - 6.5, b - 6.5) for x, a, b in wzmaps.walls(m, tf)]
        world.inner_portals = wzmaps.inner_portals(m, tf)
        g = world.graph(lay.climbables, {"variants": game_physics.variants()}, tf.k)

        def floor(x, y):
            level = tf.y(wzmaps.surface_below(m, x, y - 10)) - 6.5
            return min((p for p in g.platforms if p.x0 - .5 <= tf.x(x) <= p.x1 + .5), key=lambda p: abs(p.level_at(tf.x(x)) - level))
        door, cab = floor(*get21.LIBRARY_DOOR), floor(117, -36)
        for p in m["portals"]:
            if p["name"] == "sp":
                self.assertIsNotNone(g.route(floor(p["x"], p["y"]), door), p)
        self.assertIsNotNone(g.route(door, cab))
        self.assertIn(get21.LIBRARY_DOOR, [(p["x"], p["y"]) for p in m["portals"] if p["to_map"] == int(get21.LIBRARY)])

    def test_both_branches_of_a_fork_are_floors(self):
        """12-26: it stood on a branch in Ellinia that wasn't in its list of floors, and stayed there."""
        need_map(get21.ELLINIA)
        m = wzmaps.load(get21.ELLINIA)
        floors = wzmaps.platforms(m)
        on = [p for p in floors if p[1] <= 292 <= p[2] and any(-1930 < y < -1870 for _, y in p[3])]
        self.assertEqual(len(on), 1, on)
        # a floor going right, forking at x 100 into one going up and one going down
        seg = lambda i, x1, y1, x2, y2, prev, nxt: [i, 1, 0, x1, y1, x2, y2, prev, nxt]
        fork = {"footholds": [seg(1, 0, 0, 100, 0, 0, 2), seg(2, 100, 0, 200, -50, 1, 0), seg(3, 100, 0, 200, 50, 1, 4),
                              seg(4, 200, 50, 300, 50, 3, 0)]}
        self.assertEqual([[f[0] for f in run] for run in wzmaps._floor_runs(fork)], [[1, 2], [3, 4]])

    def test_steps_aside_on_a_floor_it_does_not_know(self):
        need_map(get21.ELLINIA)
        m = wzmaps.load(get21.ELLINIA)
        tf = wzmaps.Transform(m, [m["minimap"][k] / 16 for k in ("width", "height")])
        x, y = 117, -36
        px = tf.x(x)
        target = types.SimpleNamespace(id=1, x0=px - 5, x1=px + 5, level_at=lambda _x: tf.y(y) - 6.5)
        clock, me, walked = [0.0], [px - 4], []

        def wait(timeout=1.0):
            clock[0] += 0.3

        def move_to(to, **k):
            walked.append(to - me[0])
            me[0] = to
        here = lambda: ((me[0], 0.0), target if me[0] > px or len(walked) > 5 else None)
        self.patch(get21, "time", types.SimpleNamespace(time=lambda: clock[0], sleep=wait))
        run = get21.Run.__new__(get21.Run)
        said = []
        run.log, run.stopped = said.append, lambda: False
        run.c = types.SimpleNamespace(move_to=move_to, release_all=lambda: None)
        n = types.SimpleNamespace(wz=m, wz_tf=tf, off_rope_top=lambda: None,
                                  pos=lambda: (me[0], 0.0))
        e = types.SimpleNamespace(graph=types.SimpleNamespace(platforms=[target]), observe=lambda: None, here=here, settle=wait,
                                  get_off=lambda: False)
        self.assertTrue(run.goto(n, e, x, y))
        self.assertEqual(walked[0], 5)                         # a few steps to the right was enough,
        self.assertGreater(clock[0], run.LOST_S)               # after waiting a moment
        self.assertEqual(sum("no floor I know" in s for s in said), 1)

    def test_ropes_above_each_other(self):
        """A Hill West of Henesys, 12-26: under the upper rope (its end 60 px up) it went by the lower one,
        which ends at the ground, and walked across instead of jumping."""
        low, high = {"x": 100.9, "bottom": 77.7, "top": 60.4, "reach": 0.1}, {"x": 100.8, "bottom": 51.5, "top": 23.0, "reach": 3.8}
        for ropes in ([low, high], [high, low]):
            for y, first in ((51.5, "jump"), (77.7, "walk")):
                with self.subTest(first=ropes[0]["x"], y=y):
                    n, did = nav.Navigator.__new__(nav.Navigator), []
                    n.layout = types.SimpleNamespace(climbables=ropes)
                    n.pos = lambda: (100.0, y)
                    n.near_portal, n.grab_abort = lambda *a: False, lambda: False
                    n.up_jump = lambda x, verbose: did.append("jump") or True
                    n._sweep_grab = lambda x, side, bounds, verbose, jump=False: did.append("jump" if jump else "walk") or True
                    n._climb_until_stop = lambda: (100.8, 23.0)
                    self.assertTrue(n.climb_at(100.8))
                    self.assertEqual(did, [first])


if __name__ == "__main__":
    unittest.main()
