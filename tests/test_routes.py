"""Planning ways over the maps Get to 21 walks."""
import unittest

from fake import FIELD, GameTest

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

    def test_a_walk_across_a_gap_is_only_a_guess(self):
        g = self.game(**FIELD)
        a, b = g.floor(10255), g.floor(10260)
        self.assertGreater(b.x0 - a.x1, 0.6)
        self.assertTrue(g.ex.across_gap(a, b, "walk"))
        self.assertFalse(g.ex.across_gap(a, b, "leap_right_hop1"))
        self.assertFalse(g.ex.across_gap(g.floor(10271), g.floor(10273), "walk"))
        g.ex.world.edges[(a.id, b.id, "walk")] = {"ok": 3}
        self.assertFalse(g.ex.across_gap(a, b, "walk"), "it worked before")


if __name__ == "__main__":
    unittest.main()
