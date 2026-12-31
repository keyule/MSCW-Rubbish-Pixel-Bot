"""The bot's own files: never left half written, never lost, and log lines that stay whole."""
import io
import json
import queue
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

import fake
from window import app
import files
import floorpick
import hunt
import learn_ui
import nav
import sim
import worldmap
from mapgraph import Platform


class Saving(fake.GameTest):
    def setUp(self):
        super().setUp()
        self.dir = Path(tempfile.mkdtemp())
        self.file = self.dir / "map_world.json"
        self.patch(files, "time", types.SimpleNamespace(sleep=lambda s: None))
        for m in (worldmap, nav, floorpick):
            self.patch(m, "LAYOUTS", self.dir)

    def test_there_and_back(self):
        files.write_json(self.file, {"a": [1, 2]})
        self.assertEqual(files.load_json(self.file), {"a": [1, 2]})
        self.assertEqual([p.name for p in self.dir.iterdir()], [self.file.name])      # (no copy left behind)
        self.assertEqual(files.load_json(self.dir / "none.json"), {})

    def test_killed_while_saving_the_old_file_is_still_there(self):
        files.write_json(self.file, {"a": 1})

        def killed(*a):
            raise KeyboardInterrupt
        self.patch(files.os, "replace", killed)
        with self.assertRaises(KeyboardInterrupt):
            files.write_json(self.file, {"a": 2})
        self.assertEqual(files.load_json(self.file), {"a": 1})

    def test_a_file_locked_for_a_moment(self):
        real, tries = files.os.replace, []

        def replace(a, b):
            tries.append(1)
            if len(tries) < 3:
                raise PermissionError("in use")
            real(a, b)
        self.patch(files.os, "replace", replace)
        files.write_json(self.file, {"a": 1})
        self.assertEqual(files.load_json(self.file), {"a": 1})

    def world(self, **k):
        return worldmap.WorldMap("map", [], log=self.lines.append, fixed=[Platform(7, 0.0, 50.0, 20.0)], **k)

    def test_a_map_cut_off_while_it_was_saved(self):
        """(Every start on that map failed, until the file was deleted by hand.)"""
        w = self.world()
        w.edges[7, 7, "walk"] = {"x": 1.0, "ok": 3, "fail": 0}
        w.save(force=True)
        self.assertEqual(self.world().edges[7, 7, "walk"]["ok"], 3)
        whole = self.file.read_text()
        self.file.write_text(whole[:len(whole) // 2])
        self.assertEqual(self.world().edges, {})
        self.assertEqual(self.file.with_name("map_world.json.unreadable").read_text(), whole[:len(whole) // 2])
        self.assertTrue(self.said("learning it again"))
        self.assertEqual(len(json.loads(self.file.read_text())["platforms"]), 1)       # (and it's a good one again)

    def test_a_layout_cut_off_while_it_was_saved(self):
        (self.dir / "map.json").write_text('{"scale": 16.0, "climb')
        layout = nav.Layout("map")
        self.assertIsNone(layout.scale)
        layout.scale = 15.0
        layout.save()
        self.assertEqual(nav.Layout("map").scale, 15.0)

    def test_a_map_that_stays_locked_does_not_stop_the_bot(self):
        w = self.world()

        def locked(*a):
            raise PermissionError("in use")
        self.patch(files, "write_json", locked)
        w.save(force=True)
        self.assertTrue(w.dirty)                              # (tried again with the next save)
        nav.Layout("map").save()

    def test_the_floor_picker_only_reads_the_bots_map(self):
        self.world(read_only=True).save(force=True)
        self.assertFalse(self.file.exists())


class Log(unittest.TestCase):
    """The bot, its watchers and the window print at the same time."""
    THREADS, EACH = 4, 1500

    def print_together(self, out):
        gap = sys.getswitchinterval()
        self.addCleanup(sys.setswitchinterval, gap)
        sys.setswitchinterval(1e-6)

        def talk(i):
            for n in range(self.EACH):
                print("line", i, n, "end", file=out)
        threads = [threading.Thread(target=talk, args=(i,)) for i in range(self.THREADS)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        return sorted(f"line {i} {n} end" for i in range(self.THREADS) for n in range(self.EACH))

    def test_the_windows_log(self):
        q = queue.Queue()
        pipe = app.LogPipe(q)
        pipe.f = io.StringIO()
        want = self.print_together(pipe)
        self.assertEqual(sorted(q.get_nowait()[1] for _ in range(q.qsize())), want)
        self.assertEqual(sorted(line.split(" ", 1)[1] for line in pipe.f.getvalue().splitlines()), want)

    def test_the_log_file_without_the_window(self):
        out, sys.stdout = sys.stdout, io.StringIO()
        path = Path(tempfile.mkdtemp()) / "x.log"
        try:
            tee = hunt.Tee(path)
        finally:
            sys.stdout = out
        self.addCleanup(tee.f.close)
        want = self.print_together(tee)
        self.assertEqual(sorted(line.split(" ", 1)[1] for line in path.read_text().splitlines()), want)


class FixDetections(unittest.TestCase):
    """The page's waiting for the model's boxes, without its window: p.later is what Tk runs next."""

    def page(self):
        p = learn_ui.LearnPanel.__new__(learn_ui.LearnPanel)
        p.later, p.shown, p.marked = [], [], []
        p.frame = types.SimpleNamespace(after=lambda ms, f, *a: p.later.append((f, a)))
        p.redraw = lambda msg=None: p.shown.append(msg)
        p.refresh_count = lambda: None
        p.classes, p.v_cls = ["player", "slime"], types.SimpleNamespace(set=lambda v: None, get=lambda: "slime")
        p.q = types.SimpleNamespace(pending=lambda: [Path(f"{i}.png") for i in (1, 2, 3) if f"{i}.png" not in dict(p.marked)],
                                    mark=lambda f, how: p.marked.append((f.name, how)), n_saved=lambda: 0)
        p.f, p.img, p.boxes, p.history, p.waiting, p._found = None, None, [], [], False, {}
        for name, new in (("imread", lambda f: sim.np.zeros((60, 80, 3), sim.np.uint8)), ("imwrite", lambda *a: True)):
            self.addCleanup(setattr, learn_ui.cv2, name, getattr(learn_ui.cv2, name))
            setattr(learn_ui.cv2, name, new)
        self.addCleanup(setattr, learn_ui, "DATA", learn_ui.DATA)
        learn_ui.DATA = Path(tempfile.mkdtemp())
        p._predict = lambda f, img: None                     # (the model is slow: its boxes come from the tests)
        p.next_frame()
        return p

    def tk(self, p):
        todo, p.later[:] = list(p.later), []
        for f, a in todo:
            f(*a)

    def test_skip_before_the_boxes_are_there(self):
        p = self.page()
        p.skip()
        one, two = [[0, 1, 1, 9, 9]], [[0, 2, 2, 20, 20]]
        p._found[Path("1.png")] = one                        # (the first picture's come late)
        self.tk(p)
        self.assertEqual((p.f.name, p.boxes, p.waiting), ("2.png", [], True))
        p._found[Path("2.png")] = two
        self.tk(p)
        self.assertEqual((p.boxes, p.waiting), (two, False))

    def test_no_saving_before_the_boxes_are_there(self):
        """(It taught the detector that there's nothing on the picture.)"""
        p = self.page()
        for _ in range(3):
            p.correct()
        self.assertEqual((p.f.name, p.marked), ("1.png", []))
        self.assertIn("still loading", p.shown[-1])
        p._found[p.f] = [[0, 10, 10, 30, 40]]
        self.tk(p)
        p.correct()
        self.assertEqual(p.marked, [("1.png", "saved:train")])
        self.assertEqual((learn_ui.DATA / "labels" / "train" / "review_1.txt").read_text().split()[0], "0")

    def test_pictures_of_known_monsters(self):
        """Weak guesses too, but only of the monsters in the picture's name (and players, drops)."""
        p = self.page()
        p.classes = ["player", "item", "pig", "ribbon_pig", "wooden_mask"]
        asked, box = [], lambda n: sim.np.array(n, float)
        found = types.SimpleNamespace(boxes=types.SimpleNamespace(xyxy=box([[1, 1, 9, 9]] * 3), cls=box([0, 3, 4])))
        model = types.SimpleNamespace(names=dict(enumerate(p.classes)),
                                      predict=lambda im, **k: asked.append(k["conf"]) or [found])
        self.addCleanup(setattr, learn_ui, "load_model", learn_ui.load_model)
        learn_ui.load_model, p.model_name = lambda name: model, lambda: "auto"
        for name, conf, want in (("pig+ribbon_pig_1", learn_ui.CONF_KNOWN, [0, 3]), ("missed_1", learn_ui.CONF, [0, 3, 4]),
                                 ("misread_pig_1", learn_ui.CONF, [0, 3, 4]), ("179866", learn_ui.CONF, [0, 3, 4])):
            learn_ui.LearnPanel._predict(p, Path(name + ".png"), p.img)
            self.assertEqual((asked[-1], [b[0] for b in p._found[Path(name + ".png")]]), (conf, want), name)

    def test_no_model_no_waiting(self):
        p = self.page()
        p._found[p.f] = []                                   # (what _predict hands over when it can't load it)
        self.tk(p)
        p.boxes = [[0, 1, 1, 9, 9]]                          # (drawn by hand)
        p.save()
        self.assertEqual(p.marked, [("1.png", "saved:train")])


if __name__ == "__main__":
    unittest.main()
