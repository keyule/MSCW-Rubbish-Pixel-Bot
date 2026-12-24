"""The window comes on screen when it's started the way start.bat does it (App().run(), Tk's own loop).
The other window tests keep it hidden and never run that loop, so they can't see this go wrong."""
import unittest

from window import Window


class Opens(Window):
    shown = True

    def test_it_comes_on_screen(self):
        root, seen = self.app.root, []
        root.attributes("-alpha", 0.0)                                     # (see-through: nothing flashes up)
        root.after(700, lambda: (seen.append((root.state(), bool(root.winfo_viewable()))), root.quit()))
        self.app.run()
        self.assertEqual(seen, [("normal", True)])


if __name__ == "__main__":
    unittest.main()
