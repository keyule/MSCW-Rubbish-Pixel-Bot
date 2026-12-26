"""The window's own controls (ui/widgets.py): clicked, dragged, typed into and scrolled, on a see-through
window."""
import sys
import tkinter as tk
import unittest

import fake                                                                # noqa: F401  (blocks writes to the project)

sys.path.insert(0, str(fake.ROOT))
from ui import theme as t, widgets                                         # noqa: E402


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = widgets.Window(t.VOID)
        except tk.TclError as e:
            raise unittest.SkipTest(f"no screen to build a window on: {e}")
        cls.addClassCleanup(cls.root.destroy)
        cls.root.attributes("-alpha", 0.0)
        cls.root.geometry("400x300+40+40")
        cls.root.deiconify()
        cls.root.update()

    def setUp(self):
        self.did = []
        self.f = t.clear_frame(self.root)
        self.f.pack(fill="both", expand=True)
        self.addCleanup(self.f.destroy)

    def put(self, w, **k):
        w.pack(**k)
        self.root.update()
        return w

    def mouse(self, w, *events, x=5, y=5):
        for e in events:
            w.event_generate(e, x=x, y=y)
        self.root.update()

    def click(self, w, x=5, y=5):
        self.mouse(w, "<ButtonPress-1>", "<ButtonRelease-1>", x=x, y=y)

    # ---- buttons
    def test_a_button_does_its_thing_once_a_click(self):
        b = self.put(t.button(self.f, "Go", lambda: self.did.append(1)))
        self.click(b)
        self.assertEqual(self.did, [1])

    def test_letting_go_beside_a_button_does_nothing(self):
        b = self.put(t.button(self.f, "Go", lambda: self.did.append(1)))
        self.mouse(b, "<ButtonPress-1>")
        self.mouse(b, "<ButtonRelease-1>", x=b.winfo_width() + 20)
        self.assertEqual(self.did, [])

    def test_a_button_thats_off_does_nothing(self):
        b = self.put(t.button(self.f, "Go", lambda: self.did.append(1), state="disabled"))
        self.click(b)
        b.configure(state="normal")
        self.click(b)
        self.assertEqual(self.did, [1])

    def test_a_button_can_take_itself_away(self):
        b = self.put(t.button(self.f, "Remove", lambda: b.destroy()))
        self.click(b)
        self.assertFalse(b.winfo_exists())

    def test_a_button_grows_with_its_text(self):
        b = self.put(t.button(self.f, "Go", None))
        b.configure(text="A much longer text than it was made for")
        self.root.update()
        self.assertGreater(b.winfo_width(), 200)
        self.assertEqual(b.cget("text"), "A much longer text than it was made for")

    # ---- keys
    def test_a_key_button_takes_the_next_key(self):
        var = tk.StringVar(value="z")
        k = self.put(t.KeyButton(self.f, var, lambda e: e.keysym.lower(), command=lambda: self.did.append(var.get())))
        self.click(k.b)
        self.assertEqual(k.b.cget("text"), "Press a key…")
        k.pressed(type("E", (), {"keysym": "F5"}))
        self.assertEqual((k.b.cget("text"), self.did), ("F5", ["f5"]))

    # ---- one of several
    def test_a_row_of_buttons_marks_the_picked_one(self):
        s = self.put(t.segmented(self.f, ["Log", "Loot"], self.did.append))
        self.click(s.buttons["Loot"])
        self.assertEqual((s.get(), self.did), ("Loot", ["Loot"]))
        self.assertEqual([b.cget("fg_color") for b in s.buttons.values()], [t.RAISED, t.DIM])

    def test_a_picker_offers_its_values_and_sets_the_picked_one(self):
        var = tk.StringVar(value="auto")
        p = self.put(t.picker(self.f, var, ["auto"], self.did.append))
        p.configure(values=["auto", "axe", "sword"])
        p.menu.post = lambda x, y: None                                    # (a real one waits for the mouse)
        self.click(p)
        self.assertEqual([p.menu.entrycget(i, "label").strip() for i in range(p.menu.index("end") + 1)],
                         ["auto", "axe", "sword"])
        p.menu.invoke(2)
        self.assertEqual((var.get(), self.did), ("sword", ["sword"]))

    def test_the_click_that_closes_a_menu_doesnt_open_it_again(self):
        p = self.put(t.picker(self.f, tk.StringVar(value="a"), ["a", "b"]))
        p.menu.post = lambda x, y: self.did.append(1)
        self.click(p)
        self.click(p)
        self.assertEqual(self.did, [1])

    def test_a_picker_grows_with_its_value(self):
        var = tk.StringVar(value="a")
        p = self.put(t.picker(self.f, var, ["a"], width=60))
        var.set("Northern Top of Construction Site")
        self.root.update()
        self.assertGreater(p.winfo_width(), 200)

    # ---- switch and slider
    def test_a_switch_turns_on_and_off(self):
        var = tk.BooleanVar(value=False)
        s = self.put(t.switch(self.f, "On top", var, lambda: self.did.append(var.get())))
        self.click(s)
        self.click(s)
        self.assertEqual(self.did, [True, False])

    def test_a_slider_goes_where_its_dragged_and_stays_in_range(self):
        var = tk.IntVar(value=50)
        s = self.put(widgets.Slider(self.f, variable=var, low=5, high=95, command=self.did.append))
        self.mouse(s, "<ButtonPress-1>", x=-40)
        self.mouse(s, "<B1-Motion>", x=s.winfo_width() // 2)
        self.mouse(s, "<B1-Motion>", x=s.winfo_width() + 40)
        self.assertEqual(self.did, [5, 50, 95])
        self.assertEqual(var.get(), 95)

    def test_controls_let_go_of_their_variable(self):
        var = tk.StringVar(value="a")
        p = self.put(t.picker(self.f, var, ["a"]))
        self.assertEqual(len(var.trace_info()), 1)
        p.destroy()
        self.assertEqual(var.trace_info(), [])
        var.set("b")                                                       # (would fail on the missing control)

    # ---- typing
    def test_the_hint_isnt_text(self):
        e = self.put(t.entry(self.f, None, placeholder_text="Name…"))
        self.assertEqual((e.get(), e.line.get()), ("", "Name…"))
        e.line.event_generate("<FocusIn>")
        self.assertEqual(e.line.get(), "")
        e.line.insert(0, "Perion")
        e.line.event_generate("<FocusOut>")
        self.assertEqual(e.get(), "Perion")
        e.line.delete(0, "end")
        e.line.event_generate("<FocusOut>")
        self.assertEqual((e.get(), e.line.get()), ("", "Name…"))

    def test_plus_and_minus(self):
        var = tk.StringVar(value="1")
        s = self.put(t.Stepper(self.f, var, lambda: self.did.append(var.get()), high=2))
        minus, plus = (w for w in s.winfo_children() if isinstance(w, widgets.Button))
        for w in (plus, plus, minus):
            self.click(w)
        self.assertEqual(self.did, ["2", "2", "1"])

    def test_the_small_window_gives_what_was_typed(self):
        def type_it(end):
            win = next(w for w in self.root.winfo_children() if isinstance(w, tk.Toplevel))
            win.attributes("-alpha", 0.0)
            next(w for w in win.winfo_children() if isinstance(w, widgets.Entry)).line.insert(0, "Mage")
            [w for w in win.winfo_children() if isinstance(w, widgets.Button)][end].invoke()
        for end, want in ((0, "Mage"), (1, None)):
            self.root.after(150, type_it, end)
            got = widgets.ask(self.root, "New", "Name it:", {}, dict(fg_color=t.CARBON, entry_fg_color=t.VOID,
                                                                     entry_border_color=t.BORDER))
            self.assertEqual(got, want)

    # ---- pages
    def page(self, lines):
        p = widgets.ScrollFrame(self.f)
        rows = [t.label(p, f"line {i}") for i in range(lines)]
        for r in rows:
            r.pack()
        self.put(p, fill="both", expand=True)
        return p, rows

    def test_the_wheel_scrolls_a_long_page_and_not_a_short_one(self):
        for lines, moves in ((60, True), (3, False)):
            p, rows = self.page(lines)
            rows[1].event_generate("<MouseWheel>", delta=-120)
            self.root.update()
            self.assertEqual(p.cv.yview()[0] > 0, moves, lines)
            p.outer.destroy()

    def test_a_list_on_a_page_scrolls_itself(self):
        p, _rows = self.page(60)
        box = t.listbox(p)
        self.put(box)
        box.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertEqual(p.cv.yview()[0], 0.0)

    def test_the_scrollbar_drags_the_page_to_its_end(self):
        p, _rows = self.page(60)
        bar = next(w for w in p.outer.winfo_children() if isinstance(w, widgets.Scrollbar))
        self.mouse(bar, "<ButtonPress-1>", x=8, y=10)
        self.mouse(bar, "<B1-Motion>", x=8, y=900)
        self.assertEqual(p.cv.yview()[1], 1.0)
        self.mouse(bar, "<B1-Motion>", x=8, y=-900)
        self.assertEqual(p.cv.yview()[0], 0.0)

    # ---- pictures
    def test_a_button_keeps_its_own_icon_and_nothing_piles_up(self):
        """Icons are made once: pictures drawn anew on every refresh would fill the memory."""
        self.assertIs(t.icon("home", 15), t.icon("home", 15))
        kept = self.root._kept
        for turn in range(3):
            f = t.clear_frame(self.f)
            f.pack()
            for name in ("up", "down", "remove"):
                b = self.put(t.button(f, "", None, "ghost", width=26, height=26, image=t.icon(name, 12)))
                self.mouse(b, "<Enter>")
                self.mouse(b, "<Leave>")
            f.destroy()
            if turn == 0:
                first = len(kept)
        self.assertEqual(len(kept), first)

    def test_bigger_on_a_bigger_scale(self):
        self.addCleanup(setattr, widgets, "SCALE", widgets.SCALE)
        size = []
        for k in (1.0, 1.5):
            widgets.SCALE = k
            b = self.put(t.button(self.f, "Go", None, width=100, height=30))
            size.append((b.winfo_width(), b.winfo_height()))
        self.assertEqual(size, [(100, 30), (150, 45)])


if __name__ == "__main__":
    unittest.main()
