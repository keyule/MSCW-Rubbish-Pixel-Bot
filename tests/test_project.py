"""The project itself: everything compiles, saved maps can be read, the README is up to date, and
nothing private is on its way to GitHub."""
import ast
import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode not in (0, 1):
        raise unittest.SkipTest("not a git checkout")
    return r.stdout.splitlines()


class Project(unittest.TestCase):
    def test_every_file_compiles(self):
        for folder in (".", "bot", "ui", "tools", "training", "tests"):
            for f in (ROOT / folder).glob("*.py"):
                with self.subTest(file=f.name):
                    ast.parse(f.read_text(encoding="utf-8"), str(f))

    def test_saved_maps_can_be_read(self):
        for f in (ROOT / "layouts").glob("*.json"):
            with self.subTest(file=f.name):
                json.loads(f.read_text(encoding="utf-8"))

    def test_the_readme_names_files_that_exist(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        here = {f.name for d in (".", "bot", "ui", "tools", "training", "tests") for f in (ROOT / d).glob("*.py")}
        named = {Path(n).name for n in re.findall(r"[\w./]+\.py\b", text)} - {"my_brain.py"}
        self.assertFalse(named - here)

    def test_the_readme_names_every_file_of_the_bot(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertFalse([f.name for d in ("bot", "ui") for f in (ROOT / d).glob("*.py")
                          if f.name not in text and f.name != "__init__.py"])


class Privacy(unittest.TestCase):
    def test_private_files_are_ignored(self):
        names = ["settings.json", "logs/x.log", "recordings/x.mp4", "templates/nametag_x.png", "templates/chair_x.png",
                 "layouts/physics_x.json", "settings.json.12-34.tmp"]
        self.assertEqual(sorted(git("check-ignore", "--no-index", *names)), sorted(names))

    def test_nothing_private_is_tracked(self):
        files = git("ls-files")
        self.assertFalse([f for f in files if re.search(r"settings\.json$|nametag|/chair_|physics_\w+\.json|\.log$|\.mp4$", f)])

    def test_no_webhook_in_the_code(self):
        self.assertFalse(git("grep", "-lE", r"api/webhooks/[0-9]{6,}"))


if __name__ == "__main__":
    unittest.main()
