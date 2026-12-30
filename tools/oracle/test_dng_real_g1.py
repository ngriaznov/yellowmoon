"""Tests of the level rules of ``dng_real_g1.py`` (the levels read from a file against the levels the pipeline takes).

Standard library only: ``python3 -I -m unittest discover -s tools/oracle``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("dng_real_g1", HERE / "dng_real_g1.py")
g1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g1)

LISTED = "converted/default/x20.dng"
PLAIN = "converted/default/g1.dng"


def check(name: str, **levels):
    meta = {"black": [256.0], "white": [4094.0], "used_black": [256.0], "used_white": [4094.0], **levels}
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as out:
        path = Path(tmp) / "file.json"
        path.write_text(json.dumps(meta))
        return g1.check_levels(name, path), out.getvalue()


class Levels(unittest.TestCase):
    def test_used_as_stated_passes(self):
        self.assertEqual(check(PLAIN), ([], ""))

    def test_a_used_level_without_an_entry_fails(self):
        for key in ("used_white", "used_black"):
            problems, _ = check(PLAIN, **{key: [4095.0]})
            self.assertEqual(len(problems), 1, key)

    def test_the_listed_white_passes_and_both_levels_are_printed(self):
        problems, out = check(LISTED, used_white=[4095.0])
        self.assertEqual(problems, [])
        self.assertIn("white stated [4094.0], used [4095.0]", out)

    def test_another_used_white_fails_for_a_listed_file(self):
        for used in ([4094.0], [4096.0], [4095.0, 4095.0]):
            self.assertEqual(len(check(LISTED, used_white=used)[0]), 1, used)

    def test_an_entry_for_the_white_does_not_cover_the_black(self):
        self.assertEqual(len(check(LISTED, used_white=[4095.0], used_black=[255.0])[0]), 1)

    def test_a_dump_without_the_used_levels_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "file.json"
            path.write_text(json.dumps({"black": [0], "white": [1]}))
            self.assertEqual(len(g1.check_levels(PLAIN, path)), 1)
            self.assertEqual(len(g1.check_levels(PLAIN, Path(tmp) / "absent.json")), 1)

    def test_every_entry_names_a_compared_file(self):
        for name in g1.USED_INSTEAD:
            self.assertEqual(g1.CONVERTED[name.removeprefix("converted/")], "compared")


if __name__ == "__main__":
    unittest.main()
