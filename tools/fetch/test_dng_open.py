"""Unit tests for dng_open.py. Standard library only; no network (the "server" is a folder read through file://).

Run:  python3 -I -m unittest discover -s tools/fetch -p 'test_*.py' -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dng_open  # noqa: E402

BYSA = "This file is licensed Creative Commons, By-Attribution, Share-Alike ."


def blob(seed: int, size: int = 700) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def make_world(root: Path) -> Tuple[Dict[str, Any], Path]:
    """A fake download host under ``root/host`` and a table that describes it: a CC0, a CC BY and a CC BY-SA file."""
    host = root / "host"
    host.mkdir()
    specs = [
        ("zero", "Maker A", "a.dng", "CC0-1.0", "CC0 1.0", {}),
        ("by", "Maker B", "b c.dng", "CC-BY-4.0", "cc-by-4.0", {"author": "A. Person", "page": "https://example.org/record/1"}),
        ("bysa", "Maker C", "s.DNG", "CC-BY-SA", BYSA, {"author": "someone (forum)", "page": "https://example.org/t/2"}),
    ]
    files = []
    for n, (id_, maker, name, token, statement, extra) in enumerate(specs):
        data = blob(n)
        (host / name).write_bytes(data)
        files.append(
            {
                "id": id_,
                "maker": maker,
                "model": "M",
                "name": name,
                "url": (host / name).as_uri(),
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "license": token,
                "license_statement": statement,
                "covers": "a test file",
                **extra,
            }
        )
    return {"dest": "dng-open", "budget_mb": 1, "script": "tools/fetch/dng-open.sh", "files": files}, host


class DngOpenTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.table, self.host = make_world(root)
        self.table_path = root / "table.json"
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        self.data = root / "testdata"
        patcher = mock.patch.dict(os.environ, {"YM_TESTDATA": str(self.data), "YM_DNG_OPEN": str(self.table_path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, *args: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = dng_open.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_downloads_verifies_and_lists(self) -> None:
        code, out, _ = self.run_main()
        self.assertEqual(code, dng_open.EXIT_OK, out)
        self.assertIn("3 of 3 files verified", out)
        self.assertTrue((self.data / "dng-open" / "Maker B" / "b c.dng").is_file())
        code, out, _ = self.run_main("--list")
        self.assertEqual(code, dng_open.EXIT_OK)
        self.assertIn("3 of 3", out)

    def test_a_file_with_another_hash_is_not_written(self) -> None:
        (self.host / "s.DNG").write_bytes(blob(99))
        code, _, err = self.run_main()
        self.assertEqual(code, dng_open.EXIT_MISMATCH)
        self.assertIn("is not the pinned file", err)
        self.assertFalse((self.data / "dng-open" / "Maker C" / "s.DNG").exists())
        self.assertEqual(list((self.data / "dng-open").rglob("*.part")), [])

    def test_a_changed_file_on_disk_is_kept_unless_forced(self) -> None:
        self.run_main()
        mine = self.data / "dng-open" / "Maker A" / "a.dng"
        mine.write_bytes(b"mine")
        code, _, err = self.run_main()
        self.assertEqual(code, dng_open.EXIT_MISMATCH)
        self.assertIn("left alone", err)
        self.assertEqual(mine.read_bytes(), b"mine")
        code, _, _ = self.run_main("--force")
        self.assertEqual(code, dng_open.EXIT_OK)
        self.assertNotEqual(mine.read_bytes(), b"mine")

    def test_list_without_files_names_this_tools_script(self) -> None:
        code, out, _ = self.run_main("--list")
        self.assertEqual(code, dng_open.EXIT_NOTHING)
        self.assertIn("tools/fetch/dng-open.sh", out)

    def test_an_unreachable_host_is_exit_4(self) -> None:
        self.table["files"][0]["url"] = (self.host / "nowhere").as_uri()
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        code, _, err = self.run_main()
        self.assertEqual(code, dng_open.EXIT_NETWORK)
        self.assertIn("cannot fetch", err)

    def test_the_attribution_table_names_author_and_page(self) -> None:
        code, out, _ = self.run_main("--attribution")
        self.assertEqual(code, dng_open.EXIT_OK)
        self.assertIn("A. Person", out)
        self.assertIn("https://example.org/t/2", out)

    def test_the_table_is_validated(self) -> None:
        changes = (
            lambda t: t["files"][0].update(license="CC-BY-NC-SA-4.0"),
            lambda t: t["files"][2].update(license_statement="CC BY-NC-SA 4.0"),  # the statement is not the token's
            lambda t: t["files"][1].pop("author"),  # a CC BY file needs its author
            lambda t: t["files"][2].pop("page"),  # a CC BY-SA file needs its page
            lambda t: t["files"][2].update(page="http://example.org/t/2"),
            lambda t: t["files"][0].update(sha256="xyz"),
            lambda t: t["files"][0].update(name="../x"),
            lambda t: t["files"][1].update(id=t["files"][0]["id"]),
            lambda t: t.update(budget_mb=0.0000001),
            lambda t: t["files"][0].pop("covers"),
        )
        for change in changes:
            table = json.loads(json.dumps(self.table))
            change(table)
            self.table_path.write_text(json.dumps(table), encoding="utf-8")
            code, _, err = self.run_main("--list")
            self.assertEqual(code, dng_open.EXIT_USAGE, err)

    def test_the_shipped_table_is_open_licensed_with_attribution_and_within_the_budget(self) -> None:
        """DN-15: only CC0, CC BY and CC BY-SA files; a BY or BY-SA file carries its author and page; the licence is the
        source's statement; the download stays within the table's own budget (400 MB); the file names are unique."""
        with mock.patch.dict(os.environ):
            os.environ.pop("YM_DNG_OPEN")
            table = dng_open.load_table()
        files = table["files"]
        self.assertEqual(len(files), 7)
        self.assertLessEqual(table["budget_mb"], 400)
        self.assertLessEqual(sum(f["size"] for f in files), table["budget_mb"] * 1_000_000)
        allowed = {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "CC-BY-2.0", "CC-BY", "CC-BY-SA", "CC-BY-SA-4.0", "CC-BY-SA-3.0"}
        for f in files:
            self.assertIn(f["license"], allowed, f["id"])
            self.assertTrue(f["license_statement"].strip(), f["id"])
            self.assertTrue(f["covers"].strip(), f["id"])
            if f["license"] != "CC0-1.0":
                self.assertTrue(f["author"].strip() and f["page"].startswith("https://"), f["id"])
        # The five Play Raw posts state the same sentence; the two Zenodo records state cc-by-4.0; RawDB states CC0 1.0.
        by_id = {f["id"]: f for f in files}
        for id_ in ("fuji-xpro2-hdr", "sony-rx10m4", "sony-a700", "olympus-epl5"):
            self.assertEqual(by_id[id_]["license"], "CC-BY-SA")
            self.assertIn("By-Attribution, Share-Alike", by_id[id_]["license_statement"])
            self.assertIn("discuss.pixls.us/t/", by_id[id_]["page"])
        for id_ in ("insta360-one-x2", "olympus-em5ii"):
            self.assertEqual(by_id[id_]["license"], "CC-BY-4.0")
            self.assertIn("zenodo.org/records/", by_id[id_]["page"])
        self.assertEqual(by_id["gopro-hero6-gpr"]["license"], "CC0-1.0")
        paths = [(f["maker"], f["name"]) for f in files]
        self.assertEqual(len(paths), len(set(paths)), "two entries would write the same file")

    def test_the_shipped_table_does_not_repeat_a_file_of_the_cc0_table(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("YM_DNG_OPEN")
            os.environ.pop("YM_TESTDATA", None)
            mine = dng_open.load_table()
            os.environ["YM_DNG_SAMPLES"] = str(HERE / "dng-samples.json")
            theirs = dng_open.base.load_table()
        self.assertFalse({f["sha256"] for f in mine["files"]} & {f["sha256"] for f in theirs["files"]})
        self.assertNotEqual(mine["dest"], theirs["dest"], "the open files must not mix with the set of dng_public.rs")


if __name__ == "__main__":
    unittest.main()
