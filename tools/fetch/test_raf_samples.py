"""Unit tests for raf_samples.py. Standard library only; no network (the "server" is a folder read through file://).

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
import raf_samples  # noqa: E402


def make_world(root: Path) -> Dict[str, Any]:
    """A fake host under ``root/host`` and a table of three small files: two of the set ci, one nightly."""
    host = root / "host"
    host.mkdir()
    files = []
    for n, which in enumerate(("ci", "ci", "nightly")):
        data = bytes([n]) * (500 + n)
        (host / f"f{n}.RAF").write_bytes(data)
        files.append(
            {
                "id": f"f{n}",
                "set": which,
                "maker": "Fujifilm",
                "model": "X-T0",
                "name": f"X-T0_{n}.RAF",
                "url": (host / f"f{n}.RAF").as_uri(),
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "license": "CC0 1.0",
                "source": "test",
                "mode": "lossless",
                "bits": 14,
                "mosaic": "xtrans",
            }
        )
    return {"dest": "raf", "flat": True, "ci_budget_mb": 1, "files": files}


class RafSamplesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.table = make_world(self.root)
        self.data = self.root / "testdata"
        patcher = mock.patch.dict(
            os.environ, {"YM_TESTDATA": str(self.data), "YM_RAF_SAMPLES": str(self.root / "table.json")}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, *args: str) -> Tuple[int, str, str]:
        (self.root / "table.json").write_text(json.dumps(self.table), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = raf_samples.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def fetched(self) -> list:
        return sorted(p.name for p in (self.data / "raf").glob("*"))

    def test_the_ci_set_is_the_default_and_the_files_are_flat(self) -> None:
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(self.fetched(), ["X-T0_0.RAF", "X-T0_1.RAF"])
        self.assertEqual(self.run_main("--list")[0], 0)
        self.assertEqual(self.run_main("--list", "--set", "all")[0], 1)

    def test_sets_and_ids(self) -> None:
        self.assertEqual(self.run_main("--set", "nightly")[0], 0)
        self.assertEqual(self.fetched(), ["X-T0_2.RAF"])
        self.assertEqual(self.run_main("--id", "f0")[0], 0)
        self.assertEqual(self.fetched(), ["X-T0_0.RAF", "X-T0_2.RAF"])
        self.assertEqual(self.run_main("--set", "all")[0], 0)
        self.assertEqual(len(self.fetched()), 3)

    def test_a_file_that_is_not_the_pinned_one_is_not_written(self) -> None:
        self.table["files"][0]["sha256"] = "0" * 64
        code, _, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("not the pinned file", err)
        self.assertEqual(self.fetched(), ["X-T0_1.RAF"])

    def test_nothing_found(self) -> None:
        self.assertEqual(self.run_main("--list")[0], 3)

    def test_a_bad_table_is_refused(self) -> None:
        for key, value in (
            ("license", "CC BY-NC-SA 4.0"),
            ("name", "../x.RAF"),
            ("url", "http://example.org/x.RAF"),
            ("set", "weekly"),
            ("bits", 10),
            ("size", 2_000_000),  # over the budget of the set ci
        ):
            original = self.table["files"][0][key]
            self.table["files"][0][key] = value
            self.assertEqual(self.run_main()[0], 2, key)
            self.table["files"][0][key] = original
        self.assertEqual(self.run_main("--set", "weekly")[0], 2)
        self.assertEqual(self.run_main("--frobnicate")[0], 2)

    def test_the_committed_table(self) -> None:
        with mock.patch.dict(os.environ):
            del os.environ["YM_RAF_SAMPLES"]
            table = raf_samples.load_table()
        ci = [e for e in table["files"] if e["set"] == "ci"]
        self.assertEqual({e["mode"] for e in ci}, {"uncompressed", "lossless", "lossy"})
        self.assertEqual({e["bits"] for e in ci}, {12, 14, 16})
        self.assertEqual({e["mosaic"] for e in ci}, set(raf_samples.MOSAICS))
        self.assertFalse([e for e in table["files"] if "getfile" in e["url"]])


if __name__ == "__main__":
    unittest.main()
