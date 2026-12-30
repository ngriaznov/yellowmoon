"""Unit tests for dng_samples.py. Standard library only; no network (the "server" is a folder read through file://).

Run:  python3 -I -m unittest discover -s tools/fetch -p 'test_*.py' -v
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dng_samples  # noqa: E402


def blob(seed: int, size: int = 700) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(f"{seed}:{counter}".encode()).digest()
        counter += 1
    return bytes(out[:size])


def make_world(root: Path) -> Tuple[Dict[str, Any], Path]:
    """A fake download host under ``root/host`` and a table that describes it: three small files."""
    host = root / "host"
    files = []
    for n, (maker, model, path) in enumerate(
        [("Leica", "Q2", "raw_modes/a.dng"), ("Leica", "Q2", "raw_modes/b c.dng"), ("Sigma", "SIGMA fp", "cinemadng/s.DNG")]
    ):
        data = blob(n)
        target = host / maker / model / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        name = path.split("/")[-1]
        files.append(
            {
                "id": name.rsplit(".", 1)[0].replace(" ", "_"),
                "maker": maker,
                "model": model,
                "path": path,
                "name": name,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "license": "CC0 1.0",
                "tags": [],
            }
        )
    return {"download_base": host.as_uri(), "dest": "dng", "files": files}, host


class DngSamplesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.table, self.host = make_world(root)
        self.table_path = root / "table.json"
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        self.data = root / "testdata"
        patcher = mock.patch.dict(os.environ, {"YM_TESTDATA": str(self.data), "YM_DNG_SAMPLES": str(self.table_path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_main(self, *args: str) -> Tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = dng_samples.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_downloads_verifies_and_lists(self) -> None:
        code, out, _ = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_OK, out)
        self.assertIn("3 of 3 files verified", out)
        self.assertTrue((self.data / "dng" / "Leica" / "b c.dng").is_file())
        code, out, _ = self.run_main("--list")
        self.assertEqual(code, dng_samples.EXIT_OK)
        self.assertIn("3 of 3", out)

    def test_a_file_with_another_hash_is_not_written(self) -> None:
        (self.host / "Sigma" / "SIGMA fp" / "cinemadng" / "s.DNG").write_bytes(blob(99))
        code, _, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_MISMATCH)
        self.assertIn("is not the pinned file", err)
        self.assertFalse((self.data / "dng" / "Sigma" / "s.DNG").exists())
        self.assertEqual(list((self.data / "dng").rglob("*.part")), [])

    def test_a_changed_file_on_disk_is_kept_unless_forced(self) -> None:
        self.run_main()
        mine = self.data / "dng" / "Leica" / "a.dng"
        mine.write_bytes(b"mine")
        code, _, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_MISMATCH)
        self.assertIn("left alone", err)
        self.assertEqual(mine.read_bytes(), b"mine")
        code, _, _ = self.run_main("--force")
        self.assertEqual(code, dng_samples.EXIT_OK)
        self.assertNotEqual(mine.read_bytes(), b"mine")

    def test_list_without_files_says_nothing_found(self) -> None:
        code, out, _ = self.run_main("--list")
        self.assertEqual(code, dng_samples.EXIT_NOTHING)
        self.assertIn("Nothing found", out)

    def test_id_and_size_filters(self) -> None:
        code, out, _ = self.run_main("--id", "a")
        self.assertEqual(code, dng_samples.EXIT_OK)
        self.assertIn("1 of 1", out)
        code, _, err = self.run_main("--id", "nope")
        self.assertEqual(code, dng_samples.EXIT_USAGE)
        self.assertIn("no file with the id", err)
        code, out, _ = self.run_main("--max-mb", "0.0000001", "--list")
        self.assertEqual(code, dng_samples.EXIT_NOTHING)

    def test_an_unreachable_host_is_exit_4(self) -> None:
        self.table["download_base"] = (self.host / "nowhere").as_uri()
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        code, _, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_NETWORK)
        self.assertIn("cannot fetch", err)

    def test_a_failed_file_does_not_stop_the_others_and_is_named(self) -> None:
        (self.host / "Leica" / "Q2" / "raw_modes" / "a.dng").unlink()
        code, out, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_NETWORK)
        self.assertIn("2 of 3 files verified", out)
        self.assertIn("not verified: a\n", err)
        self.assertNotIn("giving up", err)

    def test_a_host_is_given_up_after_two_files_and_every_file_is_named(self) -> None:
        self.table["download_base"] = (self.host / "nowhere").as_uri()
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        with mock.patch.object(dng_samples, "download_to", wraps=dng_samples.download_to) as download:
            code, _, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_NETWORK)
        self.assertEqual([c.kwargs["retries"] for c in download.call_args_list], [3, 1])
        self.assertIn("giving up on the host", err)
        self.assertIn("not verified: a, b_c, s\n", err)

    def test_a_dead_host_does_not_keep_files_of_another_host_back(self) -> None:
        for entry in self.table["files"][:2]:
            entry["url"] = "http://127.0.0.1:9/gone"
        self.table["files"][2]["url"] = (self.host / "Sigma" / "SIGMA fp" / "cinemadng" / "s.DNG").as_uri()
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        with mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1"}), mock.patch.object(dng_samples.time, "sleep"):
            code, out, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_NETWORK)
        self.assertIn("1 of 3 files verified", out)
        self.assertIn("giving up on the host 127.0.0.1:9", err)

    def test_a_host_that_answers_404_is_still_asked_for_the_others(self) -> None:
        class NotFound(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_error(404)

            def log_message(self, *args: Any) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), NotFound)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.table["download_base"] = f"http://127.0.0.1:{server.server_port}"
        self.table_path.write_text(json.dumps(self.table), encoding="utf-8")
        with mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1"}):
            code, _, err = self.run_main()
        self.assertEqual(code, dng_samples.EXIT_NETWORK)
        self.assertEqual(err.count("cannot fetch"), 3)
        self.assertNotIn("giving up", err)

    def test_the_table_is_validated(self) -> None:
        for change in (
            lambda t: t["files"][0].update(license="CC BY-NC-SA 3.0"),
            lambda t: t["files"][0].update(sha256="xyz"),
            lambda t: t["files"][0].update(path="../x"),
            lambda t: t["files"][0].update(name="../x"),
            lambda t: t["files"][1].update(id=t["files"][0]["id"]),
        ):
            table = json.loads(json.dumps(self.table))
            change(table)
            self.table_path.write_text(json.dumps(table), encoding="utf-8")
            code, _, err = self.run_main("--list")
            self.assertEqual(code, dng_samples.EXIT_USAGE, err)

    def test_the_shipped_table_is_valid(self) -> None:
        with mock.patch.dict(os.environ):
            os.environ.pop("YM_DNG_SAMPLES")
            table = dng_samples.load_table()
        self.assertGreater(len(table["files"]), 10)

    def test_the_shipped_table_is_cc0_per_file_and_within_the_budget(self) -> None:
        """DN-13a: every file states its licence (CC0 1.0), its path is unique, the files that DN-13a added say what
        they cover, and the whole download stays under 1.5 GB."""
        with mock.patch.dict(os.environ):
            os.environ.pop("YM_DNG_SAMPLES")
            table = dng_samples.load_table()
        files = table["files"]
        self.assertEqual({f["license"] for f in files}, {"CC0 1.0"})
        paths = [(f["maker"], f["name"]) for f in files]
        self.assertEqual(len(paths), len(set(paths)), "two entries would write the same file")
        added = [f for f in files if f.get("added_in") == "DN-13a"]
        self.assertGreaterEqual(len(added), 10)
        for f in added:
            self.assertTrue(f.get("covers"), f"{f['id']} does not say what it covers")
        self.assertLess(sum(f["size"] for f in files), 1_500_000_000)
        makers = {f["maker"] for f in files}
        for maker in ("Hasselblad", "Xiaoyi", "Leica", "Pentax", "Google", "Apple", "DJI", "Sigma", "Samsung"):
            self.assertIn(maker, makers)


if __name__ == "__main__":
    unittest.main()
