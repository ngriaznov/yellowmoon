"""Tests of tools/fetch/multi-illumination.sh (stdlib only: ``python3 -I -m unittest discover -s tools/fetch -p 'test_*.py'``).

The script runs from a temporary copy whose pin is rewritten to the SHA-256 of a small zip made here, and downloads from a
local file through ``YM_MI_URL=file://...``, so nothing touches the network or the real testdata folder.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "multi-illumination.sh"
NAME = "multi_illumination_test_mip2_jpg.zip"
REAL_PIN = re.search(r'^pin="([0-9a-f]{64})"$', SCRIPT.read_text(), re.M)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MultiIlluminationFetch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        self.root = tmp / "repo"
        (self.root / "tools" / "fetch").mkdir(parents=True)
        self.src = tmp / "src.zip"
        with zipfile.ZipFile(self.src, "w") as z:
            z.writestr("scene_a/dir_0_mip2.jpg", b"jpeg")
            z.writestr("scene_a/meta.json", b"{}")
            z.writestr("scene_a/probes/dir_0_gray256.jpg", b"probe")
            z.writestr("scene_a/materials_mip2.png", b"png")
        self.pin = sha256(self.src.read_bytes())
        self.script = self.root / "tools" / "fetch" / "multi-illumination.sh"
        self.script.write_text(re.sub(r'^pin=".*"$', f'pin="{self.pin}"', SCRIPT.read_text(), flags=re.M))
        self.dest = self.root / "testdata" / "multi-illumination"

    def run_script(self, *args: str, url: Path | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["YM_MI_URL"] = (url or self.src).as_uri()
        return subprocess.run(["bash", str(self.script), *args], env=env, capture_output=True, text=True, timeout=60, check=False)

    def test_the_real_pin_is_a_sha256(self):
        self.assertIsNotNone(REAL_PIN)

    def test_download_check_and_unpack_without_probes(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.dest / "scenes" / "scene_a" / "dir_0_mip2.jpg").is_file())
        self.assertTrue((self.dest / "scenes" / "scene_a" / "meta.json").is_file())
        self.assertFalse((self.dest / "scenes" / "scene_a" / "probes").exists())
        self.assertFalse((self.dest / "scenes" / "scene_a" / "materials_mip2.png").exists())
        self.assertFalse((self.dest / (NAME + ".part")).exists())
        self.assertIn("1 scenes", result.stdout)

    def test_a_second_run_needs_no_network(self):
        self.assertEqual(self.run_script().returncode, 0)
        again = self.run_script(url=Path(self._tmp.name) / "nowhere.zip")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn("matches its pin", again.stdout)

    def test_another_hash_is_refused_and_nothing_is_kept(self):
        other = Path(self._tmp.name) / "other.zip"
        other.write_bytes(b"not the archive")
        result = self.run_script(url=other)
        self.assertEqual(result.returncode, 1)
        self.assertIn("the pin is", result.stderr)
        self.assertFalse((self.dest / NAME).exists())
        self.assertFalse((self.dest / (NAME + ".part")).exists())

    def test_verify_downloads_nothing(self):
        result = self.run_script("--verify")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((self.dest / NAME).exists())
        self.assertEqual(self.run_script().returncode, 0)
        self.assertEqual(self.run_script("--verify").returncode, 0)

    def test_unknown_argument_is_usage_error(self):
        self.assertEqual(self.run_script("--nope").returncode, 2)


if __name__ == "__main__":
    unittest.main()
