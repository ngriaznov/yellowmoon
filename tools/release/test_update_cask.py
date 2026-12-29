"""Tests of update-cask.sh, on a copy of the repository's cask and a made-up app folder."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAN = "Yellowmoon.app/Contents/Resources/man/man1"
SHA = "0" * 64


class UpdateCask(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.cask = self.dir / "yellowmoon.rb"
        self.cask.write_text((ROOT / "Casks" / "yellowmoon.rb").read_text(encoding="utf-8"), encoding="utf-8")

    def app(self, *pages: str) -> Path:
        folder = self.dir / MAN
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
        for page in pages:
            (folder / page).write_text(".TH x 1\n", encoding="utf-8")
        return self.dir / "Yellowmoon.app"

    def run_script(self, app: Path, version: str = "9.8.7") -> subprocess.CompletedProcess[str]:
        command = [str(HERE / "update-cask.sh"), str(self.cask), version, SHA, str(app)]
        return subprocess.run(command, capture_output=True, text=True, check=False)

    def lines(self, start: str) -> list[str]:
        return [line for line in self.cask.read_text(encoding="utf-8").splitlines() if line.startswith(start)]

    def manpages(self) -> list[str]:
        return [line.rsplit("/", 1)[1].rstrip('"') for line in self.lines("  manpage ")]

    def test_version_hash_and_one_line_per_page_after_the_binary(self) -> None:
        result = self.run_script(self.app("ym.1", "ym-render.1"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.lines("  version "), ['  version "9.8.7"'])
        self.assertEqual(self.lines("  sha256 "), [f'  sha256 "{SHA}"'])
        self.assertIn(
            '  binary "#{appdir}/Yellowmoon.app/Contents/MacOS/ym"\n'
            '  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym-render.1"\n'
            '  manpage "#{appdir}/Yellowmoon.app/Contents/Resources/man/man1/ym.1"\n',
            self.cask.read_text(encoding="utf-8"),
        )

    def test_the_lines_follow_the_app_of_each_release(self) -> None:
        self.run_script(self.app("ym.1", "ym-old.1"))
        self.run_script(self.app("ym.1"), "9.9.0")
        self.assertEqual(self.manpages(), ["ym.1"])

    def test_an_app_without_pages_gives_a_cask_without_lines(self) -> None:
        self.run_script(self.app("ym.1"))
        result = self.run_script(self.app())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.manpages(), [])

    def test_nothing_else_changes(self) -> None:
        def rest(text: str) -> list[str]:
            return [l for l in text.splitlines() if not l.startswith(("  version ", "  sha256 ", "  manpage "))]

        before = self.cask.read_text(encoding="utf-8")
        self.run_script(self.app("ym.1"))
        self.assertEqual(rest(self.cask.read_text(encoding="utf-8")), rest(before))

    def test_a_cask_without_the_binary_line_is_left_alone(self) -> None:
        self.cask.write_text('cask "yellowmoon" do\n  version "1"\n  sha256 "a"\nend\n', encoding="utf-8")
        before = self.cask.read_text(encoding="utf-8")
        self.assertNotEqual(self.run_script(self.app("ym.1")).returncode, 0)
        self.assertEqual(self.cask.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
