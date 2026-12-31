"""Checks of the whites table tool (``python3 -m unittest training.white_scale.test_file_whites``).

On constructed RAFs: the reading, copies of one shot, the firmware rule, and the committed table's shape.
"""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from training.white_scale import file_whites as fw

USUAL = (302, 390, 810, 17, 302, 658, 473, 21)
LATER = (302, 381, 842, 17, 302, 646, 494, 21)


def raf(model: str = "X-T5", firmware: str = "0100", values=USUAL, shot: int = 0) -> bytes:
    """The header, the tag block and the sensor section's directories of a RAF."""
    def ifd(tag: int, count: int, value: int) -> bytes:
        return struct.pack("<HHHIII", 1, tag, 4, count, value, 0)

    # TIFF header, IFD0 at 8 (18 bytes), sub-IFD at 26 (18 bytes), the values at 44.
    section = b"II*\0" + struct.pack("<I", 8)
    section += ifd(fw.TAG_SUB_IFD, 1, 26)
    section += ifd(fw.TAG_WHITES, len(values), 44)
    section += struct.pack(f"<{len(values)}I", *values)
    tags = struct.pack(">II", 1, shot)
    head = b"FUJIFILMCCD-RAW 0201FF179502" + model.encode().ljust(32, b"\0") + firmware.encode()
    head = head.ljust(84, b"\0")
    tags_at = 84 + 24
    head += struct.pack(">6I", 0, 0, tags_at, len(tags), tags_at + len(tags), len(section))
    return head + tags + section


class Reading(unittest.TestCase):
    def test_a_shot(self):
        shot = fw.read_shot("a.RAF", raf(firmware="0203", values=LATER))
        self.assertEqual((shot.model, shot.firmware, shot.values), ("X-T5", "0203", LATER))

    def test_a_header_without_a_firmware_still_states_its_whites(self):
        shot = fw.read_shot("a.RAF", raf(model="X-A3", firmware="0Dgi"))
        self.assertEqual((shot.firmware, shot.values), ("", USUAL))
        self.assertEqual(fw.build_models([shot])[0]["firmware"], [])

    def test_what_is_refused_is_never_an_error(self):
        whole = raf()
        for length in range(len(whole)):
            self.assertIsNone(fw.read_shot("a.RAF", whole[:length]), length)
        for bad in (USUAL[:7], (0,) + USUAL[1:], USUAL[4:] + USUAL[:4]):
            self.assertIsNone(fw.read_shot("a.RAF", raf(values=bad)), bad)
        self.assertIsNone(fw.read_shot("a.RAF", b"II*\0" + whole[4:]))


class Table(unittest.TestCase):
    def shots(self, *files):
        return [fw.read_shot(name, raf(**kwargs)) for name, kwargs in files]

    def test_copies_of_one_shot_count_once(self):
        rows = fw.build_models(self.shots(("b.RAF", {}), ("a.RAF", {}), ("c.RAF", {"shot": 1})))
        self.assertEqual([(r["count"], r["files"]) for r in rows], [(2, ["a.RAF", "c.RAF"])])

    def test_a_later_firmware_gets_its_own_row(self):
        rows = fw.build_models(
            self.shots(("a.RAF", {}), ("b.RAF", {"shot": 1}), ("c.RAF", {"firmware": "0203", "values": LATER}))
        )
        self.assertEqual([r.get("from_firmware") for r in rows], [None, "0203"])
        self.assertEqual(rows[1]["tag"], list(LATER))

    def test_sets_the_firmware_does_not_tell_apart_stop_the_tool(self):
        for firmware in ("0100", "0090"):
            shots = self.shots(
                ("a.RAF", {}), ("b.RAF", {"shot": 1}), ("c.RAF", {"firmware": firmware, "values": LATER, "shot": 2})
            )
            with self.assertRaises(ValueError):
                fw.build_models(shots)

    def test_write_then_check(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.RAF").write_bytes(raf())
            committed = fw.TABLE_JSON
            fw.TABLE_JSON = Path(folder) / "table.json"
            try:
                self.assertEqual(fw.main(["--write", folder]), 0)
                self.assertEqual(fw.main(["--check", folder]), 0)
                (Path(folder) / "b.RAF").write_bytes(raf(shot=1))
                self.assertEqual(fw.main(["--check", folder]), 1)
            finally:
                fw.TABLE_JSON = committed

    def test_the_committed_table_is_in_order(self):
        table = json.loads(fw.TABLE_JSON.read_text(encoding="utf-8"))
        keys = [(r["model"], r.get("from_firmware", "")) for r in table["models"]]
        self.assertEqual(keys, sorted(set(keys)))
        for row in table["models"]:
            self.assertEqual(len(row["files"]), row["count"], row["model"])


if __name__ == "__main__":
    unittest.main()
