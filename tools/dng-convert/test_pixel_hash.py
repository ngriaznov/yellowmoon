"""Unit tests for pixel_hash.py and the tables of the converter files. Standard library only.

Run:  python3 -I -m unittest discover -s tools/dng-convert -p 'test_*.py' -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pixel_hash  # noqa: E402

SHORT, LONG = 3, 4


def tiff(raw: bytes, *, big: bool = False, big_endian: bool = False, tiles: bool = True, stamp: bytes = b"2026:12:21 10:00:00\0", chunks: int = 3) -> bytes:
    """A DNG-shaped TIFF: IFD0 (a reduced preview, NewSubfileType 1, with a time stamp and a SubIFDs tag), then the raw SubIFD
    (Photometric 32803, NewSubfileType 0) holding ``chunks`` strips or tiles of ``raw``, then a reduced-size LinearRaw IFD
    (NewSubfileType 1, Photometric 34892) that must be ignored."""
    e = ">" if big_endian else "<"
    out = bytearray()
    out += (b"MM" if big_endian else b"II")
    if big:
        out += struct.pack(e + "HHHQ", 43, 8, 0, 0)
    else:
        out += struct.pack(e + "HI", 42, 0)
    first_at = len(out) - (8 if big else 4)

    def put_ptr(at: int, value: int) -> None:
        fmt, size = ("Q", 8) if big else ("I", 4)
        out[at : at + size] = struct.pack(e + fmt, value)

    def ifd(entries: List[Tuple[int, int, List[int]]], extra: Dict[int, bytes]) -> int:
        """Writes an IFD at the end; arrays that do not fit inline go after it. Returns its offset."""
        offset = len(out)
        entry_size = 20 if big else 12
        head = 8 if big else 2
        tail = 8 if big else 4
        area = offset + head + len(entries) * entry_size + tail
        blobs = bytearray()
        body = bytearray()
        for tag, typ, values in sorted(entries, key=lambda t: t[0]):
            width = {SHORT: 2, LONG: 4, 2: 1}[typ]
            code = {SHORT: "H", LONG: "I", 2: "B"}[typ]
            data = extra[tag] if tag in extra else struct.pack(e + code * len(values), *values)
            inline = 8 if big else 4
            if len(data) <= inline:
                value = data.ljust(inline, b"\0")
            else:
                value = struct.pack(e + ("Q" if big else "I"), area + len(blobs))
                blobs += data
            count = len(data) // width
            body += struct.pack(e + "HH", tag, typ) + struct.pack(e + ("Q" if big else "I"), count) + value
        out.extend(struct.pack(e + ("Q" if big else "H"), len(entries)))
        out.extend(body)
        out.extend(b"\0" * tail)
        out.extend(blobs)
        return offset

    # The raw data first, so that its offsets are known.
    parts = [raw[i * (len(raw) // chunks) : (i + 1) * (len(raw) // chunks) if i < chunks - 1 else len(raw)] for i in range(chunks)]
    placed: List[Tuple[int, int]] = []
    pad = len(out)
    for part in parts:
        placed.append((len(out), len(part)))
        out += part
    del pad
    offs, cnts = [o for o, _ in placed], [c for _, c in placed]
    off_tag, cnt_tag = (324, 325) if tiles else (273, 279)
    raw_entries = [(254, LONG, [0]), (256, LONG, [64]), (257, LONG, [48]), (262, SHORT, [32803]), (off_tag, LONG, offs), (cnt_tag, LONG, cnts)]
    raw_ifd = ifd(raw_entries, {})
    small = ifd([(254, LONG, [1]), (256, LONG, [16]), (257, LONG, [12]), (262, SHORT, [34892]), (off_tag, LONG, [offs[0]]), (cnt_tag, LONG, [cnts[0]])], {})
    sub_ptr_at = None
    # IFD0: the preview with a time stamp (tag 306 DateTime, ASCII) and SubIFDs (330) pointing at the raw IFD and the small one.
    sub_values = [raw_ifd, small]
    ifd0 = ifd([(254, LONG, [1]), (256, LONG, [8]), (257, LONG, [6]), (262, SHORT, [2]), (306, 2, list(stamp)), (330, LONG, sub_values)], {330: struct.pack(e + "I" * 2, *sub_values)} if not big else {330: struct.pack(e + "Q" * 2, *sub_values)})
    del sub_ptr_at
    put_ptr(first_at, ifd0)
    return bytes(out)


class PixelHashTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = bytes((i * 37 + 11) % 251 for i in range(3000))

    def write(self, name: str, data: bytes) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_the_hash_is_over_the_chunks_in_order_and_not_over_the_metadata(self) -> None:
        a = self.write("a.dng", tiff(self.raw, stamp=b"2026:12:21 10:00:00\0"))
        b = self.write("b.dng", tiff(self.raw, stamp=b"2026:12:21 11:59:59\0"))
        self.assertNotEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(pixel_hash.pixel_hash(a), hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(pixel_hash.pixel_hash(a), pixel_hash.pixel_hash(b))

    def test_one_changed_sample_changes_the_hash(self) -> None:
        a = self.write("a.dng", tiff(self.raw))
        changed = bytearray(self.raw)
        changed[1700] ^= 1
        b = self.write("b.dng", tiff(bytes(changed)))
        self.assertNotEqual(pixel_hash.pixel_hash(a), pixel_hash.pixel_hash(b))

    def test_strips_bigtiff_and_big_endian_give_the_same_hash(self) -> None:
        want = hashlib.sha256(self.raw).hexdigest()
        for name, data in {
            "strips": tiff(self.raw, tiles=False),
            "big": tiff(self.raw, big=True),
            "mm": tiff(self.raw, big_endian=True),
            "one": tiff(self.raw, chunks=1),
        }.items():
            self.assertEqual(pixel_hash.pixel_hash(self.write(name + ".dng", data)), want, name)

    def test_the_reduced_size_ifd_is_not_the_main_image(self) -> None:
        # The small LinearRaw IFD (NewSubfileType 1) points at the first chunk only; the answer must be the whole raw IFD.
        self.assertNotEqual(pixel_hash.pixel_hash(self.write("a.dng", tiff(self.raw))), hashlib.sha256(self.raw[:1000]).hexdigest())

    def test_a_file_without_a_raw_ifd_is_refused(self) -> None:
        path = self.write("x.dng", b"II*\0\x08\0\0\0\0\0\0\0\0\0")
        with self.assertRaises(pixel_hash.NotRawError):
            pixel_hash.pixel_hash(path)
        with self.assertRaises(pixel_hash.NotRawError):
            pixel_hash.pixel_hash(self.write("y.dng", b"not a tiff at all"))

    def run_main(self, *args: str) -> Tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = pixel_hash.main(list(args))
        return code, out.getvalue()

    def test_write_and_verify(self) -> None:
        root = self.root / "files"
        self.write("files/default/a.dng", tiff(self.raw))
        self.write("files/linear/a.dng", tiff(self.raw[::-1]))
        table = self.root / "table.json"
        table.write_text(json.dumps({"converter": "19_0", "about": "x", "files": {}}), encoding="utf-8")
        self.assertEqual(self.run_main("write", str(table), str(root))[0], 0)
        written = json.loads(table.read_text(encoding="utf-8"))
        self.assertEqual(sorted(written["files"]), ["default/a", "linear/a"])
        self.assertEqual(written["converter"], "19_0")
        self.assertEqual(self.run_main("verify", str(table), str(root), "19_0")[0], 0)
        # another converter version, a changed file, a missing file and an unlisted file are each a failure
        self.assertEqual(self.run_main("verify", str(table), str(root), "20_0")[0], 1)
        self.write("files/linear/a.dng", tiff(self.raw[::-1][:-1] + b"\xff"))
        code, out = self.run_main("verify", str(table), str(root))
        self.assertEqual(code, 1)
        self.assertIn("DIFFERS  linear/a", out)
        (root / "default" / "a.dng").unlink()
        self.assertIn("MISSING  default/a", self.run_main("verify", str(table), str(root))[1])
        self.write("files/default/zzz.dng", tiff(self.raw))
        self.assertIn("NOT IN THE TABLE  default/zzz", self.run_main("verify", str(table), str(root))[1])


class CommittedTableTest(unittest.TestCase):
    def test_the_table_covers_every_input_in_both_option_sets(self) -> None:
        table = json.loads((HERE / "pixel-hashes.json").read_text(encoding="utf-8"))
        ids = []
        for name in ("inputs-layouts.json", "inputs-four-colour.json"):
            ids += [i["id"] for i in json.loads((HERE / name).read_text(encoding="utf-8"))["inputs"]]
        self.assertEqual(len(ids), len(set(ids)), "the two inputs files share an id")
        self.assertEqual(sorted(table["files"]), sorted(f"{s}/{i}" for s in ("default", "linear") for i in ids))
        self.assertEqual(table["converter"], "19_0")
        for key, value in table["files"].items():
            self.assertRegex(value, r"^[0-9a-f]{64}$", key)
        self.assertEqual(len(set(table["files"].values())), len(table["files"]), "two files with one hash")

    def test_the_inputs_are_cc0(self) -> None:
        for name in ("inputs-layouts.json", "inputs-four-colour.json"):
            for entry in json.loads((HERE / name).read_text(encoding="utf-8"))["inputs"]:
                self.assertEqual(entry["license"], "CC0 1.0", entry["id"])
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
