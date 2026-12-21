#!/usr/bin/env python3
"""The pixel hash of a DNG: SHA-256 over the stored image bytes of its main raw IFD (Python standard library only).

    python3 -I tools/dng-convert/pixel_hash.py hash FILE...             print "<sha256>  <file>" per file
    python3 -I tools/dng-convert/pixel_hash.py write TABLE ROOT         make the table from ROOT/<set>/<id>.dng
    python3 -I tools/dng-convert/pixel_hash.py verify TABLE ROOT [VERSION]
                                                                        check every file of the table under ROOT, and that the
                                                                        table is for the converter VERSION (exit 1 on a difference)

Why: Adobe DNG Converter's output differs from run to run in about 120 bytes of metadata near the start of the file (time stamps and
identifiers), so the hash of the whole file cannot pin it. The image data of a run is identical to the next one's. The main raw IFD is
the IFD (IFD0 or a SubIFD, found through tag 330 and followed through the chain of next-IFD offsets) whose PhotometricInterpretation
is 32803 (CFA) or 34892 (LinearRaw) and whose NewSubfileType is 0 (or absent), the largest if several; the hash covers the bytes of
its strips (StripOffsets, StripByteCounts) or tiles (TileOffsets, TileByteCounts) in the order the tags list them. The hash is of the
bytes as stored (compressed). It is a fingerprint of the file's image data, not a number about colour.

The table is ``{"converter": "19_0", "files": {"<set>/<id>": "<sha256>", ...}}``. Exit codes: 0 ok, 1 a file differs or is missing,
2 usage error or a file that is not a TIFF with a raw IFD.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
RAW_PHOTOMETRIC = (32803, 34892)


class NotRawError(Exception):
    """The file has no raw IFD this tool can read."""


class Reader:
    """A TIFF or BigTIFF file read with the standard library."""

    def __init__(self, handle) -> None:
        self.f = handle
        head = handle.read(16)
        if head[:2] == b"II":
            self.e = "<"
        elif head[:2] == b"MM":
            self.e = ">"
        else:
            raise NotRawError("not a TIFF file")
        magic = struct.unpack(self.e + "H", head[2:4])[0]
        if magic == 42:
            self.big = False
            self.first = struct.unpack(self.e + "I", head[4:8])[0]
        elif magic == 43:
            self.big = True
            self.first = struct.unpack(self.e + "Q", head[8:16])[0]
        else:
            raise NotRawError("not a TIFF file")

    def read_at(self, offset: int, count: int) -> bytes:
        self.f.seek(offset)
        return self.f.read(count)

    def ifd(self, offset: int) -> Tuple[Dict[int, List[int]], int]:
        """The numeric tags of the IFD at ``offset`` and the offset of the next IFD."""
        e = self.e
        if self.big:
            n = struct.unpack(e + "Q", self.read_at(offset, 8))[0]
            size, base, off_fmt, off_len = 20, offset + 8, "Q", 8
        else:
            n = struct.unpack(e + "H", self.read_at(offset, 2))[0]
            size, base, off_fmt, off_len = 12, offset + 2, "I", 4
        if n > 4096:
            raise NotRawError("an IFD with too many entries")
        body = self.read_at(base, n * size + off_len)
        tags: Dict[int, List[int]] = {}
        for i in range(n):
            entry = body[i * size : (i + 1) * size]
            tag, typ = struct.unpack(e + "HH", entry[:4])
            if self.big:
                count = struct.unpack(e + "Q", entry[4:12])[0]
                value = entry[12:20]
                inline = 8
            else:
                count = struct.unpack(e + "I", entry[4:8])[0]
                value = entry[8:12]
                inline = 4
            width = TYPE_SIZE.get(typ)
            if width is None or typ in (2, 5, 10, 12) or count > 1 << 24:
                continue
            if width * count > inline:
                pointer = struct.unpack(e + off_fmt, value[:off_len])[0]
                value = self.read_at(pointer, width * count)
            code = {1: "B", 3: "H", 4: "I", 6: "b", 7: "B", 8: "h", 9: "i", 13: "I", 16: "Q", 17: "q", 18: "Q"}.get(typ)
            if code is None or len(value) < width * count:
                continue
            tags[tag] = list(struct.unpack(e + code * count, value[: width * count]))
        nxt = struct.unpack(e + off_fmt, body[n * size : n * size + off_len])[0]
        return tags, nxt


def main_raw_ifd(reader: Reader) -> Dict[int, List[int]]:
    """The tags of the main raw IFD: full resolution, CFA or LinearRaw, the largest."""
    found: List[Dict[int, List[int]]] = []
    seen = set()
    todo = [reader.first]
    while todo and len(seen) < 64:
        offset = todo.pop()
        while offset and offset not in seen and len(seen) < 64:
            seen.add(offset)
            tags, offset = reader.ifd(offset)
            todo.extend(tags.get(330, []))
            if tags.get(262, [0])[0] in RAW_PHOTOMETRIC and tags.get(254, [0])[0] == 0:
                found.append(tags)
    if not found:
        raise NotRawError("no full-resolution raw IFD (Photometric 32803 or 34892, NewSubfileType 0)")
    return max(found, key=lambda t: t.get(256, [0])[0] * t.get(257, [0])[0])


def pixel_hash(path: Path) -> str:
    """SHA-256 (hex) over the strip or tile bytes of the main raw IFD of ``path``, in the order of the tags."""
    with path.open("rb") as handle:
        reader = Reader(handle)
        tags = main_raw_ifd(reader)
        if 324 in tags and 325 in tags:
            offsets, counts = tags[324], tags[325]
        elif 273 in tags and 279 in tags:
            offsets, counts = tags[273], tags[279]
        else:
            raise NotRawError("the raw IFD has no strips or tiles")
        if len(offsets) != len(counts) or not offsets:
            raise NotRawError("the strip or tile tables do not match")
        digest = hashlib.sha256()
        for offset, count in zip(offsets, counts):
            left = count
            handle.seek(offset)
            while left:
                block = handle.read(min(left, 1 << 20))
                if not block:
                    raise NotRawError("a strip or tile lies beyond the end of the file")
                digest.update(block)
                left -= len(block)
        return digest.hexdigest()


def keys_of(root: Path) -> List[str]:
    """``<set>/<id>`` of every ``root/<set>/<id>.dng``."""
    return sorted(f"{p.parent.name}/{p.stem}" for p in root.glob("*/*.dng"))


def load(table_path: Path) -> Dict:
    table = json.loads(table_path.read_text(encoding="utf-8"))
    if not isinstance(table.get("files"), dict):
        raise SystemExit(f"error: {table_path} has no files table")
    return table


def verify(table_path: Path, root: Path, converter: str = "") -> int:
    """Checks every file of the table under ``root``; reports files under ``root`` that the table does not list. With
    ``converter``, also that the table was made for that converter version."""
    table = load(table_path)
    bad = 0
    if converter and table.get("converter") != converter:
        print(f"DIFFERS  the table is for converter {table.get('converter')!r}, the files were made by {converter!r}")
        bad += 1
    for key, want in sorted(table["files"].items()):
        path = root / f"{key}.dng"
        if not path.is_file():
            print(f"MISSING  {key}")
            bad += 1
            continue
        try:
            got = pixel_hash(path)
        except NotRawError as error:
            print(f"UNREADABLE  {key}: {error}")
            bad += 1
            continue
        if got != want:
            print(f"DIFFERS  {key}: {got} (table {want})")
            bad += 1
        else:
            print(f"ok       {key}")
    extra = [k for k in keys_of(root) if k not in table["files"]]
    for key in extra:
        print(f"NOT IN THE TABLE  {key}")
    print(f"{len(table['files'])} files in the table, {bad} differences" + (f", {len(extra)} not listed" if extra else ""))
    return 1 if bad or extra else 0


def main(argv: List[str]) -> int:
    if len(argv) >= 2 and argv[0] == "hash":
        code = 0
        for name in argv[1:]:
            try:
                print(f"{pixel_hash(Path(name))}  {name}")
            except (NotRawError, OSError) as error:
                print(f"error: {name}: {error}", file=sys.stderr)
                code = 2
        return code
    if len(argv) == 3 and argv[0] == "write":
        table_path, root = Path(argv[1]), Path(argv[2])
        old = json.loads(table_path.read_text(encoding="utf-8")) if table_path.is_file() else {}
        files = {key: pixel_hash(root / f"{key}.dng") for key in keys_of(root)}
        out = {k: v for k, v in old.items() if k != "files"}
        out["files"] = files
        table_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(files)} hashes to {table_path}")
        return 0
    if len(argv) in (3, 4) and argv[0] == "verify":
        return verify(Path(argv[1]), Path(argv[2]), argv[3] if len(argv) == 4 else "")
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
