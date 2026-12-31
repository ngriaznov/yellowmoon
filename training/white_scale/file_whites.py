"""The whites that Fujifilm cameras state in their RAFs, per model: ``data/cameras/fujifilm-whites.json``.

    python3 -m training.white_scale.file_whites --write DIR...   # read every *.RAF in DIR... and write the table
    python3 -m training.white_scale.file_whites --check DIR...   # recompute and compare with the committed table

A converter's DNG does not keep tag ``0xF00C`` of the RAF (the camera's white for a tungsten and a daylight
illuminant), so ``ym-profiles::file_white`` takes it from this table for a DNG of a model listed here
(``docs/39-fuji-raf.md`` section 3.1). The values are the camera's own numbers, read from CC0 RAFs of
raw.pixls.us. The files are never committed: ``tools/fetch/raf-samples.sh`` and the lists
``tools/dng-convert/inputs-fuji*.json`` fetch some of them under the names the table gives; a name ending in
``__`` and eight hex digits is the model with the start of the file's raw.pixls.us SHA-256. A header-only copy
(RAF header, tag block and the start of the sensor section) is enough.

A model normally states one set of values in every file. When it does not, the sets must follow the firmware
(bytes 60 to 63 of the RAF header; some bodies, the X-A3 and X-A10, have no digits there, and their files state
no firmware): the set of most files is the base and each other set starts at the lowest
firmware that stated it, above every firmware of the base. Anything else stops the script.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from training.common import jsonfmt, paths

TABLE_JSON = paths.CAMERAS_DIR / "fujifilm-whites.json"

TAG_SUB_IFD = 0xF000
TAG_WHITES = 0xF00C
#: The illuminant codes of the two whites, at the fourth and eighth value.
CODES = (17, 21)
#: How much of the sensor section tells two shots apart.
CFA_HEAD = 32768


@dataclass(frozen=True)
class Shot:
    """What one RAF says, with a digest that is the same for copies of the same shot."""

    name: str
    model: str
    firmware: str
    values: tuple[int, ...]
    digest: str


def _ifd_entry(section: bytes, offset: int, wanted: int) -> tuple[int, int, int] | None:
    """``(type, count, offset of the value field)`` of a tag of a little-endian TIFF directory."""
    (count,) = struct.unpack_from("<H", section, offset)
    for i in range(count):
        at = offset + 2 + 12 * i
        tag, kind, n = struct.unpack_from("<HHI", section, at)
        if tag == wanted:
            return kind, n, at + 8
    return None


def read_shot(name: str, data: bytes) -> Shot | None:
    """The whites of a RAF, or ``None`` for a file that is no RAF, is cut short or has no usable tag."""
    if not data.startswith(b"FUJIFILMCCD-RAW "):
        return None
    try:
        model = data[28:60].split(b"\0")[0].decode("ascii")
        firmware = data[60:64].decode("ascii", "replace")
        _, _, tags_at, tags_len, cfa_at, cfa_len = struct.unpack_from(">6I", data, 84)
        section = data[cfa_at : cfa_at + cfa_len]
        (first,) = struct.unpack_from("<I", section, 4)
        pointer = _ifd_entry(section, first, TAG_SUB_IFD)
        if pointer is None:
            return None
        (sub,) = struct.unpack_from("<I", section, pointer[2])
        entry = _ifd_entry(section, sub, TAG_WHITES)
        if entry is None or entry[:2] != (4, 8):
            return None
        (at,) = struct.unpack_from("<I", section, entry[2])
        values = struct.unpack_from("<8I", section, at)
    except (struct.error, UnicodeDecodeError):
        return None
    if (values[3], values[7]) != CODES or 0 in values or not model:
        return None
    if not firmware.isdigit():
        firmware = ""
    identity = data[tags_at : tags_at + tags_len] + section[:CFA_HEAD]
    return Shot(name, model, firmware, values, hashlib.sha256(identity).hexdigest())


def build_models(shots: list[Shot]) -> list[dict]:
    """The rows of the table: one per model, and one more per later firmware that states other values.

    Raises ``ValueError`` for a model whose sets do not follow the firmware.
    """
    by_model: dict[str, dict[str, Shot]] = defaultdict(dict)
    # The first name in order stands for copies of the same shot.
    for shot in sorted(shots, key=lambda s: s.name):
        by_model[shot.model].setdefault(shot.digest, shot)
    rows = []
    for model in sorted(by_model):
        sets: dict[tuple[int, ...], list[Shot]] = defaultdict(list)
        for shot in by_model[model].values():
            sets[shot.values].append(shot)
        ordered = sorted(sets.values(), key=lambda group: (-len(group), min(s.firmware for s in group)))
        base = ordered[0]
        newest_base = max(s.firmware for s in base)
        later = sorted(ordered[1:], key=lambda group: min(s.firmware for s in group))
        previous = newest_base
        for group in later:
            if min(s.firmware for s in group) <= previous:
                raise ValueError(f"{model}: different whites that the firmware does not tell apart")
            previous = max(s.firmware for s in group)
        for group in [base, *later]:
            row: dict = {"model": model}
            if group is not base:
                row["from_firmware"] = min(s.firmware for s in group)
            row["tag"] = list(group[0].values)
            row["firmware"] = sorted({s.firmware for s in group if s.firmware})
            row["count"] = len(group)
            row["files"] = sorted(s.name for s in group)
            rows.append(row)
    return rows


def table(rows: list[dict]) -> dict:
    """The whole file."""
    return {
        "source": "Tag 0xF00C of the cameras' own RAFs: CC0 samples of raw.pixls.us. Built by "
        "training/white_scale/file_whites.py, which says how the file names identify them.",
        "models": rows,
    }


def read_folders(folders: list[Path]) -> list[Shot]:
    """Every usable ``*.RAF`` of the folders."""
    shots = []
    for folder in folders:
        for path in sorted(folder.glob("*.RAF")):
            shot = read_shot(path.name, path.read_bytes())
            if shot is None:
                print(f"no whites: {path}", file=sys.stderr)
            else:
                shots.append(shot)
    return shots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args(argv)
    shots = read_folders(args.folders)
    if not shots:
        print("no RAF with whites found", file=sys.stderr)
        return 1
    text = jsonfmt.dumps(table(build_models(shots)))
    if args.write:
        TABLE_JSON.write_text(text, encoding="utf-8")
    elif TABLE_JSON.read_text(encoding="utf-8") != text:
        print(f"{TABLE_JSON} differs from what these files give", file=sys.stderr)
        return 1
    print(f"{len({s.model for s in shots})} models, {len({s.digest for s in shots})} shots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
