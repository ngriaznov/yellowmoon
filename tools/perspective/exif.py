"""The 35 mm focal length of a Fujifilm RAF, as `docs/40-perspective.md` section 2.2 orders it.

The EXIF block is that of the JPEG the RAF embeds. Only the tags the section names are read.
"""

from __future__ import annotations

import math
import struct

DIAGONAL_35MM = 43.27
EXIF_IFD, FOCAL, FOCAL_35, PIXEL_X, PIXEL_Y, RES_X, RES_Y, RES_UNIT = 0x8769, 0x920A, 0xA405, 0xA002, 0xA003, 0xA20E, 0xA20F, 0xA210
SIZES = {3: ("H", 2), 4: ("I", 4), 5: ("II", 8)}
UNIT_MM = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}


def _tags(tiff: bytes) -> dict:
    order = "<" if tiff[:2] == b"II" else ">"
    u16 = lambda at: struct.unpack_from(order + "H", tiff, at)[0]  # noqa: E731
    u32 = lambda at: struct.unpack_from(order + "I", tiff, at)[0]  # noqa: E731
    found: dict = {}
    todo = [u32(4)]
    while todo:
        at = todo.pop()
        for i in range(u16(at)):
            entry = at + 2 + 12 * i
            tag, kind = u16(entry), u16(entry + 2)
            if kind not in SIZES:
                continue
            fmt, size = SIZES[kind]
            where = entry + 8 if size * u32(entry + 4) <= 4 else u32(entry + 8)
            value = struct.unpack_from(order + fmt, tiff, where)
            found[tag] = value[0] / value[1] if kind == 5 else value[0]
            if tag == EXIF_IFD:
                todo.append(value[0])
    return found


def raf_f35(path) -> float:
    with open(path, "rb") as fh:
        head = fh.read(92)
        start, length = struct.unpack(">II", head[84:92])
        fh.seek(start)
        jpeg = fh.read(length)
    at = jpeg.index(b"Exif\0\0") + 6
    return f35_of(_tags(jpeg[at:]))


def f35_of(tags: dict) -> float:
    """``FocalLengthIn35mmFilm``; else the focal length times the crop factor of the sensor's size as the
    file states it; else 35 mm. A value outside 4 to 4000 mm counts as not there."""
    ok = lambda v: 4 <= v <= 4000  # noqa: E731
    if ok(tags.get(FOCAL_35, 0)):
        return float(tags[FOCAL_35])
    focal, unit = tags.get(FOCAL), UNIT_MM.get(tags.get(RES_UNIT))
    keys = (PIXEL_X, PIXEL_Y, RES_X, RES_Y)
    if focal and unit and all(tags.get(k) for k in keys):
        px, py, rx, ry = (tags[k] for k in keys)
        diagonal = math.hypot(px / rx * unit, py / ry * unit)
        if abs(rx / ry - 1) <= 0.05 and 4 <= diagonal <= 75 and ok(focal * DIAGONAL_35MM / diagonal):
            return focal * DIAGONAL_35MM / diagonal
    return 35.0
