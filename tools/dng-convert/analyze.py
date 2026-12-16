#!/usr/bin/env python3
"""Report what a converter-made DNG keeps of a Sony ARW (docs/38 s4, research/dng-converter-files-2026-12-16.md).

    python3 -I analyze.py --dng-root OUT --arw-dir ARWS --out results

Needs ExifTool on PATH. Standard library otherwise. Test tooling only: nothing here ships.
Matrix values are never written: only whether a tag is present. Tags that are small scalars of the
file's own (levels, illuminant codes, BaselineExposure) are written.
"""
import argparse, json, struct, subprocess, sys
from pathlib import Path

PRESENCE_ONLY = {"ColorMatrix1", "ColorMatrix2", "ForwardMatrix1", "ForwardMatrix2", "CameraCalibration1",
                 "CameraCalibration2", "AsShotNeutral", "AsShotWhiteXY", "AnalogBalance", "ProfileHueSatMap",
                 "ProfileHueSatMapData1", "ProfileHueSatMapData2", "ProfileLookTableData", "ProfileToneCurve",
                 "NoiseProfile", "LinearizationTable", "OriginalRawFileData", "OriginalRawFileDigest",
                 "OriginalRawFileName", "DNGPrivateData", "ProfileGainTableMap", "ProfileGainTableMap2"}
VALUE_TAGS = ["Make", "Model", "UniqueCameraModel", "LocalizedCameraModel", "DNGVersion", "DNGBackwardVersion",
              "NewSubFileType", "SubfileType", "ImageWidth", "ImageHeight", "ImageLength", "PhotometricInterpretation",
              "Compression", "BitsPerSample", "SamplesPerPixel", "SampleFormat", "CFARepeatPatternDim", "CFAPattern",
              "CFAPattern2", "CFALayout", "CFAPlaneColor", "ActiveArea", "DefaultCropOrigin", "DefaultCropSize",
              "DefaultScale", "BestQualityScale", "BlackLevel", "BlackLevelRepeatDim", "WhiteLevel",
              "CalibrationIlluminant1", "CalibrationIlluminant2", "BaselineExposure", "BaselineNoise",
              "BaselineSharpness", "LinearResponseLimit", "TileWidth", "TileLength", "RowsPerStrip", "Orientation",
              "PreviewColorSpace", "LensModel", "LensInfo", "ISO", "ExposureTime", "FNumber", "FocalLength",
              "ProfileName", "ProfileEmbedPolicy", "RawDataUniqueID", "ColorimetricReference"]
OPCODE_NAMES = {1: "WarpRectilinear", 2: "WarpFisheye", 3: "FixVignetteRadial", 4: "FixBadPixelsConstant",
                5: "FixBadPixelsList", 6: "TrimBounds", 7: "MapTable", 8: "MapPolynomial", 9: "GainMap",
                10: "DeltaPerRow", 11: "DeltaPerColumn", 12: "ScalePerRow", 13: "ScalePerColumn",
                14: "WarpRectilinear2"}
# What the ARW path reads from the maker note (crates/ym-raw/src/makernote.rs): 0xB001 model id, 0x9405/0x9416
# enciphered ISO tables, 0x2027/0x204A focus location, and the SR2 private data (IFD0 0xC634 in an ARW).
NEEDED = {0xB001: "SonyModelID", 0x9405: "tag9405", 0x9416: "tag9416", 0x2027: "FocusLocation", 0x204A: "FocusLocation2",
          0x2010: "tag2010", 0x9050: "tag9050", 0x9400: "tag9400"}


def tiff_ifd0_tag(path, tag):
    """The raw bytes of one IFD0 tag, read with our own minimal walker (classic TIFF only)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head[:2] not in (b"II", b"MM"):
            return b""
        e = "<" if head[:2] == b"II" else ">"
        if struct.unpack(e + "H", head[2:4])[0] != 42:
            return b""
        off = struct.unpack(e + "I", head[4:8])[0]
        f.seek(off)
        n = struct.unpack(e + "H", f.read(2))[0]
        sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
        for _ in range(n):
            t, typ, cnt, val = struct.unpack(e + "HHI4s", f.read(12))
            if t != tag:
                continue
            total = sizes.get(typ, 1) * cnt
            if total <= 4:
                return val[:total]
            pos = struct.unpack(e + "I", val)[0]
            f.seek(pos)
            return f.read(total)
    return b""


def exiftool_json(path):
    r = subprocess.run(["exiftool", "-j", "-n", "-a", "-G1", "-u", str(path)], capture_output=True)
    try:
        return json.loads(r.stdout)[0]
    except Exception:
        return {"_error": r.stderr.decode("utf-8", "replace")[:300]}


def exiftool_bytes(path, tag):
    r = subprocess.run(["exiftool", "-b", "-n", f"-{tag}", str(path)], capture_output=True)
    return r.stdout


def short(d, names):
    """First value per wanted tag name, with the group it came from, and every group that has it."""
    out = {}
    for k, v in d.items():
        grp, _, name = k.partition(":")
        if name in names:
            out.setdefault(name, []).append({"group": grp, "value": v})
    return out


def opcodes(blob):
    if len(blob) < 4:
        return None
    n = struct.unpack(">I", blob[:4])[0]
    pos, found = 4, []
    for _ in range(min(n, 200)):
        if pos + 16 > len(blob):
            return {"error": "truncated", "found": found}
        oid, ver, flags, size = struct.unpack(">IIII", blob[pos:pos + 16])
        found.append({"id": oid, "name": OPCODE_NAMES.get(oid, "unknown"), "optional": bool(flags & 1),
                      "preview_skip": bool(flags & 2), "bytes": size})
        pos += 16 + size
    return {"count": n, "opcodes": found}


def parse_ifd(buf, base_off, little):
    """Parse a maker-note IFD that starts at `buf[0]` or after a 12-byte "SONY DSC" header. `base_off` is the
    offset the note had in the original file. Returns (header_len, entries, problems)."""
    e = "<" if little else ">"
    hdr = 12 if buf[:8] == b"SONY DSC" or buf[:8] == b"SONY CAM" or buf[:8] == b"SONY MOBI" else 0
    problems = []
    if len(buf) < hdr + 2:
        return hdr, [], ["too short"]
    n = struct.unpack(e + "H", buf[hdr:hdr + 2])[0]
    entries = []
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
    for i in range(min(n, 4096)):
        p = hdr + 2 + 12 * i
        if p + 12 > len(buf):
            problems.append("entry table runs past the block")
            break
        tag, typ, cnt = struct.unpack(e + "HHI", buf[p:p + 8])
        total = sizes.get(typ, 1) * cnt
        inline = total <= 4
        raw = buf[p + 8:p + 12]
        off = None
        ok = True
        if not inline:
            off = struct.unpack(e + "I", raw)[0]
            # Offsets in a Sony note are relative to the original file's TIFF header; the Adobe block is the
            # note alone, so the position in the block is off - base_off (minus nothing for the header).
            rel = off - base_off
            ok = 0 <= rel and rel + total <= len(buf)
            if not ok:
                problems.append(f"tag 0x{tag:04X} data at {off} (block position {rel}) outside the {len(buf)} byte block")
        val = None
        if inline and typ == 3 and cnt >= 1:
            val = struct.unpack(e + "H", raw[:2])[0]
        entries.append({"tag": tag, "type": typ, "count": cnt, "inline": inline, "in_block": ok, "value": val})
    return hdr, entries, problems


def private_data(blob):
    """The Adobe private block: "Adobe\\0", then sub-blocks of 4-char name, 4-byte big-endian length, data."""
    res = {"present": bool(blob), "bytes": len(blob), "adobe_header": blob[:6] == b"Adobe\0", "blocks": []}
    if not res["adobe_header"]:
        res["head"] = blob[:16].hex()
        return res, None
    pos, makn = 6, None
    while pos + 8 <= len(blob):
        name = blob[pos:pos + 4].decode("latin-1")
        ln = struct.unpack(">I", blob[pos + 4:pos + 8])[0]
        end = pos + 8 + ln
        info = {"name": name, "length": ln, "within_block": end <= len(blob)}
        if end > len(blob):
            res["blocks"].append(info)
            break
        data = blob[pos + 8:end]
        if name == "MakN" and len(data) >= 6:
            bo = data[:2].decode("latin-1")
            little = bo == "II"
            orig = struct.unpack(">I", data[2:6])[0]  # big-endian whatever the byte-order mark says
            info.update({"byte_order": bo, "original_offset": orig})
            makn = (data[6:], orig, little)
        res["blocks"].append(info)
        pos = end
        # Some writers pad a block to an even length; accept a pad byte when the next name only parses after it.
        if pos + 8 <= len(blob) and not blob[pos:pos + 4].isalnum() and blob[pos + 1:pos + 5].isalnum():
            pos += 1
    return res, makn


def raw_group(d):
    """The ExifTool group (IFD0, SubIFD, SubIFD1 ...) of the full-resolution raw image: SubfileType 0, the largest."""
    best, area = None, -1
    groups = {k.partition(":")[0] for k in d}
    for g in groups:
        if not (g == "IFD0" or g.startswith("SubIFD")):
            continue
        w, h = d.get(g + ":ImageWidth"), d.get(g + ":ImageHeight")
        st = d.get(g + ":SubfileType", d.get(g + ":NewSubfileType", 0))
        if isinstance(w, int) and isinstance(h, int) and st == 0 and w * h > area:
            best, area = g, w * h
    return best


def warp_rectilinear(blob):
    """Decode the first WarpRectilinear (id 1) of an opcode list: per plane (kr0..kr3, kt0, kt1) and the centre."""
    n = struct.unpack(">I", blob[:4])[0]
    pos = 4
    for _ in range(min(n, 200)):
        oid, ver, flags, size = struct.unpack(">IIII", blob[pos:pos + 16])
        if oid == 1:
            data = blob[pos + 16:pos + 16 + size]
            planes = struct.unpack(">I", data[:4])[0]
            vals = struct.unpack(">" + "d" * (planes * 6 + 2), data[4:4 + 8 * (planes * 6 + 2)])
            return [vals[6 * i:6 * i + 6] for i in range(planes)], vals[-2:]
        pos += 16 + size
    return None


def sony_tables(d):
    def ints(name):
        v = d.get("Sony:" + name)
        return [int(x) for x in str(v).split()] if v is not None else None
    return ints("DistortionCorrParams"), ints("ChromaticAberrationCorrParams"), ints("VignettingCorrParams")


def compare_warp(blob, d):
    """Does the converter's WarpRectilinear follow Sony's own distortion and CA tables? Reports max differences
    of the radial factor at the knot radii (r = (i + 0.5) / (n - 1), half-diagonal = 1); no table values are stored."""
    w = warp_rectilinear(blob)
    dist, ca, vig = sony_tables(d)
    if not w or not dist:
        return None
    planes, centre = w
    n = len(dist)
    rs = [(i + 0.5) / (n - 1) for i in range(n)]
    f = lambda p, r: p[0] + p[1] * r ** 2 + p[2] * r ** 4 + p[3] * r ** 6
    out = {"planes": len(planes), "centre_normalised": [round(centre[0], 4), round(centre[1], 4)],
           "tangential_zero": all(abs(p[4]) + abs(p[5]) < 1e-12 for p in planes),
           "planes_identical": all(all(abs(a - b) < 1e-12 for a, b in zip(planes[0], p)) for p in planes[1:])}
    if len(planes) >= 2:
        g = planes[1]
        out["max_abs_diff_green_vs_sony_distortion"] = max(abs(f(g, r) - (dist[i] / 16384.0 + 1.0)) for i, r in enumerate(rs))
        if ca and len(ca) == 2 * n:
            red = max(abs(f(planes[0], r) / f(g, r) - (ca[i] / 2097152.0 + 1.0)) for i, r in enumerate(rs))
            blue = max(abs(f(planes[2], r) / f(g, r) - (ca[n + i] / 2097152.0 + 1.0)) for i, r in enumerate(rs)) if len(planes) > 2 else None
            out["max_abs_diff_red_ratio_vs_sony_ca"] = red
            out["max_abs_diff_blue_ratio_vs_sony_ca"] = blue
        out["max_abs_deviation_of_red_ratio_from_1"] = max(abs(f(planes[0], r) / f(g, r) - 1.0) for r in rs)
    out["sony_knots"] = n
    return out


def analyze_dng(path, arw_tags):
    d = exiftool_json(path)
    r = {"file": path.name, "set": path.parent.name, "bytes": path.stat().st_size, "exiftool_error": d.get("_error")}
    r["tags"] = short(d, set(VALUE_TAGS))
    r["present"] = sorted({k.partition(":")[2] for k in d if k.partition(":")[2] in PRESENCE_ONLY})
    r["ifd_groups"] = sorted({k.partition(":")[0] for k in d})
    r["sony_tag_names"] = sorted({k.partition(":")[2] for k in d if k.partition(":")[0] == "Sony"})
    r["sr2_tag_names"] = sorted({k.partition(":")[2] for k in d if k.partition(":")[0].startswith("SR2")})
    r["exiftool_sony_model_id"] = d.get("Sony:SonyModelID")
    r["lens_tables_in_ifd"] = sorted({k for k in d if k.partition(":")[2] in
                                      ("VignettingCorrParams", "ChromaticAberrationCorrParams", "DistortionCorrParams",
                                       "VignettingCorrection", "DistortionCorrection", "ChromaticAberrationCorrection")})
    rg = raw_group(d)
    r["raw_group"] = rg
    r["raw"] = {k.partition(":")[2]: v for k, v in d.items() if k.partition(":")[0] == rg and
                k.partition(":")[2] in set(VALUE_TAGS) - {"Make", "Model", "UniqueCameraModel"}}
    r["raw_tag_names"] = sorted({k.partition(":")[2] for k in d if k.partition(":")[0] == rg})
    r["lens_tables_in_raw_ifd"] = [k for k in r["lens_tables_in_ifd"] if k.startswith(str(rg) + ":")]
    r["warp_vs_sony_tables"] = None
    for lst in ("OpcodeList1", "OpcodeList2", "OpcodeList3"):
        blob = exiftool_bytes(path, lst)
        r[lst] = opcodes(blob) if blob else None
        if blob and lst == "OpcodeList3":
            try:
                r["warp_vs_sony_tables"] = compare_warp(blob, d)
            except Exception as ex:  # report, do not stop
                r["warp_vs_sony_tables"] = {"error": str(ex)[:120]}
    pdata, makn = private_data(tiff_ifd0_tag(path, 0xC634))
    r["private"] = pdata
    if makn:
        note, orig, little = makn
        hdr, entries, problems = parse_ifd(note, orig, little)
        tags = {e["tag"] for e in entries}
        mid = next((e["value"] for e in entries if e["tag"] == 0xB001), None)
        r["makn"] = {"note_bytes": len(note), "header_bytes": hdr, "entries": len(entries),
                     "model_id": mid, "needed_present": {NEEDED[t]: (t in tags) for t in NEEDED},
                     "problems": problems[:6], "problem_count": len(problems)}
    else:
        r["makn"] = None
    if arw_tags is not None:
        r["sony_tags_arw"] = len(arw_tags)
        r["sony_tags_dng"] = len(r["sony_tag_names"])
        r["sony_tags_lost"] = sorted(set(arw_tags) - set(r["sony_tag_names"]))[:40]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dng-root", required=True)
    ap.add_argument("--arw-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arw_tags, arw_info = {}, {}
    for p in sorted(Path(a.arw_dir).glob("*.ARW")):
        d = exiftool_json(p)
        arw_tags[p.stem] = sorted({k.partition(":")[2] for k in d if k.partition(":")[0] == "Sony"})
        arw_info[p.stem] = {"model": d.get("IFD0:Model"), "sony_model_id": d.get("Sony:SonyModelID"),
                            "sr2_tag_names": sorted({k.partition(":")[2] for k in d if k.partition(":")[0].startswith("SR2")})[:20],
                            "private_in_ifd0": "IFD0:SR2Private" in d or "IFD0:DNGPrivateData" in d,
                            "lens_tables": sorted({k for k in d if "CorrParams" in k})}
    results = []
    for p in sorted(Path(a.dng_root).glob("*/*.dng")):
        results.append(analyze_dng(p, arw_tags.get(p.stem)))
    Path(a.out + ".json").write_text(json.dumps({"arw": arw_info, "dng": results}, indent=1))
    # Markdown summary
    L = ["| set | file | kb | photometric | compression | cfa | sony id (ours) | sony id (exiftool) | MakN | order | orig off | bad offsets | SR2 block | sony tags kept | opcodes |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def first(r, k):
        v = r.get("raw", {}).get(k)
        return v if v is not None else "-"
    for r in results:
        blocks = {b["name"]: b for b in (r["private"] or {}).get("blocks", [])}
        mk = r["makn"]
        ops = []
        for lst in ("OpcodeList1", "OpcodeList2", "OpcodeList3"):
            o = r.get(lst)
            if o and "opcodes" in o:
                ops.append(lst[-1] + ":" + ",".join(x["name"] for x in o["opcodes"]))
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {} |".format(
            r["set"], r["file"].replace(".dng", ""), r["bytes"] // 1024, first(r, "PhotometricInterpretation"),
            first(r, "Compression"), first(r, "CFAPattern2") if "CFAPattern2" in r.get("raw", {}) else first(r, "CFAPattern"),
            mk["model_id"] if mk else "-", r["exiftool_sony_model_id"], "yes" if mk else "no",
            blocks.get("MakN", {}).get("byte_order", "-"), blocks.get("MakN", {}).get("original_offset", "-"),
            mk["problem_count"] if mk else "-", "yes" if "SR2 " in blocks else "no",
            r.get("sony_tags_dng", "-"), r.get("sony_tags_arw", "-"), "; ".join(ops) or "none"))
    L += ["", "| set | file | planes | centre | tangential 0 | planes identical | green vs Sony distortion (max abs) | red ratio vs Sony CA | blue ratio vs Sony CA | red ratio deviation from 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        w = r.get("warp_vs_sony_tables")
        if w and "planes" in w:
            f = lambda x: "-" if x is None else "%.2e" % x
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["set"], r["file"].replace(".dng", ""), w["planes"], w["centre_normalised"], w["tangential_zero"], w["planes_identical"],
                f(w.get("max_abs_diff_green_vs_sony_distortion")), f(w.get("max_abs_diff_red_ratio_vs_sony_ca")),
                f(w.get("max_abs_diff_blue_ratio_vs_sony_ca")), f(w.get("max_abs_deviation_of_red_ratio_from_1"))))
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
