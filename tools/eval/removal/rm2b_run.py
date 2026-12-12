"""Runner of the full-resolution bench on raws (OR-02b). Evaluation tooling; nothing ships; nothing it writes is committed.

    python3 -I tools/eval/removal/rm2b_run.py --data testdata/removal-fullres --out <dir> [--photos a,b] [--plan small=1,medium=2,...]
                                              [--threads 2] [--no-lpips]

For each prepared photo (`rm2b_prep.py`) it cuts seeded holes of the classes of docs/37 section 9.1 into the real picture, runs Big-LaMa
(authors' code) on the 512 crop twice (the encoding `E` and the Neutral picture), and makes, for each hole, the variants of OR-02b:

    F         the content alone (E), tone-corrected and blended
    Fg        F plus the grain of section 4.3
    s32c1 ... s128c2   F plus a texture band (block 32, 64 or 128 px; cut-off c sigma / 2 with c = 1 or 2) plus the grain where smoother
    FgN       the network fed the Neutral picture, grain, as Fg
    Cdirect   the network's picture pasted at the crop's own scale (orientation), measured at the crop's scale only

and writes one JSON line per hole to `<out>/results.jsonl` and small display crops to `<out>/crops/` for the contact sheets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image
from scipy import ndimage as ndi

import rm2b_common as C
import rm2b_content as K
import rm2b_holes as HO
import rm2b_metrics as M
import rm2b_texture as T
from rm_common import bbox, dilate_disc, erode_disc

BLOCKS = (32, 64, 128)
CUTS = (1, 2)
DEFAULT_PLAN = {"small": 1, "medium": 2, "large": 1, "structure": 1, "thin": 1}
SEED = 20260612


def load_photo(data: Path, pid: str):
    """`(codes, neutral or None, meta, T^-1 table)`: the Neutral picture exists only for the photos that were rendered twice; the table
    of the others is the global one (the median of the fitted tables), since the automatic exposure is the same for every photo here."""
    codes = np.load(data / "prep" / f"{pid}.codes.npy", mmap_mode="r")
    meta = json.loads((data / "prep" / f"{pid}.json").read_text())
    npath = data / "prep" / f"{pid}.neutral.npy"
    neutral = np.load(npath, mmap_mode="r") if npath.exists() else None
    lpath = data / "prep" / f"{pid}.lut.npy"
    lut = np.load(lpath) if lpath.exists() else None
    if lut is None:
        luts = [np.load(q) for q in sorted((data / "prep").glob("*.lut.npy"))]
        if not luts:
            raise RuntimeError("no fitted tone table yet: render at least one photo with --neutral")
        lut = np.median(np.stack(luts), axis=0).astype(np.float32)
    return codes, neutral, meta, lut


def read_codes(codes, y0, y1, x0, x1) -> np.ndarray:
    return C.u16_to_codes(np.asarray(codes[y0:y1, x0:x1]))


def regions_for(reg: T.ApplyRegion) -> dict:
    H, Hd = reg.hole.H, reg.hole.Hd
    diam = 2.0 * np.sqrt(H.sum() / np.pi)
    width = max(8.0, 0.1 * diam)
    ring_w = width
    inner = erode_disc(H, 2.0)
    if not inner.any():
        inner = H
    d_h = ndi.distance_transform_edt(~H)
    rim = (d_h <= width) & ~H
    d_hd = ndi.distance_transform_edt(~Hd)
    ring = (d_hd <= ring_w) & ~Hd
    seam = ((d_h <= 2) & ~erode_disc(H, 2.0)) | ((d_hd <= 2) & ~erode_disc(Hd, 2.0))
    return {"H": H, "Hd": Hd, "inner": inner, "rim": rim, "ring": ring, "seam": seam, "width": width}


def cdirect_at_crop_scale(reg, F_win, img, fwd, lp, sigma, long_edge) -> dict | None:
    """The original C-direct of OR-02 at the crop's own scale: both pictures reduced by `k = round(sigma)`, the content pasted in with the
    tone correction (`rm_fill.apply_direct`), hole LPIPS against the reduced original."""
    from rm_fill import apply_direct, make_hole

    k = max(1, int(round(sigma)))
    if k <= 1 or lp is None:
        return None
    h, w = img.shape[:2]
    hh, ww = h // k * k, w // k * k
    imgk = C.area_down(img[:hh, :ww], k)
    Hk = C.area_down(reg.hole.H[:hh, :ww, None].astype(np.float32), k)[..., 0] > 0.5
    if not Hk.any():
        return None
    hole_k = make_hole(Hk, max(8, long_edge // k))
    out, _ = apply_direct(imgk.astype(np.float64), hole_k, C.area_down(F_win[:hh, :ww], k).astype(np.float64))
    o8, r8 = M.to_display8(out.astype(np.float32), fwd), M.to_display8(imgk, fwd)
    return {"k": k, "lpips_crop": M.lpips_over(lp, o8, r8, Hk), "hole_px": int(Hk.sum())}


def roundtrip_stats(codes, ev: float) -> dict:
    """`E^-1(E(v))` on a real picture (a 1500 x 1500 window from the middle): the float round trip and the one through an 8-bit
    `E` picture, in stops (0.0648 codes), over the pixels `E` keeps (all channels non-negative in Rec.709 before the clip)."""
    h, w = codes.shape[:2]
    y0, x0 = max(0, h // 2 - 750), max(0, w // 2 - 750)
    v = read_codes(codes, y0, min(h, y0 + 1500), x0, min(w, x0 + 1500))
    lin = C.logc4_decode(v.astype(np.float64)) * 2.0**ev
    rgb = lin @ C.AWG4_TO_REC709.T
    ok = (rgb >= 0).all(axis=2)
    e = C.encode_E(v, ev)
    back = C.decode_E(e, ev)
    q = np.rint(e * 255.0) / 255.0
    back8 = C.decode_E(q.astype(np.float32), ev)
    d, d8 = np.abs(back - v)[ok] / 0.0648, np.abs(back8 - v)[ok] / 0.0648
    sat = (e > 0.985).any(axis=2)
    return {"ev": ev, "kept_frac": float(ok.mean()), "clip_neg_frac": float(1 - ok.mean()), "float_max_stops": float(d.max()), "float_p99_stops": float(np.percentile(d, 99)),
            "u8_median_stops": float(np.median(d8)), "u8_p99_stops": float(np.percentile(d8, 99)), "u8_max_stops": float(d8.max()), "above_0985_frac": float(sat.mean()),
            "median_E": float(np.median(e)), "median_code": float(np.median(v))}


def save_crops(out_dir: Path, name: str, variants: dict[str, np.ndarray], fwd, reg: T.ApplyRegion, size: int = 640) -> None:
    """Two 640 px display crops at 100 %: round the hole's centre and round the point of its contour farthest to the right."""
    H = reg.hole.H
    ys, xs = np.nonzero(H)
    cy, cx = int(ys.mean()), int(xs.mean())
    j = np.argmax(xs)
    ey, ex = int(ys[j]), int(xs[j]) - 20
    for tag, (yc, xc) in (("c", (cy, cx)), ("e", (ey, ex))):
        y0 = int(np.clip(yc - size // 2, 0, max(0, H.shape[0] - size)))
        x0 = int(np.clip(xc - size // 2, 0, max(0, H.shape[1] - size)))
        for vname, pic in variants.items():
            d8 = M.to_display8(pic[y0 : y0 + size, x0 : x0 + size], fwd)
            Image.fromarray(d8).save(out_dir / f"{name}.{tag}.{vname}.png", compress_level=3)
        m = H[y0 : y0 + size, x0 : x0 + size]
        np.save(out_dir / f"{name}.{tag}.mask.npy", np.packbits(m))
        (out_dir / f"{name}.{tag}.json").write_text(json.dumps({"y0": y0, "x0": x0, "shape": list(m.shape)}))


def run_hole(spec: HO.HoleSpec, pid: str, codes, neutral, meta, lut, lama: K.Lama, lp, torch, out_dir: Path, fwd, long_edge: int, primary: str = "E0") -> dict:
    t_hole = time.perf_counter()
    h_img, w_img = codes.shape[:2]
    # the working region: the mark grown by the edge band, the rim band and a margin
    margin = int(0.012 * long_edge) + 16
    by0, by1, bx0, bx1 = spec.box()
    ry0, rx0 = max(0, by0 - margin), max(0, bx0 - margin)
    ry1, rx1 = min(h_img, by1 + margin), min(w_img, bx1 + margin)
    H_win = np.zeros((ry1 - ry0, rx1 - rx0), bool)
    H_win[by0 - ry0 : by1 - ry0, bx0 - rx0 : bx1 - rx0] = spec.mask
    img = read_codes(codes, ry0, ry1, rx0, rx1)
    reg = T.make_region(img, H_win, (ry0, rx0), long_edge)
    Hd = reg.hole.Hd
    hy0, hy1, hx0, hx1 = bbox(Hd)
    crop = K.crop_for((ry0 + hy0, ry0 + hy1, rx0 + hx0, rx0 + hx1), (h_img, w_img))
    sigma = crop.sigma
    rec: dict = {"id": spec.id, "photo": pid, "cls": spec.cls, "area_px": spec.area, "area_frac": spec.area / (h_img * w_img),
                 "box": [by0, by1, bx0, bx1], "crop": [crop.y0, crop.x0, crop.side], "sigma": sigma, "meta": spec.meta, "variants": {}}
    seed = zlib.crc32(f"{pid}/{spec.id}".encode()) ^ SEED

    # the network: E at exposure 0 (the spec), E with the photo's automatic exposure, and the Neutral picture where it was rendered
    hd_crop_mask = K.mask_512(Hd, crop, (ry0, rx0), torch)
    rd = lambda a, b, c, d: read_codes(codes, a, b, c, d)  # noqa: E731
    ev_auto = float(meta.get("auto_ev") or 0.0)
    routes: dict[str, np.ndarray] = {}
    c512: dict[str, np.ndarray] = {}
    pic = K.crop_picture_E(rd, crop, torch, 0.0)
    c512["E0"] = lama.fill(pic, hd_crop_mask)
    routes["E0"] = K.content_codes_E(c512["E0"], 0.0)
    pic = K.crop_picture_E(rd, crop, torch, ev_auto)
    c512["Eg"] = lama.fill(pic, hd_crop_mask)
    routes["Eg"] = K.content_codes_E(c512["Eg"], ev_auto)
    if neutral is not None:
        picN = K.crop_picture_neutral(neutral, crop, torch)
        c512["N"] = lama.fill(picN, hd_crop_mask)
        routes["N"] = K.content_codes_neutral(c512["N"], lut)
    rec["lama_s"] = lama.seconds[-len(routes):]
    rec["ev_auto"] = ev_auto
    Fr = {k: K.sample_F(v, crop, ry0, ry1, rx0, rx1) for k, v in routes.items()}
    dl = {k: T.tone_delta(reg, v) for k, v in Fr.items()}
    FE, dE = Fr[primary], dl[primary]

    R = regions_for(reg)
    cache: dict = {}
    pics: dict[str, np.ndarray] = {}

    def add(name, pic, info=None, lattice=None):
        t = time.perf_counter()
        m = M.evaluate(pic, img, R, fwd, lp, sigma, lattice, cache) if lp is not None else {}
        m["eval_s"] = time.perf_counter() - t
        if info:
            m["grain"] = info
        rec["variants"][name] = m
        pics[name] = pic

    pic, _ = T.finish(reg, FE, dE, seed, grain=False)
    add("F", pic)
    pic, info = T.finish(reg, FE, dE, seed, grain=True)
    add("Fg", pic, info)
    for rn in Fr:
        if rn != primary:
            pic, info = T.finish(reg, Fr[rn], dl[rn], seed, grain=True)
            add(f"Fg{rn}", pic, info)
    rec["primary"] = primary

    # the texture band: a crop-window picture with F in the hole
    P = read_codes(codes, crop.y0, crop.y0 + crop.side, crop.x0, crop.x0 + crop.side)
    hd_c = np.zeros((crop.side, crop.side), bool)
    oy, ox = ry0 - crop.y0, rx0 - crop.x0
    hd_c[oy : oy + Hd.shape[0], ox : ox + Hd.shape[1]] = Hd
    G = P
    G[oy : oy + Hd.shape[0], ox : ox + Hd.shape[1]][Hd] = FE[Hd]
    cy0, cy1, cx0, cx1 = bbox(hd_c)
    rec["search"] = {}
    for s in BLOCKS:
        srch = T.search_offsets(G, hd_c, sigma, s, torch)
        hs = T.texture_from_search(G, hd_c, sigma, srch, CUTS)
        rec["search"][str(s)] = {"seconds": srch.seconds, **srch.notes, "d0": srch.d0, "d1": srch.d1}
        lat = (s, cy0 - oy - 0, cx0 - ox - 0)  # window (region) coordinates of the lattice
        for c in CUTS:
            base = T.gauss(FE, T.cutoff_sigma(sigma, c)) if T.cutoff_sigma(sigma, c) >= 0.5 else FE.copy()
            hh = np.zeros_like(base)
            hh[cy0 - oy : cy1 - oy, cx0 - ox : cx1 - ox] = hs[c]
            pic, info = T.finish(reg, base + hh, dE, seed, grain=True)
            add(f"s{s}c{c}", pic, info, lattice=lat)
    del G, P

    # orientation: the network's picture at the crop's own scale, pasted into the picture reduced to that scale (no grain, no texture)
    rec["cdirect_crop"] = cdirect_at_crop_scale(reg, FE, img, fwd, lp, sigma, long_edge)
    rec["time_s"] = time.perf_counter() - t_hole
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    save_crops(crops_dir, spec.id, {"ref": img, **pics}, fwd, reg)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="testdata/removal-fullres")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--models", default="testdata/removal-bench/models")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--primary", default="E0", help="the content route the texture variants are built on: E0, Eg or N")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(a.threads)
    lama = K.Lama(Path(a.models), threads=a.threads)
    lp = None
    if not a.no_lpips:
        from rm_metrics import Lpips

        lp = Lpips()
    photos = [p for p in a.photos.split(",") if p] or sorted(p.stem.split(".")[0] for p in (data / "prep").glob("*.json"))
    plan = dict(DEFAULT_PLAN)
    if a.plan:
        plan = {k: int(v) for k, v in (kv.split("=") for kv in a.plan.split(","))}
    done = set()
    if a.skip_done and (out / "results.jsonl").exists():
        done = {json.loads(l)["id"] for l in (out / "results.jsonl").read_text().splitlines() if l.strip()}
    for pid in photos:
        codes, neutral, meta, lut = load_photo(data, pid)
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps({"id": f"{pid}-photo", "photo": pid, "cls": "photo", "roundtrip": {str(ev): roundtrip_stats(codes, ev) for ev in (0.0, float(meta.get("auto_ev") or 0.0))}}) + "\n")
        fwd = M.display_lut(lut)
        long_edge = max(codes.shape[:2])
        gray = C.area_down(M.to_display8(C.u16_to_codes(codes[: (codes.shape[0] // 8) * 8 : 2, : (codes.shape[1] // 8) * 8 : 2]), fwd), 4).mean(axis=2) / 255.0
        specs = HO.make_holes(pid, codes.shape[:2], gray, 8, plan, SEED)
        for spec in specs:
            if spec.id in done:
                continue
            t = time.perf_counter()
            try:
                rec = run_hole(spec, pid, codes, neutral, meta, lut, lama, lp, torch, out, fwd, long_edge, a.primary)
            except Exception as e:  # recorded, never hidden
                import traceback

                rec = {"id": spec.id, "photo": pid, "cls": spec.cls, "error": repr(e), "trace": traceback.format_exc()}
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{spec.id}: {'ERR ' + rec['error'] if 'error' in rec else 'ok'} {time.perf_counter() - t:.0f}s sigma={rec.get('sigma', 0):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
