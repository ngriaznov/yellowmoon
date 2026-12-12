"""OR-02b extension: a larger crop for the network, a confidence guard for the band, better holes. Evaluation tooling; nothing ships.

    python3 -I tools/eval/removal/rm2b_ext.py --out <dir> [--photos a,b] [--plan medium=1,large=1,structure=1] [--sizes 512,768,1024]

Per hole (screened: no clipped, black or flat places; structure holes on the straight edges of `rm2b_holes.edge_segments`), for each
network crop size `N` (the crop of docs/37 section 3.6 step 1 area-resampled to `N x N` instead of 512 x 512, so `sigma_N = side / N`):

    F<N>    the content alone                       Fg<N>   plus the grain of section 4.3
    B<N>    the band of OR-02b (64 px lattice, cut-off 2 sigma_N) plus the grain
    BG<N>   the same with the confidence guard (`rm2b_texture.node_confidence`, full band up to r = 0.6, none from r = 1.2)
    BH<N>   the guard with r = 1.0 and 2.0 (weaker)
    B4<N>, B4R<N>   B and BR with cut-off 4 sigma_N / 2 (at N = 1024 the cut-off of the 512 crop's band, in photo pixels)
    BR<N>   the relative guard: r over the median r of the hole's nodes, full band up to 1.25, none from 2.0

and the seconds of the network on that crop. The "crop scale" LPIPS is measured at the 512 crop's scale for every `N`, so the
numbers compare. One JSON line per hole in `<out>/results.jsonl`, display crops in `<out>/crops/`.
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

import rm2b_common as C
import rm2b_content as K
import rm2b_holes as HO
import rm2b_metrics as M
import rm2b_run as R
import rm2b_texture as T
from rm_common import bbox

BLOCK = 64
CUT = 2
SEED = R.SEED


def run_hole_ext(spec, pid, codes, meta, lama, lp, torch, out_dir: Path, fwd, long_edge: int, sizes: tuple[int, ...], kinds: tuple[str, ...]) -> dict:
    t_hole = time.perf_counter()
    h_img, w_img = codes.shape[:2]
    margin = int(0.012 * long_edge) + 16
    by0, by1, bx0, bx1 = spec.box()
    ry0, rx0 = max(0, by0 - margin), max(0, bx0 - margin)
    ry1, rx1 = min(h_img, by1 + margin), min(w_img, bx1 + margin)
    H_win = np.zeros((ry1 - ry0, rx1 - rx0), bool)
    H_win[by0 - ry0 : by1 - ry0, bx0 - rx0 : bx1 - rx0] = spec.mask
    img = R.read_codes(codes, ry0, ry1, rx0, rx1)
    reg = T.make_region(img, H_win, (ry0, rx0), long_edge)
    Hd = reg.hole.Hd
    hy0, hy1, hx0, hx1 = bbox(Hd)
    crop = K.crop_for((ry0 + hy0, ry0 + hy1, rx0 + hx0, rx0 + hx1), (h_img, w_img))
    sigma512 = crop.sigma
    rec: dict = {"id": spec.id, "photo": pid, "cls": spec.cls, "area_px": spec.area, "area_frac": spec.area / (h_img * w_img),
                 "box": [by0, by1, bx0, bx1], "crop": [crop.y0, crop.x0, crop.side], "sigma": sigma512, "meta": spec.meta, "variants": {},
                 "sizes": {}}
    seed = zlib.crc32(f"{pid}/{spec.id}".encode()) ^ SEED
    rd = lambda a, b, c, d: R.read_codes(codes, a, b, c, d)  # noqa: E731
    Rg = R.regions_for(reg)
    cache: dict = {}
    pics: dict[str, np.ndarray] = {}

    def add(name, pic, info=None, lattice=None):
        m = M.evaluate(pic, img, Rg, fwd, lp, sigma512, lattice, cache) if lp is not None else {}
        if info:
            m["grain"] = info
        rec["variants"][name] = m
        pics[name] = pic

    P0 = R.read_codes(codes, crop.y0, crop.y0 + crop.side, crop.x0, crop.x0 + crop.side)
    hd_c = np.zeros((crop.side, crop.side), bool)
    oy, ox = ry0 - crop.y0, rx0 - crop.x0
    hd_c[oy : oy + Hd.shape[0], ox : ox + Hd.shape[1]] = Hd
    cy0, cy1, cx0, cx1 = bbox(hd_c)
    for N in sizes:
        if N > 512 and crop.side < 1.2 * N:  # the crop is not larger than the network's grid: no gain, not run
            rec["sizes"][str(N)] = {"skipped": f"crop side {crop.side} px is under 1.2 x {N}"}
            continue
        sig = crop.sigma_n(N)
        mask = K.mask_512(Hd, crop, (ry0, rx0), torch, N)
        pic = K.crop_picture_E(rd, crop, torch, 0.0, N)
        c = lama.fill(pic, mask)
        lama_s = lama.seconds[-1]
        FE = K.sample_F(K.content_codes_E(c, 0.0), crop, ry0, ry1, rx0, rx1)
        dE = T.tone_delta(reg, FE)
        p, _ = T.finish(reg, FE, dE, seed, grain=False)
        if "F" in kinds:
            add(f"F{N}", p)
        if "Fg" in kinds:
            p, info = T.finish(reg, FE, dE, seed, grain=True)
            add(f"Fg{N}", p, info)
        G = P0.copy()
        G[oy : oy + Hd.shape[0], ox : ox + Hd.shape[1]][Hd] = FE[Hd]
        srch = T.search_offsets(G, hd_c, sig, BLOCK, torch)
        conf = T.node_confidence(srch)  # the guard: whole band up to r = 0.6, none from r = 1.2
        conf_weak = T.node_confidence(srch, 1.0, 2.0)  # a weaker setting of the same rule
        conf_rel = T.node_confidence_relative(srch)  # the relative rule: against the hole's own median match error
        info_s = {"share_faded_weak": float(np.mean([v < 1 for v in conf_weak.values()])) if conf_weak else 0.0, "lama_s": lama_s, "sigma": sig, "search_s": srch.seconds, "ref_rms": srch.ref_rms, **srch.notes, "d0": srch.d0, "d1": srch.d1}
        rs = np.array([nd.rms / srch.ref_rms for nd in srch.nodes.values() if nd.active and nd.rms == nd.rms])
        if rs.size:
            info_s["r_quantiles"] = [float(v) for v in np.quantile(rs, [0.1, 0.25, 0.5, 0.75, 0.9])]
            cv = np.array(list(conf.values()))
            cr = np.array(list(conf_rel.values()))
            info_s["share_faded_rel"], info_s["share_zero_rel"] = float((cr < 1).mean()), float((cr <= 0).mean())
            info_s["conf_mean"], info_s["share_faded"], info_s["share_zero"] = float(cv.mean()), float((cv < 1).mean()), float((cv <= 0).mean())
        rec["sizes"][str(N)] = info_s
        lat = (BLOCK, cy0 - oy, cx0 - ox)
        # B4 and B4R: the cut-off of the 512 crop's band kept in photo pixels (c = 4 at 1024 is 2 sigma_512)
        for name, cf, cut in (("B", None, CUT), ("BG", conf, CUT), ("BH", conf_weak, CUT), ("BR", conf_rel, CUT), ("B4", None, 4), ("B4R", conf_rel, 4)):
            if name not in kinds:
                continue
            hs = T.texture_from_search(G, hd_c, sig, srch, (cut,), cf)[cut]
            cs = T.cutoff_sigma(sig, cut)
            base = T.gauss(FE, cs) if cs >= 0.5 else FE.copy()
            hh = np.zeros_like(base)
            hh[cy0 - oy : cy1 - oy, cx0 - ox : cx1 - ox] = hs
            p, info = T.finish(reg, base + hh, dE, seed, grain=True)
            add(f"{name}{N}", p, info, lattice=lat)
        del G
    rec["time_s"] = time.perf_counter() - t_hole
    cd = out_dir / "crops"
    cd.mkdir(exist_ok=True)
    R.save_crops(cd, spec.id, {"ref": img, **pics}, fwd, reg)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="testdata/removal-fullres")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photos", default="")
    ap.add_argument("--plan", default="medium=1,large=1,structure=2")
    ap.add_argument("--sizes", default="512,768,1024")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--models", default="testdata/removal-bench/models")
    ap.add_argument("--kinds", default="F,Fg,B,BG,BH,BR", help="the variants to compute at each size")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--min-edge", type=float, default=0.08)
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(a.threads)
    lama = K.Lama(Path(a.models), threads=a.threads)
    from rm_metrics import Lpips

    lp = Lpips()
    sizes = tuple(int(v) for v in a.sizes.split(","))
    photos = [p for p in a.photos.split(",") if p] or sorted(p.stem.split(".")[0] for p in (data / "prep").glob("*.json"))
    plan = {k: int(v) for k, v in (kv.split("=") for kv in a.plan.split(","))}
    done = set()
    if a.skip_done and (out / "results.jsonl").exists():
        done = {json.loads(l)["id"] for l in (out / "results.jsonl").read_text().splitlines() if l.strip()}
    for pid in photos:
        codes, _neutral, meta, lut = R.load_photo(data, pid)
        fwd = M.display_lut(lut)
        long_edge = max(codes.shape[:2])
        gray = C.area_down(M.to_display8(C.u16_to_codes(codes[: (codes.shape[0] // 8) * 8 : 2, : (codes.shape[1] // 8) * 8 : 2]), fwd), 4).mean(axis=2) / 255.0
        specs = HO.make_holes(pid, codes.shape[:2], gray, 8, plan, SEED, screen=True, min_edge=a.min_edge, multi_edge=True)
        with open(out / "results.jsonl", "a") as f:
            skips = {k: v for k, v in HO.HOLE_SKIPS.items() if k.startswith(pid + "-")}
            f.write(json.dumps({"id": f"{pid}-screen", "photo": pid, "cls": "screen", "skips": skips, "holes": [s.id for s in specs]}) + "\n")
        for spec in specs:
            if spec.id in done:
                continue
            t = time.perf_counter()
            try:
                rec = run_hole_ext(spec, pid, codes, meta, lama, lp, torch, out, fwd, long_edge, sizes, tuple(a.kinds.split(",")))
            except Exception as e:
                import traceback

                rec = {"id": spec.id, "photo": pid, "cls": spec.cls, "error": repr(e), "trace": traceback.format_exc()}
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{spec.id}: {'ERR ' + rec['error'] if 'error' in rec else 'ok'} {time.perf_counter() - t:.0f}s sigma={rec.get('sigma', 0):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
