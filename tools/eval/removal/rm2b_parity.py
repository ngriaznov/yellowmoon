"""OR-12 parity: dumps OR-02b's crops and the Python reference's content `F` for the Rust test. Evaluation tooling; nothing ships.

    python3 -I tools/eval/removal/rm2b_parity.py --out testdata/removal-fullres/parity --holes 2414-medium1,2414-large1,3151-medium1,3151-large1

For each hole of OR-02b's seeded set (`rm2b_holes.make_holes`, screened, as `rm2b_ext.py` draws them) it makes the crop of
`docs/37` section 3.6 step 1 with the bench's code (`rm2b_content.crop_for`), runs Big-LaMa on it with the authors' code on the grid
the rule gives (1024 when `sigma_512 = side / 512` is 5 or more, else 512), and writes, for `crates/ym-core/tests/fill_parity.rs`:

    <hole>.json         the crop (`x0`, `y0`, `side`), the grid `n`, `sigma_512`, the photo's size, the network's seconds
    <hole>.codes.f32    the crop's Input picture, `side x side x 3` little-endian `f32` LogC4 codes (the bench's `u16_to_codes`)
    <hole>.hd.u8        `H_d` over the crop, `side x side` bytes (0 or 1)
    <hole>.content.f32  the reference's content: `E^-1` of the network's picture, `n x n x 3` `f32` LogC4 codes
    <hole>.input.f32    the network's input picture on the grid (`E` of the crop, area-resampled), `n x n x 3` `f32` in 0 to 1
    <hole>.mask.u8      the hole on the grid, `n x n` bytes (0 or 1)

Nothing written here is committed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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


def exact_area(a: np.ndarray, n: int) -> np.ndarray:
    """The exact area average of a square `side x side x 3` picture to `n x n` (the weights of `ym_ml::inpaint::crop`: the overlap of
    each source pixel with the target pixel), which is what the spec's "area-resample" says and the bench's two-stage average only
    approximates (a box of the integer factor, then an adaptive pool whose windows overlap)."""
    side = a.shape[0]
    w = np.zeros((n, side))
    for o in range(n):
        lo, hi = o * side, (o + 1) * side
        i = lo // n
        while i * n < hi:
            w[o, i] = (min(hi, (i + 1) * n) - max(lo, i * n)) / side
            i += 1
    return np.einsum("pj,ojc->opc", w, np.einsum("oi,ijc->ojc", w, a.astype(np.float64))).astype(np.float32)


def compare_exact(out: Path, hid: str, lama, n: int) -> None:
    """The reference network on the exact-area input against the Rust content `<hid>.rust.f32` (written by `fill_parity`)."""
    rust = out / f"{hid}.rust.f32"
    if not rust.exists():
        print(hid, "no", rust.name, "(run the Rust parity test first)")
        return
    meta = json.loads((out / f"{hid}.json").read_text())
    side = meta["side"]
    codes = np.fromfile(out / f"{hid}.codes.f32", np.float32).reshape(side, side, 3)
    mask = np.fromfile(out / f"{hid}.mask.u8", np.uint8).reshape(n, n).astype(np.float32)
    pic = exact_area(C.encode_E(codes).astype(np.float32), n)
    f = K.content_codes_E(lama.fill(pic, mask), 0.0).astype(np.float32)
    r = np.fromfile(rust, np.float32).reshape(n, n, 3)
    d = np.abs(f - r)
    hole = mask > 0.5
    print(f"{hid}: reference network on the exact-area input against ours: all cells max {d.max():.5f} mean {d.mean():.6f}; "
          f"hole cells max {d[hole].max():.5f} mean {d[hole].mean():.6f}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="testdata/removal-fullres")
    ap.add_argument("--out", default="testdata/removal-fullres/parity")
    ap.add_argument("--holes", required=True, help="hole ids such as 2414-medium1")
    ap.add_argument("--models", default="testdata/removal-bench/models")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-edge", type=float, default=0.08)
    ap.add_argument("--exact-area", action="store_true", help="only run the reference network on the exact-area input and compare with `<hole>.rust.f32`")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(a.threads)
    lama = K.Lama(Path(a.models), threads=a.threads)
    wanted = [h for h in a.holes.split(",") if h]
    if a.exact_area:
        for hid in wanted:
            compare_exact(out, hid, lama, json.loads((out / f"{hid}.json").read_text())["n"])
        return 0
    for pid in sorted({h.split("-")[0] for h in wanted}):
        codes, _neutral, _meta, lut = R.load_photo(data, pid)
        fwd = M.display_lut(lut)
        long_edge = max(codes.shape[:2])
        gray = C.area_down(M.to_display8(C.u16_to_codes(codes[: (codes.shape[0] // 8) * 8 : 2, : (codes.shape[1] // 8) * 8 : 2]), fwd), 4).mean(axis=2) / 255.0
        specs = HO.make_holes(pid, codes.shape[:2], gray, 8, {"medium": 1, "large": 1, "structure": 2}, R.SEED, screen=True, min_edge=a.min_edge, multi_edge=True)
        for spec in specs:
            if spec.id not in wanted:
                continue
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
            n = 1024 if crop.sigma >= 5.0 else 512
            rd = lambda y0, y1, x0, x1: R.read_codes(codes, y0, y1, x0, x1)  # noqa: E731
            mask = K.mask_512(Hd, crop, (ry0, rx0), torch, n)
            pic = K.crop_picture_E(rd, crop, torch, 0.0, n)
            t0 = time.perf_counter()
            c = lama.fill(pic, mask)
            secs = time.perf_counter() - t0
            f = K.content_codes_E(c, 0.0).astype(np.float32)
            p0 = R.read_codes(codes, crop.y0, crop.y0 + crop.side, crop.x0, crop.x0 + crop.side).astype(np.float32)
            hd_c = np.zeros((crop.side, crop.side), np.uint8)
            hd_c[ry0 - crop.y0 : ry0 - crop.y0 + Hd.shape[0], rx0 - crop.x0 : rx0 - crop.x0 + Hd.shape[1]] = Hd
            (out / f"{spec.id}.codes.f32").write_bytes(np.ascontiguousarray(p0).tobytes())
            (out / f"{spec.id}.hd.u8").write_bytes(hd_c.tobytes())
            (out / f"{spec.id}.content.f32").write_bytes(np.ascontiguousarray(f).tobytes())
            # The network's own input and output on the grid, so the Rust test can also run the network on the identical input.
            (out / f"{spec.id}.input.f32").write_bytes(np.ascontiguousarray(pic.astype(np.float32)).tobytes())
            (out / f"{spec.id}.mask.u8").write_bytes((mask > 0.5).astype(np.uint8).tobytes())
            (out / f"{spec.id}.json").write_text(json.dumps({"id": spec.id, "x0": crop.x0, "y0": crop.y0, "side": crop.side, "n": n, "sigma_512": crop.sigma, "lama_s": secs, "threads": a.threads, "photo_h": h_img, "photo_w": w_img}))
            print(spec.id, "crop", (crop.y0, crop.x0, crop.side), "n", n, f"sigma={crop.sigma:.2f}", f"{secs:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
