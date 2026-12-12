"""Renders the bench's raws with `ym` and prepares the pictures the runner reads (OR-02b). Evaluation tooling; nothing ships.

    python3 -I tools/eval/removal/rm2b_prep.py --ym target/release/ym --data testdata/removal-fullres [--only 967,1312] [--jobs-note ...]

For each `testdata/removal-fullres/raw/<id>-<model>.ARW` it runs `ym render` twice, with `--exposure 0`, `--look neutral`, `--sharpen
0,1 --output-sharpening 0` and the default (automatic) everything else, and no node beyond the Input, Main and Output:

* `--format dng`: the scene-linear AWG4 picture after the Input's stages, 16 bit, scaled by the white level of `BaselineExposure`
  (`docs/09`), which is the closest `ym` has to the Input picture of `docs/37` section 3.2; it is turned into LogC4 codes here;
* `--format tiff --bits 8 --colour-space srgb`: the ordinary 8-bit Neutral picture.

It writes `prep/<id>.codes.npy` (uint16 codes), `prep/<id>.neutral.npy` (uint8), `prep/<id>.lut.npy` (`T^-1`) and `prep/<id>.json`
(sizes, the white level, the fit error of `T^-1`, the seconds of each render). The DNG and the TIFF must have the same size.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rm2b_common as C


def render(ym: Path, raw: Path, out: Path, fmt: str, extra: list[str], exposure: str | None = "0") -> tuple[Path, float]:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*"):
        old.unlink()
    cmd = [str(ym), "render", str(raw), "--format", fmt, "--look", "neutral", "--sharpen", "0,1", "--output-sharpening", "0",
           "--out", str(out), "--overwrite", "--jobs", "1", *extra]
    if exposure is not None:
        cmd += ["--exposure", exposure]
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t
    if r.returncode != 0:
        raise RuntimeError(f"ym failed ({r.returncode}): {r.stderr[-800:]}")
    files = sorted(out.glob("*"))
    if not files:
        raise RuntimeError("ym wrote no file: " + r.stdout[-400:])
    return files[0], dt


def auto_ev(ym: Path, raw: Path) -> float | None:
    r = subprocess.run([str(ym), "info", str(raw), "--json"], capture_output=True, text=True)
    try:
        return float(json.loads(r.stdout)["auto"]["input"]["exposure_ev"])
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ym", default="target/release/ym")
    ap.add_argument("--data", default="testdata/removal-fullres")
    ap.add_argument("--only", default="", help="ids to prepare (default: all raws)")
    ap.add_argument("--neutral", default="", help="ids that also get the ordinary Neutral picture (a second render, at the automatic exposure)")
    ap.add_argument("--keep-renders", action="store_true")
    a = ap.parse_args(argv)
    data = Path(a.data)
    (data / "prep").mkdir(exist_ok=True)
    only = {s for s in a.only.split(",") if s}
    neutral_ids = {s for s in a.neutral.split(",") if s}
    ym = Path(a.ym)
    for raw in sorted((data / "raw").glob("*.ARW")):
        pid = raw.stem.split("-")[0]
        if only and pid not in only:
            continue
        meta_path = data / "prep" / f"{pid}.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        want_neutral = pid in neutral_ids and "neutral" not in meta
        if meta and not want_neutral:
            continue
        tmp = data / "renders" / pid
        try:
            import tifffile

            if not meta:
                dng, t_dng = render(ym, raw, tmp / "dng", "dng", [])
                pix, x_white, info = C.read_dng_linear(dng)
                codes = C.dng_to_codes_u16(pix, x_white)
                np.save(data / "prep" / f"{pid}.codes.npy", codes)
                meta = {"id": pid, "raw": raw.name, "shape": list(pix.shape[:2]), "x_white": x_white, "dng": info, "auto_ev": auto_ev(ym, raw),
                        "render_s": {"dng": t_dng}}
                meta_path.write_text(json.dumps(meta, indent=1))
                print(pid, meta["shape"], f"x_white={x_white:.2f} auto_ev={meta['auto_ev']}", f"{t_dng:.0f}s", flush=True)
            if want_neutral:
                # the ordinary picture: the automatic exposure (no --exposure flag), the same sharpening off
                tif, t_tif = render(ym, raw, tmp / "tiff", "tiff", ["--bits", "8"], exposure=None)
                neutral = tifffile.imread(tif)
                if neutral.ndim == 3 and neutral.shape[2] == 4:
                    neutral = neutral[..., :3]
                codes = np.load(data / "prep" / f"{pid}.codes.npy", mmap_mode="r")
                if neutral.shape[:2] != tuple(codes.shape[:2]):
                    raise RuntimeError(f"size mismatch: DNG {codes.shape}, TIFF {neutral.shape}")
                gain = meta.get("auto_ev") or 0.0
                lut, err = C.fit_inverse_tone(neutral[::7, ::7], C.u16_to_codes(codes[::7, ::7]), stride=1)
                np.save(data / "prep" / f"{pid}.neutral.npy", neutral.astype(np.uint8))
                np.save(data / "prep" / f"{pid}.lut.npy", lut)
                meta["neutral"] = {"fit_error": err, "render_s": t_tif}
                meta_path.write_text(json.dumps(meta, indent=1))
                print(pid, "neutral", err, f"{t_tif:.0f}s", flush=True)
        except Exception as e:
            print(pid, "FAILED", e, flush=True)
        finally:
            if not a.keep_renders:
                shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
