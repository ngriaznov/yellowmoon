"""Contact sheets at 100 % of the full-resolution bench (OR-02b). Evaluation tooling; nothing ships; the sheets stay local.

    python3 -I tools/eval/removal/rm2b_sheets.py <run dir> --out <dir> [--per-class 3] [--holes id,id] [--variants ref,F,Fg,...]

One sheet per class (and one per extra list of holes): a row pair per hole (round the hole's centre and round the point of its contour
farthest to the right), columns the reference with the hole outlined, the reference, and the variants, every tile a 380 x 380 px
crop at 100 % of the photo (one picture pixel is one sheet pixel), each sheet under 4000 px wide. The header of each hole says its class,
crop factor sigma and hole LPIPS (full resolution) per variant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

TILE = 380
DEFAULT_VARIANTS = ["F", "Fg", "s32c1", "s64c1", "s128c1", "s64c2", "FgEg", "FgN"]


def _font():
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans.ttf", 15)
    except Exception:
        return ImageFont.load_default()


def tile(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB")
    o = (im.width - TILE) // 2
    if im.width >= TILE and im.height >= TILE:
        return im.crop((o, o, o + TILE, o + TILE))
    canvas = Image.new("RGB", (TILE, TILE), (40, 40, 40))  # small crop: shown at 100 %, padded
    canvas.paste(im, (0, 0))
    return canvas


def outlined(ref: Image.Image, mask_path: Path, meta: dict) -> Image.Image:
    h, w = meta["shape"]
    m = np.unpackbits(np.load(mask_path))[: h * w].reshape(h, w).astype(bool)
    if w >= TILE and h >= TILE:
        o = (w - TILE) // 2
        m = m[o : o + TILE, o : o + TILE]
    else:
        pad = np.zeros((TILE, TILE), bool)
        pad[: min(h, TILE), : min(w, TILE)] = m[:TILE, :TILE]
        m = pad
    edge = m & ~ndi.binary_erosion(m, iterations=1)
    a = np.asarray(ref).copy()
    a[edge] = (255, 40, 40)
    return Image.fromarray(a)


def hole_sheet(crops: Path, rows: list[dict], variants: list[str], title: str) -> Image.Image:
    font = _font()
    cols = ["ref (outlined)", "ref"] + variants
    width = TILE * len(cols)
    assert width < 4000, "a sheet must stay under 4000 px wide"
    band = 54
    img = Image.new("RGB", (width, len(rows) * (band + 2 * TILE + 6) + 30), (24, 24, 24))
    d = ImageDraw.Draw(img)
    d.text((8, 6), title, fill=(255, 255, 255), font=font)
    y = 30
    for r in rows:
        hid = r["id"]
        lp = {v: r["variants"][v]["lpips_full"] for v in r["variants"] if "lpips_full" in r["variants"][v]}
        d.text((8, y + 4), f"{hid}   {r['cls']}   sigma {r['sigma']:.1f}   hole {r['area_frac'] * 100:.2f} % of the frame   crop {r['crop'][2]} px", fill=(255, 220, 90), font=font)
        d.text((8, y + 26), "hole LPIPS full res: " + "   ".join(f"{v} {lp[v]:.3f}" for v in variants if v in lp), fill=(200, 200, 200), font=font)
        y += band
        for tag in ("c", "e"):
            meta = json.loads((crops / f"{hid}.{tag}.json").read_text())
            ref = tile(crops / f"{hid}.{tag}.ref.png")
            for i, name in enumerate(cols):
                if i == 0:
                    t = outlined(ref, crops / f"{hid}.{tag}.mask.npy", meta)
                elif i == 1:
                    t = ref
                else:
                    p = crops / f"{hid}.{tag}.{name}.png"
                    t = tile(p) if p.exists() else Image.new("RGB", (TILE, TILE), (60, 60, 60))
                img.paste(t, (i * TILE, y))
                if tag == "c":
                    d.rectangle((i * TILE, y, i * TILE + 8 * len(name) + 10, y + 20), fill=(0, 0, 0))
                    d.text((i * TILE + 4, y + 2), name, fill=(255, 255, 255), font=font)
            y += TILE
        y += 6
    return img


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--holes", default="")
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    a = ap.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
    holes = [r for r in rows if r.get("variants")]
    variants = [v for v in a.variants.split(",") if v]
    crops = run / "crops"
    if a.holes:
        want = a.holes.split(",")
        sel = {"custom": [h for h in holes if h["id"] in want]}
    else:
        sel = {}
        for cls in ("medium", "large", "structure", "small", "thin"):
            hs = sorted([h for h in holes if h["cls"] == cls], key=lambda h: (h["sigma"], h["id"]))
            if not hs:
                continue
            # spread over sigma: the lowest, the middle and the highest crop factor
            idx = sorted({0, len(hs) // 2, len(hs) - 1})[: a.per_class] if len(hs) >= a.per_class else range(len(hs))
            sel[cls] = [hs[i] for i in idx]
    for name, hs in sel.items():
        if not hs:
            continue
        img = hole_sheet(crops, hs, variants, f"OR-02b sheet {name}: 100 % crops, original photo pixels are the reference")
        p = out / f"sheet-{name}.jpg"
        img.save(p, quality=90)
        print(p, img.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
