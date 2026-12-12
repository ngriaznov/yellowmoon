"""Tables of the full-resolution bench (OR-02b) from `results.jsonl`. Evaluation tooling; nothing ships.

    python3 -I tools/eval/removal/rm2b_report.py <run dir> [--markdown out.md]

Per class (and per crop factor bin) the median and the worst of the hole LPIPS (full resolution and crop scale), the texture ratios
(fill over reference, per band), the seam, the speckle rate and the block seam, per variant; paired comparisons of each variant
with `Fg` (content plus grain); the three content routes (`E` at exposure 0, `E` at the automatic exposure, the Neutral picture);
the round trip of `E`; the time of the network and of the search.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CLASSES = ("small", "medium", "large", "structure", "thin")
SIGMA_BINS = ((0, 3), (3, 6), (6, 100))


def load(run: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if line.strip()]
    holes = [r for r in rows if "variants" in r and r["variants"]]
    photos = [r for r in rows if r.get("cls") == "photo"]
    return holes, photos


def col(holes, variant, key):
    return [h["variants"][variant][key] for h in holes if variant in h["variants"] and key in h["variants"][variant] and np.isfinite(h["variants"][variant][key])]


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def fmt(x, d=2):
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def variant_names(holes) -> list[str]:
    order = ["F", "Fg", "FgE0", "FgEg", "FgN", "s32c1", "s64c1", "s128c1", "s32c2", "s64c2", "s128c2"]
    seen = {v for h in holes for v in h["variants"]}
    return [v for v in order if v in seen]


def table(holes, key, variants, title, d=3, worst=max) -> list[str]:
    out = [f"**{title}**", "", "| class (n) | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    for cls in CLASSES:
        hs = [h for h in holes if h["cls"] == cls]
        if not hs:
            continue
        cells = []
        for v in variants:
            x = col(hs, v, key)
            cells.append(f"{fmt(med(x), d)} ({fmt(worst(x) if x else float('nan'), d)})" if x else "–")
        out.append(f"| {cls} ({len(hs)}) | " + " | ".join(cells) + " |")
    out.append("")
    return out


def paired(holes, a, b, key="lpips_full") -> tuple[int, int, int]:
    """`(b better, a better, n)`: how often `b` has the lower value of `key` than `a` on the same hole."""
    w = l = n = 0
    for h in holes:
        if a in h["variants"] and b in h["variants"]:
            x, y = h["variants"][a].get(key), h["variants"][b].get(key)
            if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)):
                continue
            n += 1
            if y < x:
                w += 1
            elif x < y:
                l += 1
    return w, l, n


def report(run: Path) -> str:
    holes, photos = load(run)
    errors = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines() if '"error"' in line]
    vs = variant_names(holes)
    md: list[str] = [f"{len(holes)} holes on {len({h['photo'] for h in holes})} photos; {len(errors)} failed.", ""]
    md += ["Hole count per class and crop factor sigma:", "", "| class | n | sigma median (min to max) | area frac median |", "|---|---|---|---|"]
    for cls in CLASSES:
        hs = [h for h in holes if h["cls"] == cls]
        if hs:
            sg = [h["sigma"] for h in hs]
            md.append(f"| {cls} | {len(hs)} | {med(sg):.1f} ({min(sg):.1f} to {max(sg):.1f}) | {med([h['area_frac'] for h in hs]) * 100:.2f} % |")
    md.append("")
    md += table(holes, "lpips_full", vs, "Hole LPIPS at full resolution, median (worst); lower is better")
    md += table(holes, "lpips_crop", vs, "Hole LPIPS at the crop's scale, median (worst)")
    cd = [h["cdirect_crop"]["lpips_crop"] for h in holes if h.get("cdirect_crop")]
    md.append(f"C-direct at the crop's own scale (orientation, the network's picture pasted at crop scale with the tone correction): hole LPIPS median {fmt(med(cd))} over {len(cd)} holes with sigma above 1.5.")
    md.append("")
    for b in ("fine", "b0", "b1", "b2", "b3"):
        md += table(holes, f"tex_{b}", vs, f"Texture ratio, band {b} (fill energy over the reference's; 1 is as textured as the photo), median (largest)", d=2)
    md += table(holes, "seam", vs, "Seam ratio (1 is no seam), median (worst)", d=2)
    md += table(holes, "speckle", vs, "Speckle rate (share of hole pixels more than four noise levels from their 3 x 3 median), median (worst)", d=4)
    ref_sp = med([h["variants"]["Fg"]["speckle_ref"] for h in holes if "Fg" in h["variants"]])
    md.append(f"The reference's own speckle rate is {fmt(ref_sp, 4)} (median).")
    md.append("")
    md += table(holes, "block_seam", [v for v in vs if v.startswith("s")], "Block seam ratio (the lattice's visibility; 1 is none), median (worst)", d=2)
    md += table(holes, "psnr_hole", vs, "Hole PSNR in LogC4 codes (dB), median (worst is the lowest)", d=1, worst=min)
    md += table(holes, "rim_stops", vs, "Rim signed error in stops (median, worst absolute)", d=3, worst=lambda x: max(x, key=abs))

    md += ["**Paired on the same hole** (hole LPIPS at full resolution; wins of the row's variant over the column's, of n)", ""]
    for a in vs:
        pass
    base = "Fg"
    md += [f"| variant | better than {base} | worse | n | better than {base} at crop scale |", "|---|---|---|---|---|"]
    for v in vs:
        if v == base:
            continue
        w, l, n = paired(holes, base, v)
        w2, l2, n2 = paired(holes, base, v, "lpips_crop")
        md.append(f"| {v} | {w} | {l} | {n} | {w2} of {n2} |")
    md.append("")
    # per sigma bin
    md += ["**By crop factor** (hole LPIPS at full resolution, median; medium, large and structure holes only)", "", "| sigma | n | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for lo, hi in SIGMA_BINS:
        hs = [h for h in holes if lo <= h["sigma"] < hi and h["cls"] in ("medium", "large", "structure")]
        if hs:
            md.append(f"| {lo} to {hi} | {len(hs)} | " + " | ".join(fmt(med(col(hs, v, "lpips_full"))) for v in vs) + " |")
    md.append("")
    md += ["**Texture ratio by crop factor** (band `fine`, median)", "", "| sigma | n | " + " | ".join(vs) + " |", "|---|---|" + "---|" * len(vs)]
    for lo, hi in SIGMA_BINS:
        hs = [h for h in holes if lo <= h["sigma"] < hi and h["cls"] in ("medium", "large", "structure")]
        if hs:
            md.append(f"| {lo} to {hi} | {len(hs)} | " + " | ".join(fmt(med(col(hs, v, 'tex_fine'))) for v in vs) + " |")
    md.append("")
    # routes
    md += ["**Content routes** (grain added in each; hole LPIPS at full resolution and at crop scale, median over the holes that have all three)", ""]
    have = [h for h in holes if all(k in h["variants"] for k in ("FgE0", "FgEg", "FgN")) or (h.get("primary") == "E0" and all(k in h["variants"] for k in ("FgEg", "FgN")))]
    names = {"E0": "Fg" if True else "FgE0"}
    md += ["| route | n | LPIPS full | LPIPS crop | tex fine | rim error (stops, median abs) |", "|---|---|---|---|---|---|"]
    for label, key in (("E at exposure 0 (spec)", "Fg"), ("E at the automatic exposure", "FgEg"), ("Neutral picture", "FgN")):
        hs = [h for h in holes if key in h["variants"] and "FgN" in h["variants"]]
        if hs:
            md.append(f"| {label} | {len(hs)} | {fmt(med(col(hs, key, 'lpips_full')))} | {fmt(med(col(hs, key, 'lpips_crop')))} | {fmt(med(col(hs, key, 'tex_fine')))} | {fmt(med([abs(x) for x in col(hs, key, 'rim_stops')]), 3)} |")
    md.append("")
    w, l, n = paired([h for h in holes if "FgN" in h["variants"]], "Fg", "FgEg")
    md.append(f"E at the automatic exposure beats E at exposure 0 in {w} of {n} (the holes that have the Neutral route); the Neutral route beats E at exposure 0 in {paired(holes, 'Fg', 'FgN')[0]} of {paired(holes, 'Fg', 'FgN')[2]}, and beats E at the automatic exposure in {paired(holes, 'FgEg', 'FgN')[0]} of {paired(holes, 'FgEg', 'FgN')[2]}.")
    md.append("")
    # round trip
    md += ["**`E^-1(E(v))` on real pictures** (a 1500 x 1500 window per photo, in stops; `kept` is the share of pixels with no negative Rec.709 channel)", "", "| photo | ev | kept | float max | float p99 | 8-bit median | 8-bit p99 | 8-bit max | E median | share above 0.985 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in photos:
        for ev, r in p["roundtrip"].items():
            md.append(f"| {p['photo']} | {float(ev):.2f} | {r['kept_frac']:.4f} | {r['float_max_stops']:.4f} | {r['float_p99_stops']:.4f} | {r['u8_median_stops']:.3f} | {r['u8_p99_stops']:.2f} | {r['u8_max_stops']:.2f} | {r['median_E']:.3f} | {r['above_0985_frac']:.4f} |")
    md.append("")
    # times
    lt = [t for h in holes for t in h.get("lama_s", [])]
    md.append(f"**Time.** Big-LaMa on the 512 crop (authors' code, CPU, 2 threads, machine shared with other builds): median {fmt(med(lt), 1)} s, range {fmt(min(lt) if lt else float('nan'), 1)} to {fmt(max(lt) if lt else float('nan'), 1)} s over {len(lt)} runs.")
    for s in ("32", "64", "128"):
        t = [h["search"][s]["seconds"] for h in holes if "search" in h and s in h["search"]]
        nn = [h["search"][s]["distinct_offsets"] / max(h["search"][s]["active"], 1) for h in holes if "search" in h and s in h["search"]]
        ns = [h["search"][s]["no_source"] for h in holes if "search" in h and s in h["search"]]
        md.append(f"The block search at {s} px: median {fmt(med(t), 1)} s (max {fmt(max(t) if t else float('nan'), 1)}), distinct offsets per node median {fmt(med(nn))}, nodes without a source in {sum(1 for x in ns if x)} of {len(ns)} holes.")
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args(argv)
    text = report(Path(a.run))
    if a.markdown:
        Path(a.markdown).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
