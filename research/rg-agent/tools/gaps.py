# gaps.py <spec.json> [--md out.md]     (needs RG_WORK; RUN names the run folder, default "run")
# The "done" check: a table of gaps between your render and the reference, by frame tone, by tone band and by region. Paste it into notes.md.
#
# The spec is a small JSON file:
# {
#   "render": "p9/r3.jpg",                 your render (a path; also tried under $RG_WORK/$RUN/ and $RG_WORK/)
#   "reference": "refs/ref-09.jpg",         the reference still (also tried under $RG_WORK/)
#   "regions": [
#     {"name": "foliage",
#      "render":    {"mask": "p9/foliage.png"},                          # a mask picture (white = counted), or {"box": [x0,y0,x1,y1]} or {"boxes": [[..],[..]]}
#      "reference": {"box": [0.1, 0.5, 0.4, 0.9]}},                      # a box (fractions of width and height), or the next form
#     {"name": "sky",
#      "render":    {"box": [0, 0, 1, 0.2]},
#      "reference": "frame-by-tone"},                                    # the whole reference frame, narrowed by "tone" and "hue" below
#     {"name": "green things", "render": {"mask": "p9/green.png", "hue": "green"},
#      "reference": {"frame": true, "tone": "midtones", "hue": "green"}} # any side may also carry "tone" (shadows|midtones|highlights|all)
#   ]                                                                    # and "hue" (red orange yellow green cyan blue purple magenta)
# }
# "frame-by-tone" and {"frame": true, ...}: when a reference has no counterpart of an element, measure the reference frame by tone band and hue family
# (pixels of that hue with chroma >= 8, in that tone band) and compare with that. A hue family with no pixels in the reference says so.
# Tolerances (flag "!!" beyond them): dL* 5, dhue 10 deg (judged only when both chroma > 8), dchroma 5 (judged when either chroma > 8).
#
# Shading and own lightness (against the Auto render). The Auto render is the ungraded starting point of the photo. A colourist can match a region's
# median L*, hue and chroma to the reference by repainting it flat; the medians cannot see that, so every region is also checked against Auto:
#   "auto": "base/p7-base.jpg"   optional. Left out, it is inferred: the render is "<pair>/<name>.jpg" (maybe with a run folder in front); the path
#                                component matching p<digits> gives base/<pair>-base.jpg under $RG_WORK. Resized to the render's size when it differs.
#                                Not found: one line says the shading and palette checks are skipped, and the rest runs as before.
# Shading, always on the render's side of the region (same pixels in the render and in Auto, after any tone or hue narrowing on the render side):
#   spread  = L* p90 - p10 inside the region;  texture = mean |L* - 5x5 box-blurred L*| inside the region.
#   ratio   = render value / Auto value, for the region and for the whole frame. The frame's spread ratio is the grade's own tone curve, so a region is
#   judged against it, but the baseline is clamped so a frame that moved one way does not make the other test stricter:
#   "!! flattened" when the region's spread ratio is below 0.6 x min(frame spread ratio, 1.0);
#   "!! harsher"   when the region's spread ratio is above 1.7 x max(frame spread ratio, 1.0).
#   Texture ratios are shown for information only: they raise no flag and are not counted (at 768 px they carry too little detail to judge).
#   Skipped (and said so) when the region's Auto spread is below 4 L*: a flat region has no shading to lose.
# "pair": "palette" on a region: its reference is a different object whose palette it takes (a garment taking a reference shirt's colour; skin to skin,
#   sky to sky, sea to sea are not palette). Then the dL to the reference is shown but never flagged, and instead the region's own lightness change is
#   judged: (render p50 - Auto p50 in the region) - (render p50 - Auto p50 over the frame). "!! repainted" when its absolute value is above 8 L*:
#   a palette element moves with the frame's tone, not toward another object's lightness. Hue and chroma are judged as for any region.
# A region without "pair" is judged for L*, hue and chroma as before.
# Display CIELAB (the JPEG), not node hue: see effects.md before turning a display hue into a Colour Uniform target.
import sys, os, json, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import labtools as lt
from PIL import Image

import rgpaths
TOL = dict(L=5.0, hue=10.0, chroma=5.0)
SHADE = dict(low=0.6, high=1.7, min_auto_spread=4.0, repaint=8.0, min_px=150)

def find(path, required=True):
    return rgpaths.find(path, required)

def area(spec, shape):
    """Weights (bool) of a side's area before the tone/hue narrowing."""
    if spec == 'frame-by-tone' or (isinstance(spec, dict) and (spec.get('frame') or not any(k in spec for k in ('box', 'boxes', 'mask')))):
        return np.ones(shape, bool)
    if 'mask' in spec: return lt.mask_weights(shape, find(spec['mask'])) > 0.5
    return lt.box_weights(shape, spec.get('boxes') or spec['box']) > 0.5

def narrow(spec, sel, lab):
    L, A, B = lab
    if isinstance(spec, dict):
        if spec.get('tone'): sel = sel & lt.tone_select(L, spec['tone'])
        if spec.get('hue'): sel = sel & lt.family_select(A, B, spec['hue'])
    return sel

def fmt(v, w=5, d=1): return ' ' * (w - 1) + '-' if v is None else f'{v:{w}.{d}f}'

def row(name, sr, sf, extra='', palette=False):
    """One table row from two stats dicts. Returns (text, flags)."""
    if not sr or not sf:
        who = 'render' if not sr else 'reference'
        return f'| {name} | {extra} | no pixels in the {who} | | | | | | !! empty: say why, or use the class rule |', ['no pixels']
    dL = sr['L50'] - sf['L50']; dC = sr['chroma'] - sf['chroma']
    if min(sr['n'], sf['n']) < 150:
        return f"| {name} | {extra} | {sr['L50']:.1f} / {sf['L50']:.1f} | | {sr['hue']:.0f} / {sf['hue']:.0f} | | {sr['chroma']:.1f} / {sf['chroma']:.1f} | | too few pixels ({min(sr['n'], sf['n'])}) to judge |", []
    both = sr['chroma'] > lt.CHROMA_MIN and sf['chroma'] > lt.CHROMA_MIN
    dh = lt.hue_diff(sr['hue'], sf['hue']) if both else None
    flags = []
    if abs(dL) > TOL['L'] and not palette: flags.append(f'L {dL:+.1f}')
    if dh is not None and abs(dh) > TOL['hue']: flags.append(f'hue {dh:+.0f}')
    if max(sr['chroma'], sf['chroma']) > lt.CHROMA_MIN and abs(dC) > TOL['chroma']: flags.append(f'chroma {dC:+.1f}')
    mark = '!! ' + ', '.join(flags) if flags else 'ok'
    dLs = f'({dL:+.1f}, palette: not judged)' if palette else f'{dL:+.1f}'
    return (f"| {name} | {extra} | {sr['L50']:.1f} / {sf['L50']:.1f} | {dLs} | {sr['hue']:.0f} / {sf['hue']:.0f} | "
            f"{'-' if dh is None else format(dh, '+.0f')} | {sr['chroma']:.1f} / {sf['chroma']:.1f} | {dC:+.1f} | {mark} |"), flags

def box5(L):
    """5x5 box blur of L (edge pixels repeated)."""
    p = np.pad(L, 2, mode='edge'); H, W = L.shape
    return sum(p[i:i + H, j:j + W] for i in range(5) for j in range(5)) / 25.0

def shade(L, Lb, sel):
    """(spread, texture, p50, n) of L* inside sel; Lb is the box-blurred L*. None under min_px pixels."""
    if int(sel.sum()) < SHADE['min_px']: return None
    l = L[sel]
    return dict(spread=float(np.percentile(l, 90) - np.percentile(l, 10)), tex=float(np.abs(l - Lb[sel]).mean()), p50=float(np.percentile(l, 50)))

def infer_auto(spec):
    if spec.get('auto'): return find(spec['auto'], False)
    for part in spec['render'].replace('\\', '/').split('/'):
        if re.fullmatch(r'p\d+', part): return find(f'base/{part}-base.jpg', False)
    return None

def ratio(a, b): return a / b if b > 1e-6 else float('inf')

HEAD = ('| region | note | L* p50 render / ref | dL | hue render / ref | dhue | chroma render / ref | dchroma | verdict |\n'
        '|---|---|---|---|---|---|---|---|---|')

def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    spec = json.load(open(a[0])); md = a[a.index('--md') + 1] if '--md' in a else None
    rp, fp = find(spec['render']), find(spec['reference'])
    R, F = lt.load_lab(rp), lt.load_lab(fp)
    ap = infer_auto(spec); AU = None
    if ap:
        im = Image.open(ap).convert('RGB')
        if im.size != (R[0].shape[1], R[0].shape[0]): im = im.resize((R[0].shape[1], R[0].shape[0]), Image.LANCZOS)
        AU = lt.srgb_to_lab(np.asarray(im))
    out = [f"Gap table: render `{spec['render']}` against reference `{spec['reference']}` (render {R[0].shape[1]}x{R[0].shape[0]}, reference {F[0].shape[1]}x{F[0].shape[0]}). "
           f"Tolerances: dL* {TOL['L']:g}, dhue {TOL['hue']:g} deg (both chroma > {lt.CHROMA_MIN:g}), dchroma {TOL['chroma']:g} (either chroma > {lt.CHROMA_MIN:g}).\n"]
    nflag = 0
    # frame tone
    fr, ff = lt.stats(*R, np.ones(R[0].shape, bool)), lt.stats(*F, np.ones(F[0].shape, bool))
    out.append('Frame tone (L*):\n\n| | p10 | p50 | p90 | verdict |\n|---|---|---|---|---|')
    fl = []
    for k, n in (('L10', 'p10'), ('L50', 'p50'), ('L90', 'p90')):
        if abs(fr[k] - ff[k]) > TOL['L']: fl.append(f'{n} {fr[k]-ff[k]:+.1f}')
    out.append(f"| render | {fr['L10']:.1f} | {fr['L50']:.1f} | {fr['L90']:.1f} | |")
    out.append(f"| reference | {ff['L10']:.1f} | {ff['L50']:.1f} | {ff['L90']:.1f} | |")
    out.append(f"| delta | {fr['L10']-ff['L10']:+.1f} | {fr['L50']-ff['L50']:+.1f} | {fr['L90']-ff['L90']:+.1f} | {'!! ' + ', '.join(fl) if fl else 'ok'} |\n")
    nflag += len(fl)
    # the colour of shadows, midtones and highlights, two ways
    def rank_sel(L, lo, hi):
        a, b = np.percentile(L, lo), np.percentile(L, hi)
        return (L >= a) & (L <= b)
    out.append('Colour by tone rank (the darkest 30 %, the middle 40 %, the brightest 30 % of each picture\'s pixels; compares like with like even when the frame tone differs; these count):\n\n' + HEAD)
    for name, lo, hi in (('shadows (darkest 30%)', 0, 30), ('midtones (middle 40%)', 30, 70), ('highlights (brightest 30%)', 70, 100)):
        sr = lt.stats(*R, rank_sel(R[0], lo, hi)); sf = lt.stats(*F, rank_sel(F[0], lo, hi))
        t, f = row(name, sr, sf, ''); out.append(t); nflag += len(f)
    out.append('\nColour by absolute tone band (shadows L* < 30, midtones 30 to 65, highlights >= 65; for information, not counted):\n\n' + HEAD)
    for band in ('shadows', 'midtones', 'highlights'):
        sr = lt.stats(*R, lt.tone_select(R[0], band)); sf = lt.stats(*F, lt.tone_select(F[0], band))
        t, f = row(band, sr, sf, f"share {100*sr['share']:.0f}% / {100*sf['share']:.0f}%" if sr and sf else ''); out.append(t)
    # regions
    shade_rows = []
    if spec.get('regions'):
        out.append('\nRegions:\n\n' + HEAD)
        for r in spec['regions']:
            rs, fs = r.get('render', {'frame': True}), r.get('reference', 'frame-by-tone')
            if fs == 'frame-by-tone' and not isinstance(fs, dict):
                fs = {'frame': True, 'tone': r.get('tone'), 'hue': r.get('hue')}
            selr = narrow(rs, area(rs, R[0].shape), R); self_ = narrow(fs, area(fs, F[0].shape), F)
            sr, sf = lt.stats(*R, selr), lt.stats(*F, self_)
            note = f"{100*sr['share']:.0f}% / {100*sf['share']:.0f}% of frame" if sr and sf else ''
            pal = r.get('pair') == 'palette'
            t, f = row(r['name'], sr, sf, note + (' palette' if pal else '') if note else ('palette' if pal else ''), pal); out.append(t); nflag += len(f)
            shade_rows.append((r['name'], pal, selr))
    if AU is None:
        out.append('\nNo Auto render found (set "auto" in the spec, or name the render <pair>/<name>.jpg with base/<pair>-base.jpg under $RG_WORK): the shading and palette checks are skipped.')
    elif shade_rows:
        RLb, ALb = box5(R[0]), box5(AU[0])
        allr = np.ones(R[0].shape, bool)
        fr_r, fr_a = shade(R[0], RLb, allr), shade(AU[0], ALb, allr)
        fsp, ftx = ratio(fr_r['spread'], fr_a['spread']), ratio(fr_r['tex'], fr_a['tex'])
        dfr = fr_r['p50'] - fr_a['p50']
        out.append(f"\nShading and own lightness (against the Auto render `{os.path.relpath(ap, rgpaths.work()) if ap.startswith(rgpaths.work()) else ap}`; these count):\n\n"
                   f"Frame: spread {fr_a['spread']:.1f} -> {fr_r['spread']:.1f} (x{fsp:.2f}), texture {fr_a['tex']:.2f} -> {fr_r['tex']:.2f} (x{ftx:.2f}), median L* change {dfr:+.1f}. "
                   f"A region is flagged when its spread ratio is under {SHADE['low']:g} x min(frame ratio, 1) or over {SHADE['high']:g} x max(frame ratio, 1); texture is for information only"
                   f"; a palette region also when its own lightness change differs from the frame's by more than {SHADE['repaint']:g} L*.\n\n"
                   "| region | spread Auto -> render | spread ratio | texture ratio (info) | own L* change vs frame (palette) | verdict |\n|---|---|---|---|---|---|")
        for name, pal, selr in shade_rows:
            sr_, sa_ = shade(R[0], RLb, selr), shade(AU[0], ALb, selr)
            if not sr_ or not sa_:
                out.append(f'| {name} | too few pixels | | | | not judged |'); continue
            flags = []; sp = tx = '-'; sline = f"{sa_['spread']:.1f} -> {sr_['spread']:.1f}"; skip = sa_['spread'] < SHADE['min_auto_spread']
            if skip: verdict_extra = f"shading skipped: Auto spread {sa_['spread']:.1f} < {SHADE['min_auto_spread']:g} L*, a flat region"
            else:
                rs, rt = ratio(sr_['spread'], sa_['spread']), ratio(sr_['tex'], sa_['tex'])
                lo_lim, hi_lim = SHADE['low'] * min(fsp, 1.0), SHADE['high'] * max(fsp, 1.0)
                sp, tx = f'x{rs:.2f} (limits {lo_lim:.2f} to {hi_lim:.2f}; frame x{fsp:.2f})', f'x{rt:.2f} (frame x{ftx:.2f}; info only)'
                if rs < lo_lim: flags.append('flattened')
                if rs > hi_lim: flags.append('harsher')
            own = '-'
            if pal:
                d = (sr_['p50'] - sa_['p50']) - dfr
                own = f"{sr_['p50']-sa_['p50']:+.1f} vs {dfr:+.1f} = {d:+.1f}"
                if abs(d) > SHADE['repaint']: flags.append('repainted')
            v = ('!! ' + ', '.join(flags)) if flags else 'ok'
            if skip: v = (v if flags else 'ok') + f' ({verdict_extra})'
            out.append(f'| {name} | {sline} | {sp} | {tx} | {own} | {v} |'); nflag += len(flags)
    out.append(f"\n{nflag} gap(s) beyond tolerance. Each `!!` needs either a fix or a stated reason in notes.md ('no counterpart' is not a reason when the class rule gives one).")
    text = '\n'.join(out); print(text)
    if md: open(md, 'w').write(text + '\n')

main()
