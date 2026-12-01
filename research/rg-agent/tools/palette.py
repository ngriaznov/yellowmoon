# palette.py <image> [--near HUE L [CHROMA]] [--box x0 y0 x1 y1]
# The colours of a picture by tone band and hue family (display CIELAB): share of the frame, L* p50, hue, chroma. Use it on the REFERENCE to find what colour it
# has at a given lightness and hue, and on your render to compare. Bands: shadows L* < 30, midtones 30..65, highlights >= 65. Families: see gaps.py. "grey" is chroma < 8.
#   --near HUE L [C]   for an element of yours with display hue HUE, lightness L* (and chroma C): the reference palette entry to match it to
#                      (same or nearest tone band, then the family nearest in hue that has at least 1 % of the frame; falls back to grey).
# Use it for elements that have no counterpart in the reference: take the reference's colour at a similar lightness and hue family.
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import labtools as lt
a = sys.argv[1:]
if not a: sys.exit(__doc__)
L, A, B = lt.load_lab(a[0]); sel = np.ones(L.shape, bool)
if '--box' in a:
    i = a.index('--box'); sel = lt.box_weights(L.shape, [float(x) for x in a[i+1:i+5]]) > 0.5
rows = []
for band in ('shadows', 'midtones', 'highlights'):
    tb = lt.tone_select(L, band) & sel
    for fam in list(lt.HUE_FAMILIES) + ['grey']:
        f = (np.hypot(A, B) < lt.CHROMA_MIN) if fam == 'grey' else lt.family_select(A, B, fam)
        s = lt.stats(L, A, B, tb & f)
        if s and s['share'] >= 0.003: rows.append((band, fam, s))
print(f"{'band':11s} {'family':8s} {'share':>6s} {'L*p50':>6s} {'hue':>5s} {'chroma':>6s}")
for band, fam, s in rows:
    print(f"{band:11s} {fam:8s} {100*s['share']:5.1f}% {s['L50']:6.1f} {s['hue']:5.0f} {s['chroma']:6.1f}")
if '--near' in a:
    i = a.index('--near'); hue, el = float(a[i+1]), float(a[i+2]); ec = float(a[i+3]) if len(a) > i + 3 and not a[i+3].startswith('--') else None
    def band_of(x): return 'shadows' if x < 30 else 'midtones' if x < 65 else 'highlights'
    order = {'shadows': 0, 'midtones': 1, 'highlights': 2}
    cand = [(abs(order[b] - order[band_of(el)]), abs(s['L50'] - el), b, f, s) for b, f, s in rows if f != 'grey' and s['share'] >= 0.01]
    best = None
    if cand:
        mind = min(c[0] for c in cand)
        near = [c for c in cand if c[0] == mind]
        best = min(near, key=lambda c: abs(lt.hue_diff(c[4]['hue'], hue)) + 0.2 * c[1])
    grey = [(abs(order[b] - order[band_of(el)]), b, s) for b, f, s in rows if f == 'grey']
    if best and abs(lt.hue_diff(best[4]['hue'], hue)) <= 70:
        _, _, b, f, s = best
        print(f"\nnearest reference colour for hue {hue:.0f}, L* {el:.0f}: {f} in the {b}: L* {s['L50']:.1f}, hue {s['hue']:.0f}, chroma {s['chroma']:.1f} ({100*s['share']:.1f}% of the frame)")
        print(f"  so move your element toward display hue {s['hue']:.0f}, chroma {s['chroma']:.1f}, L* about {s['L50']:.0f}" + (f" (it is now chroma {ec:.1f})" if ec is not None else ''))
    elif grey:
        g = min(grey)[2]
        print(f"\nthe reference has no colour (chroma >= {lt.CHROMA_MIN:g}) within 70 deg of hue {hue:.0f} at that lightness: it is grey there (chroma {g['chroma']:.1f}); bring your element down to about chroma {g['chroma']:.1f}")
