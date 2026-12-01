# measure.py <image.jpg> [--box x0 y0 x1 y1] [--mask mask.png]
# Prints CIELAB statistics of an image or of a region (box in fractions 0..1 of width and height; mask: white = counted).
# Use it on your render and on the reference to compare numbers: lightness percentiles, the colour of shadows, midtones and highlights, and a region's mean colour.
# The maths is in labtools.py (shared with gaps.py).
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import labtools as lt
a = sys.argv[1:]; img = a[0]; box = None; mask = None
if '--box' in a: i = a.index('--box'); box = [float(x) for x in a[i+1:i+5]]
if '--mask' in a: i = a.index('--mask'); mask = a[i+1]
L, A, B = lt.load_lab(img)
w = np.ones(L.shape)
if box: w = lt.box_weights(L.shape, box)
if mask: w = w * lt.mask_weights(L.shape, mask)
sel = w > 0.5
if sel.sum() < 50: print("region too small"); sys.exit(1)
Ls, As, Bs = L[sel], A[sel], B[sel]
def stats(name, s):
    if s.sum() < 20: print(f"{name:10s}  (few pixels)"); return
    a_, b_ = As[s].mean(), Bs[s].mean(); c = math.hypot(a_, b_); h = lt.hue_of(a_, b_)
    cm = np.hypot(As[s], Bs[s]).mean()
    print(f"{name:10s}  share {100*s.mean():5.1f}%  L* {Ls[s].mean():5.1f}  a* {a_:6.1f}  b* {b_:6.1f}  mean-colour chroma {c:5.1f} hue {h:5.1f} deg  mean chroma {cm:5.1f}")
print(f"pixels {sel.sum()}  L* p2 {np.percentile(Ls,2):.1f}  p10 {np.percentile(Ls,10):.1f}  p50 {np.percentile(Ls,50):.1f}  p90 {np.percentile(Ls,90):.1f}  p98 {np.percentile(Ls,98):.1f}")
stats('all', np.ones_like(Ls, bool))
stats('shadows', Ls < 30); stats('midtones', (Ls >= 30) & (Ls < 65)); stats('highlights', Ls >= 65)
print("(CIELAB of the display picture: hue 0 = magenta-red, ~60 = orange, ~90 = yellow, ~140 = green, ~200 = cyan, ~280 = blue. This is NOT the node hue of Colour Uniform: see effects.md / hue_map.py)")
