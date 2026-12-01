# labtools.py: the shared colour maths of the grading tools (display CIELAB of an sRGB picture, regions, statistics).
# Imported by measure.py, gaps.py, calibrate.py and hue_map.py. Python is run with -I, so a script adds its own folder to sys.path first.
import math
import numpy as np
from PIL import Image

_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WHITE = np.array([0.95047, 1.0, 1.08883])

# Display hue families (CIELAB hue angle of the display picture, degrees; lo <= h < hi, red wraps over 0).
HUE_FAMILIES = {
    'red': (345, 25), 'orange': (25, 65), 'yellow': (65, 100), 'green': (100, 170),
    'cyan': (170, 215), 'blue': (215, 280), 'purple': (280, 320), 'magenta': (320, 345),
}
# Tone bands on L* (the bands measure.py has always used).
TONE_BANDS = {'shadows': (0, 30), 'midtones': (30, 65), 'highlights': (65, 101), 'all': (0, 101)}
CHROMA_MIN = 8.0   # below this a colour is near grey: its hue means nothing and a chroma gap is not judged


def srgb_to_lab(rgb8):
    """rgb8: (H, W, 3) array of 0..255. Returns L*, a*, b* arrays (D65 white, as the display shows it)."""
    rgb = np.asarray(rgb8, dtype=np.float64) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def load_lab(path):
    im = np.asarray(Image.open(path).convert('RGB'))
    return srgb_to_lab(im)


def box_weights(shape, boxes):
    """boxes: one [x0, y0, x1, y1] or a list of them, in fractions of width and height. Returns a 0/1 float array."""
    H, W = shape
    if boxes and not isinstance(boxes[0], (list, tuple)):
        boxes = [boxes]
    w = np.zeros((H, W))
    for x0, y0, x1, y1 in boxes:
        w[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = 1
    return w


def mask_weights(shape, path):
    H, W = shape
    m = Image.open(path).convert('L').resize((W, H))
    return np.asarray(m, dtype=np.float64) / 255.0


def hue_of(a, b):
    return (math.degrees(math.atan2(b, a)) + 360) % 360


def hue_diff(h1, h2):
    """Signed circular difference h1 - h2 in (-180, 180]."""
    d = (h1 - h2 + 180) % 360 - 180
    return 180.0 if d == -180 else d


def family_of(h):
    for name, (lo, hi) in HUE_FAMILIES.items():
        if (lo <= h < hi) if lo < hi else (h >= lo or h < hi):
            return name
    return 'red'


def family_select(A, B, family, min_chroma=CHROMA_MIN):
    """Boolean array: pixels whose display hue is in the family and whose chroma is at least min_chroma."""
    lo, hi = HUE_FAMILIES[family]
    h = (np.degrees(np.arctan2(B, A)) + 360) % 360
    ok = (h >= lo) & (h < hi) if lo < hi else (h >= lo) | (h < hi)
    return ok & (np.hypot(A, B) >= min_chroma)


def tone_select(L, tone):
    lo, hi = TONE_BANDS[tone]
    return (L >= lo) & (L < hi)


def stats(L, A, B, sel):
    """Statistics of the selected pixels: L* p10/p50/p90, mean a*, b*, mean-colour hue, mean per-pixel chroma. None when under 20 pixels."""
    n = int(sel.sum())
    if n < 20:
        return None
    l, a, b = L[sel], A[sel], B[sel]
    am, bm = float(a.mean()), float(b.mean())
    return dict(n=n, share=float(sel.mean()), L10=float(np.percentile(l, 10)), L50=float(np.percentile(l, 50)),
                L90=float(np.percentile(l, 90)), Lmean=float(l.mean()), a=am, b=bm,
                hue=hue_of(am, bm), chroma=float(np.hypot(a, b).mean()), mean_chroma=math.hypot(am, bm))
