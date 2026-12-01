# mask2img.py base.jpg dark.jpg bright.jpg dark_full.jpg bright_full.jpg out.png
# Mask estimate from two probes of the node's masks, a -4 EV one (shows bright areas) and a +4 EV one (shows dark areas), each compared with the SAME probe
# without any mask (dark_full, bright_full) and with the node's input (base): m = (base - dark) / (base - dark_full), or (bright - base) / (bright_full - base).
# Normalising by the unmasked probe matters: the display compresses highlights, so a -4 EV probe turns a white sky only from L* 99 to about 90, and a plain
# ratio would show a fully selected sky as barely selected. Per pixel the probe with the bigger full effect is used; where neither changes the pixel
# (pure black, or clipped both ways) the mask is unknown and drawn mid grey (0.5, a flat grey).
import sys
import numpy as np
from PIL import Image
def y(p):
    a = np.asarray(Image.open(p).convert('RGB'), dtype=np.float64) / 255.0
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); return a @ [0.2126, 0.7152, 0.0722]
b, d, u, df, uf = (y(p) for p in sys.argv[1:6])
dd, du = b - df, uf - b
md = np.clip((b - d) / np.maximum(dd, 1e-9), 0, 1); mu = np.clip((u - b) / np.maximum(du, 1e-9), 0, 1)
m = np.where(dd >= du, md, mu)
unknown = np.maximum(dd, du) < 0.004
m = np.where(unknown, 0.5, m)
Image.fromarray((m * 255 + 0.5).astype(np.uint8)).save(sys.argv[6])
