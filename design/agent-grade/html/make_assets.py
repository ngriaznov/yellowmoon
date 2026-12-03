#!/usr/bin/env python3
"""Copies and derives the pictures of design/agent-grade/ (task AG-02) from the synthetic drawings of design/reference-grade/html/assets/ (a drawn lakeside village,
a drawn harbour, and the drawn results). No photograph, no film still, nobody's likeness. Needs Pillow and numpy. Run: python3 -I make_assets.py. Not product code."""
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "reference-grade", "html", "assets")
DST = os.path.join(HERE, "assets")
os.makedirs(DST, exist_ok=True)


def src(n):
    return Image.open(os.path.join(SRC, n)).convert("RGB")


def save(im, name, q=84):
    im.save(os.path.join(DST, name), quality=q, optimize=True)


# the photo before, in the middle and after (1500 x 1000, as the photo cell shows them)
for n in ("scene.jpg", "scene-fitted.jpg", "scene-s50.jpg"):
    shutil.copy(os.path.join(SRC, n), os.path.join(DST, n))
shutil.copy(os.path.join(SRC, "reference-thumb.jpg"), os.path.join(DST, "reference-thumb.jpg"))

# the card thumbnails: after Main, after the global look, after the element nodes, final
t = lambda n: src(n).resize((300, 200), Image.LANCZOS)
main, glob, mid, fin = t("scene.jpg"), t("scene-global.jpg"), t("scene-s50.jpg"), t("scene-fitted.jpg")
for im, n in ((main, "t-main.jpg"), (glob, "t-global.jpg"), (mid, "t-mid.jpg"), (fin, "t-final.jpg")):
    save(im, n, 82)
# the rounds' thumbnails: a drawing of how the grade grew (illustrative, not a measurement)
mix = lambda a, b, k: Image.blend(a, b, k)
rounds = [mix(main, glob, 0.5), glob, mix(glob, mid, 0.6), mid, fin]
for i, im in enumerate(rounds):
    save(im.resize((240, 160), Image.LANCZOS), f"r{i}.jpg", 80)

# Show mask on People: the graded picture dimmed, the person's mask (the drawing's own subject layer) in the mask accent
base = np.asarray(src("scene-fitted.jpg")).astype(np.float32)
m = np.asarray(src("mask-subject.jpg").resize((1500, 1000), Image.BICUBIC).convert("L")).astype(np.float32)[..., None] / 255.0
pink = np.array([255, 95, 190], np.float32)
out = base * 0.62 * (1 - 0.6 * m) + pink * 0.6 * m
save(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), "show-mask-person.jpg", 84)
print("assets written")
