#!/usr/bin/env python3
"""Writes the samples LibRaw reads from a DNG as little-endian u16 (raw_image for a mosaic or a
grey raw, an unscaled linear postprocess for a three-plane LinearRaw), for the G1 test
`crates/ym-raw/tests/dng_public.rs`.

    python3 -I dng_libraw_samples.py <file.dng> <out.u16>

Exit status 3 when the file's layout cannot be compared this way.
"""
import sys

import numpy as np
import rawpy

raw = rawpy.imread(sys.argv[1])
try:
    samples = raw.raw_image
    if samples.ndim != 2:
        raise ValueError
except Exception:  # noqa: BLE001
    samples = raw.postprocess(
        output_bps=16, no_auto_bright=True, gamma=(1, 1), user_flip=0, no_auto_scale=True,
        use_camera_wb=False, user_black=0, bright=1.0, output_color=rawpy.ColorSpace.raw,
        highlight_mode=rawpy.HighlightMode.Clip,
    )
    s = raw.sizes
    if (s.top_margin, s.left_margin) != (0, 0) or samples.shape[:2] != (s.raw_height, s.raw_width):
        sys.exit(3)
np.ascontiguousarray(samples, dtype="<u2").tofile(sys.argv[2])
