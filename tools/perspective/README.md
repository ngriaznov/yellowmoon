# Perspective-correction check (PC-05, `docs/40` section 8: PC-G3, and PC-G2 from the outside)

Test tooling only: neither the app nor `ym` runs Python. Compares the corrected export of `ym` with its
uncorrected export warped by OpenCV, with the matrix worked out here from the numbers of the settings and
the focal length (`geometry.py` is `docs/40` sections 2.1 to 2.5 written again; it shares no code with
the Rust or the TypeScript). All photos are made here, no download.

| File | Purpose |
|---|---|
| `check.py` | The whole check: the synthetic cases by group, `--real a.RAF ...` for real files (read only), the drawn lines. Exit 1 on a miss. |
| `geometry.py` | Focal length in pixels, the projective map, the crop canvas, the limits, the whole pixels an export holds, lines to angles. |
| `dng.py` | A linear DNG written by hand (with EXIF orientation and 35 mm focal length), a textured scene and drawn lines. |
| `metrics.py` | CIEDE2000, the OpenCV warp, the sub-pixel offset of small patches, the angle of a drawn line. |
| `sharpness.py` | A report, no gate: the fine detail of `ym`'s export as Vertical passes the sampler's kernel switch, against both OpenCV warps (`--ym`, `--f35` or `--raf`, `--output-sharpening`, `--picture`). |
| `exif.py` | The 35 mm focal length of a Fujifilm RAF, in the order of `docs/40` 2.2. |
| `test_perspective.py` | Tests of the above (`python3 -m unittest discover -s tools/perspective`). |

## How the comparison is made

* **Exports.** 16-bit TIFF, `--cpu`, the neutral look, output sharpening 0, no node that works on the
  output grid. The uncorrected export is the whole canvas; the corrected one is a frame inside the corrected
  photo, which `ym` then takes as it is. At full resolution the frame's origin is rounded to a whole pixel,
  and one output pixel is one crop-canvas pixel.
* **Space.** The sampler works on linear camera RGB, before the colour. The finished picture is all an
  outside program can have, so it is decoded to linear sRGB before the warp (display-linear is the nearest to
  the sampler's space; warping the encoded values adds 0.1 to the 99th percentile) and encoded again.
* **Interpolation.** `cv2.warpPerspective` with `INTER_CUBIC`, at twice the size each way, averaged down with
  `INTER_AREA`. `warpPerspective` takes one sample per pixel and has no anti-aliasing. The sampler switches
  from Catmull-Rom to an average of sub-samples once the map shrinks any part of the photo by more than 1.25
  (`docs/17`), so against one sample a strongly corrected export reads as sharper in the reference than in
  the export. Every case also prints the one-sample numbers; the verdict is the anti-aliased reference's.
* **Measures.** Median and 99th percentile of CIEDE2000 away from the border (8 px), limits 0.3 and 2; the
  export's size to the pixel; and the offset of textured patches, found by Gauss-Newton on grey values with
  a gain and an offset, which does not depend on colour (reported, no limit).
* **Floor.** The same comparison for Straighten only, without a correction. What is left there is the order
  of warp and colour, which the correction cannot be better than.
* **Lines.** Upright and level lines as a tilted camera sees them, drawn into a DNG; the angles are solved
  from their ends here; each line in the export is found row by row and fitted (limit 0.02 degrees).

## Run

```
python3 -m venv V && V/bin/pip install -r tools/perspective/requirements.txt
cargo build --release -p ym-cli
V/bin/python3 -m unittest discover -s tools/perspective
YELLOWMOON_DATA=$PWD/data V/bin/python3 -I tools/perspective/check.py --ym target/release/ym
```

`--calm` renders real files without sharpening and with full noise reduction, to see what noise does.
`--groups angles lines` runs some groups; `--variants` also warps encoded, with Lanczos and bilinear;
`--json FILE` writes the numbers. The CI job is `perspective-oracle`.
