# Perspective correction mock-ups

Mock-ups for the Perspective card of the Crop panel (`docs/40-perspective.md` sections 1 to 3; task PC-02; approved by the owner on 2027-01-01, PC-H2). Pages at 1440 × 900 built from the app's own DOM and CSS, shot at 2× to JPEG. `docs/40` wins wherever the two differ; `mockup-notes.md` lists what the drawings decided and the open questions. **Nothing here is product code.**

| File | What it shows |
|---|---|
| `01-panel-at-rest.jpg` | The Crop panel with the Perspective card under Frame |
| `02-first-line-magnifier.jpg` | Draw lines on, the first line being dragged, the magnifier at 100 % |
| `03-two-vertical-lines.jpg` | Two vertical lines: the walls upright, the frame inside, Vertical +14.5°, Straighten −0.3° |
| `04-four-lines.jpg` | Two lines of each kind: Vertical +0.2°, Horizontal +14.5°, Straighten −1.4° |
| `05-selected-and-crossing.jpg` | A selected line with its ends, and a third line refused because it crosses the second |
| `06-limit.jpg` | Two vertical lines that ask for 50.1°: Vertical stops at +30.0° and the card says so |
| `07-card-states-and-small-window.jpg` | Sheet: the card at rest, lines on, filled in, limit; the panel at 1180 × 760 |
| `08-before-and-after.jpg` | Sheet: before, full correction, Amount 80 %, Aspect +12, and what is exported |

## Photos

All three are CC0 files from [raw.pixls.us](https://raw.pixls.us/) (the listing states CC0 for each), rendered by `ym render` with the Signature look. The raw files are not committed.

| Use | File | SHA-256 |
|---|---|---|
| Church (Fujifilm X100VI, 23 mm, 35 mm equivalent) | `https://raw.pixls.us/data/Fujifilm/X100VI/DSCF0076.RAF` (pinned in `tools/fetch/raf-samples.json`) | `7f19c7c5914542b91829ac2e41c8d4c10e414b28b0f7a793001e1a979c8c6056` |
| Kitchen (Fujifilm X-E1, 18 mm, 27 mm equivalent) | `https://raw.pixls.us/data/Fujifilm/X-E1/DSCF6490.RAF` | `0fa01fa1a674bcfa40f659225b4e66c5bedf15d2f78407ca1966dc8f38cd0e9f` |
| Tower, the limit (Fujifilm X70, 28 mm equivalent), turned upright, +1.3 EV and Shadows +40 | `https://raw.pixls.us/data/Fujifilm/X70/DSCF8848.RAF` | `4f9c33fde578addebda991c37d26551b46fab8f592c74f7192560a05ec08d577` |

The filmstrip thumbnails (`html/assets/thumb*.jpg`) are the camera previews of the church and the kitchen, a piece of the tower's render, and the previews of five more CC0 RAF files from raw.pixls.us (X100F, X-T1, X-T10, X10, X20).

## Method

- `html/capture/` takes the DOM and CSS from the running app on its mock (Crop open, at 1440 × 900 and 1180 × 760) and renders the Crop panel with the app's `Card`, `Button`, `Slider`, `ResetLink`, `KeyHint` and `RowNote` in each state. The results are in `html/base/`.
- `html/geometry.py` is a numpy sketch of `docs/40` section 2: lines to angles, the projective map, the crop canvas, the largest frame, the warp. The pictures and the slider values are its output (`html/assets/values.json`).
- The line ends were placed by eye on edges of the 2400 px renders and moved onto the strongest gradient by `html/refine.py`.
- The magnifier is a 336 × 336 px piece of the full render shown at 168 × 168 px, one photo pixel per screen pixel at 2×.

## Rebuild

From the repository root, after `npm ci`, with the three raw files and a built `ym`:

```
ym render DSCF0076.RAF --out r        # r/*.jpg   -> renders/church_full.jpg
ym render DSCF6490.RAF --out r        # r/*.jpg   -> renders/kitchen_full.jpg
ym render DSCF8848.RAF --exposure-offset 1.3 --shadows 40 --out r   # turn 90° anticlockwise -> renders/tower_full.jpg
npx vite --port 1433 --strictPort &
node design/perspective/html/capture/capture.mjs
cd design/perspective
python3 -I html/build.py --renders /path/to/renders   # numpy, scipy, Pillow, bs4
node shoot.mjs && python3 -I html/build.py && node shoot.mjs 07   # the second pass puts the measured heights on sheet 07
```

Playwright uses the Chromium in `/opt/pw-browsers`; never run `playwright install`.
