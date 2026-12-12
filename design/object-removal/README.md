# Object Removal node mockups

Mockups for the Object Removal node (node kind `removal`; the spec is `docs/37-object-removal.md`; task OR-03, 2026-12-12, waiting on the owner's review OR-H2). Same method as `design/relight/` and `design/blur/`: pages at 1440 x 900 built from the app's captured DOM and CSS, shot at 2x to JPEGs. `docs/37` wins wherever the two differ; `mockup-notes.md` lists what the drawings decided, what the sketch found and the questions for the owner.

**The pictures are drawings, and the pictures of the result are computed.** The scenes are synthetic (no photograph, nobody's likeness): a sky with six dust specks and a wire, a street with a bin, a painted arrow and a lane line, a stylised face (cropped from the Relight head drawing) with a mole and a hair, and a fence. Every "after" picture is the maths of `docs/37` section 4 (gather and blend, tone membrane by mean-value coordinates, grain) applied by `html/removal_ref.py` (numpy). **Fill is a stand-in** (`fill_standin`: strips of the hole copy one horizontal shift of the photo, chosen on a blurred rim): the fill method is chosen after OR-02, so the Fill pictures show colour and texture, not what the real method will give.

| File | What it shows |
|---|---|
| `01-add-node-menu.jpg` | The Add node menu with Object Removal |
| `02-new-node.jpg` | A new node: empty list, Tools card, the Spot cursor |
| `03-dust-on-a-sky.jpg` | Six spots and a wire: the list, Show mask, outlines, a selected spot with its source |
| `04-heal-on-a-face.jpg` | A mole and a hair: source outline joined by a line, Refresh, Reset source, "Copying from skin only." |
| `05-brush-along-a-road-marking.jpg` | A thin Brush stroke in pieces, each with its source strip |
| `06-object-click-on-a-bin.jpg` | An Object click: the pill, the outline, Grow and Edge, Finding... |
| `07-fill-and-where-it-fails.jpg` | Sheet: a Fill that works (street) beside one that fails (fence), with the error numbers |
| `08-show-spots.jpg` | Show spots at Threshold 50 on the sky |
| `08b-show-spots-thresholds.jpg` | Sheet: Threshold 25, 50 and 75, the result, and Show spots on the output |
| `09-card-and-panel-states.jpg` | Sheet: card states and every panel state of `docs/37` 6.2 |
| `10-removals-list.jpg` | The list with eight rows |
| `11-method-control.jpg` | Sheet: Method Auto, Heal, Fill and the line under it; the measured 352 px fit |
| `12-simple-view.jpg` | The simple view notice |
| `states.jpg` | Sheet: the card glyph beside the Bypass glyph, and the copy of every tooltip and note |

The app screens are 2880 x 1800; `07`, `08b`, `09`, `11` and `states` are full-page sheets at 1.5x.

## Files

- `html/pages/*.html` are the screens as pages. They load the app's compiled stylesheet and the other mock-ups' sheets from `design/mixers/html/`, `design/nodes/html/`, `design/skin/html/` and `design/colour-uniform/html/cc.css`, then `html/or.css` (the few new pieces). The pictures come from `html/assets/`; keep the folders together.
- `html/removal_ref.py` is a numpy sketch of the node's maths. **It is not product code**: the product's reference is Rust (OR-05 and later). `python3 -I removal_ref.py` runs 13 property checks (outside the hole unchanged, weight 1 inside and 0 outside, the ramp outside the hole, mean-value weights sum to 1, linear precision, a constant rim mismatch removed, an exact copy with tone and grain off, same bytes twice, the noise statistics and seeding, the Auto rule, the Show spots threshold, the deterministic Heal search).
- `html/removal_demo.py` draws the scenes, runs the sketch and writes the pictures and `assets/numbers.json`; `html/build.py` writes the pages (Python 3, `bs4`; it imports the Colour Uniform, skin and mixers builders); `shoot.mjs` renders them; `measure.mjs` measures the panel and writes `assets/panel-heights.json`.
- To rebuild, in this folder (Playwright is found through `NODE_PATH`; if it wants another Chromium build, set `PLAYWRIGHT_BROWSERS_PATH` and do not run `playwright install`):

```
python3 -I html/removal_ref.py    # the property checks
python3 -I html/removal_demo.py   # numpy, scipy and PIL; about 75 s
node measure.mjs                  # panel heights and the fit; then run build.py again
python3 html/build.py
node shoot.mjs                    # or: node shoot.mjs 03 08
```

None of it is product code (`AGENTS.md` rule 6).
