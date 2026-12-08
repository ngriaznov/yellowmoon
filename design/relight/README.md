# Relight node mockups

Mockups for the Relight node (node kind `relight`; the spec is `docs/36-relight.md`; task RL-03, 2026-12-08, waiting on the owner's review RL-H2). Same method as `design/blur/`, `design/colour-uniform/`, `design/mixers/` and `design/skin/`: pages at 1440 × 900 built from the app's captured DOM and CSS, shot at 2× to JPEGs, the graph at 100 % zoom. `index.html` walks through the pictures. `docs/36` wins wherever the two differ; `mockup-notes.md` lists what the drawings decided, what the sketch found and the questions for the owner.

**The pictures are drawings, and the pictures of the result are computed.** The repository holds no licence-clean photograph that suits relighting, so the two scenes are **synthetic**: a stylised head and shoulders against a wall with a lamp, and an architectural street (nobody's likeness, no third-party image, none of the owner's photographs). Both are built from simple shapes with **known surfaces** (their own normals and heights) in linear light, by `html/relight_demo.py`. Every "after" picture is **the maths of `docs/36` §3 and §4 applied to those scenes** by `html/relight_ref.py` (numpy): the node's surface is a stand-in for MoGe-2's output (the shapes' own normals and places, softened as a network's are, refined to the picture by the guided filter), then the light (Fill's occlusion by a GTAO-style horizon search), then the node's grade through the key `m · L`. RL-03b (after the owner's decisions of 2026-12-08) redrew every page and added Fill; the head now has more relief (a nose, eye sockets, a set-back neck, two arms). The display transform is a simple filmic curve and the sRGB encoding, not the product's. A real photograph would replace them in the final screenshots (RL-20).

| File | What it shows |
|---|---|
| `01-directional.jpg` | A new node: the Relight tab with the four-segment Type control, the light ball and its Azimuth, Elevation and Softness sliders, the View card (no Surface card), the line to the Light and Colour tabs; the fill from the upper left |
| `02-point.jpg` | Point: the source handle and its Reach ring on the photo, Pick position, Height and Reach; a warm pool near the lamp |
| `03b-fill.jpg` | **New.** Fill: the Type control with Fill chosen, the ball with its dot on the top rim, Azimuth, Elevation, Spread 0, Occlusion 60, Radius 20; the head under a +1 EV Fill from above |
| `03c-fill-occlusion.jpg` | **New.** Sheet: Occlusion 0 and 60 side by side, crops of the face, chin and arm, Show light, the visibility plane, the difference, numbers, and the street under Fill |
| `03-spot.jpg` | Spot: source, target, the line and the cone's outline on the street; Beam angle and Edge softness |
| `04-mask-tab.jpg` | The Mask tab with a People row and a Depth row (subtracted) |
| `05-show-surface-map.jpg` | Show surface map: the surface as colours `(n + 1) / 2` |
| `06-show-light.jpg` | Show light: the key `m · L` as grey, with the People row on |
| `07-add-node-menu.jpg` | The Add node menu with Relight after Blur |
| `08-simple-view.jpg` | The simple view: no controls, the existing notice |
| `09-plus-and-minus.jpg` | Sheet: the Exposure trim +1 and −1 EV (shade) with the same light, the key, and measured numbers |
| `09b-light-and-colour-tabs.jpg` | Sheet: the Relight, Light and Colour tabs side by side (Exposure trim as the strength, Temperature as the colour), and what the trims do through one light |
| `10-failures.jpg` | Sheet: hair edge, glasses and sky, each before, relit and the surface used, from a depth map with a network's faults |
| `states.jpg` | Sheet: card states, the light ball in seven states, eight panel states, and the copy of every tooltip and note (drafts) |

`01` to `08` (and `03b`) are 2880 × 1800; `03c`, `09`, `09b`, `10` and `states` are full-page sheets at 1.5×. `10` is the first plan's depth-derived surface, kept as history.

## Files

- `html/pages/*.html` are the screens as pages. They load the app's compiled stylesheet and the other mock-ups' sheets from `design/mixers/html/`, `design/nodes/html/`, `design/skin/html/` and `design/colour-uniform/html/cc.css`, then `html/rl.css` (the few new pieces: the light ball, the Pick rows, the sheets). The pictures come from `html/assets/`; keep the folders together.
- `html/relight_ref.py` is a numpy sketch of the node's maths. **It is not product code**: the product's reference is `ym_color::relight` (RL-06), in f64 in Rust. `python3 -I relight_ref.py` runs the properties of `docs/36` §9 that apply to a sketch and prints their numbers (30 lines: the 15 of RL-03, then Fill's law and the occlusion: L in 0..1, monotonic in N·Lv, Spread 0 the hemisphere law, Spread 100 keeping half, Fill as a wrapped Lambert with w = 1 + 2a, a flat plane and a dome with no occlusion, a deep groove more than a shallow one, sky reads open, same bytes twice, Occlusion 0 the identity. The first 15: Exposure 0 is the input's bits, a key of 0 is the input, +1 EV through a key of 1 is twice the linear value and −1 EV half, shade is the exact opposite of light, a key of 0.5 is the corrector's blend and about half a stop, a flat normal under a 90° light is 1 everywhere, mirror symmetry, the falloff window and the cone, no NaN, and source A on a hemisphere).
- `html/relight_demo.py` draws the scenes and writes the pictures, the light ball and the cone outline into `html/assets/`, and `assets/numbers.txt` and `numbers.json` (the numbers the pages print); `html/build.py` writes the pages (Python 3, `bs4`; it imports the Colour Uniform, skin and mixers builders); `shoot.mjs` renders them. Python is design tooling only (`AGENTS.md` rule 6): neither the app nor `ym` runs it.
- To rebuild, in this folder (Playwright is found through `NODE_PATH`; if it wants another Chromium build, point `PLAYWRIGHT_BROWSERS_PATH` at a folder with the installed build and do not run `playwright install`):

```
python3 -I html/relight_demo.py   # numpy, scipy and PIL; about 30 s
python3 html/build.py
node measure.mjs                  # the panel heights and the four-segment fit (writes assets/panel-heights.json; then run build.py again)
node shoot.mjs                    # or: node shoot.mjs 01 09
```

None of it is product code.
