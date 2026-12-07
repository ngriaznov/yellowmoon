# 16 · Risks and design choices

This file lists the open risks of the project with their mitigations, then the standing design choices with the reason for each, grouped by area. A choice is written as the current fact; the algorithm, the constants and the measurements are in the spec named at the end of each entry.

## Risks

### Colour accuracy

| Risk | Effect | Mitigation |
|---|---|---|
| ALEXA curve estimate is off by more than 5% | emulated colour drifts, mostly in saturated reds and greens | ensemble spread published; validate against the HdM and CIC 2015 curves if obtainable; swap in measured data if released |
| Far-red tail above 660 nm is unconstrained | skin and red fabrics under tungsten may render wrong | ensemble variants for the tail; targeted review of skin under tungsten (M1-H5) |
| Estimate pulled toward the stills-camera prior | real Sony-to-ALEXA differences understated | prior variants without Sony bodies (already within 2.6% RFSE); compare with ARRI-rendered sample footage offline |
| Light class is hard to estimate from RGB alone | wrong map under LEDs and fluorescents | blend maps by class probability; light presets in the Colour tab; as-shot white balance prior |
| Kelvin readout differs between measured and stand-in bodies | the A1 reads a daylight photo near 5200 K, a measured body near 4650 K, because Sony's Kelvin presets sit about 30 mired warmer than the published curves place them | the white scale moves the light class, the mired of the sensor map and the ARRI matrix, not the neutral, which Auto balances exactly (0.22 to 0.31 median ΔE00 on three A1 photos); `docs/03` |
| No controlled captures in V1 | illuminant, noise and lens accuracy on the A1 is validated only indirectly (synthetic scenes, other cameras, oracles) | public-data gates per `docs/13`; noise biased toward over-estimating; captures in V2 tighten the A1 numbers |
| Few openly licensed A1 photos | the golden set is thin on scene and light variety | three licence tiers (`docs/test-photo-sources.md`); A1 II and A7R IV-family files as stand-ins; the maintainer's own photos |
| Other apps render our DNGs differently | the look's tone differs outside Lightroom | look baked into pixels; full-size preview; per-app behaviour documented (`docs/09`) |
| CIE-derived tables | fitted sensor-map and white coefficients derive from CIE data (CC BY-SA 4.0) and might count as derived data | only fitted coefficients ship, never the SPDs; [HUMAN M1-H4] confirms, or fitting restricts to blackbody and daylight formulas plus our own SPDs (`docs/14`) |

### Platform and GPU

| Risk | Effect | Mitigation |
|---|---|---|
| Metal surface under a transparent Tauri webview | flicker, input routing or resize glitches | the native viewport has a checklist on a Mac (`docs/11`); a fallback of PNG frames with a Display P3 profile over `ym-frame://` exists for other systems and for a native view that fails |
| wgpu's Apple wide-gamut support depends on upstream fixes | colour shifts in Display P3 output | pin the wgpu version; compare P3 output against exported files |
| GPU limits on 50 MP frames | crashes or slow previews on smaller GPUs | tiled device pipeline (f32 planes, 512 px view tiles, 1024 px export tiles, rectangles above 2.5 Mpixel split by a rule that does not depend on the device); CPU fallback; memory budget from device limits |
| burn API churn | rework on upgrades | ONNX models as the stable artefact; ort as fallback runtime |
| No physical GPU on CI runners | speed and Metal behaviour on real hardware are not covered in CI | lavapipe job for correctness; Metal correctness on GitHub's Apple-silicon runners (`mac-gpu.yml`, macOS 14 and 15); timings on a Mac before each gate (M0-H4) |
| Device and CPU renders differ within tolerance | the adaptive ratio demosaic is not bit-identical on the device (a direction test that ties in f64 can flip in f32: worst 1.55e-2 of white on real mosaics); method A's thresholds and the output-sharpening halo limiter flip at a few samples (median about 1e-4 ΔE00 and worst 0.03 on a real photo, up to 1.9 on synthetic chart edges) | exports stay byte-identical between the app and `ym` on one machine; golden hashes pin the CPU reference; GPU renders are checked against it within the golden gates (median 2.2e-4, p99 6.9e-2, worst 6.5, share over 8 codes 4.3e-2); kernel parity is judged against an f32 emulation of the oracle (`docs/17-gpu.md`) |
| Apple Auto answers vary between Macs and macOS updates | the same photo can get other automatic values on another Mac | the answer is a step from fixed lists mapped by a fixed table; `ym` and the export metadata record which model chose the values; with Default Auto chosen the rule is used (`docs/19`) |
| Claude Code and Antigravity answers differ from run to run, and the programs send a picture to a cloud service | no temperature or seed exists; the photo's picture goes to Anthropic or Google through the person's own program, with a consent first | the answer is bounded by the same fixed form and table; every export records the provider, the program's version and the model and says `reproducible: false`; the pinned `ym:Settings` reproduce the picture; Yellowmoon opens no connection itself (`docs/22`) |

### Data and decoding

| Risk | Effect | Mitigation |
|---|---|---|
| ARRI changes download URLs or objects to automated access | the import wizard breaks | import from file is the primary path; the wizard opens ARRI's page rather than deep links |
| Some Sony variants decode wrongly (older bodies, cRAW quirks, M/S) | wrong colour or artefacts | every corpus file checked against LibRaw in CI; clear message for anything unverified |
| ARW 6.0 codec: undocumented, hard-coded constants, possible Sony patents | A7 V and A7R VI compressed files do not open, or decode wrongly | ship last behind a feature flag; check against LibRaw master and lightcraft; ask Sony; clear message meanwhile |
| Lossless M/S files are not Bayer | emulation is approximate | reduced path, flagged in the app |
| Noise estimate off on textured or filtered files | over- or under-smoothing | texture fallback, filtered-file check, bias toward over-estimating, σ jitter in training |
| Training compute unavailable | the learned demosaic and denoise network slips | small models (hours on one GPU); Apple MPS fallback; the classical path ships regardless |

### Legal and release

| Risk | Effect | Mitigation |
|---|---|---|
| Updater signing key lost or leaked | installed copies cannot update, or a third party could ship updates | key generated once, kept outside the repository, backed up in the maintainer's password manager; never logged |
| No Apple Developer ID | macOS asks the user to allow the app on first launch | ad hoc signature; the README and the cask caveat say how to allow it; revisited before 1.0 (`docs/12` Signing) |
| Yellow Moon Post Production (Northern Ireland) works in a neighbouring field | naming dispute in the UK | trademark clearance search (EUIPO/TMview, INPI, WIPO, UK IPO; classes 9 and 42) or an attorney before announcing |
| Patent US 11948279 | claim against the joint demosaic+denoise network | freedom-to-operate check before 1.0; the classical path is the fallback |
| Patent leads for the raw algorithms (`research/raw-algorithms-prior-art.md` §2.2: Kodak, Epson, Sony, Apple and IBM families; diffraction restoration filters) | the adaptive ratio demosaic is the default and the diffraction and sharpening stages ship | freedom-to-operate check before 1.0 (M4-H4); the survey records where each piece comes from; Menon stays selectable |
| Creative Commons' conservative reading asks that models based on ShareAlike content share its licence | weights trained on CC BY-SA data could be claimed to carry that licence | such weights are themselves CC BY-SA 4.0, in separate data files (`docs/14` rule 5) |
| The author of the film profiles says a tool "directly inspired by its methods" is a derivative of his GPL-3.0 code (README, `CITATION.cff`) | a Film node built from his profiles could be claimed to need the GPL | our own engine written from the papers and data sheets (code read only for the profile format and the order of the stages), headers naming sources, a shingle check, only the CC BY-SA 4.0 profiles shipped, and the owner writes to him before the engine is built (`docs/24` §3.1, §7, §9 item 1; `docs/14`) |

## Open items

| Item | Status |
|---|---|
| ML runtime: burn on the shared wgpu device, or ort with CoreML | the benchmark harness is `crates/ym-ml/examples/bench.rs`; the rule is in `docs/07` (ort only if at least 20% faster on the 50 MP frame time); it needs M1 and M3 numbers (M0-H4). No trained network ships yet, so the classical path runs everywhere |
| Speed of the device path on a physical Mac | not measured; a stage that is slower on the device than on the CPU goes back to the CPU (M0-H4) |
| Mac-only checks of the native viewport, full screen and removal | checklists in `docs/11`; they need a Mac (M0-H4) |
| R8 default capture sharpening | Richardson–Lucy is the default; diffraction deconvolution is implemented and not selectable. The maintainer decides from the A/B crops in `testdata/capture_sharpen_ab`; numbers in `docs/05` R8 |
| CIE-derived coefficient tables | M1-H4, see the risk above |
| Trademark clearance and the two patent checks | before announcing and before 1.0 |
| Name of the Signature look | the name can change; only the `name` in `data/looks/builtin/signature.json` then changes (M3-H1) |

## Design choices

### Product and scope

- **Free and open source under Apache-2.0.** Everything shipped is compatible with that licence, so the app has no non-open dependency. ARRI's Look Library stays on the user's machine and is imported at runtime; ARRI's display LUTs are not imported at all (owner, 2026-10-29, `docs/02` C12). `docs/14`.
- **Camera colour comes from published measurements only (V1).** Weta's curves for 11 Sony bodies (rawtoaces-data, Apache-2.0); every other body uses a same-sensor sibling's profile or the A7R IV profile. Our own measurements are V2 work, so V1 needs no test shoot. `docs/03`, `docs/validation-data.md`.
- **The default render has to give ARRI-like colour without adjustment.** The app is meant to beat a camera raw processor plus a static ARRI-like LUT; a local-only comparison against commercial LUT pipelines (never committed) shows where per-photo stages help. `docs/00-overview.md`, `research/dynamic-vs-lut-2026-10-14.md`.
- **The command-line tool is called `ym`.** The binary, the Homebrew cask link, "Install Command-Line Tool…", the help text and the `ym doctor` request in the issue template use it; the crate stays `ym-cli`. Inside the bundle the sidecar is `Contents/MacOS/ym`, which does not collide with the `Yellowmoon` main binary on case-insensitive file systems.
- **The repository is `github.com/ngriaznov/yellowmoon`**, on the maintainer's personal account like plugout.

### Platform, signing and release

- **The oldest supported system is macOS 14 Sonoma.** The dark glass interface's CSS needs WebKit 16.4, which macOS 14 ships (Safari 17) and 12 and 13 have only after a Safari update. `minimumSystemVersion` is 14.0, the cask says `>= :sonoma`, the build target is Safari 17, and there are no CSS fallbacks for older Safari.
- **There is no Apple Developer ID.** The bundle is signed ad hoc and the README says how to allow the app once, as for plugout. `docs/12` Signing, `docs/release-signing.md`.
- **Downloads are GitHub Releases.** Every build that goes out for testing is the next 0.1.x version: `tools/release/bump-version.sh patch`, a CHANGELOG section, a push to `main`. `release.yml` publishes the universal disk image with the CHANGELOG section as notes and every asset the in-app updater needs (`.app.tar.gz`, `.sig`, `latest.json`). It refuses to release without the updater signing key, so no version ships that could not update itself. `build.yml` makes test builds by hand.
- **The maintainer generates the updater signing key.** The build environment is ephemeral and cannot set repository secrets. The private key and its password live in GitHub secrets and in one local backup file outside the repository, never in the repository, logs or issues. The commands are in `docs/release-signing.md`.

### Interface

- **The shell is Tauri with a React webview; the interface is dark glass built on glasscn.** glasscn's components (MIT, a shadcn registry; `src/components/glass/`) on Tailwind 4 and Radix, in the layout of `design/mockups/`, every control a glasscn component, visual reference `design/screenshots-c2/`. The mockups draw the pre-glass look; `docs/11-ui.md` wins where they differ.
- **GUI toolkits have to be Apache-2.0 compatible.** Slint is not used: its free licence for an app (Royalty-free 2.0) is not an open-source licence (attribution required, no embedded use), and GPLv3 and the paid licence are excluded for the same reason. A toolkit trial uses a licence-clean candidate such as egui (MIT or Apache-2.0). An sRGB-only photo view is acceptable if a toolkit cannot show Display P3, because the default export is sRGB.
- **The ground is neutral graphite.** A still aurora of three grey blobs on a near-black paper (`#0f0f10`, also the window's background and the letterbox of the core's frames), with every hue taken out of the ground, the frost, the fills and the labels. Yellow (`#FFC20E`) is only a button and tab accent. Colour is a small accent, never a large tinted area, which is why glasscn's Midnight palette (its warm aurora tints the tool panel maroon) is not used. `docs/11` Style.
- **The Before view shows the camera's default rendering.** It is the picture as a Sony camera would produce it, so the user sees what Yellowmoon changes: the raw stages, the camera's as-shot white balance, the body's published D65 colour matrix, `CAMERA_GAIN_EV` and a per-channel tone curve fitted to embedded JPEGs, then the output primaries. No sensor map, look, grade, curve, display transform, white lift or output sharpening acts, no lens vignetting correction (R3) runs, and the Detail controls are read at Auto, so no setting reaches it. The label is "Before · camera default". The A1 II uses the A1's matrix and the A3000 the generic E-mount matrix (`data/cameras/color-matrices.json`). `docs/02` The Before view.
- **Add photos, Copy settings and Paste are in the editing page.** Copy takes every setting except the crop, the orientation and the Pick white point; a white balance that came from a picked white is pasted as the manual Kelvin and tint it resolved to. The copy is kept in the webview store for the running app, never on disk or on the system clipboard (nothing is saved per photo). Paste applies to the current photo, "Paste Settings to Picked" to every picked one, one undo step per photo. One core command, `paste_settings(photo_ids, patch)`, holds the rules (`SettingsPatch::copied_from`). The CLI has no copy command; `--settings` files do the job. `docs/01`, `docs/11`.
- **Removing a photo takes it out of the session, never off the disk.** The filmstrip entry, picks, caches and edits go; the file is never touched. A right-click menu (Remove from filmstrip, Remove picked photos) and Delete or Backspace for the photo on screen start it; there is no multi-selection, so a forgotten pick never turns a key press into a bulk removal. Exports in progress keep the photos they were started with. Undo is the last removal only, kept in memory until the next removal or the end of the session, as a button in the notice and as ⌘Z. Work for the removed photo stops at once. `ym` has no removal. `docs/01` Removing photos, `docs/11`.
- **F shows the photo alone.** Header, filmstrip, tool panel and camera line are hidden and the window goes into macOS full screen unless it already was; F again or Esc leaves. There is no menu item for F, because a plain-letter key equivalent would take F from every text box. `docs/11` Full screen.
- **The Look card's "Apply to" starts on This photo.** A look picked on one photo is not copied to the others unless the person chooses Picked or All; the choice is not remembered between runs.
- **The Look tab has no Tone card; Presets is its last card** (the owner, 2026-11-16: "remove tone section from Look and replace with Presets"). Temperature, Contrast and Saturation had a second home there; they are the same settings as Colour › White balance › Kelvin, Light › Exposure › Contrast and Colour › Colour balance › Saturation, and nothing moved. The Look tab is Automatic · Look · Presets (`docs/30` §9.10).
- **Colour warp is a Chroma Warp with pins** (stage C9b), a card on the Colour tab with Pick colour on the photo and a scatter of the photo's colours on the plane. Range is the range: a pin's Range is kept as set and the pixel moves along a flow in steps, so a small Range moves only nearby colours. A new pin's Range is 2 (`WARP_RANGE_DEFAULT` 0.02). `docs/02` C9b, `docs/11`.

### Nodes and masks (owner, 2026-11-01)

The plan was approved on 2026-11-01 and is milestone N (`docs/15`), specified in `docs/23-nodes.md`; released once as 0.2.0. The decisions:

| Topic | Decision |
|---|---|
| Way in | A **Nodes** button in the header; today's view is the default |
| Layout | **A**: the photo on top, the node graph below (about 45 % of the height), today's 400 px panel on the right |
| Graph | Resolve-style: Input and Output as fixed markers, cards with name, thumbnail and number, picture and key ports on every node |
| Data | **A real graph from the start** ("we need to operate a real graph, yes, not it will be mostly linear, but then it will evolve, choose graph-based approach from the beginning"): nodes, typed ports and links; the default graph is Input → Main → Output; the engine compiles a plan |
| Settings | **Node-first** ("We need to make sure that nodes will be part of settings that can be copied and pasted. Actually current settings should become node-first and basic UI just reads simple node graph."): `DevelopSettings` is the graph and nothing else; the Input, the Output and Main are nodes like the others, each field keeping its name and type inside its node; Auto belongs to Main; patches are node-level and undo diffs per node; Copy takes the whole graph; the simple view reads the simple graph through selectors; every `ym` flag sets a field of a node (`docs/10`) |
| Old settings | **Not read** ("There are no per-photo settings from 0.1.x - they were never saved, just copied to clipboard."): a flat 0.1 document is refused with a plain error; the repository's own documents are rewritten to node-first |
| Links | **Drawn by hand** ("Links needs to be drawn by hand, drag from output to input, as it is done in Resolve and many other node editing-based applications"): drag from an output port to an input port; an input has one link and a drop replaces it; Input → Main is fixed; the Output's link can be replaced, not removed (`docs/23` §7.2) |
| Colour space | Fixed: nodes work in LogC4 / AWG4 between a fixed Input and a fixed Output |
| Tabs | Input: RAW · Lens · Light · Colour · Detail. Corrector: Light · Colour · Curve · Mask. Output: Look · Detail |
| Look | On the Output node, once per photo |
| Curve and look | The curve, in each node, comes before the look, which is in the Output; `PIPELINE_VERSION` 0.9.0 |
| Node head | One line with a smaller name |
| Key ports | Drawn on every node ("fine with clutter for now") and part of the format: a node's key input feeds its mask as one more region, its key output carries its final mask |
| Masks | Add up as in Resolve; Subtract cuts; ranges keep only their part; Invert per mask and per node |
| Overlapping soft edges | Screen: 1 − (1 − a)(1 − b) |
| AI masks | SAM 2 for Object (code and weights Apache-2.0, checked); SAM 3 is out (custom licence, `docs/14`) |
| SAM 2 | Size: SAM 2.1 **small**; weights **bundled** in the app (about 77 MB more, the image path only, as N-16 measured; the build fetches them from our own release) |
| SAM finds nothing | Nothing changes; the error bar says so |
| Subject and People | Apple Vision, macOS only, and only where this Mac supports them: hidden elsewhere, a plain error in `ym` |
| Copying masks | Linear, Radial and Brush copy as they are; Subject, People and Background are worked out again; Object clicks are not copied |
| Main | Node 1, **cannot be deleted or moved**, only bypassed; it can carry masks like any corrector; it stays first |
| Numbers | Follow the flow and update on insert or delete |
| Export, Copy, Paste | Act on the whole photo in the node view too |
| Show mask | The toolbar toggle (M) turns it on and off; the View card chooses Overlay or Mask only |
| Output Detail tab | Stays, with Output sharpening |
| Pick white | Moves into the Colour tab, as part of this feature |
| `ym` with a mask this machine cannot make | Stops on that photo with a plain error |
| Limits | Up to **64 nodes** per photo, Main included; otherwise only a sanity bound on what a settings file may hold (64 masks a node, 100,000 brush points a mask) |
| Release | The whole plan is built, then released once as **0.2.0**; the checkpoints are test builds |
| Dropped | DCTL (for now; researched and parked by the owner on 2026-11-09, `research/dctl-node-2026-11-09.md`), the list view |

### Mixers (owner, 2026-11-10)

The owner asked for the three greyed items of the Add node menu ("Let's implement greyed-out node types in nodes view"). Milestone X (`docs/15`), specified in `docs/25-mixers.md`. The decisions:

| Topic | Decision |
|---|---|
| Scope | **"All three now"**: Parallel, Layer, and Splitter and combiner, in one milestone |
| Parallel | **"Input + each branch's change"**: `out = base + Σ (branch − base)` on LogC4 code values, per channel; the base is the last picture every branch shares; no controls |
| Layer modes | **"Scene-safe short list"**: Normal, Add, Subtract, Multiply, Lighten, Darken and Difference, computed in linear light; one mode per Layer |
| Layer alpha | **"Feeding node's mask, as Resolve"**: an input shows where the mask of the node that feeds it is on, times the Layer's Opacity |
| Mockups (X-H1) | **"Approve as drawn"** |
| Add node › Parallel or Layer | **"Add a corrector too, as Resolve"**: the selected node and a new corrector beside it feed the mixer |
| Ports | **"Tinted ports + R/G/B letters"** on the Splitter and the Combiner |
| Links | **"No lines, names only"**: the panels name where each input comes from and draw no lines |
| `PIPELINE_VERSION` | 0.18.1 (2026-12-05, OM-02: an Object row of two points or more and no box takes the stable best of the decoder's four masks, `docs/algorithms/06` section 6.1; only the Object planes of such rows change); 0.18.0 (2026-12-03, AG-04: the Reference Grade container, a new kind `agent_grade`, and the field `note` on every numbered node; no existing graph changes by a bit, `docs/35`); 0.17.0 (2026-11-25, RG-02: the Reference Grade node, a new kind, `docs/34`; no existing graph changes by a bit; the node is removed by AG-03, 2026-12-03, which keeps the number: no render of a graph without the node changes, and a document with the node reads without it, `docs/35` §12); 0.16.0 (2026-11-22, CG-07: the corrector's `trim` and `grade` on the Colour Uniform node, written only when not at the defaults, so an older build refuses a node that uses them; no existing graph changes by a bit, `docs/32` §12a); 0.15.0 (2026-11-21, MI-07: Mask Intersect, the field `masks.combine`, written only at `"intersect"`, so an older build refuses a node that uses it; no existing graph changes by a bit, `docs/23` §3.3); 0.14.0 (2026-11-19, BL-16: the Blur node, a new kind, `docs/33`; no existing graph changes by a bit); 0.13.1 (2026-11-19, RC-13: the demosaic and output sharpening constants re-derived, `docs/29`; pictures change slightly, a patch step by the owner's answer 2, no new node kind); 0.13.0 (2026-11-18, CU-12: the Colour Uniform node, a new kind, `docs/32`; no existing graph changes by a bit); 0.12.2 (2026-11-17, S-18: the gum guard in the teeth adjustment, `docs/27` 7.8; only a Face Refinement node with a teeth control above 0 changes pixels); 0.12.1 (2026-11-16, the pre-release merge of Face Refinement, 0.12.0, and the lens fixes, 0.11.2 and 0.11.3: one version above all; pictures with no face retouch and no light cut by the frame at Anamorphic above 0 keep their bits); 0.12.0 (the Face Refinement node: a new kind); 0.11.3 (bright lights that are no balls are held, not smeared, at Anamorphic above 0, 2026-11-16); 0.11.2 (lights the frame cuts are balls at Anamorphic above 0, 2026-11-16: only pictures with such lights and Anamorphic above 0 change); 0.11.1 (the NEX-5N and NEX-7 lens tables, 2026-11-13: pixels of those bodies change); 0.11.0, a minor step as for the Film node: an older build refuses a graph with a kind it does not know; no existing graph changes by a bit |
| Test build (X-H2) and version | **"Good, merge to main and release 0.2.3"** |
| Not in the first version | Other blend modes (Screen, Overlay and the like assume a display picture), a mode or a weight per input, masks and key ports on the four kinds, a Key Mixer, Outside, Morph, other channel splits |

### Colour Uniform (owner, 2026-11-18)

The owner's request: "plan 'color compressor' node, similar to Resolve color compressor, that will also go into 0.2.4". Milestone U (`docs/15`), specified in `docs/32-color-uniform.md`. The decisions (CU-H1):

| Topic | Decision |
|---|---|
| Name | **Colour Uniform** (identifier `color_uniform`) |
| Selection | **Masks alone, as Resolve does**: no Range card, no range fields, no eye of its own; the node's mask is its selection. A neutral guard stays on the hue and saturation pulls; the lightness pull acts on everything the mask lets through |
| First-pick amounts | **Hue 50 %, Saturation 50 %, Lightness 0 %** |
| Skin preset, target shift, Blend or Strength | **None**: the target's Hue, Saturation and Lightness can be typed and dragged instead |
| Show mask | The ordinary Show mask of the node's mask |
| Picking | Pick colour is on when the node is added; the pick is the mean of a 7 x 7 square; "Colour Uniform node needs to allow picking target color" (a swatch with Pick colour, and Hue, Saturation and Lightness to drag or type; glasscn has no colour picker, so the sliders are the picker) |
| Tab and menu | The Compress tab in the Colour tab's green; the node sits after Face Refinement in the Add node menu |
| `PIPELINE_VERSION` | **The next minor step, 0.13.0**; no existing graph changes by a bit |
| Decided by us, open | The first pick also adds a Colour range mask row (`docs/32` section 10). Auto-mask and antipode-fade decisions are flagged in `docs/32` section 10 and wait for the owner |

### Blur (owner, 2026-11-18)

The owner's requests: "Can we in next release also add blur node? It should tolerate mask." and "We want different type of blur too." Milestone B (`docs/15`), specified in `docs/33-blur.md`. The owner answered BL-H1 on 2026-11-18 ("1 - yes, 2 - one node, 3 - yes, 4 - ok, 5 - ok, 6 - ok, 7 - no. Blur is an instrument. It can be used with a depth mask and then it's 'blur the background', 8 - ok, 9 - ok, 10 - yes"): every recommended default was taken.

| Topic | Decision |
|---|---|
| Name and shape | **One node, Blur** (identifier `blur`), with a Type control: **Soft, Lens, Motion, Zoom**. Spin is later (BL-17); tilt-shift is a Linear mask plus a Blur node |
| Masks | **Mask-aware by default, with a switch**: **Respect mask edges** (on) gives a background blur with no glow around the subject; off is the plain blur-then-blend of a corrector |
| Sizes | Radius 0 to 100 is 0 to 4 % of the long edge, Motion's Length up to 8 %, Zoom's Amount up to a tenth of the distance from the centre; a new node starts at Radius 20 and a Radius of 0 is the exact identity |
| Blend space | **Linear light** |
| Lens | Round and 5 to 9 blades, Rotation, and **Highlights** (in). The disc is exact (row segments, BL-07b); the owner chose exact discs over a cell method that missed its gate, and accepted about one to two seconds for a 50 MP export at the largest radius (`docs/33` section 9) |
| "Blur the background" | **No shortcut and no preset.** "Blur is an instrument": with a Depth mask it is the background blur |
| `PIPELINE_VERSION` | **The next minor step, 0.14.0** (above Colour Uniform's 0.13.0 and the raw-constants refresh's 0.13.1); no existing graph changes by a bit |
| Open | The owner's look on real photos on a Mac (BL-H2) and the speed check on a Mac (M0-H4) |

### Relight (owner, 2026-12-07; planned, RL-H1 not answered)

The owner's request: "Let's stash it [a volumetric fog node, parked: `research/fog-node-2026-12-07.md`] and plan Relight node, similar to Resolve relight." Milestone RL (`docs/15`), specified in `docs/36-relight.md`. **Nothing below is decided by the owner yet**; the rows are the spec's recommendations, and the owner's answers (`docs/36` §11) replace them.

| Topic | Recommendation (not yet decided) |
|---|---|
| Name and shape | **One node, Relight** (identifier `relight`), one light per node, with a Type control: **Directional, Point, Spot**; more lights are more nodes |
| Law | In linear AWG4, `out = X · 2^(m · s · L · c · h)`: Strength in EV (negative is "shade"), a wrapped-Lambert light map, the light's colour at luma 1, a roll-off for clipped highlights; the node applies its own Strength and colour (Resolve writes a light matte and the person grades through it) |
| Surfaces | **Derived from the shipped depth map first** (no new weights, quality unmeasured), Face Mesh on faces; a local bench against MoGe-2 ViT-S normal decides whether to ship a model. A model is the owner's decision of the Depth Anything V2-Small kind (its weights licence over training sets with their own terms); our own head would cost an estimated 2 to 8 USD of Modal time, any spend needing the owner's permission (hard limit 30 USD) |
| Not in the first release | Shadows (occlusion, then contact shadows), specular, Flatten shading, Face mask rows, the light map as a key output |
| Agent Grade | **Excluded from the agent's kinds in the first release** (`docs/35` §1.3, `docs/36` §6.6) |
| `PIPELINE_VERSION` | **The next minor step, 0.19.0** (now 0.18.1); no existing graph changes by a bit |
| Open | The owner's answers (RL-H1), the bench (RL-02), the look on real photos on a Mac (RL-H3) |

### Presets (owner, 2026-11-16)

- **Presets persist, as a recipe and not a photo's edit.** The lead proposed them and the owner answered: "Go with your recommendations on presets". A preset is a name and the settings of the groups the person ticks (Look, Lens, Light, Colour, Detail, Curve, RAW, Nodes), saved as `presets/<name>.ympreset` beside `looks/`. Hard rule 4 of `AGENTS.md` now reads "imported looks, presets and a few preferences"; a preset is about no photo, and the photo's own settings are still kept nowhere. The Presets card is the last card of the Look tab, after the Look card, and **replaces the Tone card** (the owner, 2026-11-16, on seeing the mock-ups: "Presets should be at the end after tone on Look panel. In fact, remove tone section from Look and replace with Presets"; Temperature, Contrast and Saturation stay on Colour, Light and Colour, and P-05 removes the card; the Tone line above stands until then); Auto stays Auto; applying goes through the Paste path; `ym presets` and `ym render --preset` give the same bytes as the app. The earlier line "Presets are not planned until the features settle" (`design/nodes/mockup-notes.md`) is replaced. `docs/30-presets.md`.

### Albums (owner, 2026-11-16)

- **An album is the filmstrip saved to a file the person names, and nothing else persists for it.** The owner: "in the presets work add album (strip with applied settings) save and load so I could continue to work with albums later. Just the File -> Save and File -> Open menus are good". File › Save writes `<name>.ymalbum` (the photos in order, each one's whole settings graph as stored, picks, the current photo, the versions and the Auto providers' answers); File › Open reads it and replaces the session. Hard rule 4 of `AGENTS.md` now reads "Nothing is saved per photo by itself" and says an album is written only when the person chooses Save; principle 3 of `docs/00` gains "unless you save the strip as an album". No recent list, no autosave, no browser, nothing in the application folder. ⌘S and ⇧⌘S are File's; Save Preset moved to ⌥⌘S. `docs/31-albums.md`.

### Colour and rendering

- **The default look is Signature.** A LogC4 luma curve pivoting at mid grey (the departure from the identity scaled by 1.6, slope at mid grey about 1.40, with a soft toe and shoulder) followed by CDL saturation 1.45; mid grey is unchanged. Parametric looks are baked into 65-point cubes because the steeper curve needs a finer cube. Neutral stays as the identity. The default look comes from the preferences (`DEFAULT_LOOK` is `builtin:signature`); `DevelopSettings::default()` stays Neutral. It is a built-in look made for the app, not derived from any ARRI or commercial LUT. `docs/08`.
- **The display transform is our own cine rendering, as dark as ARRI's own.** An analytic transform in Rust and WGSL (`docs/02` C12, the owner, 2026-10-29 and 2026-10-30) that follows ARRI's LogC4-to-Rec.709 rendering as it is, brightness included: scene 0.18 renders at display 0.111 (sRGB code 94), where ACES 2 with the +0.85 EV placement put it at 0.189 (code 120), about three quarters of a stop higher. There is no placement, no white lift and no red step; the neutral axis reaches white by itself at +10.4 stops. The constants were fitted to ARRI's rendering on a local copy of its LUT, with no ARRI value in the repository (`docs/14` rule 9). The LogC3-to-Rec.709 looks keep ARRI's own rendering. The DNG profile is refitted to it. Pipeline 0.8.0.
- **Auto exposure uses the camera's exposure.** `CAMERA_GAIN_EV` is +1.11 EV before the highlight guard (level 8.0, an ALEXA at EI 180), exposure compensation in full. The M1-08 gate compares our `EV_auto` with the camera engine's own gain (metric G3: `log2(0.18/x)`, `x` the scene-linear level the embedded JPEG renders as mid grey), so the display transform and the camera's tone curve do not enter; a file passes within ±0.5 EV and the gate is met at 80% of files. `docs/02` Auto exposure.
- **The highlight range control reaches ARRI's clip.** `rolloff.highlights` (0 to 1, default 0.6) remaps the Sony's highlights toward an ALEXA at EI 800, which clips 7.638 stops over grey by ARRI's formula; the knee sits two stops under the Sony clip and never under +1 stop. At 1 the clip is at white; at the default it lands at about 247 of 255. Until pipeline 0.8.0 the default was 1 and the knee one stop under the clip, which stretched the last stop before the clip about 3.5 times and banded bright skin; the owner chose the gentler range on 2026-10-30 (`docs/02` C7). C7 sits before LogC4, so LogC3-to-Rec.709 looks receive the remapped range. `docs/02` C7.
- **There is no white lift.** The range (C7) moves only highlights within about a stop of the camera's clip, and a photo whose brightest areas sit well under the clip keeps them where they are: the cine rendering shows them as ARRI's rendering would. A lift that raised the tones above +1 stop over grey (C12 step 1b, with a Light › White › Offset control) was built and removed with the cine rendering (the owner, 2026-10-30: "Drop it"). Settings that still carry `white_offset_ev` load and ignore it (`docs/01`).
- **Stand-in bodies get a white scale.** A body that renders through another body's profile has raw whites on another scale (the A1 reads daylight as about 4430 K on the A7R IV profile). The per-body `white_scale` is fitted from the white-balance presets the camera writes into its own files, only a white is scaled and no 3×3 corrects the colour response. `docs/03`.
- **Contrast is a tone curve on the luma; saturation keeps the luminance.** Contrast adds one offset `T(L) − L` to all three channels, so black, grey and the top code value stay and channel ratios hold on the log segment, then restores part of the colour a curve on each channel would give (`CONTRAST_COLOR` 0.5). Saturation scales the chroma about the pixel's luminance in linear AWG4 (`SATURATION_BOOST` 1.5), so more saturation does not darken colours and never takes a channel below 0. Contrast 0 and Saturation 0 are bit-exact identities. `docs/02` C9.
- **The illuminant estimator is FFCC-style, one model per profile.** A log-chroma filter with an edge channel, a class head, a learned confidence and the as-shot prior, 13 k parameters, median angular error 1.22–1.30° on held-out synthetic scenes for all 11 profiles (gate 2°). It beats grey world (with the prior), grey edge, shades of grey, white patch and the as-shot value alone; C5 and DMCC need a multi-camera real dataset that V1 cannot get. `docs/07`, `data/models/illum/MODEL_CARD.md`.
- **The sensor map is a table blend of Lab-optimal, white-preserving 3×3 matrices per reference light.** The Lab objective passes 8 of 9 held-out lights for the A7R IV (LED-V2 stays a reported failure: 0.759 median, 1.515 p95); a tiny MLP is not used, because free and root-polynomial maps reach only LED-V2 ≈ 0.51. `docs/02` C2.
- **Locus and Duv tables use the published raw-scale curves; the sensor maps and ALEXA white tables use per-channel peak-normalised curves** (scale-invariant there), because the scene white at run time is raw data. `docs/03`.
- **Tint is our green-gain mapping (±0.5 stop at ±50)**, because ARRI's tint mapping is unpublished. `docs/02` C3–C4.
- **The tone curve (C11) acts in LogC4 inside each node, before the look (C10).** It travels into the DNG export and behaves the same under every display transform and every look. Until pipeline 0.9.0 it followed the look; the owner moved it on 2026-11-01 with the nodes, because the look is set once per photo on the Output and acts after every node. A photo with a custom curve and a look other than Neutral renders a little differently; no golden entry has a curve. `docs/02` C10 and C11, `docs/23` §1.4.

### Raw processing

- **The classical default demosaic is the adaptive ratio demosaic** (`Method::AdaptiveRatio`). In linear light over nine cells (Kodak, McMaster, the synthetic set; signal scales 1, 0.1, 0.01) it averages 36.05 dB against Menon's 34.43 and LMMSE's 34.28; zipper falls from 39% to 20% of edge pixels on the synthetic set. With the noise model scaled along with the signal the nine-cell mean is 35.45 dB (+1.02 over Menon) and on the six photographic cells it is level with Menon and LMMSE, so the procedural set carries the aggregate. The stage costs 1.5–1.7× Menon on the CPU. `docs/05` R6.
- **The R6 method is not a user setting.** `RenderOptions::demosaic` is a test-only switch (the cargo feature `force-demosaic` reads `YM_FORCE_DEMOSAIC`, and only test builds of `ym` have it). Menon, LMMSE, bilinear and log-guided stay selectable through it; the log-guided demosaic passes its gate and no render uses it.
- **A missing or invalid noise model is read as zero noise.** A model that is missing, fails `NoiseDn::is_valid` or has non-finite black-level offsets gives K = T = 1 DN for the whole raw group with one warning, so a photo never fails to render because of it. Gains that are not positive and finite still refuse the render. `docs/algorithms/INTEGRATION.md` §10.
- **A coarse colour pass follows method A** (pipeline 0.5.2, after the owner's report of colour blobs on uniform colours in 0.1.12). Method A's 8 × 8 blocks and 8 px search cannot see colour noise that varies over 16 to 64 px; a bilateral filter of the colour of 4 × 4 cells within the photo's chroma noise (`k = 0.2`, radius 8 cells, 37 px halo) takes those blotches to about a quarter on a real ISO 3200 photo at no measurable PSNR cost on the synthetic sets, and leaves the luma alone. A learned denoiser would see the whole range of scales; it waits for trained weights (M2-06). `docs/algorithms/05-single-frame-denoise.md` *Coarse colour*.
- **R8 capture sharpening is Richardson–Lucy.** Diffraction deconvolution (`CaptureSharpen::Diffraction`, `docs/algorithms/03`) is implemented and tested, has no setting, UI control or flag (the internal `PhotoSource::capture_method`), and Amount and Radius do not act on it. `docs/05` R8.
- **Output sharpening is a per-photo setting.** `DevelopSettings.output_sharpening`, 0–200%, default 100%, the Output row of Detail › Sharpening. The preset is the screen preset of `docs/algorithms/04` (radius 1 px, threshold 1 level, halo suppression 60%, smooth gain). It runs on every display-referred render at its own size (viewport, 100% tiles, thumbnails, look tiles, raster exports after the resize), never on DNG. The halo limiter is continuous (`halo_tie_tolerance`, a window sample within 2^-12 of the centre counts on both sides), so exact comparisons that tie on clipped or flat values do not flip between the device and the CPU. `docs/09`, `docs/algorithms/04` §3.5.
- **Lateral CA is corrected on the mosaic (R5b), before the demosaic, at full resolution.** A green-guided demosaic keeps only about half of the CA, so correcting in R9 after it applies the full table to a half-corrected image and over-corrects (red/blue shift 0.3–0.7 px instead of 0.04–0.2 px). The binned fit view and the thumbnails keep it in R9. R5b on five real files leaves a root-mean-square red/blue shift of 0.03–0.28 px. `docs/05` R5b and R9.
- **Lens corrections follow darktable's embedded-metadata conventions**, verified with darktable-cli as a separate-process oracle (distortion and CA within 0.009 px, gain within 0.008%; gates 0.2 px and 0.5%). `docs/05` R3 and R9.
- **The raw-algorithms package is implemented in Rust from its specs.** The four specs (`docs/algorithms/`) are algorithm descriptions: known techniques plus our own combinations, with constants taken over from research and re-derived by the project (`docs/29`: each is proved, fitted on public test images and our own synthetic scenes, kept with its numbers, or the owner's look; the shipped ones are `Tuning::DEFAULT`, `PIPELINE_VERSION` 0.13.1), and with the prior-art record in `research/raw-algorithms-prior-art.md`. No C++ enters the repository; the generated vectors are the fixed test oracle. A provenance check found no GPL, LGPL or AGPL code or tables. `docs/14`.

### Automatic settings

- **Automatic settings are rule-based.** Exposure follows the camera's exposure with the highlight guard, the white is the estimated white, and contrast and saturation are 0. Learned automatic settings are not used, because a learned approach did not beat the camera JPEG in a blind A/B (preferred in 58.0% of trials, Wilson lower bound 51.4%). The research is in `research/ml-auto-settings-2026-10-18.md` and `research/scene-understanding-2026-10-19.md`.
- **Apple Auto grades the photo where Apple Intelligence's on-device model can look at it** (macOS 27 or later, Apple silicon, Apple Intelligence on, its model downloaded). It sets exposure, a warmer or cooler nudge of the estimated white, tint, contrast, saturation, highlights, shadows, black and the two colour wheels. It is one entry of the **Auto grading** dropdown in Preferences (`auto_provider`), the default where the model is available and shown only where something can grade; with Default Auto chosen, or anywhere Apple's model is not available (other Macs, the Linux CLI, golden tests), Auto is the rule. `docs/19`, `docs/22`.
- **Claude Code and Antigravity can grade too** (the owner, 2026-10-26: "Additionally to Apple Intelligence I want to support Google AGY CLI and Claude Code"). They are the person's own programs, started by Yellowmoon; they make their own network connections, Yellowmoon makes none (the owner: "Ym won't access network, we will invoke agy and Claude - they will access network"). A cloud provider is never chosen by default and is asked for consent the first time; Antigravity is marked Experimental (`docs/22`).
- **Apple's models are used at runtime only.** Their answers never train, label or tune anything of ours (Apple's developer agreements forbid training on their output). The model answers in steps from fixed lists; a table chosen by eye (`ym_core::apple_auto::TABLE`) maps them to values and is never fitted to Apple's answers. macOS downloads the model itself when the person turns Apple Intelligence on; Yellowmoon adds no network access.
- **The person can edit the instructions.** The `apple_auto_instructions` preference (empty means `ym_core::apple_auto::DEFAULT_INSTRUCTIONS`, at most 2000 characters) is set in Preferences under the Auto grading dropdown with a "Reset to default" button, and for one run with `ym --auto-instructions FILE` (`--apple-auto-instructions` is the old name); one text for every provider. The request and the answer's form stay fixed. The default text asks for the best finished photograph the scene allows and for no style; it names ARRI as the colour reference, never as the product's name, which hard rule 3 allows. Every report that names the model says `default` or `edited` with the first 12 hex digits of the instructions' SHA-256.
- **A value the model leaves empty sets nothing.** When generation stops part way, the values filled so far are used and the control keeps Default Auto's value; an answer with no value is a failure. A request that runs out of time (30 s) is a timeout even if some values were filled, because where it stopped depends on the time and the same photo must give the same answer.
- **The Start screen counts Apple Auto's wait, but "Open photos →" does not wait for it.** The core reports `PhotoSummary.apple_pending`; the model answers one photo at a time (about 1–4 s each), so waiting for a large folder would keep the person out for minutes. The photo on screen is asked first. `docs/11` Start, `docs/19` section 6.

### GPU path

- **Every image stage after decoding runs on the wgpu device, Metal on the Mac, in the app and in `ym` alike, exports included.** The kernels are WGSL, translated by naga, and nothing Mac-only goes into them; the native viewport is the Mac-specific part. The CPU reference stays for tests, parity and machines without a usable GPU. `docs/17-gpu.md`.
- **One device policy for the app and `ym`.** `Auto` (hardware adapters only), `On`, `Off`, `Require`; `ym render --cpu`; the environment variable `YELLOWMOON_GPU`. `Auto` on a hardware adapter runs every stage (`GpuStages::SIGNED_OFF`), because every suite passes on Metal CI; a stage that proves slower on a physical Mac than on the CPU goes back to the CPU.
- **Image planes are f32 on the device, and logical tiles are the CPU's constants** (512 px for the view, 1024 px for exports). A compute rectangle above 2.5 Mpixel is split by a rule that depends on the rectangle only, never on the device, so the app and `ym` cut every frame the same way on every machine.
- **Golden hashes pin the CPU reference.** GPU renders are compared with those pictures within tolerance in a strict job, and `PIPELINE_VERSION` does not change with the device. Exports are byte-identical between the app and `ym` on one machine and between runs; across machines, or against the CPU fallback, they may differ within the stated parity tolerances. The device is recorded in no file. A JPEG export on the device is judged on the 8-bit codes in front of the DCT (`docs/09`).
- **A GPU error re-renders the whole photo on the CPU with a note**, never one tile; `--require-gpu` fails the photo instead. A viewport tile or thumbnail falls back for that request.
- **The GPU golden gates are twice the worst of the 61 synthetic files on lavapipe** (pipeline 0.5.0): median 2.2e-4, p99 6.9e-2, worst 6.5, share over 8 codes 4.3e-2. Method A's threshold decisions go the other way where they lie within rounding of f32 against f64, identically on lavapipe and Metal; on a real photo the device stays far inside (median 1e-4, worst 0.044). `docs/17-gpu.md` §12.
- **The Metal bound on JPEG samples more than one code off is 8.8e-4** (the owner, 2026-10-21; it was 4.25e-4). Pipeline 0.5.1's picture put the 331 px JPEG of `gpu_export.rs` at 4.37e-4 on Metal, while the 8-bit PNG of the same codes stayed within one code; the bound is twice the new worst. `docs/13-testing.md`.
- **Not on the device:** decoding and metadata, the small automatic estimates on the 1/8 preview, the test-only demosaic methods (Menon, LMMSE, bilinear, log-guided), camera-processed files, the histogram counts, the DNG white and writer, and the encoders. With every other stage on the device, the encoder is the CPU's share of an export (JPEG about 12 s per 50 MP on a development machine, TIFF and PNG 16-bit about 21 s, extrapolated).
- **The ML runtime is a seam, not an adoption.** `ym-gpu` keeps its `Instance` and `Adapter`, has a burn-compatible feature recipe and one lavapipe test; a runtime that runs on the same wgpu device (burn's wgpu backend) is preferred to a Mac-only one, subject to the benchmark in `docs/07`.
- **The native viewport draws with the core's own device.** The surface is made from the device's instance and the view job keeps its RGBA8 frame on the device (`FrameOutput::Device`), so a viewport frame is not read back and uploaded again; magnified views above 100% are device frames too. A core without a device keeps host frames. `docs/01` Native viewport.

### Licensing and data

- **Numeric facts may come from any source.** Colour matrices, white-balance coefficients and similar camera constants may be taken as numbers from any source, keeping no reference to sources we cannot license and copying no code, file, table layout or text. ARRI LUT data stay excluded in every form. `docs/14` rules 4 and 8.
- **ShareAlike data may train shipped weights.** CC BY-SA data (Google's HDR+ bursts, most Play Raw raws) may train weights we ship when its licence does not prohibit that use, with attribution in the model card and `NOTICE`. No dataset exists that combines Sony raw files, human edits and a licence that allows training shipped weights; MIT-Adobe FiveK and its derivatives are research-only.
- **Weights trained on CC BY-SA data are licensed CC BY-SA 4.0.** They are separate files in `data/models/<name>/` with their own `LICENSE`, loaded as data, listed in `NOTICE` and `THIRD-PARTY.md`; the code stays Apache-2.0. This meets ShareAlike literally instead of relying on a reading of the licence. `docs/14` rule 5, `docs/07`.
- **The IJG licence is allowed in `deny.toml`.** `jpeg-encoder`'s forward DCT is ported from the Independent JPEG Group; the acknowledgement "This software is based in part on the work of the Independent JPEG Group." is in `NOTICE`, `docs/14` and the About window.
- **The maintainer's own photos may be used as test and evaluation data, in CI and in published images.** The raw files lived on the orphan branch `readme-photos` in Git LFS, never merged. The owner removed it on 2026-12-06 ("We can adjust CI not to use those"), so CI uses a public A1 file instead and `tools/fetch/owner-photos.sh` only checks files copied by hand. README screenshots show the real app on these photos. The photos are the maintainer's own, carry no credit line and are never bundled with the app. `docs/test-photo-sources.md`.
- **Raw files, training data and other large test data are never committed.** The exception is the maintainer's own photos above. `tools/fetch/` downloads the rest into git-ignored `testdata/` with SHA-256 checks. `docs/validation-data.md`.
- **Film node planned: our own engine; spektrafilm's profiles shipped as CC BY-SA 4.0, credited** (the owner, 2026-11-01: "ok, do a new branch and describe how we will ship spektrafilm as a new Film node that we will add later"; "Credited, of course"). spektrafilm's code is GPL-3.0 (and so is the Rust port), so `ym-film` is ours, Apache-2.0, written from the published science and the data sheets; its profiles are CC BY-SA 4.0 and ship unmodified in `data/film/spektrafilm/` with `LICENSE`, `ATTRIBUTION.md` and `SHA256SUMS`, credited in `NOTICE`, About and the node. The author's requests are honoured: no LUT pack or export, no model of ours trained on the profiles or their outputs, "spektrafilm" only as factual credit and never in a product or feature name, changes in `CHANGELOG.txt`. Not in 0.2.0; it comes after milestone N when the owner schedules it, and no mockups exist yet. The node returns LogC4 through the inverse of the cine rendering (variant A, recommended; the owner decides). Film stock names are trademarks; the naming is the owner's decision. `docs/24`, `docs/14`, `research/film-spektrafilm-2026-11-01.md`.
