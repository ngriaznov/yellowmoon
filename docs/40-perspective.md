# 40 · Perspective correction (milestone PC)

**Status: in work. The owner approved the plan (questions 31 to 35) and the mock-ups (`design/perspective/`, questions 36 to 38) on 2027-01-01, each time with every recommendation (section 10), so the panel can be built.** The owner's request, 2027-01-01: "I want to start working on perspective correction in the crop page. Maybe something similar to Capture One?"

Tilt the camera up at a building and its sides lean together. This tool makes them straight again. It lives in the Crop panel, because it changes the shape of the photo and the frame has to follow.

## 1. What the person sees

A second card in the Crop panel, under Frame, called **Perspective**:

| Control | What it does |
|---|---|
| **Draw lines** (a toggle; K) | Draw a line along an edge that should be straight up or level. |
| **Vertical** | −30° to 30°. Undoes tilting the camera up or down. |
| **Horizontal** | −30° to 30°. Undoes turning the camera to one side. |
| **Amount** | 0 to 120 %, 100 % by default. How much of Vertical and Horizontal is applied. |
| **Aspect** | −50 to 50, 0 by default. Makes the photo taller or wider, for a building that looks stretched or squat. |
| **Reset** | In the card's header. Clears the lines and the four sliders; the frame and Straighten stay. |

**Drawing lines.** Press on the photo and drag along an edge. A line nearer to upright counts as vertical, the others as level. The photo moves when the pointer is let go, never under it. Up to four lines, at most two of each kind.

| Lines | What they set |
|---|---|
| One | Straighten only: the line becomes upright or level. |
| Two vertical | Vertical and Straighten. |
| Two level | Horizontal and Straighten. |
| One or two of each kind | Vertical, Horizontal and Straighten. Off in releases before 27 March 2027 (question 35): until then a line of the other kind replaces the lines that are there. |

A third line of one kind replaces the older line of that kind (question 38).

**While Draw lines is on** the frame's handles are hidden, so every drag draws a line; they come back when it is turned off (question 38). The frame stays visible as a hairline, and the part outside it is dimmed less (0.4 instead of 0.55), so that edges there can be traced.

An end can be dragged, or moved with the arrow keys (Shift: ten times as far). Delete removes the selected line. Esc leaves the tool and keeps the lines; a second Esc is Cancel, as today. While an end is dragged a round magnifier shows the photo at 100 % around it (question 34).

**The sliders are the truth.** Lines write their result into the sliders. Moving Vertical, Horizontal or Straighten afterwards removes the lines, since they no longer say what the photo does. Amount and Aspect keep them. The lines are kept with the crop, so they are there when Crop is opened again.

**The frame.** The rule stays: no border in photos (`docs/11` §Crop). The frame is always inside the corrected photo. Until the person moves it, it is the largest frame of the chosen aspect. After that it stays on the same part of the photo and only shrinks when it must.

**When it cannot go further.** A wide lens and a large angle stretch the far edge without limit. The correction stops at the limits of section 2.5 and the card says: "This is as far as the photo can be corrected."

## 2. The geometry

### 2.1 The model

The correction is the photo a camera with the same lens would have taken, turned to point straight. That is a rotation, so it has three numbers (tilt, turn, roll) and keeps the proportions of a flat wall right. Roll is today's Straighten, which stays as it is.

With `c` the centre of the canvas (the photo after the camera's orientation and the person's quarter turns, `W × H` pixels), `f` the focal length in pixels, `K = diag(f, f, 1)` about `c`, `v` and `h` the Vertical and Horizontal angles, `a` the Amount and `s` the Aspect:

```
H = K · Rx(a v) · Ry(a h) · K⁻¹                photo → corrected plane
corrected picture = A · Straighten · H         A = diag(2^(−s/100), 2^(s/100)); the area stays the same
```

The Aspect is outermost, after Straighten: applied before it, it would shear the picture and tip lines that had just been made straight. Upright and level lines stay so at every Aspect and Straighten. An Aspect other than 0 with no angle is a correction too.

Signs (`x` right, `y` down): a positive Vertical widens the top (it undoes tilting the camera up), a positive Horizontal widens the right side, a positive Aspect makes the photo narrower and taller.

Amount scales the two angles. It never mixes matrices, and it never changes Straighten.

### 2.2 The focal length

`f = f35 · √(W² + H²) / 43.27`, with `f35` from `RawMetadata::focal_length_35mm`, else from `focal_length_mm` and the sensor's size or crop factor. With neither (manual lenses, some DNGs) `f35 = 35` mm. Two vertical lines still come out parallel with a wrong `f`; only the proportions are off. In the scratch check of 2027-01-01 (12° of tilt) the height of a square wall was off by at most 2.5 % for a true focal length of 24 to 85 mm read as 35 mm, and by 8 % for 16 mm. Aspect corrects that.

Before the 35 mm fallback, and after the width or a factor, comes the sensor's size as the file states it (2027-01-01): `FocalPlaneXResolution`, `...YResolution` and `...Unit` with `PixelXDimension` and `PixelYDimension`, the crop factor being 43.27 mm over that picture's diagonal. The resolutions describe the picture those two sizes give, which in a camera's file is its JPEG, not the raw. Refused: no pixel size (a DNG converter drops it), an unknown unit, axes more than 5 % apart, a diagonal outside 4 to 75 mm. No Sony ARW at hand carries the tags. Of 24 Fujifilm RAFs all do: against the 35 mm value 18 of 19 are within −1.2 to +2.9 % (the X-T200 writes the raw's resolutions against the JPEG's size and reads 225 % long; it has the 35 mm value, which wins); the five without it read X100F 35.4, X100VI 35.2, X10 33.9 (8.6 mm), X20 111.7 (28.4 mm), X70 28.4 mm (18.5 mm). Converted DNGs without the pixel size stay at 35 mm: read against the raw's size, their resolutions are within 3 % for Sony and most Fujifilm bodies but 28 to 67 % off for the X10 and XF1, S2 Pro, S5 Pro and an X-Pro2 HDR file, and Canon's G9 reads 81 mm for about 200.

The 35 mm value refers to the whole picture of the sensor, before the lens's auto crop and an in-camera aspect crop. So `f` in diagonals of the canvas is `f35 / 43.27 × diag(sensor picture) / diag(camera's image)`: the camera's whole image area (its active area) over the camera's image before any lens correction. The value comes from `FocalLengthIn35mmFilm`; else the focal length times the crop factor (from the width of a 3:2 sensor, or a given factor); else 35 mm. A value outside 4 to 4000 mm counts as not there.

**The lens's auto crop is not counted** (as built, 2027-01-01). The number then depends on the file alone: the page has it before anything is rendered and it is the renderer's own, whatever the lens switches say. Where the distortion correction cuts a part `c` off each side, `f` in pixels is short by `c`. Measured on the files at hand: 45 Sony ARWs with distortion tables, at most 4.9 % (FE 28-70 mm at 70 mm); 134 Fujifilm RAFs, at most 10.4 % (X-S1), the next 4.9 %. The tables set no useful bound, and DNG warps were not measured. At 12° of tilt the height of a square wall against its width is then off by 0.2 % at 4.9 % and by 0.43 % at 10.4 %, against the 2.5 % and 8 % of a wrong focal length above. The lines still come out parallel.

### 2.3 From lines to angles

A line through the photo points `p`, `q` has the plane normal `n = normalise((p/f, 1) × (q/f, 1))`. With `R = Rz · Rx · Ry`, a vertical line is upright when `(R n)_y = 0`, a level one is level when `(R n)_x = 0`.

An angle that the lines do not set stays at 0:

| Lines | Solved | Held at 0 |
|---|---|---|
| one | Straighten | Vertical, Horizontal |
| two vertical | Vertical, Straighten | Horizontal |
| two level | Horizontal, Straighten | Vertical |
| one of each | all three, the smallest angles | |
| two and one, two and two | all three | |

The answer is the smallest angles that meet the lines, or come nearest to meeting them: least squares on the residuals with a pull towards zero (`1e-6`), in `f64`. Lines that do not agree (a receding wall, a slip of the hand) leave a residual that no angle removes, so the solve is made safe for them:

- damped Newton steps, at most 0.05 rad long; a step is taken only if the cost falls, so the answer is the best point seen, is never worse than all angles at 0, and is never NaN;
- each angle stays inside its slider during the solve (±30°, Straighten ±45°); one that ends at its edge and would go further is held there while the others are solved;
- nine descents, from no correction and from eight starts about it (Vertical and Horizontal at ±12°), 200 steps each at most; the lowest cost wins, a tie goes to the earlier start. One descent alone can stop at the end of a range beside a far better answer, because at long focal lengths Vertical and Horizontal act only together.

Where Vertical or Horizontal meets the limits of 2.5, they are brought back along their own proportion and Straighten is solved again with them (they may stop short of the limit if the lines are better met there). The result says that a limit was reached. Four lines on a real photo are met to about 0.25° at worst, which is the lines' own disagreement.

Lines that contradict each other can have two answers that are as good as each other (mirror images). The better one then changes sides as a line's end moves, and the picture jumps. A test with random lines of every mix watches for jumps; its seeds meet none.

Lines are stored as fractions of the photo as the camera oriented it, after the lens corrections: the space of `white_pick` and the mask shapes. They stay on the same things when the photo is turned. Which of them is upright is said on the canvas, so a quarter turn made after the lines were drawn swaps the kinds and the sliders (PC-06, PC-07). A line shorter than 1 % of the canvas diagonal is refused.

### 2.4 Where it goes in the chain

```
output → crop → A⁻¹ → straighten⁻¹ → H⁻¹ → [inside the photo?] → the lens's bend⁻¹ → quarter turns → EXIF → buffer
```

H and A sit next to straighten, outside the bend. So the inside test and everything after it work on the same canvas as today, and a bent anamorphic photo is corrected the way any finished picture would be. `to_canvas` becomes a 3 × 3 projective map. **Without a correction it is the affine map of today and every output byte stays the same.**

The corrected photo is larger than the canvas on one side and sits off centre. Straighten turns about the centre of the bounding box of `H(photo)`. The **crop canvas** keeps the proportions `W : H`; that centre is its middle, and it is larger by `g`, the least factor that holds the box after A (`g ≥ 1`; 1.11 for 24 mm and 10°). Crop rects are fractions of it and the output is `crop × g W × g H` pixels. Without a correction `g = 1` and it is the canvas of today.

### 2.5 Limits

With `w` the third coordinate of a corrected corner, every corner needs `w ≥ 0.5` of the centre's, and `g ≤ 2` (Aspect alone gives at most 1.41). Beyond that the two angles are scaled back together to the largest that meets both. Two lines of a kind whose extensions meet inside the photo are refused, not only those whose drawn parts cross: "These two lines cross. Draw them along edges that run the same way."

### 2.6 Sampling

**The kind of filter follows the zoom alone** (PC-14). A corrected grid takes the kernel the same grid without the correction would take, from the output's two steps on the corrected plane (the lens's bend with its own rule), so no slider of the card changes it: Catmull-Rom up to a shrink of 1.25, the box of `n x n` bilinear sub-samples beyond. It is never a pixel copy: where the grid without the correction would be one, it is Catmull-Rom.

**The filter is widened where the correction shrinks the photo.** Once for each output pixel, at its centre, take the Jacobian `J` of the map from output to buffer positions (without the bend) and for each buffer axis `r = max(1, |row of J| / z)`, `z` the longer of the two steps, held to 3. Along that axis the weights are `k(d / r)` over the support `2 r` (Catmull-Rom) or `r` (the tent of each sub-sample of the box), divided by their sum. With `r = 1` on both axes it is the filter without a correction, to the bit. The source window of a rectangle grows by what the widest filter in it reads; the edge pixel is repeated beyond the photo and the inside test does not change.

The largest `r` within the limits of 2.5 is 2.23 (searched over focal lengths from the shortest read to 400 mm, both angles, Amount, Aspect and Straighten); 3 is a bound for the loops that no correction reaches. Once a pixel is enough: `r` changes slowly, from one pixel to the next by about three times the gradient `|g|` of the map, which in a 24 MP export is under 0.2 % even at 8 mm and 30 degrees.

The lens's bend is not part of `r`: under a correction with the bend the filter is wider or narrower than ideal by the bend's own local scale, as it is without a correction. At Anamorphic 100 the shipped bend's scale varies by up to 10 % from the centre of the frame to its edges (less at lower amounts).

Output sharpening and film grain are made on the output grid, so they stay even over a stretched photo. Scale changes over the picture: places that use one scale for the whole frame (mask feathers, Object Removal, tile margins) take the local one.

**Object Removal.** Where a render is reduced the hole is widened by the reduction's reach, as before. Where the widened filter reaches further than the two pixels of Catmull-Rom, the hole is widened by at least that much: `ceil(2 (r - 1))` pixels of the photo, with `r` at the middle of the piece. So nothing is added where the photo is not shrunk, and the hole grows a pixel at a time with the slider.

## 3. The frame

`fit_inside` and `cropMath.fitInside` learn the corrected photo's outline, a convex four-sided shape. Two exact functions, in Rust and in TypeScript, step for step the same:

- **fit**: shrink a frame about its own centre by as little as puts it inside (today's rule, with four general edges);
- **largest**: the largest frame of an aspect inside the outline: three unknowns (centre and height), four edges, every triple of edges tried.

For 16 to 50 mm and up to 20° the largest 3:2 frame keeps 93 % or more of each side (the scratch check).

**Auto crop** keeps the correction and the Straighten angle that are set, and only proposes frames, inside the corrected photo. Without a correction it is unchanged.

## 4. Settings

`Crop` gains `perspective: Option<Perspective>`, left out of the JSON when it is none:

```
Perspective { vertical_deg, horizontal_deg, amount, aspect, lines: [Line; 0..=4] }
Line { kind: "vertical" | "level", from: [x, y], to: [x, y] }
```

It inherits what `Crop` does: kept in albums, taken by `--settings`, left out of Copy settings and presets. Yellowmoon 0.4.3 and earlier refuse an album with it and say it was made by a newer version, as for any new field. Rendering reads the four numbers and never the lines. `PIPELINE_VERSION` goes up by one minor step; no photo without a correction changes.

Ranges: `vertical_deg` and `horizontal_deg` ±30, `amount` 0 to 120 (percent, 100 when left out), `aspect` ±50; at most two lines of a kind, their points fractions of the oriented photo. Out of range is held to the range, as for the crop's own numbers. With both angles and Aspect at 0 and no line it is none, whatever Amount says.

### 4.1 Between the core and the panel

The page converts no position itself: it asks `viewport_map_points`, which goes through the correction like everything else. What it works out by itself, in every frame of a drag, is the crop canvas and the outline (section 2.4) and the two frame functions (section 3), in `cropMath.ts`, tested against fixtures the core writes.

| What | Shape |
|---|---|
| `PhotoSummary.focal_diagonals` | `f` in diagonals of the canvas (section 2.2), the number the renderer uses |
| `solve_perspective(photo_id, lines, orientation, aspect)` | `{ kind: "solved", vertical_deg, horizontal_deg, straighten_deg, limited }`, `{ kind: "crossing" }` or `{ kind: "too_short" }`. Reads the photo's lens settings for the bend, never the crop |
| `suggest_crop(…, angle_deg, perspective)` | With a perspective the answer keeps both and only proposes frames, inside the corrected photo; `null` is today's call |
| `perspective_patch(photo_id, at, side_px)` | The magnifier's picture: `side_px × side_px` pixels at 100 % around the photo point `at`, as the open panel shows the photo; an address on `ym-frame`, as `face_crop` |
| `viewport_set_crop(photo_id, crop)` | What the open panel shows: `crop` is `{ angle_deg, orientation, perspective? }` or `null`. While set, the current photo is drawn with its stored settings, the crop replaced by the whole canvas at that angle and correction (lines dropped, numbers clamped as in the settings) and the orientation by this one. The view follows it: the picture (byte for byte what the stored whole-canvas crop gives), Fit and the zoom figures, pan, Before, `viewport_map_points` and clicks from the moment the call returns, and `perspective_patch`. Everything else reads the stored settings, and the command changes none, sends no `settings_changed` and leaves the album's edited mark. A synchronous command (calls take effect in order, the last wins); every call is answered by a frame and `render_stats`, also when nothing changes (a frame already being drawn may arrive before it). It ends with `null`, with another photo on screen, with the photo's removal and with the album's closing; a photo that is not on screen is ignored |

While the panel is open nothing is stored: the page says what to show with `viewport_set_crop`, and Done sends the crop once. The empty part of the canvas is then drawn in the paper colour; without a correction it stays what it is today.

### 4.2 The frame while the panel is open

- **Not moved yet:** the frame shown is the largest of the chosen aspect inside the outline (Free: the photo's own shape). A stored frame that is exactly that one counts as not moved when the panel opens again, so it grows back when the correction goes to 0.
- **Moved by the person:** the base is the frame and the correction it was set under. Under another correction its centre stays on the same point of the photo and its size in pixels stays; then it is fitted inside the outline. Moving a slider there and back gives the same frame. Straighten acts on it as today.
- **Rotate 90°** turns the corrected picture as it is seen: the turned camera's rotation is written again as Straighten, Vertical and Horizontal on the new canvas (every rotation has such a form), Aspect changes its sign, and the lines change their kind.
- Moving a perspective slider or drawing a line turns Auto crop off, as Straighten does.
- The card's Reset clears the lines and the four sliders. The Frame card's Reset puts back the whole photo, straight, as today, and leaves the correction.

## 5. Export

JPEG, TIFF and PNG go through the sampler as now. A linear DNG has no tag for a correction, so it is baked into the pixels, as a rotated crop is. The CLI takes it through `--settings`.

## 6. Not in the first version

- Auto (question 33: the next step after the first version, PC-11).
- Skew, a four-corner mode, lens shift, and corrections for curved walls.
- Copying a correction to other photos.
- Filling empty corners.

## 7. Method and licences

The maths is the standard geometry of a turned camera, written here from first principles and checked with a scratch script. No GPL code was read (darktable's ashift, ShiftN, Hugin and RawTherapee have such tools). No new dependency. Patent leads go to M4-H4, as for the other tools (`docs/16`).

## 8. Gates

| Gate | What | Pass |
|---|---|---|
| PC-G1 | Every golden picture and every existing test without a correction | identical bytes |
| PC-G2 | Lines drawn on synthetic cameras (focal 14 to 200 mm, all mixes, every orientation and quarter turn) | each line within 0.02° of upright or level in the exported pixels |
| PC-G3 | Export against the uncorrected export warped by an independent program (OpenCV `warpPerspective`, test tooling only) | median ΔE2000 under 0.3, 99th percentile under 2, away from the border |
| PC-G4 | GPU against CPU, every kernel and zoom | the sampler's existing bounds; the inside mask identical |
| PC-G5 | No empty pixel on the frame's edge: random corrections, angles, aspects, sizes | 0 pixels |
| PC-G6 | Masks, Object Removal, face nodes, film and the bend under a correction, against the same render warped afterwards | measured first, then a bound is proposed to the owner |
| PC-G7 | App and CLI exports of the same settings, DNG included | identical bytes |
| PC-G8 | Dragging a slider and letting go of a line | the frame time of Straighten, within 10 % |

## 9. Tasks

**PC-01** this plan · **PC-H1** the owner's answers · **PC-02** mock-ups of the card, the lines, the magnifier and the stretched photo · **PC-H2** the owner's look at them · **PC-03** the geometry on the CPU: the projective map, the crop canvas, limits, lines to angles, both frame functions (G1, G2, G5) · **PC-04** the device kernel (G4) · **PC-05** the places that use one scale: masks, Object Removal, tiles, faces, DNG (G3, G6, G7) · **PC-06** settings, wire types, schema, CLI, mock · **PC-07** the card and the sliders, the frame that follows · **PC-08** the lines on the photo, keys and accessibility · **PC-09** the magnifier · **PC-10** end-to-end tests, guide pages, speed (G8) · **PC-H3** the owner's check on a Mac · **PC-11** Auto, after the first version.

PC-02 and PC-03 start together: the geometry does not depend on the look. PC-04, PC-06 and the panel part of PC-07 can then run side by side.

### As built (PC-03)

- `pipeline::perspective`: `Correction` (the four sliders and the focal length in canvas diagonals) and `CorrectionPlan`; `focal_length_35mm`, `focal_in_diagonals`; `GuideLine`, `SolvedAngles`, `LineError`; `Outline`, `fit_in_outline`, `largest_in_outline`.
- `pipeline::geometry::Geometry`: `correction`, `with_correction`, `correction_plan`, `crop_canvas_size`, `outline`, `solve_lines`. `canvas_size` stays the photo's canvas.
- `ym_gpu::cpu::sampler`: `Projective`; `SamplerGrid::with_perspective`. The graphics card's sampler makes it since PC-04 (below).
- A position whose third coordinate is not positive is outside. A corrected grid is never a pixel copy.
- The fixture `crates/ym-core/tests/fixtures/perspective_frames.json` holds the frame functions' answers for the TypeScript port; `YM_WRITE_FIXTURES=1 cargo test -p ym-core --test perspective fixture` writes it again.
- Measured: PC-G1, the 80 synthetic golden pictures identical on the CPU and the suites of `ym-gpu` and `ym-core` unchanged; PC-G2, 576 lines in 256 pictures, the worst off by 0.0019°; PC-G5, 3000 frames at full size and four reductions, no empty pixel.
- Left for later: the scale that changes over the picture (PC-05), Auto crop under a correction (PC-07).

### As built (PC-07, PC-08, PC-09: the panel)

- `src/screens/crop/`: the geometry in `cropMath.ts` (against the frames fixture to 1e-9), the quarter turn and the rules of the lines in `perspective.ts`, the session in `useCropSession.ts`, `PerspectiveCard.tsx`, `PerspectiveLines.tsx`, `Magnifier.tsx`. The behaviour is in `docs/11` §Crop.
- `MIXED_LINES` is `false`.
- The open panel stores nothing: it says what to draw with `viewport_set_crop`, so opening Crop on a corrected, cropped photo shows the whole corrected photo under the frame (`docs/11` §Crop).
- A quarter turn writes the correction again from the angles as applied (after Amount and the limits), divided by Amount; Aspect changes sign and the lines change kind.
- A line refused because it crosses the other is drawn in red for 4 s and the lines before it stay. A line too short to use (under 8 CSS px, which the page does not send, a plain click on the photo included; or one the core answers `too_short`) shows "That line is too short. Draw a longer one." in the same place for 4 s; an end moved until its line is too short goes back where it was (question 40).
- "Draw Perspective Lines" in the Photo menu runs K's own handler, with its guards, and works with single-key shortcuts off (question 39).
- The card says the limit from the panel's own plan or the last solve's `limited`; the latter is not known again after the panel is reopened, and is dropped as soon as any of the four sliders is moved by hand.
- The browser build's core (`src/api/perspectiveMock.ts`) has its own small solver and warps its drawn photos; it is not the core's arithmetic.

### As built (PC-06, with the core's part of PC-07 and PC-09)

- `settings::Perspective` on `Crop`, as section 4 writes it. `Crop` stays a value that can be copied: the lines sit in four places. The newest two lines of each kind are kept; a number out of range is held to it; a number that is not one is refused (`crop.perspective`). A correction at rest is dropped when the settings are read or changed.
- Albums and `--settings` keep it. Copy settings and presets leave it out, because they leave out the whole crop: the correction belongs to one photo's viewpoint.
- `PIPELINE_VERSION` 0.24.0. PC-G1: the 80 synthetic golden pictures identical.
- `PhotoSummary.focal_diagonals` (section 2.2).
- `Renderer::solve_perspective` and `perspective_patch`, the commands of section 4.1, and `Session::suggest_crop_corrected`. Auto crop proposes with the crop model's crop carried onto the corrected canvas by its centre, at its size in pixels; its frames are placed as on any photo, inside the outline. With a correction the answer's `straighten` is `rotate` when the angle is not 0, else `level`.
- The paper of a view is what lies outside the photo **or beside the final image** (the crop's frame), and histogram and scopes do not count it; no export holds it (as built, 2027-01-01, with and without a correction). Before, the canvas was the only limit, so a view at 100 % or below whose cell is not of the frame's shape showed the photo beside the frame, a plain crop too (magnified views, levels and thumbnails never did). The limit is a window of the view's output on the sampler (`Grid::cut_to`). It is set only for a view that shows something beside the final image: a view that lies on it is computed as before, its output sharpening reading the photo around the frame at the view's edge, while a cut view mirrors at the frame's edge as an export and a magnified view do. A frame that is the whole crop canvas, which is what the open Crop panel sends, has none: the photo is seen whole. A colour pick's square reads only its pixels on the final image.
- The magnifier's first picture of a mosaic that is not Bayer (X-Trans and others) costs the whole photo: such a mosaic has no full-resolution tiles, so a 100 % view of it runs the stages after the demosaic over all of it. Measured on the 40 MP X100VI, 336 px patch, no graphics card, optimised dev build, load 5 to 7: 12 to 17 s (of 17.3: bin and gains 0.27, lens-table gains 0.35, noise sigma 0.29, denoise 3.4, colour-noise filter and detail 5.8, capture sharpening 5.2, lens warp 2.0), then 40 to 90 ms anywhere on the photo, and the 100 % view uses the same image. The demosaic itself was made for the Fit view (about 90 s there, 27 s on lavapipe). Not changed. To show a soft picture at once: answer the patch first from the group the Fit view holds (1/4 here, so 84 px magnified four times, about 90 ms), marked not sharp as a view's coarse frame is, and let the panel ask again; `perspective_patch`, the command and the magnifier each need that second answer.
- The magnifier: the part of the crop canvas under the patch, at 100 %, at the priority of a view; a newer request cancels the one before; the picture is kept in memory like a face's and never written. On the build machine (Linux, 4 cores shared, load 7 to 8, no graphics card, optimised dev build), a 24 MP photo, 336 px: **2.5 to 3.0 s for a part of the photo not yet developed at full size, then 90 to 155 ms** for a patch near it. Not measured on a Mac.

**What takes the correction.** The renderer builds every geometry in one place, so the answer is the same for all that show the photo:

| Picture or number | Correction |
|---|---|
| View, whole-image levels, mapped points, Pick white | yes |
| Filmstrip thumbnails, node thumbnails, look tiles | yes |
| JPEG, TIFF, PNG, linear DNG and its preview; the estimated file size | yes (the DNG's pixels hold it) |
| Faces (finder, crops) and the Film pass | yes, as they take the crop |
| Histogram and scopes | yes; the paper is not counted |
| Object selection | no: it reads the photo before any crop |
| Auto values, Auto crop's analysis | no: both read the photo before any crop; Auto crop's frames are fitted inside the corrected photo |
| `solve_perspective` | the lens's bend only |
| Magnifier | yes, on the whole crop canvas |

### As built (PC-04)

The graphics card's sampler makes the correction: views, whole-image levels, thumbnails made by a view job, the magnifier's patch, exports and the DNG's colour stage. The CPU samples a corrected photo only where it samples any other: with the card switched off or after it has failed. `PIPELINE_VERSION` did not move, and without a correction the sampler's output is the same bytes as before (25,026,000 values over 400 grids, one hash before and after).

- **The map in blocks** (`ym_gpu::cpu::sampler`). The card cannot divide by the third coordinate from numbers the size of a photo in f32 (D4). The host gives each block of output pixels, in f64, its middle `p0` as a whole and a fraction of a pixel, the map's Jacobian `J` there and `g`, and the shader computes `p0 + J d / (1 + g . d)` for the displacement `d` inside the block, which is the projective map itself and not an approximation of it. Blocks sit on absolute output positions, so a tile is the whole frame bit for bit (D5). A block is 32 output pixels, halved down to 4 while the map shrinks the picture so much that a block would span more than 48 source pixels (the f32 rounding of `J d` would show). The middle of a block that is partly off the canvas is taken inside the corrected photo.
- **A second pipeline**, `sampler_perspective` (the same front with `sampler_blocks.wgsl` in place of `sampler_tables.wgsl`; 48 bytes a block at binding 2, at most 3 MiB for an export tile). It is not part of the warm-up at the start: it compiles on the first corrected frame.
- **The host's cost of the block table** for one picture (release build, Linux build machine, one thread, a 60 MP photo turned 12 and -8 degrees): a 2560 x 1600 fit view with blocks of 8 (64,000 blocks) 1.4 ms, with blocks of 4 (256,000 blocks, most of them paper) 5.1 ms; a 1024 px export tile under 0.03 ms. What all blocks share is worked out once for each table (`SamplerGrid::perspective_blocks`); before that the same three took 4.8, 23.7 and 0.07 ms.
- The lens's bend takes the block's position into the same Newton steps as a table position. The inside test stays the host's. A corrected grid is never snapped (`docs/17` section 19), so a crop of a whole-image level and a window render of the same pixels may differ by up to the position error below, which is not tested.
- **Position error** against the f64 chain: 5.0e-6 source px at most up to a shrink of 4 and 4.3e-6 of an output pixel at any zoom (5.6 million positions in f32 on the CPU); 4.2e-6 px measured on lavapipe at positions up to (17000, 11800), where the straightened tables are 1.7e-6 px.
- **PC-G4** (`ym-core/tests/perspective_gpu.rs`, lavapipe): 640 cases (all orientations and quarter turns, both angles to 30, Amount, Aspect, Straighten to 45, 325 with the bend, zooms 0.02 to 4, windows and 500 tiles). Inside mask identical, tiles bit for bit. Worst value difference 6.0e-7 without the bend, 4.8e-7 with it on photos up to 600 px wide, 7.1e-6 with it on larger ones, where the bound is the bend's own far-corner bound (1e-5; the same sizes without a correction measure 3.3e-6 to 3.8e-6). Places in the photo: 2.2e-7.
- Exports and views against the CPU (same bounds as without a correction): the display-linear export 8.0e-4, the DNG's pixels 3.4e-3 (3.6e-3 without a correction), fit and 100 % views 1 code, the magnifier 0. The app and `ym` write the same bytes with the card on, DNG included.
- **Times on the software device** (lavapipe on 4 cores, dev profile, a 24 MP synthetic ARW; not a judge of PC-G8, which needs a Mac). A 2560 x 1600 fit view while a slider moves, median of 8 frames: Straighten only 1.05 s; corrected 1.00 s with the card's sampler and 1.19 s with the host's (as before PC-04; the host's sampler took 199 ms of it, 92 ms under Straighten). A JPEG export of 0.8 of the frame, three runs each: Straighten only (15.4 MP out) 29 s before and after; corrected (19.1 MP out, the canvas being larger) 24.9 s before, when the card gave up and the CPU made it, and 33.5 s after. This software device is slower than the CPU reference for any export (with the card off: 21.7 s Straighten, 25.0 s corrected), so the rise is the card doing the work on the same four cores; per output pixel the corrected export costs less than the straightened one.
- A 1024 px export tile reads at most 2424 x 2044 source pixels under any correction within the limits (56 MiB of three planes), within the 128 MiB design binding.

### As built (PC-05)

A correction gives each part of the picture its own scale. Without a correction every output byte is as before (golden set 80 of 80 identical), and `PIPELINE_VERSION` did not move.

**What takes which scale.**

| Stage | Scale | Why |
|---|---|---|
| Radial, Linear, brush strokes, Relight | positions in the photo, as before | correct by construction |
| Grow, Feather, Refine of a mask row | the photo's scale at the middle of the row's edges (`ym_color::mask::LocalScale`) | anchored to the photo |
| Object Removal: rim, ramp floor, reduced-view widening | the scale at the middle of each piece | anchored to the photo |
| Analysis of a removal | the photo before any crop, as before | a correction never changes it |
| Face Refinement: protect mask and its halo | the row's local scale | anchored to the photo |
| Film halation and grain, Blur, output sharpening | one scale, the output's | see below |
| Export tile reservation | the largest source rectangle a tile reads | 5.09 times the square at vertical 25, horizontal 15 (6000 x 4000, tiles of 1024) |

Film is print-anchored: the corrected picture is treated as the photo a turned camera would have taken, and 36 mm is the long edge of the output. Blur stays a share of the picture's long edge (`docs/33` section 2.2; question 42, answered: kept even). A removal at 100 % in a part that the correction shrinks a little widens no hole, as in a straightened export.

**Measured** (`ym-core/tests/perspective_effect.rs`, run by hand): the effect of a stage on a corrected photo against its effect on the flat photo carried through the same map. Synthetic 24 MP-shaped scene rendered at small size, CPU. 8-bit codes, the worst 7 x 7 mean over the cases vertical 10 and 20 degrees at 24 and 50 mm, horizontal 20, vertical and horizontal 10 (the cases whose mask lies inside the frame).

| Stage | Worst 7 x 7 | Note | Proposed bound |
|---|---|---|---|
| Radial | 1.1 | the floor of the comparison | 2 |
| Relight | 1.2 | | 2 |
| Feather | 5.8 (was 6.5 on vertical 20) | width 53.9 px against 56.2 at vertical 20, 24 mm, far side (was 41.4) | 10 |
| Refine | 5.3 (was 6.3) | 32.2 px against 34.0 (was 25) | 10 |
| Grow | 36.6 (was 50.8) | 1 to 2 px of rim; area 65,028 against 65,251 (was 60,684) | 60 |
| Heal | 44 (one heal on a corner of four patches) | same place, size and fill by eye | 60 |
| Film halation | 4.3 | even by design | 8 |
| Film grain | 6.5 | even by design | none |
| Blur | 43 | even by design | none |

The bounds are proposals, not gates. On a real photo (X70 RAF, vertical 20, 24 mm) the comparison itself measures 9 codes for a Radial mask; Feather measures 10, Grow 61, Relight 5, Heal 5, Blur 86.

**Left as it is.** One scale for a row is not a scale that varies inside it: a row that spans the picture from far to near is right at the middle of its edges only, and Grow stays a square dilation, so its rim is off by 1 to 2 px where the perspective shears. Aspect stretches one axis more than the other (up to 41 % each at the ends of the slider), which one isotropic scale cannot follow. Both would need a filter that varies over the picture: a proposal for later, not built.

**Caches.** A removal's analysis is keyed by the photo, the Input's colour and the removal itself, never by the crop or the correction, so dragging a slider recomputes no analysis. Mask planes are keyed by the geometry, correction included, and the device's removal clusters by a hash of the render's geometry, so both are made again.

**Memory** (`ym render` of an X-T5 RAF with a Brush mask, a heal and a Film node, CPU, `YELLOWMOON_RAM_GB=8`, debug profile): peak 3855 MiB for an 80 % frame, 4049 MiB with vertical 15 on it; 4057 MiB for a 50 % frame, 4033 MiB with vertical 25 and horizontal 15.

**Time** (lavapipe, 4 cores, load average 5 to 6, a 2560 x 1600 view of a 24 MP synthetic photo with a Brush mask, median of 7 frames, one run each): CPU before 3114 ms straight and 3515 ms corrected, after 3790 and 3929; device before 1814 and 1971, after 1872 and 1825. The straight case runs no new code, so the difference on the CPU is the machine.

**Not checked:** a Mac; Fill removals; a Face Refinement node with real faces (its models are not in the repository); the lens's bend apart from the rest; a view against the same pixels of an export with masks.

### As built (PC-05, the check against OpenCV)

`tools/perspective/` (README there) and the CI job `perspective-oracle`. It writes sections 2.1 to 2.5 again in Python, renders with `ym --cpu` and compares. Numbers below: Linux build machine, `ym` of commit b82b681c.

- **An export's frame** is whole pixels of the crop canvas: the size is the frame's size rounded, the origin rounded and kept inside, one output pixel for one canvas pixel, with a correction too. A first comparison that scaled the frame exactly was 0.3 to 0.9 px off; with this rule the patch offsets of the synthetic cases are at most 0.18 px (medians 0.03 or less).
- **The reference.** OpenCV `warpPerspective`, cubic, in linear sRGB. One sample a pixel has no anti-aliasing, while the sampler averages sub-samples once the map shrinks any part of the photo by more than 1.25 (the whole photo, not only the frame). The verdict is the warp at twice the size averaged down; the one-sample numbers are printed beside it.
- **PC-G3, synthetic** (78 cases: both angles, Amount, Aspect, Straighten, 8 orientations x 4 quarter turns, frames, 24 to 200 mm and 14 mm, the limits). Anti-aliased reference: all met, worst median 0.166 and 99th percentile 1.66; floor (Straighten only) 0.028 / 0.49. One sample a pixel, the gate read literally: **16 of 78 miss**, all on the 99th percentile, worst 2.17, all with a shrink above 1.25.
- **PC-G3, real photos** (straighten only, vertical 12, both -14/10, 20/20 with Aspect -20 turned 90), anti-aliased reference:

  | Photo | Met | Worst median / p99 |
  |---|---|---|
  | X-A1 (Bayer) | 4 of 4 | 0.077 / 1.90 |
  | X100VI | 3 of 4 | **0.41 / 2.47** (the turned 20/20 case) |
  | X70 (ISO 6400, +2.6 EV) | **0 of 4** | 0.65 / 4.91; Straighten only 0.48 / 4.91 |

  The misses are the photo's noise and sharpened detail, which the order of warp and colour treats differently; offsets there are at most 0.16 px. Without sharpening and with full noise reduction the X100VI case gives 0.076 / 0.49 and the X70 gives 0.13 to 0.22 / 1.80 to 2.29 (1 of 4 met). **PC-G3 is therefore not met on noisy real photos**, and neither is the same comparison for Straighten alone.
- **PC-G2 from outside:** 176 drawn lines in 24 pictures (14 to 200 mm, all orientations, angles solved from the ends in Python): worst 0.0044 degrees, 0.04 px from their places.
- The 14 mm and 24 mm cases at the limits agree in size and place with section 2.5 written again. Not covered: the lens's bend with a synthetic photo, the graphics card, the DNG export.

**Measured after it (2027-01-02): the kernel switch is seen.** `sharpness.py`. Above a largest shrink of 1.25 anywhere in the *whole photo*, the whole picture changes from Catmull-Rom to 2 x 2 bilinear sub-samples, between two neighbouring slider positions.

- **Step between 0.1 degree under and over the switch**, detail against the one-sample warp, as fine detail (less a sigma 1 blur) / 1/4 cycle per pixel / 3/8, in far (stretched), middle and near patches: drawn scene at 24 mm (switch at vertical 18.12) -11 to -14 / -18 to -23 / -25 to -30 %; at 16 mm (9.52) -11 to -13 / -18 to -23 / -29 %; X-T4 photo (ISO 160, 24 mm) sharpening 0 -16 to -21 / -24 to -29 / -36 to -46 %, default output sharpening -18 to -21 / -23 to -27 / -29 to -37 %. The far patch loses as much as the near one. Over 4 degrees on either side the ratios hardly move: it is one step. At 300 % on the X-T4 photo the grain of a grey mat and of wood is visibly smoother just over the switch, more so with sharpening; on high-contrast edges the change is slight.
- **Where it happens** (3:2, either sign, the largest shrink passing 1.25 below 30 degrees):

  | f35 mm | 14 | 16 | 20 | 24 | 28 | 35 | 50, 85 |
  |---|---|---|---|---|---|---|---|
  | Vertical, landscape (Horizontal, portrait) | 8.1 | 9.5 | 12.9 | 18.1 | never | never | never |
  | Horizontal, landscape (Vertical, portrait) | 5.4 | 6.3 | 8.1 | 10.1 | 12.6 | 19.8 | never |

- **One angle alone: all of it comes from photo corners outside the frame.** Over the largest frame of the photo's shape the shrink stays at or under 1.23 (14 to 28 mm, up to 30 degrees). With both angles equal the frame itself passes 1.25 (5 degrees at 14 and 16 mm, 7 at 20, 9 at 24, 11 at 28), within a degree of the whole photo.
- **Catmull-Rom instead** (computed for one axis on gratings, not rendered): contrast kept at 0.25 / 0.30 / 0.35 cycles per source pixel and a shrink of 1.25 is 0.94 / 0.89 / 0.81 against the box's 0.71 / 0.61 / 0.51. The price is aliasing, as the amplitude of the false pattern over the true one's: at 1.25, 0.61 and 0.54 for 0.45 and 0.48 cycles (box 0.31, 0.26); at 1.5, 0.81 to 0.54 for 0.35 to 0.48 (box 0.45 to 0.19); at 2, 0.89 to 0.70 for 0.30 to 0.48 (box 0.44 to 0.04).

**Real photos against their own floor** (anti-aliased reference, median / p99; the floor is Straighten only at the same sharpening and noise reduction, the same at turn 0 and 90):

| Photo, settings | Floor | Vertical 12 | Both -14/10 | 20/20, Aspect -20, turned |
|---|---|---|---|---|
| X-A1, as developed | 0.025 / 0.70 | 0.025 / 0.67 | 0.072 / 1.90 | 0.077 / 1.55 |
| X-A1, calm | 0.011 / 0.35 | 0.012 / 0.34 | 0.032 / 1.18 | 0.050 / 1.03 |
| X100VI, as developed | 0.15 / 1.50 | 0.15 / 1.42 | 0.13 / 1.34 | 0.41 / 2.47 |
| X100VI, calm | 0.013 / 0.11 | 0.014 / 0.12 | 0.013 / 0.10 | 0.076 / 0.49 |
| X70, as developed | 0.48 / 4.91 | 0.45 / 4.73 | 0.65 / 4.50 | 0.64 / 4.30 |
| X70, calm | 0.14 / 2.29 | 0.13 / 2.18 | 0.22 / 2.01 | 0.22 / 1.80 |

Where the shrink is 1.25 or less (Vertical 12; Both on the X100VI) the correction adds nothing to the floor. Where the sampler has switched it adds up to 0.26 in the median and 1.2 in p99 (on the X70 only the median rises, 0.07 to 0.17; its floor alone misses). That addition is the box kernel against the reference's cubic.

**To be fixed in PC-14:** the kind of filter will follow the zoom alone, as with Straighten, and the filter will widen by the local shrink, continuously.

## 10. Questions for the owner

Numbered as in the chat. **Answered 2027-01-01: "Go with recommendations"**, so each recommendation below is the decision: 31 a, 32 yes, 33 not in the first version, 34 yes, 35 built now and switched on in the first release after 27 March 2027. Questions 36 to 38, asked with the mock-ups: **answered 2027-01-01, "go with recommendations for the perspective panel"**. Questions 39 to 41, asked with the built panel: **answered 2027-01-02, "Go with recommendations"**. Question 42: **answered 2027-01-02, "keeping it"**.

- **31. How the lines work.** (a) Draw them on any edge, and the photo straightens when you let go (Lightroom's way), *recommended*; (b) Capture One's way: ready-made lines or a four-sided shape to drag into place, then Apply.
- **32. The sliders.** Vertical, Horizontal, Amount and Aspect, as in Capture One, without its Skew. Amount is 100 % by default. *Recommended.*
- **33. Auto.** A button that finds the upright edges and straightens them by itself. *Recommended:* not in the first version; add it as the next step.
- **34. A magnifier** while a line's end is dragged. *Recommended:* yes, in the first version.
- **35. Vertical and level lines together.** *Recommended:* build it, and switch it on in the first release after 27 March 2027. (A point of M4-H4; the reason was given to the owner with the question.)
- **36. The look** of the card, the white lines and the magnifier, as drawn in `design/perspective/`. *Recommended:* yes. **Yes.**
- **37. The words:** "Draw lines" with "or press K" beside it; "Drag along an edge that should be upright or level."; "These two lines cross. Draw them along edges that run the same way."; "This is as far as the photo can be corrected."; the tooltip "Draw along an edge that should be straight (K)". *Recommended:* yes. **Yes.**
- **38. While Draw lines is on:** the frame's handles are hidden, and a third line of one kind replaces the older of the two. *Recommended:* yes to both. **Yes to both.**
- **39. A menu item for Draw lines.** K is a single-key shortcut, so with that switch off the button is the only way. *Recommended:* "Draw Perspective Lines" in the Photo menu, under Auto Crop. **Yes** (2027-01-02).
- **40. A line too short to use** disappeared without a word. *Recommended:* a sentence in the panel for 4 seconds: "That line is too short. Draw a longer one." **Yes** (2027-01-02).
- **41. Lines are drawn with a mouse or trackpad only.** From the keyboard a line that is there is moved or deleted, and the sliders make the same correction. A screen reader says "Vertical line 1" or "Level line 1" and "top end", "bottom end", "left end", "right end". *Recommended:* keep it for the first version. **Yes** (2027-01-02).
- **42. Blur under a correction.** A Blur node blurs the whole picture evenly, because `docs/33` section 2.2 makes its radius a share of the picture's long edge; it does not grow where the correction stretches the photo. *Recommended:* keep it even. **Kept even** (2027-01-02).
