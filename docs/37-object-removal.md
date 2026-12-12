# 37 · Object Removal

Object Removal takes something out of the photo: sensor dust, a stray hair, a wire, a road marking, a sign, a bin, a mole. The person marks it (clicks the object, paints over it, or places a spot) and it is gone. **One node does both jobs**, because for the person they are the same action. What differs is how the gap is filled, and the node decides that from where the mark sits and how big it is: a small or thin mark is **healed** (texture copied from a nearby patch, brightness and colour matched to the hole's edge; on skin the patch comes from skin only) and a larger object is **filled** with content built from the rest of the photo. This file covers what it does, its controls, how the fix is found, the maths of applying it, where the node sits in the graph, the settings, the pipeline version, the tests, the speed budget, the questions for the owner, the mock-ups and the tasks.

**Status: planned (OR-01, 2026-12-12). Nothing is built, and no fill method is chosen.** The owner's request of 2026-12-12: "I want to add Object Removal node now. Mainly to remove selected objects like debree, markings, dust, etc. But also remove elements from skin. Should it be two nodes or just one would be fine?" Our answer was one node, and the owner said "go ahead". It is planned as milestone OR of `docs/15`: this spec, a bench of fill methods (OR-02), mock-ups (OR-03) and a task list. **The fill method is decided by the bench, which the owner sees before choosing** (§3.6), as Relight's surface source was. The research is `research/research_notes/Object removal node methods and models/` (three notes); **this file wins where they differ**, and where a note says "not verified" this file says so too. Lightroom's Remove, Capture One's Heal layers, Resolve's Patch Replacer and the others are references for what a person expects, nothing more: the design, the words, the maths and the pictures are ours, and we copy no code, text or interface art from any tool (`docs/14`).

**In short.**

- A new node kind, `removal`, in the graph of `docs/23`: a numbered node with the `picture` and `key` ports, a thumbnail and a number on its card. Name in the interface: **Object Removal**. Add node › **Object Removal**, "Remove dust, marks and objects." It counts toward the 64 nodes. It is **placed right after Main** by default (nothing can go before Main; §5, §12 item 22) and it removes from the picture it receives.
- **A list of removals in the node.** Each removal has **a selection** (reusing the mask tools: **Brush** to paint over it, **Object** to click it with SAM 2.1, **Spot** to place a circle), **a Method** (**Auto**, **Heal** or **Fill**) and, for Heal, **a source** (automatic, with Refresh, or dragged by hand). **Auto** heals when the hole is thin, small or on skin and fills otherwise, by a rule written in fractions of the long edge so the preview and the export agree (§2.3).
- **Two parts, and only one of them is quick.** The **analysis** of each removal (which pixels of the photo to copy into the hole) runs once, in the background, on its own worker, and is kept in memory, never saved. **Applying it is cheap**: a gather from the node's actual input picture plus a smooth tone correction recomputed on every render from the current picture (§3, §4). Dragging a slider elsewhere in the graph does not run the analysis again.
- **The result of the analysis is a correspondence field, not pixels**: for each hole pixel, the place in the photo it is copied from. So the fill carries the photo's own grain, grading upstream does not invalidate it, and the CPU and the device agree by construction (§3.1).
- **Heal** picks the source by comparing a band around the hole with candidate places inside a search radius, then matches tone to the hole's edge. On skin the source is restricted to the skin of the same face, from the skin mask Face Refinement already makes, **without a Face Refinement node in the graph** (§3.5). Thin marks (wires, hairs, scratches) can use a diffusion fill for the structure (§3.4).
- **Fill** is decided by a bench (OR-02) the owner sees: (A) classical multi-scale patch completion that writes the field directly; (B) **MI-GAN** (MIT) as a coarse guide to the same search; (C) **Big-LaMa** (Apache-2.0) as the guide. B and C were trained on Places data whose image terms we could not confirm at the source: that is the owner's decision, as MoGe-2's was (§3.6, §11). Large objects are the hard part: filling from the photo works on **texture** (grass, sand, water, sky, asphalt), not on **structure** (a fence line, a building edge behind the object).
- **Not in this version:** generative (diffusion) fill; automatic detection of objects, people, wires or dust; removing an object's shadow or reflection by itself (the person marks it too); Clone; Agent Grade does not use the node (§1.2).
- **Patents.** The design **does not use PatchMatch's randomised search and propagation**, which the notes report under an Adobe patent we have not read the claims of; a deterministic coarse-to-fine search is used instead (§3.7). The two patents are risks in `docs/16`, with a freedom-to-operate check before 1.0 beside M4-H4.
- **Exact identity.** A node with no removals, a bypassed node, and every pixel outside the holes and their edge band are the input's bits. **`PIPELINE_VERSION` takes the next minor step when the node is built** (0.20.0 on top of today's 0.19.0), and the release number is asked of the owner then (§8). No existing graph changes by a bit.

## 1. What it does

A photographer has a landscape with six dust spots in the sky and a wire across the corner. A street shot has a bin in front of a wall and a painted arrow on the road. A portrait has a mole the person would rather not keep and a hair across the cheek. A mask and a grade cannot take any of these out; they need new pixels. Object Removal makes them from the same photo:

1. Add node › Object Removal. It starts with an empty list and the **Spot** tool ready: "Click an object, paint over it, or place a spot."
2. Mark what to remove. **Click an object** (SAM 2.1, the Object mask's tool, `docs/23` §4.4), **paint over it** (the Brush), or **click a spot** and drag to set its size. Each mark is one **removal** in the list. It is fixed at once if the analysis is quick; "Finding…" shows while it runs.
3. Look at the result. If a heal took its texture from a place the person dislikes, **drag the source outline** or press **Refresh** ("Try another source"). If the area is large and the fill is wrong, mark less, mark it in pieces, or switch the Method to Heal or Fill.

### 1.1 How it differs from what exists, and what it reuses

| | What it does | Object Removal node |
|---|---|---|
| **Face Refinement** (`docs/27`) | Finds every face and retouches its skin automatically: a gain map for small blemishes, dark circles, even skin, grading, teeth | **Stays as it is.** It is the automatic whole-face tool and it changes only gain (a multiplicative correction of what is there, `docs/27` §6). Object Removal is for "remove this particular thing": it **replaces pixels** with others from the photo. It **reuses Face Refinement's faces and skin mask** to keep a skin source on skin (§3.5), without needing the node in the graph |
| **Brush, Object, Radial masks** (`docs/23` §4) | Select a region for a grade | **Reused as the selection.** A removal's selection is a Brush row, an Object row (SAM 2.1) or a Spot (a Radial-like circle) with the mask rows' own fields and raster code (§2.2, §6.1) |
| **A corrector with a mask** | Grades the selected pixels | Cannot make new pixels. The Heal and Fill methods do |
| **Relight** (`docs/36`) | Analyses the photo once, in the background, keeps the result in memory, applies it cheaply | **The same split** (§3.3): own worker, "Finding…", states, never saved, an export makes its own, the analysis independent of grading upstream |
| **Film and Face Refinement regions** (`docs/24`, `docs/27` §10) | Make the node's picture before the colour pass, in regions made whole once | **The same route** (§7): a removal's region is made whole and kept, the areas the render asks of the node's input are widened to hold it |
| **Lightroom's Remove, Heal, Clone; Capture One's Heal layers; Resolve's Patch Replacer** | Click or paint, with a source shown as a second outline for Heal and Clone, Refresh for another source, a spot list | **The same gestures where they fit** (§2). Lightroom's generative Remove needs the internet and is not deterministic; ours is neither (hard rules 7 and 8) |

### 1.2 What is not in this version

- **Generative (diffusion) fill.** It breaks determinism and the size and cost limits (`research_notes/.../fill_methods_and_models.md` §2.5: OpenRAIL or non-commercial weights, gigabytes, a latent VAE that re-renders the crop), and it invents objects, which is wrong for "remove".
- **Automatic detection** of objects, people, wires, power lines or **dust**. *A later task* (OR-22 for dust; §9.2 and the notes' §4 have the physics for it). A person marks what to remove.
- **Removing an object's shadow or reflection by itself.** The person marks the shadow too (it is a second removal, or one brush stroke over both). Lightroom's "Detect objects" does this with a model; we do not.
- **Clone** (copy a place exactly with no tone match). *A later task, OR-23, unless the owner says yes now* (§11 question 3). Heal with a manual source is the nearest thing.
- **Training a model of our own.** The notes put training a fill network far over the remaining Modal budget (about $13.5 of the $30 cap; Big-LaMa took 1,920 V100-hours); nothing is trained (§11 question 7).
- **Agent Grade does not get the node**, as for Relight: the kind is added to the agent's exclusions (OR-04).
- **A clean plate from other frames** (Resolve's Object Removal needs neighbouring frames; a photo has none).

### 1.3 Three recipes

- **Dust on a sky.** Turn on **Show spots** (§2.6), so the spots stand out. Choose the **Spot** tool and click each one; drag to size it. Each is a Heal, taken from a nearby patch of sky; Auto picks the source. Copy settings carries the spots to the next frame of the shoot (sensor dust sits at the same place in every frame; §6.3).
- **A road marking.** Choose **Brush** and paint along the marking, over it only. The hole is thin and long, so Auto heals: it copies the asphalt beside the marking, in short pieces along it, and matches the tone to the edges (§3.4). If the marking is wider than the thin rule allows, switch the Method to Heal.
- **A mole.** Place a **Spot** over it on the face. The hole is on skin, so Auto heals, and the source is restricted to the same face's skin: never lips, brows, eyes or hair. Refresh tries another patch of skin; the Grow slider catches the mole's soft edge. A **tattoo** or a scar bigger than the skin rule allows becomes a Fill whose source is also skin only (§3.5).

## 2. Controls

All copy is British, short and plain. Controls are glasscn's (`docs/16`); a control glasscn has is never hand-written. The mock-ups are `design/object-removal/` (§13).

### 2.1 The panel

| Part | Content |
|---|---|
| Head | The compact head of a node (`docs/23` §7.5): the number chip, the name ("Object Removal"), the line, Bypass, Reset, More. Line: "No removals", "3 removals", "Finding… (2 of 5)", "Can't be made", "Bypassed", "Not connected" |
| Tab | **Removal** (one tab; its accent is decided by the mock-ups, OR-03). There are **no trims, no grade, no curve and no Mask tab** (§5, §12 items 19 and 20) |
| Cards | **Tools** (Click object · Brush · Spot, one active; their options: the Object card's Add point, Remove point and Box, `docs/23` §7.6; the Brush's size and hardness; Esc ends a tool) · **Removals** (the list: a row per removal with its kind glyph, a number, the method the row resolved to ("Heal", "Fill", "Heal and fill"), a state, an eye and a delete) · **Selected removal** (Method, Source, Grow, Edge) · **View** (Show spots and its Threshold; §2.6) |
| Keys | ⌘1 selects the tab. B bypasses, M is Show mask (§2.5), Delete removes the selected removal when the list has focus. No other new single key |

### 2.2 The selection: Brush, Object and Spot

Each removal's selection is **one mask-row-like item**, so the raster code and the page's tools are reused (`docs/23` §3.3, §4):

| Tool | Stored as | What the person does | Notes |
|---|---|---|---|
| **Brush** | the Brush row's fields: `strokes` (size, hardness, erase, points), `grow`, `refine` | paints over the thing; Alt-drag erases | A brush stroke is a vector, so **the hole is drawn at the analysis resolution** (§3.2), not enlarged from the 2048 px working raster of an ordinary Brush row. **The Removal Brush starts at size 0.008 of the long edge** (about 48 px on a 6000 px photo), not the mask Brush's 0.03: a single stroke's thickness is its size, so 0.03 would always be Fill under the Auto rule (§2.3) and 0.008 is Small, a Heal (the mock-ups found this; *starting*) |
| **Object** | the Object row's fields: `points`, `box`, `grow`, `refine` | clicks the object (SAM 2.1 small, the encoder once per photo, 1.5 to 5 s *estimated*, `docs/23` §4.4); Alt-click removes a part; Box | The hole is **grown a little to catch the edge**: a new Object removal starts at Grow 20 (0.2 % of the long edge, `docs/algorithms/06` §5 step 3: Grow 100 is 1 %) and Refine edges 50. The click is refused as for the mask: "Nothing found there. Click another part of the object, or draw a box." **A contact shadow may or may not be in SAM's mask** (it often takes the shadow under a bin's wheels and leaves a long cast shadow); the node does not add or take away shadows by itself (§1.2), so what is left is marked as a second removal or caught with Grow |
| **Spot** | `center` `[x, y]` and `radius` (a fraction of the long edge) | clicks to place a circle; drags to set its size | The Radial row's maths with `rx = ry = radius`, angle 0. A click without a drag makes a spot of a starting size, 0.4 % of the long edge in radius (our arithmetic: about 24 px on a 6000 px photo, dust at f/16 to f/22, §9.2; *starting*) |

**The hole** of a removal is where its selection is at least 0.5 after Grow (and, for an Object row, Refine edges). **A hole with islands is filled solid**: a ring painted round something takes the something with it (§12 item 34). The selection's own Feather and Opacity do not exist here; the blend width is **Edge** (§2.4).

### 2.3 Method, Auto and the source

| Control | Choices | Default | Meaning |
|---|---|---|---|
| **Method** (segmented control) | **Auto**, **Heal**, **Fill** | Auto | **Auto** chooses by the rule below. **Heal** copies a nearby patch and matches its tone (§3.4). **Fill** builds new content from the rest of the photo (§3.6). The line under it says what Auto chose: "Auto: healing", "Auto: filling", "Auto: healing and filling" (a removal can have several separate pieces; the rule is applied to each piece) |
| **Source** (Heal only) | **Automatic**, or a **dragged** outline | Automatic | The source is shown on the photo as a second outline, the shape of the hole moved to where the texture comes from, **joined to it by a line**; drag it to set the source by hand. **Refresh** ("Try another source") takes the next best candidate; **Reset source** goes back to automatic. Fill has no source control: the line says "Filled from the rest of the photo." On skin the line adds "Copying from skin only." |

**The Auto rule.** It is applied to each connected piece of the hole, **at the analysis resolution**, in fractions of the long edge `L` of the photo frame, so a preview, a reduced export and a full export choose the same (§3.2). With `t` the piece's thickness (twice the radius of its largest inscribed circle) and "on skin" as in §3.5:

1. **Thin** (`t` ≤ 0.004 `L`): **Heal**, whatever its length. This is dust, hairs, wires, scratches and thin markings. A piece thinner than 0.0015 `L` uses the diffusion path of §3.4.
2. **Small** (`t` ≤ 0.010 `L`): **Heal**, in short pieces along its length (§3.4).
3. **On skin** (the piece mostly inside the skin mask) and `t` ≤ 0.020 `L`: **Heal**, from skin.
4. **Otherwise: Fill**; on skin, with a skin-only source.

These numbers are **starting values** (our arithmetic from the notes: dust at f/11 on a 61 MP body is 36 to 50 px, a road marking is a few tenths of a percent to one percent of a wide frame; none is measured on real marks); OR-08 and OR-19 check them on the synthetic sets and the contact sheets, and the rule's constants are versioned (§8). *Question 12 in §11.*

### 2.4 Grow and Edge

| Control | Range | Default | Reads as | Meaning |
|---|---|---|---|---|
| **Grow** | −100 to 100 | Object 20, Brush 0, Spot 0 | "20" | How far the hole reaches past the selection's edge, as the mask's Grow: ±1 % of the long edge. Plain words: "How far the fix reaches past the edge of what you marked." |
| **Edge** | 0 to 100 | 30 | "30" | How softly the fix blends into the untouched photo at the hole's edge. The ramp is `e = Edge/100 · min(0.005, 0.5 t) L` wide, at least 1.5 output pixels, **outside** the hole (§4.1), so the person's mark is always fully replaced. Plain words: "How softly the fix blends in at its edge." |

There is no Strength, no Opacity, no colour control and no per-method tuning. **An eye on each row** turns one removal off (it counts as absent; §12 item 31).

### 2.5 Show mask and the outlines

**Show mask** (M) is the ordinary Show mask of the node's key `m`: the union of the holes with their edge ramps (§5). While the node is selected, **the photo shows a thin outline round each hole** (the selected removal's brighter), and a Heal's source outline and line (§2.3). The outlines are page overlays, not part of any render, export or thumbnail.

### 2.6 Show spots

A toggle in the View card, **exclusive with Show mask, Show depth, Show surface map, Show light and the row eyes** (turning one on turns the others off). It is a view like those: no patch, no undo step, not copied, saved or exported, not in the Before view, a thumbnail or the pixel readout. It shows the node's input picture **stretched in local contrast**, so dust and marks stand out, as Lightroom's Visualize Spots does (the notes, `removal_tools_and_interaction.md` §1; the idea is generic, the maths here is ours): with `Y` the picture's LogC4 luma code and `G_σ` a Gaussian of `σ = 0.006 L` (about 36 px on a 6000 px photo, *starting*),

```
d     = Y − G_σ(Y)                          a high-pass, in LogC4 codes
shown = clamp(0.5 + d / (2 · T), 0, 1)      T the Threshold, in codes
```

drawn as grey. **Threshold** (the slider next to the toggle, 0 to 100, default 50) sets `T = 0.0065 · 2^((50 − slider)/25)` codes, that is 0.1 stop at 50 (`docs/02` C9: one stop is 0.0648 codes), halved or doubled every 25 steps (*starting*). The view is a new `mask_view` style (`spots`) drawn by the core on the CPU and the device alike; it is spatial (reach 3σ) and it reads **the node's output, with the removals applied** (a removal whose row eye is off counts as absent, as everywhere), so a speck already removed disappears from the view and one still left stands out. Reading the input instead would show every speck after it is gone (the mock-ups found this, `design/object-removal/08b-show-spots-thresholds.jpg`: 0 of 6 specks seen on the output, 6 of 6 on the input); to see the photo as the node receives it, turn the node's Bypass on. A removal still being found shows as the identity there, as in the viewer (§2.7). *Question 9, §11.*

### 2.7 Defaults and the identity

- **A new node has no removals** and renders as the identity. Its **Spot tool** is active, so the first click on the photo makes a removal.
- **A removal with an empty selection** (an Object row with no point and no box, an empty Brush) is present and selects nothing: it changes nothing, and its row says "Click the object on this photo." (`docs/23` §3.8's wording for Object).
- **Every pixel outside every hole and its edge ramp is the input's bits** (§4.1). A bypassed node passes its picture through; its key output still carries `m`.
- **Until a removal's analysis exists, that removal renders as the identity** and the head says "Finding…". A viewer never waits; an export makes its own (§3.3). A removal whose selection changes **keeps its old fix where the old and new holes overlap and shows the original elsewhere** until the new analysis arrives (§12 item 38), so a brush stroke in progress shows only its outline.

## 3. The analysis and the fill methods

The analysis of one removal answers one question: **for each pixel of the hole (and its edge band), which pixel of the photo should it be copied from?** The answer, the **offset field** `o`, is kept in memory with a few small tables (§3.1). Applying it is §4.

### 3.1 What is made, per removal

| Part | What | Made from | Cost |
|---|---|---|---|
| **Hole** `H` and **filled area** `H_d` | `H` is the selection after Grow and Refine, thresholded at 0.5, hole islands filled; `H_d = H` grown by the edge band `b = min(0.005, 0.5 t) L` (§2.4) so the ramp lies inside the filled area. One mask over the hole's box, 8 bits, at the **analysis resolution** (the photo frame at full resolution; §3.2) | the selection; Brush drawn from its strokes at this resolution; Object from the SAM mask resampled and refined on the analysis picture | tens of milliseconds |
| **Pieces** | the connected pieces of `H_d`, each with `t`, its length and its method (§2.3) | `H` | free |
| **Offset field** `o` | for each pixel of `H_d`, an integer offset `(dx, dy)` in analysis pixels (two 16-bit values: the search radius is at most 0.30 `L`, which is under 32,767 px for 61 MP, our arithmetic) to the pixel it is copied from. **Heal: one offset per piece (or per short segment of a long piece).** **Fill: a field that varies from pixel to pixel** | the search (§3.4, §3.6) | the cost of the method |
| **Rim samples** and **tone grid** | `K` points along the outer edge of each piece (`K = clamp(⌈perimeter / 16 px⌉, 8, 128)`), and a coarse grid over the piece's box (side `clamp(⌈box / 4 px⌉, 4, 64)`) with the **mean-value weights** of every grid node over the rim samples, computed once (≤ 64 × 64 × 128 floats, 2 MB for the biggest piece) | `H_d` | milliseconds |
| **Top candidates** (Heal) | the best 8 offsets, so **Refresh** is instant | the search | stored with the offset |
| **Forbidden set** | the holes of this node's other removals and of earlier Removal nodes on the chain, which are never a source (§3.8) | the settings | free |

**Why a correspondence field and not pixels** (§12 item 8): (1) **the analysis depends on the photo and the removal, not on the grading upstream**, so a slider of Main or of any node before this one does not run it again, and the gather reads the node's real input; (2) **the grain is real**: each filled pixel is a pixel of the photo, with the sensor's noise, not a smooth guess; (3) **applying is a gather**, so the device kernel and the CPU reference agree to rounding and an export at scale 1 with no geometry change is an exact copy; (4) it is small: 4 bytes a hole pixel (a hole of 8 % of a 61 MP frame is under 20 MB). What it cannot do: **put in the picture anything the photo does not have somewhere** (§1.2, §3.6).

### 3.2 The analysis picture, and what grading does not change

The search reads **the Input's picture in the photo frame at full resolution** (LogC4 / AWG4 code values, `f32`): **the photo as the camera oriented it, after the camera's own lens corrections, before the lens character, the crop, the straightening and the quarter turn** (`docs/23` §3.6, the frame every mask and the Relight surface use), **at the Input's exposure 0 EV, no output sharpening**, made by the CPU reference renderer, so the picture and the field are the same bytes whatever the machine, and the app and `ym` agree (the rule of `docs/27` §9 item 13 (a)). **It reads windows, not the whole photo**: for each removal, the box of `H_d` grown by the search radius (§3.4, §3.6), cut to the photo. A 61 MP photo is 732 MB in `f32` RGB and is never held whole; the biggest window (a hole of 8 % of the frame and a search radius of 0.30 `L` each side) is bounded by the hole limit (§6.2) and is released when the analysis ends.

**Why grading does not invalidate it.** The search compares texture and rim *after removing each side's mean* (§3.4), in the log code of the picture, where a change of exposure or a plain gain is a constant shift. The analysis therefore needs no grade and **its key leaves out the Input's exposure**, every node's trim and grade, the masks, the look, and the crop, turn and lens sliders. Positions are in the photo frame, so a crop or a straighten moves the fix with the photo, as it moves a mask. **The key holds**: the file's fingerprint; the raw group's parameters; the Input's colour (Kelvin, tint, range, noise reduction, decode options, camera profile) with crop, orientation, lens character, exposure and sharpening stripped; the removal's selection (strokes, points, box, circle, Grow, Refine); the Method; the Source (the manual offset) and the `variant`; the forbidden set (§3.1) where it meets the window; for a skin source the faces' key (§3.5); the weights' ids when a model is used; `REMOVAL_RULES_VERSION`. **It changes** for another photo, Kelvin, tint, range, noise reduction, decode options or camera profile, the removal's own fields and a model's weights. **It does not change** for Edge (the filled area already holds the widest band), the eye, the node's other removals (unless they now overlap the window), upstream grading, or the other nodes. A Kelvin drag on a photo with removals makes new analyses after 150 ms and uses the old fields meanwhile (§12 item 12). **Unverified:** whether a window can be read at full resolution without making the whole full-resolution raw group first (the face analysis found 37 s for the full group of a 24 MP photo against 1.3 s at 1400 px, `docs/27` §9 item 13 (a)); OR-06 measures it, and if the first read costs tens of seconds the fallback is to search at the reduced group and refine at full resolution.

### 3.3 The worker, the cache and the states

Each removal has **its own analysis**, run in a fixed order (by removal id) by the photo's removal worker, which follows the surface and depth workers' rules (`docs/36` §3.7, `docs/23` §4.8): **wait 150 ms after a change, then run; states Waiting, Running, Ready, Cancelled, Failed** (the Failed state has a sentence); a newer change cancels an older run; results are **kept in the photo's graph in memory, never on disk** (hard rule 4), keyed by §3.2's key; **a field of the same photo made from another key is used meanwhile** where the pixels still match; a viewer never waits; **an export makes its own field on the CPU when the photo has none of the right key**, so the bytes of an export never depend on what a viewer ran (hard rule 6, `docs/23` §4.8). The analyses of one node run in a fixed order (by removal id), and each is single-threaded or reduces in a fixed order, so **the same bytes come out on 1, 3 and 4 threads** (hard rule 8). The head's line counts them ("Finding… (2 of 5)").

A photo with an enabled Removal node that has a live removal **starts the worker for it**; a photo with several nodes makes each removal once. The Object tool starts the SAM 2.1 encoder as for an Object row. A removal on skin starts the face worker as a Face Refinement node does (§3.5).

### 3.4 Heal

**What it does.** The hole is covered by **one rigid copy**: each pixel of a piece takes the pixel at the same place shifted by the piece's offset. A long piece is cut into **segments of at most 0.10 `L`** along its main axis, each with its own offset, and the tone membrane (§4.2) runs over the whole piece so the segments meet at one tone. This is what a person does with a patch or a heal brush.

**Choosing the source.** Candidate offsets `o` inside a **search radius** `R_h = clamp(8 t, 0.02, 0.12) L` (*starting*) round the piece, found by a **deterministic coarse-to-fine search**:

1. A pyramid of box-filtered pictures (factor 2) down to a level where the piece is under about 12 px thick, and at least three levels.
2. At the coarsest level, **every** offset in the radius is scored (one pixel steps). At each finer level, the best `M = 32` offsets (at least 4 px apart) are refined by **every** offset within ±2 px. No random numbers, no neighbour-to-neighbour copying inside a level (§3.7).
3. The score of an offset is a **rim similarity**, computed in the log code on the **rim band** `B` (the pixels outside `H_d` within `b_r = max(3 px, 0.003 L)` of it, not in any forbidden or invalid place): the mean squared difference between the band's pixels and the pixels `o` away, **after removing each side's mean per channel** (so a tone difference does not dominate; it is carried by §4.2), plus a texture term `(log(E_t / E_s))²` with `E` the high-pass variance of each side, plus a small penalty for the mean tone difference beyond 1.5 stops (such offsets are refused at 2 stops, §4.2) and for distance. The weights are *starting* values.
4. **Constraints:** the whole shifted piece and its band lie inside the photo, outside every forbidden hole, and (on skin) inside the skin mask eroded by 3 analysis px (§3.5). Sources **may lie outside the visible crop**: removal runs on the photo frame, and the scheduler reads inputs "cut to the photo's extent" (`docs/23` §5.12), which OR-07 confirms (§11 question 13).
5. **The best 8 are stored**, sorted by score, ties by `(dy, dx)` in raster order. The removal's `variant` (§6.1) picks one: 0 is the best, **Refresh adds 1** (wrapping after 8). A manual **source** replaces the choice with the stored offset and runs no search.

**Thin marks.** A piece thinner than 0.0015 `L` (about 14 px on a 9500 px frame, the thickness Telea's paper treats as "usually less than 15 pixels", the notes §1.3) may use **a diffusion fill**: the Fast Marching Method of Telea 2004 (our own implementation from the paper, in fixed order) fills it from its rim, and the **source's high band is added** on top, so a hair across a sky leaves neither a smear nor a seam. Where the thin piece lies across texture (a hair across grass), the copy of §3.4 is used; the choice is the test of the thin class in §9.2 (OR-08).

**Grain.** The source carries the photo's own grain, so no grain is added where the source and the target are alike. Where tone matching moves a copy into a level with different noise (§4.3), a small seeded term is added so the noise is not lower than the surroundings.

### 3.5 Skin: the source restricted to skin

**The skin mask.** The skin of a face is the **SkinWithoutEars** part mask of `docs/27` §5.2 (the face oval minus the eyes, brows and lips, from the 478-point mesh and the Selfie Multiclass skin class), made by the face analysis on its own picture (the Input's picture in the final frame, at most 1400 px, no node's grade in the key: `docs/27` §9 item 13 (a) and (b)) and **resampled to the analysis resolution**. A hole is **on skin** when at least 80 % of its area (*starting*) lies where the mask is at least 0.5 of **one face**.

**How the analysis is shared.** The faces are found by **the face worker Face Refinement already uses** and **kept in the same cache** (`RetouchCache`, `FaceMasks`), so a photo with both a Face Refinement node and a removal on skin finds its faces **once**, and a photo with only the removal does not need the Face Refinement node: **the Removal node starts the face worker when a live removal's selection meets a face's box** (`Core::prepare_faces`; OR-09 reads how the worker is started today and records any change). This **differs from Relight's decision 62** (`docs/36` §12), which found its faces on its own picture a second time; here the faces' key has no node in it, so the cache is shared. Faces under 200 px across in the full photo are dropped by the face worker (`MIN_FACE_FULL_PX`, `docs/27` §9 item 13 (c)): **a mole on a small face is then not "on skin"** and gets the plain rule; the line under Method says so ("Face too small to find. Copying from the whole photo.").

**What changes when a hole is on skin.** (1) **Sources are restricted to the same face's skin mask, eroded by 3 analysis px** (the mask's edges are soft by about four export pixels, `docs/27` §9 item 13 (d)); never lips, brows, eyes, hair or another person. (2) **Auto heals up to 0.020 `L`** instead of 0.010. (3) **A Fill on skin is also skin-only.** (4) The search radius is `R_h` or the face's width, whichever is less (moles are big against pores, so a source at a face's scale is plausible; *starting*). If the restricted source set is empty, the removal is "Can't be made: Nothing to copy from on this face. Mark a smaller area." (§6.2).

**What it does not do.** It is not Face Refinement: it does not smooth, even or whiten, and the retouch's gain map of `docs/27` §6 is a different method (a multiplicative correction found by a proposer; it keeps what is under a blemish). Replacing pixels removes a mole; a gain cannot. Face Refinement's "Natural marks" kind of protection (the Protect brush) does not apply here: the person marks exactly what goes.

### 3.6 Fill, and the bench that decides it

**The job.** A larger hole has no single rigid source. Fill builds a field `o` where **each hole pixel has its own source**, chosen so that the result continues the surroundings: texture that matches, and structure that runs through where the photo shows it on both sides. Everything copied is a real pixel of the photo (§3.1).

**The three options.** OR-02 benches them on the same data (§9.1) and **the owner chooses after seeing the sheets** (§11 question 5), as the Relight surface was chosen (`docs/36` §3.3):

| | **A. Classical multi-scale completion** | **B. MI-GAN as the coarse guide** | **C. Big-LaMa as the coarse guide** |
|---|---|---|---|
| What it is | A coarse-to-fine patch completion (the family of Wexler, Shechtman and Irani 2007 and Image Melding, 2012), writing the offset field directly (§3.6.1) | A small learned inpainter fills the hole at about 512 px; **its picture only guides the search** that writes the same field | The same, with the larger model |
| Size and operators | none | 5.98 M parameters, 15.69 GFLOPs at 512 (the paper's count; probably multiply-adds); 1×1, depthwise and bilinear layers, LeakyReLU, per-layer noise: **all inside our runtime's operators** (`docs/07`), nothing structurally new | 51 M parameters (18 residual blocks), **needs a real FFT** (rFFT2 and back, at 64×64 and 32×32 for a 512 crop); our radix-2 f64 FFT (`ym-color/src/illum/fft.rs`) covers the powers of two; the notes estimate 6 to 8 s at 512² on four cores (an estimate from FLOPs, **not measured**) |
| Code and weights | ours | MIT code and MIT weights (`LICENSE-WEIGHTS` is the MIT text, copyright Picsart AI Research) | Apache-2.0 code; the Hugging Face card says `apache-2.0` for `big-lama` |
| Training data | none | Places2 (a subset of about 1.8 M images) for the 512 model; **distilled from Co-Mod-GAN**, whose repository carries NVIDIA non-commercial code and whose weights have no stated licence (§3.6.2) | a subset of 4.5 M images of Places-Challenge |
| Reputation | weak on structure and on holes with no similar content; good on texture | FID-better and LPIPS-worse than LaMa in the authors' tables; plausible content on large masks | the strongest on large masks; degrades above its training size (the notes, Geomagical) |
| Needs the owner's licence decision | no | yes (§3.6.2) | yes (§3.6.2) |

**What a guide does.** The model sees a crop of the picture round the hole at **about 512 px** (the crop's bounding box with margin, squared, resized: how MI-GAN's own pipeline and IOPaint crop; never the whole photo; 24 to 61 MP is not an input) and returns a filled picture `C`. The search at the coarse levels (§3.6.1) matches the hole's **low band** against the low band of `C` instead of against the previous level's vote, and at the fine levels the search matches against the upsampled `C` plus the photo's real surroundings, **but the stored field points at real photo pixels**, so the finished fill has the photo's own texture, not the model's smooth output (the idea of Contextual Residual Aggregation, with a deterministic substitute for its attention: a patch search, the notes §3). The model's own domain is 8-bit sRGB, so the matching is done on the Input's 8-bit Neutral picture of the same window, and no inverse of the look is needed. **A model never writes a pixel.**

**What the bench measures and shows** (OR-02, local, ships nothing): per hole class (§9.1: small, medium, large, thin, and a **structure class**: holes across a straight edge and across a fence line), for A, B+A, C+A and the plain heal as a baseline: the metrics of §9.1; the **contact sheets** on real public photos; the **blind A/B** the owner does (§9.4); the seams and the "structure" failures on purpose (a fence, a building edge, a horizon behind the object); and, for B and C, **the time of the authors' code and our estimate of our runtime** (our own port is built only if chosen, OR-11). **The recommendation will say plainly where A is enough**, since a model that is not clearly better is not worth its licence question and its weights.

#### 3.6.1 Option A in outline

`REMOVAL_RULES_VERSION` records the constants. Levels by factor 2 over the **window** (§3.2); at each level a few **EM iterations**: **E** step, for each hole pixel's patch (5×5 at coarse levels, 7×7 at the middle ones, 3×3 at the finest) find the best source patch among the allowed source pixels (outside every forbidden set, inside the skin mask on skin), scoring on the patch's known and already-filled pixels; **M** step, each hole pixel takes the weighted mean of the colours its overlapping patches vote for, giving a picture `V` that guides the next level. **The search is deterministic and has no random part**: at the coarsest level, every offset inside the window is scored (by masked sums of squared differences over the patch computed with the radix-2 FFT, `Σ M·P² − 2 Σ M·P·Q + Σ M·Q²`); at each finer level, the offset upsampled from the coarser level for the pixel is scored together with a **fixed** square of ±3 offsets round it (49 candidates) and the best is kept. There is **no scan-order copying of a neighbour's offset within a level and no random sampling** (§3.7). At the finest level the stored field is the offset of the best patch for each pixel, **chosen by the low band** (the low-pass of the photo's patch against `V`), so the full-resolution texture is the photo's own. The bench measures the cost; our arithmetic for a 2 % hole in a 24 MP photo (480 k pixels, 49 candidates, 49-pixel patches, 3 channels) is about 3.5 G multiply-adds per EM iteration at the finest level, which the notes' throughput (about 11 GMAC/s a thread) puts at roughly a tenth of a second to a second on four threads: **an estimate, not measured.**

#### 3.6.2 The licence statement, neutral (as `docs/36` §3.3)

**MI-GAN.** The repository's code is MIT ("Copyright (c) 2024 Picsart AI Research (PAIR)"); `LICENSE-WEIGHTS` in the repository is the MIT text with the same copyright line, and the Hugging Face mirror's card says `mit`. **The training data** of the 512 model is "a subset of about 1.8 million images" of Places2; the 256 model's faces are FFHQ (CC BY-NC-SA; not used by us). **The student is distilled from Co-Mod-GAN**; Co-Mod-GAN's repository has a BSD-style `LICENSE.txt` with a block for StyleGAN2 under the "Nvidia Source Code License-NC", and its weights are Google Drive pickles with no licence stated. Whether a distilled student's weights are derivative of the teacher's is a question we cannot settle (the notes, §2.3). **Big-LaMa.** Code Apache-2.0; the card says `apache-2.0`; trained on "a subset of 4.5M images from Places-Challenge"; no teacher. **The Places terms.** The Places365 README says its pretrained models "can be used under the Creative Common License (Attribution CC BY)" and that "The copyright of all the images belongs to the image owners"; **we could not open `places2.csail.mit.edu`, so the dataset's own terms are not verified**; a search result calls them academic research and education (not read at the source); a third-party ONNX card calls the data CC BY 4.0, which we could not find in a primary source. `docs/14` rule 5 allows "weights only from CC0, CC BY, CC BY-SA, Apache or our own data": these weights are **permissive by their cards over data whose image terms we could not confirm**, in the same position as MoGe-2 over its academic-use datasets and Depth Anything V2-Small over its pseudo-labelled data (`docs/14`, `docs/16`). **If B or C is chosen, the owner decides on those grounds** (§11 questions 5 and 6), the decision goes into `docs/14`, `docs/07`, `docs/16`, the model card and `NOTICE` (OR-10) exactly as MoGe-2's did; if the owner declines, A (and the plain heal) is the fill. Not eligible at all (the notes §2.1): **MAT** (CC BY-NC 4.0), **DeepFill v2** (CC BY-NC), **FcF** (NVIDIA-NC components, unlicensed weights), **Co-Mod-GAN** itself, **ZITS** (unlicensed weights, 667 GFLOPs), **FLUX Fill** (non-commercial), and every diffusion inpainter.

**Bench result (OR-02, 2026-12-12).** The bench ran on 112 licence-clean composites at about 1 MP (`tools/eval/removal/`); its per-class numbers, contact sheets, limits and a reading are in `docs/STATUS.md`. In short: A as written is the weakest fill (weaker than the plain Heal on medium and large holes, and it speckles on smooth areas); a model is clearly better on medium, large and structure holes, Big-LaMa more often than MI-GAN; and the model's own pixels beat the guided copy in nearly every pair, which is the cost of "a model never writes a pixel". **Recommended to the owner** (§11 questions 5, 6 and 15): Big-LaMa, writing the coarse content of a Fill with the photo's fine texture and grain on top, checked on raws at full resolution before OR-12; if the weights are declined, Fill is left out of this version rather than built as A. The choice stays with the owner.

### 3.7 Patents, and what the design avoids

The notes report (not verified at the source, claims not read): **US 8,285,055 B1**, Adobe, "Determining correspondence between image regions" (Barnes, Goldman, Shechtman; granted 2012-10-09; "Active" with an estimated expiry of 2031-04-09 on Google Patents, which says its date is an assumption); its summary describes iterative evaluations with a propagation phase and a random-search phase, that is, PatchMatch. And **US 7,605,821**, an Adobe patent titled "Poisson image-editing technique that matches texture contrast" (the healing-brush line; only the title was seen). **We have read neither patent's claims and draw no legal conclusion.** The design therefore: (1) **does not use PatchMatch's randomised search and its scan-order propagation of neighbours' offsets**; the searches of §3.4 and §3.6.1 are exhaustive over a fixed set at the coarsest level and a fixed square window round the coarser level's answer at finer ones, with no random numbers and no neighbour copying inside a level; (2) **does not solve a Poisson equation or the biharmonic "covariant" form**: the tone correction is a mean-value-coordinates interpolation of the rim's mismatch (§4.2; Farbman et al. 2009 is a different construction: it interpolates a boundary mismatch with weights and solves nothing), applied to a source that is **copied unchanged**, not blended gradient by gradient. **Only those two patents were looked at.** Patents on exemplar completion in general, on mean-value-coordinates cloning (Farbman et al. 2009), on fast marching and on dust removal were **not searched**; the freedom-to-operate check covers the whole design, not only the two numbers. Both are **risks in `docs/16`** with a **freedom-to-operate check before 1.0 beside M4-H4**; if the check finds a problem, the fallback is the plain heal plus the diffusion path, and the fill of option A narrowed to a window without any patent-sensitive step. We reference no PatchMatch code (Adobe's page says it is "Licensed by Adobe for noncommercial research use only") and no code of darktable, GIMP or Resynthesizer (all GPL; read only to learn what the tools do, `docs/14`).

### 3.8 Overlaps, order, and two nodes

- **The result does not depend on the order of the list.** Within a node, **no source lies inside any hole of the same node** (every removal's `H_d` is forbidden to every other removal's search, dilated by the rim band and the patch radius), and each removal's field is made from the **original** picture, so removal 2 does not read removal 1's fill. Two removals whose holes overlap are two selections of one area: the holes are **united for the pixels they share** (the pixel takes the field of the lower id; a test pins it) and the blend key is the union.
- **Two Removal nodes in a row.** The second removes from the picture the first made. Its sources must not be inside the **first node's holes** (the original there is gone; the gather sees the first fill), so **the holes of earlier Removal nodes on the chain are in its forbidden set and its key**, found from the plan. A node between them that moves pixels (Blur, Film) makes the second analysis a little wrong, since the analysis picture is the Input's: **put Object Removal first** (it is placed right after Main by default).
- **A hole that crosses the picture's edge** is cut to the photo; the sources are inside the photo; a hole touching a corner fills from the available side.

## 4. Applying a removal

The CPU reference is `ym_color::removal` (OR-07) in `f64`; the kernel is the same expressions in `f32` (§4.5). The node's picture is made **per removal region** (§7) from the node's input picture `v` (LogC4 / AWG4 code values, the picture the node receives) and the stored analysis.

### 4.1 The law

For a render pixel `p`, with `q(p)` its place in the photo frame (through the render's geometry) and `a(p)` the nearest analysis pixel to `q(p)`:

```
v(p)    the node's input, LogC4 codes, per channel                   docs/23 §1.2
o       the stored offset at a(p)  (analysis pixels)
s(p)    the source's place in the photo frame: q(p) + o / (analysis size)
x_s(p)  that place in the render's pixel grid, through the forward geometry
g(p)    bilinear gather of v at x_s(p)                                 (exact pixel copy at scale 1 with no geometry change)
Δ(p)    the tone correction (§4.2)                                     smooth over the piece, per channel
n(p)    the grain term (§4.3)                                          zero unless the source is smoother than the target
f(p)    = g(p) + Δ(p) + n(p)                                           the filled value
w(p)    the hole weight: 1 on H, a ramp of width e outside it to 0 at the edge of H_d (§2.4), area-resampled to the render's scale
k(p)    the key input, 1 if none
m(p)    = w(p) · k(p)                                                  the node's key
out(p)  = v(p) + m(p) · ( f(p) − v(p) )                                the blend, as every node's
```

- **Outside `H_d` the weight is exactly 0 and the output is the input's bits** (the kernel branches on `m = 0` and returns `v` untouched). **Inside `H` the weight is exactly 1** (the ramp lies outside it), so the person's mark is entirely replaced; a test pins both.
- **`m` is the node's key output** (§5). It does not depend on the node's bypass.
- At scale 1, with no crop, turn or lens change, `x_s(p) = x + o` is exactly an integer shift and `g` is a copy, bit for bit; with geometry the gather is bilinear in the render's picture, and **a source that falls outside the render's picture** (sources may lie outside the crop, §3.4) is read from the widened area of §7.

### 4.2 The tone correction

Copying a patch from a place of a slightly different brightness or colour leaves a step at the hole's edge. `Δ` removes the step with a **smooth membrane that equals the rim's mismatch at the rim**, recomputed on every render from the picture the node actually receives:

1. **Rim mismatch.** At each rim sample `r_k` (`k = 1 … K`, §3.1), with `B_k` the rim-band pixels within `b_r` of it (not in any hole or invalid place) and `o_k` the offset at the nearest hole pixel, **per channel**:
   `Δ_k = clamp( mean over x ∈ B_k of ( v(x) − v(x + o_k) ), ±c_max )`, `c_max = 2 · 0.0648 = 0.1296` codes (two stops; `docs/02`: one stop is `b/14 = 0.0648` codes), in a fixed summation order in `f64` on the CPU.
2. **The membrane.** For a grid node `u` inside the piece, with `α_k` the angle at `u` between rim samples `r_k` and `r_{k+1}`, the **mean-value coordinates** are `λ_k(u) = ω_k / Σ_j ω_j`, `ω_k = ( tan(α_{k−1}/2) + tan(α_k/2) ) / ‖r_k − u‖` (Floater 2003); a node outside the piece takes the weights of its nearest rim sample. The weights are **precomputed once per analysis** (§3.1); per render `N(u) = Σ_k λ_k(u) Δ_k` is a small matrix product, and `Δ(p)` is the **bilinear interpolation of the grid** at `p`. Where the piece is thin the grid is a few cells across and `Δ` is nearly constant across it, which is right for a hair.
3. **Why the codes.** Added to a LogC4 code, `Δ` is a **gain in linear light** wherever LogC4 is close to a pure logarithm (above about 0.05 in linear light) and an **offset in deep shadows**, where the encoding is nearly linear below about 3e-4 (`docs/36` §4.1, measured in RL-06; `docs/02` C8 for the formula). Dust is a multiplicative attenuation of the signal (the notes §4.4), so the gain is the right model for the marks the node is built for, and shading across a larger fill is a gain too. OR-07 checks the claim on a ramp: the code-domain correction against a linear-light gain.
4. **Tile independence.** The rim samples `Δ_k` and the grain statistics of §4.3 are **made once for the render of a removal over the whole of its bands**, in a **per-render reduction pass** (§7), not per tile, so a tile with its widened area equals the whole frame bit for bit.

### 4.3 Grain

A source that sits where the picture is brighter or darker than the hole needs `Δ`, and a log code's noise is smaller where the light is brighter (shot noise), so a shifted copy can be quieter than its surroundings. With `s_t,c` the standard deviation of the high-pass `v − box₅(v)` over the **rim band** and `s_s,c` the same over the **source footprint** (the pixels the field reads), per channel, in the render's own resolution:

`σ_c = min( √max(0, s_t,c² − s_s,c²), 1.5 · s_t,c )`, and `n_c(p) = σ_c · z(p)`.

`z` is a unit-variance noise **from integers only**: a 32-bit integer hash of (the removal's seed, the render pixel's place `(X, Y)` in the photo frame at the render's scale, the channel), each 32-bit result giving two 16-bit uniforms, four uniforms summed, centred and scaled by `√3` (the Irwin-Hall sum, `z = (u₁ + u₂ + u₃ + u₄ − 2)√3`). The same integer steps and exact additions run on the CPU and in WGSL, so **the noise is bit-identical** on both and the same for any tile. The seed is `hash(removal id, variant)`. Noise is **only added, never subtracted**, so a heal from a noisier source is left alone. *All constants are starting values.*

### 4.4 Skipping and the identity

A node with no live removal runs no code and changes no bit. A removal with an empty hole, a disabled one, a bypassed node and a removal whose field is not ready are skipped (the last renders as the identity, §2.7). `m = 0` returns `v`.

### 4.5 `f64` on the CPU, `f32` on the device, and the parity bound

The CPU reference is `f64` throughout. The device kernel runs the gather, the grid interpolation, the noise and the blend in `f32`; **the positions `x_s` of the gather are made on the CPU in `f64` per render and per region** and uploaded as an `f32` pair plane over the region (so a gather position never depends on the device's rounding), keyed by (the analysis key, the render's geometry and scale) and kept across renders, as the raster planes are. **Gates (starting, `docs/17` K8's practice):** the node's picture within **2e-4 in LogC4** of the CPU reference (the corrector's gate) and one 10-bit code after the display transform; the noise **bit-identical**; the gather exact at scale 1; identity cases exact. The reduction pass (§7) has its own CPU reference and parity test with a stated bound; OR-13 measures and reports it.

## 5. Where it sits

**A spatial node that makes its own picture and blends by its key**, the third of its kind after Film and Blur: a numbered node (`docs/23`), `kind` `removal`. Unlike a corrector it has **no trims, no grade, no curve and no Mask tab**: its selections are its removals.

| Property | Value |
|---|---|
| Ports | in `picture`, `key`; out `picture`, `key` (as every numbered node's, `docs/23` §3.4) |
| Number, thumbnail | numbered in the plan's order; a card with a thumbnail and a number chip; the thumbnail is the picture after the node |
| Key input | **limits where the fix shows**: `m = w · k` (§4.1), so a linked Depth or People key can keep a removal off part of the photo. There is no Mask tab to add rows (§11 question 2) |
| **Key output** | **`m = w · k`: the union of the holes with their edge ramps** (times the key input's value when one is linked). So a later node can grade, sharpen or add grain **to the filled areas only**. Question 2 |
| Bypass | a bypassed node passes its picture through; its key output still carries `m` |
| Add node | **Object Removal**, after Relight and before the separator: "Remove dust, marks and objects." **Adds the node right after Main**, whatever is selected: removal belongs first, because later nodes change the picture it removes from and the analysis reads the Input's (§3.8, §12 item 22; `docs/23`: "Nothing can go before Main."), selects it and opens its tool. Off at 64 nodes with "A photo can have up to 64 nodes." |
| Auto | none |
| More menu | a node's: Rename · Move earlier · Move later · Link picture to ▸ · Link key to ▸ · Remove link ▸ · Delete node |
| Card | a card (112 × 84 px at 100 %); the glyph is a dashed ring with a stroke that runs past it, 13 px in the footer (drawn in OR-03, `design/object-removal/states.jpg`; the node has no Mask tab, so it has no mask glyph; whether it reads too close to the Bypass glyph is question 2 of `design/object-removal/mockup-notes.md`) |
| Simple view | **not shown there**; the notice counts it with the others ("This photo has 2 nodes.", `docs/23` §6) |
| Name | the field `name`, default `"Object Removal"` (14 letters), 1 to 32 characters |
| Sentence name | "an Object Removal node": "Node 2 is an Object Removal node, not a corrector." (`NodeKind::with_article`, `sentence`) |
| Order in the graph | **first, right after Main** (§3.8). A node after it sees the cleaned picture; a Film node's grain after it covers the fill |

**One node or two** (the owner's question): one. Removing debris and removing a mole are the same gesture; what differs is the method, which the node decides from the hole (§2.3) and the person can override. Two nodes would double the menu entries, the panels and the formats for nothing a Method control does not give.

## 6. Settings

### 6.1 The format

A new value of `kind` (`docs/23` §3.2): `removal`. The node holds the common fields and a list of removals, **and no others**; another field is an unknown field and is refused.

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `name`, `bypass`, `pos`, `note` | as a node's | `"Object Removal"`, false, –, empty | |
| `removals` | a list of the objects below, at most 200 | `[]` | always written |

A removal:

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `id` | an integer, unique in the node | the next free | numbers the row; the seed uses it (§4.3) |
| `select` | `{ "kind": "brush" \| "object" \| "spot", … }` | – | the selection; any other kind is refused ("A removal is selected with a brush, an object or a spot.") |
| `method` | `"auto"`, `"heal"`, `"fill"` | `"auto"` | |
| `source` | `{ "mode": "auto" }` or `{ "mode": "offset", "offset": [dx, dy] }` | `{ "mode": "auto" }` | the offset in fractions of the long edge, each −0.30 to 0.30, in the photo frame; used by Heal; Fill ignores it |
| `variant` | 0 to 99 | 0 | Heal: which of the best 8 candidates (Refresh adds one, wrapping at 8); Fill: part of the seed |
| `edge` | 0 to 100 | 30 | §2.4 |
| `enabled` | bool | true | |

`select` by kind (sizes are fractions of the photo frame's long edge, points are in the photo frame, `docs/23` §3.6):

| `kind` | Fields (range, default) |
|---|---|
| `brush` | `strokes` `[{ size 0.001…0.25 (0.008), hardness 0…1 (0.5), erase (false), points [[x, y]] }]` (at most 100,000 points in all; `[]`), `grow` −1…1 (0), `refine` 0…1 (0) |
| `object` | `points` `[[x, y, positive]]` (at most 256; `[]`), `box` `[x0, y0, x1, y1]` or `null` (`null`), `grow` −1…1 (**0.2**), `refine` 0…1 (**0.5**) |
| `spot` | `center` `[x, y]` ([0.5, 0.5]), `radius` 0.0005…0.1 (0.004), `grow` −1…1 (0) |

**The Object's Grow default is 0.2 for this node only** (a field left out of a stored removal reads 0.2; the mask row's own default is 0). Every removal is written whole (the defaults are written), so a file written by hand reads like the panel. *The names are settled by OR-04 (`crates/ym-core/src/settings/removal.rs`); the unit suffixes follow `AGENTS.md`.*

```json
{ "id": 2, "kind": "removal", "name": "Object Removal", "bypass": false, "pos": [1, 0],
  "removals": [
    { "id": 1, "select": { "kind": "spot", "center": [0.31, 0.12], "radius": 0.004, "grow": 0 },
      "method": "auto", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true },
    { "id": 2, "select": { "kind": "brush", "grow": 0, "refine": 0,
        "strokes": [ { "size": 0.012, "hardness": 0.6, "erase": false,
                       "points": [[0.10, 0.84], [0.48, 0.80], [0.91, 0.77]] } ] },
      "method": "heal", "source": { "mode": "offset", "offset": [0.0, -0.02] },
      "variant": 0, "edge": 30, "enabled": true } ] }
```

A graph that has the node is `docs/23` §3.1's with one more item and two more links.

### 6.2 Validation, limits and what is refused

- A value out of range is **clamped and reported** by its path (`2.removals[0].select.radius`, `2.removals[1].source.offset[1]`), as `docs/23` §3.5; a value that is not finite is `SettingsError::NotFinite` and nothing is applied; a field of another type or a `method` that is not a string is `SettingsError::Parse`. **Another field is refused** ("An Object Removal node has no field called “strength”."; "A removal has no method called “clone”."). Removal ids must be unique ("Two removals have the id 3.").
- **At most 200 removals in a node** ("A node can have up to 200 removals."), and at most 64 numbered nodes counting this one. **Hole limits**, checked by the analysis: **one removal's hole is at most 8 % of the photo's area**, and **all the holes of a node together at most 25 %** (*starting*; §11 question 10). Over it: "This area is too big to remove. Mark a smaller part, or remove it in pieces." (the state `too_big`).
- **States and what they do.** A removal is **Finding**, **Ready**, or **Can't be made**, with a sentence: "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby." (the set of allowed sources is empty), "Nothing to copy from on this face. Mark a smaller area." (skin), "This area is too big to remove. …", "Nothing found there. …" (an Object click with no mask), "The removal model is missing. Reinstall the app." (when a model ships and its weights are absent; Heal is unaffected). **In the viewer a removal that can't be made is the identity**, its row says why, and the head says "Can't be made". **An export is refused** with the sentence of the first such removal (`ym` stops the photo with its own `error.kind`, as Relight's missing model does, `docs/36` §3.7, `docs/23` §3.10a): "Removal 3 can't be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again." Silently skipping would hand the person a photo they believe is clean. **A removal that is still Finding does not stop an export**: the export makes its own analysis (§3.3).
- The rules of `docs/23` §3.5 hold: ports exist on their kind, an input has one link, no cycles, ids unique, the kind known. A graph with a Removal node is refused by an older build with the unknown-kind sentence (§8).

### 6.3 Patches, Reset, Copy and Paste, undo

- **Patches** (`docs/23` §3.7): the node is added by giving its `kind` and removed with `remove`; `SettingsField` gains `removals` (a list patch: add a removal, change one by `id`, remove one, reorder), with **one undo step for a brush stroke or a spot drag** (a patch per move that folds). A change re-runs that removal's analysis after 150 ms (§3.3); a name, note or `pos` re-runs nothing; **Edge, the eye and the node's bypass re-run no analysis**, only the apply.
- **Reset** (the head's) removes every removal and keeps the name, bypass and links; **Reset source** on a removal returns it to `{ "mode": "auto" }` with `variant` 0.
- **Copy settings and Paste carry the node whole**, removals included: brush strokes, spots and manual offsets (`docs/23` §3.8; **sensor dust sits at the same place in every frame of a shoot**, so a Copy of the spots is what the person wants). **Object clicks are not copied**: the pasted Object removal arrives **empty** and its row reads "Click the object on this photo." **The analysis is of each photo**: a pasted removal's Auto source is found again on the new photo, and a manual offset is copied as it is. The person should check each photo after a paste (Lightroom's own advice for synced spots; the notes §1).
- **Undo** diffs per node.
- **Resolved settings, XMP and DNG.** The node has no Auto, so it is in `ResolvedSettings.settings` as it is; `ym:Settings` holds it and **the DNG bakes it into the pixels** like every node (`docs/09`).
- **The JSON Schema** gains `removal_node` with its `removal`, `removal_select`, `removal_source` definitions; **its descriptions are product text** (the unit and meaning of every field in plain words).
- **Geometry.** Positions are **in the photo frame**, as masks are (`docs/23` §3.6): after the camera's own lens corrections, before the lens character, the crop, the straightening and the quarter turn. **A removal follows the picture when it is cropped or turned and when the lens-character sliders move**; if the camera's own lens correction is switched, the photo frame itself changes, as it does for every mask. Sources may come from outside the visible crop (§3.4).

### 6.4 Presets and albums

- **Presets** (`docs/30` §2). A preset's `nodes` group holds the node whole **except that its removals are left out** (`emptied_for_preset` for this node drops the list). A preset is a look applied to other photos; a removal is a place on one photo, and a spot carried to another photo would erase whatever is there, which is worse than a brush stroke that selects nothing. (Brush strokes and Object clicks are emptied as for the mask rows; a **Spot** has no empty form, so it is dropped.) How applying a preset treats a Removal node the preset lacks is `SettingsPatch::pasted_onto`'s rule (the preset's nodes replace the photo's other nodes, `docs/30` §9): OR-15 reads it and records what happens to a photo's own removals when a preset with `nodes` is applied, and the table text of `docs/30` §2 gains "Object Removal nodes".
- **Albums** (`docs/31`). An album holds the photo's whole settings graph as stored, so the node and its removals travel in `settings` with no change to the file (version 1 stays). **No field map is saved**: it is made again when the album is opened and the photo shown. An older build refuses an album with the node with "This album was made by a newer version of Yellowmoon. Update to open it."
- **Older documents** have no such node and read as they did.

### 6.5 `ym`

- **No new flag.** A graph with the node goes through `--settings`; the example of §6.1 is `docs/10`'s example file and the docs test reads and validates it (`crates/ym-cli/tests/docs.rs`).
- **The help.** The closing paragraph of `ym render --help` names the kind ("… Blur nodes, Relight nodes, Object Removal nodes, mixers …"; `docs/10` quotes it word for word and the snapshot changes with it).
- **`ym` waits for the analyses** it needs (the face weights for a skin removal, the SAM weights for an Object selection that has `points` and no stored hole; none for a Brush or a Spot with Heal). A file that breaks a rule is a usage error (exit 2) with the rule's sentence after "The settings file can't be used:". A removal that can't be made stops the photo with its `error.kind` and sentence (§6.2). `ym render --json` and `ym info --json` print the node as the document holds it.
- **Version.** `ym --version`, `ym doctor` and `ym info` print the new pipeline version (§8); `ym doctor` lists the removal model's folder if one ships.

## 7. Rendering

- **The plan** (`docs/23` §5.2, §5.4). The node is a **picture-making step with a picture input, a key input and a key output**, on the route of Film, Blur and the Face Refinement regions: the render makes the node's picture before the colour pass and the pass blends it by the node's key, `out = in + m (picture − in)`, with `m` the plan loop's `node_mask`. `StepKind` gains `Removal` (`ym_color::schedule`, `pipeline::schedule::step_kind`; their exhaustive matches fail to compile without it). **The footprint is not a scalar reach.** A source can lie far from its hole (a Fill's search radius is up to 0.30 `L`), and growing every tile by it would read the photo's extent for tiles that touch no hole. So the step follows **the precedent of the Face Refinement regions** (`docs/27` §10, S-13 (e) and S-11b2 item 1): **a removal's region is the box of `H_d` and its rim band; the node's picture over it is made whole, once per render, by the first view or tile that meets it, kept in the render's node, and copied by the tiles after it**, and **the area asked of the node's input is widened to hold each met region's read area** (its box, the boxes of its sources, and the rim bands, cut to the photo) as `FilmRender::widen` does, repeated to a fixed point when a Removal node follows another. A tile that meets no region reads nothing extra and runs no node code. *Recommended; OR-06 and OR-13 confirm the route against `Schedule::infer`'s footprints and record it.*
- **The passes of a region.** (1) The **per-render reduction pass** over the rim bands and the source footprint: the `Δ_k` and the grain statistics of §4.2 and §4.3 (a fixed-order reduction, CPU reference `f64`, with a device kernel and a parity test), into a small table in the node's record. (2) The **gather plane**: the sources' places `x_s` for every pixel of `H_d` in the render's grid, from the geometry in `f64` (§4.5), kept across renders. (3) The **fill kernel**: per region pixel, the gather, the grid interpolation of `Δ`, the noise, giving the node's picture over the region. (4) The colour pass's blend with `m`. **No new binding is added to the colour kernel**; the node's picture rides in the pass buffers' planes as Film's does (`docs/23` §5.4, binding 8); if the colour kernel has no spare binding, OR-13 records the route used, as RL-07 did for `κ`.
- **The CPU reference** is `ColorChain::run_nodes` calling `ym_color::removal` (§4) and then the node's blend and key.
- **Tiles.** A tile with its widened area equals the whole frame bit for bit, at tiles of 97, 160 and 256 px (§9): the region is made whole, the reduction pass reads whole bands, and the noise is a function of the pixel's place.
- **Show mask and Show spots** are `mask_view` styles of the node (§2.5, §2.6). The Show mask stop does not run the fill.
- **Thumbnails, histogram, scatter, pixel readout.** The thumbnail is the picture after the node; no histogram tab.
- **Dead nodes** are dimmed and not run when the Output does not need them. **The Before view** runs no node and makes no region.
- **The scheduler** reads the region footprint and widens, as above. **A region never sends the frame to the CPU because it is large.** A region whose read area or scratch is over the device's buffer or binding limit is **split** (into bands of the region, or several buffers), so the node renders on the device at every hole size the limits of §6.2 allow. This differs on purpose from the Face Refinement region's refusal (`BufferTooLarge`, `docs/27` §10, S-13 (h)): the owner reported on 2026-12-12 that exports with Face Refinement and Film fall back to the CPU, and that report is being fixed on its own branch (`docs/STATUS.md`); OR-13 follows whatever generic split that fix lands. OR-13 tests a region over the limit on lavapipe with the limit lowered, and checks that it renders on the device within the parity bound.

## 8. `PIPELINE_VERSION`

**A new node kind takes the next minor step** (the rule of `docs/13` and `docs/23`, and of Relight's 0.19.0): an older build refuses a graph with a kind it does not know. **The step is set when the node is built, and the release number is asked of the owner then**: OR-21 asks, and takes the next free minor number above whatever `crates/ym-core/src/version.rs` holds on `main` when it merges (**0.19.0 today, so 0.20.0**). It is written to `ym:PipelineVersion`, `ym --version`, `ym doctor`, `ym info` and an album's `written_by`.

- **No existing graph changes by a bit** (§4.4: a node that is not there runs nothing), so no golden entry moves and `golden check` stays as it was on the current entries (78 of 78 at the last count; the number is counted when OR-21 runs). Only the written version string changes for an existing file. The new golden entries (§9) are new.
- **A change of the analysis rules** (the constants of §3, a model, the search, the Auto rule) changes pixels of photos that have a Removal node and no others: a **patch step**, and `REMOVAL_RULES_VERSION` moves with it. The analysis key holds it, so old fields are made again.

## 9. Tests and evaluation

Every gate must pass in CI (or the named job) before its task is done. **A failed gate is reported, never loosened** (`AGENTS.md`). **Numbers marked *starting* are first bounds that the named task measures and writes into `docs/STATUS.md`, and thresholds of quality are proposed here and agreed by the owner before they gate** (`AGENTS.md`: gate thresholds change only when the owner agrees). Tests that need a field use **an analytic double** (`RemovalAnalyser::fake`, `YELLOWMOON_TEST_REMOVAL`: a field given by hand, a constant offset and a ramp), so the golden pictures pin **our maths**, not the search.

| Area | Test | Gate | Task |
|---|---|---|---|
| Format and rules | the fields, defaults and clamping (`radius`, `offset`, `edge`, `variant`, the Object `grow` default 0.2 and its being read when left out), a value that is not finite, an unknown field and its text, an unknown `method` or `select.kind`, the 200 limit, the 64-node limit counting the node, the schema, the written order | every refusal is atomic and has its plain text | OR-04 |
| Patches | add and remove a node and a removal; the list patches and their reports; a stroke as one undo step; Reset; Copy and Paste of a graph with the node (Object clicks empty, strokes and spots kept); undo | tested | OR-04 |
| Holes (CPU) | a brush of known strokes gives the analytic hole at the analysis resolution (not the 2048 px working raster), a spot is a disc, an Object mask is grown and refined, islands are filled solid, the threshold is 0.5, the piece list, `t` and the Auto rule on shapes of known thickness (dust, a hair, a wire, a marking, a mole, a sign) at 1, 2 and 4 scales (**the same method at every scale**) | exact on the analytic shapes | OR-05 |
| Key and law | **no removal, a bypassed node, `m = 0`: the input's bits**; **every pixel outside `H_d` is the input's bits** and **every pixel of `H` has `w = 1`** (a bit-identical outside check, as the notes ask); a constant offset at scale 1 is an exact copy; `m` is `w · k`; the key output is `m`; a ramp of `w` is continuous; no NaN on black, huge, negative and subnormal codes | as stated | OR-07 |
| Tone correction | a constant rim mismatch is removed exactly; a ramp across a piece is reproduced to the grid's interpolation error; `Δ_k` is capped at `c_max`; **the membrane equals `Δ_k` at the rim**; mean-value weights sum to 1 and are positive inside a convex piece; **the code-domain correction against a linear-light gain on a ramp** is reported; no NaN for a rim sample outside the photo | *starting* 1e-9 on the analytic cases | OR-07 |
| Grain | the noise from the integer hash is the same on the CPU and in WGSL bit for bit; mean 0 and variance 1 over 1e6 draws (*starting* ±0.01); the same for any tile; never subtracted | bit-identical | OR-07, OR-13 |
| Heal | a patch of known texture is recovered: the best offset of a synthetic repeated texture is the period; the search is the same bits on 1, 3 and 4 threads; the order of candidates is a function of the scores; **the best 8 and Refresh**; a manual offset runs no search; **no source inside any hole**; the source stays outside forbidden sets and inside the photo | exact on the analytic cases | OR-08 |
| Skin | a synthetic face with a mole: the hole is "on skin"; **every source is inside the skin mask eroded by 3 px** (and none on lips, brows, eyes, hair or another face); a hole not on skin is unrestricted; a small face (under the floor) gets the plain rule; **no Face Refinement node is needed**; with one, the faces are found **once** (counted) | as stated | OR-09 |
| Fill (bench's choice) | on synthetic holes of known answer: a hole in a constant field gives it; a hole across a periodic texture continues the period; a hole across a straight edge continues it within a stated bound (*starting* 2 px); **the search is the same bits on 1, 3 and 4 threads**; no random numbers (the source has no use of a random generator and a test greps for it); the field points only at allowed pixels | as stated | OR-12 |
| Analysis once | a drag of any node's slider before or after this node, of Edge, of the eye, of the bypass, of the crop, turn or lens sliders makes **no** new analysis (counted); the Input's exposure makes none; Kelvin does, and the old field is used meanwhile; a viewer never waits; an export makes its own; **an edit of one removal re-analyses only that one** (and the removals whose windows it overlaps) | counted | OR-06 |
| Overlaps and order | **the result does not depend on the list order** (every permutation of three overlapping removals, bit for bit); two Removal nodes in a row: the second never samples the first's holes; a hole at the photo's edge and corner | bit for bit | OR-06, OR-08 |
| Existing graphs | every golden entry and settings fixture, the CLI's and the app's parity tests, the device suites | **byte-identical**; `golden check` unchanged on the current entries; only the written version moves, in OR-21 | OR-07, OR-21 |
| Plan and random graphs | the node in the plan with correctors, Film, Colour Uniform, Blur and Relight nodes, live and dead; numbering; `crates/ym-core/tests/any_graph.rs` draws `removal` from `NodeKind::ALL` with spots and brush strokes and asserts the kind appeared | CPU: tiles of 97, 160 and 256 px on 1, 3 and 4 threads bit for bit; device: not refused, within the CPU bounds, exports byte for byte across tile sizes | OR-07, OR-13 |
| **Tile seams** | a tile with its widened area equals the whole frame bit for bit, at tiles of 97, 160 and 256 px, with a region across a tile edge, a source in another tile, two removals in one tile, and a Removal node after another | bit for bit | OR-07, OR-13 |
| Device parity | lavapipe: a hole at the edge and corner of the picture, a bright source among dark pixels, a source outside the crop, a rotated and cropped view (the gather plane), a lens-character bend, a node after a node, the grain; the Mac GPU CI (Metal, fast-math) the same | the node's picture within **2e-4 in LogC4** of the CPU and one 10-bit code after C12 and C13 (*starting*, §4.5); identity cases exact | OR-13 |
| Golden images | new entries of the synthetic set with the node on: **node-removal-heal** (a spot and a thin brush stroke on a textured plane), **node-removal-fill** (a hole across texture), each rendered by `ym` on the CPU and pinned in `expected.json`; the device checked on the GPU subset | `golden check` counts the new entries; device within the golden gates | OR-07, OR-12, OR-13 |
| App against `ym` | the §6.1 example and a Fill: JPEG, TIFF 16, PNG 16 and DNG | byte-identical, CPU and device | OR-14 |
| Presets and albums | a preset made from a graph with the node holds the node with no removals; an album with the node round-trips and an older build's refusal is the album's; **no field in any file** | tested | OR-15 |
| CLI | the example read and validated, the help's closing paragraph, the unknown-field and unknown-method sentences, a removal that can't be made stops the photo with its sentence | fails on any difference | OR-04, OR-14 |
| Agent Grade | the catalogue does not list `removal`; the service refuses an answer that has one; the schema's descriptions are plain | tested | OR-04 |
| Interface | unit tests: `graphOps` (add right after Main whatever is selected, delete, reorder, the 64-node limit), the tools (Click object, Brush, Spot), the list (add, select, eye, delete, undo), Method, Source and Refresh, the outlines and the source handle (one undo step per drag), Show spots exclusivity; Playwright against the mock: the menu, a spot, a brush, an Object click, Refresh, Reset, Copy and Paste, the keyboard path; the glass audit and a11y; reference screenshots (`design/screenshots-c2/photos-object-removal-*.png`) | green; the owner sees the screenshots before they are committed | OR-16 to OR-18, OR-20 |
| Evaluation | §9.1 to §9.4 | numbers reported; thresholds set from the first run and agreed with the owner | OR-02, OR-19, OR-H3 |
| Speed | §10 | the budgets of §10 (*starting*); Mac numbers wait on M0-H4 | OR-19, OR-21 |
| Licences | `cargo deny check` and the npm licence check; **the evaluation data's licences recorded in `docs/validation-data.md`**; the model's licence records if one is chosen (`docs/14`, `docs/07`, the model card, `NOTICE`); **the two patents in `docs/16`**; no network access added | pass | OR-02, OR-10, OR-21 |

### 9.1 Paste and recover: the licence-clean synthetic set

**Construction** (the notes, `evaluation_data_dust_skin.md` §1.4, our adaptation): (1) a clean **background** `B`: a real raw from pixls.us posted CC0 or CC BY (per post; CC BY-SA kept out of anything we publish), or an Open Images CC BY 2.0 photo, in a zone with no large object; (2) an **object** `O` with alpha from an **Open Images V7 instance mask** (the masks are CC BY 4.0 and the images are listed as CC BY 2.0; Google disclaims their licence status, so each row's `License` column is checked and the `Author` and `OriginalLandingURL` kept), matted with a 1 to 2 px feather, rescaled to 2 to 15 % of the frame's width and placed by a **seeded** draw; (3) the composite `C = α O + (1 − α) B`, with an optional **synthetic contact shadow** (a gain of 0.5 to 0.85 under the blurred, offset mask) in a second tier, where the person's mark does or does not cover it; (4) the node runs on `C` with the hole `dilate(α, 6 to 20 px)` (what a person would mark); **the ground truth is `B`**. **Controls:** (a) the **identity control**: a mark on `B` with nothing pasted, which must not wreck clean texture; (b) a **mask-too-tight control** (no dilation), to see the fringe; (c) **three hole sizes**: small (at most 0.5 % of the area), medium (0.5 to 3 %), large (3 to 8 %, the limit of §6.2); (d) a **thin class** (poles, wires, hairs, 2 to 6 px wide, by thin masks); (e) **a structure class**: the object placed so that **its hole crosses a straight edge or a periodic line** of `B` (a horizon, a fence, a building edge), which is where option A is expected to fail and a guide to help.

**Metrics** (the notes §1.3): **inside the hole**, PSNR, SSIM (windowed, masked mean) and LPIPS (test tooling only) against `B`, with PSNR reported only beside the texture numbers (it rewards blur); **on a rim band** of 0.1 × the hole's diameter (at least 8 px), the same, plus the **signed mean error in log2 luminance** and in ΔE00 (the halo or seam in tone); **outside the hole and its band: bit-identical**, asserted, not averaged; **texture** (local variance ratio and noise-power-spectrum ratio of the hole against a matched ring; grain mismatch is the most visible defect on a 24 to 61 MP photo); a **seam metric** (mean gradient along the hole's boundary against the same contour in `B`; a ratio near 1 is good); a **re-detection** check (SAM 2.1 on the result with the object's box: its score before and after). Colour handling: LPIPS on the display render of both pictures; PSNR and ΔE in log2 linear so highlights count in stops. **What it misses, said in `docs/STATUS.md`:** real shadows and reflections (only the synthetic ones), lighting match (the pasted object's edge is easy to see, so the user's mark is honest but the ground truth is unrealistic), coarse polygon masks (a halo of the original background clings to `O`), low-resolution objects (Open Images is about 1024 px on the long edge; the paste is scaled up, or `B` is reduced), and plausibility on large holes (the ground truth hides content a person would expect continued). **Real pairs** (RORD, OBER) are local-only extras after the owner reads their terms; **research-only datasets are local evaluation only and never committed**, as OM-01 and RL-02 did. `tools/fetch/` scripts download into `testdata/` (git-ignored) with SHA-256 checks and a **seed list of image ids**; the composites are never committed (CC BY needs attribution, CC BY-SA carries ShareAlike). **Thresholds** are proposed from the first run and agreed with the owner before they gate; *starting* proposals to look at first: rim signed error under 0.1 stop median, texture ratio within 0.8 to 1.25, seam ratio within 0.8 to 1.25 (all **our** first guesses, not from a source).

### 9.2 Dust

The physics (the notes §4): dust sits on the filter stack in front of the sensor, not on the photosites; the recorded image is `I = U · α` with `α` the attenuation of a disc blurred by the aperture, a blur of `τ = d / N` for a stack offset `d` and f-number `N` (Zhou and Lin, CVPR 2007, read through the Microsoft patent that describes it); it is **multiplicative and colour-neutral**, so a log code makes it additive. With `d = 1.5 mm` (a patent's worked example, **not a Sony measurement**; the notes scale it linearly) and the notes' arithmetic from published sensor sizes: a 61 MP body (3.76 µm) at f/16 sees a spot about 25 px across, at f/22 about 18 px, at f/2.8 about 142 px and under 1 to 4 % dark. **The test set** is the synthetic model of the notes §4.5: 5 to 40 particles a frame, diameter log-normal 20 to 120 µm (an assumed range), opacity 0.7 to 1, a few fibres, `I = U (1 − β * disc)` on the linear picture, noise added after (so it is attenuated with the signal), over smooth gradients, foliage and skin. **Gates, for the heal of marked spots** (the proposals of the notes §7, *starting*, agreed after the first run): **residual contrast after the fix** (mean |log2| in the spot against a matched ring) at most 0.5 %, **texture kept** (local variance ratio) at least 0.95, **nothing changed outside the spot's ring**, the fix the same for every colour channel's attenuation. The detection gates the notes propose (recall, false positives) belong to **OR-22, automatic dust**, and are not gates of this version.

### 9.3 Skin marks

The synthetic protocol of `docs/27` §10 (S-07, S-12) is continued on the clean skin crops of the portrait set (Open Images people photos CC BY 2.0, Wikimedia Commons portraits CC0 or CC BY by file, pixls.us portraits by post; FFHQ is CC BY-NC-SA, so **local evaluation only**, already approved for Face Refinement, `docs/27` §11 item 5): paste **synthetic moles** (round, 1.5 to 5 mm equivalent on a face), **scars** (thin, slightly raised, lighter or darker), **stray hairs** (a curve 1 to 2 px wide over a path of 150 to 400 px) and **small tattoos**. Compare to the clean crop, **per Fitzpatrick tone, worst case not mean**: ΔE in the hole and the rim, the texture-kept ratio (local variance and noise spectrum), the **halo ring**, **eyes, brows and lips bit-identical** (they are outside the hole and the source), and **no source outside the face's skin** (the §3.5 test). The thresholds are those of S-12's table where they apply, and the rest are set by the owner after the first run: **we do not invent them.**

### 9.4 Contact sheets and the owner's blind A/B

**Contact sheets:** 20 to 30 public photos from `docs/test-photo-sources.md` (portraits, landscapes, streets, night, wire and sign scenes), each with a few removals made by the tools' own gestures, before and after at 100 % crops, **with the failures on purpose** (structure behind a large object, repeating patterns, glass and reflections, a sky with a gradient, ISO 12800 noise, a hole at the edge). **The blind A/B** is the owner's (OR-H3, and the bench's choice at OR-02): **two alternatives at 100 % on the same crop, in a random fixed-seed order, no labels** ("which looks like the photo without the object"), and a **detection test** mixing real clean crops with our results ("which one is edited"; chance is 50 %). The number of pairs (the notes §6 and our arithmetic): **one-sided exact binomial at p < 0.05: 20 trials need at least 15 right, 40 need 26, 50 need 32, 60 need 37, 100 need 59**; to detect a 70 % preference with 80 % power about 37 pairs, a 65 % preference about 66, a 60 % preference about 150 (the notes' normal approximation). **Practical: 40 to 60 pairs a comparison, at most six conditions** (small mark, medium object, thin line, dust, skin mark, large object), each scene shown once, the dust and skin sets apart from the objects. **A single judge is a sample of one**, and `docs/STATUS.md` says so. The seed and the answers go in a file the owner exports.

## 10. Speed

`docs/23` §5.9 asks for a slider move in the fit view with 8 nodes within 100 ms. A fit view is about 2 megapixels. **Starting budgets**, measured by the tasks named, **on Linux**; a lavapipe figure is not a Mac figure and is reported as such. **No Apple-silicon figure exists** (M0-H4); none of the following has been measured.

| What | Budget | Where the cost is |
|---|---|---|
| **A spot's or a thin mark's heal analysis** (Heal, a piece under about 100 px) | at most 0.3 s a removal on four cores (*starting*) | the coarse exhaustive offset search over the radius and the rim scoring; 100 spots in a batch run in the background and show "Finding… (n of 100)" |
| **A larger heal** (a long marking, a mole at the face's scale) | at most 2 s | more offsets and segments |
| **Fill, option A** | at most 10 s for a hole of 2 % of a 24 MP photo (*starting*; our arithmetic in §3.6.1 puts the finest level near a second) | the EM iterations |
| **A model's guide** (if B or C is chosen) | **the notes' estimates, not measured:** MI-GAN about 0.4 to 0.6 s per 512 crop on four threads (15.69 GMAC at 40 GMAC/s); Big-LaMa about 6 to 8 s at 512² and about 25 to 30 s at 1024², on top of option A's search | the network, once per hole crop; holes close together share a crop |
| **The first read of a full-resolution window** | **unknown** (§3.2): the face note's 37 s for a 24 MP full group is the worry; OR-06 measures it | the full-resolution raw group, once per photo |
| **The reduction pass** (§7) | at most 2 ms a removal at the fit view | the bands' pixels only |
| **The gather plane** (CPU, per render geometry) | at most 5 ms per megapixel of hole in the view, kept across renders | `f64` geometry per hole pixel |
| **The fill kernel on the device** | at most 0.1 ms per megapixel of hole, plus the colour step as a corrector's | memory traffic |
| **An export** of a 50 MP photo with 20 removals | the analyses are the slow part (made once, in the background, or by the export on the CPU); apply is under a second | |
| CPU reference (`ym --cpu`, the fallback) | the apply at most 20 ms per megapixel of hole per core | `f64` |

- **A drag of a slider elsewhere**, of Edge or the eye costs the region's reduction pass and fill kernel only. **A Refresh** costs the apply only (the best 8 are stored); a Fill's Refresh costs an analysis.
- Memory: the field is 4 bytes a hole pixel (under 20 MB for the biggest hole at 61 MP), the tone grids at most 2 MB a piece, a window up to about 150 MB transient and released.

## 11. Questions for the owner (OR-H1), each with a recommended default

Answer in one line each ("1 yes, 2 yes, 3 no …"). Question 15 was added after the bench (OR-02). Where you say nothing, the recommended default is taken. **Already answered (2026-12-12):** one node ("go ahead").

| # | Question | Recommended default |
|---|---|---|
| 1 | **The name in the interface: "Object Removal"** (your words). Alternatives: "Remove", "Retouch". | **Object Removal.** It says what it is for, and Retouch would be mistaken for Face Refinement |
| 2 | **No Mask tab; the removals are the node's selections.** A linked key still limits where the fix shows, and the node's key output is the union of the holes, so a later node can grade or add grain to the filled areas only. Is that right? | **Yes: no Mask tab**, key in limits, key out is the holes |
| 3 | **Clone** (copy a place exactly, no tone match) as a third Method? | **No, not in this version.** Heal with a dragged source is close; OR-23 stays on the list |
| 4 | **Where does Add node put it?** You said "after the Input"; nothing can go before Main, so the earliest place is right after Main. Always there, or after the selected node as other nodes? | **Right after Main, whatever is selected** (removal should come first; a later node changes the picture it removes from) |
| 5 | **Fill method: decided after the bench.** OR-02 benches A (classical), B (MI-GAN, MIT) and C (Big-LaMa, Apache-2.0) and you choose from the sheets. If the models are clearly better, **do you accept their weights**, which are MIT or Apache-2.0 by their cards but were trained on Places data whose image terms we could not confirm at the source (as you accepted MoGe-2)? | **Accept Big-LaMa (C).** The bench (OR-02, §3.6) found a model clearly better than A on medium, large and structure holes (C beats A in 14 to 16 of 16 pairs in every class), and A weaker than the plain Heal on medium and large holes. **If you decline,** A is not worth building: Fill is left out of this version, Auto heals what it can and a larger hole says it is too big |
| 6 | **MI-GAN is distilled from Co-Mod-GAN** (NVIDIA non-commercial code lineage, weights with no stated licence). If B wins, accept that, or take C or A instead? | **Do not take B.** The bench found C better than B in 9 to 14 of 16 pairs per class, and B's own output has colour blobs; B has no advantage to weigh against its lineage |
| 7 | **Train a model of our own?** The notes put it far over the remaining budget (about $13.5 of the $30 cap; Big-LaMa took 1,920 V100-hours). | **No.** Ask for more budget only if A fails the gate and a model is the only way |
| 8 | **Patents.** We do not use PatchMatch's randomised search and propagation, and we have not read the claims of US 8,285,055 or US 7,605,821. Accept the design, and put a freedom-to-operate check on your list before 1.0 beside M4-H4? | **Yes.** Both are recorded in `docs/16` |
| 9 | **A "Show spots" view** (a local-contrast view of the picture so dust stands out, like Lightroom's Visualize Spots; never in an export)? | **Yes** |
| 10 | **Limits:** at most 200 removals in a node; one hole at most 8 % of the photo's area; all holes of a node together at most 25 %. Over it, a sentence says so. | **Yes** (*starting*; the bench may move them) |
| 11 | **When a removal can't be made** (no source, too big, a missing model): the viewer shows the photo without that fix and says why; **should an export be refused** (recommended), or write the photo with that fix skipped and a warning? | **Refuse the export** with the sentence, so no one delivers a photo they think is clean |
| 12 | **Auto's rule** (thin ≤ 0.4 % of the long edge, small ≤ 1 %, on skin ≤ 2 %; heal up to there, fill above). Are these the right first values to test on the sheets, with Heal and Fill always one click away? | **Yes: test them; they will move with the bench** |
| 13 | **May a fix copy from outside the visible crop** (the whole photo is the source, as Lightroom does)? | **Yes** (removal runs on the photo frame) |
| 14 | **Automatic dust detection** (a later task, OR-22): leave it out of this version? | **Yes, later.** Manual spots and Show spots first |
| 15 | **May the model write the pixels of a Fill** (its own content in the hole, toned to the rim, with the photo's grain added by §4.3), instead of only guiding a copy of the photo's pixels (§3.6.2, "a model never writes a pixel")? The bench found the model's own pixels better than the guided copy in 13 to 16 of 16 pairs in every class, and the guided copy speckles on smooth areas. What is not known yet: the bench ran at about 1 MP; at 24 to 61 MP the model works on a reduced crop (512 px), so the fine texture above its size must still come from the photo. | **Yes, for Fill only.** Heal keeps copying real pixels. Fill takes the model's picture for the coarse content and the photo's own fine texture and grain on top; a full-resolution bench on raws checks that before OR-12 is built. Deterministic in our runtime (`docs/07`), so the export rule holds |

## 12. Decisions made while writing the spec

The simplest readings where the request was silent. The owner's answers go in §11 once they are in; these are ours.

| # | Decision | Reason |
|---|---|---|
| 1 | **One node, `kind` `removal`, named Object Removal** (§5) | the owner's word and the owner's "go ahead" after our answer: the gesture is one; the method is a choice the node makes |
| 2 | **A list of removals, each with a selection, a Method and a source** (§2, §6.1) | several marks in one node, one panel, one analysis each; a node of one spot is the smallest case |
| 3 | **Selections are the mask kinds Brush, Object and Spot (a Radial-like circle)**, with the mask rows' fields and raster code | reuses tested code and the page's tools; **a Spot is its own item** (a circle with a radius) rather than a Radial with unused ellipse fields |
| 4 | **The hole is the selection at 0.5 after Grow, at the analysis resolution; a Brush is drawn from its vectors there** (§2.2, §3.1) | the hole must not depend on the render's size; the 2048 px brush raster would be blocky at 61 MP |
| 5 | **Auto's rule is written in fractions of the long edge, applied per piece at the analysis resolution** (§2.3) | preview and export agree; one removal can hold both a dust speck and a car |
| 6 | **Heal is one rigid offset per piece or short segment; the best 8 are stored; Refresh adds one to `variant`; a dragged source is a stored offset** (§3.4) | what people do with a heal brush; deterministic; instant Refresh; the offset is in the file |
| 7 | **Fill is a per-pixel offset field made by a guided multi-scale search** (§3.6) | the fill is the photo's own pixels, with its grain |
| 8 | **The analysis stores a correspondence field, not pixels** (§3.1) | grading does not invalidate it; real grain; apply is a gather; small |
| 9 | **Apply is a gather from the node's actual input, plus a tone correction and a grain term recomputed every render from the current picture** (§4) | the rim and the source must be compared in the picture the node really receives; Main's grade moves them |
| 10 | **The tone correction is a mean-value-coordinates membrane of the rim mismatch on a coarse grid, in LogC4 codes** (§4.2) | a few hundred lines; no solver or iteration; not a Poisson solve (§3.7); a gain in linear light where LogC4 is log-like, which is the dust and shading case |
| 11 | **The per-render reduction pass computes the rim mismatch and grain statistics over whole bands** (§4.2, §7) | tile independence; a tile with its widened area equals the whole frame |
| 12 | **The analysis reads the Input's picture in the photo frame at full resolution, as windows, at exposure 0 EV, no output sharpening; the key leaves out the exposure, the nodes, the look and the geometry sliders but holds Kelvin and tint** (§3.2) | the app and `ym` must write the same bytes, so the picture must be a function of the key; a Kelvin drag makes new analyses after 150 ms and uses the old fields meanwhile, as Relight's surface does. **Reading full-resolution windows is new** (no existing analysis does: the face analysis stops at 1400 px) and unmeasured |
| 13 | **No source lies inside any hole of the node or of an earlier Removal node; each field is made from the original** (§3.8) | the result does not depend on the list's order; the second node never copies a pixel the first removed |
| 14 | **Sources may lie outside the visible crop** (§3.4) | removal runs on the photo frame; Lightroom's behaviour; question 13 |
| 15 | **The search is deterministic coarse-to-fine, with no random numbers and no neighbour-to-neighbour copying inside a level** (§3.4, §3.6.1, §3.7) | avoids the randomised propagation and search the notes report under an Adobe patent; determinism (hard rule 8) |
| 16 | **A learned model only guides the search and never writes a pixel** (§3.6) | the finished fill has the photo's texture; the model's smooth output is not in the picture; grain stays real |
| 17 | **The fill method is decided by the bench, which the owner sees** (§3.6) | as Relight's surface; a model that is not clearly better is not worth its licence question |
| 18 | **On skin the source is the same face's skin mask eroded by 3 px; the faces are found by the Face Refinement worker and shared by its cache; the Removal node starts it** (§3.5) | the mask exists; no second analysis; works without a Face Refinement node. Differs from Relight's decision 62 |
| 19 | **The node has `picture` and `key` ports; the key input multiplies `w`; the key output is the union of the holes** (§5) | consistent with every numbered node; lets a later node touch only the filled areas; no new port kind |
| 20 | **No Mask tab, no trims, no grade, no curve** (§2.1, §5) | the removals are the selections; "very few controls" |
| 21 | **Edge is a ramp outside the hole; the analysis fills the widest ramp's area** (§2.4, §3.1) | the person's mark is always fully replaced; an Edge drag runs no analysis |
| 22 | **Add node places it right after Main, whatever is selected** (§5) | nothing can go before Main; removal belongs first; **the brief said "after the Input", which the graph rules (`docs/23` §3.5) do not allow** |
| 23 | **Limits: 200 removals a node, 8 % of the area a hole, 25 % all holes** (§6.2) | memory and window size; plain sentences; question 10 |
| 24 | **A removal that can't be made is the identity in the viewer, with its reason; the export is refused** (§6.2) | the Relight and Depth precedent for missing models; silent skipping would hand over a photo the person thinks is clean |
| 25 | **A preset leaves a Removal node's removals out; Copy settings and albums keep them; Object clicks arrive empty** (§6.3, §6.4) | a spot from one photo erases whatever is at that place on another; sensor dust is the same place in a shoot, so Copy keeps it |
| 26 | **Positions are in the photo frame** (§6.3) | as every mask; follows crop, turn and lens-character changes |
| 27 | **Show spots is a `mask_view` style, exclusive with the other views, never in an export** (§2.6) | the same rules as Show depth and Show surface map |
| 28 | **Dust is a heal; automatic detection is a later task** (§1.2, §9.2) | the notes have the physics; detection needs its own gate |
| 29 | **Agent Grade does not get the node** (§1.2) | as Relight; the catalogue is generated from the kinds, so OR-04 adds the exclusion |
| 30 | **`PIPELINE_VERSION` takes the next minor step when built** (§8) | the rule for a new kind |
| 31 | **An eye on each removal; no Opacity, no Strength, no per-method tuning** (§2.4) | the person marks exactly what goes; fewer controls |
| 32 | **The noise is from an integer hash, summed four uniforms** (§4.3) | exact on the CPU and in WGSL; no trigonometry or logarithm to differ by device |
| 33 | **A hole with islands is filled solid** (§2.2) | a ring painted round a thing removes the thing |
| 34 | **Removing from the picture the node receives, with the Auto source recomputed on each photo after a paste** (§6.3) | what Lightroom's advice on synced spots says; each photo has its own best source |
| 35 | **A removal being edited keeps the old fix where the old and new holes overlap and shows the original elsewhere** (§2.7) | no flicker, nothing invented while the new analysis runs |
| 36 | **Research-only datasets are local only; thresholds are proposed and agreed by the owner** (§9) | `AGENTS.md`; the licence rules |
| 37 | **Crate placement is suggested, OR-04 decides:** the apply maths beside `ym_color::relight` in `ym_color::removal`, the analysis in a new crate (`ym-removal`) so `ym-color` stays a per-pixel library, a model's runtime in `ym_ml::inpaint` | the existing split of `ym-color`, `ym-retouch`, `ym-ml` |
| 38 | **The field is made from the Input's picture, but the apply reads the node's own input** | grading upstream is ignored by the search, and the correction is done on the real picture (item 9) |

## 13. Mock-ups

`design/object-removal/` (OR-03, done 2026-12-12; see its `mockup-notes.md` for the questions): pages at 1440 × 900 built from the app's DOM and CSS, as `design/relight/` and `design/blur/`, shot at 2× to JPEGs. **The pictures are synthetic** (no photograph, nobody's likeness): a sky with dust spots and a wire, a street with a bin and a painted arrow, a drawn face with a mole and a hair, and a textured wall, with **known surfaces and known answers**, and the maths of §4 applied by a numpy sketch (`relight_ref.py`'s example, not product code). The pages and states:

`01` the Add node menu with Object Removal ("Remove dust, marks and objects.") · `02` a new node: the empty list and the Tools card ("Click an object, paint over it, or place a spot.") · `03` dust on a sky: several spots, the list, Show mask and the outlines · `04` a **Heal**: a spot on the face with the **source outline and the joining line**, Refresh, Reset source, "Copying from skin only." · `05` a **thin brush stroke** along a road marking, with the segments of §3.4 drawn and the source's strip · `06` an **Object click** on the bin: the SAM outline, "Object found · 0.4 s", Grow 20 and the Edge slider · `07` a **Fill** of the bin: before and after, and the failure case beside it (a fence behind the object) · `08` **Show spots**, with the Threshold slider and the same sky before and after · `09` the card states and panel states: Finding… (2 of 5), Ready, "Can't be made" with each sentence of §6.2, "Too big", a removal with an empty selection ("Click the object on this photo."), Bypassed, Not connected, an export refused · `10` the **Removals list** with eight rows, the eye, the delete and the resolved method ("Heal", "Fill", "Heal and fill") · `11` the **Method control** with the line under it for each of Auto, Heal and Fill · `12` the simple view's notice · `states` the tooltips' copy and the card glyph. `mockup-notes.md` lists what the drawings decided and found and the questions for the owner. The owner reviews them (OR-H2). **Drawn in OR-03 (2026-12-12):** `01` to `06`, `08`, `10` and `12` are app screens; `07`, `08b` (Show spots at three thresholds, input against output), `09`, `11` and `states` are full-page sheets. Fixed in this file after the drawings: Show spots reads the output (§2.6), the Removal Brush's starting size (§2.2), the card glyph (§5) and the contact shadow (§2.2). Still open for the owner: the eight questions of `mockup-notes.md`. **One interaction to keep in mind:** a Spot circle drawn round a speck is about 2.9 times the speck's radius thick, so specks whose radius is over about 0.35 % of the long edge are Fill, not Heal, under the starting thresholds; OR-08 and OR-19 check the thresholds against that (question 12).

## 14. Tasks

Task format of `docs/15`, milestone OR. The work goes on its own branch, one reviewed commit per task with its checks green (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `npm test`, `npm run build`). Every task that changes what `ym` does or prints updates `docs/10` and the help in the same commit. The tasks are listed with their *Done when* in `docs/15` (milestone OR: **OR-01** to **OR-21**, **OR-10** and **OR-11** only if the bench's choice is B or C, the later **OR-22** to **OR-25**, and **[HUMAN] OR-H1**, **OR-H2** and **OR-H3**).

**The structure.** The **shared framework** is built once: OR-04 (the format and the CLI), OR-05 (the holes and the Auto rule), OR-06 (the analysis worker and cache), OR-07 (the apply maths, the plan and the CPU run), OR-13 (the device), OR-14 and OR-15 (`ym`, presets, albums), OR-16 to OR-18 (the interface). **Each method is its own task** so it can be cut without touching the rest: **OR-08 Heal**, **OR-09 skin sources**, **OR-12 Fill** (by the bench's choice), and **OR-10 and OR-11** (a model's licence and weights, and its runtime) exist only if the owner chooses B or C. A method not yet built **renders as the identity** and its removals say "Can't be made" until its task lands (the Colour Uniform and Blur precedent). **Cutting Fill** is: do not build OR-12 (Auto then heals everything it can and a larger hole says "This area is too big to heal. Fill is not available in this version."). **Show spots (OR-18) and the skin restriction (OR-09) are separable too.**

The order: OR-01 (done), OR-H1 (the owner answers §11), **OR-02 and OR-03 may start at once** (the bench is local and ships nothing, and benching a model locally decides nothing about shipping it; the mock-ups draw the recommended defaults and are redrawn where an answer changes them); OR-H2 after OR-03; **OR-04, OR-05, OR-06 and OR-07 start after OR-H1** (they need no fill choice); OR-08 and OR-09 after OR-06 and OR-07; **the owner chooses the fill method after OR-02**; OR-10 and OR-11 after the choice (if B or C); OR-12 after OR-06, OR-07 and the choice; OR-13 after OR-07 and OR-08; OR-14 and OR-15 after OR-04 and OR-07; OR-16 after OR-04 and OR-H2; OR-17 after OR-16 and OR-07; OR-18 after OR-16; OR-19 after OR-08, OR-09, OR-12 and OR-02; OR-20 after OR-16 to OR-18; OR-21 last, then OR-H3. The later tasks (OR-22 to OR-25) are not in the first release.

## 15. As built

*(Filled in by the tasks as they land.)*
