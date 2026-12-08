# 36 · Relight

Relight is a corrector with a light. It adds one virtual light to the photo, or takes light away, and it works the way Resolve's Relight is used: the node works out where its light falls (a light map, from the photo's surfaces and the light) and **the node's own grade goes through that light map**, in the same node. The light comes from a direction (**Directional**), from a point in the scene (**Point**) or as a beam (**Spot**), and it falls on the photo's surfaces as they are estimated to face: a face turned toward the light is lit, the far side of a nose is not. It is for what a photographer does with a reflector or a flash that was not there: a soft fill on a shaded face, a kicker on a shoulder, a warm wash across a wall, a shade that pulls the eye to the middle. This file covers what it does, its controls, where its surfaces come from, the maths, where it sits in the graph, the settings, the pipeline version, the tests, the speed budget, the questions for the owner, the mock-ups and the tasks.

**Status: planned (RL-01, 2026-12-07); the owner answered RL-H1 on 2026-12-08 (§11). Nothing is built. Waiting on the owner: the choice between surface sources A and B after the bench (RL-02), the mock-ups (RL-H2), a look on real photos (RL-H3) and the release number (asked when the node is built, RL-21).** The owner's request of 2026-12-07: "Let's stash it [a volumetric fog node, `research/fog-node-2026-12-07.md`] and plan Relight node, similar to Resolve relight." It is planned as milestone RL of `docs/15`: a spec (this file), research, a bench of normal sources (RL-02), mock-ups (`design/relight/`, RL-03) and a task list. The research behind it is `research/reports/Relight node models and methods.md` and the notes beside it, with **Resolve's own manual read on 2026-12-07** (`resolve_manual_relight_section.md`); **this file wins where they differ**. Resolve's Relight is a reference for what a person expects, nothing more: the design, the words, the maths and the pictures are ours, and we copy no code, text or interface art from any tool (`docs/14`).

**In short.**

- A new node kind, `relight`, in the graph of `docs/23`: a numbered node like a corrector, with its trims, its grade, its masks, a key output, a thumbnail and a number on its card. **One light per node** (more lights are more nodes, §11 question 7), with a **Type** control (glasscn's segmented control): **Directional · Point · Spot**. Add node › **Relight**, "Directional, point or spot light." It counts toward the 64 nodes.
- **Two parts, and only one of them is quick.** The **surface map** (which way each part of the photo faces, and how far it is) is made **once per photo, in the background**, from the depth map the app already makes for Depth masks; it is never saved. **Every drag of a light is a cheap pass over it** (§3.7, §10). A second Relight node on the same photo costs a pass, not another analysis.
- **The law** (§4), the Resolve way: the node works out a **light map** `L` (0 to 1: a wrapped Lambert term from the surface and the light, with a falloff for Point and a cone for Spot), and **the node's key is its masks times the light map**, `κ = m · L`. **The node's own grade, the corrector's controls, goes through that key**: `out = in + κ · (grade(in) − in)`, in LogC4, the corrector's own blend. **The Exposure trim is the light's strength in stops** (+1 EV through a key of 1 is one stop; negative is "shade"), **the Temperature and Tint trims are the light's colour**, and Contrast, Saturation, the wheels, the warp and the curve work through the key too. There is no Strength control and no colour control of the node's own.
- **Where the surfaces come from is the one big decision** (§3, §11 question 1). **Recommendation: derive them from the shipped depth map first (no new weights), blend Face Mesh normals on faces, and run a local bench (RL-02) of that against MoGe-2's small normal model, and then the owner decides between the two (no model is trained: the owner, 2026-12-08).** The quality of the depth-derived surfaces on real photos is **not measured**.
- **No shadows, no specular, no "remove the existing light"** in this version (§1.2). Resolve's Relight casts no shadows either, and says so; it does have a Glossiness control, which we leave out.
- **A new node lights at once**: Exposure trim +1.0 EV and a Directional light from the upper left (§2.7). **Exposure 0 with every other control at its identity is the exact identity.** `PIPELINE_VERSION` takes the next minor step when the node is built, and the release number is asked of the owner then (§8); no existing graph changes by a bit.
- **The key the node offers to other nodes stays `m`** (§5, question 3). The node's own grade already goes through `m · L`; this is only the key a link from its key output carries. The light map as an output for other nodes is a later task (RL-26).
- **Each light type is its own task** (§14), so a type can be cut without touching the rest, as Blur's types were.

## 1. What it does

A photographer has a portrait taken in open shade, flat, and wants a little light from the upper left on the face. Or a street with a lamp that should throw a warm pool on the wall beside it. Or a wedding photo whose bright background pulls the eye and should be a stop darker toward the edges. A mask and an Exposure trim can do all of that, but a mask lights a flat shape. Relight is that Exposure trim with the mask replaced by a light: it lights the side of the nose that faces away as much as the side that faces the light. The Relight node lights **surfaces**:

1. Add node › Relight. It starts as a Directional light from the upper left at +1 EV over the whole photo.
2. Choose the type and move the light (drag the light direction ball, or the handle on the photo for Point and Spot). Set its strength with the Exposure trim and its colour with the Temperature and Tint trims, in the node's Light and Colour tabs.
3. Limit it with the node's masks: Add mask › People or Subject keeps the light on a person; a Linear mask with a feather keeps it to one side; a Depth mask keeps it off the far background. **The light is shaped by the surfaces and cut by the masks**; the two do different jobs, and the node's grade goes through their product.

### 1.1 How it differs from what exists, and what it reuses

| | What it does | Relight node |
|---|---|---|
| **Exposure trim, Linear and Radial masks** (`docs/23`) | A gain, or a gradient of gain, over a flat shape on the picture | **Lights surfaces by their direction and distance.** The result is the shape of the surfaces, not of a mask. Both stay: a Radial mask gives a pool of light on a flat wall, the Relight node gives a pool that bends round a cheek |
| **The Depth mask** (`crates/ym-color/src/mask_depth.rs`, `docs/23` §4.8) | A gradient from near to far, used as a mask | **Reads the same depth map as data, not as a mask**: it derives the surface directions and distances from it. It adds no model and no worker: the one map per photo serves both. A Depth row on a Relight node is still the way to keep light off the far background |
| **Lens character's glow** (`docs/21`) | A glow around light sources the lens would flare | Adds no glow and finds no lamps. Relight lights what is in the photo; it does not make a lamp |
| **Face Refinement** (`docs/27`) | Retouches skin inside faces; it already finds faces, a 478-point mesh and the skin, eyes and mouth parts | **Reuses its faces and mesh** as a prior for the surfaces of a face (§3.4). It does not retouch |
| **Blur** (`docs/33`) | A spatial node on the Film node's route: its own passes make its picture before the colour pass | **Takes Blur's scaffold for the light map** (the node's own passes before the colour pass, the mask plane, the tile planner; §7). The colour step is a corrector's. Relight is not spatial, so its reach is 0 beyond the surface planes' own halo |
| **Resolve's Relight** (read in the Resolve 19 manual, `research/research_notes/Relight node models and methods/resolve_manual_relight_section.md`) | Analyses the frame into a surface map, then writes the light into the node's **alpha**; nothing changes until the person grades through it; Directional, Point Source and Spotlight; no shadows; no colour of its own | **The same way of working, in one node** (the owner's "Resolve way", 2026-12-08, read as: the node's grade goes through the light map it makes, as a Resolve node's grade goes through the alpha its Relight effect writes). The light map is the node's key; the grade is the corrector's own controls; **strength is the Exposure trim and colour is the Temperature and Tint trims**. The key the node offers to other nodes stays `m` (§5); the light map as an output is RL-26 |
| **Photoshop's Relight layer, IC-Light, Apple Portrait Lighting** | Generative or preset-only; credit-metered or stochastic | **None of them.** They would break determinism (hard rule 8) |

### 1.2 What is not in this version

- **Shadows.** A light does not cast a shadow of one thing on another. Resolve's does not either. *A later milestone* (§4.7): an occlusion term first (a GTAO-style horizon pass on the fill), then contact shadows from the depth map.
- **Specular and gloss** (Resolve's Glossiness and Specularity). With no per-pixel material estimate it would put highlights on matte cloth. *A later idea, "sheen"* (§11 question 5).
- **"Remove the existing light."** A single photo has no albedo estimate we may ship (the intrinsic decomposition models are academic-only or OpenRAIL; research report). A negative Exposure trim is offered honestly as **shade**: a darkening that follows the surfaces and a light. A **Flatten shading** control (an edge-aware retinex) is *a later idea* (§11 question 10; RL-25).
- **More than one light per node**, ambient or sky lights, area lights as shapes, IES profiles, colour gels. More lights are more nodes.
- **External normal maps** (Resolve's External Map options), a surface map saved to a file, or a first node that only analyses (Resolve's "Output Surface Map"). The analysis is cached by the app and shared by every Relight node on the photo, so the two-node set-up Resolve recommends is what happens by itself.
- **Tracking and keyframes.** No video, no FX tracker (Resolve's Source Follows FX Tracker).
- **Faces' eyes and teeth masks as mask rows.** The face parts exist inside the Face Refinement node but are not mask kinds. Relight reduces light on eyes and mouth interiors by itself (§3.4); a Face mask row is *a later idea*.
- **Auto.** None, as for every node but Main (`docs/23` §3.2).
- **A model's weights.** Under source A no new weights ship; source B would ship one only if the owner chooses it after the bench (§3.3). **The Agent Grade agent does not get the node now**; the owner decides once the node is built (§6.6).

### 1.3 Three recipes

- **Fill on a face in shade.** Relight tab › Directional, Elevation 40°, Softness 40. Light tab › Exposure trim +0.7 EV. Mask tab › Add mask › People (or Subject). The light falls on the near cheek and brow and fades round the jaw.
- **Pool of warm light.** Relight tab › Point, drag the handle to the lamp, Height 10, Reach 40. Light tab › Exposure trim +1.5 EV. Colour tab › Temperature +40. Mask tab › Depth, to keep it off the sky.
- **A light that does more than brighten.** Exposure trim 0, Contrast +20 and Saturation +15 in the Light and Colour tabs: the lit part gets punchier and the rest stays as it was, because the grade goes through the light map. A negative Exposure trim with the same light is the shade.

## 2. Controls

All copy is British, short and plain. Controls are glasscn's (`docs/16`); a control glasscn has is never hand-written. **The Type control is the segmented control** (three short words fit one row at 352 px). The mock-ups will be `design/relight/` (§13). The light direction control is our own (§2.4).

**Where the controls are.** The **Relight tab** holds the light: its type, direction or place, reach, softness and the two views. The **Light tab** holds the **Exposure trim**, which is the light's strength, with the rest of a corrector's light controls; the **Colour tab** holds the **Temperature and Tint trims**, which are the light's colour, with the colour balance and the warp; the **Curve tab** and the **Mask tab** are a corrector's. Everything in the corrector's tabs goes through the key (§4.1).

### 2.1 Type

| Control | Choices | Default | Notes |
|---|---|---|---|
| **Type** (segmented control, first in the Light card) | **Directional**, **Point**, **Spot** | Directional | Switching type keeps every type's own values (the file holds a group for each, §6.1), so going back finds the light where it was. Only the chosen type's controls show. The accessible name is "Light type". Arrow keys move, as the control does |

### 2.2 The controls

Shared controls first, then each type's. **Sizes and positions are shares of the picture**, so the view at any zoom, a reduced export and a full export light alike: positions are points of the photo frame (0 to 1 each way, following crop and rotation as the Zoom centre does, `docs/33` §2.2), and lengths are fractions of the long edge `u_px` of the whole picture at the scale of the render (as Blur's, `docs/33` §2.2).

| Where | Control | Range | Default | Reads as | Meaning |
|---|---|---|---|---|---|
| All | **Softness** | 0 to 100 | 20 | "20" | How far the light wraps round the edge of a surface (`w = Softness/100`, §4.2). 0 is a hard terminator, 100 a wide, soft light. Plain words: "How softly the light wraps round surfaces." |
| All | **Relief** | 0 to 100 | 50 | "50" | How much of the picture's depth counts as relief: how strongly surfaces curve (with surfaces from depth, §3.2) and how far apart things are for Point and Spot lights (§4.2). Plain words: "How strongly the picture's depth shapes the light." *RL-02 decides whether it stays, §12 item 7* |
| Directional | **Azimuth** | 0° to 359° | 315° | "315°" | The direction the light comes **from**, clockwise from the top of the picture: 0° top, 90° right, 180° bottom, 270° left |
| Directional | **Elevation** | 0° to 90° | 45° | "45°" | 0° is grazing, along the picture's plane; 90° is from the camera, straight on |
| Point, Spot | **Position** | a point of the photo | (0.30, 0.30) | – | Where the light is on the photo. Set with **Pick position** (a toggle with a crosshair) by clicking the photo, or by dragging the handle drawn over it (§2.4). **Reset** puts it back |
| Point, Spot | **Height** | 0 to 100 | 25 | "25" | How far in front of the nearest part of the picture the light is, as a share of the long edge `u_px`: 0 touches it, 100 is a long edge away. Plain words: "How far the light is in front of the picture." |
| Point, Spot | **Reach** | 0 to 100 | 60 | "60" | How far the light carries: `R = max(0.02, Reach/100 · 2) · u_px` (§4.2), 0 a very short reach, 100 twice the long edge. Plain words: "How far the light reaches before it fades out." |
| Spot | **Target** | a point of the photo | (0.60, 0.60) | – | Where the beam points. Set with **Pick target** or its handle. The beam's axis runs from the position to the surface at the target |
| Spot | **Beam angle** | 10° to 120° | 50° | "50°" | The full opening of the cone |
| Spot | **Edge softness** | 0 to 100 | 40 | "40" | How soft the edge of the beam is: the inner cone is `(1 − Edge/100)` of the outer one |

- **Reset** (the Light card's header) puts the type and the light's own values back to the defaults; the trims, the grade and the masks stay. The head's **Reset this node** puts the whole node back to a new node's state (§2.8). **Reset position** and **Reset target** are on the two Pick toggles' lines, as the Zoom centre's.
- The line under the Light card names what the type does: Directional "The same light from one direction across the photo."; Point "A light at a point. It fades with distance."; Spot "A beam from one point to another."
- A tooltip says what each control does in one line (the copy comes with the mock-ups, RL-03).

### 2.3 Strength and colour: the corrector's trims

The node has **no Strength control and no colour control of its own** (the owner's answer to question 2, 2026-12-08: the Resolve way). It has the corrector's, in the corrector's places (`docs/23` §7.5), and they work through the key (§4.1):

| What you want | Control | Where | Reads as |
|---|---|---|---|
| The light's strength, in stops | **Exposure trim**, −4 to +4 EV (the corrector's range) | Light › Exposure | "+1.0 EV". 0 adds no light. Negative takes light away: the **shade** |
| The light's colour, warm to cool | **Temperature trim**, −100 to +100 | Colour › Temperature and tint | "+20": positive is warmer |
| The light's colour, green to magenta | **Tint trim**, −100 to +100 | Colour › Temperature and tint | "−10": positive is magenta |
| Anything else a grade does | Contrast, Brightness, Highlights, Shadows, White, Black, Colour balance, Saturation, Colour warp, Curve | the corrector's tabs | as a corrector's |

- **The colour is the trim as it is**: the von Kries gain `d(t, n)` of `docs/algorithms/06` §2.2, applied through the key. An earlier plan scaled it to a luma of 1 so that colour never changed brightness; the corrector's trim does not do that, and the node now uses the corrector's (§12 item 32).
- **Exposure 0 with Temperature +40** is a warm wash that adds no brightness; through a key of 0.5 it is half of it. White (0, 0) leaves colours alone.
- **The new node's Exposure trim is +1.0 EV** (§2.7); every other control is at its identity.
- The Relight tab's Light card has a line that says where the strength and colour went: "Strength and colour are in the Light and Colour tabs." (RL-15; the mock-ups, RL-03, show whether it is enough.)
- *Alternatives for the colour* (question 8, answered yes to Temperature and Tint): Kelvin and Tint as the Input has them, or a colour picker; neither is a pattern of the corrector nodes.

### 2.4 The direction control and the handles

- **Directional: the light ball** (our own design; no reference tool is copied). A small shaded sphere in the panel, lit by the node's own maths (§4.2) so that it shows the light's direction and Softness, tinted by the node's Temperature and Tint trims, with a small **puck** on it. Dragging the puck sets Azimuth and Elevation together: the puck's angle round the ball is the azimuth, and its distance from the centre is `cos(elevation)` (the centre is straight on, the rim is grazing). Arrow keys move it by 1° (Shift 10°). Beside it are the Azimuth and Elevation sliders, so a number can be typed and a keyboard or screen-reader user has plain controls. The accessible name is "Light direction". It is a panel control, not a handle on the photo.
- **Point and Spot: handles on the photo** (as the Radial mask's centre and the Zoom centre, `docs/23` §3.3, `docs/33` §2.2, `src/screens/nodes/ZoomCentre.tsx`): a **source** handle (a small sun with short rays) at Position, dragged or set with Pick position; a dashed circle round it shows Reach on the photo's plane. A Spot adds a **target** handle (a cross) joined to the source by a line, and an outline of the beam's cone at the target. Handles are shown only while the node is selected and its Relight tab is open. Esc ends a pick. Arrow keys move the focused handle. Height is a slider, not a handle (a handle that moves in depth cannot be shown on a flat photo, and Resolve's ring for Z is hard to use and to read).
- Every drag is one patch per frame that folds into **one undo step** (`docs/23` §3.7). A pick is one patch.
- The handles and the ball are Mac-checked in WKWebView (M0-H4).

### 2.5 Views: Show surface map and Show light

Two toggles in the Relight tab's own **View** card, **exclusive with Show mask, Show depth and the row eyes** (turning one on turns the others off); they are views like Show depth: no patch, no undo step, not copied, saved or exported, not in the Before view, a thumbnail or the pixel readout.

- **Show surface map.** The estimated surface as colour, the usual normal-map picture: red for a surface facing right, green for facing down, blue for facing the camera (`rgb = (n + 1) / 2`), so a face looks like a lit sphere of colours. It shows what the light will be shaped by, **after** the refinement to the photo (§3.6) and the face prior. Where the surface is not made yet it shows "Finding…" as a Depth view does.
- **Show light.** The node's **key** as grey: `m · L`, white where the key is full (§4.1). It is exactly what the node's grade goes through. Show mask still shows `m` alone (the node's masks, which the Mask tab edits); Show light shows `m · L`. Resolve's "Relighting Map Preview" is the same idea.

Both are drawn by the core as new styles of the existing `mask_view` (`{ node, style, … }`, `docs/23` §9), so the device and the CPU draw them the same (§7). *Question 9, §11.*

### 2.6 Masks and Show mask

The node has the **Mask tab of a corrector** (`docs/23` §7.6): rows, modes, the Add | Intersect control (`masks.combine`), Invert, the key input, Opacity, the row eye. The node's mask `m` is **how much of the light shows**: it multiplies the light map in the node's key (§4.1), so where `m` is 0 the node's grade is not applied. **Show mask** (M) is the ordinary Show mask of `m`. Recipes:

- **Keep the light on a person:** Add mask › People (or Subject; Mac only) or Object; feather and Refine edges as for any row.
- **Keep the light off the far background:** Add mask › Depth (the gradient is full at the nearest part).
- **One side of the photo:** a Linear mask with a feather.
- **Eyes and teeth** are not mask kinds today; the node spares them itself (§3.4). A Face mask row is a later idea.

### 2.7 Defaults and the identity

- **A new node is Directional, Azimuth 315°, Elevation 45°, Exposure trim +1.0 EV, Softness 20, Relief 50, every other trim and grade control at its identity, masks none, not bypassed.** It **lights at once**, from the upper left (question 14, answered yes): the same reasoning as Blur's Radius 20 (`docs/33` §2.5): a tool that shows nothing when added reads as broken, and the first slider move is then a visible change in both directions. **+1.0 EV is the default of the Exposure trim for this kind only** (a corrector's is 0): a field left out of a stored node reads +1.0, and Reset (the head's, and the Exposure row's) puts +1.0 back (§12 item 27).
- **Exposure 0 with every other trim and grade control at its identity is the exact identity**: the node runs no code and changes no bit (§4.4). A pixel with a light map of 0 (`L = 0`), or a mask of 0, is that pixel's input bits.
- **Until the surface map exists the node renders as the identity**, and its head line says "Finding surfaces…" (§3.7). A viewer never waits for it; an export makes its own.

### 2.8 The panel

| Part | Content |
|---|---|
| Head | The corrector's compact head (`docs/23` §7.5): the number chip, the name ("Relight"), the line, Bypass, Reset, More. Line: the type ("Directional", "Point", "Spot"), "Finding surfaces…", "Can't be made", "Bypassed", "Not connected" |
| Tabs | **Relight · Light · Colour · Curve · Mask**. Relight is first, in the Light tab's colour (`--tab-light`; `docs/11`; the mock-ups, RL-03, judge whether two neighbours of one colour is right); **Light, Colour and Curve are a corrector's, the same components, on this node's trim and grade** (as Colour Uniform's, `docs/32` §12a.2); the Mask tab is a corrector's, in the mask accent |
| Relight › cards | **Light** (the Type control; the light ball or the Pick toggles; the type's controls; the line "Strength and colour are in the Light and Colour tabs.") · **Surface** (Softness, Relief) · **View** (Show surface map, Show light). **Strength, Temperature and Tint are not here** (§2.3), so the tab is shorter than the first plan's; RL-03 measures its height at 1440 × 900 |
| Light, Colour, Curve | a corrector's cards: Light › Exposure (the Exposure trim is the strength) and High dynamic range; Colour › Temperature and tint (the colour), Colour balance, Colour warp; Curve. The histogram reads the picture at the grade's input, as a corrector's |
| Mask › cards | the Masks card, the selected row's card, the View card, as a corrector's |
| Keys | ⌘1 to ⌘5 select the tabs, in the order of the row (as a Colour Uniform node's). No new single key. Pick position and Pick target have no key (toggles; Esc ends them) |

**Reset this node** (the head) puts the node back to a new node's state: the type and the light's values to the defaults, the trims and the grade to their defaults with **the Exposure trim at +1.0 EV**; masks stay. The Exposure row's and the Exposure card's own Reset put +1.0 too, for this kind. The More menu is a corrector's. `docs/11` gets the panel when it is built (RL-15).

## 3. The surface: which way each part of the photo faces

The light needs, for each pixel, **a normal** (a unit vector pointing away from the surface) and, for Point and Spot, **a place** (how far in front of the picture it is). Both come from a **surface map**, made once per photo.

### 3.1 What the node needs, in one table

| Part | What | Made from | Cost |
|---|---|---|---|
| **Height** `d_n` | 0 (far) to 1 (near): the depth map's inverse depth, robustly normalised | the depth map (`DepthMap::d`, relative inverse depth, larger is nearer; `docs/23` §4.8) | cut from the cached map, about 0.4 MP |
| **Normal** `N = (nx, ny, nz)` | unit vector, `nz > 0` toward the camera | source A: the height's slopes (§3.2); source B: a normal model (§3.3) | the same |
| **Face prior** | a better normal on faces | the mesh of Face Mesh V2 (§3.4) | per face |
| **Sky** | the far end is not lit | the depth map's far group (§3.5) | free |
| **Refined planes** | the three planes `nx`, `ny`, `d_n` at the render's size, edges taken to the photo (§3.6) | the planes above and the Input's luma | per render, cached |

### 3.2 Source A: normals from the depth map (no new weights)

On the depth map's own grid (518 px on the short side, up to 1036 on the long: about 770 × 518 cells, uniformly covering the photo frame), in f64 on the CPU:

1. **Robust normalise.** `d_lo` and `d_hi` are the values of `d` at the ranks 2 % and 98 % (the map already holds the mid-rank `k` of every cell, `DepthMap::k`, so no sort is needed), and `d_n = clamp((d − d_lo)/(d_hi − d_lo), 0, 1)`. The sky, the smallest tie group, is `d_n = 0`.
2. **Height.** `h = H · d_n` in **grid cells**, with `H = (Relief/100) · 0.5 · C_long` (`C_long` the grid's long side in cells): Relief 50 lets the nearest part of the picture stand a quarter of the picture's long side in front of the farthest. *Starting; RL-02 tunes it.*
3. **Smooth.** A Gaussian of `σ = 1.5` cells (the network's 14 px patch grid leaves a faint tiling in its output; finite differences amplify it), then **central differences** `∂h/∂x`, `∂h/∂y` (one-sided at the border), and `N = normalize(−∂h/∂x, −∂h/∂y, 1)` with x to the right and y down. A surface that rises to the right faces left.
4. **Quantise.** `nx` and `ny` to u16 codes `(v + 1)/2 · 65535`, `d_n` to `d_n · 65535`, as the raster planes of `docs/algorithms/06` §5 are (`nz` is rebuilt as `√(1 − nx² − ny²)`, so a refined plane never makes a vector longer than 1: if `nx² + ny² > 1` they are scaled back to the unit circle).

Source A is **weak by construction**. The depth map is relative, smooth and has no edge of its own at hair, foliage and glass; normals from a depth map's slopes are noisy and show the network's artefacts (research report, citing Metric3D v2 on normals recovered from Marigold depth). It is chosen as the first step because it costs **no new weights and no new licence question**, and because the quality gap is **unmeasured**: nobody has compared Depth Anything V2 slopes against a learned normal model on photos. RL-02 measures it (§3.3).

### 3.3 The sources, and the decision for the owner

| | Source | Weights and licence | Size and cost | Quality |
|---|---|---|---|---|
| **A** | Normals from the shipped **Depth Anything V2-Small** map (§3.2), with Face Mesh normals on faces (§3.4) | none new; Depth Anything V2-Small ships under its authors' Apache-2.0 weights licence (`docs/14`, `docs/07`, its model card) | no new runtime | **unmeasured**; expected weak on cloth, hair and any scene whose depth map is flat |
| **B** | **MoGe-2 ViT-S normal**: a DINOv2-small encoder with a convolutional neck and heads for points, mask and normal | the code is MIT (DINOv2 modules Apache-2.0); the Hugging Face card says `mit` and has no other text; the paper trains on 24 datasets, described only as "publicly available for academic use" (Taskonomy, ScanNet++, ARKitScenes and Hypersim among them; Hypersim is CC BY-SA 3.0) | 35 M parameters (the model table's figure), the same family as our depth runtime (`ym_ml::depth` has the ViT-S block), about 70 MB at f16 (our arithmetic); a port is the head, the neck and the checks | not measured here; the normal labels were derived from depth and intrinsics, not scanned |
| **C** | **Dropped by the owner, 2026-12-08** ("Not training a depth map"): no training and no Modal spend. It was our own small normal head on frozen Depth Anything V2-Small features, trained on CC0 renders | – | – |

**The licence question on B, stated neutrally.** The precedent is **Depth Anything V2-Small**: it ships under its authors' Apache-2.0 weights licence although its training sets include Hypersim (CC BY-SA 3.0) and Virtual KITTI 2 (non-commercial); the owner decided on 2026-11-07 (`docs/16`, `docs/07` *depth*; the model card names those terms). SAM 2.1 ships likewise (its SA-1B data; `docs/07` *sam2*). **Shipping MoGe-2 ViT-S under its MIT card would be the same kind of decision, not an automatic no**; the difference is that its card is empty (no statement about the data) and that `AGENTS.md` and `docs/14` ask for terms we can check. It is the owner's decision (§11 question 1), taken after the bench (RL-02), ideally with the authors' written answer on whether the dataset terms reach the weights.

**The owner's answer (2026-12-08): "Not training a depth map, bench and then decide."** Option C is dropped: nothing is trained. RL-02 benches **A against B**, locally and evaluation-only (the MoGe-2 weights are downloaded for the bench and never committed, bundled or shipped; the data are the sources of `docs/test-photo-sources.md` and, for faces, research-only public sets used locally as in OM-01, `docs/STATUS.md`): the numbers on the CC-BY MIT Multi-Illumination set (§9.1) and a contact sheet of portraits and landscapes. **The owner then decides between A and B** (stay on A, or port B as RL-B1). Whichever is chosen, the node's format does not change (§6.1 has no field for the source). Until the decision, RL-05 and the tasks after it wait (§14); the format (RL-04) and the light maths (RL-06) do not depend on the source.

### 3.4 Faces: a better surface from the mesh

Depth maps are poor on faces: a face is a few cells, smooth, with the nose as one slope. Face Mesh V2 (`ym_ml::mediapipe`, already shipped for `docs/27`) gives 468 vertices in 3-D (`z` in the scale of `x`) and the canonical triangles (`ym_retouch::face_topology::TRIANGLES`, 898). **Where a face is found:**

1. The mesh is rasterised into the surface grid: per-vertex normals averaged over the triangles that meet at a vertex and interpolated across each triangle (the rasteriser of `face_raster.rs` draws the triangles). Winding as the module states it.
2. The normal blends toward the mesh normal with weight `w_f = 0.8 · skin`, where `skin` is the soft **SkinWithoutEars** part mask (`FacePart`, `docs/27` §5.2), feathered; the depth normal keeps 20 % so a nose that the mesh smooths away is not lost. The blended vector is renormalised.
3. **Eyes and the mouth's inside** (`FacePart::Eyes`, `FacePart::MouthInterior`) **receive at most 20 % of the light** (`L ← L · (1 − 0.8 · part)`), so a fill does not brighten the whites of the eyes or the teeth. Constants: *starting*, tuned in RL-11.
4. The faces come from the **face worker** that Face Refinement already uses (`crates/ym-core/src/pipeline/faces.rs`); a photo with a Relight node and no Face Refinement node starts it as that node would. **If the face models are missing or no face is found, the node works from the depth normals alone**: no error. The prior is **its own task** (RL-11; question 11, answered yes) so it can be cut.

*Not claimed:* that Face Mesh normals are right under glasses, beards or hair (they are the face's skin surface only), or that this has been evaluated: no source evaluates it. It is a prior, not a replacement.

### 3.5 Sky and the far end

The depth map ranks the sky (large flat regions come out of the network as exactly the smallest value) as the **far end**, `r = 0` (`docs/algorithms/06` §5.8). Those cells take the fixed normal `(0, 0, 1)` and **receive no light** (`L = 0`, so the key is 0 and the node's grade is not applied there; question 15, answered ok): a sky is not a surface to be lit, and a light with a fixed normal would lift every sky by the same flat amount. A person who wants to light cloud uses a mask-free Exposure trim. *Alternative:* a **Light the sky** switch, later (§12 item 12). Where the depth map is wrong about what is sky, the Depth row and Refine edges fix it as they do for Depth masks.

### 3.6 To the render: the refined planes

At the render's size (a view, a thumbnail or an export tile) the three planes `nx`, `ny` and `d_n` are made from the grid by **the raster pass that masks already use** (`docs/algorithms/06` §5: the plane is sampled at the output pixel through the photo's geometry, bilinear and never overshooting, then **Refine edges, the guided filter of He, Sun and Tang with the Input's luma as the guide**, `ym_color::mask_raster::guided`). Refine edges is a **fixed 0.5** here (a radius of 0.4 % of the long edge, `ε = 3.2e-4`), not a control. The refined `nx`, `ny` are scaled back to the unit circle and `nz` rebuilt (§3.2 step 4).

- **Why this and not a new filter.** The guided filter has no gradient reversal, runs in O(N) from box filters, has a CPU reference and a device kernel with parity gates already, and is what carries a Depth mask's edge to the photo. Reusing it costs one task to feed it three planes and gives the surface its **edges at the photo's edges** (a silhouette, a window frame) without a second implementation. RL-07 checks the raster pass's plane count (`MAX_RASTER_PLANES` 48, and the 16-plane cache) can carry three planes per Relight node.
- **Why exposure does not move it.** The guide is `encode(Y(lin))` of the Input's picture (`docs/algorithms/06` §5, step 5), a **log** luma: a change of the Input's exposure shifts it by a constant, and the guided filter's `a` and `b` do not change under a constant offset of the guide. (Below LogC4's toe the guide is linear and an offset is not exact; the Input's exposure drag moves the depth map's key anyway, §3.7.)
- **Hair.** Where the guide has high local variance and the depth map has no edge (hair), the guided filter snaps the normals to the guide's texture. *A fade to the flat normal where the guide's variance is high and the depth's gradient is low* is the remedy the research suggests; it is **not in the base** and is evaluated in RL-19 on the failure gallery (§9).
- **Edges of the light.** Across a silhouette the normals jump (correctly) and the light with them; the node does not fade the light across a depth edge. RL-19 looks for halos; the remedy, a fade by depth-edge confidence, is held back until a picture needs it.

### 3.7 Analysis once, light cheap

The surface is made like the depth map and **from it**; it adds no worker.

| Stage | When | Where | Cost |
|---|---|---|---|
| The depth map | once per photo, in the background | the depth worker (`docs/23` §4.8): CPU, f32; the states of its table (Waiting 150 ms, Running, Ready, Cancelled, Failed) | the model's time (an estimate of 2 to 2.5 s on four Linux cores; no Apple-silicon timing exists, M0-H4) |
| The surface planes on the grid (§3.2, §3.4) | when the map arrives, and when **Relief** or the faces change | the CPU, f64 | tens of milliseconds, about 0.4 MP: **no network** |
| The refined planes (§3.6) | per render size | the raster pass | per render, cached in the photo's graph |
| The light map pass (§4.2) | every change of a light's value | the node's own device pass | a fraction of a millisecond per megapixel (§10) |
| The node's colour step (§4.1) | every change of the Exposure trim, the colour trims or any grade control, and after a light map | a corrector's step | a corrector's cost; **it does not make the light map again** |

- **A Relight node counts as a Depth row does** for "does this photo need a map": a photo with an enabled Relight node starts the depth worker (`Renderer::depth_wanted` or its equivalent, RL-07), and **one map serves every Depth row and every Relight node of the photo**. A node at its identity (Exposure 0 and every other control at its identity, §4.4) needs no map and does not start the worker unless Show surface map or Show light is on (§12 item 33).
- **The key** of the surface planes is the depth map's key (the fingerprint of the file, the raw group's parameters, the Input's colour with crop, orientation and lens character stripped, the weights, the resize and rank rules' version) plus a `SURFACE_RULES_VERSION`, the Relief value and the faces' key. **It changes when the depth map's does** (the Input's exposure, Kelvin, tint, range, sharpening or noise reduction, the RAW decode options or the camera profile, a different photo, the weights file) **and** when Relief moves. **It does not change** for any light value, Softness, the masks, the node's trims or grade, the look, the crop or the lens sliders. So dragging a light re-runs the light map pass and the node's colour step, and dragging the Exposure trim re-runs the colour step only.
- **A viewer never waits.** Until the map for this photo exists, the node renders as the identity and says "Finding surfaces…" (the head's line; `viewport_busy.finding`). **A map of the same photo made from another key, if the photo has one, is used meanwhile**, as Object does, so the light does not vanish while the Input's exposure is dragged. **An export makes its own map** from the CPU reference picture, reusing the viewer's only for an equal key, so the bytes of an export never depend on what the viewer's device made (`docs/23` §4.8).
- **Never on disk.** The surface is in the photo's graph in memory and in no file, no catalogue, no sidecar (hard rule 4).
- **Where the depth model is missing** the node is not offered (Add node's entry is disabled with "Relight needs the depth model. Reinstall the app."), and a document that holds one renders the node as the identity in the app, with an export **refused** and `ym` stopping the photo with its own `error.kind` and the sentence of `docs/23` §3.10a ("This copy of Yellowmoon has no Depth model. Reinstall the app."). RL-04 adds the kind to `docs/10`. A map that cannot be made for a photo is "The surface can't be made: <the text>." and the head says "Can't be made". "Try again" is the depth card's (`retry_depth`).

## 4. The light maths

The CPU reference is `ym_color::relight` (RL-06) in f64; the kernel (`relight.wgsl`) is the same expressions in f32 (§4.5). A numpy sketch (`design/relight/html/relight_ref.py`, RL-03) is used to try every statement here and to draw the mock-ups; it is not product code.

### 4.1 The key, and the law

The node is a corrector with one change: **its mask is the key `κ = m · L`**. Its steps are a corrector's (`docs/23` §1.3): the trims in linear AWG4 (the Exposure trim is decode, multiply by 2^ev, encode; the Temperature and Tint trim is a von Kries gain), the grade C9, the colour warp C9b and the curve C11; then **the blend in LogC4**. For one pixel `p`:

```
v      = the node's input, a LogC4 / AWG4 triple          docs/23 §1.2
m      = the node's mask at p                              docs/23 §4
L      = the light map at p, 0 to 1                        §4.2: wrapped Lambert, falloff, cone; 0 where the surface is the sky
κ      = m · L                                             the node's key
G(v)   = the node's grade of v: trims, C9, C9b, C11        the corrector's own function, nothing new
v_out  = v + κ · ( G(v) − v )                              the corrector's blend, with κ for m
```

- **The corrector's own blend with `κ` for `m`.** A Relight node whose light map is 1 everywhere is, bit for bit, a corrector with the same trims, grade and masks (tested, §9). Nothing in the grade is new, so the grade needs no new maths and no new test beyond the key.
- **+1 EV through a key of 1 is one stop.** With only the Exposure trim at +1 EV, `G(v) = encode(2 · decode(v))`: at `κ = 1` the output is exactly twice the linear light (tested to 1e-12 on the oracle). **A key between 0 and 1 gives a partial grade**, the corrector's feathered edge: where LogC4 is close to a pure log (linear values above about 0.05, a few stops under middle grey), `G(v) − v` is a constant one stop in code, so a key of `κ` is `κ` stops: half the light is half a stop. In deep shadows the blend is a mix in code space and the result is a little less than a true gain; RL-06 measures the difference and writes it down (§12 item 4).
- **Negative Exposure is the shade.** −1 EV through a key of 1 is exactly half the light; through a key of `κ` it is `κ` stops down. +1 EV and −1 EV at `κ = 1` are exact opposites in linear light.
- **Colour and the rest of the grade go through the key the same way.** Exposure 0 with Temperature +40 is a warm wash through the light; Contrast or Saturation act only where the key is.
- **`κ = 0` gives the input's bits; `κ = 1` is `G(v)`**, as every node's blend is: the kernel branches on `κ` being exactly 0 and returns `v` untouched.
- **Values below LogC4's linear toe** are the corrector's: the trims multiply them in linear light as they are.
- **Why this form** (the owner's answer, 2026-12-08: "Resolve way"). Resolve's Relight writes the light map into the node's alpha and the node's own grade goes through it. The first plan was a node with a Strength and a colour of its own, a gain `X · 2^(m · s · L · c · h)` (the second candidate was an additive form `X · (1 + (2^s − 1) L c)`). Both were a second, smaller grade next to the corrector's: the person would have had no Contrast, Saturation, wheels or curve through the light, and a second law to test and explain. The corrector's blend is the one mix every node already has.

### 4.2 The light map, `L`

The surface at pixel `p` has the normal `N` (§3) and a place in the picture's own units, with `u` the long edge of the render in pixels:

```
P = ( x_p/u, y_p/u, z_p )             x right, y down, z toward the camera;   z_p = H' · d_n(p)
H'= (Relief/100) · 0.5                the same relief as §3.2, in long edges
```

All lengths are in long edges, so a view, a thumbnail and an export agree. The **wrapped Lambert** term turns the light direction `Lv` (unit, pointing **to** the light) into a number from 0 to 1:

```
D(N, Lv) = max(0, (N · Lv + w) / (1 + w)),     w = Softness/100          (D = 1 when the surface faces the light)
```

Wrapping is a cheap fake of light scattered under the surface (skin) and of a wide source; at `w = 0` it is the plain Lambert term, at 1 a half-Lambert. *Starting values:* w = 0.2 at the default (research report; untested). A larger or per-channel wrap for skin is a later idea.

| Type | Direction `Lv` | `L` |
|---|---|---|
| **Directional** | constant: `Lv = ( sin φ cos ε, −cos φ cos ε, sin ε )` for azimuth `φ` and elevation `ε` | `D` |
| **Point** | from the surface to the light's place `P_l = ( x_l, y_l, z_max + Height/100 )` (`x_l`, `y_l` the Position's fractions times the frame's width and height in long edges), `Lv = (P_l − P)/r`, `r = dist(P_l, P)` (in long edges); `z_max = H' ` is the nearest part of the picture | `D · F(r)`, with the **window** `F(r) = (1 − (r/R)²)₊²` and `R = max(0.02, Reach/100 · 2)` long edges |
| **Spot** | as Point | `D · F(r) · K`, with the **cone** `K = smoothstep(cos θ_o, cos θ_i, −Lv · A)`; `A` is the unit axis from `P_l` to the surface point at the target (`z` from `d_n` there); `θ_o` is half of the Beam angle and `θ_i = θ_o · (1 − Edge/100)`; at Edge 0 the smoothstep is taken over a hair's breadth (1e-3 rad) so the edge is never a step |

- **`L` peaks at 1** only for a surface facing the light and at the light: the grade is applied in full there (with `m = 1`), less elsewhere (a Point light's pool is brightest at its centre and fades with `F`).
- **The windowed falloff** is a smooth, finite-reach law (as game engines use) and is not the inverse square: an inverse square needs a metric depth we do not have (the depth map is relative), and a light that never reaches zero lights the whole picture. Reach is the radius at which it reaches 0.
- **Why a pseudo-metric `z`.** The depth map gives relative inverse depth with an unknown scale and shift. We fix the shift and scale from the 2 % and 98 % ranks (§3.2) so that "near" and "far" are the same on every photo, and let Relief set how far apart they are. A light's Height is measured from the nearest part. Whether the percentile choice is robust across photos is **unmeasured** (RL-02, RL-19).
- **Sky:** `L = 0` (§3.5). **Faces:** `L` is scaled on eyes and mouth interiors (§3.4).
- **No normal-bending or "soft light" term in this version.** A wider wrap gives a wider light; a term `N′ = normalize(N + b·Lv)` would soften the terminator further at no extra pass and is a later idea.

### 4.3 No roll-off

The first plan had a roll-off `h` that spared clipped highlights from the gain. **It is not kept**, for three reasons: (1) the key must not depend on the picture, so that Show light shows exactly what the grade goes through and a drag of the grade never changes the light; (2) the grade is no longer a gain (with Contrast or Saturation a highlight roll-off has no single meaning); (3) the node has the corrector's own highlight tools (Highlights, White, the curve) and the Input's range roll-off. If the contact sheets show clipped highlights turning grey under a light, the first remedy is a Highlights trim in the node, and a roll-off in the key comes back as a task with RL-19's failure gallery (§12 item 5).

### 4.4 Skipping and the identity

- **Exposure 0 with every other trim and grade control at its identity** is the exact identity: no code runs and no bit changes (`docs/23` §1.3: a step at its identity is skipped). A bypassed node passes its picture; its key output still carries `m`.
- A pixel with `κ = 0` (`m = 0`, or `L = 0` as in the sky and on a surface that faces away from a hard light) gives the input's bits. **A tile whose own pixels all have `m = 0` skips the pass** and does not make the light map. A node with `m = 0` everywhere is skipped whole (`docs/23` §5.1).
- A surface that is not ready, or a photo with no depth model, is the identity (§3.7).
- No NaN: a normal of length 0 reads as `(0, 0, 1)`; `r = 0` is held to a hair's breadth before the division; black, huge and negative codes stay finite (tested, §9).

### 4.5 f64 on the CPU, f32 on the device, and the parity bound

- **CPU reference:** f64, rows split across threads, the same result for any thread count (`docs/17` D5). The light map `L` is a closed form with no sum over neighbours (the surface planes carry the only neighbourhood, and they are `mask_raster`'s), so **there is no fast method to hold against an exact one: the reference is the closed form.** The grade is the corrector's `ColorChain`, f64, unchanged.
- **Device:** the light-map kernel (`relight.wgsl`) writes one f32 plane `L` from the three surface planes, the light's numbers and the pixel's place. **It needs no decode and no encode**: the grade is the corrector's colour step, which reads `κ = m · L` as its mask. **No f16 in the map.**
- **Parity bound.** The `L` plane against the CPU's: **1e-5 absolute** (*starting*; a handful of float operations, the expected error a few 1e-7). The node's picture is held to **the corrector's own gate**: 2e-4 in LogC4 and one 10-bit code after C12 and C13 (`docs/13`, `docs/17` C10). RL-08 measures and writes the numbers into `docs/STATUS.md`; the gates stay unless the owner agrees (`AGENTS.md`).
- **Metal (K8).** The kernel's float tests are `m` and `L` at exactly 0 or 1, the Exposure trim at exactly 0, and the cone's smoothstep; fast-math re-association moves a result by rounding only. The Mac GPU CI runs the parity cases on Metal.
- **Determinism.** The surface comes from the depth map, which is deterministic (`docs/07` *depth*); the Relief cut, the face raster and the guided filter use a fixed order; the light map is closed-form. The same input, settings and version give the same bytes, and the app and `ym` write byte-identical files (hard rules 6 and 8).

### 4.6 Tiles, halos and cost

A pixel's output depends on its own pixel, its own surface plane values and its own mask. The **surface planes carry a halo**: the guided filter's, `RasterSet::halo` (about twice the radius, 0.8 % of the long edge at the fixed 0.5: 48 px on 6000 px, 70 px on 8600 px). The light map pass and the colour step have **reach 0**. A 50 MP tile of 2048 px is read as about 2100 px: no multiple of the frame is re-read, as Blur's Soft needs (`docs/33` §3.8). A tile equals the whole frame bit for bit (§9). *Later, with shadows:* the halo grows to the longest ray (§4.7).

### 4.7 What it does not do, and the road to shadows

It does not change the picture's size, colour space or dynamic range, adds no noise and never reads outside the frame. **No shadows** (§1.2). The research's road, for the milestone after this one:

1. **Occlusion on the fill (GTAO-style horizon pass).** An occlusion term on the wrap and fill contribution, from the height field: fixed slice and step offsets from a table or a pixel-indexed pattern, no temporal accumulation, a fixed loop order, a depth-aware blur of fixed radius. About 50 to 200 depth reads a pixel (arithmetic, not measured). Tile halo: the radius of the occlusion.
2. **Contact shadows.** A ray march along the light in the height field: 16 to 64 reads a pixel (arithmetic). Thickness and bias depend on scene scale, and the depth is relative, so a user depth scale (Relief again) and a thickness are needed; false shadows at silhouettes are the known failure. **Tile halo: the longest ray**, so a tile equals the frame.
3. Both are deterministic if written as fixed loops, and have CPU references and parity tests like everything else; neither is in this milestone.

## 5. Where it sits

**A corrector with a light**: a numbered node like a corrector (`docs/23`), whose mask is the key `κ = m · L` (§4.1). `kind` is `relight`.

| Property | Value |
|---|---|
| Ports | in `picture`, `key`; out `picture`, `key` (as a corrector's, `docs/23` §3.4) |
| Number, thumbnail | numbered in the plan's order; a card with a thumbnail and a number chip; the thumbnail is the picture after the node (`docs/23` §5.7) |
| Trims and grade | a corrector's `trim` and `grade` (the Light, Colour and Curve tabs); Auto reads as a manual 0 (`docs/23` §3.2). They go through the key |
| Masks | `masks` as a corrector's: the Mask tab, Invert, the key input, Show mask. They are the node's whole selection `m` |
| **Key output** | **`m`, the node's masks, as for every node** (question 3, answered ok). The node's own grade goes through `m · L`; this is only the key the node offers to other nodes, so a corrector linked to it grades through the node's masks, not through the light. The light map as a key output (`m · L`) is a later task (RL-26) |
| Bypass | a bypassed node passes its picture through; its key output still carries `m` |
| Add node | **Relight**, after Blur and before the separator: "Directional, point or spot light." Adds one node after the selected one, like Film and Blur, with the Exposure trim at +1.0 EV and the Directional light of §2.7, selects it and opens its Relight tab. Off at 64 nodes with "A photo can have up to 64 nodes." Disabled where the depth model is missing (§3.7) |
| Auto | none |
| More menu | a corrector's: Rename · Move earlier · Move later · Link picture to ▸ · Link key to ▸ · Remove link ▸ · Delete node |
| Card | a corrector's card (112 × 84 px at 100 %); the node's glyph, a small sun with rays, sits in the footer beside the mask glyph |
| Simple view | **not shown there**; the notice counts it with the others ("This photo has 2 nodes.", `docs/23` §6) |
| Name | the field `name`, default `"Relight"` (seven letters), 1 to 32 characters as a corrector's |
| Sentence name | "a Relight node": "Node 4 is a Relight node, not a corrector." (`NodeKind::with_article`, `sentence`) |
| Order in the graph | after Main and anywhere. It grades the picture it is given, through the light: **put it before Film's grain** (a light is not grainy), after Colour Uniform if the light should act on the unified colour. A node after a Relight node sees the lit picture |

**Why a corrector with a light, not a gain.** The first plan multiplied light in linear AWG4 with a Strength of its own. The Resolve way makes the light a key and leaves the grade to the corrector's own controls, which already work in the right spaces (trims in linear AWG4, the grade and the blend in LogC4, `docs/23` §1.3). The light map needs no decode or encode, so the node is cheaper than the gain was (§10).

**One node or several.** One Relight node with a Type control, as Blur: one menu entry, one settings shape, one panel; the types share everything but a direction law and a few controls. *Cutting a type* (§14) removes one value of the Type enum, one panel component and one kernel branch.

## 6. Settings

### 6.1 The format

A new value of `kind` (`docs/23` §3.2): `relight`. The node holds **a corrector's grade fields and a `light` group**, and no others; another field is an unknown field and is refused. There is **no field for the surface source** (so A can be replaced by a model without changing the format).

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `name`, `bypass`, `pos`, `masks`, `note` | as a corrector's | `"Relight"`, false, –, none, empty | |
| `trim` | `{ exposure_ev −4…4, temperature −100…100, tint −100…100 }` | `{ 1.0, 0, 0 }` | the corrector's trim (`docs/23` §3.2). **Only the Exposure default differs: +1.0 for this kind** (§2.7). A partial object is read over `{ 1.0, 0, 0 }`. **Always written**, since its default is not 0 |
| `grade` | a corrector's grade (`docs/23` §3.2) | all defaults | may be left out; **written only when it differs from its defaults**, as Colour Uniform's is. Auto reads as a manual 0 and is written as one |
| `light` | the group below | all defaults | always written |

The `light` group:

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `type` | `"directional"`, `"point"`, `"spot"` | `"directional"` | any other string is a parse error ("A Relight node has no type called “x”.") |
| `softness` | 0 to 100 | 20 | |
| `relief` | 0 to 100 | 50 | |
| `directional` | `{ azimuth_deg, elevation_deg }` | `{ 315, 45 }` | `azimuth_deg` any finite number, read modulo 360 (**not reported**); `elevation_deg` 0 to 90 |
| `point` | `{ position, height, reach }` | `{ [0.3, 0.3], 25, 60 }` | `position` `[x, y]` in the photo frame, each clamped to 0 to 1 (reported); `height`, `reach` 0 to 100 |
| `spot` | `{ position, target, height, reach, beam_deg, edge }` | `{ [0.3, 0.2], [0.6, 0.6], 25, 60, 50, 40 }` | `position`, `target` as above; `height`, `reach`, `edge` 0 to 100; `beam_deg` 10 to 120 |

Every type's group is present in a stored node, so switching type keeps the values; a partial group is read over the defaults. The numbers are in the units the panel shows, so a file written by hand reads like the panel (the core converts to long edges once, §2.2). *Names are provisional until RL-04; the unit suffixes follow the conventions of `AGENTS.md`.*

```json
{ "id": 5, "kind": "relight", "name": "Relight", "bypass": false, "pos": [3, 0],
  "trim": { "exposure_ev": 1.5, "temperature": 40, "tint": 0 },
  "light": { "type": "point", "softness": 20, "relief": 50,
    "directional": { "azimuth_deg": 315, "elevation_deg": 45 },
    "point": { "position": [0.30, 0.45], "height": 10, "reach": 40 },
    "spot": { "position": [0.3, 0.2], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "edge": 40 } },
  "masks": { "invert": false, "items": [
    { "kind": "depth", "mode": "add", "far": 0.6, "feather": 0.04, "enabled": true, "opacity": 1 } ] } }
```

(`grade` is left out: its defaults. The Depth row's field names are the mask's own, `docs/23` §3.3; the test's file uses a Radial or Linear row, which needs no depth map, for the format checks, and the device and golden tests use an analytic depth map, §9.) A graph that has the node is `docs/23` §3.1's with one more item and two more links.

### 6.2 Validation and clamping

- A value out of range is **clamped and reported** by its path (`5.light.point.position[0]`, `5.light.spot.beam_deg`, `5.trim.exposure_ev`), as `docs/23` §3.5; a value that is **not finite** is `SettingsError::NotFinite` and nothing is applied. A field of another type, a `light.type` that is not a string, a position that is not a pair of numbers or a group that is not an object is `SettingsError::Parse`.
- **Another field is refused** ("A Relight node has no field called “range”."; "strength_ev" and "color" of the first plan are such fields). The grade follows the corrector's rules (`docs/23` §3.2, §3.5).
- The rules of `docs/23` §3.5 hold: ports exist on their kind, an input port has one link, no cycles, ids are unique, **at most 64 numbered nodes** counting this one, the kind is known. A graph that holds a Relight node is refused by an older build with the unknown-kind sentence (§8).

### 6.3 Patches, Reset, Copy and Paste, undo

- **Patches** (`docs/23` §3.7): a node is added by giving its `kind` in `nodes` and removed with `remove`; its links go with it. `SettingsField` gains `light` (a partial group over what the node has) in the **nodes' group**, and the corrector's `trim` and `grade` apply to this kind as they do to Colour Uniform (a change runs the colour pass again; a `light` change also runs the light map pass; names, notes and `pos` re-run nothing). **Relief** also re-cuts the surface planes from the cached depth map (§3.7). A patch carries a partial group over what the node has. A drag on a slider is a patch per frame that folds into one undo step; a pick or a handle drag is one patch.
- **Reset** (`SettingsPatch::reset_node_in`): `light`, `trim` (Exposure at +1.0) and `grade` to the defaults; name, bypass, masks and links stay.
- **Copy settings and Paste** carry the node like any node, in the whole graph (`docs/23` §3.8). Undo diffs per node.
- **Resolved settings, XMP and DNG.** The node has no Auto, so it is in `ResolvedSettings.settings` as it is; `ym:Settings` holds it and **the DNG bakes it into the pixels** like every node (`docs/09`).
- **The JSON Schema** (`crates/ym-core/schema/settings.schema.json`) gains `relight_node` (with `relight_light`, `relight_type`, `relight_directional`, `relight_point`, `relight_spot`; the trim and grade are the corrector's definitions). **Its descriptions are product text** (the Agent Grade catalogue is generated from them, §6.6): the unit and meaning of every field in plain words.
- The wire types gain `NodeKind::Relight` and `NodeItem::RelightNode`; `bindings.ts` is regenerated and the field-name test compares them.

### 6.4 Presets and albums

- **Presets** (`docs/30` §2). A preset's **`nodes` group** holds every node other than the Input, Main and the Output, so Relight nodes are in it with no change to the groups: the node, its light, trim, grade and masks apply like the other nodes of the group (the grade part by a corrector's rules). A Point's or Spot's position and a Spot's target are points of one photo's frame, so a preset carries them as a Radial's centre is carried; a preset's People, Subject or Depth row is **worked out again** on the target photo. **The surface is of the photo and is not in a preset.** The table text of §2 gains "Relight nodes" (RL-13).
- **Albums** (`docs/31`). An album holds the photo's whole settings graph as stored, so the node travels in `settings` with no change to the file (version 1 stays). **The surface map is not saved**: it is made again when the album is opened and the photo shown. An older build refuses an album with the node with "This album was made by a newer version of Yellowmoon. Update to open it."
- **Older documents** have no such node and read as they did.

### 6.5 `ym`

- **No new flag.** A graph with the node goes through `--settings`; **the example of §6.1 with a Radial row** is `docs/10`'s example file and the docs test reads and validates it (`crates/ym-cli/tests/docs.rs`).
- **The help.** The closing paragraph of `ym render --help` names the kind ("… Blur nodes, Relight nodes, mixers …"; `docs/10` quotes it word for word and the snapshot changes with it).
- **Examples in `docs/10`:** "Add light from the left to a portrait" (Relight with a People row; Mac) and "Light a wall with a lamp" (Point with a Depth row).
- **`ym` waits for the depth map** (it needs the weights next to it; they ship). A file that breaks a rule is a usage error (exit 2) with the rule's sentence after "The settings file can't be used:". `ym render --json` and `ym info --json` print the node as the document holds it. The depth model's absence is the `error.kind` of §3.7.
- **Version.** `ym --version`, `ym doctor` and `ym info` print the new pipeline version from RL-21 (§8).

### 6.6 Agent Grade

`docs/35` §2.2 allows **every numbered kind** in the agent's inner graph, so the generated catalogue would offer Relight the day it lands, and `docs/35` §1.3 says "the agent must not reshape light on people; it waits for that node". **The owner's answer (2026-12-08): "Not until we develop the node."** The agent does not get Relight now, and the owner decides once the node is built (RL-H3): the kind is added to the exclusions of §2.2 beside `agent_grade` and the kinds the machine cannot render (RL-18), with a test that the catalogue does not list it. Reasons: the surface quality on faces is unmeasured; a light changes a person's face in a way a colour grade does not; and the match-gap work found light a harder gap than colour (`research/rg-agent-2026-12-01.md`). **The schema's descriptions are still written as product text** (§6.3) so that unlocking the node is one line, after the owner has seen Relight on real photos (RL-H3). If the owner later says yes, a task then writes the catalogue's additions (units: the Exposure trim in stops, position in the photo frame, Height and Reach as shares of the long edge; an `effects.json` row and a hue-map row from the calibration tool) and `docs/35` §1.3 changes.

## 7. Rendering

- **The plan** (`docs/23` §5.2). The node is a step with a picture input, a key input and a key output: **a corrector's colour step whose mask plane is `κ = m · L`**. `StepKind` gains `Relight` (`ym_color::schedule`, `pipeline::schedule::step_kind`; their exhaustive matches fail to compile without it), declared **per-pixel with a reach of 0 in the picture and the surface planes' halo** (§4.6), reading the earlier pictures and the node's mask plane. The light map `L` is made before the colour pass by the node's own passes (Blur's scaffold, `docs/23` §5.4, `docs/33` §6) and multiplied into the node's mask plane. **Recommended: the node has no picture of its own**: one plane, `κ`, reaches the colour kernel in the place of a mask plane, so the colour kernel gains no binding (it has 8 storage buffers and 1 uniform, `docs/17` K3) and the identity with a corrector (§4.1) holds by construction. RL-07 counts the bindings, confirms the route (the plane in the mask's place; or, if it cannot be carried, the node's own picture on Blur's route) and records the decision. A step at its identity (§4.4) is skipped. The key output is `m`, bypassed or not.
- **The passes of a tile.** (1) The node's mask `m`, from the plan compiled to the node's `m` stop. (2) The three surface planes at the render's grid (the raster pass: sample, refine, rebuild `nz`), from the planes of the photo's surface map, **kept across renders under the surface key and the render's size**. (3) The light map pass: one kernel, the type chosen by a uniform, writes `L`; the plane `κ = m · L` follows. (4) The node's colour step, a corrector's, with `κ` for its mask. **No new binding is added to the colour kernel.**
- **The CPU reference** is `ColorChain::run_nodes` calling `ym_color::relight::light_map` (f64) and then the corrector's step with `κ`; then the node's key.
- **Show mask, Show surface map, Show light.** Three `mask_view` styles of the node (§2.5). The Show mask stop does not run the light map; Show surface map ends the plan at the surface planes and Show light at `κ`.
- **Thumbnails, histogram, scatter, pixel readout.** The thumbnail is the picture after the node; the histogram and scatter in the Light, Colour and Curve tabs read the picture at the grade's input, as a corrector's; `signal_source` answers an `at` that names the node as it does a corrector's.
- **Dead nodes** are dimmed like a dead corrector and not run when the Output does not need them. **A Relight node on a photo with no depth model** is the identity and its photo cannot be exported (§3.7).
- **The scheduler** (`docs/23` §5.12) reads the step's reach (the surface planes' halo, a scalar in output pixels at the render's scale) and grows every tile by it, cut to the frame.

## 8. `PIPELINE_VERSION`

**A new node kind takes the next minor step** (the rule `docs/13` and `docs/23` set when a node kind lands: 0.10.0 Film, 0.11.0 mixers, 0.12.0 Face Refinement, 0.13.0 Colour Uniform, 0.14.0 Blur, and 0.18.0 for the Reference Grade container; `docs/01` *pipeline_version*): an older build refuses a graph with a kind it does not know, so a file that holds a Relight node must say it needs a newer build. **The step is set when the node is built, and the release number is asked of the owner then** (the owner, 2026-12-08: "Ask me release number when we build it"): RL-21 asks, and takes the next free minor number above whatever `crates/ym-core/src/version.rs` holds on `main` when it merges (0.18.1 today). It is written to `ym:PipelineVersion`, `ym --version`, `ym doctor`, `ym info` and an album's `written_by`.

- **No existing graph changes by a bit** (§4.4: a node that is not there runs nothing), so **no golden entry moves and `golden check` stays as it was on the current entries** (72 of 72 at AG-04; the number is counted when RL-21 runs). Only the written version string changes for an existing file. The new golden entries (§9) are new and pin the new maths from this version.
- **A change of the surface rules** (the constants of §3.2, a model, the face prior) changes pixels of photos that have a Relight node and no others: it is a **patch step**, as 0.18.1 was for the Object masks, and `SURFACE_RULES_VERSION` moves with it.

## 9. Tests

Every gate must pass in CI (or the named job) before its task is done. **A failed gate is reported, never loosened** (`AGENTS.md`). Numbers marked *starting* are first bounds that the named task measures and writes into `docs/STATUS.md`. Tests that need a depth map use **an analytic one** supplied by the test double (`DepthModel::fake`, `YELLOWMOON_TEST_DEPTH`): a plane, a hemisphere, a ramp and a step, so the golden pictures pin **our maths**, not the network (the network has its own parity gates in `ym_ml::depth`).

| Area | Test | Gate | Task |
|---|---|---|---|
| Format and rules | the fields, defaults and clamping (the trim's Exposure default +1.0, a missing `trim` reading +1.0, the grade's Auto reading as a manual 0; `position`, `target`, `beam_deg`, `elevation_deg`; `azimuth_deg` read modulo 360 and not reported), a value that is not finite, an unknown field and its text, an unknown `type`, a partial group, the 64-node limit counting the node, the schema, the written order | every refusal is atomic and has its plain text | RL-04 |
| Patches | add and remove; the group patches and their reports; a pick as one patch; Reset; copy and paste of a graph with the node; undo | tested | RL-04 |
| Surface (CPU, A) | a plane gives `N = (0, 0, 1)`; a hemisphere's normals against the analytic ones (mean angular error *starting* 3°); the sky is `d_n = 0` and unlit; Relief 0 is flat; the cut is deterministic (repeat, 1, 3 and 4 threads); `nz > 0` and unit length after the guided filter; no NaN on a flat map, a one-value map, huge and negative values | as stated | RL-05 |
| Key and law (on the oracle) | **Exposure 0 with the grade at its identity: the input's bits**; `m = 0` at every pixel, and `L = 0` (the sky): the input's bits; a bypassed node; **a node whose light map is 1 everywhere (a flat normal under a Directional light at 90° elevation, Softness 0) equals a corrector with the same trim, grade and masks, bit for bit**; **+1 EV through a key of 1 is exactly 2.0 in linear light** and −1 EV exactly 0.5 (1e-12); a key of 0.5 gives the corrector's blend `in + 0.5 (G − in)` exactly, and half a stop in the log range; Temperature and Tint through a key of 1 equal the corrector's trim; the grade's other controls (Contrast, Saturation, a curve) through a key equal a corrector's with the mask `κ`; a flat normal under a Directional light gives the same key everywhere; mirror symmetry; a ramp of `m` and of `L` is continuous; **the `κ` plane is the same for any trim, grade and input exposure** (it depends on the surface, the light and the masks only); no NaN on black, huge, negative and subnormal codes | as stated | RL-06 |
| Light types | Directional against hand-computed values at five normals; Point's falloff window at 0, `R/2` and `R`; Spot's cone at the axis, at the inner and outer angles and outside; Height 0 and 100; Edge 0 is a continuous edge; the light ball's picture against the node's own maths | 1e-12 | RL-06, RL-08 to RL-10 |
| No roll-off | the key has no term that depends on the picture: the same `κ` plane over two different inputs of the same surface; a clipped highlight is moved by a positive Exposure exactly as a corrector's Exposure trim moves it (the Highlights trim is the remedy, §4.3) | 1e-12 | RL-06 |
| Existing graphs | every golden entry and settings fixture, the CLI's and the app's parity tests, the device suites | **byte-identical**; `golden check` unchanged on the current entries; only the written version moves, in RL-21 | RL-07, RL-21 |
| Plan and random graphs | the node in the plan with correctors, Film, Colour Uniform and Blur nodes, live and dead; numbering; `crates/ym-core/tests/any_graph.rs` draws `relight` from `NodeKind::ALL` with each type and masks, and asserts that the kind appeared; **a photo with a Relight node and a Depth row makes one depth map** | CPU: tiles of 97, 160 and 256 px on 1, 3 and 4 threads bit for bit; device: not refused, within the CPU bounds, exports byte for byte across tile sizes | RL-07, RL-08 |
| **Tile seams** | a tile with its halo equals the whole frame bit for bit, at tiles of 97, 160 and 256 px, with the guided filter's halo, on a hemisphere and on a step | bit for bit | RL-07 |
| Analysis once | a drag of a light, of the Exposure trim, of Temperature or of Softness makes **no** new depth map and **no** new surface, and a drag of the trims or the grade makes **no** new light map (counted); a change of Relief re-cuts the surface and runs no network; the Input's exposure makes a new map, and the old one is used meanwhile; a viewer never waits; an export makes its own | counted | RL-07 |
| Faces | a mesh on a synthetic face: the blend, the 0.8 cap, the eyes and mouth reduction; no face found and models missing: the depth normals alone, no error | tested | RL-11 |
| Device parity | lavapipe: each type, small and large `Reach`, a bright light among dark pixels, a mask edge, the sky, the picture's edge and corner, a node after a node; the Mac GPU CI (Metal, fast-math) the same cases | the `L` plane within **1e-5** absolute (*starting*, expected a few 1e-7) and the node's picture within the corrector's gate (**2e-4 in LogC4** and one 10-bit code after C12 and C13); identity cases exact | RL-08 to RL-10 |
| Golden images | new entries of the synthetic set with the node on: **relight-directional**, **relight-point**, **relight-spot** (an analytic hemisphere and plane; each rendered by `ym` on the CPU and pinned in `expected.json`); the device checked on the GPU subset; the entries are new so no hash moves. Each type's entry is part of its task | `golden check` counts the new entries; device within the golden gates | RL-08 to RL-10 |
| App against `ym` | the example of §6.1 and one with a Spot: JPEG, TIFF 16, PNG 16 and DNG | byte-identical, CPU and device | RL-12 |
| Presets and albums | a preset with the node holds it in `nodes` and applies it elsewhere; an album with the node round-trips and an older build's refusal is the album's; the field test (`docs/30` §14); **no surface map in any file** | tested | RL-13 |
| CLI | the example read and validated, the help's closing paragraph, the unknown-field and unknown-type sentences, the missing-model error | fails on any difference | RL-04, RL-12 |
| Agent Grade | the catalogue does not list `relight`; the schema's descriptions are present and plain | tested | RL-18 |
| Interface | unit tests: `graphOps` (add after the selected node, delete, reorder, the 64-node limit), the Type control and the per-type panels, the tabs (Relight · Light · Colour · Curve · Mask, ⌘1 to ⌘5) and the Exposure row's reset at +1.0, the light ball (drag, keys), the handles' patches (pick, drag, reset: one undo step each), the views' exclusivity; Playwright against the mock: the menu, switching type and back (values kept), the sliders, Pick position and Esc, Show surface map and Show light, Reset, Copy and Paste, the keyboard path; the glass audit and a11y; reference screenshots (`design/screenshots-c2/photos-relight-*.png`) | green; the owner sees the screenshots before they are committed | RL-14 to RL-17, RL-20 |
| **Evaluation on real light** (the shading law and the surface) | **MIT Multi-Illumination** (CC-BY; §9.1) | numbers reported; thresholds set from the first run and agreed with the owner | RL-02, RL-19 |
| Contact sheets and the failure gallery | §9.2 | looked at by the owner | RL-19, RL-H3 |
| Speed (on a Mac) | §10 | the node view's 100 ms; the budgets of §10 (*starting*) | RL-21, M0-H4 |
| Licences | `cargo deny check` and the npm licence check; the evaluation data's licences recorded in `docs/validation-data.md` | pass; no new dependency under source A | RL-04 to RL-17 |

### 9.1 The shading law on real photographs (MIT Multi-Illumination)

The dataset has more than a thousand real interiors, each lit by a flash in **25 directions**, with "All data licensed under CC-BY" on the dataset page (the MIT repository record lists CC BY-NC-SA for the paper; **the dataset page's licence is recorded, and the discrepancy is noted in `docs/validation-data.md`**). The derived albedo and shading labels (MID Intrinsics) are non-commercial and research-only and are **not used**. A script `tools/fetch/multi-illumination.sh` downloads the test split (the JPEG set is about 190 MB; EXR 1.5 GB if needed) into `testdata/multi-illumination/` with SHA-256 checks, like the other `tools/fetch` scripts; **nothing is committed**.

**The test uses a pair of images of one scene, a base lighting and a target lighting, and fits the shading law.** After decoding to linear light, over pixels that are neither dark nor clipped in both images:

- the **target** is `e(p) = log2(I_target / I_base)` (it cancels the albedo);
- the **prediction** is `a + s · L(p; φ, ε)`: the stops the node's own oracle gives for a Directional light of azimuth `φ` and elevation `ε` with **the Exposure trim at `s` through the key** (the oracle is run and the log2 of its output over its input is read, not a formula; in the pixels the test keeps, neither dark nor clipped, that is `s · L`, §4.1), with an offset `a` for the exposure that differs between the frames;
- the **oracle fit** searches a fixed grid (azimuth every 15°, elevation 10° to 80° in steps of 10°; `s` and `a` by least squares at each point) and reports the best, because the true flash geometry is not verified; it gives an honest ceiling for the method, not a score for one guessed direction.

**Metrics.** The RMSE of the residual in stops; and the **skill** `1 − RMSE_method / RMSE_ramp`, against the **ramp baseline**: the best `a + b x + c y` (what a Linear mask and an Exposure trim can do without any surface). If the node with normals cannot beat the ramp, it adds nothing a mask does not. Also the **flat baseline** (`N = (0, 0, 1)`). PSNR and SSIM on tone-mapped luminance and LPIPS on sRGB crops are secondary, and LPIPS is test tooling only. **No published figures for ratio-image relighting on this set exist** (research report), so the thresholds are set from the first run and agreed with the owner. MID is indoors, with no usable faces.

### 9.2 Contact sheets and the failure gallery (qualitative)

A fixed set of 20 to 30 permissively licensed photos from `docs/test-photo-sources.md` (portraits, landscapes, streets, interiors, night), each rendered with **Directional at five azimuths and two Exposure trims (+1 and −1 EV)**, a Point and a Spot, identical settings. The owner looks at them (RL-H3) and, from RL-02, does the **blind A/B** between normal sources. **The failure gallery** shows what goes wrong, on purpose: hair, glasses, glossy objects, thin structures, back-lit subjects, clipped highlights, ISO 12800 noise, mirrors and glass, a flat scene. Pictures of this kind are local: **no photograph and no result file is committed** unless its licence allows (the pictures that the mock-ups show are synthetic, §13). **Research-only public sets** (for example for faces) are used for local evaluation only and are never committed, as OM-01 did.

## 10. Speed

`docs/23` §5.9 asks for a slider move in the fit view with 8 nodes within 100 ms. A fit view is about 2 megapixels. **Starting budgets**, to be measured by the tasks named; a lavapipe figure is not a Mac figure and is reported as such. **No Apple-silicon figure exists** (M0-H4).

| Per megapixel of the picture | Budget | Where the cost is |
|---|---|---|
| **The light map pass on the device** (three plane reads, the mask plane read, the map, one plane written; no decode or encode) | ≤ 0.10 ms | memory traffic; the maths is a handful of operations. **The node's colour step costs what a corrector's does** (`docs/17`), on top |
| The refined surface planes (sample, guided filter on three planes, rebuild), **once per render size**, cached | ≤ 1.0 ms | the guided filter is 6 to 10 box filters a plane; a Depth plane's cost is at most about 0.3 ms per megapixel (`docs/33` §9), three planes about three times that |
| The surface on the grid (§3.2, §3.4), CPU, per photo | ≤ 60 ms | 0.4 MP, f64: smoothing, differences, the face raster |
| The depth map | an estimate of 2 to 2.5 s on four Linux cores; **no Apple-silicon timing** | once per photo, in the background; shared with Depth rows |
| CPU reference (`ym --cpu`, the fallback), *starting* | light map ≤ 40 ms; refined planes ≤ 500 ms; per megapixel per core | f64 |

- **A drag of a light** at the fit view costs the light map pass and the node's colour step: about 0.2 ms for the map plus the node's mask plane (about 0.1 ms per megapixel, `docs/33` §9), a corrector's step and the transfers. **A drag of the Exposure trim or any grade control** costs the colour step only. A **second Relight node** on the same photo costs one more light map pass and **no** analysis and no new refined planes (the surface is keyed on the photo, not the node, except Relief). **A Relief drag** re-cuts the grid (about 60 ms) and re-refines (once per render size): it is slower than a light drag and still interactive at the fit view.
- **A 50 MP export:** the refined planes cost about 50 ms of device time and the light map pass about 5 ms, plus the colour step as a corrector's and the transfers, **under a second** and with no halo multiple (§4.6); the depth map is the one slow piece, made once. **On the CPU fallback** about 25 core-seconds for the refined planes (3 s on 8 cores) and 2 core-seconds for the light map (0.25 s on 8), *starting*, plus the colour step.
- Memory: three u16 planes at the grid (about 2.4 MB), three f32 planes and the light map plane over a tile; no new binding.
- **The first light on a photo waits for the depth map** (seconds). It is the one visible cost of "analyse once"; the head says "Finding surfaces…" and a Depth row's "Finding…" spinner is the model.

## 11. Questions for the owner (RL-H1), each with a recommended default

**Answered 2026-12-08** (the owner: "1. Not training a depth map, bench and then decide 2. Resolve way 3. Ok 4. Yes 5. No 6. Ok 7. Yes 8. Yes 9. Yes 10. No 11. Yes 12. Not until we develop the node 13. Ask me release number when we build it 14. Yes 15. Ok"). **Taken as recommended:** 3 (the key output stays `m`), 4 (all three types), 5 (no specular), 6 (no shadows or occlusion yet), 7 (one light per node), 8 (Temperature and Tint, now literally the corrector's trims), 9 (both views), 10 (no Flatten shading), 11 (the Face Mesh prior), 14 (a new node lights at once), 15 (the sky is not lit). **Changed:** **1**: option C is dropped (nothing is trained); RL-02 benches A against B and the owner then decides between them (§3.3). **2**: the Resolve way instead of the recommended gain: the light map is the node's key and the node's own grade goes through it (§4.1). **12**: Agent Grade does not get Relight now, as recommended, but the owner decides once the node is built, not after a first release (§6.6). **13**: no release is named; the number and the `PIPELINE_VERSION` step are set when the node is built, after asking the owner (§8, RL-21).

**Readings, so the owner can correct them.** (a) **2, "Resolve way"**, is read as: Resolve grades through the alpha its Relight effect writes, in the same node, so here the node's own grade (the corrector's controls) goes through the light map it makes, in the same node. If the owner meant a node that only outputs a matte, §4.1's note says what changes (the key output carries `m · L`, the grade goes). (b) **1, "Not training a depth map"**, is read as no training of any kind, so RL-C1 to RL-C3 (a normal head on depth features, the only option that trains) are dropped; RL-B1 stays conditional on the owner's choice of B. (c) **14, "Yes"**, is read as the recommended default carried over to the new law: the Exposure trim starts at +1.0 EV for this kind only, with a Directional light from the upper left (315°, 45°). (d) **3, "Ok"**, is read as: the key output stays `m` for now, while the node's own grade already goes through `m · L`; RL-26 stays a later task. (e) **12** is read as "not now, ask again when the node is built" and the owner's decision is a line in RL-H3.

**Still open:** the choice of A or B after RL-02; the mock-ups (RL-H2); a look on real photos (RL-H3, with the Agent Grade question); the release number (RL-21).

The table below is **the questions as they were asked on 2026-12-07**, the first law (the gain) in question 2 included; §4 is what stands.

| # | Question | Recommended default | Why, and what changes if the answer differs |
|---|---|---|---|
| 1 | **Where do the surfaces come from?** (A) derived from the shipped depth map, with Face Mesh on faces and no new weights; (B) MoGe-2 ViT-S normal (35 M parameters, MIT card, trained on 24 datasets described as "publicly available for academic use"); (C) our own small normal head on frozen Depth Anything V2-Small features, trained on CC0 renders (an estimated 2 to 8 USD of Modal L4 time, unmeasured; any spend needs your permission, the account's hard limit is 30 USD) | **A first, and ship it. RL-02 benches A against B locally, evaluation-only, and you decide then: stay on A, port B (RL-B1), or train C (RL-C1 to RL-C3)** *(answered: C dropped; bench A against B and decide)* | §3.3. A costs nothing and has no licence question, and quality is unmeasured. B is the same kind of decision as Depth Anything V2-Small (Apache-2.0 weights over Hypersim and Virtual KITTI 2 data) and SAM 2.1 (SA-1B), so it is **your decision, not an automatic no**; the authors' written answer would help. C is clean but the likelier cost is rendering. Whatever you choose, the node's format does not change (§6.1) |
| 2 | **The composite law, and who owns Strength and colour.** (a) `out = X · 2^(m s L c h)`, symmetric in stops; (b) `out = X · (1 + (2^s − 1) L c)`, the physical "add a coloured light" form (negative values clamp at 0); (c) Resolve's way: the node outputs a light matte (its alpha) and **you grade through it** with another node | **(a), and the node applies its own Strength and colour** | (a) is the Exposure trim's mental model (+1 EV is one stop at the brightest), composes in stops between two nodes, cannot go negative and gives negative Strength for free; it differs from (b) by about 6 % at half light (1.41 against 1.5). (b) is closer to physics for added coloured light and breaks for strong shade with a warm colour. (c) needs the person to build a second grade to see anything, which Resolve accepts because it already has the Color page's tools; Yellowmoon's correctors each do their own work, so one step fits better. **If (c):** the node's key output carries `m · L` and Strength and colour go. See question 3 for the cheap half of (c) |
| 3 | **Light map as the node's key output** (so a corrector downstream can grade through it, Resolve's way, in addition to the node's own light) | **No, later.** The key output stays `m` for every kind | one rule for every node. It is a small task later (RL-26) if you want it; a link from the key output already exists in the graph |
| 4 | **Which light types are in the first release** | **All three: Directional, Point, Spot** | they are Resolve's three; Point and Spot share their kernel (Spot adds a cone and a target handle). Each is its own task (RL-08 to RL-10) so a type can be cut |
| 5 | **Specular (gloss) in the first release** | **No** | with no per-pixel material estimate it puts highlights on matte cloth; Resolve's Glossiness is the only precedent. A later, masked "sheen" (RL-24) is the honest form |
| 6 | **Shadows and occlusion** | **Not in the first release.** A second milestone: occlusion on the fill first, then contact shadows | Resolve ships without shadows and says so; occlusion needs a halo, a fixed pattern and parity work (§4.7). The first release is useful without it |
| 7 | **One light per node, or up to three** (Photoshop's Relight layer has three) | **One light per node** | more lights are more nodes: each has its own masks and colour, and costs one light pass and no analysis (§3.7), so there is no speed reason for three. Three in a node triples the panel and the schema |
| 8 | **The colour control** | **Temperature and Tint, −100 to +100, as every node's trims; white by default** | an existing pattern, no new colour code (§2.3). *Alternatives:* Kelvin (2000 to 11000 K) and Tint as the Input has them (needs a conversion for a light, not a white balance); a colour picker (a new component) |
| 9 | **Show surface map and Show light** | **Both, in the node's own View card** | you cannot judge the light without seeing the surface it falls on; they cost two `mask_view` styles and no new device code beyond the plan's stops. If cut, the panel loses its View card |
| 10 | **A "Flatten shading" control** (an edge-aware retinex that reduces the existing shading) | **Not in the first release** | a negative Exposure trim (shade) is the honest tool; a flattener halos at edges unless it is edge-aware, and sells a "remove the light" it cannot do. A later idea (RL-25) |
| 11 | **Face Mesh normals on faces** | **Yes, as its own task (RL-11)** | depth maps are poor on faces and faces are where relighting is seen first; it is a prior and can be cut without touching the rest. It also keeps light off the eyes and the mouth |
| 12 | **Does Agent Grade get Relight** | **No in the first release** | §6.6: faces unmeasured, a light changes a face, and the agent's rule "do not reshape light on people" (`docs/35` §1.3) stands. One line unlocks it after you have seen real photos (RL-H3) |
| 13 | **Which release** | **The next release, with source A**; a model (B or C) would be a later release | the node is useful at A's quality only if RL-02 and RL-H3 say so; you may prefer a beta first, as 0.2.4-beta and 0.2.5-beta were. *(Answered: the release number is asked when the node is built.)* |
| 14 | **A new node's strength** | **Acts at once: Directional from the upper left at +1 EV** | as Blur and Film (§2.7). *Alternative:* Exposure trim 0 on add, as a corrector |
| 15 | **The sky is not lit** (the depth map's far end gets no light) | **Yes** | §3.5; a flat fixed normal would lift every sky evenly. *Alternative:* a "Light the sky" switch (later) |

**Recommended answers in one line each.** 1 A first, bench, then decide · 2 exponent law, node applies its own Strength and colour *(the answer was the Resolve way, §4.1)* · 3 key output stays `m` · 4 all three types · 5 no specular · 6 no shadows yet · 7 one light per node · 8 Temperature and Tint · 9 both views · 10 no Flatten shading yet · 11 Face Mesh prior, yes · 12 not for the agent yet · 13 the next release *(asked when built)* · 14 acts at once · 15 sky unlit.

## 12. Decisions made while writing the spec

The simplest readings where the request was silent. The owner's answers go in §11 once they are in; these are ours.

| # | Decision | Reason |
|---|---|---|
| 1 | **The node is named Relight, `kind` `relight`, in the Light tab's colour, after Blur in the Add node menu** | the owner's word; Light tab is the light's home (`docs/11`) |
| 2 | **A corrector with a light: the node's grade goes through the key `m · L`, the corrector's blend in LogC4** (§4.1, §5, §7) *(replaced 2026-12-08; the first plan was a gain in linear AWG4)* | the owner's "Resolve way"; the corrector's controls already work in the right spaces and the blend is the one mix every node has |
| 3 | **Strength is the Exposure trim, −4 to +4 EV, +1.0 on a new node** (§2.3, §2.7) *(replaced 2026-12-08)* | the corrector's own range and unit; negative is "shade"; there is no Strength control of the node's own |
| 4 | **The key blends in LogC4, as the corrector does** (§4.1) *(replaced 2026-12-08)* | where LogC4 is near a pure log the blend is a gain in stops (`κ` stops for a +1 EV trim); in deep shadows it is a mix in code space, a little less than a true gain. RL-06 measures the difference from a true gain |
| 5 | **No highlight roll-off in the key** (§4.3) *(replaced 2026-12-08)* | the key must not depend on the picture (Show light shows what the grade goes through), the grade is no longer a gain, and the node has Highlights, White and the curve. RL-19's failure gallery may bring a roll-off back as a task |
| 6 | **Light colour is the corrector's Temperature and Tint trims, as they are** (§2.3) *(replaced 2026-12-08)* | no new colour code and no new control; colour may change brightness slightly, as the trim does (item 32) |
| 7 | **One shared control, Relief, scales both normals from depth and the lights' distances** | the depth map is relative: the one scale that is not known has to be set somewhere. **RL-02 and RL-19 decide whether it stays**; with a normal model (B) it would only affect Point and Spot, and may then become a fixed constant |
| 8 | **The surface is the three planes `nx`, `ny`, `d_n`; `nz` is rebuilt** (§3.2, §3.6) | three u16 planes, the raster pass's own format; a refined vector can never be longer than 1 |
| 9 | **The surface is refined by the raster pass's guided filter with Refine edges fixed at 0.5** (§3.6) | reuse of tested CPU and device code; the log guide is invariant to the Input's exposure |
| 10 | **The surface is made from the depth map and adds no worker; one map per photo serves Depth rows and Relight nodes** (§3.7) | no second model run, no second state machine |
| 11 | **The viewer renders the node as the identity until the surface exists; the previous map of the same photo is used meanwhile; an export makes its own** (§3.7) | the Depth mask's own rules |
| 12 | **The sky is unlit; "Light the sky" is a later switch** (§3.5) | a flat normal would lift every sky evenly |
| 13 | **The window falloff `(1 − (r/R)²)₊²`, not the inverse square** (§4.2) | a relative depth gives no metric distance, and a finite reach stops a Point light from lighting the whole picture |
| 14 | **Height is a slider, Position a handle** (§2.4) | a depth handle cannot be shown on a flat photo and is hard to read; a slider is accessible |
| 15 | **The Directional light is set by a light ball in the panel plus Azimuth and Elevation sliders; no handle on the photo** (§2.4) | our own design; one place, keyboard-operable |
| 16 | **Azimuth is clockwise from the top (0° top, 90° right)** | a clock's reading; every photographer knows "from the upper left" |
| 17 | **Eyes and the mouth interior take at most 20 % of the light** (§3.4) | the whites of the eyes and teeth are brightened by a fill and look wrong; it is a constant, not a control |
| 18 | **There is no field for the surface source** (§6.1) | the node's format survives a change from A to a model |
| 19 | **The Agent Grade catalogue excludes the kind** (§6.6) | the generated catalogue would otherwise offer it automatically |
| 20 | **The depth map's key is the surface's key, so the Input's exposure drag re-makes the map** (§3.7) | existing Depth behaviour; making the key independent of exposure is a possible later improvement (the network is roughly exposure-robust, unmeasured) |
| 21 | **A guide-variance fade to the flat normal (hair) and a depth-edge fade of the light are not in the base** (§3.6) | the failure gallery decides whether they are needed |
| 22 | **No intrinsic decomposition, no albedo estimate** | the models that exist are academic-only or OpenRAIL (research report); shade is the honest tool |
| 23 | **Relight's evaluation data are CC-BY or local-only** (§9) | `docs/14`; research-only sets never enter the repository |
| 24 | **Resolve's UI art, text and ranges are not copied; its manual gives labels but no ranges or defaults** (§1.1) | our design is original; the manual states no numbers, so every range here is ours |
| 25 | **"Resolve way" is read as: the node's own grade goes through the light map it makes, in the same node** (§1.1, §4.1) | Resolve grades through the alpha its Relight effect writes; the owner's answer was two words, so the reading is ours and is flagged in §11 |
| 26 | **The key is `κ = m · L`, and `L` is a pure light map in 0 to 1** (§4.1, §4.2) | the grade, not the light map, carries strength and colour; Show light shows `κ`, Show mask shows `m` |
| 27 | **The Exposure trim's default is +1.0 EV for this kind only: a field left out reads +1.0, and Reset (the head's, the Exposure row's and card's) puts +1.0 back** (§2.7, §6.1) | the owner's "Yes" on a node that lights at once; Reset to a state where the node does nothing would read as breaking it. A hand-written node that wants no light writes 0 |
| 28 | **The format is a corrector's `trim` and `grade` plus a `light` group; `trim` is always written, `grade` only when it differs** (§6.1) | `trim` has a default that is not 0, so it is stated; `grade` follows Colour Uniform's rule so a node that uses none reads small |
| 29 | **Tabs are Relight · Light · Colour · Curve · Mask, ⌘1 to ⌘5; the Relight tab leads, in the Light tab's colour** (§2.8) | a corrector's tabs plus ours, as Colour Uniform's Compress; the colour is for the mock-ups to judge |
| 30 | **The Relight tab's Light card says where strength and colour went** (§2.3, §2.8) | the strength moved to another tab; a person who adds the node and looks for it should be told |
| 31 | **The node's key output stays `m`; its own grade goes through `m · L`** (§5) | the owner's "Ok" on question 3; RL-26 offers `m · L` to other nodes later |
| 32 | **The light's colour is not scaled to a luma of 1** (§2.3) | the node uses the corrector's trim as it is; scaling was our own addition to a gain law that is gone |
| 33 | **A node at its identity does not start the depth worker unless a view is on** (§3.7) | a node that does nothing needs no map |
| 34 | **The release number and the `PIPELINE_VERSION` step are asked of the owner when the node is built** (§8, RL-21) | the owner: "Ask me release number when we build it" |
| 35 | **Option C (our own normal head) is dropped, and RL-02 estimates no cost for it** (§3.3) | the owner: "Not training a depth map, bench and then decide" |
| 36 | **The parity bound is on the `L` plane (1e-5, *starting*); the picture's is the corrector's gate** (§4.5) | the light map is now a plane; the colour step is the corrector's |
| 37 | **RL-05 and the tasks after it wait for the owner's choice of A or B; RL-04 and RL-06 do not** (§3.3, §14) | the surface source decides RL-05's work; the format and the light maths do not depend on it |
| 38 | **The node is a corrector step whose mask plane is `m · L`, with no picture of its own; RL-07 confirms the route** (§7) | no new binding in the colour kernel and the identity with a corrector holds by construction |

## 13. Mock-ups

`design/relight/` (RL-03, done): pages at 1440 × 900 built from the app's DOM and CSS, as `design/blur/` and `design/colour-uniform/`, shot at 2× to JPEGs. The pictures are **synthetic** (no photograph, nobody's likeness): a drawn head and shoulders with a wall and a lamp, and an architectural street, with **known surfaces** (the shapes' own normals and heights), the light maths of §4 applied by the numpy sketch `html/relight_ref.py`. The pages: `01` Directional (the light ball, Azimuth and Elevation, and the Light card's line "Strength and colour are in the Light and Colour tabs.", which points to the corrector's trims, §2.3) · `02` Point (the source handle and its Reach ring on the photo, Height) · `03` Spot (source, target, cone) · `04` the Mask tab with a People row and a Depth row · `05` Show surface map · `06` Show light · `07` the Add node menu with Relight · `08` the simple view (the existing notice) · `09` Exposure trim +1 and −1 EV (shade) with the same light · `09b` the Relight, Light and Colour tabs of the node (the Exposure trim as the strength, Temperature as the colour) · `10` the failure sheet (hair edge, glasses, sky) · `states` (card states, the light ball in seven states, panel states, the "Finding surfaces…" and "Can't be made" lines, every tooltip's copy). `mockup-notes.md` lists what the drawings decided and found, and the questions for the owner. They are reviewed by the owner (RL-H2).

## 14. Tasks

Task format of `docs/15`, milestone RL. The work goes on its own branch, one reviewed commit per task with its checks green (`cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `npm test`, `npm run build`). Every task that changes what `ym` does or prints updates `docs/10` and the help in the same commit. The tasks are listed with their *Done when* in `docs/15` (milestone RL: **RL-01** to **RL-21**, the later ones **RL-22** to **RL-26**, the conditional **RL-B1**, **RL-C1** to **RL-C3** (dropped by the owner, 2026-12-08), and **[HUMAN] RL-H1**, **RL-H2**, **RL-H3**).

**The structure.** The **shared framework** is built once: RL-04 (the format, with the corrector's trim and grade), RL-05 (the surface from depth), RL-06 (the light map and the key, and its oracle), RL-07 (the plan, the surface cache and the CPU run), the device scaffold inside RL-08, RL-12 and RL-13 (`ym`, presets, albums), RL-14 to RL-17 (the interface). **Each light type is one task** that adds its kernel branch, parity, golden entry and panel section: **RL-08 Directional** (with the device scaffold), **RL-09 Point**, **RL-10 Spot**. **Cutting a type** is: do not build its task; if it exists, remove its case from the Type enum and the schema, its panel part, its kernel branch and its golden entry; the framework does not change, and a type not yet built **renders as the identity** until its task lands (the Colour Uniform and Blur precedent). **The face prior (RL-11), the views (RL-17) and the Agent Grade work (RL-18) are separable too.**

The order: RL-01 (done), RL-H1 (answered 2026-12-08); **RL-02 and RL-03 start now**; RL-H2 after RL-03; RL-04 and RL-06 after RL-H1; **RL-05 after the owner's choice of A or B** (RL-02); RL-07 after RL-04 to RL-06; RL-08 after RL-07; RL-09 and RL-10 after RL-08, each independent; RL-11 after RL-07; RL-12 and RL-13 after RL-04 and RL-07; RL-14 after RL-04; RL-15 after RL-14 and RL-H2; RL-16 after RL-15, RL-07 and RL-09; RL-17 after RL-15 and RL-07; RL-18 after RL-04; RL-19 after RL-08 and RL-02; RL-20 after RL-15 to RL-17; RL-21 last, then RL-H3. The later tasks (RL-22 to RL-26) are not in the first release. RL-B1 happens only if the owner chooses B after RL-02; RL-C1 to RL-C3 are dropped.

## 15. As built

*(Filled in by the tasks as they land.)*
- **RL-02 (2026-12-08).** The bench of the normal sources, 30 scenes of the MIT Multi-Illumination test split, 720 pairs (base = the flash of median luma, targets = the other 24; the oracle fit of section 9.1 with 24 azimuths, 8 elevations and Softness 0, 20, 50, 100). Median RMSE of the residual in stops: ramp 0.641, flat 0.777, control (the next scene's normals) 0.762, A at Relief 25, 50, 75: 0.722, 0.712, 0.705, B (MoGe-2 ViT-S normal) 0.729. Skill against the ramp is negative for both (A75 -0.089, B -0.115; above the ramp on 30 % and 25 % of pairs), so neither beats a smooth gradient on this set; both beat flat and the control. Added to the ramp: A75 +0.076, B +0.088. B has the lower RMSE than A50 on 303 of 720 pairs and in 10 of 30 scenes. The face prior changes nothing here (one face in the 30 base pictures). Times on 4 cores (Xeon 2.3 GHz, CPU): depth network 1.6 s, surface from depth 0.08 s, face prior 0.06 to 0.14 s, MoGe-2 4.8 s (fp32 PyTorch, 1500 px pictures, quiet machine). Contact sheets (45 pictures, local): B is cleaner on ground planes, facades and faces and has no edge rims; A is nearly flat on receding planes; A with the face prior gives the nose and cheek shape (about 7 deg from the mesh, against about 22 deg for A alone and 18 deg for B). Axes agree (median correlation nx 0.70, ny 0.78). Not measured: real-photo ground truth, a Mac or GPU run, the cost of an own head. Code: `crates/ym-core/examples/relight_bench.rs`, `tools/eval/moge_normals.py`, `tools/fetch/multi-illumination.sh`. Nothing is committed but code; no weights, pictures or results.
