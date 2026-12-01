# Node catalogue (generated from the settings schema, with examples)

Node kinds: input, output, corrector, film, face_refinement, color_uniform, blur, parallel, layer, splitter, combiner

A graph is `{"nodes":{"items":[...],"links":[...]}}`. Types below are spelt out: `{"kind":"manual","value": number}` means exactly that object. Example values show the SHAPE of a field, not a recommended value.

### input_node
The Input (`docs/23` section 3.2): the raw, light and framing settings. Every property but `id` is optional when reading and takes its default; the fixed three nodes need not be listed.
- `kind`: "input"
- `exposure`: {kind: "auto"} | {kind: "manual", ev: number -4..4}
- `light_source`: "auto"|"day"|"shade"|"tungsten"|"led"|"fluorescent" (default "auto") — Colour > White balance presets.
- `white_balance`: {kind: "auto"} | {kind: "manual", kelvin: number 2000..11000, tint: number -50..50}
- `white_pick`: null | [number 0..1, number 0..1] (default null) — Pick white: [x, y] in [0, 1]^2 on the photo as the camera oriented it, or null.
- `rolloff`: {highlights: number 0..1, low_light: number 0..1} — RAW > Range, each 0 to 1 (docs/02 C7). The name is kept from the earlier roll-off card.
- `decode`: {neural_demosaic: boolean, highlight_recovery: boolean, lens_corrections: boolean, chromatic_aberration: boolean} — RAW > Decode switches; all true by default.
- `noise_reduction`: {kind: "auto"} | {kind: "manual", luminance: number 0..100, color: number 0..100, detail: number 0..100}
- `sharpen`: {kind: "auto"} | {kind: "manual", amount: number 0..300, radius_px: number 0.3..2.5}
- `lens`: lens
- `crop`: null | {rect: {x: number 0..1, y: number 0..1, width: number 1, height: number 1}, angle_deg: number -45..45, aspect: "free"|"original"|"square"|"four_by_five"|"sixteen_by_nine", auto: boolean} (default null) — The crop, or null for none.
- `orientation`: integer  (default 0) — Rotation after the camera's EXIF orientation, in degrees clockwise. Any multiple of 90 is read and normalised.

**Example** (an item of `nodes.items` with `"id": "input"` (the fixed Input and Output need not be listed; a listed one may be partial)):

```json
[{"id": "input", "exposure": {"kind": "manual", "ev": 1.0}, "light_source": "day", "white_balance": {"kind": "manual", "kelvin": 4250, "tint": 12.5}, "rolloff": {"highlights": 0.6, "low_light": 0.5}, "decode": {"neural_demosaic": true, "highlight_recovery": true, "lens_corrections": true, "chromatic_aberration": true}, "noise_reduction": {"kind": "manual", "luminance": 25, "color": 25, "detail": 25}, "sharpen": {"kind": "manual", "amount": 75, "radius_px": 0.85}, "lens": {"flares": 25, "edges": 25, "anamorphic": 25}}]
```

### output_node
The Output: the look and the sharpening at the size the picture is shown or written.
- `kind`: "output"
- `look`: string (default "builtin:neutral") — Look id: builtin:<slug>, user:<slug>, arri:<group number>:<slug> or arri-display:<input>:<target>. A document without `look` is read as the user's default look (builtin:signature out of the box) by a session and by `ym render`; the blank value, shown as the default here, is builtin:neutral.
- `look_intensity`: number 0..100 (default 100)
- `output_sharpening`: number 0..200 (default 100) — Detail > Sharpening > Output: the strength of the sharpening applied to the picture at the size it is shown or written, in percent (0 is off). A plain number, not Auto; the UI steps by 5. A document without it reads as 100.

**Example** (an item of `nodes.items` with `"id": "output"` (the fixed Input and Output need not be listed; a listed one may be partial)):

```json
[{"id": "output", "look": "builtin:neutral", "look_intensity": 100, "output_sharpening": 100}]
```

### corrector_node
A corrector node, Main (id 1) included. A node with an id the default graph does not have must give its `kind`.
- `kind`: "corrector"
- `name`: string (default "Corrector") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Main" for node 1, "Corrector").
- `bypass`: boolean (default false)
- `trim`: trim
- `grade`: grade
- `masks`: masks

**Example** (node 2 after Main):

```json
[{"id": 2, "kind": "corrector", "name": "Corrector", "bypass": false, "trim": {"exposure_ev": 1.0, "temperature": 25, "tint": 25}, "grade": {"contrast": {"kind": "manual", "value": 25}, "brightness": 25, "highlights": {"kind": "manual", "value": 25}, "shadows": {"kind": "manual", "value": 25}, "white": 25, "black": {"kind": "manual", "value": 25}, "color_balance": {"shadows": {"kind": "manual", "point": [0.25, 0.25]}, "midtones": [0.25, 0.25], "highlights": {"kind": "manual", "point": [0.25, 0.25]}}, "saturation": {"kind": "manual", "value": 25}}, "masks": {"invert": false, "combine": "add", "items": []}}]
```

### film_node
A Film node (docs/24): a colour negative, an enlarger, a print and a scan. A node with an id the default graph does not have must give its `kind`. The stock and the paper are profile ids of data/film/ (`ym film list`); a stock or paper that is not there is refused.
- `kind`: "film"
- `name`: string (default "Film") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Film").
- `bypass`: boolean (default false)
- `film`: {stock: string, exposure_ev: number -4..4}
- `print`: {paper: string/null, exposure_ev: number -3..3, lights: {c: number -50..50, m: number -50..50, y: number -50..50}}
- `halation`: {amount: number 0..300, size: number 50..200}
- `grain`: {amount: number 0..200, size: number 50..200, seed: integer 0..4294967295}
- `strength`: number 0..100 (default 100) — Percent: how much of the film look is applied.
- `masks`: masks

**Example** (node 2 after Main):

```json
[{"id": 2, "kind": "film", "name": "Film", "bypass": false, "film": {"stock": "kodak_portra_400", "exposure_ev": 1.0}, "print": {"paper": null, "exposure_ev": 0.75, "lights": {"c": 12.5, "m": 12.5, "y": 12.5}}, "halation": {"amount": 100, "size": 100}, "grain": {"amount": 100, "size": 100, "seed": 0}, "strength": 100, "masks": {"invert": false, "combine": "add", "items": []}}]
```

### face_refinement_node
A Face Refinement node (docs/27): retouches the faces it finds (found automatically, numbered from 1, left to right) with Blemish, Dark circles, Even skin and Texture, Skin grading and Teeth whitening, leaving the painted `protect` areas alone. A node with an id the default graph does not have must give its `kind`. Until the render step lands (S-11b) the node passes its picture through unchanged.
- `kind`: "face_refinement"
- `name`: string (default "Face Refinement") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Face Refinement").
- `bypass`: boolean (default false)
- `same_for_all`: boolean (default true) — "Same for all faces": when true, `all` serves every face and `faces` is kept but not used.
- `all`: face_settings — The amounts every face takes while `same_for_all` is true, and when `faces` is empty.
- `faces`: [face_settings, ...] (max 32) (default []) — The amounts per face; entry n is face n + 1, numbered from 1, left to right. At most 32. A face past the end of the list takes face 1's amounts.
- `protect`: protect_plane — The protection plane: strokes painted on the photo, in the format of a Brush mask row (without its row fields). Painted areas are left alone by every tool; at most 100,000 points in all.
- `masks`: masks

**Example** (node 2 after Main):

```json
[{"id": 2, "kind": "face_refinement", "name": "Face Refinement", "bypass": false, "same_for_all": true, "all": {"blemish": 30, "dark_circles": 30, "even_skin": 25, "texture": 25, "skin_contrast": 25, "shadow_desaturation": 25, "shine_removal": 25, "teeth_whitening": 25, "teeth_desaturation": 25, "teeth_gamma": 25}, "masks": {"invert": false, "combine": "add", "items": []}}]
```

### color_uniform_node
A Colour Uniform node (docs/32): pulls the colours its masks let through toward one target colour, by a percentage on each of hue, saturation and lightness. It has no range of its own: its masks are its whole selection, and a `range` field is refused. With no `target`, or with all three `compress` amounts 0, it changes nothing. A node with an id the default graph does not have must give its `kind`. The pull runs first, then the trim and grade.
- `kind`: "color_uniform"
- `name`: string (default "Uniform") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Uniform").
- `bypass`: boolean (default false)
- `target`: null | target_value (default null) — The colour pulled toward, or null for none (the node then does nothing).
- `compress`: uniform_amounts — How far each axis is pulled to the target, in percent. A partial object is read over the defaults.
- `trim`: trim — A corrector's trims, run after the pull (docs/32 section 12a). Written only when not all 0.
- `grade`: grade — A corrector's grade, colour warp and curves, run after the trims (docs/32 section 12a). Auto reads as a manual 0. Written only when it differs from the neutral grade.
- `masks`: masks

**Example** (node 2 after Main):

```json
[{"id": 2, "kind": "color_uniform", "name": "Uniform", "bypass": false, "target": {"hue_deg": 0, "saturation": 14, "lightness_ev": 2}, "compress": {"hue": 25, "saturation": 25, "lightness": 25}, "trim": {"exposure_ev": 1.0, "temperature": 25, "tint": 25}, "grade": {"contrast": {"kind": "manual", "value": 25}, "brightness": 25, "highlights": {"kind": "manual", "value": 25}, "shadows": {"kind": "manual", "value": 25}, "white": 25, "black": {"kind": "manual", "value": 25}, "color_balance": {"shadows": {"kind": "manual", "point": [0.25, 0.25]}, "midtones": [0.25, 0.25], "highlights": {"kind": "manual", "point": [0.25, 0.25]}}, "saturation": {"kind": "manual", "value": 25}}, "masks": {"invert": false, "combine": "add", "items": []}}]
```

### blur_node
A Blur node (docs/33): Soft, Lens, Motion or Zoom blur of the picture, with its masks as the weights that keep the colours from outside them out of the blur (`respect_mask_edges`). Every type's group is kept, so switching `type` finds each one's values where they were; a partial group is read over the defaults. Another field, a `range` among them, is refused, and so is a `type` that is not one of the four. Radius 0, Length 0 or Amount 0 (of the chosen type) changes nothing. A node with an id the default graph does not have must give its `kind`. Until the render step lands (BL-04) a render passes the picture through unchanged.
- `kind`: "blur"
- `name`: string (default "Blur") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Blur").
- `bypass`: boolean (default false)
- `type`: blur_type
- `soft`: blur_soft
- `lens`: blur_lens
- `motion`: blur_motion
- `zoom`: blur_zoom
- `respect_mask_edges`: boolean (default true) — On, colours from outside the mask are not blurred in, so there is no glow around the subject. Off, the whole picture is blurred and the mask decides where the blur shows. With no mask the two are the same.
- `masks`: masks

**Example** (node 2 after Main):

```json
[{"id": 2, "kind": "blur", "name": "Blur", "bypass": false, "type": "soft", "soft": {"radius": 20}, "lens": {"radius": 20, "blades": 0, "rotation_deg": 0, "highlights": 25}, "motion": {"length": 20, "angle_deg": 0}, "zoom": {"amount": 20, "center": [0.5, 0.5]}, "respect_mask_edges": true, "masks": {"invert": false, "combine": "add", "items": []}}]
```

### parallel_node
A Parallel mixer (docs/25 section 3.2): adds the change each of its inputs makes to the picture they started from, on LogC4 code values. It has the inputs picture.1 to picture.N (N at most 8) and the output picture, no masks and no controls. A bypassed Parallel outputs its base.
- `kind`: "parallel"
- `name`: string (default "Parallel") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Parallel").
- `bypass`: boolean (default false)

**Example** (two branches from Main into the mixer (inputs picture.1, picture.2)):

```json
[{"id": 2, "kind": "corrector", "name": "Branch A", "trim": {"exposure_ev": 0.5}}, {"id": 3, "kind": "corrector", "name": "Branch B", "grade": {"saturation": {"kind": "manual", "value": 30}}}, {"id": 4, "kind": "parallel", "name": "Parallel", "bypass": false}]
```
with `links`:

```json
[{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}}, {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}}, {"from": {"node": 1, "port": "picture"}, "to": {"node": 3, "port": "picture"}}, {"from": {"node": 2, "port": "picture"}, "to": {"node": 4, "port": "picture.1"}}, {"from": {"node": 3, "port": "picture"}, "to": {"node": 4, "port": "picture.2"}}, {"from": {"node": 4, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]
```

### layer_node
A Layer mixer (docs/25 section 3.3): stacks its inputs, input 1 at the bottom, and blends each over the ones below it in linear light, through the mask of the node that feeds it times `opacity`. It has the inputs picture.1 to picture.N (N at most 8) and the output picture, and no masks. A bypassed Layer outputs input 1.
- `kind`: "layer"
- `name`: string (default "Layer") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Layer").
- `bypass`: boolean (default false)
- `mode`: "normal"|"add"|"subtract"|"multiply"|"lighten"|"darken"|"difference" (default "normal") — How a layer blends over the ones below it.
- `opacity`: number 0..1 (default 1) — 0 to 1; a value outside is clamped.

**Example** (two branches from Main into the mixer (inputs picture.1, picture.2)):

```json
[{"id": 2, "kind": "corrector", "name": "Branch A", "trim": {"exposure_ev": 0.5}}, {"id": 3, "kind": "corrector", "name": "Branch B", "grade": {"saturation": {"kind": "manual", "value": 30}}}, {"id": 4, "kind": "layer", "name": "Layer", "bypass": false, "mode": "normal", "opacity": 1}]
```
with `links`:

```json
[{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}}, {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}}, {"from": {"node": 1, "port": "picture"}, "to": {"node": 3, "port": "picture"}}, {"from": {"node": 2, "port": "picture"}, "to": {"node": 4, "port": "picture.1"}}, {"from": {"node": 3, "port": "picture"}, "to": {"node": 4, "port": "picture.2"}}, {"from": {"node": 4, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]
```

### splitter_node
A Splitter (docs/25 section 3.4): sends the red, green and blue of its `picture` input to the outputs `red`, `green` and `blue`, each a grey picture of one channel. No masks, no Bypass.
- `kind`: "splitter"
- `name`: string (default "Splitter") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Splitter").

**Example** (split Main into channels, grade the red one, join again):

```json
[{"id": 2, "kind": "splitter", "name": "Splitter"}, {"id": 3, "kind": "combiner", "name": "Combiner"}, {"id": 4, "kind": "corrector", "name": "Red only", "grade": {"contrast": {"kind": "manual", "value": 20}}}]
```
with `links`:

```json
[{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}}, {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}}, {"from": {"node": 2, "port": "red"}, "to": {"node": 4, "port": "picture"}}, {"from": {"node": 4, "port": "picture"}, "to": {"node": 3, "port": "red"}}, {"from": {"node": 2, "port": "green"}, "to": {"node": 3, "port": "green"}}, {"from": {"node": 2, "port": "blue"}, "to": {"node": 3, "port": "blue"}}, {"from": {"node": 3, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]
```

### combiner_node
A Combiner (docs/25 section 3.4): joins the pictures on its inputs `red`, `green` and `blue` into one picture, a channel from each. No masks, no Bypass.
- `kind`: "combiner"
- `name`: string (default "Combiner") — 1 to 32 characters after trimming; a longer name is cut and an empty one reads as the default ("Combiner").

Example: see the Splitter above (a Splitter and a Combiner are used together).

# Mask rows: one example of each kind

Each is one item of a node's `masks.items`. Common fields: `mode` ("add"|"subtract"), `invert`, `enabled`, `opacity`.

- **object**: `{"kind": "object", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "points": [[0.3, 0.4, true]], "feather": 0.01, "grow": 0, "refine": 0.5}`
- **subject**: `{"kind": "subject", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "feather": 0.01, "grow": 0, "refine": 0.5}`
- **people**: `{"kind": "people", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "feather": 0.01, "grow": 0, "refine": 0.5}`
- **background**: `{"kind": "background", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "level": 0.5, "softness": 0.5, "feather": 0.01, "grow": 0, "refine": 0.5}`
- **linear**: `{"kind": "linear", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "center": [0.25, 0.25], "angle_deg": 45, "feather": 0.2}`
- **radial**: `{"kind": "radial", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "center": [0.25, 0.25], "radii": [0.252, 0.252], "angle_deg": 45, "feather": 0.3}`
- **brush**: `{"kind": "brush", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "strokes": [{"size": 0.03, "hardness": 0.5, "erase": false, "points": [[0.25, 0.25]]}], "feather": 0.01, "grow": 0, "refine": 0.25}`
- **color_range**: `{"kind": "color_range", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "center": [0.125, 0.125], "width": 0.05, "softness": 0.5}`
- **brightness_range**: `{"kind": "brightness_range", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "low": 0.35, "high": 1, "softness": 0.5}`

# Field shapes that are easy to get wrong

### Input exposure (note: `ev`, not `value`)
_Where:_ Input item `exposure`

```json
{"exposure": {"kind": "manual", "ev": -0.7}}
```
Auto is {"kind":"auto"}. Grade fields use `value`; the Input exposure uses `ev`; a corrector trim is the plain number `trim.exposure_ev`.

### Input white balance
_Where:_ Input item `white_balance`

```json
{"white_balance": {"kind": "manual", "kelvin": 5200, "tint": 4}}
```

### Input white pick
_Where:_ Input item `white_pick`

```json
{"white_pick": [0.5, 0.4]}
```

### Input crop
_Where:_ Input item `crop`

```json
{"crop": {"rect": {"x": 0.1, "y": 0.1, "width": 0.8, "height": 0.8}, "angle_deg": 0, "aspect": "free"}}
```

### Input noise reduction / sharpen
_Where:_ Input items

```json
{"noise_reduction": {"kind": "manual", "luminance": 30, "color": 30, "detail": 50}, "sharpen": {"kind": "manual", "amount": 60, "radius_px": 1.0}}
```

### Corrector trim (plain numbers)
_Where:_ corrector `trim`

```json
{"trim": {"exposure_ev": -0.5, "temperature": 20, "tint": -10}}
```
Trims are plain numbers, never Auto/Manual objects.

### Grade: Auto/Manual fields
_Where:_ corrector `grade`

```json
{"grade": {"contrast": {"kind": "manual", "value": 20}, "highlights": {"kind": "manual", "value": -30}, "shadows": {"kind": "manual", "value": 15}, "black": {"kind": "manual", "value": 10}, "saturation": {"kind": "manual", "value": -20}, "brightness": 5, "white": -10}}
```
`contrast`, `highlights`, `shadows`, `black`, `saturation` are `{"kind":"manual","value":n}`; `brightness` and `white` are plain numbers. Outside Main, Auto reads as 0, so a field left out is 0.

### Colour balance wheels
_Where:_ corrector `grade.color_balance`

```json
{"grade": {"color_balance": {"shadows": {"kind": "manual", "point": [-0.3, 0.2]}, "midtones": [0.1, 0], "highlights": {"kind": "manual", "point": [0.2, -0.1]}}}}
```
`[a, b]` in the unit disc: a is red (+) against cyan (-), b is green (+) against blue (-). Shadows and highlights take `{"kind":"manual","point":[a,b]}`, midtones the bare point.

### Curves (RGB and luma)
_Where:_ corrector `grade.curve`

```json
{"grade": {"curve": {"red": [[0, 0], [0.5, 0.53], [1, 1]], "blue": [[0, 0], [0.5, 0.47], [1, 1]]}}}
```
x and y are LogC4 code values in 0..1 (mid grey is x = 0.28, x = 0.5 is about 3.4 stops above it). Points are [x, y] with x increasing; give the ends. A channel you leave out stays the identity.

### Colour warp pin
_Where:_ corrector `grade.color_warp`

```json
{"grade": {"color_warp": {"pins": [{"source": [0.08, 0.04], "target": [0.09, 0.02], "range": 0.05}]}}}
```
source and target are chroma-plane points [a, b] (length at most 0.5; skin is about 0.05..0.10). Hue is the angle of [a, b]: red 0, yellow 60, green 120, cyan 180, blue 240, magenta 300 (node hue, not display hue).

### Colour Uniform target and compress
_Where:_ color_uniform node

```json
{"target": {"hue_deg": 60, "saturation": 8, "lightness_ev": 0}, "compress": {"hue": 100, "saturation": 40, "lightness": 0}}
```
`hue_deg` is the NODE hue (see "Colour plane and hue" below and effects.md); `saturation` is 100 x chroma, 2..50; `lightness_ev` is stops from mid grey. Needs a target and at least one compress amount above 0 to do anything.

### Masks object
_Where:_ any node with masks

```json
{"masks": {"invert": false, "combine": "add", "items": [{"kind": "linear", "center": [0.5, 0.3], "angle_deg": 90, "feather": 0.3}, {"kind": "radial", "mode": "subtract", "center": [0.7, 0.6], "radii": [0.2, 0.3]}]}}
```
Rows add up; a `subtract` row cuts its selection out of the rows before it. `combine: "intersect"` keeps only where every row overlaps.

### Object mask (points need a boolean)
_Where:_ masks.items row

```json
{"kind": "object", "points": [[0.3, 0.4, true], [0.35, 0.6, true], [0.8, 0.2, false]], "refine": 0.5}
```
Each point is `[x, y, positive]`: x and y in 0..1 of the photo, `positive` is `true` (inside the object) or `false` (outside). Not 1 and 0. Or a box: `"box": [x0, y0, x1, y1]`.

### Object mask by box
_Where:_ masks.items row

```json
{"kind": "object", "box": [0.1, 0.2, 0.5, 0.9]}
```
A box [x0, y0, x1, y1] (fractions of the photo) can replace or add to the points.

### Colour range mask
_Where:_ masks.items row

```json
{"kind": "color_range", "center": [0.06, 0.03], "width": 0.03, "softness": 0.4}
```
`center` is a chroma-plane point [a, b]: hue is its angle (NODE hue), saturation 100 x its length. Reads chroma only, not tone. Use effects.md / hue_map.py to turn a display hue into a centre.

### Brightness range mask
_Where:_ masks.items row

```json
{"kind": "brightness_range", "low": 0.35, "high": 1.0, "softness": 0.5}
```
low and high are LogC4 code values of the node's INPUT luma (mid grey 0.2784), not display brightness. See the brightness_range note in the additions.

### Link
_Where:_ nodes.links

```json
{"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}}
```
node is an id, or "input" / "output". Giving `links` replaces the default chain, so list every link, Input to Output.

### Mixer links
_Where:_ nodes.links

```json
[{"from": {"node": 2, "port": "picture"}, "to": {"node": 4, "port": "picture.1"}}, {"from": {"node": 3, "port": "picture"}, "to": {"node": 4, "port": "picture.2"}}]
```
Parallel and Layer inputs are `picture.1` .. `picture.8`, numbered from 1 with no gap.

### Key link (a mask from another node)
_Where:_ nodes.links

```json
{"from": {"node": 2, "port": "key"}, "to": {"node": 3, "port": "key"}}
```
A node's key output carries its mask; linked to another node's key input it becomes one more region of that node's mask.

### Film node
_Where:_ film node

```json
{"kind": "film", "film": {"stock": "kodak_portra_400", "exposure_ev": 0}, "print": {"paper": null, "exposure_ev": 0, "lights": {"c": 0, "m": 0, "y": 0}}, "strength": 60}
```
Stock ids: `ym film list`.

### Lens (Input)
_Where:_ Input item `lens`

```json
{"lens": {"kind": "classic", "flares": 20, "edges": 15, "anamorphic": 0}}
```

# Shared types

### auto
- `kind`: "auto"

### auto_disc_point
The shadows or highlights wheel: Auto ([0, 0], or Apple Auto's colour for that zone, docs/19 section 5), or a manual point. A plain point is an older document: it reads as Manual at that point, and [0, 0] as Auto.

### auto_percent
contrast, highlights, shadows, black and saturation: Auto (0, or Apple Auto's value for the photo, docs/19 section 5), or a manual value from -100 to 100 (the UI steps by 1). A plain number is an older document: it reads as Manual with that value, and 0 as Auto.

### blur_lens
A Blur node's Lens values: a disc or a regular polygon as the aperture.
- `radius`: number 0..100 (default 20) — The aperture's radius as a share of the picture's long edge: 100 is 4 %. 0 changes nothing.
- `blades`: integer 0..12 (default 0) — 0 is a round aperture; 3 to 12 is a polygon with that many blades (the panel offers 5 to 9). A value of 1 or 2 is held at 3; a larger one is clamped to 12.
- `rotation_deg`: number (default 0) — Turns the polygon, in degrees. Any finite number; it is read modulo 360 into [0, 360) (not clamped, not reported).
- `highlights`: number 0..100 (default 0) — How much bright lights count for in the blur, 0 to 100. 0 is the plain aperture.

### blur_motion
A Blur node's Motion values: a line through each pixel.
- `length`: number 0..100 (default 20) — The length of the line as a share of the picture's long edge: 100 is 8 %. 0 changes nothing.
- `angle_deg`: number (default 0) — The direction of the line in degrees; 0 is along the picture's width. Any finite number; it is read modulo 180 into [0, 180) (not clamped, not reported).

### blur_soft
A Blur node's Soft values.
- `radius`: number 0..100 (default 20) — The blur radius as a share of the picture's long edge: 100 is 4 %. 0 changes nothing.

### blur_type
The kind of blur a Blur node makes (docs/33 section 2.1). Any other word is refused.

### blur_zoom
A Blur node's Zoom values: a radial line about a centre that stays sharp.
- `amount`: number 0..100 (default 20) — A pixel at distance d from the centre is spread over a line of Amount/100 * 0.10 * d. 0 changes nothing.
- `center`: [number 0..1, ...] (max 2) (default [0.5, 0.5]) — The centre, [x, y] in the photo frame (so it follows crop and rotation), each clamped to 0 to 1.

### brush_stroke
- `size`: number 0.001..0.25 (default 0.03)
- `hardness`: number 0..1 (default 0.5)
- `erase`: boolean (default false)
- `points`: [[number 0..1, number 0..1], ...] (default [])

### chroma_point
[a, b] on the chroma plane of the colour warp (a: red against cyan, b: green against blue) with a^2 + b^2 <= 0.25 (the core scales a longer vector back to |c| = 0.5).

### curve
2 to 16 control points [x, y] in [0, 1]^2, x strictly increasing. Default: the identity [[0, 0], [1, 1]].

### disc_point
[a, b] with a^2 + b^2 <= 1 (the core scales a longer vector back to the circle).

### exposure
Auto, or an absolute exposure in stops (the UI steps by 0.01).

### face_settings
The amounts of the Face Refinement tools for one face (docs/27 section 3). A left-out amount takes its default: Blemish 30, Dark circles 30, Even skin 25, everything else 0.
- `blemish`: number 0..100 (default 30) — Blemish removal.
- `dark_circles`: number 0..100 (default 30) — Dark circles.
- `even_skin`: number 0..100 (default 25) — Even skin.
- `texture`: number -100..100 (default 0) — Texture; 0 keeps the skin's fine detail as it is.
- `skin_contrast`: number -100..100 (default 0) — Skin grading, Contrast.
- `shadow_desaturation`: number 0..100 (default 0) — Skin grading, Shadow desaturation.
- `shine_removal`: number 0..100 (default 0) — Skin grading, Shine removal.
- `teeth_whitening`: number 0..100 (default 0) — Teeth, Whitening.
- `teeth_desaturation`: number 0..100 (default 0) — Teeth, Desaturation: removes the colour cast from the teeth without changing their lightness. Needs Yellowmoon 0.2.4-beta.2 or later.
- `teeth_gamma`: number -100..100 (default 0) — Teeth, Gamma: brightens (above 0) or darkens (below 0) the teeth's midtones; the brightest tooth stays as it is. Needs Yellowmoon 0.2.4-beta.2 or later.

### grade
A corrector's grade: the fields the settings had before they were nodes. Auto belongs to Main (id 1): in any other corrector Auto reads as a manual 0 and is written as one.
- `contrast`: {kind: "auto"} | {kind: "manual", value: number -100..100} | number -100..100
- `brightness`: percent
- `highlights`: {kind: "auto"} | {kind: "manual", value: number -100..100} | number -100..100
- `shadows`: {kind: "auto"} | {kind: "manual", value: number -100..100} | number -100..100
- `white`: percent
- `black`: {kind: "auto"} | {kind: "manual", value: number -100..100} | number -100..100
- `color_balance`: {shadows: {kind: "auto"} | {kind: "manual", point: [number -1..1, number -1..1]} | [number -1..1, number -1..1], midtones: [number -1..1, number -1..1], highlights: {kind: "auto"} | {kind: "manual", point: [number -1..1, number -1..1]} | [number -1..1, number -1..1]} — Three wheels. Shadows and highlights are Auto ([0, 0], or the colour Apple Auto gave that zone, docs/19 section 5) or a manual point; midtones is a point [a, b] in the unit disc.
- `saturation`: {kind: "auto"} | {kind: "manual", value: number -100..100} | number -100..100
- `color_warp`: {pins: [warp_pin, ...] (max 16)} (default {"pins": []}) — Colour > Colour warp (docs/02 C9b): pins that move chosen colours across the chroma plane, in order. At most 16 (the core cuts the rest). No pins by default, which skips the stage. A patch replaces the whole list.
- `curve`: {luma: [[number 0..1, number 0..1], ...] (max 16), red: [[number 0..1, number 0..1], ...] (max 16), green: [[number 0..1, number 0..1], ...] (max 16), blue: [[number 0..1, number 0..1], ...] (max 16)} — Luma, red, green and blue curves, 2 to 16 control points each.

### lens
Look > Lens (docs/21 section 2): the lens and how much of its character each slider brings. All three amounts at 0 is no lens, whatever `kind` says. Choosing a lens does not move the amounts by itself: the card and `ym render --lens` send the lens's starting amounts (`ym lenses list`) with it. A patch may carry only the parts it changes.
- `kind`: "default"|"classic"|"vintage"|"petzval"|"triplet"|"sonnar"|"detuned" (default "default")
- `flares`: number 0..100 (default 0) — Glow around bright light, veiling glare, ghosts and starbursts (L3).
- `edges`: number 0..100 (default 0) — Edge softness and darkening, colour fringes and the lens's distortion (L2, L4).
- `anamorphic`: number 0..100 (default 0) — An anamorphic attachment in front of the lens: taller bokeh that takes the lens's own swirl and cat's-eye shapes, horizontal streaks, the anamorphic bend (L1 to L4).

### link
A link from an output port to an input port of the same type, picture to picture or key to key. An input has at most one link; the Output's picture is linked once; Main takes its picture from the Input; the links make no circle (`docs/23` section 3.5).
- `from`: node_ref
- `to`: node_ref

### mask
One mask row: `kind` and the fields common to every row (mode, invert, enabled, opacity), then the kind's own.

### mask_background
Background (the blur map with a level and a softness).
- `kind`: "background"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `level`: number 0..1 (default 0.5)
- `softness`: number 0..1 (default 0.5)
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0.5)

### mask_brightness_range
Brightness range: low, high and a softness. A `low` above `high` is read as both at their mean.
- `kind`: "brightness_range"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `low`: number 0..1 (default 0.35)
- `high`: number 0..1 (default 1)
- `softness`: number 0..1 (default 0.5)

### mask_brush
Brush: strokes drawn into a raster; at most 100,000 points in all.
- `kind`: "brush"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `strokes`: [brush_stroke, ...] (default [])
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0)

### mask_color_range
Colour range: a centre in the chroma plane of C9 (at most 0.5 long), a width and a softness.
- `kind`: "color_range"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `center`: [number -0.5..0.5, number -0.5..0.5] (default [0, 0])
- `width`: number 0.005..0.3 (default 0.05)
- `softness`: number 0..1 (default 0.5)

### mask_linear
Linear: a line through `center` at `angle_deg` with a feather.
- `kind`: "linear"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `center`: [number 0..1, number 0..1] (default [0.5, 0.5])
- `angle_deg`: number -180..180 (default 0)
- `feather`: number 0..1 (default 0.2)

### mask_object
Object (SAM 2.1 from clicks or a box): `points` are [x, y, positive] in the photo frame, at most 256; with no point and no box it selects nothing.
- `kind`: "object"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `points`: [[number 0..1, number 0..1, boolean], ...] (max 256) (default [])
- `box`: null | [number 0..1, number 0..1, number 0..1, number 0..1] (default null) — [x0, y0, x1, y1] in the photo frame, or null.
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0.5)

### mask_people
People (Apple Vision's people; a Mac that supports it).
- `kind`: "people"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0.5)

### mask_radial
Radial: an ellipse with radii in fractions of the long edge.
- `kind`: "radial"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `center`: [number 0..1, number 0..1] (default [0.5, 0.5])
- `radii`: [number 0.002..1, number 0.002..1] (default [0.25, 0.18])
- `angle_deg`: number -180..180 (default 0)
- `feather`: number 0..1 (default 0.3)

### mask_subject
Subject (Apple Vision's foreground; a Mac that supports it).
- `kind`: "subject"
- `mode`: "add"|"subtract" (default "add")
- `invert`: boolean (default false)
- `enabled`: boolean (default true)
- `opacity`: number 0..1 (default 1)
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0.5)

### masks
A corrector's masks: its Invert and up to 64 rows that add up (`docs/23` section 3.3).
- `invert`: boolean (default false)
- `combine`: "add"|"intersect" (default "add") — How the rows combine: `add` (the rows add up; the default, left out of a written document) or `intersect` (only where every row overlaps). Docs/23 sections 3.3 and 4.2.
- `items`: [mask, ...] (max 64) (default [])

### node_ref
- `node`: "input"|"output" | integer 1..2147483647
- `port`: "picture"|"key"|"red"|"green"|"blue" | string — A port name. A corrector or Film node has `picture` and `key`; a Parallel or Layer has the inputs `picture.1` to `picture.8` (numbered from 1 with no gap) and the output `picture`; a Splitter has the input `picture` and the outputs `red`, `green` and `blue`; a Combiner has the inputs `red`, `green` and `blue` and the output `picture`. Which node has which port is checked by the core (docs/25 section 2.2).

### nodes
The graph of the photo: its nodes and the links between them. Left out, `nodes` is the default graph: Input → 1 Main → Output with every field at its default.
- `items`: [input_node | output_node | corrector_node | film_node | face_refinement_node | color_uniform_node | blur_node | parallel_node | layer_node | splitter_node | combiner_node, ...] (max 66) — The nodes, in no particular order when read (written Input, numbered nodes by id, Output). The Input and the Output are items like the others and cannot be added to or taken out; at most 64 numbered nodes together (correctors, Film nodes, Face Refinement nodes, Colour Uniform nodes, Blur nodes, mixers, Splitters and Combiners), Main included.
- `links`: [link, ...] (max 513) — The links. Left out, the default links (Input → Main → Output); given, they replace the default links whole. An input has one link, so at most 64 × 8 + 1 = 513.

### noise_reduction
Auto, or luminance, colour and detail strengths.

### percent

### pos
The card's place on the canvas: [x, y] in grid units, finite numbers in -1000 to 1000 (the core clamps). Left out, the core places the nodes in a row by their number (the Input at -1, the correctors from 0, the Output last), at y = 0.

### protect_plane
- `strokes`: [brush_stroke, ...] (default [])
- `feather`: number 0..1 (default 0)
- `grow`: number -1..1 (default 0)
- `refine`: number 0..1 (default 0)

### sharpen
Auto, or an amount and a radius in pixels.

### target_value
A Colour Uniform target, in the units the panel shows. All three numbers are required.
- `hue_deg`: number — Degrees. Any finite number; it is read modulo 360 into [0, 360) (not clamped, not reported).
- `saturation`: number 2..50 — The chroma of the colour times 100. A value outside the range is clamped (below 2 is held at 2, so a target is never grey).
- `lightness_ev`: number -4..8 — Stops from middle grey (code 0.2784).

### trim
A corrector's trims (`docs/algorithms/06` section 2): an exposure trim in stops and a temperature and tint trim.
- `exposure_ev`: number -4..4 (default 0)
- `temperature`: number -100..100 (default 0)
- `tint`: number -100..100 (default 0)

### uniform_amounts
A Colour Uniform node's Compress amounts, in percent. 0 moves nothing; at 100 every colour the masks let through fully takes the target's value on that axis.
- `hue`: number 0..100 (default 0)
- `saturation`: number 0..100 (default 0)
- `lightness`: number 0..100 (default 0)

### warp_pin
One pin of the colour warp: the colours near `source` move to `target`. Every property but `source` may be left out and takes the default shown (`target`: the source). A locked pin holds the colours within its range in place; its target is its source and its weights, pivot, exposure and saturation are the defaults.
- `source`: [number -0.5..0.5, number -0.5..0.5]
- `target`: [number -0.5..0.5, number -0.5..0.5]
- `locked`: boolean (default false)
- `range`: number 0.01..0.25 (default 0.02)
- `shadows`: number 0..1 (default 1)
- `highlights`: number 0..1 (default 1)
- `pivot_ev`: number -6..6 (default 0)
- `exposure_ev`: number -2..2 (default 0)
- `saturation`: number -1..1 (default 0)

### white_balance
Auto, or Kelvin and tint (the UI steps Kelvin by 50; positive tint is magenta).

# Additions to the catalogue (facts from the specs that the schema does not yet carry)

- **Nodes stack.** Each node works on the previous node's OUTPUT (Input, then Main, then node 2 ... in link order). A node at its defaults changes nothing: an all-zero node is not a reset, it just passes Main's result through. To undo something an earlier node did to a region, the later node must push the other way (see GUIDE.md). Auto exists only in Main: elsewhere it reads as 0.
- **Field spellings differ by place.** Input exposure: `{"kind":"manual","ev":x}`. Grade fields (`contrast`, `highlights`, `shadows`, `black`, `saturation`): `{"kind":"manual","value":x}`; `brightness` and `white` are bare numbers. Trims are bare numbers. Shadows/highlights wheels: `{"kind":"manual","point":[a,b]}`; midtones: bare `[a,b]`. Object mask points: `[x, y, true|false]` (booleans, not 1/0).
- **Colour plane and hue (NODE hue).** Colour Uniform `target.hue_deg`, a Colour range row's `center [a, b]` and the colour warp's pins live in the pipeline's chroma plane (LogC4/AWG4 code values): hue counter-clockwise from +a, **red 0°, yellow 60°, green 120°, cyan 180°, blue 240°, magenta 300°** nominally. Colour Uniform `saturation` is 100 × the chroma (`√(a² + b²)`), so a Colour range `center` of length 0.1 is saturation 10. A Colour range `center` for node hue h and length r is `[r cos h, r sin h]`. At 100 % hue compress, colours more than 90° from the target are only partly pulled and beyond 150° not at all.
  **The measuring tool reports DISPLAY hue** (CIELAB of the JPEG), which is a different angle: a target of node hue 70 landed at display hue about 124 in a test. Never type a display hue measured with `measure.py` into a target or a centre. Convert it with `python3 -I tools/hue_map.py display2node <display_hue>` (and `node2display` to check), which interpolates the table measured in `effects.md`. Display hue also depends a little on the pixel's lightness and chroma, so read the result back by measuring the render, and correct once.
- **How strong each control is** is measured in `effects.md` (generated by `tools/calibrate.sh`): what +1 step of exposure, temperature, tint, contrast, brightness, highlights, shadows, white, black, saturation, the three colour-balance wheels and the RGB curves does to a neutral region and to skin. Read it before choosing a number; do not guess. Rough orders: trims `temperature`/`tint` and the colour-balance wheels are WEAK (tens of units to see a change); RGB curve points are STRONG (a midpoint move of 0.01 is visible, 0.06 is a heavy cast).
- **Mixers** (`parallel`, `layer`) have inputs `picture.1` … `picture.N` and one output `picture`; correctors, Colour Uniform, Film and Blur nodes have an input `picture` and outputs `picture` and `key`.
- **Film stocks** for a Film node: see `ym film list` (ids in the first column).
- **Masks available on this machine:** object (SAM: points `[x, y, positive]` in fractions of the picture, or a box), background (blur map), depth, linear, radial, brush, color_range, brightness_range. Subject and People are not available here (they need a Mac).
- **Not usable on this machine** (the settings are valid, the render is refused): a **Face Refinement** node ("the face models are missing"), and **Subject** and **People** mask rows (they need a Mac). Do not use them. Every other node kind and mask kind in the examples renders here (checked). **Blur** is accepted but passes the picture through until its render step lands, so it changes nothing yet.
- **Mask rows** can be `"mode": "subtract"` to cut one selection out of the rows before it (for example a falloff minus the people). A row that is a subtract FIRST in its group reads "the whole photo, minus this". Colour range and Brightness range rows are ranges: they do not add to the shapes, they keep only their part of what the shape rows selected (`m = R × K`). A node with only a range row is "everywhere the range says".
- **Brightness range does not read the picture you see.** `low`/`high` are LogC4 code values of the luma of the node's INPUT picture (the picture before this node: for node 2 that is Main's output; mid grey is 0.2784, the top code is 1.0), and `softness` widens the edges on the dark side only: the mask rises over `[low − q, low]` and falls over `[high, high + q]`, `q = max(0.25 × softness, 0.02)`. See the finding below for why it can miss a clipped sky.

## Selecting a bright or white sky (Brightness range): what went wrong and how to do it
Tested on a photo whose sky is white in the render (display L* 99.7), with the node after Main:
- **The row's numbers are LogC4 code values of the node's input, not display brightness.** That sky sits at code **0.7 to 0.8** (a band of 0.7 to 0.8 selected it completely; 0.5 to 0.7 and 0.8 to 1.0 did not). White building walls (L* 83) sat near 0.5, a red brick wall (L* 65) lower. A `low` of 0.9 or 0.95, chosen because the sky "looks like 1.0", selected nothing on this photo (the mask was empty: 0 % of the frame).
- **The default row (`low` 0.35, `high` 1, `softness` 0.5) DID select the sky completely** (a real -4 EV probe through it darkened the sky fully). It looked unselected only in the old mask picture: the display compresses highlights, so a -4 EV probe takes a white sky from L* 99.7 only to about 91, and a plain brightness ratio read that as a 25 % mask. `mask.sh` now divides by the same probe without masks, which shows the sky as selected.
- **How to select a bright sky:** keep `high` at 1.0 (nothing is brighter than the top code); set `low` below the sky's code and above the things you do not want. Start at `low` 0.6, `softness` 0.3, look at `mask.sh`, and move `low` by 0.1 until the walls drop out and the sky stays in. A sky that is white but whose clouds or the buildings next to it are only a stop darker is better selected by shape or object rows (a Linear row down from the top, or an Object row with points on the sky) combined with a Brightness range: rows of different kinds multiply, so "a linear mask from the top AND the bright tones" selects the bright sky only. Set `"combine": "intersect"` when you want two shape rows to overlap rather than add.
- **The code depends on every node before this one.** If node 2 follows an exposure change in Main, or Main's highlights are pulled down, the sky's code is lower than in the Auto picture. Look at the mask after you change Main, not before.
- **Read the mask picture as a probe, not a photograph.** Mid grey in the mask picture means "this pixel could not be measured" (pure black or clipped both ways), not "half selected".

## Found while grading (round 4)
- **Linear row direction.** At `angle_deg` 0 a Linear row selects the part of the picture ABOVE its line; at 90 it selects the part to the RIGHT. Add 180 to select the other side, or set the row's `invert`.
- **Object rows on a standing person.** Points alone can give a mask that stops at the waist or misses the legs. Give a `box` around the whole person together with the points (points on head, hair, torso and legs).
- **Colour range centres are short vectors.** A typical garment or object sits 0.05 to 0.15 from the centre of the chroma plane; a centre 0.30 long selected nothing on a blue garment. Measure the colour, convert it with `hue_map.py range`, and keep the length in that range unless the colour is very saturated. A colour range on a striped or patterned garment catches only the stripes near its centre: use an Object row for such things.
- **Sizes are fractions of the photo's long edge.** A mask row's `feather` and `grow`, a brush's `size` and a Radial's `radii` are measured in fractions of the long edge of the photo frame, so 0.01 is 1 % of the long edge (about 8 pixels at 768 px). On an Object, People, Subject, Background or Depth row a feather of 0.005 to 0.02 is a soft edge; 0.1 or more spreads the node's change far outside the selection (a visible halo) and lets the surroundings' change onto the selection. On a Linear or Radial row the feather is the width of the gradient, and large values (0.2 to 0.5) are normal.

## Found while grading (round 5)
- **Colour Uniform compression flattens what it touches.** `compress.lightness` pulls every selected pixel toward the target's lightness, and `compress.saturation` toward its saturation. At 90 % on a garment, the folds and shading disappear and the garment looks like a flat paint fill, even though its median colour matches. On anything with shading, use `compress.hue` (up to 100), `compress.saturation` at most 50, `compress.lightness` 0, and set the level with the node's exposure.
- **Colour Uniform target saturation is not display chroma.** The node's saturation is 100 × the pipeline's chroma, and the display chroma that `measure.py` reports is much larger and not proportional: in two tests a target of 4 gave a display chroma of about 37, and a target of 24 gave about 69. Start at 2 to 6, render, measure, and correct.
