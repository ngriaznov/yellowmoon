# Additions to the catalogue (facts the schema does not carry)

- **The inner graph.** You answer the graph inside the Reference Grade container: `{"items":[...],"links":[...]}`. It has the inner Input (`{"id":"input"}`) and Output (`{"id":"output"}`), which are fixed and have no settings, and at most 32 nodes of your own, numbered from 1 with ids of your own (they are not the photo's ids). **There is no Main inside**: Main belongs to the photo and is not yours to change. Every node you add needs its `kind`. A container cannot hold another container. If you give `links` they replace the default chain, so list every link, Input to Output, completely; the Output takes exactly one picture link. A node that nothing reads is allowed but wasted.
- **The shape of a whole answer.**
<!--if people-->
  ```json
  {"items": [{"id": "input"},
             {"id": 1, "kind": "corrector", "name": "Global look", "trim": {"exposure_ev": -0.6, "temperature": 40}},
             {"id": 2, "kind": "corrector", "name": "People", "trim": {"exposure_ev": 0.2},
              "masks": {"items": [{"kind": "people", "feather": 0.01, "grow": 0, "refine": 0.6}]}},
             {"id": "output"}],
   "links": [{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
             {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
             {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]}
  ```
  The People node uses a People row: it finds every person, with no points. Where one person needs a different change from the others, use an Object row for that person (a `box` around the whole person and points on it) instead.
<!--else-->
  ```json
  {"items": [{"id": "input"},
             {"id": 1, "kind": "corrector", "name": "Global look", "trim": {"exposure_ev": -0.6, "temperature": 40}},
             {"id": 2, "kind": "corrector", "name": "People", "trim": {"exposure_ev": 0.2},
              "masks": {"items": [{"kind": "object", "box": [0.12, 0.10, 0.40, 1.0], "points": [[0.2, 0.15, true]], "feather": 0.01, "refine": 0.6}]}},
             {"id": "output"}],
   "links": [{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
             {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
             {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]}
  ```
  This computer has no People row, so the People node uses an Object row: a `box` around the whole person and points on head, hair and body, one row per person.
<!--end-->
  The reasons for the nodes go in the answer's `notes`, by node id, not in the graph.
- **Nodes stack.** Each node works on the previous node's OUTPUT (Input, then node 1, node 2 ... in link order). A node at its defaults changes nothing: an all-zero node is not a reset, it just passes the picture through. To undo something an earlier node did to a region, the later node must push the other way. Auto reads as 0 everywhere inside.
- **Field spellings differ by place.** Grade fields (`contrast`, `highlights`, `shadows`, `black`, `saturation`): `{"kind":"manual","value":x}`; `brightness` and `white` are bare numbers. Trims are bare numbers. The shadows and highlights wheels: `{"kind":"manual","point":[a,b]}`; midtones: bare `[a,b]`. Object mask points: `[x, y, true|false]` (booleans, not 1/0).
- **Colour plane and hue (NODE hue).** Colour Uniform `target.hue_deg`, a Colour range row's `center [a, b]` and the colour warp's pins live in the pipeline's chroma plane (LogC4/AWG4 code values): hue counter-clockwise from +a, **red 0°, yellow 60°, green 120°, cyan 180°, blue 240°, magenta 300°** nominally. Colour Uniform `saturation` is 100 × the chroma (`√(a² + b²)`), so a Colour range `center` of length 0.1 is saturation 10. A Colour range `center` for node hue h and length r is `[r cos h, r sin h]`. At 100 % hue compress, colours more than 90° from the target are only partly pulled and beyond 150° not at all.
  **The pictures and tables you are sent show DISPLAYED hue** (CIELAB of the picture as the person sees it), which is a different angle: a target of node hue 70 landed at a displayed hue of about 124 in a test. Never type a displayed hue into a target or a centre. Convert it with the hue map (control strengths and hue map), and read the result back by measuring the render.
- **Mixers** (`parallel`, `layer`) have inputs `picture.1` … `picture.N` and one output `picture`; correctors, Colour Uniform, Film and Blur nodes have an input `picture` and outputs `picture` and `key`. A Parallel adds the change each branch makes to the picture they started from; a Layer blends its inputs over each other through the mask of the node that feeds each one.
- **Mask rows** can be `"mode": "subtract"` to cut one selection out of the rows before it (for example a falloff minus the people). A row that is a subtract FIRST in its group reads "the whole photo, minus this". Colour range and Brightness range rows are ranges: they do not add to the shapes, they keep only their part of what the shape rows selected. A node with only a range row is "everywhere the range says". Rows of different kinds multiply: "a linear mask from the top AND the bright tones" selects the bright sky only; set `"combine": "intersect"` when you want two shape rows to overlap rather than add.
- **Linear row direction.** At `angle_deg` 0 a Linear row selects the part of the picture ABOVE its line; at 90 it selects the part to the RIGHT. Add 180 to select the other side, or set the row's `invert`.
<!--if people subject-->
- **People and Subject rows find their selection themselves and need no points.** A People row selects every person in the photo at once, hair, beard and small children included; a Subject row selects the photo's main foreground subject (a person, an animal, a product, with what they hold). Their fields are `feather`, `grow` and `refine` (see the rows below); use `feather` 0.005 to 0.02, `grow` 0 and `refine` 0.5 to 0.7 for a tight edge. Examples: `{"kind":"people","feather":0.01,"grow":0,"refine":0.6}` and `{"kind":"subject","feather":0.01,"grow":0,"refine":0.6}`. The mask picture shows exactly what they found: look at it, and if a person or part of the subject is missing, add an Object row (box and points) for it, or change `grow` and `refine`.
<!--else if people-->
- **A People row finds every person itself and needs no points.** It selects every person in the photo at once, hair, beard and small children included. Its fields are `feather`, `grow` and `refine` (see the row below); use `feather` 0.005 to 0.02, `grow` 0 and `refine` 0.5 to 0.7 for a tight edge. Example: `{"kind":"people","feather":0.01,"grow":0,"refine":0.6}`. The mask picture shows exactly what it found: if a person is missing, add an Object row (box and points) for that person.
<!--else if subject-->
- **A Subject row finds the photo's main foreground subject itself and needs no points.** Its fields are `feather`, `grow` and `refine` (see the row below); use `feather` 0.005 to 0.02, `grow` 0 and `refine` 0.5 to 0.7 for a tight edge. Example: `{"kind":"subject","feather":0.01,"grow":0,"refine":0.6}`. The mask picture shows exactly what it found.
<!--end-->
- **Brush rows are the last choice.** Use a detector row first (People, Subject, Object, as this catalogue lists them), and a Brush row only for a part they cannot select after their own controls were tried, or for something no detector can name. A Brush row has `strokes`, a list of `{"size": 0.03, "hardness": 0.5, "erase": false, "points": [[x, y], ...]}`: `size` is the brush's diameter as a fraction of the photo's long edge (0.001 to 0.25), `hardness` is 0 to 1, `erase` removes what earlier strokes painted, and each point is `[x, y]` as fractions of the photo's width and height from its top left (0 to 1). It also has `mode` (`add` or `subtract`), `feather` and `grow`. Paint only the part concerned, next to the detector's row, and check the mask picture, because you place strokes without seeing an outline. A Brush row the person added may be in the graph you receive: leave it as it is.
- **Object rows on a standing person.** Points alone can give a mask that stops at the waist or misses the legs. Give a `box` around the whole person together with the points (points on head, hair, torso and legs). The box and the points of one element go in ONE Object row, never in two (two rows are two separate selections that only add up and give a coarser outline).
- **Sizes are fractions of the photo's long edge.** A mask row's `feather` and `grow`, a brush's `size` and a Radial's `radii` are measured in fractions of the long edge of the photo frame, so 0.01 is 1 % of the long edge. On an Object, People, Subject, Background or Depth row a feather of 0.005 to 0.02 is a soft edge; 0.1 or more spreads the node's change far outside the selection (a visible halo). On a Linear or Radial row the feather is the width of the gradient, and large values (0.2 to 0.5) are normal.
- **Colour range centres are short vectors.** A typical garment or object sits 0.05 to 0.15 from the centre of the chroma plane; a centre 0.30 long selected nothing on a blue garment. Convert the colour's displayed hue with the hue map and keep the length in that range unless the colour is very saturated. A colour range on a striped or patterned garment catches only the stripes near its centre: use an Object row for such things. A Colour range reads chroma only: it cannot tell a shadow from a highlight.
- **Colour Uniform target saturation is not displayed chroma.** The node's saturation is 100 × the pipeline's chroma, and the displayed chroma is much larger and not proportional: in two tests a target of 4 gave a displayed chroma of about 37, and a target of 24 gave about 69. Start at 2 to 6, render, measure, and correct. **Colour Uniform compression flattens what it touches**: `compress.lightness` pulls every selected pixel toward the target's lightness, and `compress.saturation` toward its saturation. At 90 % on a garment, the folds and shading disappear. On anything with shading use `compress.hue` (up to 100), `compress.saturation` at most 50, `compress.lightness` 0, and set the level with the node's exposure. It does nothing without a target and at least one compress amount above 0.
- **A node's `key` output** carries its mask. Linked to another node's `key` input it becomes one more region of that node's mask, so one selection can drive several nodes without being drawn twice.

## Selecting a bright or white sky (Brightness range): how to do it

- **The row's numbers are LogC4 code values of the node's input, not display brightness.** A sky that is white in the displayed picture sat at code **0.7 to 0.8** in a test (a band of 0.7 to 0.8 selected it completely; 0.5 to 0.7 and 0.8 to 1.0 did not). White building walls sat near 0.5, a red brick wall lower. A `low` of 0.9 or 0.95, chosen because the sky "looks like 1.0", selected nothing.
- **The default row (`low` 0.35, `high` 1, `softness` 0.5) selected such a sky completely.** To select a bright sky keep `high` at 1.0 (nothing is brighter than the top code); set `low` below the sky's code and above the things you do not want. Start at `low` 0.6, `softness` 0.3, look at the mask picture, and move `low` by 0.1 until the walls drop out and the sky stays in.
- **A sky whose clouds or neighbouring buildings are only a stop darker** is better selected by shape rows (a Linear row down from the top, or an Object row with points on the sky) combined with a Brightness range: rows of different kinds multiply, so "a linear mask from the top AND the bright tones" selects the bright sky only.
- **The code depends on every node before this one.** If this node follows an exposure change, or the highlights were pulled down, the sky's code is lower than in the picture you were first sent. Look at the mask picture again after you change an earlier node.
- **Read the mask picture as a picture of the selection**: white is selected, black is not, grey is partly.

## Limits

- At most 32 nodes of your own; at most 64 mask rows per node; at most 256 object points per row; at most 8 inputs on a mixer; one link into each input.
- The nodes and mask kinds listed in this catalogue are the ones this computer can make. A graph that uses anything else is refused.
