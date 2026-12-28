# 35 · Reference Grade by a coding agent

Reference Grade is a node that matches the photo to a reference picture the way a colourist would, by building a small graph of ordinary Yellowmoon nodes inside itself. The person's own coding agent (Claude Code or Antigravity's `agy`, `docs/22`) does the building: Yellowmoon shows it the photo, the reference, its renders, pictures of its masks and measured tables, and the agent answers with the nodes, their masks and their settings, round after round, until it decides the grade is done. The result is not a black box: the node is a container that the person can **open**, to see every node the agent made, what each one does and why, and change any of them. It replaces the numeric Reference Grade of `docs/34` (the owner, 2026-12-01).

**Status: built and released** (planned in AG-01, 2026-12-03; first in 0.2.5-beta.3, stable in 0.2.5, 2026-12-04). **The owner took every recommended answer the same day (AG-H1, "Go with recommendations, make the mock-ups"; §15.1). Open: question 10 (skin under a near-colourless look, which had no recommendation) and question 11 (the version). The mock-ups are AG-02.** The proof of concept and the rules this spec builds on are in `research/rg-agent-2026-12-01.md` and `research/rg-agent/`; models that might help were researched in `research/reports/Colour grading models for agent RG.md` (none ships; §1.2).

**In short.**

- **A container node** (§2). A new kind, `agent_grade`, shown as **Reference Grade**. It holds its own inner graph (Input, ordinary numbered nodes with their masks and links, Output) in the same JSON shape as the photo's graph. It has a Strength and the usual Bypass. In the photo's graph it is one card.
- **The core renders it by inlining** (§3): at plan time the inner nodes are put in the container's place, so they render exactly as the same nodes placed in the graph by hand. Nothing new runs on the GPU; app and `ym` stay byte-identical.
- **Seeing what was generated** (§4). Double-click the card, press Enter, or click **Show nodes** to go inside. The node view then shows the inner graph with a breadcrumb (*Graph › Reference Grade*), every inner node with its thumbnail, its name and the agent's one-line reason, its panel and its mask. Esc or the breadcrumb goes back. The person may change anything inside. **Ungroup** turns the inner nodes into ordinary nodes of the photo's graph.
- **The grade** (§5) runs in rounds: a structure pass, then up to six rounds. Each round Yellowmoon renders, measures and asks; the agent answers the whole inner graph, a note per node and whether it is done. Yellowmoon validates every answer. An error, a timeout or a bad answer puts back the last good inner graph and says what went wrong (the owner's rule). The whole grade is one undo step; the rounds stay in a list for the session, and any round can be put back.
- **Yellowmoon measures, the agent decides** (§6): renders on the GPU when there is one, mask pictures, crops of every person, a gap table per element against the reference and a shading check, all in Rust. The node catalogue the agent reads is **generated from the settings schema at run time**, so new node kinds need no change here.
- **Providers** (§7): only Claude Code and `agy`, only when one is chosen in Preferences › Auto grading, with its own one-time consent. Each round is one fresh run of the person's program; Yellowmoon opens no connection (rule 7). The program's default model is used (the owner, 2026-12-01).
- **The reference** is chosen as in `docs/34` (an image file or a photo in the strip) and is **never stored** (§9).
- **`ym`** renders documents with the node like any other and gets `ym grade` to run a grade from the command line (§10).
- **The numeric Reference Grade leaves** (§12): its fit, hue curves, element grades, kernel row, network file, tabs, CLI flags and golden entry. Its reference reading, its segmenter and its colour measures stay and are reused.

## 1. What it does

### 1.1 The owner's decisions (2026-12-01 and 2026-12-03)

| Decision | Where it lands |
|---|---|
| Reference Grade uses the coding agent chosen for Auto grading; only Claude Code and `agy`; none chosen, no grading (the Add node entry is shown disabled with what it needs; the owner, 2026-12-03, AG-H2) | §2.5, §7 |
| The node holds a subgraph of ordinary Yellowmoon nodes, a "mini Yellowmoon" | §2 |
| A first pass decides the structure; editing follows; the panel reports progress | §5.1, §8 |
| When done, the node can be opened or expanded to see the generated graph ("It needs to be expandable so users can navigate inside to see what was actually generated", 2026-12-03) | §4 |
| The default model of each agent; the model decides when it is done | §5.5, §7.4 |
| An error reverts to the previous subgraph and shows the error | §5.4 |
| The node catalogue is metadata, so new node kinds work without changing the node | §6.5 |
| Renders prefer the GPU | §6.1 |
| Drop the numeric Reference Grade of the betas altogether; build on 0.2.4 | §12 |
| Haiku-class models are not used ("we don't be using haiku") | §7.4 |

### 1.2 What it reuses, and what it does not

- **From `docs/22`:** program discovery, version and sign-in checks, the process runner (process groups, job objects, the environment profile, temp folders, redaction, cancel), the fakes `ym-fake-claude` and `ym-fake-agy`, the consent pattern and the rule-7 test. New: a multi-picture **round request** (§7.1); today's request is one picture in, fixed Auto fields out.
- **From `docs/34`:** reading a reference (file types, ICC, black bars, sizes; `crates/ym-core/src/reference.rs`), a strip photo as a reference (`Renderer::reference_snapshot`), the chooser UI (Image file… and Photo in the strip), the fit's progress and cancel plumbing as a pattern, the EoMT segmenter (`crates/ym-ml/src/eomt/`) as the element finder for measuring, and the CIELAB measures of `crates/ym-color/src/refgrade/measure.rs`.
- **From `docs/23`:** the graph, its patches and checks, `Stop::Picture` and `Stop::Mask` (`crates/ym-color/src/plan.rs`), node thumbnails (`Renderer::node_thumbnails`), the mask view.
- **From the proof of concept:** the agent's brief, the catalogue additions, the control-strength table, the hue map, the gap and shading tables (`research/rg-agent/`), rewritten for the product (§6). The Python tools never ship (rule 6).
- **No outside model.** The research of 2026-12-02 found no grading model that can ship (licences, sizes, display-referred training); none is used.

### 1.3 Not in this version

Showing the inner nodes inline in the photo's graph (an "expand in place" frame; §4.8). Containers inside containers. Masks on the container itself. A relight node (the agent must not reshape light on people; it waits for that node). **The Relight node is specified** (`docs/36`, milestone RL, 2026-12-07) and **the owner's answer (2026-12-08) is "Not until we develop the node"**: the agent does not get it now; the kind is added to the exclusions of §2.2 when it is built (`docs/36` §6.6, RL-18), and the owner decides once the node is built and seen on real photos (RL-H3). Grading several photos at once. A memory of the person's corrections across photos (rule 4). Apple Intelligence as the grader (one picture, 30 s, fixed fields; `docs/19`).

## 2. The node: a container

### 2.1 Format

```json
{
  "id": 4, "kind": "agent_grade", "name": "Reference Grade", "bypass": false, "pos": [3, 0],
  "strength": 1,
  "summary": "A warm, low-key look with crushed blacks and muted greens; faces kept warm.",
  "graph": {
    "items": [
      { "id": "input" },
      { "id": 1, "kind": "corrector", "name": "Global look", "note": "Warm the frame and lower its key to the reference's.", "trim": { "exposure_ev": -0.6, "temperature": 40 } },
      { "id": 2, "kind": "corrector", "name": "People", "note": "Keep both faces warm and a little lighter than the frame.", "trim": { "exposure_ev": 0.2 },
        "masks": { "items": [ { "kind": "object", "box": [0.12, 0.10, 0.40, 1.0], "points": [[0.2, 0.15, true]], "feather": 0.01, "refine": 0.6 } ] } },
      { "id": "output" }
    ],
    "links": [
      { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
      { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
      { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ]
  }
}
```

- `strength`: 0 to 1, default 1. The container's result is mixed with its input picture exactly as a Layer node in Normal mode mixes at that opacity (`docs/25`), so 0 is the input and 1 the inner graph's result.
- `summary`: the agent's sentence for the look, at most 240 characters; empty until graded.
- `graph`: the inner graph, the same JSON shape as the photo's `nodes` (`docs/23` §3). Read over a default inner graph of Input → Output (a container with nothing inside passes its picture through).
- `note`: a new optional field on **every** numbered node, inside or outside a container, at most 240 characters, plain text. The agent writes its reason for each node there; the person can write their own. It renders nothing.
- Nothing else is stored: no reference, no provider, no model name, no round history, no time (§5.7, §9).

### 2.2 The inner graph

- **Ids** are the inner graph's own, 1 to 2^31−1; they do not share the photo's id space. A path names an inner node: `(4, 2)` is node 2 inside container 4.
- **Input and Output** are fixed, have no settings and stand for the container's ports: the inner Input offers the picture (and key) arriving at the container; the inner Output takes the picture the container gives on. The Output needs exactly one picture link, as in the photo's graph.
- **No Main inside.** Main is the photo's (it carries Auto, `docs/23`); every inner node starts at 0 and adds to what comes in, as every non-Main node does. The agent never edits nodes outside its container.
- **Allowed kinds** are every numbered kind except `agent_grade` (no nesting in this version) and except the kinds this machine cannot render (Face Refinement without its models). Mask kinds are those `ym doctor` lists as available (no Subject or People off a Mac).
- **Limits:** at most 32 inner nodes; the container counts as one of the photo's 64; every other limit of `docs/23` §3.5 applies inside (masks, points, links, one link per input, no cycles; dead branches allowed).
- **Checks** are `NodeGraph::check` run on the inner graph with the rules above, plus a new error for a container inside a container. A patch that breaks them changes nothing (`docs/23` §3.7).

### 2.3 Ports, Bypass and Strength

The container has the ports of a corrector: picture and key in, picture and key out. The key arriving at the container is the inner Input's key; the container's key out is what the inner Output's key port receives, or, with nothing linked there, the key that came in. Bypass passes the picture and key through. Strength is §2.1.

### 2.4 The card

One card like any node: its name, the thumbnail of the container's output, its number chip, a **stack glyph** that says it holds nodes, a small count ("5 nodes", "Empty"), and a state badge: *Not graded*, *Grading · 3 of 6*, *Graded*, *Stopped* (a cap or Cancel ended it before the agent said it was done) or *Error* (the run failed and the last good round was put back). A double-click anywhere on the card but its name opens it (§4.2); a double-click on the name renames it, as today. The panel head shows the same count under the name (never the word "container").

### 2.5 When it is offered

Add node › **Reference Grade**, "Match a reference picture with Claude Code or Antigravity.", is always listed. It can be chosen only when the effective Auto provider is `claude` or `agy` (`AutoStatus.effective`, `docs/22` §10.4; checking or unavailable providers do not count); otherwise it is disabled and its line reads "Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.", so a person without one learns that it exists (the owner, 2026-12-03, AG-H2). A document that already holds the node renders, opens and can be edited anywhere; only **Grade** needs the provider, and says so when it is missing (§8.1).

## 3. Rendering: inlining

### 3.1 The flat plan

The compiler never sees a container. `plan_graph` (`crates/ym-core/src/pipeline/color.rs`) replaces each live container by its inner nodes, with plan-internal ids made from the path, before `compile_with`:

- the links into the container's ports go to whatever the inner Input feeds;
- whatever feeds the inner Output goes where the container's outputs went;
- Strength below 1 adds one implicit mix step, the Layer node's Normal-mode maths, between the container's input and the inner result;
- Bypass, or an inner graph of Input → Output, inlines nothing.

Topological order, fusion, registers and spatial steps are then exactly those of the same nodes placed in the graph by hand. Ties inside a container break by the inner `pos`, then the inner id, in the container's place in the outer order.

### 3.2 Keys and caches

The grade key (`GradeKey`, `nodes_key`) includes the whole inner graph and Strength. `name`, `note`, `summary` and `pos`, inside or out, re-run nothing (`docs/23` §3.7). Raster mask planes keep their keys with the path in place of the node id.

### 3.3 Thumbnails and mask view inside

`node_thumbnails` returns one picture per inner node (the picture at that node within the whole photo's graph, through the Output), keyed by path. `MaskView` gains an optional `inner` id; the mask view of an inner node compiles to `Stop::Mask` at its plan id. Show mask, the eye and Mask only work inside as outside.

### 3.4 Same bytes

A container's render is bit-identical on the CPU to the same nodes placed inline by hand, and within today's tolerances on a device; app and `ym` give the same bytes (rule 6). `PIPELINE_VERSION` takes a minor step for the new kind and the `note` field (§12 removes the numeric node's row in the same version). One golden entry, `node-agent-grade` (as built, §19: two inner correctors, the second under an inverted Radial row, at Strength 0.7; no Object row, since the golden set renders without model weights).

## 4. Seeing what was generated

### 4.1 Closed

In the photo's graph the container is one card (§2.4). Selecting it opens its panel (§8). The photo above always shows the whole graph's result.

### 4.2 Going inside

Any of: double-click on the card (not on its name); Enter with the card selected; **Show nodes** in the panel; a node's name in the panel's Nodes tab (which also selects that node). The node view then shows the inner graph:

- **Breadcrumb** in the graph toolbar after Delete, before the photo switcher: *Graph › Reference Grade* (the container's name), each part a button, so Add node, Bypass and Delete stay where they are (the owner, 2026-12-03, AG-H2).
- **The inner Input and Output** as the usual Input and Output markers, labelled *In* and *Out*.
- **Every inner node** as an ordinary card: name, thumbnail, chip (*4·1*, *4·2*, …: the container's number and the inner one), glyphs, and the agent's note as the card's tooltip and under the name in its panel head, at most three lines there (the whole note in the tooltip). The person edits a note with a double-click on it in the panel head, as the name is renamed, or More › Edit note.
- **The panel** of the selected inner node is the node's usual panel with all its tabs, its masks and Show mask. The first inner node is selected on entry.
- **The toolbar** keeps Add node, Bypass, Delete, Show mask and Expand; Add node adds inside.
- **The zoom** is Fit on entry, so every inner node shows (five cards and In and Out need about 1,200 px at 100 %).

### 4.3 What the person sees and can do inside

Everything an ordinary graph allows: read every setting and mask, look at each mask on the photo, move cards, rename, bypass a node to see what it does, change settings, add, delete and relink nodes. Changes are ordinary patches of the inner graph (§11) and ordinary undo steps. While a grade runs, the inside is read-only: the cards and panels show the agent's latest round live, and the controls say "Grading… Cancel to edit."

### 4.4 Leaving

The breadcrumb's *Graph*, Esc (when no menu, drag or text field holds it), or Backspace with nothing selected. The container is selected again in the photo's graph. Switching photos leaves first.

### 4.5 Ungroup

More (⋯) › **Ungroup nodes**: the inner nodes become ordinary nodes of the photo's graph in the container's place, with new ids, their links rewired and their notes kept; Strength below 1 becomes a Layer node **"Strength"** in Normal mode at that opacity over what fed the container, with the inner result reaching its second input through a one-input Parallel node **"Pass"** (a Layer reads an input with the mask of the node that feeds it, and the container's Strength is the opacity alone; the Pass carries the picture on with no mask), so the render does not change by a bit. One undo step. The grade's round history (§5.7) goes with it.

### 4.6 Keyboard and screen readers

Enter on a container goes in; Esc goes out; the breadcrumb is a `nav` with `aria-label="Graph path"`; the inner graph region announces "Inside Reference Grade, 5 nodes". The focus-order goldens of `docs/28` get the inside view and the breadcrumb.

### 4.7 Copy and paste

Copy on a container copies it whole; Paste in the photo's graph makes a new container. Inner nodes copy and paste like ordinary nodes, inside the same or another container, or out into the photo's graph. A container cannot be pasted inside a container.

### 4.8 Later: in place

Showing the inner nodes inside a frame in the photo's graph, without going in, is later work (§1.3); going inside is the one way in this version.

## 5. The grade

### 5.1 Stages

1. **Prepare** (no agent, a few seconds). Read the reference (§9). Render the **before** picture: the photo through the whole graph with this container bypassed, at 768 px on the long edge, through the person's Output. Find the elements of the before picture and the reference (§6.2). Measure both (§6.3).
2. **Structure pass** (round 0). The agent gets the brief, the catalogue, the tables, the before picture, the reference and the current inner graph (empty for a first grade), and answers its reading of the look, its pairing of elements, and the first inner graph with names, masks, notes and starting values.
3. **Rounds 1 to 6.** Yellowmoon validates and renders the inner graph, makes its mask pictures and crops, measures, and asks again with the round's pictures and tables and a short history of the earlier rounds. The agent answers the next inner graph, the notes, a sentence on what it changed, and `done` with its reasons.
4. **End.** When the agent answers `done`, or the sixth round has been rendered, the last valid inner graph stays and the panel says how it ended (§8.1).

### 5.2 What a round sends

| Item | Form | Round 0 | Rounds 1 to 6 |
|---|---|---|---|
| The brief (§6.5) | system text | yes | yes |
| The catalogue (§6.5) | text | yes | yes |
| Control strengths and hue map (§6.5) | text | yes | yes |
| The reference | JPEG, 768 px | yes | yes |
| The before picture | JPEG, 768 px | yes | yes |
| The current render | JPEG, 768 px | no | yes |
| Mask pictures, one per inner node with masks, mask beside the node's input | JPEG, 512 px | no | yes, at most 8 |
| Crops of each person's head and shoulders, render beside before, 3× | JPEG | no | yes, at most 4 |
| The gap table and the shading table (§6.3, §6.4) | text | the reference's and the before picture's | the render's against both |
| The current inner graph | JSON | yes | yes |
| The history: each earlier round's sentence, its flags and the person's edits since the last round (§5.8) | text | no | yes |

At most 16 pictures a round. Nothing else leaves: no file name, path, metadata or original (as `docs/22` §2.2).

### 5.3 What the agent answers

One JSON object, checked against a schema built with the catalogue:

```json
{
  "look": "A warm, low-key look ...",
  "changed": "Lowered the frame 0.3 EV; pulled the sky toward teal.",
  "graph": { "items": [ ... ], "links": [ ... ] },
  "notes": { "1": "Warm the frame ...", "2": "Keep both faces warm ..." },
  "regions": [ { "name": "red bus", "box": [0.55, 0.40, 0.80, 0.70], "pair": "palette" } ],
  "done": false,
  "reasons": []
}
```

- `graph` is the **whole** inner graph, never a partial edit: it is small, and a whole answer is easy to check and to put back.
- `regions` names objects the agent wants measured by box from the next round (§6.3); elements Yellowmoon finds itself need no box.
- `done: true` needs `reasons`: one line per flagged row of the tables, saying why it stays (the accepted reasons of the brief).

### 5.4 Validation and the revert rule

An answer is applied only if it parses, matches the schema, and its inner graph passes §2.2 and renders. If it fails, the agent is asked once more in the same round with the errors in plain words ("Node 3 has a Subject mask, and this computer cannot make one."). If the second answer fails too, or the program fails (not installed, signed out, rate-limited, timed out, crashed), the grade stops: the inner graph goes back to the **last good round** (or to what it was before the grade, if no round got through), and the panel shows what happened, for example "Claude Code reported a rate limit. Your grade is back to round 3.", with the card's *Error* badge. Nothing is half-applied.

### 5.5 Done and the caps

The agent decides when it is done (the owner). Yellowmoon caps: the structure pass and **six rounds**; **5 minutes** per request; **30 minutes** per grade (§15, question 4; it was 20 until 2026-12-04). A request that was given only what was left of the grade and runs out of it ends the grade as a cap, not as an error (decision 88). At a cap, the last valid inner graph stays and the panel says "Stopped after 6 rounds" or "Stopped after 30 minutes". The final inner graph is the agent's last valid one, not one Yellowmoon picks by its numbers.

### 5.6 Cancel

Cancel (or Esc in the panel) stops the request in flight (`docs/22` §9.4) and keeps the last good round. Quitting cancels.

### 5.7 Undo and the round history

- The whole grade is **one undo step**: Undo puts back the inner graph from before the grade.
- Each round is kept **for the session** in the panel's Rounds tab: its number, a thumbnail, the agent's sentence, and its table summary ("14 of 16 rows in tolerance; no flags"). **Use this round** sets the inner graph to that round's (one undo step). The history is session memory only (rule 4): it is not saved, not copied, not in presets or albums, and closing the photo or quitting drops it.

### 5.8 Grade again and the person's edits

**Grade again** starts from the current inner graph, the person's edits included. The history tells the agent what the person changed since its last round ("You set node 2's exposure to +0.4; node 5 was deleted"), and the brief says the person's edits stand unless they make a reference gap worse, in which case the agent says so in its note. **Start over** (in Grade again's menu) empties the inner graph first. A grade never touches nodes outside its container.

## 6. Measurement and the agent's material

### 6.1 Pictures

- **Renders** go through the session's renderer with its device when there is one (the owner: GPU first), else the CPU (`docs/17` Auto policy); `ym grade` follows `--cpu` and `YELLOWMOON_GPU`. A headless call renders the whole photo at a given long edge to sRGB bytes: `Renderer::whole_picture` exists but runs without the device today; the grade's call uses the device.
- **Detector masks are made before a picture is drawn (AG-14).** A render or a mask picture of the grade makes the People, Subject and Object masks its rows need and waits for them, unlike the viewer (decision 94); a row that found nothing is said in the next round's material.
- **Mask pictures** come from a new headless call that compiles `Stop::Mask(path)` in Mask only style at 512 px; the node's input picture is drawn beside it. This replaces the proof of concept's ±4 EV probe renders: one render, exact, and white skies and black shadows read correctly.
- **Crops**: each person's box (§6.2), grown by a quarter, from a 1536 px render, beside the same crop of the before picture.

### 6.2 Elements

Elements are found on the before picture and on the reference: EoMT classes (sky, vegetation, water, ground, built, person; `crates/ym-ml/src/eomt/`, kept from `docs/34`), skin and hair from the shipped MediaPipe Selfie Multiclass model, people as instances from EoMT, or from Apple Vision People on a Mac. Regions the agent names by box (§5.3) are added from the next round. Pairing is by class (sky with sky, skin only with skin); an element the reference lacks is compared with the reference's colour in the same tone band and hue family (the proof of concept's `palette.py --near`).

### 6.3 The gap table

In Rust, a new module `ym_color::grade_check`, using the CIELAB code of `refgrade/measure.rs`: frame L\* p10, p50 and p90; colour by tone rank (the darkest 30 %, middle 40 % and brightest 30 %); and every paired element's median L\*, hue and chroma, against the reference. Tolerances as in the proof of concept: ΔL\* ≤ 5, Δhue ≤ 10° (judged only where both chromas are above 8), Δchroma ≤ 5. Palette regions (objects that take the reference's palette) are not judged on L\* against the reference. Display CIELAB of the 768 px sRGB pictures, so the gaps are what a person sees.

### 6.4 The shading table

For every element and region, against the before picture: spread (L\* p90 − p10) and own lightness, flagged *flattened* below 0.6 × min(frame ratio, 1), *harsher* above 1.7 × max(frame ratio, 1), *repainted* for a palette region whose lightness moved more than 8 L\* beyond the frame's own move (`research/rg-agent-2026-12-01.md` §5). Flags count like gaps.

### 6.5 The brief, the catalogue and the tables

- **The catalogue is generated at run time** from the settings schema compiled into the core (`crates/ym-core/schema/settings.schema.json`), restricted to the kinds and mask kinds of §2.2: every kind and field with its range, default and description, a JSON example of every kind and mask kind, then the additions. It is the proof of concept's `catalog.py`, rewritten in Rust. A new node kind appears in it with no change to Reference Grade. **The schema's descriptions become product text**: the units and meanings the proof of concept found missing are added (`research/rg-agent/schema-proposals.md`: mask feather and grow as fractions of the long edge, Brightness range in LogC4 codes, node hue against displayed hue, Colour Uniform's compression).
- **Masks (AG-13).** The brief orders the masks: a People row, then a Subject row, then Object rows, with gradients only for large areas and a Brush row last, only for what those cannot select (decisions 91 to 93). Brush stays in the catalogue on every machine, and the service refuses nothing the machine can make.
- **Data files**, ours, shipped in the bundle (`data/agent-grade/`): `brief.md` (the proof of concept's brief, rewritten for a loop where Yellowmoon measures and renders: no shell, no tools), `catalog-additions.md`, `effects.json` (what one step of each control does to a neutral and to skin) and `hue_map.json` (displayed hue to node hue). The last two are made by a Rust tool, `tools/agent-grade/calibrate`, from a synthetic scene, and carry the `PIPELINE_VERSION` they were made at; a test fails when they are older than the pipeline.

## 7. Providers

### 7.1 The round request

`ym-agents` gets a second request beside today's Auto request: `GradeRound { system, text, pictures, schema, timeout }` → the JSON answer or a failure kind (`docs/22` §9.1's kinds). It uses the same discovery, process runner, environment profile, temp folders, redaction, cancel and quit handling. One grade holds one of the provider's concurrency slots; its failures do not count toward Auto's breaker. Every round is a **fresh, stateless run**: the request carries everything (§5.2), and no program session is kept between rounds.

**As built (AG-08).** The request type is `ym_agents::GradeRound` and its runner `GradeRunner` (`crates/ym-agents/src/grade.rs`); §19 has the details. Settled where the text left it open: a runner owns no breaker, no probe and no advisor, so §16 decision 17 holds by construction, and the caller (AG-09) holds the provider's concurrency slot for the length of the grade; a runner has its own cancel handle, so Cancel stops that grade and never Auto grading, and quitting must cancel both; the program's path comes from the advisor's `AdvisorDetails::path`; the schema is the caller's when it is built with the catalogue (AG-07) and `grade_schema_text()` otherwise.

### 7.2 Claude Code

As `docs/22` §7.2 with these changes: no `--model` and no `--effort` (§7.4); `--max-turns 3`; the pictures as image blocks in the one stream-json user message, each labelled by a text block before it ("Reference:", "Before:", "Mask of node 2:"); the system prompt file is the brief; the schema as today. Limits that hold: 100 pictures and 10 MB of stdin per request (`research/cli-auto-2026-10-26.md` §2.2); a round of 16 JPEGs at 768 px is about 3 MB.

### 7.3 Antigravity (`agy`)

As `docs/22` §8.2: the pictures are files in the run's working folder (`reference.jpg`, `before.jpg`, `render.jpg`, `mask-2.jpg`, `person-1.jpg`, …) named with `@` in the prompt, `--sandbox`, the schema file, `--print-timeout` just under the request timeout, no `--continue`. It keeps the Experimental badge; that its pictures arrive in `-p` mode is still unverified (`docs/22` §19) and is checked in AG-08.

### 7.4 The model

The program's own default model is used: Yellowmoon passes no model and no effort (the owner, 2026-12-01). `YELLOWMOON_CLAUDE_MODEL` and `YELLOWMOON_AGY_MODEL` still override for development. The model that answered is read from the result (`docs/22` §7.3). A Haiku-class model failed in the proof of concept; when one answers, the panel says so ("Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code.") and the grade goes on.

### 7.5 Consent and what leaves the computer

A grade sends much more than Auto: several pictures a round, for up to seven rounds, and the reference. So it has its own one-time consent per provider, `grade_consent {claude, agy}` in `preferences.json` (a preference, allowed by rule 4), asked on the first Grade:

> **Grade with Claude Code?**
> Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Claude Code sends them to Anthropic, or to the service it is set up to use, with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run.
> [Cancel] [Grade with Claude Code]

`agy` gets the same with its names. `ym grade --auto-provider claude` is the consent for that run, as today (D16).

### 7.6 Rule 7

Yellowmoon opens no connection: the person's program does, with their sign-in. `crates/ym-agents/tests/no_network.rs` keeps covering `ym-agents` and `ym-cli`.

## 8. The panel

The container's panel has three tabs; inner nodes have their usual panels.

### 8.1 Grade

- **Reference**: the chooser of `docs/34` §9.2 (Choose reference… › Image file… or Photo in the strip), a thumbnail of the chosen reference, Clear. The picture is shown whole, letterboxed in its box whatever its shape (wide, square or tall), and the box keeps its height (128 px) before, during and after a grade, so a screenshot can show the reference and the result together (decision 90).
- **Grade** (primary), then **Grade again** with a menu holding **Start over**. Disabled without a reference, while grading, or without a provider ("Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.").
- **While grading**: a progress bar by round (*Round 3 of 6*; the structure pass reads *Reading the look*), the stage (*Preparing* · *Asking Claude Code* · *Rendering* · *Measuring*), the agent's last sentence, and **Cancel (Esc)**.
- **After**: the summary (the look), how it ended (*Graded in 4 rounds* · *Stopped after 6 rounds* · *Claude Code reported a rate limit. Your grade is back to round 3.* with the *Error* badge), **Strength**, and **Show nodes**.
- A model notice (§7.4) when it applies.

### 8.2 Rounds

The session's rounds (§5.7), newest first: thumbnail, *Round n* (the structure pass is *Structure*), the sentence, the table summary (amber when it has a flag), **Use this round** (or an off *In use* on the round in use); a quiet line says "Rounds are kept until you close this photo." Empty before a grade: "Rounds appear here while Reference Grade works."

### 8.3 Nodes

The inner nodes in plan order: chip, name, note, and a mask glyph. Clicking one goes inside with that node selected (§4.2). This tab is the quick answer to "what did it make?" without leaving the graph.

### 8.4 Copy

Short, plain sentences (AGENTS.md): no "AI", no exclamation marks, errors that say what happened and what to do. Every sentence of this section is in one table, `src/state/gradeCopy.ts` (AG-10, decision 80), and the three tables below are that file's: `gradeCopy.node.test.ts` fails when they differ. A `{name}` is filled in at run time (`{tool}` is *Claude Code* or *Antigravity*). Antigravity's consent body is the same with its names and its own line on where the pictures go.

**What the page says** (`COPY`):

<!-- copy:page -->
| Key | Text |
|---|---|
| `add.name` | Reference Grade |
| `add.item` | Match a reference picture with Claude Code or Antigravity. |
| `add.item.off` | Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading. |
| `tab.grade` | Grade |
| `tab.rounds` | Rounds |
| `tab.nodes` | Nodes |
| `count.empty` | Empty |
| `count.one` | {n} node |
| `count.many` | {n} nodes |
| `badge.not_graded` | Not graded |
| `badge.grading` | Grading · {round} of {of} |
| `badge.graded` | Graded |
| `badge.stopped` | Stopped |
| `badge.error` | Error |
| `ref.title` | Reference |
| `ref.none` | No reference |
| `ref.choose` | Choose reference… |
| `ref.menu.file` | Image file… |
| `ref.menu.photo` | Photo in the strip |
| `ref.clear` | Clear |
| `grade.title` | Grade |
| `grade.button` | Grade |
| `grade.again` | Grade again |
| `grade.again.menu` | Start over |
| `grade.hint.none` | Choose a picture to match. |
| `grade.hint.ready` | Press Grade to match the photo to this picture. |
| `grade.hint.provider` | Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading. |
| `grade.round` | Round {round} of {of} |
| `grade.round0` | Reading the look |
| `grade.stage.preparing` | Preparing |
| `grade.stage.asking` | Asking {tool} |
| `grade.stage.rendering` | Rendering |
| `grade.stage.measuring` | Measuring |
| `grade.cancel` | Cancel (Esc) |
| `grade.strength` | Strength |
| `grade.show` | Show nodes |
| `rounds.title` | Rounds |
| `rounds.hint` | this session |
| `rounds.empty` | Rounds appear here while Reference Grade works. |
| `rounds.round` | Round {n} |
| `rounds.structure` | Structure |
| `rounds.use` | Use this round |
| `rounds.inuse` | In use |
| `rounds.note` | Rounds are kept until you close this photo. |
| `nodes.title` | Nodes |
| `nodes.hint` | in the order they run |
| `nodes.empty` | Nothing inside yet. Choose a reference and press Grade. |
| `nodes.film` | Film |
| `nodes.row.aria` | Show node {chip} {name} inside Reference Grade |
| `inside.ro` | Grading… Cancel to edit. |
| `consent.title` | Grade with {tool}? |
| `consent.body.claude` | Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Claude Code sends them to Anthropic, or to the service it is set up to use, with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run. |
| `consent.body.agy` | Reference Grade sends Antigravity the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Antigravity sends them to Google with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run. |
| `consent.cancel` | Cancel |
| `consent.agree` | Grade with {tool} |
<!-- /copy:page -->

**What the core says and the page shows as it is** (`CORE_COPY`; §5.4, §5.5, §7.4, decision 59). The page never writes these; the mock repeats them:

<!-- copy:core -->
| Key | Text |
|---|---|
| `end.done` | Graded in {n} rounds |
| `end.done.one` | Graded in 1 round |
| `end.cap.rounds` | Stopped after 6 rounds |
| `end.cap.time` | Stopped after 30 minutes |
| `end.cancel` | Cancelled. Your grade is at round {n}. |
| `end.cancel.structure` | Cancelled. Your grade is at the structure pass. |
| `end.cancel.none` | Cancelled. Nothing was changed. |
| `end.error` | Claude Code reported a rate limit. Your grade is back to round 3. |
| `end.error.none` | Claude Code reported a rate limit. Your nodes are as they were before the grade. |
| `model.small` | Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code. |
| `start.reference` | Choose a reference picture first. |
| `start.busy` | This node is already being graded. |
<!-- /copy:core -->

**What other files already hold** (`ELSEWHERE`; a test finds each in its file):

<!-- copy:elsewhere -->
| Key | Text | File |
|---|---|---|
| `inside.crumb` | Graph path | `src/screens/nodes/Breadcrumb.tsx` |
| `inside.region` | `Inside ${scope.name}, ${scope.count}` | `src/screens/nodes/GraphArea.tsx` |
| `inside.in` | In | `src/screens/nodes/NodeMarker.tsx` |
| `more.ungroup` | Ungroup nodes | `src/screens/nodes/NodeMoreMenu.tsx` |
| `inside.nesting` | A Reference Grade can't hold another Reference Grade. | `src/state/scope.ts` |
| `add.inner.room` | A Reference Grade can hold up to 32 nodes. | `src/state/graphOps.ts` |
<!-- /copy:elsewhere -->

## 9. References

As `docs/34` §6, unchanged: JPEG, PNG or TIFF, or another photo in the strip rendered through its own settings; ICC, orientation and black bars as there. The reference is held in memory for the session and **never stored**: not in settings, presets, albums, logs or caches (`docs/34` §6.6). After reopening an album, Grade again asks for a reference again; the inner graph itself is in the album and renders without it.

## 10. `ym`

- `ym render` renders documents with containers like any other (§3.4); no provider is needed.
- `ym grade <photo> --reference <picture> [--auto-provider claude|agy] [--settings <file>] [--node <id>] [--out-settings <file>] [--json]` runs a grade with the same core service: it adds a container after Main (or grades container `--node`), prints the rounds to stderr (*Round 3 of 6 · Asking Claude Code*), writes the settings document, and exits 0 when the grade ended by `done` or a cap, 1 on an error (with the last good inner graph written). Ctrl-C cancels as today. `--json` prints the rounds' sentences and table summaries.
- The numeric `--reference`, `--reference-strength`, `--no-skin-protection` and `--reference-node` of `ym render` are removed (§12).

## 11. Patches, undo, presets and albums

- **Patches**: a container's `NodePatch` gains `graph`, a patch of the inner graph with the same shape as `SettingsPatch` (`nodes`, `remove`, `links`), plus `strength` and `summary`; every node's patch gains `note`. The webview, inside a container, wraps each patch it makes as `{ "nodes": { "4": { "graph": … } } }`, so undo and history (`src/state/history.ts`) work unchanged. A grade's result lands as one such patch.
- **Presets**: a container is in the `nodes` group and travels whole, with its inner graph (`docs/30` §2). A preset drops Object clicks and Brush strokes inside containers as it does outside.
- **Albums** hold the container whole in the photo's settings (`docs/31`). An older build refuses an album with the new kind (`UnknownKind`, the newer-version sentence), as for any new kind.

## 12. Removing the numeric Reference Grade

Goes: the fit (`crates/ym-core/src/reference_fit.rs`; `crates/ym-color/src/refgrade/{network,objective,params,search}.rs`; `data/refgrade/`), the node kind `reference_grade` with its hue curves and element grades (`crates/ym-core/src/settings/reference.rs` and their patches and schema parts), the kernel's hue row (`crates/ym-gpu/src/shaders/color.wgsl` `N_HUE`, `R_HUE`; `tests/gpu_reference_grade.rs`), its plan step, the evaluation tool (`tools/eval/refgrade/`), the CLI flags (`crates/ym-cli/src/reference_cmd.rs` and its tests), the golden entry `node-reference-grade`, the fit's commands and events (`fit_reference`, `cancel_fit`, `fit_progress`), and the Reference, Light/Colour, Hue and Elements tabs of that node.

Stays and is reused: `crates/ym-core/src/reference.rs` and `reference_snapshot` (§9), the EoMT segmenter and scene plumbing (§6.2), `refgrade/measure.rs`'s CIELAB code moved into `grade_check` (§6.3), `deltae.rs`, `icc.rs`, `letterbox.rs`, `reduce.rs`, the chooser UI.

Old documents: a `reference_grade` node in an album or preset (only the 0.2.5 betas made them) is removed when the document is read, its picture link bridged, with the notice "This photo had a Reference Grade from a test version. It was removed; add Reference Grade to grade it again." (§15, question 7). `docs/34` and `design/reference-grade/` stay for history, marked superseded.

## 13. Tests and gates

| Area | *Done when* |
|---|---|
| Inlining | A container of N inner nodes renders bit-identically on the CPU to the same nodes placed inline by hand, for random inner graphs (the random-graph test draws containers) and the golden entry; within the device tolerances on lavapipe and Metal; app and `ym` byte-identical. Strength 0 equals the input; 1 equals the inner result. |
| Checks | No container in a container; inner limits; inner Input and Output rules; unknown kinds; old `reference_grade` documents read with the node removed and the notice. |
| Patches and undo | Inner patches, `note`, `strength`; undo and redo inside; copy and paste of containers and inner nodes; presets and albums round-trip; Ungroup renders bit-identically. |
| Thumbnails and masks | Inner thumbnails by path; the mask view of an inner node equals the same node's mask outside a container. |
| Measurement | `grade_check` matches the proof of concept's tables on committed synthetic fixtures (within 0.1 L\*, 1° hue); the shading check flags the synthetic flat-filled garment and passes the shaded one. |
| Catalogue | Every example of the generated catalogue passes the core's checks; only kinds and mask kinds available on the machine appear; a test kind added to the schema appears with no other change. |
| The loop | With the fakes: a grade of three rounds ending `done`; a bad answer repaired; two bad answers revert with the message; a timeout, a rate limit, a crash and sign-out mid-grade revert to the last good round; cancel keeps the last good round; the caps; an unavailable mask kind is refused with its sentence; nothing written to disk but the temp folders, and those deleted; `no_network` passes. |
| `ym grade` | Rounds on stderr, the settings file, exit codes, Ctrl-C. |
| The panel (AG-10) | e2e `agent-grade-panel.spec.ts`: Add node on and off, the consent question, a grade with its state line and the live inside, Cancel and Esc, the error and the caps, Rounds with Use this round, Nodes going inside, Grade again with Start over, the panel at three window sizes with no clipped tab; focus-order, axe and contrast states 106 to 114. |
| The view | e2e: going inside by double-click, Enter, Show nodes and the Nodes tab; the breadcrumb; Esc; the inside read-only while grading; Ungroup; panel states at 1440×900, 1180×760 and 1800×1100 with no clipped tab; focus-order goldens. |
| Quality (AG-H4) | On the owner's Mac, with their own Claude Code: the ten proof-of-concept pairs and ten new ones (kept local). Proposed: the median grade takes at most 10 minutes; no line, halo or flat-fill flag on any final; at least 70 % of the gap rows in tolerance; and the owner's verdict. The thresholds change only with the owner. |

**Gate AG:** the rows above; `golden check` with the one new entry; `cargo deny check`; the owner's approval of a test build (AG-H4).

## 14. Speed

Proposed budgets on an M-series Mac with its GPU (measured in AG-12 and AG-H3): a 768 px render ≤ 0.3 s; a mask picture ≤ 0.2 s; measuring a round ≤ 0.5 s; finding elements once per grade ≤ 3 s (EoMT measured 1.7 s on four Linux cores); Yellowmoon's own work ≤ 3 s per round. The agent's answer dominates and is not ours to budget; the proof of concept took 20 to 45 minutes per photo on a Linux CPU, mostly renders, which the GPU and the exact mask pictures remove. Inlining adds nothing to an export or a slider move (the plan is the same as the inline graph's).

## 15. Questions for the owner

Each has a recommended answer; the spec is written to it.

1. **Seeing inside.** Going inside the node (with a breadcrumb) and Ungroup now; showing the nodes in place, inside a frame in the photo's graph, later. *Recommended: yes.*
2. **Editing inside.** The person may change anything inside; Grade again keeps their edits unless they make a gap worse; Start over empties it. *Recommended: yes.*
3. **The model.** No model is passed (your decision): Claude Code's own default is used, which may be Opus (slower, uses more of the person's plan). A notice when a Haiku-class model answers. *Recommended: as written.*
4. **Caps.** The structure pass and six rounds; 5 minutes per request; 20 minutes per grade (30 since 2026-12-04, §15.1). *Recommended: as written.*
5. **Which agent.** The one chosen in Preferences › Auto grading; no separate setting. *Recommended: yes.*
6. **Consent.** A separate one-time consent for Reference Grade with the wording of §7.5. *Recommended: yes.*
7. **Old nodes.** Numeric Reference Grade nodes in albums and presets from the 0.2.5 betas are removed on reading, with a notice. *Recommended: yes.*
8. **`ym grade`** in this milestone. *Recommended: yes.*
9. **Strength** on the container, default 100 %. *Recommended: yes.*
10. **Skin under a near-colourless look** (open since 2026-12-01, `docs/STATUS.md`): keep a natural minimum of skin colour, or follow the reference fully? The brief needs the answer.
11. **The version** that ships it is yours (the 0.2.5 betas carry the numeric node, which leaves first).

### 15.1 Answered (AG-H1, 2026-12-03)

The owner: "Go with recommendations, make the mock-ups." Questions 1 to 9 take the recommended answer, as the spec is written: going inside now and in place later; editing inside, with Grade again keeping the person's edits; no model passed, with the notice for a Haiku-class model; the structure pass and six rounds, 5 minutes per request and 20 per grade; the agent chosen in Auto grading; the separate consent of §7.5; old beta nodes removed on reading with the notice; `ym grade` in this milestone; Strength at 100 % by default. Question 10 and question 11 were answered later the same day (2026-12-03): **skin keeps a natural minimum of warmth and colour** under a near-colourless reference while the rest of the frame follows it, so faces never go grey unless the reference itself is black-and-white ("Keep natural skin"; the brief of AG-07 says so); and the node **ships in a 0.2.5 beta** ("produce me a beta 0.2.5 build with agentic RG").

**Caps again (the owner, 2026-12-04, after the first real grades with `agy`).** Rounds took about 3.5 minutes each, so the 20 minutes ran out in round 5 and the panel showed the program's own error. The owner chose "30 min grade, 5 min round" over 40/8 and 60/10: **30 minutes per grade**, 5 minutes per request and six rounds after the structure pass stay. The 20 minutes above is the history of the first answer.

## 16. Decisions made while writing

| # | Decision | Why |
|---|---|---|
| 1 | A real container node with its own inner graph, not a UI-only group of ordinary nodes | One atomic thing to grade, revert, copy, preset and ungroup; the agent can only touch its own nodes |
| 2 | The core inlines containers at plan time | No new kernel or render path; bit-identical to the same nodes by hand; caches and fusion unchanged |
| 3 | Inner ids are their own space; paths name inner nodes | Copy, paste and presets need no renumbering of the photo's graph |
| 4 | No Main inside; inner nodes add to what comes in | Main's Auto belongs to the photo; the agent never edits outside its container |
| 5 | No containers in containers in this version | Keeps checks, paths and the view simple |
| 6 | The inner patch has the shape of `SettingsPatch` | The webview, undo and history work unchanged inside |
| 7 | `note` on every numbered node | The agent's reasons have a home the person can read and edit; useful everywhere |
| 8 | The agent answers the whole inner graph each round | Small, easy to check and to put back; no partial edits to reconcile |
| 9 | One repair try for a bad answer, then revert | A malformed answer is common and cheap to fix; a second one means the run is not working |
| 10 | Stateless rounds, everything resent | Matches today's one-shot runner and privacy (`--no-session-persistence`); no program session left behind |
| 11 | The final graph is the agent's last valid one | The owner: the model decides when it is done |
| 12 | Cancel keeps the last good round; Undo goes back to before the grade | The person decides when to stop; nothing is lost either way |
| 13 | The round history is session memory | Rule 4 |
| 14 | Mask pictures from `Stop::Mask`, not probe renders | One exact render instead of five approximate ones |
| 15 | Measurement and the catalogue in Rust | Rule 6: nothing runs Python |
| 16 | EoMT stays as the element finder | Already shipped, MIT, runs on every platform; measuring needs classes on both pictures |
| 17 | A grade holds one provider slot; its failures do not trip Auto's breaker | A long grade must not block or break Auto grading |
| 18 | The reference is never stored | `docs/34` §6.6 |
| 19 | **The Strength join reads the inner result as linked in** (AG-04). The implicit Layer at path (container, 0) takes the container's input as its picture 1 and the inner result as its picture 2 with the alpha of the Strength alone, never the mask of the node that feeds the inner Output | A masked last inner node would otherwise mix at its mask times Strength, and the container would not equal the same nodes with a Layer by hand |
| 20 | **Ungroup writes a Layer "Strength" and a one-input Parallel "Pass"** for a Strength below 1 | Keeps the render bit-identical after Ungroup, including with a masked last inner node; both are ordinary nodes the person can edit or delete |
| 21 | **Reset on a container** puts Strength at 100 %, the summary empty and the inner graph at Input → Output, and keeps the note, the name, the bypass and the links; one patch, one undo step that restores the inner graph | The grade is what Reset clears; the note is the person's or the agent's words about the node and Reset never touches a note on any kind |
| 22 | **The view inside is the inner graph dressed as a photo's graph** (AG-05, `src/state/scope.ts`). Inner ids are shifted up by one (inner 1 is node 2 of the view), the inner Input and Output get a `kind` and a place, and what the view sends is un-shifted and wrapped as `{nodes: {<container>: {graph: <inner patch>}}}` | Main is node 1 and a dozen rules name it; with the shift no inner node is ever Main, and every graph operation, the layout, undo and the core see ordinary things. The first new node in an empty container is node 2 of the view |
| 23 | **A scoped store** (`state/scopedStore.ts`) gives the panels and the graph the inner settings and wraps `update`; it does nothing while the grade runs | The panels need no knowledge of containers |
| 24 | **Tools that name a node to the core were not available inside in AG-05; AG-05b made them available (decision 65).** AG-05 refused them with "That tool can't reach nodes inside a Reference Grade yet. Ungroup the nodes to use it." and hid the photo overlays inside. Show mask worked from the start (`MaskView.inner`) | The core's commands took a photo node id and would have read an inner id as the photo's. An honest refusal beat acting on the wrong node; AG-05b added the path |
| 25 | **The grade state is read from one place**, `AppState.gradeRuns` (photo, container), set by `AppStore.setGradeRun` (`state/gradeState.ts`). The badge (*Not graded*, *Graded*, *Grading · 3 of 6*, *Stopped*, *Error*), the read-only inside and the banner "Grading… Cancel to edit." all read it. *Graded* means the container holds a summary | AG-10 has one call to make; nothing else changes |
| 26 | **While a grade runs the inside is read only**: the toolbar's Add node, Bypass and Delete and the head's Bypass, Reset and More items are off with the sentence, the panel's controls are inert (not faded: half-opacity text would fall under the page's contrast), and leaving still works | §4.3 |
| 27 | **Inner chips number from the plan order** of the inner graph (`4·1`, `4·2`, ...), as the photo's chips do, not by inner id | A deleted inner node does not leave a gap in what the person reads |
| 28 | **Backspace "with nothing selected" is: the In or the Out selected and no link selected** (a card selected means Delete, as in any graph) | Backspace on a card must keep deleting it; the markers are the only things that cannot be deleted |
| 29 | **Esc leaves only when nothing holds it**: no menu, drag, rename, note box, selected link or chooser. Inside, a card's note tooltip opens on hover only, not on focus, so that the first Esc is not taken by an open tooltip | The note is also in the panel head, so keyboard users lose nothing |
| 30 | **The note is edited in the head** (double-click, or More › Edit note); Return saves, Shift+Return is a new line, Esc cancels, at most 240 characters. The head shows at most three lines, the tooltip the whole note | §4.2 |
| 31 | **Reference Grade is not offered by Add node inside**, and a container is refused inside a container with "A Reference Grade can't hold another Reference Grade." (`refuseInside`); a container holds up to 32 nodes | Decision 5 |
| 32 | **Node copy and paste is not built in the webview yet**: the app has Copy settings and Paste for a photo (the container travels whole with it). The rule for nodes (§4.7) is in `refuseInside` and its test, for the task that adds node copy | No node-level clipboard exists in the app to extend |
| 33 | **Inside, the mock gives inner cards the photo's picture**; thumbnails by path are kept under their own keys (`innerPictureKey`) so the shell's inner thumbnails land on the right card | The mock renders no inner pictures |
| 34 | **The tables count rows and flags apart** (AG-06). `CheckSummary::line` reads "14 of 16 rows in tolerance; no flags": the rows are the frame (one row), the three tone ranks and the elements judged (a row with under 150 pixels on a side is shown, not judged, not counted); a row is in tolerance with no L\*, hue or chroma flag and no empty side; "flags" are the shading flags. `gaps` (what *done* gives reasons for) is every tolerance flag, every empty side and every shading flag | The Rounds tab wants two short numbers; the agent wants one count to clear |
| 35 | **The texture ratio of the proof of concept is not in the shading table** | It raised no flag and "separated nothing at 768 px" (`research/rg-agent-2026-12-01.md` section 5) |
| 36 | **`grade_check` uses the house CIELAB** (`LabConv`'s matrix and the exact CIE constants) rather than the proof of concept's rounded ones; on the fixtures the medians differ by under 0.002 L\* and the hue of a mean colour by under 0.2 degrees (chroma near 8 is the worst case) | One CIELAB in the product; far inside the gate of 0.1 L\* and 1 degree |
| 37 | **An element the reference lacks takes the nearest palette entry** (`pair_elements`): same class in order first; else `palette.py --near` on the element's own median L\* and hue, with the reference frame narrowed to that tone band and hue family; if the reference has only grey there, its grey; if it has nothing, its frame in the element's tone band. The row's name says which, for example "ground (no counterpart: the reference's orange in the shadows)" | The agent must see what an element was compared with |
| 38 | **People are connected pieces of the person mask, largest first, at least 0.5 % of the picture each** | EoMT's label map keeps classes, not segment numbers, and Vision's People gives the union of its instances; a person who touches another is one piece, and the agent can name a box region for the two |
| 39 | **Vision People, where a Mac has it, makes the person mask** that skin, hair and the instances are taken in; the segmenter's `person` where Vision is not there or finds no one. The class elements (sky, vegetation, water, ground, built) are always the segmenter's | Vision's person mask is the better outline; the rest has one source on every machine |
| 40 | **A missing element source is no element, never an error**; only a cancelled job fails `find_elements`. `ElementsFound::sources` says what ran | A grade without the models still grades, on the numbers it has |
| 41 | **A crop is the person's box 1.25 times as wide and as tall round its centre, cut to the frame, from a 1536 px render**; at most four, in the order of the boxes (largest person first) | "Grown by a quarter" read as a quarter of the box's own size |
| 42 | **A mask picture is two renders of 512 px, the node's input and the mask view, and `beside()` joins them** with a six-pixel dark gap, the right one scaled to the left's height; the node's input is the picture at the source of the link into its picture port (the Input when unlinked); a node with no mask row has no mask picture | One exact render in place of the proof of concept's five probes |
| 43 | **There is no forced-CPU option.** The grade's pictures are material, not an export: they use the renderer's device when it has one (the person's policy of `docs/17`), else the CPU, and a device picture is within the device tolerances of the CPU's (D8). A "forced CPU" request on a device renderer would not be the CPU's bytes, because the raw groups the device made are cached in the photo's graph and the CPU path reads them; so the API does not offer it, and the test asserts device against CPU within `DEVICE_TOLERANCE_CODES` (2; measured 1 on lavapipe). |
| 44 | **The data files are compiled in with `include_str!`** (AG-07): `brief.md`, `catalog-additions.md`, `effects.json` and `hue_map.json` are constants of `ym_core::agent_grade` | The app and `ym` read the same bytes whatever folder they find their data in, a missing or edited file cannot change a grade, and the tests read the very text the agent gets. The files stay in `data/agent-grade/` for people to read; the catalogue itself is generated at run time from the compiled-in schema |
| 45 | **The tables carry the `PIPELINE_VERSION` they were made at, and a test fails when they are older than the pipeline** (`tests/agent_grade_catalogue.rs`). To re-run: build `ym` (`cargo build -p ym-cli`), then `cargo run -p agent-calibrate -- --out data/agent-grade` (about 3 minutes; `--check` measures again and fails when the files differ; `--patches` prints the scene's displayed colours); commit the two files | A render change moves the numbers; a grade that reads a stale table would aim wrong. The tool refuses to run when `ym` reports another pipeline version than the tool was built at |
| 46 | **The tables are measured on a synthetic scene of 24 flat patches** (a neutral, two skin tones, 12 hues, a grey ramp), written as an ARW and developed through the real `ym` on the CPU with the default look and no sharpening, then read on the displayed picture (16-bit sRGB to CIELAB). A control's row is the central difference over four steps either side (one step for the curves); the hue map puts a chain of Colour Uniform nodes at 12 node hues and reads the densest cluster of the pixels that moved | Rule: V1 takes no measurements and uses no outside photographs; the scene is numbers in the tool. It is deterministic, so a second run is byte-identical. The skin patches are tuned only so that their displayed colour is that of light and deep skin (L* 46 to 73, chroma 27 to 32, hue about 46 to 50) |
| 47 | **The schema gets a `mask_depth` row** (kind `depth`, `far` 0.02 to 1, default 1): the core already made a Depth mask but the schema had no definition, so the catalogue could not show it | The catalogue is the schema; a kind missing there is a kind the agent cannot use |
| 48 | **Availability is by exclusion.** `Availability` lists what is missing (Face Refinement without its models; Subject, People and the other machine masks off a Mac or without their models), so a kind added to the schema is offered with no change to it. Film stock and paper ids are listed in the catalogue (the agent has no `ym film list`) | The test "a kind added to the schema appears with no other change" holds for every kind, not only the known ones |
| 49 | **Field order in the catalogue is a fixed priority** (kind, name, bypass, then alphabetical, then `note`), not the schema's file order, because `serde_json` is built without `preserve_order` in this workspace and turning it on would change serialisation everywhere | Readable, stable text with no new feature flag |
| 50 | **The brief carries the owner's answer to question 10 (skin under a near-colourless reference)**: skin keeps a natural minimum of warmth and colour, and faces go grey only when the reference is black-and-white (chroma about 8 or more at hue 30 to 70 degrees is skin that should stay coloured). The brief names no film, photo source or dataset | The owner's decision of 2026-12-03 (§15.1) |
| 51 | **The service is `ym_agents::grade_service`**, over a `&Core`, a `GradeRunner` and a sink; it has no Tauri or CLI type. The shell (`AppApi::start_grade`) and `ym grade` (AG-11) both call it, and a test greps the shell for it | ym-agents already depends on ym-core and holds the runner; a copy in each front end could drift (rule 6) |
| 52 | **Nothing is applied while the grade runs.** Candidates are rendered from copies of the photo's settings (`PhotoSource::with_settings`); the end gives ONE `SettingsPatch` (`SettingsPatch::between(now, kept round)`) that the caller applies as one undo step. The page shows rounds from `grade_round` events meanwhile | No half-applied state to revert, and one undo step by construction; "live" display of a round is the panel's (AG-10) |
| 53 | **Round numbers.** The structure pass is round 0 and its answer's entry is round 0 (the Rounds tab says *Structure*); answers 1 to 6 are rounds 1 to 6, so a grade makes up to 7 requests. `done` is honoured from round 1 on; after round 6 the grade ends "Stopped after 6 rounds" | §5.5 "structure pass plus six rounds" |
| 54 | **The structure pass's table is the before picture against the reference** (no shading table, since there is no before to compare); its history holds only the person's edits | Nothing else has happened yet |
| 55 | **One grade per node and one per program** (`StartError::Busy` and `ProviderBusy`: "This node is already being graded." and a sentence naming the program) | §7.1 one provider slot |
| 56 | **A region's `pair` is read as "palette" only**; any other value pairs by name | The schema offers no more |
| 57 | **The answer's schema is the default one** (`grade_schema_text()`), not built from the catalogue for this computer; availability is checked after the answer by `unavailable` ("Node 3 has a Subject mask, and this computer cannot make one.") | Keeps the request the same for every computer; the repair try says what to change |
| 58 | **The summary is cut at 240 characters** with an ellipsis when the container takes it, as notes are | The container's limit (§2) |
| 59 | **Messages.** "Graded in N round(s)"; "Stopped after N rounds"; "Stopped after N minutes"; "Cancelled. Your grade is at round N." (or "at the structure pass.", or "Cancelled. Nothing was changed."); a failure is "{words}. Your grade is back to round N." (or "back to the structure pass.", or "Your node is as it was before this grade."); two bad graphs are "{Tool} sent a graph Yellowmoon can't use: {first problem}. {back}" | One table for AG-10 and AG-11 to reuse |
| 60 | **Consent** is `grade_consent[provider]` of the preferences; `GradeRequest::consent_for_run` stands in for it for one run (`ym grade --auto-provider`). The shell records it with `grade_consent_set`; its dialog is AG-10's | §7.5 |
| 61 | **The reference comes from `Core::reference_held`** (up to 1024 px, shrunk to 768 and made sRGB 8-bit); round thumbnails (160 px) reach the page as PNGs on the `ym-frame` scheme under `grade:{node}:{round}` | One chooser and one picture path |
| 62 | **The fakes gain `YM_FAKE_GRADE=masked`** (a valid answer whose node 2 has a `radial` mask) so a round with a mask picture can be tested; the counter is per `YM_FAKE_RECORD` folder, so a repair request is its own index and every test grade uses a fresh folder | AG-08's doubles had no answer with a usable mask |
| 63 | **A program is settled by its own advisor** (`Core::settle_provider`), not by Auto's chosen provider: a person who chose Auto's Apple still grades with Claude Code | Reading "still checking" as a failure would refuse every such grade |
| 64 | **Shell tests give the runner a tuning through `#[cfg(test)] AppApi::set_grade_tuning`** because a child inherits the environment and the doubles read `YM_FAKE_*` from it | No global environment in tests |
| 65 | **A tool names an inner node by a path: the container id plus an optional inner id, always the last parameter (`inner`)** (AG-05b). `histogram`, `chroma_scatter`, `sample_chroma`, `mask_find` and `film_tile` take it, as `MaskView.inner` and `node_thumbnails` already did; `PhotoSource::plan_node` and `plan_at` turn the path into the plan id (`NodeGraph::plan_id`) and refuse a path that names nothing ("That node is not inside this Reference Grade."). Writes are recursive container patches (`NodePatch.graph`), one undo step, built by the webview's `scoped` store (`within`). Photo-level commands (`sample_depth`, `focus_plane`, face state and crops, `retry_depth`) need no path: the store writes their results to the inner node. The inner In and Out have no histogram. `reference_choose_*` and `clear_reference` still name the photo's own node | One addressing rule for every tool and no second code path: inside gives the same bytes as the same node outside (tests in `agent_grade_render.rs` and the bridge). The overlays work because they only use the store they are given |
| 70 | **`ym grade` chooses its program like `ym render` chooses Auto's, with Reference Grade's own consent.** `--auto-provider claude` or `agy` is the consent for the run (`consent_for_run`, never saved, D16). Without it, the saved `auto_provider` is used when it is `claude` or `agy`, and the service then needs the app's `grade_consent` for it (not Auto's `auto_consent`); with neither, exit 2 with "Reference Grade needs Claude Code or Antigravity. Use --auto-provider claude or --auto-provider agy, or choose one in Preferences > Auto grading in the app." (or, for a saved program without its consent, the service's sentence and "Use --auto-provider claude to agree for this run, or agree in the app."). `yellowmoon` and `apple` are exit 2 | A grade sends far more than Auto does (§7.5), so Auto's saved consent is not read as consent to it; a saved choice that is not a program has nothing to grade with, and a silent default would be a program the person never named |
| 71 | **A grade run's own Auto is Default Auto** (`AutoChoice::Provider(Yellowmoon)`): the photo's estimates are the rule's, the program is asked for the grade only, and its advisor is probed and waited for (30 s at most, `CoreSettings::grade_program`) before the core opens, whatever provider Auto has saved | One request series, not two; the document is the same on every computer; a saved Apple or Claude choice is not asked for a photo the person only wants graded |
| 72 | **The document is the photo's whole settings after the grade** (`{"nodes": …}`, pretty-printed, Auto left as Auto), to `--out-settings` (over a file that is there; never the photo or the reference: exit 2) or to stdout; with `--json`, stdout is one object (`end`, `stopped_by`, `message`, `kept_round`, `summary`, `model`, `notice`, `rounds[{round, sentence, summary, flagged}]`, `settings_file`, and `settings` when no file is named) and the document is in it. It is written for every end the service reaches, `error` and `cancelled` included, so the last good round is never lost; a grade that fails before any round writes the container as it was (empty when `ym grade` added it) | §10 "with the last good inner graph written"; `ym render --settings` takes the file as it is |
| 73 | **Exit codes:** 0 `done` or a limit (rounds, minutes); 1 an error of the grade or of the program (not installed, signed out, too old: these write nothing); 2 usage (no program, `--node` not a Reference Grade, a reference that cannot be used, `--out-settings` is an original, a folder for a photo); 4 `YELLOWMOON_GPU=require` with no GPU; 5 no photo; 130 Ctrl-C | The codes of `docs/10`; a cancelled grade is not a success, so it is 130 and not 0 |
| 74 | **`ym grade` puts the container after Main itself**, with the rule of Add node (`docs/23` §7.2: id one past the largest, into Main's picture link that leads to the Output, one unit right, the nodes after it moved) over the typed graph in `crates/ym-cli/src/grade.rs`, as one `SettingsPatch::between`. Refused at 64 nodes and when Main has no picture link. The app does this in the webview (`graphOps.insertAfter`); there is no Rust twin in the core, so the two rules are kept the same by the tests of both | The core has no "add node" and §10 asks for one; the result is the same document |
| 75 | **Rounds on stderr are lines, not a bar**: a terminal gets the stage line redrawn in place; anything else (a pipe, a log, `--json`) gets each new stage line and each round's `Structure · …` or `Round n · {sentence} · {table summary}` line; notices are warnings; the end is the service's sentence (decision 59), after `Error:` for an error; `--quiet` leaves errors | A grade takes minutes and is run in scripts; the lines are the log |
| 76 | **Ctrl-C calls `GradeService::cancel` from the interrupt handler** (`register_cancel_hook`, before the Auto programs are stopped), so the request in flight is stopped at once, the last good round is kept and written, and the exit is 130. A second signal ends the process, as everywhere | Waiting for the next poll of a flag would wait out a request of up to five minutes |
| 77 | **`--node` grades from what the container holds** (no Start over; the panel's "Grade again" menu has it, §5.8); the person's own edits to the graph are the history's, as in the app | §10 has no such option; a new container has nothing to start over from |
| 80 | **Every sentence of Reference Grade is one table**, `src/state/gradeCopy.ts` (AG-10): the page's own (`COPY`), the core's that the page only shows (`CORE_COPY`, decision 59) and the ones other files already hold (`ELSEWHERE`, each checked in its file). §8.4 holds the same tables between `<!-- copy:name -->` markers and `gradeCopy.node.test.ts` fails when they differ, and on an exclamation mark, "AI", "Oops" or an American spelling | One place to read and change the words, and the spec cannot drift from the page |
| 81 | **There is no provider or model picker in the panel.** The program is Auto's effective one (`AutoStatus.effective`, `docs/22` §10.4); the panel names it in the stage line and the consent question, and the model shows only as the small-model notice (§7.4). The mock-ups draw no picker either | One place chooses the program (Preferences › Auto grading); a second would disagree with it |
| 82 | **Add node.** "Reference Grade" is always listed; it is off with its sentence unless the effective provider is `claude` or `agy`, and it is not listed inside a container (no nesting). A new one is selected and opens on the Grade tab asking for a reference. The effective provider is read (cached, no program started) when the node view opens, not at load | §2.5; a read at load would start the providers check on every launch (`store.test.ts` pins that) |
| 83 | **Live while grading.** `grade_round` carries `patch` (the round's inner graph as a patch against the session's view of the node) and `summary`. The webview folds that patch into the settings it *shows* only (`withLive` in `gradePanel.ts`, used by the node view and the scoped store); the store's own settings are not touched, so there is no undo step per round, and the one end patch of decision 51 lands as before. The inside is read only while it runs ("Grading… Cancel to edit."). The node thumbnails and the big picture still come from the core and change when the grade ends | §4.3 asks to see it live; folding into the real settings would put six steps on the undo list |
| 84 | **Consent.** The first Grade (or Grade again, or Start over) with a program that has `grade_consent` false asks §7.5's question, word for word; the focus starts on Cancel; Esc and a click outside are Cancel. Agreeing calls `grade_consent_set`, then starts the grade; it is asked once per program. The mock reads `?mockGradeConsent=claude,agy` | The Auto consent's twin, and separate from it as decision 60 says |
| 85 | **Esc cancels a grade** when the focus is in the panel, as the Cancel (Esc) button says; **Use this round** is not offered while a grade runs; the Rounds tab asks the core for its history when it opens | §5.6, §5.7 |
| 86 | **The Add node menus are not in the contrast audit.** The menu lines of every item in that menu (not only Reference Grade's) are the tertiary grey at 3.2 to 4.3 : 1; the other Add node menus (states 43, 66, 77) are left out of that audit the same way. It is listed in `docs/STATUS.md` | A change to the shared menu line is its own task |
| 87 | **The mock plays a grade as the core does** (`?mockGrade=ms:400,hold:2,error,rounds,minutes,small`): the structure pass is round 0, each round has its stage, sentence, patch and summary, `hold:n` stops at round n until cancelled | e2e states that do not depend on timing |
| 88 | **A time-out that the grade's cap caused ends the grade as "Stopped after N minutes", for both programs.** A request is given `min(5 minutes, what is left of the grade)`; when it was given less than 5 minutes and times out, the service ends the grade as `Stopped(Minutes)` with the last good round kept (the structure pass and the repair try included), as it does when nothing is left. `agy`'s own `--print-timeout` fires before our clock, so exit 3 with `DEADLINE_EXCEEDED` after our own limit (`round.timeout - 15 s`) is a time-out, the rule the exit-0 envelope already had; before it, it stays the program's error. `ym grade` uses the same service and exits 0 with the sentence (`docs/10`) | The program's own deadline is the cap speaking; the person should see the cap, not a program error |
| 89 | **An `AGY_ERROR:` line is shown by its `short_error`.** The text after the marker is read as JSON and its `short_error` (trimmed, one line, no final full stop) is what "{Tool} reported an error: {words}" says; with no JSON or no `short_error`, the line as before. Auto (`docs/22`) reads it the same way | The panel showed raw data |
| 90 | **The reference picture is shown whole and does not shrink while grading.** The thumbnail box stays 128 px high in every state, the picture is letterboxed (`object-fit: contain` on an image that fills the box) and never cropped. The owner's report of 2026-12-04 (screenshots of before and after); mock-up 06 drew it smaller | The box shrank to 88 px while grading and the image took its natural height, so `overflow: hidden` cut the bottom off |
| 91 | **A mask for a person, the subject or an object is a detector's first; a Brush row is the last choice (AG-13).** The brief has a "Choosing a mask" part that orders the kinds: a People row when the catalogue lists one (one row for everyone; an Object row per person only when people need different changes or one is missing from the mask picture), a Subject row for the main subject when it is not only people, Object rows for other things, Linear and Radial only as gradients for large areas and never for an outline, and a Brush row last: only for what no People, Subject or Object row on this machine can select after its own controls (`refine`, `grow`, `feather`, points, box) were tried, or for something no detector can name, painted only on the part concerned next to the detector's row and checked in the mask picture. A Brush row the person added stays unless they ask. The additions give People and Subject an entry (no points; fields; an example of each), say how a Brush row's strokes are written and that it is the last choice, and the example answer's People node uses a People row | The owner's first report: a Child node made of a 7-stroke Brush row and a Radial subtract missed and spilled around the child, while People and Subject follow the outline far more precisely. The owner's answer to the first fix (2026-12-05): "Agents can use brushes, they need to prefer people/subject/object, if they can". So the agent keeps Brush and is told the order. The rule is general and names no photo |
| 92 | **Parts of the additions follow the machine.** `data/agent-grade/catalog-additions.md` may hold `<!--if people subject-->` ... `<!--else if people-->` ... `<!--else-->` ... `<!--end-->` parts (kept when every mask kind named is available; the markers never reach the agent). The People and Subject entry and the example answer use them, so a machine without People or Subject is told to use Object rows and is not told about rows it will be refused. The brief is the same on every machine and says "where the catalogue lists" | Decision 48 (availability by exclusion) holds: the generator still only removes; the brief cannot name a kind the machine lacks without that wording |
| 93 | **Brush stays in the catalogue on every machine, and the service never refuses a row kind the machine can make.** `Availability` (decision 48) is unchanged: the generator only removes what the machine cannot make, and Brush is made everywhere, so its section, example and fields are listed. No part of the grade service looks at Brush rows: an answer that adds one is checked like any other answer and needs no repair try. Which row to prefer is the brief's and the catalogue's job (decision 91), not a rule the service enforces | A first version hid Brush from the agent and refused rows it added; the owner wants the agent able to paint when no detector can select the part, and a refusal cannot tell that case from a lazy one |
| 94 | **Grade pictures wait for the detector masks their rows need, and the material says when a detector found nothing (AG-14).** Every picture the grade service renders (`Renderer::grade_picture`, `mask_picture` and so `person_crops`) is made by a request with `Job::with_masks_made`: for the People, Subject and Object rows of the plan it makes the mask when the photo has none for its picture and waits for it, as an export does (`make_vision`; the Object encoder through `ensure_object_features`), cancellable by the grade's token, and keeps the result in the photo's graph (`g.vision`, the Object slot) for the later rounds and the viewer. The request is **not** `restartable`: that flag also restarts a failed device render on the CPU (a grade picture may come from either device, `docs/17` D8), turns a failed Vision request into an error of the picture and makes the Object features for the request alone; none of that is right for a grade. A failed request is kept as a failure, the picture is made without the row's effect, and the next picture asks again. The interactive viewer is unchanged and never waits. The next round's material has a text "Mask rows that selected nothing" with one sentence per People, Subject or Object row that found nothing or failed (`Renderer::mask_findings`), for example "Node 2 'People', row 1 (People): Vision found no person in this photo."; the brief says that then the agent uses one Object row per person. The brief and the catalogue also say that the box and the points of one Object element go in ONE row: two rows are two separate selections that only add up and give a coarser outline. Nothing changes in an export: no pipeline version bump | The owner's report (2026-12-05, 0.2.6 on a Mac): a grade of a photo with a child built a node whose mask was two Object rows (a box row and a 7-point row) with a coarse outline instead of one People row, although the catalogue listed People. The grade's pictures were viewer jobs, which never wait: the first picture of a People row was black, the render and the tables were made without the row's effect, and the brief told the agent to use an Object row when a person is missing from the People row's picture. The Object row's first picture was black for the same reason. What the agent saw depended on timing, which breaks determinism. The rule is general and names no photo |

## 17. Mock-ups

`design/agent-grade/` (AG-02, 2026-12-03; reviewed by the owner the same day, AG-H2): fourteen screens and a states sheet, made like `design/blur/` from the app's DOM and CSS with the synthetic village and harbour drawings of `design/reference-grade/` (no photograph, no film still). They show the closed card, the inside view with the breadcrumb and notes, Show mask inside, a new node, the reference chooser, a grade running, the inside while grading, an error, the Rounds and Nodes tabs, the consent dialog, the Add node entry, Ungroup and the graph after it, and every state of the card. `mockup-notes.md` lists what the drawings decided; this spec took from them: the count in the panel head, a double-click anywhere on the card but its name, Fit on entry, the note at most three lines in the head and edited there, *Error* versus *Stopped*, *Reading the look* and *Structure* for round 0. The owner's review (AG-H2, 2026-12-03): **names cut at about ten letters on cards are accepted** ("Accept the cut"; the default name stays *Reference Grade*); **the breadcrumb goes after Delete**, so the toolbar does not move ("Ok"); **the Add node entry is shown disabled without a provider**, with what it needs ("Yes"; §2.5). Pages 02, 03, 07 and 12 were redrawn to match.

## 18. Tasks

Milestone **AG** in `docs/15-milestones.md`: AG-01 this spec · AG-02 mock-ups · AG-03 removing the numeric node · AG-04 the container in the core · AG-05 the view inside · AG-06 pictures and measurement · AG-07 the catalogue, brief and tables · AG-08 the round request · AG-09 the grade service · AG-10 the panel · AG-11 `ym grade` · AG-12 evaluation, speed and finish; [HUMAN] AG-H1 to AG-H4.

## 19. As built

**AG-03: the numeric Reference Grade is gone (branch `ag-03-remove-numeric-rg`, 2026-12-03).**

- *Removed.* The fit (`reference_fit.rs`, `pipeline/fit.rs`, `ym_color::refgrade::{network,objective,params,search}`, `data/refgrade/`), the kind `reference_grade` (`NodeKind::ReferenceGrade`, `ReferenceGradeNode`, `HueCurves`, `Elements`, `NodeGraph::references`, `insert_reference_grade_after_main`, the graph errors `UnknownElement`, `HuePointsCollide` and `TooManyHuePoints`, the patch parts, the schema parts, the plan step and its `StepKind`, the preset and thumbnail cases), the colour kernel's hue and element steps (`N_HUE`, `N_ELEM`, `R_HUE`, the tail of binding 2, the element planes of binding 7 and the raster pass's ops 9 and 10; `node_apply` is as it was before RG-08), `ym_color::hue`, the display chain's element rows and guide chain, `MaskView.element` and the Elements eye, the evaluation tool (`tools/eval/refgrade`) and the `eval-scene` feature, `ym render --reference` and its three flags, `fit_reference`, `cancel_fit`, `fit_progress` and their types, the Reference, Light/Colour, Hue and Elements tabs and the Add node entry, the golden entry `node-reference-grade` (the default synthetic set is 71 entries), the `diag-alf-rg08` workflow and the twelve `photos-reference-grade-*` screenshots.
- *Kept, and where.* `ym_core::reference` and `Renderer::reference_snapshot` are as they were. The chooser moved to `ym_core::reference_hold` (`ReferenceHold`, `ReferenceInfo`, `ReferenceFailure`, `Core::reference_choose_file`, `reference_choose_photo`, `reference_info`, `reference_thumbnail`, `reference_clear`): it is generic over a node id and asks only that the photo has the node, so the commands `reference_choose_file`, `reference_choose_photo` and `clear_reference` and the webview's pieces (`store.chooseReferenceFile`, `startChoosingReference`, `stopChoosingReference`, `chooseReferencePhoto`, `clearReference`, the `choosing` state, `PickReferenceHint`, the strip's `mode="choose"`, `REFERENCE_TEXT`) stay; they have tests with a corrector standing in for the node (`ym-core/tests/reference_hold.rs`, the reference tests of `src-tauri/src/api/tests.rs`, `src/api.mock.reference.test.ts`, `src/state/store.reference.test.ts`) and nothing starts them until the container takes them in AG-04 and AG-10. The segmenter and the scene plumbing stay: `ym_ml::eomt`, `Renderer::reference_scene` and the photo's scene worker (`scene_prepare`, `SceneModel`, `SceneKey`; a few fields carry `#[allow(dead_code)]` until AG-06 reads them), `ym_color::mask_element` (`ElementScene`, `ELEMENT_COUNT` and the guided-filter `soft_masks`, `soft_masks_of_picture`, with their tests, the tile test now on `f32` planes), `ym doctor`'s Scene model row and `YELLOWMOON_TEST_SCENE`. The CIELAB measures are `ym_color::measure` (the module moved with its tests; `network_inputs` went with the network, and the two measure tests of the old test file came along).
- *Old documents.* `NodeGraph::read` takes a `reference_grade` item out before it parses the node, and `bridge_removed` joins the picture link into it to every picture link out of it and drops its key links; any other unknown kind is still `UnknownKind`. `has_removed_reference_grade(&Value)` and `REMOVED_REFERENCE_GRADE_NOTICE` (the sentence of §12) are public; the readers that open documents ask the raw document before they parse it: `AlbumPhoto::removed_reference_grade` becomes `AlbumOutcome::notice` and `OpenSummary::notice` (the webview shows it as the open's notice), `Preset::removed_reference_grade` becomes `PresetApplyReport::notice` (appended to the applied notice), and `ym render --settings` warns on stderr (`LoadedSettings::removed_reference_grade`). Nothing is written back: a preset file or an album that holds the node keeps it until it is saved again, when it is written without it. Tests: the reader (`ym-core/tests/removed_reference_grade.rs`: a chain, two in a row, branches, key links, a render bit-identical to the document without the node), an album and a preset that open without error and say so (`tests/album.rs`, `tests/presets.rs`), `ym` (`tests/render.rs`: the warning and the same file as the settings without the node) and the webview (`store.album.test.ts`, `store.presets.test.ts`).
- *Versions.* `PIPELINE_VERSION` stays **0.17.0**: the rule (`docs/01`) is a step when output pixels change or a kind lands; removing a kind changes no render of any graph without it and a graph with it reads without it, and the number is what the betas wrote.
- *The kernel changed.* `color.wgsl`'s `node_apply` lost its `rpix` argument and its last block, so the `diag-alf` gate of `docs/STATUS.md` (a change to `node_apply` or `run_nodes` passes `diag-alf` before a release) applies: the workflow RG-08 adapted for it (`diag-alf-rg08.yml`) left with the node, and the `diag-alf` workflow of its own branch has to be dispatched on this change before a release (`docs/STATUS.md`, *Waiting on the owner*).
- *Checks run (a Linux machine with about 5 GB of disk, lavapipe for the device, 2026-12-03).* `cargo fmt --all --check` and `cargo clippy --workspace --all-targets -- -D warnings` clean; `ym-color` all tests (885 passed, 12 ignored); `ym-gpu` the lib and `gpu_nodes`, `gpu_masks`, `gpu_raster_masks`, `gpu_chain` (508 passed, 6 ignored); `ym-core` the lib (286) and 22 integration files (`album`, `presets*`, `removed_reference_grade`, `reference_hold`, `reference_snapshot`, `settings`, `session`, `render_nodes`, `mask_view`, `node_thumbs`, `mixer_settings`, `blur_settings`, `film_settings`, `uniform_settings`, `render_graph`, `mask_raster`, `core`, `determinism`, `render_pixels`) and `any_graph` (28 passed: the random graphs, CPU and device, keep their pinned bits, so no render of a graph without the node moved); `ym-cli` the binary (72), `cli` (19), `docs` (7), `render` (58) and `parity` (45, CPU and device legs); `yellowmoon-app` (256 + 4, with the real `ym` as its sidecar, so the app-against-`ym` bytes agree); `golden` (74); `ym-ml` `scene`; `npm test` (188 files, 3310 passed, 9 skipped) and `npm run build`. **Not run:** the rest of `cargo test --workspace` (about 80 more integration files of `ym-core` and the other crates; the disk could not hold their binaries), `cargo deny check` (not installed here), `golden check` (the synthetic ARW set needs `tools/fetch` data this machine does not have; the default set is 71 entries, the manifest test passes), `npm run e2e`, and every Mac-only check (Metal, `diag-alf` on the eight runners, the window).

**AG-04: the container in the core (branch `ag-04-container`, 2026-12-03; from `ag-03-remove-numeric-rg`; not pushed).**

- *Format.* `NodeKind::AgentGrade` (JSON `agent_grade`, `crates/ym-core/src/settings/agent.rs`: `AgentGradeNode` with `strength` 0 to 1, `summary` cut at 240 characters, the inner graph), `note` (240 characters) on every numbered node, the inner checks (`NodeGraph::new_inner`, `read_inner` and the inner-graph rules in `settings/graph.rs`: own ids, inner Input and Output written as `{"id":"input"}` with no `kind`, no Main, no container inside, at most 32 nodes, the other limits of `docs/23` §3.5), and `settings.schema.json`. A container inside a container ("A Reference Grade can't hold another Reference Grade.") and more than 32 inner nodes ("A Reference Grade can hold up to 32 nodes.") are refused with their own sentences.
- *Inlining.* `NodeGraph::inlined` (`settings/inline.rs`) runs in `plan_graph`; the plan id of an inner node is `0x8000_0000 | container << 16 | inner` (a path hash past 15 and 16 bits), the implicit Strength Layer is path (container, 0). `PhotoSource.settings` is already flat, so what remains of the containers is the `InlineMap` of the graph (`inlined_containers()`), which thumbnails and the mask view read. A bypassed or empty container inlines nothing.
- *Keys.* The grade key hashes the flat plan, so the inner graph and Strength are in it and no name, note, summary or place is.
- *Thumbnails and mask view.* `NodeThumbnail` and `MaskView` carry an optional `inner`; the picture of an inner node equals the picture of the same node placed outside, and so does its mask view (`tests/agent_grade_render.rs`).
- *Patches.* `NodePatch.graph` is a recursive `SettingsPatch`; undo is `SettingsPatch::between`; the webview mirror (`settingsGraph.ts`: `applyInnerPatch`, `diffGraph`, `foldNode`) and the mock follow it. Copy, paste, presets and albums carry the container whole (`tests/album.rs`, `tests/presets.rs`).
- *Ungroup.* `DevelopSettings::ungrouped` and `SettingsPatch::ungroup` (`settings/ungroup.rs`), `Session::ungroup_nodes`, the shell command `ungroup_nodes` (answers `UngroupPlan`: the patch, the new id of each inner node, the Layer and the Pass) and `ungroupContainer` in the webview. The render after Ungroup is bit-identical, a masked last inner node included (decisions 19 and 20).
- *Reset.* Decision 21 (`resetNode`).
- *Version.* `PIPELINE_VERSION` **0.18.0**: a new kind and a new field; no existing graph changes by a bit.
- *Golden.* `node-agent-grade` (72 of 72 identical on the CPU; the picture is the same as two correctors placed by hand, which `tests/agent_grade_render.rs` holds). Deviation from §3.4 as first written: two inner correctors under an inverted Radial row and Strength 0.7, no Object or Colour range row (the golden render has no model weights, and the other mask kinds have their own entries).
- *Random graphs.* `tests/any_graph.rs` wraps the generated graphs in a container: the same bits as the flat graph at tiles 97, 160 and 256 and 1, 3 and 4 threads, Strength 0 equals the picture without it, and on the device (lavapipe in CI) the frame equals the flat graph's frame and is within the CPU's bounds.
- *Not in this task.* The panel, the view inside, the grade itself and `ym grade` (AG-05 and later).

**AG-05: the view inside (branch `ag-05-view-inside`, 2026-12-03; from `ag-04-container`; webview only, not pushed).** §4 as written, with the decisions 22 to 33 of §16. The closed card (stack glyph, "N nodes" or "Empty", the badge), going in by double-click, Enter and **Show nodes** (and `enter(id, inner)` for the Nodes tab), the breadcrumb, In and Out, chips, the note, the first inner node selected, Fit on entry, the region "Inside <name>, N nodes", editing inside as recursive patches (one undo step each), the read-only inside while grading (driven by `setGradeRun`), leaving (Graph, Esc, Backspace, switching photos), **Ungroup nodes**, **Edit note**. Left for AG-10: the grade service calling `setGradeRun`, the Nodes tab (the panel has a placeholder card with Show nodes), the Reference Grade entry of Add node, the Cancel button of the banner (`onCancelGrade`). Tests: `e2e/agent-grade-view.spec.ts`, unit tests for `scope`, `gradeState` and `scopedStore`, the states 103 to 105 in the focus-order, contrast and axe specs, and `design/screenshots-c2/photos-agent-*.png`. The numeric Reference Grade's states 98 to 102, removed by AG-03, were also removed from the focus-order, contrast and a11y lists, where they were left.

**AG-05b: tools inside (branch `ag-05b-tools-inside`, 2026-12-04; from `ag-integration`; not pushed).** Every tool that names a node to the core now works inside a Reference Grade: Pick colour (both taps), the range, depth and centre picks, Focus plane, Object clicks and boxes, Brush and protect strokes, the film tile, the histogram and the chroma scatter, with the point, handle, stroke and face overlays drawn inside. Decision 65 and the amended decision 24 of §16. Tests: `tests/agent_grade_render.rs` (inside equals outside), the bridge test in `src-tauri/src/api/tests.rs`, `src/state/scopedStore.tools.test.ts`, `e2e/agent-grade-tools.spec.ts`.

**AG-06: pictures and measurement (branch `ag-06-measurement`, 2026-12-03; from `ag-04-container`; not pushed).**

- *Measurement.* `ym_color::grade_check` (CPU, f64) takes an sRGB 8-bit render, a reference, an optional before picture and named regions (masks or boxes). `check(&CheckInput)` returns a `GradeCheck`: the frame row (L* p10/p50/p90), colour by tone rank (darkest 30 %, middle 40 %, brightest 30 %), per-element median L*, hue and chroma against the reference, and the shading table. `summary().line()` gives the count line ("14 of 16 rows in tolerance; no flags"); `gap_text()` and `shading_text()` give the two tables as plain text. Tolerances: L* 5, hue 10 degrees where both chromas exceed 8, chroma 5. Palette regions are not judged on L*. The flags *flattened*, *harsher* and *repainted* count like gaps. Pairing of elements is by class, with the `palette.py --near` rule for elements the reference lacks (`pairing.rs`).
- *Fixtures.* `crates/ym-color/tests/fixtures/grade_check/` holds a 192 by 128 synthetic scene with masks, a flat-filled and a shaded garment over a before picture, and `expected.json`, made by `tools/agent-grade/make_grade_check_fixtures.py` by replaying the proof of concept's Python on the same pictures. The Rust numbers match within 0.001 L* and 0.2 degrees of hue (gate 0.1 L* and 1 degree). The flat garment is flagged *flattened*; the shaded one passes.
- *Pictures.* `Renderer::grade_picture`, `mask_picture` and `person_crops` (`pipeline/grade_pictures.rs`) return sRGB 8-bit pictures with sizes; JPEG encoding is `ym-agents`' job. The before picture bypasses one container and renders through the Output. A mask picture is the node's input and the Mask only view side by side at 512 px. A crop is the person's box grown by a quarter, from a 1536 px render, beside the before crop.
- *Elements.* `Renderer::find_elements` (`pipeline/grade_elements.rs`) returns scene classes from EoMT, skin and hair from MediaPipe Selfie Multiclass, and people as instances (EoMT person pieces, or Apple Vision People on a Mac), each with a mask at the picture's size and a box. A missing model gives no elements, never an error; only cancel is an error.
- *Device.* Renders use the renderer's device when it has one, else the CPU; there is no forced-CPU option (section 16, row 43). No existing pass changed: `node_apply` and `run_nodes` in `color.wgsl` are untouched. Device renders may differ from the CPU within the existing device tolerances (on lavapipe, 1 code of 255 here).
- *Not run.* The whole workspace suite, and Mac-only checks: Apple Vision People, Metal, and the real model weights on a photo.

**AG-07: the catalogue, brief and tables (branch `ag-07-catalogue`, 2026-12-03; from `ag-04-container`; not pushed).**

- *The generator.* `crates/ym-core/src/agent_grade/catalog.rs`: `catalogue_for(&Availability) -> Result<Catalogue, CatalogueError>` over the compiled-in schema, and `generate(&Value, additions, &Availability)` over any schema `Value` (the test adds a kind to a copy). The text has the node kinds (the common `note` field once; a long description already written is replaced by "as in ..."), the mask rows, the field shapes, the shared types, the film stock and paper ids, then the additions; `agent_grade` never appears. `Catalogue.examples` has a JSON example of every kind and mask kind (and of the tricky field shapes); the test wraps each in a container and runs the core's checks. About 42,000 characters with everything available.
- *Data.* `data/agent-grade/brief.md` (about 17,000 characters), `catalog-additions.md`, `effects.json`, `hue_map.json`; compiled in (decision 44); `ym_core::agent_grade::{brief, catalogue_additions, tables_text, Tables}`; the tables read as the "Control strengths and hue map" text (`Tables::text`), with `HueMap::{node_to_display, display_to_node}` for code that wants the numbers.
- *Tool.* `tools/agent-grade/calibrate` (package `agent-calibrate`, a workspace member): decisions 45 and 46. 22 controls (trim, grade, wheels, curves) and the 12-row hue map. Re-run command in decision 45.
- *Schema.* Descriptions are product text now (units, LogC4 code values, node hue against displayed hue, feather and grow as fractions of the long edge, Colour Uniform's compression and flattening); the stale "until BL-04" and "S-11b" sentences are gone; `mask_depth` is new (decision 47). The generator drops sentences about the program's own documents and panel from what it prints, so the schema may keep them.
- *Version.* `PIPELINE_VERSION` stays **0.18.0**: no render changes; the schema only gains a row the core already read.
- *Not in this task.* The round request that puts these in a prompt (AG-08, AG-09).

**AG-08: the round request (branch `ag-08-round-request`, 2026-12-03, from `ag-03-remove-numeric-rg` ef512415; not pushed).**

- *API (`ym-agents`, `src/grade.rs`, re-exported at the crate root).* `GradeRound { system, text: Vec<GradeText>, pictures: Vec<GradePicture>, schema: Option<String>, timeout }` (`GradeRound::new(brief)`, `.with_text`, `.with_picture`; timeout 300 s; at most 16 pictures; a picture is `GradePicture { name, label, picture: AdvisorPicture }`, the name being the file stem `agy` finds it by, `reference`, `before`, `render`, `mask-2`, `person-1`, lower-case letters, digits and `-`, unique, never `request`); `GradeText::new(heading, body)` and `GradeText::json(heading, &Value)` for the catalogue, the tables, the current inner graph and the history; `GradeRunner::new(tool, program)` (`custom` for the tests), `run(&GradeRound) -> Result<GradeAnswer, GradeError>`, `canceller() -> GradeCancel` and `cancel()`. `GradeAnswer { body: GradeBody { look, changed, graph, notes, regions, done, reasons }, model: Option<String>, tool }` with `is_haiku_class()`; `is_haiku_class(&str)` is a case-insensitive "contains haiku". `GradeError`: `Invalid` (nothing started), `Io`, `Timeout { seconds }`, `RateLimited`, `NotSignedIn`, `Refused`, `Crashed(text)`, `Malformed(Vec<String>)` and `Cancelled`; `kind()` gives Auto's `FailureKind` (none for a cancel), `is_repairable()` is true only for `Malformed`, `repair_text()` is the problems as a message to quote back for the one repair try, and `words(tool)` is the clause for the panel ("Claude Code reported a rate limit"; AG-09 adds "Your grade is back to round 3."). A run is stateless and blocking; the texts are `## heading` blocks, the pictures are encoded by `jpeg.rs` (4:4:4, quality 92, as Auto's, `docs/22` §6.1).
- *The answer's schema (`schema.rs`).* `grade_schema_text()` (compact ASCII, plain types and descriptions, no `if`/`then`: `look`, `changed`, `graph` as an object with `items` and `links`, `notes` by node id as text with at most 240 characters, optional `regions` and `reasons`, `done`) and `parse_grade(&Value, Option<&str>) -> Result<GradeBody, Vec<String>>`: a JSON string is parsed once, nulls and keys outside the form are dropped (as Auto's), every violation is listed in plain words with where (`at graph: "links" is a required property`, `at look: ... is longer than 5 characters`), at most 10; `done` without a reason line and a `notes` key that is not a node id are problems too. The core's checks of the inner graph, and the mask kinds this machine lacks, are AG-09's: the request carries an answer with a `subject` mask untouched. The answer's `look` is what AG-09 stores as the container's `summary` (§2.1, at most 240 characters; `look` allows 600 so that the structure pass can say more, and AG-09 cuts or asks).
- *How the pictures reach the programs.* **Claude Code:** one stream-json user message on standard input, as Auto's, with a text block of the texts, then for each picture a label block ("Reference:") and a base64 `image/jpeg` block, then a closing line; `--system-prompt-file` holds the brief; the arguments are Auto's with **no `--model` and no `--effort`** (a developer's `YELLOWMOON_CLAUDE_MODEL` still adds `--model`), `--max-turns 3`, the schema as given, no session. Over 10 MB of standard input is `Invalid`. The model is read from `modelUsage` (most output tokens), as Auto's. **`agy`:** each picture is written as `<name>.jpg` into the empty working folder and named with `@` in the prompt (`- @reference.jpg: Reference`) and also in words, with `--sandbox`, the schema as a file, `--print-timeout` ten seconds under the request's (290 s), no `--effort`, no `--model`, no `--continue`; the prompt and its text are in one argument up to 100 KB, and a longer text goes to `request.md` in the folder, named with `@`. The envelope names no model, so `agy` answers have `model: None` and no Haiku notice.
- *Verified and not verified for `agy`.* Verified here, against the fake `agy`: the files and their names, that every `@name` is in the prompt, that the fake finds exactly the pictures and rejects an unnamed one, the arguments, the long-text file, the envelope and exit-code reading (shared with Auto, `docs/22` §8.3). **Not verified, and not verifiable on this machine: that `agy -p` gives the model the pixels of a picture named with `@file` (the owner's statement of 2026-10-26, `docs/22` §19) or by its file viewer, that it does so for sixteen files, that `request.md` is read when named, and that `--sandbox` lets it read the folder.** That check needs a Mac with a signed-in `agy` and is **AG-H3** (`docs/STATUS.md`): grade one photo against one reference through `ym grade` (AG-11) or the panel with a real `agy` and see whether the answer talks about the reference's colours. If the pictures do not arrive, `agy` is dropped from Reference Grade, as `docs/22` says for Auto, not worked around.
- *Cancel, time and clean-up.* 5 minutes per request (`GradeRound::timeout`); `GradeCancel::cancel` signals the process group before it returns and the run returns `Cancelled` within 2 s (`SIGKILL` for a group that ignores `SIGTERM`); a time-out kills the group (children included) and returns `Timeout`; the private folder (`ym-auto-*`, mode 0700) is deleted on success, error, time-out and cancel, and the tests count leftovers in a folder of their own. The runner reads no environment but the developer's model variable and sets Auto's profiles (`EnvProfile::Claude`, `Agy`).
- *Breaker.* A runner has none, and nothing of it reaches `Core::execute`: three failed rounds leave Auto's advisor over the same program answering with no breaker sentence, and three Auto failures do not stop a grade (`tests/grade.rs`). A sign-out found by a grade does not flip Auto's cached state either: AG-09 may call the advisor's `refresh_asked` after `NotSignedIn` if it wants the panel's Auto status to follow.
- *Consent (`ym-core`).* The key is `grade_consent { claude, agy }` in `preferences.json`, next to `auto_consent` and the same `AutoConsent` type: `Preferences::grade_consent` (both false, an older file reads as both false with no warning), `PreferencesPatch::grade_consent` (replaces it whole; it never gives Auto a consent, and choosing a cloud provider for Auto still needs `auto_consent`), the forgiving reader shared with `auto_consent` (the warning names the key). Mirrored for the app in `src-tauri/src/wire.rs`, `src/api/types.ts`, `src/api/bindings.ts` and `src/api.mock.ts`; the dialog and the store are AG-10, the check before a round is AG-09.
- *The fakes (`fakes.rs`, `ym-fake-claude`, `ym-fake-agy`).* A request whose schema requires `graph` and `done` is a grading round; `YM_FAKE_GRADE` is a comma list of what each round does by its index (`good`, `done`, `bad`, `words`, `rate`, `crash`, `signedout`, `timeout`, `haiku`, `unavailable_mask`; after the list `good`). The doubles check the request: a label before every image, JPEGs that decode, no `--effort`, no `--model`, the working folder's files each named in the prompt. `tests/grade.rs` drives every scenario for both programs (`haiku` for Claude Code only).
- *Ambiguities.* §5.3's example has `look` and `changed`; the task text's `summary` is read as `look` (above). §7.1's `GradeRound { ... timeout }` has the timeout and the schema on the round, which they are. §7.1 says "one provider slot": a slot is the caller's count (`AutoAdvisor::concurrency()`), so the runner does not take one.
- *Checks run (Linux, 2026-12-03).* `cargo fmt --all --check` and `cargo clippy -p ym-agents -p ym-core --all-targets -- -D warnings` clean; `cargo test -p ym-agents` (183 tests: 61 in the lib, 18 in `tests/grade.rs`, `no_network` 3, the rest as before); `ym-core` `--lib preferences` (22) and `--test core` (16); `tsc --noEmit` and the vitest files that read preferences (356). Not run: `src-tauri` (the `wire.rs` mirror compiles by inspection only), the rest of the workspace, a Mac, a real program.

**AG-09: the grade service (branch `ag-09-grade-service`, 2026-12-04; from `ag-integration`; pushed, released in 0.2.5-beta.3).**

- *Service.* `ym_agents::grade_service` (decision 51): `GradeService::begin` checks and holds the place, `GradeJob::run` does Prepare, the structure pass, up to six rounds (validate, render, mask pictures and crops, measure, ask again) and End; it answers one `GradeResult` with the `SettingsPatch`, the message, the kept round and the notice of a small model. A bad answer is asked about once more in the same round; a second bad answer or a program failure reverts to the last good round with the sentence of decision 59. Cancel, the 5 minute request cap and the 20 minute cap keep the last good round. The round history is session memory (`rounds`, `use_round`, `forget_*`).
- *Shell.* Commands `start_grade(photo_id, node_id, provider, start_over)`, `cancel_grade -> bool`, `grade_rounds -> GradeRoundInfo[]`, `use_grade_round -> UsedGradeRound`, `grade_consent_set(provider, agreed) -> Preferences`; events `grade_progress`, `grade_round`, `grade_ended`. The store turns progress into `setGradeRun` and applies the ended patch as one undo step. `api.mock.ts` plays three fake rounds ending `done`.
- *Tests.* `crates/ym-agents/tests/grade_service.rs` (20 tests, the Loop row: three rounds ending `done`, a bad answer repaired, two bad answers reverting with the message, timeout, rate limit, crash and sign-out reverting to the last good round, cancel between asks and in flight, the caps, an unavailable mask kind refused with its sentence, nothing written but temp folders that are deleted, determinism, and the app and `ym` using the one service); three shell tests in `src-tauri/src/api/tests.rs`. `no_network` is unchanged (ym-agents gained `ym-color` and `ym-gpu` only).
- *Left at the time, done since.* AG-10 (below): the panel, the consent dialog, Add node, the Rounds and Nodes tabs. AG-11 (below): `ym grade` (stderr rounds, exit codes, Ctrl-C, `--json`), which sets `consent_for_run` and calls `runner_for`.

**AG-10: the panel (branch `ag-10-panel`, 2026-12-04; from `ag-09-grade-service` plus `ag-05b-tools-inside`; pushed, released in 0.2.5-beta.3).**

- *Panel.* `GradeTab`, `RoundsTab`, `NodesTab` (`src/screens/nodes/`), the tabs `grade`, `rounds`, `nodes` (`components/tabs.ts`), state in `gradePanel.ts` and the store (`startGrade`, `cancelGrade`, `useGradeRound`, `answerGradeConsent`, `refreshGradeRounds`). §8 as written; decisions 80 to 87.
- *Consent dialog.* `src/screens/dialogs/GradeConsent.tsx`; Add node entry in `AddNodeMenu.tsx` and `graphOps.ts` (`addAgentGradeNode`).
- *Core change.* `GradeEvent::Round` and the shell's `GradeRoundEvent` gain `patch` and `summary` (decision 83); test `each_round_event_carries_the_round_s_inner_graph_and_summary`.
- *Tests.* vitest (the copy table, the mock, the menu, the tabs), `e2e/agent-grade-panel.spec.ts` (17), states 106 to 114 in the axe, focus-order and contrast audits, nine screenshots in `design/screenshots-c2/`.

**AG-11: `ym grade` (branch `ag-11-ym-grade`, 2026-12-04; from `ag-09-grade-service` e53c515a; pushed, released in 0.2.5-beta.3).**

- *Command.* `ym grade <photo> --reference <picture> [--auto-provider claude|agy] [--settings <file>] [--node <id>] [--out-settings <file>] [--json] [--cpu]` in `crates/ym-cli/src/grade.rs`: opens and develops the photo, applies `--settings`, adds the container after Main or checks `--node`, holds the reference (`Core::reference_choose_file`), asks `runner_for` and `GradeService::begin` and runs the job with a sink that prints to stderr and keeps the rounds for `--json`; then applies the service's one patch with `Core::update_settings` and writes the document. `docs/10` describes it (the *`grade`* section, the commands table, exit codes, Ctrl-C, tests). Decisions 70 to 77.
- *Shared, not copied.* The settings file is read by `render::load_settings_file` (the code `render` had inline, now one function: same warnings), the GPU policy and its sentences by the functions of `render`; `runtime.rs` gained `CoreSettings::grade_program`, `saved_preferences` and `register_cancel_hook`.
- *Tests.* `crates/ym-cli/tests/grade.rs` (16, over `ym-fake-claude`; run with `YM_REQUIRE_FAKE_CLI=1` so a missing double fails): `done` writes the container and exits 0, the rounds on stderr in order, the rounds limit exits 0 with "Stopped after 6 rounds", a rate limit after round 1 exits 1 with round 1 written, a crash before any round exits 1 and leaves the container empty, `--node` on the container of an earlier run (no second container) and on a corrector or a missing node (exit 2), `--json`, the small-model warning, no program named or saved (and `apple`, `yellowmoon`), the saved program with and without the app's grade consent, a program that is not installed (exit 1), a reference too small (exit 2) and a missing photo (exit 5), the photo never written, the document rendering with `ym render --settings`, Ctrl-C by `SIGINT` during round 1 (exit 130, the structure pass on stdout, no temporary folder). Three unit tests in `src/grade.rs` for where the container goes. The help snapshots (`help_ym`, the new `help_grade`) and `no_network` (which covers `ym-cli`) pass.
- *Not verified.* Against a real Claude Code or `agy` (AG-H3); the 20-minute cap and a GPU render through `ym grade` (the tests use `--cpu` and the caps are the service's own, tested in `crates/ym-agents/tests/grade_service.rs`); Ctrl-C twice.

**30-minute cap and plain `agy` errors (`ag-grade-time-cap`, 2026-12-04).** `Limits::default().total` is 30 minutes. `GradeService::ask` marks a request whose time was cut to what was left of the grade and ends the grade as `Stopped(Minutes)` when that request times out (`Fail::OutOfTime`). `agy::exit_three` returns a time-out for `DEADLINE_EXCEEDED` after our own limit and shows an error line by its `short_error`. The agy double has a `deadline` grading step. Tests: `crates/ym-agents/src/agy.rs` (unit), `crates/ym-agents/tests/grade_service.rs`. The mock-up HTML and pictures under `design/agent-grade/` still show "20 minutes" (only the copy row in `build.py` was changed).
