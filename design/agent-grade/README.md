# Reference Grade (agent) mock-ups

Mock-ups for the **Reference Grade** container node (node kind `agent_grade`; the spec is `docs/35-agent-reference-grade.md`; task AG-02, 2026-12-03, waiting on the owner's review). Same method as `design/blur/`, `design/colour-uniform/`, `design/mixers/` and `design/reference-grade/`: pages at 1440 × 900 built from the app's captured DOM and CSS, shot at 2× to JPEGs, the graph at 100 % zoom unless a page says otherwise. `index.html` walks through the pictures. `docs/35` wins wherever the two differ; `mockup-notes.md` lists what the drawings decided and what looked wrong once drawn.

**What the node is.** In the photo's graph it is one card (stack glyph, a count such as "5 nodes", a state badge). The person can go inside it to see the graph of ordinary nodes that Claude Code or Antigravity made, with a breadcrumb *Graph › Reference Grade* in the toolbar after Delete, the inner Input and Output labelled *In* and *Out*, chips *2·1* to *2·5* and the agent's one-line note on each node. Its panel has three tabs: Grade, Rounds and Nodes.

**The pictures are drawings, and the results are drawings.** The photo before grading is the drawn lakeside village, the reference is the drawn harbour at dusk, and the graded pictures are the earlier numeric mock-ups' computed results (`design/reference-grade/html/assets/`, copied by `html/make_assets.py`). The picture with the person's mask (`show-mask-person.jpg`) and the rounds' thumbnails are made from them by the same script. No photograph, no film still, no third-party picture, nobody's likeness. **No agent was run: the sentences, notes, rounds and numbers are invented to show the screens** (the notes follow the examples of the spec). The inner cards' thumbnails are the drawings' stages, not the output of the five nodes.

| File | What it shows |
|---|---|
| `01-closed-card.jpg` | The container selected in the photo's graph (badge *Graded*, "5 nodes"); the Grade tab after a grade: reference and Choose reference… / Clear, Grade again with its caret, the summary, "Graded in 4 rounds", Strength 100 %, Show nodes |
| `02-inside.jpg` | Inside: breadcrumb, *In* and *Out*, five cards with chips and links, 2·4 People selected with its ordinary panel and its note under the name; the tooltip of 2·3 |
| `03-inside-show-mask.jpg` | Inside, People, Show mask on: the person's Object mask on the photo; the Mask tab with one Object row (whole person; Feather 1 on the screen, 0.01 stored) |
| `04-new-node.jpg` | Just added: *Not graded*, "Empty", no reference, Grade off with "Choose a picture to match." |
| `05-choose-reference.jpg` | The Choose reference… menu: Image file…, Photo in the strip |
| `06-grading.jpg` | Grading: *Round 3 of 6*, *Asking Claude Code*, the agent's last sentence, Cancel (Esc); card badge *Grading · 3 of 6* |
| `07-inside-while-grading.jpg` | Inside while grading: toolbar buttons, panel and sliders off, "Grading… Cancel to edit." |
| `08-error.jpg` | "Stopped: Claude Code reported a rate limit. Your grade is back to round 3." |
| `09-rounds.jpg` | Rounds tab, newest first: thumbnail, round, sentence, "14 of 16 rows in tolerance; no flags", Use this round |
| `10-nodes-tab.jpg` | Nodes tab: chip, name, note and a mask glyph per inner node |
| `11-consent.jpg` | The consent dialog of §7.5 over the app |
| `12-add-node-menu.jpg` | Add node menu with Reference Grade and its line |
| `12b-add-node-no-provider.jpg` | The same menu with no provider: the entry is shown, off, with "Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading." |
| `13-ungroup-menu.jpg` | The container's More menu with Ungroup nodes |
| `14-ungrouped.jpg` | After Ungroup: Input → Main → five nodes → Output, numbered 02 to 06, at Fit 82 % |
| `states.jpg` | Sheet: the card in every state (five badges, selected, bypassed, one node), the breadcrumb, panel states (no provider, a cap, the model notice, the structure pass, empty Rounds and Nodes), the Grade again menu and a table of every sentence of the panel with a key |

`01` to `14` (with `12b`) are 2880 × 1800; `states` is a full-page sheet at 1.5×.

## Files

- `html/pages/01.html` … `14.html` (with `12b.html`) and `states.html` are the screens as pages. They load the app's compiled stylesheet and the other mock-ups' sheets from `design/mixers/html/`, `design/nodes/html/`, `design/skin/html/`, `design/colour-uniform/html/cc.css` and `design/reference-grade/html/rg.css`, then `html/ag.css` (the new pieces only: the card's badge and count, the breadcrumb, the head's note, the three tabs, the sheets). The pictures come from `html/assets/`; keep the folders together. The folder may be removed later.
- `html/build.py` writes the pages (Python 3, `bs4`; it imports the Reference Grade, Colour Uniform, skin and mixers builders, so it is not run with `-I`). `html/make_assets.py` copies and derives the pictures (Pillow, numpy). `shoot.mjs` renders the pages.
- To rebuild, in this folder (Playwright is found through `NODE_PATH`; never run `playwright install`):

```
python3 -I html/make_assets.py
python3 html/build.py
NODE_PATH=/usr/local/lib/node_modules_global node shoot.mjs        # or: node shoot.mjs 01 02
```

None of it is product code.
