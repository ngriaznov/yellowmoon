# Object Removal mockups: notes

Task OR-03, 2026-12-12. The drawings follow `docs/37` and the recommended defaults of its section 11. Where the spec gave no copy, the wording is ours and is listed on `states.jpg`.

## What the drawings decided

- **Panel fit (measured, Chromium, 1440 x 900).** The Method control (Auto, Heal, Fill) and the Tools control (Click object, Brush, Spot) are each 351 px wide with 115.7 px segments. The longest labels (Click object 64.7 px, Auto 26.8 px) leave at least 50.9 px free. Nothing clips. WKWebView is a Mac check (M0-H4).
- **Card heights.** Tools 141 px, Removals 95 empty and 185 with two rows, Selected removal 306, View 176. The scroll area is 678 px, so a heal with a source needs 129 px of scroll.
- **Accent.** The Detail tab's colour (peach), as Blur. Drawn on one tab, "Removal".
- **Card glyph.** A dashed ring with a stroke through it that runs past the ring, 13 px in the footer. Compare `states.jpg`: the Bypass glyph is a solid ring with a slash.
- **Photo chip.** "Removal · Spot", "Removal · Brush", "Removal · Object" while a removal is selected; "Spots" for Show spots.
- **Row sub-line.** "Heal", "Fill" or "Heal and fill", then " · Finding..." or " · Can't be made", or the empty-selection sentence. "Ready" is never written; it is the normal state.
- **Source row.** The value is "Automatic" or "By hand"; "Source N of 8." goes in the hint line below.
- **Brush size.** Drawn at 0.008 of the long edge so Auto heals; the default 0.03 would be Fill.
- **Pictures.** Six specks of 3 to 5 px radius (0.18 to 0.27 stop) and a 3.2 px wire on a 1500 px sky. Numbers from the sketch: sky holes 5875 px (0.39 %), mean error in the holes 0.0128 to 0.0006 codes, outside the holes unchanged; lane line 12.8 px thick (0.0085 L), healed in 9 pieces, 0.0336 to 0.0085; bin 164 px (0.109 L), Fill, 2.87 % of the frame, 0.105 to 0.012 (stand-in); fence 0.087 to 0.059 with visibly broken pickets; mole on skin heals, 0.0085 to 0.0020. Show spots at 25, 50 and 75 is T = 0.013, 0.0065, 0.00325 codes (0.20, 0.10, 0.05 stop).

## Wording added (ours)

Removals empty line "Nothing is marked yet. Each thing you mark is listed here."; the tool lines for Spot and Brush; "Copies a nearby patch and matches its tone."; "Drag the second outline to choose the source yourself."; "Auto: healing and filling · 3 pieces"; the View note "The Show mask view is the toolbar's and the key M."; all tooltips (see `states.jpg`).

## Questions for the owner

**Answered 2026-12-12: the owner accepted every recommended answer** ("All recommended answers are fine, go ahead"). Show spots shows the output; the glyph, the peach accent, the chip wording, the nothing-found sentence and the 1 to 100 numbers stay; no warning on a failed fill; **a halo round the spot cursor** and **Add node's tooltip saying the node goes right after Main** are built in OR-16 and OR-17.

1. **Show spots reads the node's input (docs/37 2.6), so it still shows every speck after they are removed.** `08b` shows it (0 of 6 specks seen on the output, 6 of 6 on the input). Recommended: read the node's output with the removals on, and let the eye on a row turn one off. `docs/37` §2.6 now says this; say if you want the input instead.
2. **Card glyph.** The dashed ring with a slash could be mistaken for Bypass. Recommended: the drawn one (13 px it reads as a dashed ring); the alternative is a cross inside the dashed ring, which reads as delete. Also, docs/37 section 5 says "beside the mask glyph" but the node has no Mask tab, so only its own glyph is drawn.
3. **Accent.** Detail's peach (drawn) or a colour of its own. Recommended: peach, one fewer colour.
4. **Photo chip wording** as above. Recommended: keep.
5. **Nothing found by an Object click.** The sentence shows in the Selected card and the row says "Click the object on this photo." Recommended: keep. Brush Size and Hardness are plain numbers 1 to 100 (30 and 50 %); confirm.
6. **Fill fails on structure (the fence) and the panel says nothing.** Recommended: no score and no warning, since the node cannot tell; the person looks and marks less or switches to Heal.
7. **Spot cursor.** The starting 0.4 % L radius is a 9 px ring at Fit 28 %; tiny. Recommended: keep the radius, draw the ring with a halo.
8. **Add node places the node right after Main** whatever is selected (as specified). Recommended: keep, and say so in the menu tooltip.

## Unclear or inconsistent in the spec

- Section 5 refers to a mask glyph; the node has no Mask tab.
- Show spots reads the input, so it cannot confirm a removal (question 1).
- A brush stroke's thickness is its size in L, so the default Brush size (0.03 L) is never "thin": Auto fills it. `docs/37` §2.2 now starts the Removal Brush at 0.008 L. A spot circle drawn around a speck of radius r is about 2.9 r thick, so specks of radius over about 5 px on a 1500 px photo are Fill, not Heal; the drawings use smaller specks to show Heal.
- Section 13 lists page 08 as one page; it is the app screen `08` and the sheet `08b`. Pages 07, 09, 11, 08b and states are sheets, not app screens.
- An Object selection includes the contact shadow, though section 1.2 says the person marks shadows.
- The Heal pieces count and the "Source N of 8" note have no copy in the spec.
