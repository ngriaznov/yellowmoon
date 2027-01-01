# What the drawings decided

- **Card.** Draw lines is a toggle laid out like Pick white (icon, label, "or press K"), then the note, then the four sliders. The note sits under the toggle, not at the foot, so that it is seen without scrolling at 1180 × 760.
- **Lines.** White over a dark casing, which reads on sky and on dark stone, with no yellow. Vertical is solid and level is dashed: a shape, not a colour. (The alternative, a V or L chip on each line, would cover the edge being traced.)
- **Ends.** Open rings, so the edge shows through. The selected line is thicker and its ends are filled.
- **While drawing.** No frame handles, so a press always draws; the frame is a hairline and the dim outside is lighter (0.4 instead of 0.55), so edges outside the frame can be traced. At rest the frame is today's.
- **Outside the photo** is black, as with Straighten today.
- **Magnifier.** 168 px, up and to the left of the pointer (it must flip near an edge). Inside it the line is a hairline on the traced side only.
- **Refused line.** Drawn red with dotted extensions and a cross where the two would meet, while the sentence shows; then it goes. Red is for what failed (`docs/11`).

## Wording added (drafts)

| Where | Words |
|---|---|
| Card note, Draw lines on, no line | Drag along an edge that should be upright or level. |
| Toggle tooltip | Draw along an edge that should be straight (K) |
| Card Reset, accessible name | Reset perspective |

The crossing and limit sentences are those of `docs/40`.

## Heights (measured)

Title block 142 px, Frame 205 px, Perspective 270 px (302 px with a one-line limit note). At 1440 × 900 the cards fit (744 px). At 1180 × 760 they scroll in 604 px: 617 px at rest (13 px below the fold: only the card's bottom padding), 649 px with the limit note.

## Found while drawing, for PC-03 and the owner

1. **Aspect tilts lines.** With `A` inside `H` (section 2.1) and Straighten after it, a stretch turns upright lines away from upright whenever Straighten is not 0 (at Straighten −13.4° and Aspect +12, about 2°). The mock-up applies `A` after Straighten.
2. **"The smallest angles" is not the table of section 1.** Solving all three angles for two level lines gave Vertical −12° on the church. The sketch holds the unused angles at 0: one line solves Straighten only, two of one kind solve their angle and Straighten.
3. **Real lines can ask for absurd angles.** Two vertical lines and the church's string course give a Horizontal of over 200°. The plain Gauss–Newton of the scratch check diverged on such input; the sketch damps it.
4. **At the limit the lines are not met.** Horizontal is cut to 30° while Straighten keeps the value solved for 55.8°, so the picture looks tipped. Solving Straighten again at the cut angle would look better.
5. **Four lines on a real photo** are met to about 0.25° at worst, not exactly.
6. **Today's app:** a tall crop frame covers the camera chip at the bottom right of the photo cell in Crop (the mock with a turned photo does it too).

## Open questions

- What does a third line of one kind do? Proposed: it replaces the older one.
- "Two lines that cross inside the photo": the lines as drawn, or carried on to the photo's edges? The mock-up carries them on.
- Is hiding the frame's handles while drawing right?
