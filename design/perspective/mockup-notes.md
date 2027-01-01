# What the drawings decided

- **Card.** Draw lines is a toggle laid out like Pick white (icon, label, "or press K"), then the note, then the four sliders. The note sits under the toggle, not at the foot, so that it is seen without scrolling at 1180 × 760.
- **Lines.** White over a dark casing, which reads on sky and on dark stone, with no yellow. Vertical is solid and level is dashed: a shape, not a colour. (The alternative, a V or L chip on each line, would cover the edge being traced.)
- **Ends.** Open rings, so the edge shows through. The selected line is thicker and its ends are filled.
- **While drawing.** No frame handles, so a press always draws; the frame is a hairline and the dim outside is lighter (0.4 instead of 0.55), so edges outside the frame can be traced. At rest the frame is today's.
- **Outside the photo** is the paper colour: when there is a correction the viewport draws the empty part of the canvas so, and only the photo's own slanted edge shows. The exported frame never contains it.
- **Camera line and look chip** are drawn as the app stacks them: above the photo, under the crop layer. The whole line shows; the crop's dimming darkens what lies outside the frame, and the frame's border runs across it.
- **Magnifier.** 168 px, up and to the left of the pointer (it must flip near an edge). Inside it the line is a hairline on the traced side only.
- **Refused line.** Drawn red with dotted extensions and a cross where the two would meet, while the sentence shows; then it goes. Red is for what failed (`docs/11`).

## Decided (2027-01-01, with the geometry task, which writes them into `docs/40`)

- When an angle stops at its limit, Straighten is solved again for the lines with that angle held.
- A third line of one kind replaces the older one of that kind.
- Lines cross when their extensions meet inside the photo.
- The frame's handles stay hidden while drawing.
- Aspect is applied after Straighten, and angles that the lines do not set stay at 0.
- The owner approved the look, the words below and the behaviour while drawing (questions 36 to 38, 2027-01-01: "go with recommendations for the perspective panel").

## Wording added (approved by the owner, 2027-01-01)

| Where | Words |
|---|---|
| Card note, Draw lines on, no line | Drag along an edge that should be upright or level. |
| Toggle tooltip | Draw along an edge that should be straight (K) |
| Card Reset, accessible name | Reset perspective |

The crossing and limit sentences are those of `docs/40`.

## Heights (measured)

Title block 142 px, Frame 205 px, Perspective 270 px (302 px with a one-line limit note). At 1440 × 900 the cards fit (744 px). At 1180 × 760 they scroll in 604 px: 617 px at rest (13 px below the fold: only the card's bottom padding), 649 px with the limit note.

## Found while drawing, for PC-03 and the owner

1. **Real lines can ask for absurd angles.** Two vertical lines and the church's string course give a Horizontal of over 200°. The plain Gauss–Newton of the scratch check diverged on such input; the sketch damps it.
2. **Four lines on a real photo** are met to about 0.25° at worst, not exactly.
3. **The limit page** uses a tower seen from its foot: two lines ask for Vertical +50.1°, it stops at +30.0°, and Straighten, solved again, is −0.5°. The walls still lean, evenly, from ±18° before to ±8.5°. The church's two level lines (55.8°) were not used: solved again they still stood about 7.5° off level each. No photo at hand asked for 33 to 40° and also reached ±30° before the canvas limits: a 13 mm one asked 39°, but its canvas passes twice the photo's size long before 30°.
