import { useEffect, useRef } from "react";
import { PenLineIcon } from "lucide-react";
import { Button, Card, KeyHint, ResetLink, RowNote, Slider } from "../../components";
import { angleLabel, MAX_AMOUNT_PCT, MAX_ANGLE_DEG, MAX_ASPECT } from "./cropMath";
import { PERSPECTIVE_LINES } from "./perspective";
import type { PerspectiveSession } from "./useCropSession";

/** The Draw lines button's tooltip. */
export const DRAW_LINES_TITLE = "Draw along an edge that should be straight (K)";

const amountLabel = (n: number): string => `${Math.round(n)}%`;
const aspectLabel = (n: number): string => (Math.round(n) === 0 ? "0" : `${n > 0 ? "+" : "−"}${Math.abs(Math.round(n))}`);

/** The one sentence the card shows under Draw lines: a refused line (crossing or too short), the limit, or what to draw. */
export function perspectiveNote(session: PerspectiveSession): string | null {
  if (session.refused) return PERSPECTIVE_LINES.crossing;
  if (session.tooShort) return PERSPECTIVE_LINES.short;
  if (session.limited) return PERSPECTIVE_LINES.limit;
  return session.drawing && session.lines.length === 0 ? PERSPECTIVE_LINES.draw : null;
}

/** The Perspective card of the Crop panel (`docs/40` §1): Draw lines and the four sliders. */
export function PerspectiveCard({ session }: { session: PerspectiveSession }) {
  const { value, drawing } = session;
  const note = perspectiveNote(session);
  const toggle = useRef<HTMLButtonElement>(null);
  // When the tool closes and took the focus with it, the focus goes back to the button that opened it.
  const wasDrawing = useRef(drawing);
  useEffect(() => {
    const at = document.activeElement;
    if (wasDrawing.current && !drawing && (!at || at === document.body || at.closest(".ym-crop"))) toggle.current?.focus();
    wasDrawing.current = drawing;
  }, [drawing]);
  return (
    <Card title="Perspective" last action={<ResetLink size="card" aria-label="Reset perspective" onClick={session.reset} />}>
      <div className="ym-pick-row">
        <Button
          ref={toggle}
          variant="header"
          size="sm"
          pressed={drawing}
          icon={<PenLineIcon className="size-3.5" aria-hidden="true" />}
          title={DRAW_LINES_TITLE}
          onClick={() => session.setDrawing(!drawing)}
        >
          Draw lines
        </Button>
        <span className="ym-pick-row__keys" aria-hidden="true">
          or press <KeyHint>K</KeyHint>
        </span>
      </div>
      {/* Not a live region: these sentences are said by the screen's announcer. */}
      {note ? (
        <div className="ym-stack-12">
          <RowNote>{note}</RowNote>
        </div>
      ) : null}
      <Slider
        label="Vertical"
        value={value.vertical_deg}
        min={-MAX_ANGLE_DEG}
        max={MAX_ANGLE_DEG}
        step={0.1}
        defaultValue={0}
        format={angleLabel}
        onChange={(v) => session.setSlider("vertical_deg", v)}
      />
      <Slider
        label="Horizontal"
        value={value.horizontal_deg}
        min={-MAX_ANGLE_DEG}
        max={MAX_ANGLE_DEG}
        step={0.1}
        defaultValue={0}
        format={angleLabel}
        onChange={(v) => session.setSlider("horizontal_deg", v)}
      />
      <Slider label="Amount" value={value.amount} min={0} max={MAX_AMOUNT_PCT} defaultValue={100} format={amountLabel} onChange={(v) => session.setSlider("amount", v)} />
      <Slider label="Aspect" value={value.aspect} min={-MAX_ASPECT} max={MAX_ASPECT} defaultValue={0} format={aspectLabel} onChange={(v) => session.setSlider("aspect", v)} />
    </Card>
  );
}
