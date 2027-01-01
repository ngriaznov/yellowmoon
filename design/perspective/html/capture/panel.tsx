// Design tooling only (PC-02): renders the Crop panel with the app's own components in every state of the Perspective card,
// so that capture.mjs can take its DOM. Not product code; nothing imports it.
import { createRoot } from "react-dom/client";
import { PenLineIcon } from "lucide-react";
import { AutoToggle, Button, Card, Field, KeyHint, ResetLink, RowNote, Segmented, Slider, TitleBlock } from "../../../../src/components";
import { angleLabel } from "../../../../src/screens/crop/cropMath";
import "../../../../src/styles/glass.css";
import "../../../../src/styles/legacy.css";
import "../../../../src/styles/glass-c2.css";
import "../../../../src/styles/glass-c2-pages.css";

type State = { on: boolean; v: number; h: number; s: number; amount?: number; aspect?: number; note?: string };

export const NOTES = {
  draw: "Drag along an edge that should be upright or level.",
  cross: "These two lines cross. Draw them along edges that run the same way.",
  limit: "This is as far as the photo can be corrected.",
};

const STATES: Record<string, State> = {
  rest: { on: false, v: 0, h: 0, s: 0 },
  lines: { on: true, v: 0, h: 0, s: 0, note: NOTES.draw },
  placed: { on: true, v: 14.5, h: 0, s: -0.3 },
  four: { on: true, v: 0.2, h: 14.5, s: -1.4 },
  cross: { on: true, v: 14.5, h: 0, s: -0.3, note: NOTES.cross },
  limit: { on: true, v: 0, h: 30, s: -13.4, note: NOTES.limit },
};

const signed = (n: number): string => (n === 0 ? "0" : `${n > 0 ? "+" : "−"}${Math.abs(n)}`);
const nothing = (): void => undefined;

function Panel({ state }: { state: State }) {
  return (
    <aside aria-label="Crop" className="ym-tools" data-panel="crop">
      <div className="ym-tools__scroll">
        <TitleBlock tone="ink" title="Crop" blurb="Drag the frame over the photo, or use the arrow keys. Straighten to level the horizon." />
        <Card title="Frame" tag={<AutoToggle aria-label="Auto crop" isAuto={false} onAuto={nothing} onOff={nothing} />} action={<ResetLink size="card" onClick={nothing} />}>
          <div className="ym-stack-12">
            <Segmented
              label="Aspect"
              size="sm"
              value="original"
              onChange={nothing}
              options={[
                { value: "original", label: "Original" },
                { value: "square", label: "1:1" },
                { value: "four_by_five", label: "4:5" },
                { value: "sixteen_by_nine", label: "16:9" },
                { value: "free", label: "Free" },
              ]}
            />
          </div>
          <Slider label="Straighten" value={state.s} min={-45} max={45} step={0.1} defaultValue={0} format={angleLabel} onChange={nothing} />
          <Field label="Orientation">
            <Button variant="secondary" size="md">
              Rotate 90°
            </Button>
          </Field>
        </Card>
        <Card title="Perspective" last action={<ResetLink size="card" aria-label="Reset perspective" onClick={nothing} />}>
          <div className="ym-pick-row">
            <Button variant="header" size="sm" pressed={state.on} icon={<PenLineIcon className="size-3.5" aria-hidden="true" />} title="Draw along an edge that should be straight (K)">
              Draw lines
            </Button>
            <span className="ym-pick-row__keys" aria-hidden="true">
              or press <KeyHint>K</KeyHint>
            </span>
          </div>
          <div role="status" className={state.note ? "ym-stack-12" : undefined}>{state.note ? <RowNote>{state.note}</RowNote> : null}</div>
          <Slider label="Vertical" value={state.v} min={-30} max={30} step={0.1} defaultValue={0} format={angleLabel} onChange={nothing} />
          <Slider label="Horizontal" value={state.h} min={-30} max={30} step={0.1} defaultValue={0} format={angleLabel} onChange={nothing} />
          <Slider label="Amount" value={state.amount ?? 100} min={0} max={120} defaultValue={100} format={(n) => `${n}%`} onChange={nothing} />
          <Slider label="Aspect" value={state.aspect ?? 0} min={-50} max={50} defaultValue={0} format={signed} onChange={nothing} />
        </Card>
      </div>
      <div className="ym-tools__footer">
        <Button size="lg" block>
          Done <KeyHint>↩</KeyHint>
        </Button>
        <Button variant="secondary" size="lg" block>
          Cancel <KeyHint>Esc</KeyHint>
        </Button>
      </div>
    </aside>
  );
}

const name = new URLSearchParams(location.search).get("state") ?? "rest";
createRoot(document.getElementById("root") as HTMLElement).render(
  <div className="ym-screen" data-screen="photos" data-panel="tools">
    <Panel state={STATES[name] as State} />
  </div>,
);
