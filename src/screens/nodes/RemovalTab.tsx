import { BrushIcon, CircleDotIcon, EyeIcon, EyeOffIcon, RefreshCwIcon, ScanSearchIcon, SparklesIcon, Trash2Icon, TriangleAlertIcon } from "lucide-react";
import { useEffect } from "react";
import type { KeyboardEvent, ReactNode } from "react";
import { Item, ItemContent } from "@/components/glass/item";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import { TooltipTrigger } from "@/components/glass/tooltip";
import type { NodePatch, Removal, RemovalChange, ResolvedSettings } from "../../api/types";
import { Button, Card, formats, ResetLink, RowNote, Segmented, Slider } from "../../components";
import type { SegmentedOption } from "../../components";
import { useAppState } from "../../state/context";
import type { ObjectMode } from "../../state/objectMask";
import {
  DEFAULT_REMOVAL_BRUSH,
  emptySelection,
  hasSource,
  failedText,
  methodLines,
  REMOVAL_TEXT,
  resolvedMethod,
  rowLine,
  rowName,
} from "../../state/removalUi";
import type { RemovalPhase, RemovalTool } from "../../state/removalUi";
import { MAX_REMOVALS, nodeOf, patchOf } from "../../state/settingsGraph";
import type { RemovalItem } from "../../state/settingsGraph";
import type { AppStore } from "../../state/store";
import { sizeField, sizeSlider, unitField, unitSlider } from "../tools/maskScales";
import { DEFAULT_SPOT_RADIUS, spotSizeField, spotSizeSlider } from "../../state/removalGeometry";

const TOOLS: ReadonlyArray<SegmentedOption<RemovalTool>> = [
  { value: "object", label: "Click object" },
  { value: "brush", label: "Brush" },
  { value: "spot", label: "Spot" },
];

const OBJECT_MODES: ReadonlyArray<SegmentedOption<ObjectMode>> = [
  { value: "add", label: "Add point" },
  { value: "remove", label: "Remove point" },
  { value: "box", label: "Box" },
];

const METHODS: ReadonlyArray<SegmentedOption<Removal["method"]>> = [
  { value: "auto", label: "Auto" },
  { value: "heal", label: "Heal" },
  { value: "fill", label: "Fill" },
];

/** The kind's glyph on a row: a spot, a brush or the Object tool's sparkle. */
function KindGlyph({ kind }: { kind: Removal["select"]["kind"] }): ReactNode {
  return kind === "spot" ? <CircleDotIcon aria-hidden="true" /> : kind === "brush" ? <BrushIcon aria-hidden="true" /> : <SparklesIcon aria-hidden="true" />;
}

/**
 * Takes a removal out and leaves the focus in the Removals card: on the row that is selected next, on the card when the list is empty. The focused row (or handle
 * on the photo) goes with its removal, and with the focus lost to the page the next Delete would delete the whole node.
 */
export async function deleteAndKeepFocus(store: AppStore, photoId: ResolvedSettings["photo_id"], node: number, id: number): Promise<void> {
  await store.deleteRemoval(photoId, node, id);
  requestAnimationFrame(() => {
    const card = document.querySelector<HTMLElement>("[data-removal-card]");
    const row = card?.querySelector<HTMLElement>('li[data-id] > button.ym-mask-row__select[aria-pressed="true"]');
    (row ?? card)?.focus();
  });
}

/** A key and its gesture ("⌥-drag", "⇧-click") is one word: a line never breaks at its hyphen. */
const GESTURE = /([⌥⇧⌘⌃]+-(?:drag|click))/;
const keepGestures = (text: string): ReactNode =>
  GESTURE.test(text)
    ? text.split(GESTURE).map((part, i) =>
        i % 2 === 1 ? (
          <span key={i} className="whitespace-nowrap">
            {part}
          </span>
        ) : (
          part
        ),
      )
    : text;

/**
 * A control with its one-line tooltip. `hoverOnly` opens it on the pointer alone: an open tooltip takes the first Esc, and on the Threshold that Esc ends Show spots
 * (as on a `Button`, whose tooltip does not open on focus either).
 */
function Tip({ text, hoverOnly = false, children }: { text: string; hoverOnly?: boolean; children: ReactNode }) {
  return (
    <OptionalTooltip text={text} side="top">
      <TooltipTrigger asChild onFocus={hoverOnly ? (event) => event.preventDefault() : undefined}>
        <div className="ym-removal__tip">{children}</div>
      </TooltipTrigger>
    </OptionalTooltip>
  );
}

export interface RemovalTabProps {
  store: AppStore;
  rs: ResolvedSettings;
  node: number;
  item: RemovalItem;
}

/**
 * An Object Removal node's Removal tab (`docs/37` §2.1; `design/object-removal/`): **Tools** (Click object, Brush, Spot, one active; the Object's Add point, Remove point
 * and Box, the Brush's Size and Hardness), **Removals** (a row per removal: the kind's glyph, "Removal 3", the method it resolved to and its state, an eye and a delete),
 * **Selected removal** (Method with the line under it, the Source of a Heal with Refresh and Reset source, Grow, Edge) and **View** (Show spots and its Threshold).
 * Every control writes the node as one list patch (`removals`: `change`, `remove`, `add`; `docs/37` §6.3); a slider drag is a patch per frame that folds into one undo
 * step. The tool, the selection, the brush and Show spots are window state. The handles on the photo are OR-17's and the Show spots view OR-18's.
 */
export function RemovalTab({ store, rs, node, item }: RemovalTabProps) {
  const tool = useAppState((s) => s.removalTool);
  const mode = useAppState((s) => s.objectMode);
  const brush = useAppState((s) => s.removalBrush);
  const spotRadius = useAppState((s) => s.removalSpotRadius);
  const toolOn = useAppState((s) => s.removalToolOn);
  const spots = useAppState((s) => s.removalSpots);
  const stored = useAppState((s) => s.removalSelected[node]);
  const phases = useAppState((s) => s.removalPhases[rs.photo_id]?.[node]) as Readonly<Record<number, RemovalPhase>> | undefined;
  const before = useAppState((s) => s.before);
  const list = item.removals;
  // Why a click on the photo would place no spot, so the button says it (`docs/37` §2.2).
  const noSpot = before ? REMOVAL_TEXT.addSpotBefore : item.bypass ? REMOVAL_TEXT.addSpotBypassed : list.length >= MAX_REMOVALS ? REMOVAL_TEXT.addSpotFull : null;
  const selected = list.find((r) => r.id === stored) ?? list[list.length - 1] ?? null;
  const send = (partial: NodePatch, final = true): void => void store.update(patchOf(node, partial), final, rs.photo_id);
  const change = (id: number, edit: Omit<RemovalChange, "id">, final = true): void => send({ removals: { change: [{ id, ...edit }] } }, final);
  const phaseOf = (r: Removal): RemovalPhase | undefined => phases?.[r.id];
  const onListKey = (event: KeyboardEvent<HTMLUListElement>): void => {
    if (event.key !== "Delete" && event.key !== "Backspace") return;
    // As in the Masks card: a key with a modifier is not this one, and a key held down takes out one removal, not the list.
    if (event.shiftKey || event.altKey || event.metaKey || event.ctrlKey || !selected) return;
    event.preventDefault();
    if (!event.repeat) void deleteAndKeepFocus(store, rs.photo_id, node, selected.id);
  };
  // Show spots belongs to the tab: it ends when the tab goes (another tab, another node, the photo).
  useEffect(
    () => () => {
      if (store.getState().removalSpots.on) store.setRemovalSpots({ on: false });
    },
    [store],
  );
  // The tool is ready when the node is chosen (`docs/37` §2.7: a new node has the Spot tool active); Esc turns it off, a click on a tool of the card starts it again.
  useEffect(() => {
    store.setRemovalToolOn(true);
  }, [store, node]);
  // The core makes the analyses by itself after every change; opening the tab asks for them now, and for where they stand (`prepare_removals`, `removal_state`).
  useEffect(() => {
    store.prepareRemovals(rs.photo_id);
  }, [store, rs.photo_id, node]);
  const toolLine = list.length === 0 ? REMOVAL_TEXT.toolLine.none : REMOVAL_TEXT.toolLine[tool];

  return (
    <>
      <Card title={REMOVAL_TEXT.toolsTitle}>
        {/* A click on a tool, the one that is chosen too, starts the tool on the photo again after Esc. */}
        <div className="ym-removal__tools" onClickCapture={() => store.setRemovalToolOn(true)}>
          <Tip text={REMOVAL_TEXT.toolTip[tool]}>
            <Segmented options={TOOLS} value={tool} onChange={(next) => store.setRemovalTool(next)} label="Removal tool" />
          </Tip>
          {tool === "object" ? <Segmented options={OBJECT_MODES} value={mode} onChange={(next) => store.setObjectMode(next)} label="Object tool" /> : null}
          {tool === "spot" ? (
            <div className="ym-removal__add">
              <Button variant="header" size="sm" block data-add-spot="" disabled={noSpot !== null} title={noSpot ?? undefined} onClick={() => void store.addSpotInMiddle(rs.photo_id, node)}>
                {REMOVAL_TEXT.addSpot}
              </Button>
            </div>
          ) : null}
        </div>
        <RowNote>{keepGestures(toolOn ? toolLine : REMOVAL_TEXT.toolOff)}</RowNote>
        {tool === "spot" ? (
          <Tip text={REMOVAL_TEXT.startSizeTip}>
            <Slider
              label="Size"
              value={spotSizeSlider(spotRadius)}
              min={0}
              max={100}
              step={0.1}
              defaultValue={spotSizeSlider(DEFAULT_SPOT_RADIUS)}
              format={formats.integer}
              onChange={(v) => store.setRemovalSpotRadius(spotSizeField(v))}
              onReset={() => store.setRemovalSpotRadius(DEFAULT_SPOT_RADIUS)}
            />
          </Tip>
        ) : null}
        {tool === "brush" ? (
          <>
            <Slider
              label="Size"
              value={sizeSlider(brush.size)}
              min={1}
              max={100}
              defaultValue={sizeSlider(DEFAULT_REMOVAL_BRUSH.size)}
              format={formats.integer}
              onChange={(v) => store.setRemovalBrush({ size: sizeField(v) })}
              onReset={() => store.setRemovalBrush({ size: DEFAULT_REMOVAL_BRUSH.size })}
            />
            <Slider
              label="Hardness"
              value={unitSlider(brush.hardness)}
              min={0}
              max={100}
              defaultValue={unitSlider(DEFAULT_REMOVAL_BRUSH.hardness)}
              format={formats.integer}
              onChange={(v) => store.setRemovalBrush({ hardness: unitField(v) })}
              onReset={() => store.setRemovalBrush({ hardness: DEFAULT_REMOVAL_BRUSH.hardness })}
            />
          </>
        ) : null}
      </Card>
      {/* Delete and Backspace in this card are the list's, never the graph's (`data-removal-card`); it holds the focus when the last removal goes. */}
      <div className="ym-removal__card" data-removal-card="" tabIndex={-1}>
        <Card title={REMOVAL_TEXT.removalsTitle} action={<span className="ym-removal__count">{list.length}</span>}>
          {list.length === 0 ? (
            <RowNote>{REMOVAL_TEXT.emptyList}</RowNote>
          ) : (
            <ul className="ym-mask-rows ym-removal-rows" aria-label="Removals of this node" data-removal-rows="" onKeyDown={onListKey}>
              {list.map((r) => {
                const phase = phaseOf(r);
                const name = rowName(r);
                const sub = rowLine(r, phase);
                return (
                  <Item key={r.id} asChild size="sm" className="ym-mask-row" data-selected={selected?.id === r.id || undefined} data-off={!r.enabled || undefined}>
                    <li data-id={r.id} data-failed={phase?.phase === "failed" || undefined} onClick={() => store.selectRemoval(node, r.id)}>
                      <button type="button" className="ym-mask-row__select" aria-label={`${name}, ${sub}`} aria-pressed={selected?.id === r.id}>
                        <span className="ym-mask-row__icon">
                          <KindGlyph kind={r.select.kind} />
                        </span>
                        <span className="ym-mask-row__text" aria-hidden="true">
                          <span className="ym-mask-row__name">{name}</span>
                          <span className="ym-mask-row__sub" data-failed={(!r.enabled ? false : phase?.phase === "failed") || undefined}>
                            {sub}
                          </span>
                        </span>
                      </button>
                      <Button
                        variant="quiet"
                        size="sm"
                        className="ym-mask-row__tool"
                        pressed={r.enabled}
                        data-tool="eye"
                        aria-label={r.enabled ? REMOVAL_TEXT.eyeOn : REMOVAL_TEXT.eyeOff}
                        title={r.enabled ? REMOVAL_TEXT.eyeOn : REMOVAL_TEXT.eyeOff}
                        onClick={(event) => {
                          event.stopPropagation();
                          change(r.id, { enabled: !r.enabled });
                        }}
                      >
                        {r.enabled ? <EyeIcon aria-hidden="true" /> : <EyeOffIcon aria-hidden="true" />}
                      </Button>
                      <Button
                        variant="quiet"
                        size="sm"
                        className="ym-mask-row__tool"
                        data-tool="delete"
                        aria-label={`${REMOVAL_TEXT.delete} (${name})`}
                        title={REMOVAL_TEXT.delete}
                        onClick={(event) => {
                          event.stopPropagation();
                          void deleteAndKeepFocus(store, rs.photo_id, node, r.id);
                        }}
                      >
                        <Trash2Icon aria-hidden="true" />
                      </Button>
                    </li>
                  </Item>
                );
              })}
            </ul>
          )}
        </Card>
      </div>
      {selected ? <SelectedRemoval store={store} photoId={rs.photo_id} node={node} removal={selected} phase={phaseOf(selected)} change={change} /> : null}
      <Card title={REMOVAL_TEXT.viewTitle} last>
        <div className="ym-removal__views">
          <Button
            variant="header"
            size="sm"
            pressed={spots.on}
            icon={<ScanSearchIcon aria-hidden="true" />}
            title={REMOVAL_TEXT.showSpotsTip}
            onClick={() => store.setRemovalSpots({ on: !spots.on })}
          >
            {REMOVAL_TEXT.showSpots}
          </Button>
        </div>
        <Tip text={REMOVAL_TEXT.thresholdTip} hoverOnly>
          <Slider
            label={REMOVAL_TEXT.threshold}
            value={spots.threshold}
            min={0}
            max={100}
            defaultValue={50}
            format={formats.integer}
            onChange={(v) => store.setRemovalSpots({ threshold: Math.round(v) })}
            onReset={() => store.setRemovalSpots({ threshold: 50 })}
          />
        </Tip>
        <RowNote>{REMOVAL_TEXT.viewNote}</RowNote>
      </Card>
    </>
  );
}

interface SelectedProps {
  store: AppStore;
  photoId: ResolvedSettings["photo_id"];
  node: number;
  removal: Removal;
  phase: RemovalPhase | undefined;
  change: (id: number, edit: Omit<RemovalChange, "id">, final?: boolean) => void;
}

/** The Selected removal card: Method and its line, the failure sentence, the Source of a Heal, Grow and Edge. */
function SelectedRemoval({ store, photoId, node, removal, phase, change }: SelectedProps) {
  const lines = methodLines(removal, phase);
  const failed = removal.enabled && phase?.phase === "failed" ? failedText(phase) : null;
  const empty = emptySelection(removal.select);
  const manual = removal.source.mode === "offset";
  const source = hasSource(removal, phase) && !empty;
  const moved = manual || removal.variant > 0;
  return (
    <Card title={REMOVAL_TEXT.selectedTitle}>
      <Tip text={REMOVAL_TEXT.methodTip}>
        <Segmented options={METHODS} value={removal.method} onChange={(method) => change(removal.id, { method })} label={REMOVAL_TEXT.methodLabel} />
      </Tip>
      <div className="ym-removal__lines" data-resolved={resolvedMethod(removal, phase)}>
        {lines.map((line) => (
          <p key={line} className="ym-row-note ym-removal__line">
            {line}
          </p>
        ))}
      </div>
      {failed ? (
        <Item variant="muted" size="sm" className="ym-removal__alert" role="alert" data-failed="">
          <TriangleAlertIcon aria-hidden="true" />
          <ItemContent>{failed}</ItemContent>
        </Item>
      ) : null}
      {failed && phase?.retry ? (
        <div className="ym-mask-pick">
          <Button variant="header" size="sm" onClick={() => void store.retryRemovals(photoId, node)}>
            {REMOVAL_TEXT.tryAgain}
          </Button>
        </div>
      ) : null}
      {source ? (
        <div className="ym-removal__source">
          <div className="ym-removal__source-row">
            <strong className="ym-removal__source-name">{REMOVAL_TEXT.sourceLabel}</strong>
            <span className="ym-removal__source-value">{manual ? REMOVAL_TEXT.sourceHand : REMOVAL_TEXT.sourceAuto}</span>
            <Button
              variant="header"
              size="sm"
              icon={<RefreshCwIcon aria-hidden="true" />}
              title={REMOVAL_TEXT.refreshTip}
              onClick={() => void store.refreshRemovalSource(photoId, node, removal.id)}
            >
              {REMOVAL_TEXT.refresh}
            </Button>
            <ResetLink
              label={REMOVAL_TEXT.resetSource}
              title={REMOVAL_TEXT.resetSourceTip}
              disabled={!moved}
              onClick={() => void store.resetRemovalSource(photoId, node, removal.id)}
            />
          </div>
          <p className="ym-row-note ym-removal__line">
            {removal.variant > 0 && !manual ? `${REMOVAL_TEXT.sourceOf(removal.variant % 8)} ` : ""}
            {REMOVAL_TEXT.dragSource}
          </p>
        </div>
      ) : null}
      {removal.select.kind === "spot" ? <SpotSize removal={removal} select={removal.select} change={change} /> : null}
      <Tip text={REMOVAL_TEXT.growTip}>
        <Slider
          label="Grow"
          value={Math.round(removal.select.grow * 100)}
          min={-100}
          max={100}
          defaultValue={removal.select.kind === "object" ? 20 : 0}
          format={formats.signed}
          onChange={(v, final) => change(removal.id, { select: { ...removal.select, grow: Math.round(v) / 100 } as Removal["select"] }, final)}
        />
      </Tip>
      <Tip text={REMOVAL_TEXT.edgeTip}>
        <Slider label="Edge" value={removal.edge} min={0} max={100} defaultValue={30} format={formats.integer} onChange={(v, final) => change(removal.id, { edge: Math.round(v) }, final)} />
      </Tip>
    </Card>
  );
}

/**
 * A placed spot's Size (`docs/37` §2.2): its `radius`, on the logarithmic 0 to 100 scale of {@link spotSizeSlider}, one undo step per drag like Grow and Edge. The
 * drag of the ring on the photo and the radius handle set the same field.
 */
function SpotSize({ removal, select, change }: { removal: Removal; select: Extract<Removal["select"], { kind: "spot" }>; change: SelectedProps["change"] }) {
  return (
    <Tip text={REMOVAL_TEXT.sizeTip}>
      <Slider
        label="Size"
        value={spotSizeSlider(select.radius)}
        min={0}
        max={100}
        step={0.1}
        defaultValue={spotSizeSlider(DEFAULT_SPOT_RADIUS)}
        format={formats.integer}
        onChange={(v, final) => change(removal.id, { select: { ...select, radius: spotSizeField(v) } }, final)}
      />
    </Tip>
  );
}

/** The node's item from the resolved settings, or null when it is not an Object Removal node. */
export function removalItemOf(rs: ResolvedSettings, node: number): RemovalItem | null {
  const item = nodeOf(rs.settings, node);
  return item?.kind === "removal" ? item : null;
}
