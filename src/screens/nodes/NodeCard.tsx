import type { NodeProps } from "@xyflow/react";
import { FoldHorizontalIcon, ScanFaceIcon, SunIcon } from "lucide-react";
import { useEffect, useRef } from "react";
import type { KeyboardEvent } from "react";
import type { NodeId } from "../../api/types";
import { Input } from "@/components/glass/input";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/glass/tooltip";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import { cardName, chipText } from "../../state/graphOps";
import { cardBadge } from "../../state/gradeState";
import { countText } from "../../state/scope";
import { isCardItem, nodeOf } from "../../state/settingsGraph";
import type { CardItem } from "../../state/settingsGraph";
import { BlurGlyph } from "./BlurGlyph";
import { RemovalGlyph } from "./RemovalGlyph";
import { Port } from "./Port";
import { useGraphUi } from "./graphUi";

/** The name above a card is cut at about ten letters (`docs/23` §7.2); the whole name is its tooltip. */
export const NAME_CUT = 10;

/** A name as it is drawn above a card: cut at ten letters, with an ellipsis. */
export function shortName(name: string): string {
  const letters = Array.from(name);
  return letters.length <= NAME_CUT ? name : `${letters.slice(0, NAME_CUT - 1).join("").trimEnd()}…`;
}

/** What a card's footer tells about its masks: the AI kinds (Object, Subject, People, Background) and the others. */
const AI_KINDS: ReadonlySet<string> = new Set(["object", "subject", "people", "background"]);

export function maskGlyphsOf(node: Pick<CardItem, "masks">): { ai: boolean; plain: boolean } {
  let ai = false;
  let plain = false;
  for (const row of node.masks.items) {
    if (!row.enabled) continue;
    if (AI_KINDS.has(row.kind)) ai = true;
    else plain = true;
  }
  return { ai, plain };
}

/** The sparkle of "AI mask", from the mockup. */
function SparkleGlyph() {
  return (
    <svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z" />
      <path d="M20 3v4" />
      <path d="M22 5h-4" />
    </svg>
  );
}

/** The half-filled disc of "Mask". */
function HalfDiscGlyph() {
  return (
    <svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="9" />
      <path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor" />
    </svg>
  );
}

/** Three offset cards: the glyph of a container, which holds nodes (`docs/35` §2.4; it does not read as the Layer node's diamonds). */
export function StackGlyph() {
  return (
    <svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="9" width="12" height="12" rx="2" />
      <path d="M9 5h10a2 2 0 0 1 2 2v10" />
      <path d="M13 1h6" />
    </svg>
  );
}

/** The circle with a slash of a bypassed node. */
function SlashGlyph() {
  return (
    <svg aria-hidden="true" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <circle cx="12" cy="12" r="8" />
      <path d="m6 18 12-12" />
    </svg>
  );
}

/** A glyph of the footer with the tooltip that names it. */
function Tip({ text, glyph, className, children }: { text: string; glyph: "ai" | "mask" | "bypass" | "face" | "uniform" | "blur" | "relight" | "removal" | "reference" | "stack"; className?: string; children: React.ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className={className} data-glyph={glyph}>
          {children}
        </span>
      </TooltipTrigger>
      <TooltipContent>{text}</TooltipContent>
    </Tooltip>
  );
}

/** The name above a card: the name cut at ten letters, double-click to rename; while it is renamed a text box. */
export function CardName({ id, name }: { id: NodeId; name: string }) {
  const ui = useGraphUi();
  const editing = ui.renaming === id;
  const finished = useRef(false);
  const field = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (!editing) return;
    finished.current = false;
    field.current?.focus();
    field.current?.select();
  }, [editing]);
  if (editing) {
    // Return and Esc give the focus back to the card; leaving the box (a click elsewhere) leaves it where the person put it.
    const finish = (value: string | null, restoreFocus: boolean): void => {
      if (finished.current) return;
      finished.current = true;
      ui.onRename(id, value, restoreFocus);
    };
    const onKeyDown = (event: KeyboardEvent<HTMLInputElement>): void => {
      // The name is the text box's own until it is done: no shortcut of the screen sees these keys.
      event.stopPropagation();
      if (event.key === "Enter") {
        event.preventDefault();
        finish(event.currentTarget.value, true);
      } else if (event.key === "Escape") {
        event.preventDefault();
        finish(null, true);
      }
    };
    return (
      <Input
        ref={field}
        size="sm"
        className="ym-gnode__rename nodrag nopan"
        aria-label="Node name"
        maxLength={32}
        defaultValue={name}
        spellCheck={false}
        onKeyDown={onKeyDown}
        onBlur={(event) => finish(event.currentTarget.value, false)}
        onPointerDown={(event) => event.stopPropagation()}
      />
    );
  }
  const cut = shortName(name) !== name;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="ym-gnode__name" data-node-name onDoubleClick={() => ui.onStartRename(id)}>
          {shortName(name)}
        </span>
      </TooltipTrigger>
      <TooltipContent>{cut ? name : "Double-click to rename"}</TooltipContent>
    </Tooltip>
  );
}

/**
 * A corrector's card (`docs/23` §7.2): 150 × 112 px with the name above it, a thumbnail band of 81 px, and a footer of 30 px with the
 * number chip at the left and the mask glyphs at the right; the ports on its sides. Selected: a 2 px yellow ring. Bypassed: the picture
 * at half strength and a slash glyph. Dead (not on a path to the Output): the whole card at 45 % with the tooltip "Not connected to the
 * output.". It is one button (`aria-pressed` for the selection) and the graph's one Tab stop is the selected card.
 */
export function NodeCard({ data }: NodeProps) {
  const ui = useGraphUi();
  const id = (data as { id: NodeId }).id;
  const item = nodeOf(ui.settings, id);
  const container = item?.kind === "agent_grade" ? item : undefined;
  // An Object Removal node has a card, a number and a thumbnail and no masks (`docs/37` §5).
  const removal = item?.kind === "removal" ? item : undefined;
  if (!isCardItem(item) && !container && !removal) return null;
  const node = (container ?? item) as NonNullable<typeof item> & { name: string; bypass: boolean; note?: string };
  const state = ui.states.get(node.id as number);
  const dead = state?.live === false;
  const selected = ui.selected === id;
  const glyphs = isCardItem(item) ? maskGlyphsOf(item) : { ai: false, plain: false };
  const thumbnail = ui.thumbnailOf(id);
  const badge = container ? cardBadge(container, ui.runOf(id)) : null;
  // The note is the card's tooltip inside a Reference Grade (and outside it, where a node has one); a card that is not connected says so too.
  const tip = [node.note ?? "", dead ? "Not connected to the output." : ""].filter((t) => t !== "").join("\n\n") || null;
  const chip = ui.scope ? `${ui.scope.number}·${state?.number ?? 0}` : chipText(state?.number ?? 0);
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    const direction = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down" }[event.key] as "left" | "right" | "up" | "down" | undefined;
    if (direction) {
      event.preventDefault();
      ui.onNavigate(id, direction);
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      // Enter on a selected container goes inside (`docs/35` §4.6).
      if (container && event.key === "Enter" && selected) ui.onOpen(id);
      else ui.onSelect(id);
    }
  };
  return (
    <div className="ym-gnode" data-container={container ? "" : undefined} data-selected={selected || undefined} data-quiet={(selected && ui.linkSelected) || undefined} data-bypass={node.bypass || undefined} data-dead={dead || undefined}>
      <CardName id={id} name={node.name} />
      <OptionalTooltip text={tip ? <span className="ym-gnode__tip">{tip}</span> : null}>
        <TooltipTrigger asChild>
          <div
            className="ym-gnode__box"
            role="button"
            tabIndex={selected ? 0 : -1}
            aria-pressed={selected}
            aria-label={badge ? `${cardName(ui.settings, id, ui.states)}, ${badge.label.toLowerCase()}` : cardName(ui.settings, id, ui.states)}
            data-node-card={String(id)}
            onClick={() => ui.onSelect(id)}
            onDoubleClick={container ? () => ui.onOpen(id) : undefined}
            // Inside a Reference Grade the note's tooltip opens on hover only: the panel head shows the same note, and an open tooltip
            // would take the first Esc that is meant to leave (`docs/35` §4.4).
            onFocus={ui.scope ? (event) => event.preventDefault() : undefined}
            onKeyDown={onKeyDown}
          >
            <div className="ym-gnode__thumb">
              {thumbnail ? <img src={thumbnail} alt="" draggable={false} /> : null}
              {node.bypass ? <span className="ym-gnode__slash" /> : null}
              {badge ? (
                <span className="ym-gnode__badge" data-badge={badge.kind} aria-hidden="true">
                  <i />
                  {badge.label}
                </span>
              ) : null}
            </div>
            <div className="ym-gnode__foot">
              <span className="ym-gnode__num">{chip}</span>
              {container ? <span className="ym-gnode__count">{countText(container)}</span> : null}
              <span className="ym-gnode__tools">
                {container ? (
                  <Tip text="Holds nodes" glyph="stack" className="ym-gnode__face">
                    <StackGlyph />
                  </Tip>
                ) : null}
                {node.kind === "face_refinement" ? (
                  <Tip text="Face Refinement" glyph="face" className="ym-gnode__face">
                    <ScanFaceIcon aria-hidden="true" width={13} height={13} />
                  </Tip>
                ) : null}
                {node.kind === "color_uniform" ? (
                  <Tip text="Colour Uniform" glyph="uniform" className="ym-gnode__face">
                    <FoldHorizontalIcon aria-hidden="true" width={13} height={13} />
                  </Tip>
                ) : null}
                {node.kind === "blur" ? (
                  <Tip text="Blur" glyph="blur" className="ym-gnode__face">
                    <BlurGlyph />
                  </Tip>
                ) : null}
                {node.kind === "relight" ? (
                  <Tip text="Relight" glyph="relight" className="ym-gnode__face">
                    <SunIcon aria-hidden="true" width={13} height={13} />
                  </Tip>
                ) : null}
                {node.kind === "removal" ? (
                  <Tip text="Object Removal" glyph="removal" className="ym-gnode__face">
                    <RemovalGlyph />
                  </Tip>
                ) : null}
                {glyphs.ai ? (
                  <Tip text="AI mask" glyph="ai" className="ym-gnode__mask">
                    <SparkleGlyph />
                  </Tip>
                ) : null}
                {glyphs.plain ? (
                  <Tip text="Mask" glyph="mask" className="ym-gnode__mask">
                    <HalfDiscGlyph />
                  </Tip>
                ) : null}
                {node.bypass ? (
                  <Tip text="Bypassed" glyph="bypass">
                    <SlashGlyph />
                  </Tip>
                ) : null}
              </span>
            </div>
          </div>
        </TooltipTrigger>
      </OptionalTooltip>
      <span className="ym-gnode__ring" aria-hidden="true" />
      <Port node={id} port="picture" side="in" on="card" />
      <Port node={id} port="picture" side="out" on="card" />
      <Port node={id} port="key" side="in" on="card" />
      <Port node={id} port="key" side="out" on="card" />
    </div>
  );
}
