/**
 * What the Object Removal panel says and keeps on the page (`docs/37` §2, §6.2): the sentences, the method a row resolved to, the head's line and the rows'
 * sub-lines. Pure, so the panel, the head and the tests share the words. The analysis itself is the core's (OR-06); until it says, the page estimates only what
 * the row's name needs (see {@link resolvedMethod}).
 */
import type { Removal, RemovalMethod, RemovalNode, RemovalSelect } from "../api/types";

/** The tool of the Tools card: what a click or a drag on the photo makes (`docs/37` §2.2). The handles on the photo are OR-17's. */
export type RemovalTool = "object" | "brush" | "spot";

/** The tool a new node starts with (`docs/37` §2.7: the Spot tool is ready). */
export const DEFAULT_REMOVAL_TOOL: RemovalTool = "spot";

/** The brush the next strokes of a Brush removal are drawn with: Size as a fraction of the long edge, Hardness 0 to 1 (`docs/37` §2.2). */
export interface RemovalBrush {
  size: number;
  hardness: number;
}

/** The Removal Brush starts at 0.008 of the long edge, not the mask Brush's 0.03, so a single stroke is a Heal under the Auto rule (`docs/37` §2.2). */
export const DEFAULT_REMOVAL_BRUSH: RemovalBrush = { size: 0.008, hardness: 0.5 };

/** Show spots and its Threshold, 0 to 100 (`docs/37` §2.6). The core draws the view (OR-18); here is only the switch and the number. */
export interface RemovalSpots {
  on: boolean;
  threshold: number;
}

/** Show spots starts off at Threshold 50. */
export const DEFAULT_REMOVAL_SPOTS: RemovalSpots = { on: false, threshold: 50 };

/** Why a removal can't be made (`docs/37` §6.2). */
export type RemovalReason = "no_source" | "no_skin_source" | "too_big" | "nothing_found" | "model_missing";

/** The head's count while a pass runs: the analyses it has made and has to make (`removal_state.progress`). */
export interface RemovalProgress {
  done: number;
  total: number;
}

/** What the page is told of one removal's analysis, by the photo's removal worker (`removal_state`, OR-06). */
export interface RemovalPhase {
  phase: "finding" | "ready" | "failed";
  /** Failed only. */
  reason?: RemovalReason;
  /** Failed only: the core's own sentence (`removal_state.message`). It is shown as it comes; the page's word for a `reason` is the fallback. */
  message?: string;
  /** Failed only: "Try again" can change it (the picture or a model failed, not the selection). */
  retry?: boolean;
  /** What Auto chose, once the analysis knows: "heal", "fill" or both (a removal can have several pieces). */
  resolved?: "heal" | "fill" | "both";
  /** The pieces of the hole, when it has more than one. */
  pieces?: number;
  /** The hole is on skin, so the source is skin only; or a face was found too small to use. */
  skin?: "skin" | "small_face" | null;
}

/** The sentences of the states (`docs/37` §6.2), word for word. */
export const REMOVAL_TEXT = {
  noSource: "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.",
  noSkinSource: "Nothing to copy from on this face. Mark a smaller area.",
  tooBig: "This area is too big to remove. Mark a smaller part, or remove it in pieces.",
  nothingFound: "Nothing found there. Click another part of the object, or draw a box.",
  modelMissing: "The removal model is missing. Reinstall the app.",
  emptySelection: "Click the object on this photo.",
  filledFrom: "Filled from the rest of the photo.",
  skinOnly: "Copying from skin only.",
  smallFace: "Face too small to find. Copying from the whole photo.",
  healLine: "Copies a nearby patch and matches its tone.",
  dragSource: "Drag the second outline to choose the source yourself.",
  emptyList: "Nothing is marked yet. Each thing you mark is listed here.",
  toolsTitle: "Tools",
  removalsTitle: "Removals",
  selectedTitle: "Selected removal",
  viewTitle: "View",
  methodLabel: "Method",
  sourceLabel: "Source",
  sourceAuto: "Automatic",
  sourceHand: "By hand",
  tryAgain: "Try again",
  refresh: "Refresh",
  refreshTip: "Try another source",
  resetSource: "Reset source",
  resetSourceTip: "Go back to the automatic source.",
  sizeTip: "The radius of the spot. You can also drag its round handle on the photo.",
  startSizeTip: "The size of the next spot you place with a click.",
  toolOff: "The tool is off. Click a tool to use it again.",
  growTip: "How far the fix reaches past the edge of what you marked.",
  edgeTip: "How softly the fix blends in at its edge.",
  showSpots: "Show spots",
  showSpotsTip: "Stretch the contrast so that dust and marks stand out.",
  threshold: "Threshold",
  thresholdTip: "How faint a mark has to be to show. Higher shows fainter marks.",
  viewNote: "To see the mask, click Show mask in the toolbar or press M.",
  addSpot: "Add a spot in the middle",
  addSpotFull: "A node can have up to 200 removals.",
  addSpotBypassed: "This node is bypassed.",
  addSpotBefore: "Turn Before off to add a spot.",
  eyeOn: "Turn this removal off.",
  eyeOff: "Turn this removal on.",
  delete: "Delete this removal.",
  toolLine: {
    spot: "Click the photo to place a spot. Drag to set its size.",
    brush: "Paint over what to remove. ⌥-drag takes a part away. ⇧-drag starts a new removal.",
    object: "Click the photo to add to the object. ⌥-click to take a part away. ⇧-click starts a new removal.",
    none: "Click an object, paint over it, or place a spot.",
  },
  toolTip: { object: "Click an object to select it.", brush: "Paint over what to remove.", spot: "Click to place a spot. Drag to set its size." },
  methodTip: "Auto heals small marks on smooth areas and on faces, and fills the rest.",
  sourceOf: (variant: number) => `Source ${variant + 1} of 8.`,
  addTip: "The node goes right after Main, whatever is selected.",
} as const;

/** The sentence a failed removal shows: the core's own words when it gave them, else the page's word for the reason. */
export function failedText(phase: RemovalPhase): string | null {
  return phase.message ?? (phase.reason ? reasonText(phase.reason) : null);
}

/** The sentence for a reason. */
export function reasonText(reason: RemovalReason): string {
  switch (reason) {
    case "no_source":
      return REMOVAL_TEXT.noSource;
    case "no_skin_source":
      return REMOVAL_TEXT.noSkinSource;
    case "too_big":
      return REMOVAL_TEXT.tooBig;
    case "nothing_found":
      return REMOVAL_TEXT.nothingFound;
    case "model_missing":
      return REMOVAL_TEXT.modelMissing;
  }
}

/**
 * What an export says when a removal can't be made (`docs/37` §6.2): "Removal 3 can't be made. Nothing to copy from here. Mark a smaller area, or delete the
 * removal, and export again." The core writes it (`ym`'s `error.kind` `removal`); the page shows it as it comes, and this is the same sentence for the tests.
 */
export function exportRefusedText(id: number, reason: RemovalReason): string {
  const first = reasonText(reason).split(". ")[0] ?? "";
  const lead = first.endsWith(".") ? first : `${first}.`;
  const tail = reason === "model_missing" ? "Reinstall the app, and export again." : reason === "nothing_found" ? "Click the object, or delete the removal, and export again." : "Mark a smaller area, or delete the removal, and export again.";
  return `Removal ${id} can't be made. ${lead} ${tail}`;
}

/** A removal's selection has nothing in it yet: an Object with no point and no box, a Brush with no stroke (`docs/37` §2.7). A Spot always has one. */
export function emptySelection(select: RemovalSelect): boolean {
  if (select.kind === "object") return select.points.length === 0 && select.box === null;
  if (select.kind === "brush") return select.strokes.every((s) => s.erase) || select.strokes.length === 0;
  return false;
}

/**
 * The thickness of the hole in fractions of the long edge, as far as the settings say (`docs/37` §2.3): a Spot is twice its radius, a Brush the thickest
 * stroke. Grow adds ±1 % of the long edge at ±100. An Object has none the page can know.
 */
function thickness(select: RemovalSelect): number | null {
  const grow = select.grow * 0.01 * 2;
  if (select.kind === "spot") return Math.max(0, 2 * select.radius + grow);
  if (select.kind === "brush") return select.strokes.length === 0 ? null : Math.max(0, Math.max(...select.strokes.map((s) => s.size)) + grow);
  return null;
}

/** What a row calls its method: "Heal", "Fill" or "Heal and fill". */
export function methodName(resolved: "heal" | "fill" | "both"): string {
  return resolved === "both" ? "Heal and fill" : resolved === "heal" ? "Heal" : "Fill";
}

/**
 * The method a row resolved to. The core's word (`resolved`) wins; a method the person chose is itself; for Auto with no word yet the page uses the rule of
 * `docs/37` §2.3 on what it can read (thin or small, ≤ 0.010, heals; an Object, which it can't measure, is shown as Fill). It is a label, never an input to a render.
 */
export function resolvedMethod(removal: Removal, phase?: RemovalPhase): "heal" | "fill" | "both" {
  if (removal.method === "heal") return "heal";
  if (removal.method === "fill") return "fill";
  if (phase?.resolved) return phase.resolved;
  const t = thickness(removal.select);
  return t !== null && t <= 0.01 ? "heal" : "fill";
}

/** The line under the Method control (`docs/37` §2.3): what Auto chose, or what the chosen method does. Adds the skin note. */
export function methodLines(removal: Removal, phase?: RemovalPhase): string[] {
  const resolved = resolvedMethod(removal, phase);
  const lines: string[] = [];
  if (removal.method === "auto") {
    lines.push(`Auto: ${resolved === "both" ? "healing and filling" : resolved === "heal" ? "healing" : "filling"}${phase?.pieces && phase.pieces > 1 ? ` · ${phase.pieces} pieces` : ""}`);
  } else if (removal.method === "heal") {
    lines.push(REMOVAL_TEXT.healLine);
  } else {
    lines.push(REMOVAL_TEXT.filledFrom);
  }
  if (removal.method === "auto" && resolved === "fill") lines.push(REMOVAL_TEXT.filledFrom);
  if (phase?.skin === "skin") lines.push(REMOVAL_TEXT.skinOnly);
  if (phase?.skin === "small_face") lines.push(REMOVAL_TEXT.smallFace);
  return lines;
}

/** Whether the removal has a source control: Heal, or an Auto that healed (Fill has none). */
export function hasSource(removal: Removal, phase?: RemovalPhase): boolean {
  return resolvedMethod(removal, phase) !== "fill";
}

/** The row's sub-line (`design/object-removal/mockup-notes.md`): the method, then " · Finding…" or " · Can't be made"; the empty-selection sentence when nothing is marked. "Ready" is never written. */
export function rowLine(removal: Removal, phase?: RemovalPhase, answering = false): string {
  if (emptySelection(removal.select)) return answering ? "Finding…" : REMOVAL_TEXT.emptySelection;
  const name = methodName(resolvedMethod(removal, phase));
  if (!removal.enabled) return `${name} · Off`;
  if (answering || phase?.phase === "finding") return `${name} · Finding…`;
  if (phase?.phase === "failed") return `${name} · Can't be made`;
  return name;
}

/** The name a row has: "Removal 3". */
export const rowName = (removal: Removal): string => `Removal ${removal.id}`;

/** The removals that are made: on, and with something marked. */
export const liveRemovals = (item: RemovalNode): Removal[] => item.removals.filter((r) => r.enabled && !emptySelection(r.select));

/** From this many live removals the head's line is under the name in every state, so that the name never moves when "Finding… (n of m)" comes and goes. */
export const HEAD_LINE_UNDER = 10;

/** What the head's line says (`docs/37` §2.1): Bypassed, Not connected, Can't be made, Finding… (n of m), then the count. */
export function removalHeadLine(
  item: RemovalNode,
  dead: boolean,
  phases: Readonly<Record<number, RemovalPhase>> = {},
  progress: RemovalProgress | null = null,
): string {
  if (item.bypass) return "Bypassed";
  if (dead) return "Not connected";
  const live = liveRemovals(item);
  if (live.some((r) => phases[r.id]?.phase === "failed")) return "Can't be made";
  const finding = live.filter((r) => phases[r.id]?.phase === "finding");
  if (finding.length > 0) {
    // The count is how many of the live removals have their answer, at least 1: "Finding… (2 of 5)". The core's pass counts only the analyses it has to make, so the ones
    // that were ready before it began are added: `live - total + done` (the same number the phases give when they are all told).
    const done = progress && progress.total >= finding.length ? Math.min(live.length, live.length - progress.total + progress.done) : live.length - finding.length;
    return `Finding… (${Math.max(1, done)} of ${live.length})`;
  }
  const n = item.removals.length;
  return n === 0 ? "No removals" : `${n} ${n === 1 ? "removal" : "removals"}`;
}

/** The next free removal id of a node: the highest plus one. */
export const nextRemovalId = (removals: readonly Removal[]): number => removals.reduce((m, r) => Math.max(m, r.id), 0) + 1;

/** A new removal as a patch adds it: every field written, defaults of the kind (`docs/37` §6.1); an Object starts at Grow 0.2 and Refine 0.5. */
export function newRemovalRow(select: RemovalSelect, id = 0, method: RemovalMethod = "auto"): Removal {
  return { id, select, method, source: { mode: "auto" }, variant: 0, edge: 30, enabled: true };
}

/** The empty selection of a tool: what a click on the tool's Add makes before anything is marked on the photo. */
export function emptySelectionOf(tool: RemovalTool): RemovalSelect {
  if (tool === "object") return { kind: "object", points: [], box: null, grow: 0.2, refine: 0.5 };
  if (tool === "brush") return { kind: "brush", strokes: [], grow: 0, refine: 0 };
  return { kind: "spot", center: [0.5, 0.5], radius: 0.004, grow: 0 };
}
