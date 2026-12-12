/**
 * The settings of a photo are a graph of nodes (`docs/23-nodes.md` §3), and the simple view is three nodes of it: the Input, Main
 * (node 1, the corrector) and the Output. This is the one place that knows that: the selectors a tab reads them with (`inputOf`,
 * `mainOf`, `outputOf`), the builders it writes with (`patchOf` and one per node), and the pure functions the store and the mock share
 * to fold patches, apply them to a document and tell what changed between two documents (undo).
 *
 * Nothing here talks to the core or draws anything, so it is tested without a screen (`settingsGraph.test.ts`). The core owns the
 * rules (validation, clamping, Auto in a corrector other than Main: `crates/ym-core/src/settings.rs`); `applyPatch` is the page's
 * mirror of the way a node patch is applied and checks nothing.
 */
import type {
  BrushStroke,
  InnerGraph,
  NodesSettings,
  Curves,
  DevelopSettings,
  FaceSettings,
  GradePatch,
  LookId,
  MaskItem,
  MaskPatch,
  MasksPatch,
  NodeGrade,
  NodeId,
  NodeItem,
  NodeLink,
  NodePatch,
  NodePos,
  ResolvedCorrector,
  ResolvedValues,
  SettingsPatch,
  UngroupPlan,
} from "../api/types";

/** The Input's id. */
export const INPUT_ID = "input" as const;
/** The Output's id. */
export const OUTPUT_ID = "output" as const;
/** Main's id: the corrector every photo has, and the one the simple view edits. */
export const MAIN_ID = 1 as const;
/** The look a photo has before anyone chooses one (the user's default look, Neutral out of the box). */
export const NEUTRAL_LOOK: LookId = "builtin:neutral";

/** The Input as an item of the graph. */
export type InputItem = Extract<NodeItem, { kind: "input" }>;
/** The Output as an item of the graph. */
export type OutputItem = Extract<NodeItem, { kind: "output" }>;
/** A corrector (Main or another) as an item of the graph. */
export type CorrectorItem = Extract<NodeItem, { kind: "corrector" }>;
/** A Film node as an item of the graph (`docs/24`). */
export type FilmItem = Extract<NodeItem, { kind: "film" }>;
/** A Face Refinement node as an item of the graph (`docs/27`). The node view lists it from S-11c. */
export type FaceRefinementItem = Extract<NodeItem, { kind: "face_refinement" }>;
/** A Colour Uniform node as an item of the graph (`docs/32`). */
export type ColorUniformItem = Extract<NodeItem, { kind: "color_uniform" }>;
/** A Blur node as an item of the graph (`docs/33`). */
export type BlurItem = Extract<NodeItem, { kind: "blur" }>;
/** A Relight node as an item of the graph (`docs/36`). */
export type RelightItem = Extract<NodeItem, { kind: "relight" }>;
/** An Object Removal node as an item of the graph (`docs/37`). It has no masks, so it is not a {@link CardItem}. */
export type RemovalItem = Extract<NodeItem, { kind: "removal" }>;
/** A node that has a card in the node view and a number: a corrector (Main included), a Film node, a Face Refinement node, a Colour Uniform node, a Blur node, or a Relight node. */
export type CardItem = CorrectorItem | FilmItem | FaceRefinementItem | ColorUniformItem | BlurItem | RelightItem;
/** A Reference Grade container as an item of the graph (`docs/35`). */
export type AgentGradeItem = Extract<NodeItem, { kind: "agent_grade" }>;
/** A node of `docs/25` as an item of the graph: a Parallel, a Layer, a Splitter or a Combiner. It has a glyph card and no number. */
export type MixerItem = Extract<NodeItem, { kind: "parallel" | "layer" | "splitter" | "combiner" }>;

// ---------------------------------------------------------------------------
// Selectors
// ---------------------------------------------------------------------------

/** The node with this id, or undefined. */
export function nodeOf(settings: DevelopSettings, id: NodeId): NodeItem | undefined {
  return settings.nodes.items.find((item) => item.id === id);
}

function required<T>(item: T | undefined, what: string): T {
  // The core always writes the three fixed nodes (`docs/23` section 3.1), so a document without one is a bug on the other side.
  if (item === undefined) throw new Error(`The settings have no ${what}.`);
  return item;
}

/** The Input: the raw, light and framing settings (`docs/23` section 2). */
export function inputOf(settings: DevelopSettings): InputItem {
  return required(
    settings.nodes.items.find((item): item is InputItem => item.kind === "input"),
    "input node",
  );
}

/** Main, node 1: the corrector the simple view's grade controls edit. */
export function mainOf(settings: DevelopSettings): CorrectorItem {
  return required(
    settings.nodes.items.find((item): item is CorrectorItem => item.kind === "corrector" && item.id === MAIN_ID),
    "node 1, Main",
  );
}

/** The Output: the look and the output sharpening. */
export function outputOf(settings: DevelopSettings): OutputItem {
  return required(
    settings.nodes.items.find((item): item is OutputItem => item.kind === "output"),
    "output node",
  );
}

/**
 * The document without the Output's look and its intensity: what everything about a photo but its look comes to (the Look tab's tiles
 * are drawn again when this changes, and the mock's "adjusted photos" compare it). For comparing and keying only, not for sending.
 */
export function withoutLook(settings: DevelopSettings): object {
  const items = settings.nodes.items.map((item) => {
    if (item.kind !== "output") return item;
    const { look: _look, look_intensity: _intensity, ...rest } = item;
    return rest;
  });
  return { nodes: { items, links: settings.nodes.links } };
}

/** Every corrector of the graph, Main included, in the order the document lists them (by id). */
export function correctorsOf(settings: DevelopSettings): CorrectorItem[] {
  return settings.nodes.items.filter((item): item is CorrectorItem => item.kind === "corrector");
}

/** True for a node that has a card, a number and masks: a corrector, a Film node, a Face Refinement node, a Colour Uniform node or a Blur node. */
export const isCardItem = (item: NodeItem | undefined): item is CardItem =>
  item?.kind === "corrector" ||
  item?.kind === "film" ||
  item?.kind === "face_refinement" ||
  item?.kind === "color_uniform" ||
  item?.kind === "blur" ||
  item?.kind === "relight";

/**
 * The mask rows of a node, whatever its kind: every node that has a card has them (the same kinds as {@link isCardItem}, as the core's `masks_of`).
 * `undefined` for the Input, the Output, a mixer and a node the document does not have. Use this where a node "that has masks" is meant, so a kind added
 * later needs no edit at the call sites.
 */
export const masksOf = (item: NodeItem | undefined): MasksOf | undefined => (isCardItem(item) ? item.masks : undefined);

/** The mask rows and the Invert of a node that has masks. */
export type MasksOf = CardItem["masks"];

/** Every node that has a card, in the order the document lists them: the correctors, the Film nodes, the Face Refinement nodes, the Colour Uniform nodes and the Blur nodes, by id. */
export function cardsOf(settings: DevelopSettings): CardItem[] {
  return settings.nodes.items.filter(isCardItem);
}

/** Every numbered node, the ones that count toward the 64: the cards and the nodes of `docs/25` (everything but the Input and the Output). */
export function numberedOf(settings: DevelopSettings): NodeItem[] {
  return settings.nodes.items.filter((item) => item.kind !== "input" && item.kind !== "output");
}

/** True for a Parallel, a Layer, a Splitter or a Combiner: the nodes with a glyph card, no number, no masks and no key ports. */
export const isGlyphItem = (item: NodeItem | undefined): item is MixerItem =>
  item?.kind === "parallel" || item?.kind === "layer" || item?.kind === "splitter" || item?.kind === "combiner";

/** The Film nodes of the graph. */
export function filmsOf(settings: DevelopSettings): FilmItem[] {
  return settings.nodes.items.filter((item): item is FilmItem => item.kind === "film");
}

/** Main's grade: the shorthand for `mainOf(settings).grade`. */
export function mainGradeOf(settings: DevelopSettings): NodeGrade {
  return mainOf(settings).grade;
}

/**
 * The grade of a corrector, Main's or another's: the node view's tabs edit the selected node (`docs/23` §7.5). A node the document does
 * not have (an undo took it away between a render and this read) reads as Main's, as the screen falls back to Main for it.
 */
export function gradeOf(settings: DevelopSettings, id: number): NodeGrade {
  const node = nodeOf(settings, id);
  // A Colour Uniform node has the corrector's grade too (`docs/32` §12a.3); the core leaves it out at the neutral grade.
  if (node?.kind === "color_uniform" || node?.kind === "relight") return node.grade ?? neutralGrade();
  return node?.kind === "corrector" ? node.grade : mainOf(settings).grade;
}

/**
 * A node with a corrector's trim and grade, its numbers resolved: Main's (`values.main`) or another corrector's or a Colour Uniform node's
 * (`values.nodes`, `docs/32` §12a.2); undefined for a node the core has not answered for. The tabs of a corrector read through it, so a
 * Colour Uniform node shares them with no copy.
 */
export function resolvedGraded(values: ResolvedValues, id: number): ResolvedCorrector | undefined {
  return id === MAIN_ID ? values.main : values.nodes.find((node) => node.id === id);
}

/** Alias of {@link resolvedGraded}, the name the corrector's tabs have always used. */
export const resolvedCorrector = resolvedGraded;

// ---------------------------------------------------------------------------
// What the simple view cannot show (`docs/23` section 6: the notice and the filmstrip glyph)
// ---------------------------------------------------------------------------

/**
 * What of a photo's graph the simple view does not show: more than Main (`nodes`, with the number of correctors, Main included), or Main
 * alone with a trim, masks or a bypass (`main`).
 */
export type HiddenFromSimpleView = { kind: "nodes"; count: number } | { kind: "main" };

const hiddenOf = new WeakMap<DevelopSettings, HiddenFromSimpleView | null>();

/**
 * What the simple view cannot show of this graph, or null when it shows all of it. The simple view reads the Input, Main's grade and the
 * Output, so the graph has something hidden when it has another corrector, or when Main has a trim, a mask row or a bypass. The Input's
 * and the Output's fields all have a control, and Main's grade is the simple view's own.
 */
export function hiddenFromSimpleView(settings: DevelopSettings): HiddenFromSimpleView | null {
  const known = hiddenOf.get(settings);
  if (known !== undefined) return known;
  const correctors = correctorsOf(settings);
  const main = correctors.find((item) => item.id === MAIN_ID);
  let hidden: HiddenFromSimpleView | null = null;
  // Every node but the Input and the Output counts, Film nodes and the nodes of `docs/25` included (`docs/25` §5.7).
  const nodes = numberedOf(settings).length;
  if (nodes > 1) hidden = { kind: "nodes", count: nodes };
  else if (main && (main.bypass || main.masks.items.length > 0 || main.trim.exposure_ev !== 0 || main.trim.temperature !== 0 || main.trim.tint !== 0)) {
    hidden = { kind: "main" };
  }
  hiddenOf.set(settings, hidden);
  return hidden;
}

let lastByPhoto: { key: string; map: ReadonlyMap<number, HiddenFromSimpleView> } = { key: "", map: new Map() };

/**
 * The photos whose graph the simple view does not show all of, for the filmstrip's glyph: those whose settings the window holds (the ones
 * that were shown, or that a paste reached). The answer is the same Map while nothing about it changes, so a screen that reads it from
 * the store is not drawn again by every slider move.
 */
export function hiddenByPhoto(settings: Readonly<Record<number, { settings: DevelopSettings }>>): ReadonlyMap<number, HiddenFromSimpleView> {
  const found: Array<[number, HiddenFromSimpleView]> = [];
  for (const [id, rs] of Object.entries(settings)) {
    const hidden = hiddenFromSimpleView(rs.settings);
    if (hidden) found.push([Number(id), hidden]);
  }
  const key = found.map(([id, hidden]) => `${id}:${hidden.kind === "nodes" ? hidden.count : "main"}`).join(";");
  if (key === lastByPhoto.key) return lastByPhoto.map;
  lastByPhoto = { key, map: new Map(found) };
  return lastByPhoto.map;
}

// ---------------------------------------------------------------------------
// Patch builders
// ---------------------------------------------------------------------------

/** What a patch of the Input may carry. */
export type InputPatch = Pick<
  NodePatch,
  | "pos"
  | "exposure"
  | "light_source"
  | "white_balance"
  | "white_pick"
  | "rolloff"
  | "decode"
  | "noise_reduction"
  | "sharpen"
  | "lens"
  | "crop"
  | "orientation"
>;
/** What a patch of the Output may carry. */
export type OutputPatch = Pick<NodePatch, "pos" | "look" | "look_intensity" | "output_sharpening">;
/** What a patch of a corrector (Main included) may carry. */
export type CorrectorPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "trim" | "grade" | "masks">;
/** The fields of a Parallel, a Layer, a Splitter or a Combiner a patch may set (`docs/25` §2.1). */
export type MixerPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "mode" | "opacity">;
/** The fields of a Face Refinement node a patch may set (`docs/27`). */
export type FaceRefinementPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "same_for_all" | "all" | "faces" | "protect" | "masks">;
/** The fields of a Colour Uniform node a patch may set (`docs/32` section 5.3). */
export type ColorUniformPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "target" | "compress" | "trim" | "grade" | "masks">;
/** The fields of a Blur node a patch may set (`docs/33` section 5.3). */
export type BlurPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "type" | "soft" | "lens" | "motion" | "zoom" | "respect_mask_edges" | "masks">;
/** The fields of a Relight node a patch may set (`docs/36` section 6). */
export type RelightPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "trim" | "grade" | "light" | "masks">;
/** The fields of an Object Removal node a patch may set (`docs/37` section 6.3). */
export type RemovalNodePatch = Pick<NodePatch, "pos" | "name" | "bypass" | "removals">;
/** The fields of a Film node a patch may set. */
export type FilmPatch = Pick<NodePatch, "pos" | "name" | "bypass" | "film" | "print" | "halation" | "grain" | "strength" | "masks">;

/**
 * The patch that changes the fields of one node: `patchOf("input", { exposure })`, `patchOf(1, { grade: { contrast } })`,
 * `patchOf("output", { look })` (`docs/23` section 3.7). A slider drag sends one node's partial, never the graph, so a tab builds its
 * patch with this and hands it to `store.update`.
 */
export function patchOf(node: typeof INPUT_ID, partial: InputPatch): SettingsPatch;
export function patchOf(node: typeof OUTPUT_ID, partial: OutputPatch): SettingsPatch;
export function patchOf(node: number, partial: CorrectorPatch | FilmPatch | FaceRefinementPatch | ColorUniformPatch | BlurPatch | MixerPatch | RemovalNodePatch): SettingsPatch;
export function patchOf(node: NodeId, partial: NodePatch): SettingsPatch {
  return { nodes: { [String(node)]: partial } };
}

/** The patch of the Input's fields. */
export const inputPatch = (partial: InputPatch): SettingsPatch => patchOf(INPUT_ID, partial);
/** The patch of Main's fields. */
export const mainPatch = (partial: CorrectorPatch): SettingsPatch => patchOf(MAIN_ID, partial);
/** The patch of the grade fields of Main: `mainGradePatch({ contrast })`. */
export const mainGradePatch = (grade: GradePatch): SettingsPatch => patchOf(MAIN_ID, { grade });
/** The patch of the Output's fields. */
export const outputPatch = (partial: OutputPatch): SettingsPatch => patchOf(OUTPUT_ID, partial);

/** The id a patch's `nodes` key names. */
export function nodeIdOfKey(key: string): NodeId {
  return key === INPUT_ID || key === OUTPUT_ID ? key : Number(key);
}

/** True when a patch changes nothing: it names no node, removes none and gives no links. */
export function isEmptyPatch(patch: SettingsPatch): boolean {
  return Object.keys(patch.nodes ?? {}).length === 0 && (patch.remove?.length ?? 0) === 0 && patch.links === undefined;
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** Structural equality of two values of a settings document (or a patch). */
export function same(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((value, i) => same(value, b[i]));
  if (isObject(a)) {
    if (!isObject(b)) return false;
    const keys = Object.keys(a);
    return keys.length === Object.keys(b).length && keys.every((key) => key in b && same(a[key], b[key]));
  }
  return false;
}

/** A deep copy of a plain value, so that history never shares a value with settings that later change. */
export function clone<T>(value: T): T {
  return value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T);
}

// ---------------------------------------------------------------------------
// Defaults (the mock's `defaultSettings` and a node patch that adds a node)
// ---------------------------------------------------------------------------

/** The identity curves. */
export function identityCurves(): Curves {
  return {
    luma: [[0, 0], [1, 1]],
    red: [[0, 0], [1, 1]],
    green: [[0, 0], [1, 1]],
    blue: [[0, 0], [1, 1]],
  };
}

/** The grade of Main when nobody has touched it: Auto wherever there is Auto (`docs/23` section 3.2). */
export function defaultGrade(): NodeGrade {
  return {
    contrast: { kind: "auto" },
    brightness: 0,
    highlights: { kind: "auto" },
    shadows: { kind: "auto" },
    white: 0,
    black: { kind: "auto" },
    color_balance: { shadows: { kind: "auto" }, midtones: [0, 0], highlights: { kind: "auto" } },
    saturation: { kind: "auto" },
    color_warp: { pins: [] },
    curve: identityCurves(),
  };
}

/** The grade of a corrector other than Main, and of a new node: manual 0 everywhere, because Auto belongs to Main. */
export function neutralGrade(): NodeGrade {
  return {
    contrast: { kind: "manual", value: 0 },
    brightness: 0,
    highlights: { kind: "manual", value: 0 },
    shadows: { kind: "manual", value: 0 },
    white: 0,
    black: { kind: "manual", value: 0 },
    color_balance: { shadows: { kind: "manual", point: [0, 0] }, midtones: [0, 0], highlights: { kind: "manual", point: [0, 0] } },
    saturation: { kind: "manual", value: 0 },
    color_warp: { pins: [] },
    curve: identityCurves(),
  };
}

/** The Input of a photo nobody has touched: Auto wherever there is Auto. */
export function defaultInput(pos: NodePos = [-1, 0]): InputItem {
  return {
    kind: "input",
    id: INPUT_ID,
    pos,
    exposure: { kind: "auto" },
    light_source: "auto",
    white_balance: { kind: "auto" },
    white_pick: null,
    rolloff: { highlights: 0.6, low_light: 0.5 },
    decode: { neural_demosaic: true, highlight_recovery: true, lens_corrections: true, chromatic_aberration: true },
    noise_reduction: { kind: "auto" },
    sharpen: { kind: "auto" },
    lens: { kind: "default", flares: 0, edges: 0, anamorphic: 0 },
    crop: null,
    orientation: 0,
  };
}

/** The Output: the given look at 100 %, output sharpening at 100. */
export function defaultOutput(look: LookId = NEUTRAL_LOOK, pos: NodePos = [1, 0]): OutputItem {
  return { kind: "output", id: OUTPUT_ID, pos, look, look_intensity: 100, output_sharpening: 100 };
}

/** Main as it is in the default graph: Auto where there is Auto, no trim, no masks. */
export function defaultMain(pos: NodePos = [0, 0]): CorrectorItem {
  return {
    kind: "corrector",
    id: MAIN_ID,
    name: "Main",
    bypass: false,
    pos,
    trim: { exposure_ev: 0, temperature: 0, tint: 0 },
    grade: defaultGrade(),
    masks: { invert: false, items: [] },
  };
}

/** A new corrector node (`graphOps.addNode`): manual 0 everywhere, no masks. */
export function newCorrector(id: number, pos: NodePos, name = "Corrector"): CorrectorItem {
  return {
    kind: "corrector",
    id,
    name,
    bypass: false,
    pos,
    trim: { exposure_ev: 0, temperature: 0, tint: 0 },
    grade: neutralGrade(),
    masks: { invert: false, items: [] },
  };
}

/** The stock a new Film node starts with (`docs/24` section 4.2). */
export const DEFAULT_STOCK = "kodak_portra_400";
/** The name a new Film node has. */
export const FILM_NAME = "Film";

/** A new Film node (`docs/24` section 4.5): Portra 400 on its matching paper, every number at its default, no masks. */
export function newFilm(id: number, pos: NodePos, name = FILM_NAME): FilmItem {
  return {
    kind: "film",
    id,
    name,
    bypass: false,
    pos,
    film: { stock: DEFAULT_STOCK, exposure_ev: 0 },
    print: { paper: null, exposure_ev: 0, lights: { c: 0, m: 0, y: 0 } },
    halation: { amount: 100, size: 100 },
    grain: { amount: 100, size: 100, seed: 0 },
    strength: 100,
    masks: { invert: false, items: [] },
  };
}

/** The name a new Colour Uniform node has (`docs/32` section 4). */
export const COLOR_UNIFORM_NAME = "Uniform";

/** A new Colour Uniform node (`docs/32` section 2.5): no target, Compress 0, 0, 0, no masks. It changes no pixel. */
export function newColorUniform(id: number, pos: NodePos, name = COLOR_UNIFORM_NAME): ColorUniformItem {
  return {
    kind: "color_uniform",
    id,
    name,
    bypass: false,
    pos,
    target: null,
    compress: { hue: 0, saturation: 0, lightness: 0 },
    masks: { invert: false, items: [] },
  };
}

/** The name a new Reference Grade has (`docs/35` section 2.1). */
export const AGENT_GRADE_NAME = "Reference Grade";

/** A new Reference Grade (`docs/35` section 2.1): Strength 100 %, nothing inside. Its summary and graph are left out until they are not the defaults. */
export function newAgentGrade(id: number, pos: NodePos, name = AGENT_GRADE_NAME): AgentGradeItem {
  return { kind: "agent_grade", id, name, bypass: false, pos, strength: 1 };
}

/** The inner graph of a container with nothing inside: Input → Output. */
export function defaultInnerGraph(): InnerGraph {
  return {
    items: [{ id: INPUT_ID }, { id: OUTPUT_ID }],
    links: [{ from: { node: INPUT_ID, port: "picture" }, to: { node: OUTPUT_ID, port: "picture" } }],
  };
}

/** A container's inner graph as a document the patch functions work on (they only read `nodes.items` and `nodes.links`). */
export const innerAsDocumentForTests = (graph: InnerGraph | undefined): DevelopSettings => innerAsDocument(graph);
export const innerAsDocument = (graph: InnerGraph | undefined): DevelopSettings => ({ nodes: (graph ?? defaultInnerGraph()) as unknown as NodesSettings });

/** An inner graph with a patch applied, as the core applies an inner patch (`docs/35` section 11); the default graph is left out, as the core writes it. */
export function applyInnerPatch(graph: InnerGraph | undefined, patch: SettingsPatch): InnerGraph | undefined {
  const next = applyPatch(innerAsDocument(graph), patch).nodes as unknown as InnerGraph;
  return same(next, defaultInnerGraph()) ? undefined : next;
}

/** The name a new Blur node has (`docs/33` section 4). */
export const BLUR_NAME = "Blur";

/** A new Blur node (`docs/33` section 2.5): Soft at Radius 20, every other amount 20, the centre of the picture, Respect mask edges on, no masks. */
export function newBlur(id: number, pos: NodePos, name = BLUR_NAME): BlurItem {
  return {
    kind: "blur",
    id,
    name,
    bypass: false,
    pos,
    type: "soft",
    soft: { radius: 20 },
    lens: { radius: 20, blades: 0, rotation_deg: 0, highlights: 0 },
    motion: { length: 20, angle_deg: 0 },
    zoom: { amount: 20, center: [0.5, 0.5] },
    respect_mask_edges: true,
    masks: { invert: false, items: [] },
  };
}

/** The name a new Relight node has (`docs/36` section 4). */
export const RELIGHT_NAME = "Relight";

/** A new Relight node (`docs/36` sections 2.2 and 6.1): a Directional light from the top left, Exposure +1.0, every type's values at their defaults, no masks. */
export function newRelight(id: number, pos: NodePos, name = RELIGHT_NAME): RelightItem {
  return {
    kind: "relight",
    id,
    name,
    bypass: false,
    pos,
    trim: { exposure_ev: 1, temperature: 0, tint: 0 },
    light: {
      type: "directional",
      softness: 20,
      directional: { azimuth_deg: 315, elevation_deg: 45 },
      point: { position: [0.3, 0.3], height: 5, reach: 15 },
      spot: { position: [0.3, 0.3], target: [0.6, 0.6], height: 25, reach: 60, beam_deg: 50, beam_edge: 40 },
      fill: { azimuth_deg: 0, elevation_deg: 0, spread: 0, occlusion: 60, radius: 20 },
    },
    masks: { invert: false, items: [] },
  };
}

/** The name a new Object Removal node has (`docs/37` section 6.1). */
export const REMOVAL_NAME = "Object Removal";

/** The most removals an Object Removal node holds (`docs/37` section 6.2). */
export const MAX_REMOVALS = 200;

/** A new Object Removal node (`docs/37` section 6.1): no removals. */
export function newRemoval(id: number, pos: NodePos, name = REMOVAL_NAME): RemovalItem {
  return { kind: "removal", id, name, bypass: false, pos, removals: [] };
}

/** A list of removals with a list patch applied, in the core's order: `set`, `remove`, `change`, `add`, `order` (`docs/37` section 6.3). An id of 0 is the next free one. */
export function applyRemovals(list: RemovalItem["removals"], patch: NonNullable<NodePatch["removals"]>): RemovalItem["removals"] {
  let out = patch.set ? clone(patch.set) : [...list];
  if (patch.remove?.length) out = out.filter((r) => !patch.remove?.includes(r.id));
  for (const change of patch.change ?? []) {
    const { id, ...parts } = change;
    out = out.map((r) => (r.id === id ? { ...r, ...Object.fromEntries(Object.entries(parts).filter(([, v]) => v !== undefined)) } : r));
  }
  out = [...out, ...clone(patch.add ?? [])];
  if (patch.order) {
    const first = patch.order.flatMap((id) => out.filter((r) => r.id === id).slice(0, 1));
    out = [...first, ...out.filter((r) => !first.includes(r))];
  }
  let next = Math.max(0, ...out.map((r) => r.id));
  return out.map((r) => (r.id === 0 ? { ...r, id: ++next } : r));
}

/** The name a new Face Refinement node has. */
export const FACE_REFINEMENT_NAME = "Face Refinement";

/** The amounts a new Face Refinement node starts with, and Reset returns to (`docs/27` section 11 item 9). */
export function defaultFaceSettings(): FaceSettings {
  return {
    blemish: 30,
    dark_circles: 30,
    even_skin: 25,
    texture: 0,
    skin_contrast: 0,
    shadow_desaturation: 0,
    shine_removal: 0,
    teeth_whitening: 0,
    teeth_desaturation: 0,
    teeth_gamma: 0,
  };
}

/** A new Face Refinement node (`docs/27`): "Same for all faces" on, the default amounts, no per-face settings, nothing protected, no masks. */
export function newFaceRefinement(id: number, pos: NodePos, name = FACE_REFINEMENT_NAME): FaceRefinementItem {
  return {
    kind: "face_refinement",
    id,
    name,
    bypass: false,
    pos,
    same_for_all: true,
    all: defaultFaceSettings(),
    faces: [],
    protect: { strokes: [], feather: 0, grow: 0, refine: 0 },
    masks: { invert: false, items: [] },
  };
}

/**
 * The settings of face `faceNumber` (1 for the leftmost; 0 reads as 1), as the core's `FaceRefinementNode::settings_for_face`: `all` while
 * "Same for all faces" is on; else the entry `faceNumber − 1` of `faces`, face 1's entry for a face past the end, and `all` when the list
 * is empty.
 */
export function faceSettingsFor(node: FaceRefinementItem, faceNumber: number): FaceSettings {
  if (node.same_for_all) return node.all;
  return node.faces[Math.max(faceNumber, 1) - 1] ?? node.faces[0] ?? node.all;
}

/** The name a new node of each of `docs/25`'s kinds has. */
export const MIXER_NAMES = { parallel: "Parallel", layer: "Layer", splitter: "Splitter", combiner: "Combiner" } as const;

/** A new node of `docs/25`: a Parallel, a Layer (Normal at 100 %), a Splitter or a Combiner. */
export function newMixer(kind: keyof typeof MIXER_NAMES, id: number, pos: NodePos, name: string = MIXER_NAMES[kind]): MixerItem {
  switch (kind) {
    case "parallel":
      return { kind, id, name, bypass: false, pos };
    case "layer":
      return { kind, id, name, bypass: false, pos, mode: "normal", opacity: 1 };
    case "splitter":
    case "combiner":
      return { kind, id, name, pos };
  }
}

/** The default links: Input → Main → Output. */
export function defaultLinks(): NodeLink[] {
  return [
    { from: { node: INPUT_ID, port: "picture" }, to: { node: MAIN_ID, port: "picture" } },
    { from: { node: MAIN_ID, port: "picture" }, to: { node: OUTPUT_ID, port: "picture" } },
  ];
}

/** The settings of a photo nobody has touched: the default graph, Input → Main → Output, with the given look on the Output. */
export function defaultSettings(look: LookId = NEUTRAL_LOOK): DevelopSettings {
  return { nodes: { items: [defaultInput(), defaultMain(), defaultOutput(look)], links: defaultLinks() } };
}

/** The order the core writes nodes in: the Input first, the correctors by id, the Output last. */
export function inCanonicalOrder<T extends { id: NodeId }>(items: readonly T[]): T[] {
  // By id, so that the inner Input and Output of a container, which have no `kind`, are first and last as well.
  const rank = (item: { id: NodeId }): number => (item.id === INPUT_ID ? 0 : item.id === OUTPUT_ID ? 2 : 1);
  return [...items].sort((a, b) => rank(a) - rank(b) || (typeof a.id === "number" && typeof b.id === "number" ? a.id - b.id : 0));
}

// ---------------------------------------------------------------------------
// Folding patches
// ---------------------------------------------------------------------------

/** The fields of a corrector patch that are partial objects whose own fields merge one by one. */
const MERGED_FIELDS: ReadonlySet<string> = new Set(["trim", "grade", "film", "print", "halation", "grain"]);

function foldRows(first: Record<string, MaskPatch> | undefined, second: Record<string, MaskPatch> | undefined): Record<string, MaskPatch> | undefined {
  if (!first) return second;
  if (!second) return first;
  const out: Record<string, MaskPatch> = { ...first };
  for (const [index, row] of Object.entries(second)) {
    const earlier = out[index];
    if (!earlier) {
      out[index] = row;
      continue;
    }
    const folded: MaskPatch = { ...earlier, ...row };
    // Two appends are both appended, in order (a later keep or a replacement of the strokes ends the chain).
    if (earlier.strokes_append && row.strokes_append && row.strokes === undefined && row.strokes_keep === undefined) {
      folded.strokes_append = [...earlier.strokes_append, ...row.strokes_append];
    }
    out[index] = folded;
  }
  return out;
}

function foldMasks(first: MasksPatch, second: MasksPatch): MasksPatch {
  // A row edit made before a new list of rows has nothing left to act on; one made after acts on the new list.
  const edit = second.items !== undefined ? second.edit : foldRows(first.edit, second.edit);
  const out: MasksPatch = { ...first, ...second };
  if (edit === undefined) delete out.edit;
  else out.edit = edit;
  return out;
}

function foldNode(first: NodePatch, second: NodePatch): NodePatch {
  const out: Record<string, unknown> = { ...first };
  for (const [field, value] of Object.entries(second)) {
    if (value === undefined) continue;
    const earlier = out[field];
    if (field === "print" && isObject(earlier) && isObject(value)) {
      // The lights are a part of their own: a yellow and a magenta dragged in turn are both kept.
      const lights = isObject(earlier.lights) || isObject(value.lights) ? { ...(earlier.lights as object), ...(value.lights as object) } : undefined;
      out[field] = lights ? { ...earlier, ...value, lights } : { ...earlier, ...value };
    } else if (MERGED_FIELDS.has(field) && isObject(earlier) && isObject(value)) out[field] = { ...earlier, ...value };
    else if (field === "masks" && isObject(earlier) && isObject(value)) out[field] = foldMasks(earlier as MasksPatch, value as MasksPatch);
    else if (field === "graph" && isObject(earlier) && isObject(value)) out[field] = foldPatches(earlier as SettingsPatch, value as SettingsPatch);
    else out[field] = value;
  }
  return out as NodePatch;
}

/**
 * Two patches in a row as one: what the store sends when a drag's patch is still waiting and the next one arrives. The result changes
 * the document as the two do in turn. Two partials of the same node merge field by field (a later field wins whole; `grade` and `trim`
 * merge one level further, so a contrast and a brightness dragged in turn are both kept), a patch that names more nodes keeps them all,
 * `remove` is the union (and takes the node patches of the nodes it removes out), and `links` are the later ones.
 */
export function foldPatches(first: SettingsPatch, second: SettingsPatch): SettingsPatch {
  const out: SettingsPatch = {};
  if (first.nodes || second.nodes) {
    const nodes: Record<string, NodePatch> = { ...first.nodes };
    for (const [key, patch] of Object.entries(second.nodes ?? {})) {
      const earlier = nodes[key];
      nodes[key] = earlier ? foldNode(earlier, patch) : patch;
    }
    out.nodes = nodes;
  }
  if (first.remove || second.remove) out.remove = [...new Set([...(first.remove ?? []), ...(second.remove ?? [])])];
  // A node that goes has nothing left to change: the core refuses a patch that names a node it is deleting ("names node 2, which this photo does not have"),
  // and with it the whole patch, so a drag's waiting patch for the node is dropped from the fold.
  if (out.nodes && out.remove) for (const id of out.remove) delete out.nodes[String(id)];
  const links = second.links ?? first.links;
  if (links !== undefined) out.links = links;
  return out;
}

// ---------------------------------------------------------------------------
// Applying a patch to a document
// ---------------------------------------------------------------------------

function applyStrokes(row: MaskItem, edit: MaskPatch): BrushStroke[] {
  const strokes = "strokes" in row ? row.strokes : [];
  let out = edit.strokes ?? strokes;
  if (edit.strokes_keep !== undefined) out = out.slice(0, edit.strokes_keep);
  if (edit.strokes_append) out = [...out, ...edit.strokes_append];
  return out;
}

/** One row with a row patch applied (`masks.edit`). The row's kind never changes. */
export function applyRowPatch(row: MaskItem, edit: MaskPatch): MaskItem {
  const { kind: _kind, strokes_append, strokes_keep, strokes, ...fields } = edit;
  const next: Record<string, unknown> = { ...row };
  for (const [key, value] of Object.entries(fields)) if (value !== undefined) next[key] = value;
  if (row.kind === "brush" && (strokes !== undefined || strokes_append !== undefined || strokes_keep !== undefined)) {
    next.strokes = applyStrokes(row, { strokes, strokes_append, strokes_keep });
  }
  return next as MaskItem;
}

/** A node's masks with a masks patch applied: the node's Invert, the whole list of rows, then the row patches (`masks.edit`). */
export function applyMasks(masks: CorrectorItem["masks"], patch: MasksPatch): CorrectorItem["masks"] {
  let items = patch.items ?? masks.items;
  if (patch.edit) {
    items = items.map((row, index) => {
      const edit = patch.edit?.[String(index)];
      return edit ? applyRowPatch(row, edit) : row;
    });
  }
  // `combine` is kept only at Intersect, as the core writes it: a document at Add has no such field (`docs/23` §3.3).
  const combine = patch.combine ?? masks.combine ?? "add";
  return { invert: patch.invert ?? masks.invert, ...(combine !== "add" ? { combine } : {}), items };
}

function applyGrade(grade: NodeGrade, patch: GradePatch): NodeGrade {
  const out: NodeGrade = { ...grade };
  const { color_balance, curve, ...whole } = patch;
  for (const [key, value] of Object.entries(whole)) if (value !== undefined) (out as unknown as Record<string, unknown>)[key] = value;
  if (color_balance) out.color_balance = { ...grade.color_balance, ...color_balance };
  if (curve) out.curve = { ...grade.curve, ...curve };
  return out;
}

/** A node with a node patch applied: whole fields replace, `rolloff`, `decode`, `lens`, `trim`, `grade` and `masks` merge their parts. */
function applyNode(item: NodeItem, patch: NodePatch): NodeItem {
  const { kind: _kind, rolloff, decode, lens, trim, grade, masks, film, print, halation, grain, all, protect, compress, soft, motion, zoom, light, removals, graph, ...fields } = patch;
  const next: Record<string, unknown> = { ...item };
  for (const [key, value] of Object.entries(fields)) if (value !== undefined) next[key] = value;
  if (item.kind === "input") {
    if (rolloff) next.rolloff = { ...item.rolloff, ...rolloff };
    if (decode) next.decode = { ...item.decode, ...decode };
    if (lens) next.lens = { ...item.lens, ...lens };
  }
  if (item.kind === "corrector") {
    if (trim) next.trim = { ...item.trim, ...trim };
    if (grade) next.grade = applyGrade(item.grade, grade);
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  if (item.kind === "film") {
    // The parts of a Film node merge field by field, as the core merges them (`docs/24` section 4.5).
    if (film) next.film = { ...item.film, ...film };
    if (print) next.print = { ...item.print, ...print, lights: { ...item.print.lights, ...print.lights } };
    if (halation) next.halation = { ...item.halation, ...halation };
    if (grain) next.grain = { ...item.grain, ...grain };
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  if (item.kind === "face_refinement") {
    // `all` merges field by field; `protect` is a Brush row's strokes (replaced, kept to the first n, appended: in that order) and edge amounts.
    if (all) next.all = { ...item.all, ...all };
    if (protect) {
      const { strokes, strokes_append, strokes_keep, ...edges } = protect;
      let kept = strokes ?? item.protect.strokes;
      if (strokes_keep !== undefined) kept = kept.slice(0, strokes_keep);
      if (strokes_append) kept = [...kept, ...strokes_append];
      next.protect = { ...item.protect, ...edges, strokes: kept };
    }
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  if (item.kind === "color_uniform") {
    // `compress` merges the amounts it names; `target` replaces whole (or clears with null), as the core does (`docs/32` section 5.3).
    if (compress) next.compress = { ...item.compress, ...compress };
    // `trim` and `grade` are a corrector's (`docs/32` §12a.3): this node is not Main, so Auto reads as a manual 0 (the tabs send plain numbers).
    if (trim) next.trim = { ...(item.trim ?? { exposure_ev: 0, temperature: 0, tint: 0 }), ...trim };
    if (grade) next.grade = applyGrade(item.grade ?? neutralGrade(), grade);
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  if (item.kind === "relight") {
    // `light` merges the parts it names, group by group, as the core does (`docs/36` section 6.2); the trim and grade are a corrector's, and a node that is not Main reads Auto as a manual 0.
    if (light) {
      const { directional, point, spot, fill, ...own } = light;
      next.light = {
        ...item.light,
        ...own,
        ...(directional ? { directional: { ...item.light.directional, ...directional } } : {}),
        ...(point ? { point: { ...item.light.point, ...point } } : {}),
        ...(spot ? { spot: { ...item.light.spot, ...spot } } : {}),
        ...(fill ? { fill: { ...item.light.fill, ...fill } } : {}),
      };
    }
    if (trim) next.trim = { ...item.trim, ...trim };
    if (grade) next.grade = applyGrade(item.grade ?? neutralGrade(), grade);
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  if (item.kind === "removal" && removals) next.removals = applyRemovals(item.removals, removals);
  if (item.kind === "agent_grade") {
    // The inner graph is patched by a patch of its own; empty text and the default graph are left out, as the core writes them.
    if (graph) {
      const inner = applyInnerPatch(item.graph, graph);
      if (inner) next.graph = inner;
      else delete next.graph;
    }
    if (next.summary === "") delete next.summary;
  }
  if (next.note === "") delete next.note;
  if (item.kind === "blur") {
    // Each type's group merges the parts it names, as the core does (`docs/33` section 5.3); `type` and `respect_mask_edges` replace.
    if (soft) next.soft = { ...item.soft, ...soft };
    if (lens) next.lens = { ...item.lens, ...lens };
    if (motion) next.motion = { ...item.motion, ...motion };
    if (zoom) next.zoom = { ...item.zoom, ...zoom };
    if (masks) next.masks = applyMasks(item.masks, masks);
  }
  return next as unknown as NodeItem;
}

/** A node a patch adds: the defaults of its kind, then the patch's fields. A corrector starts at manual 0 (`docs/23` section 3.2). */
function addedNode(id: NodeId, patch: NodePatch, correctors: number): NodeItem {
  const pos: NodePos = patch.pos ?? [correctors, 0];
  if (patch.kind === "input") return applyNode(defaultInput(pos), patch);
  if (patch.kind === "output") return applyNode(defaultOutput(NEUTRAL_LOOK, pos), patch);
  if (patch.kind === "film") return applyNode(newFilm(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "face_refinement") return applyNode(newFaceRefinement(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "blur") return applyNode(newBlur(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "removal") return applyNode(newRemoval(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "relight") return applyNode(newRelight(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "agent_grade") return applyNode(newAgentGrade(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "color_uniform") return applyNode(newColorUniform(typeof id === "number" ? id : MAIN_ID, pos), patch);
  if (patch.kind === "parallel" || patch.kind === "layer" || patch.kind === "splitter" || patch.kind === "combiner") {
    return applyNode(newMixer(patch.kind, typeof id === "number" ? id : MAIN_ID, pos), patch);
  }
  return applyNode(newCorrector(typeof id === "number" ? id : MAIN_ID, pos), patch);
}

/**
 * The document with a patch applied, as the core applies it, minus the checks: nodes the patch names are changed (a node the document
 * does not have is added when the patch gives its `kind`), `remove` takes nodes out with the links that touch them, and `links`, when
 * given, replaces the links whole. Pure: the document is not changed, and what the patch does not touch is shared with it.
 */
export function applyPatch(settings: DevelopSettings, patch: SettingsPatch): DevelopSettings {
  let items = settings.nodes.items;
  for (const [key, nodePatch] of Object.entries(patch.nodes ?? {})) {
    const id = nodeIdOfKey(key);
    const at = items.findIndex((item) => item.id === id);
    if (at >= 0) {
      const current = items[at] as NodeItem;
      items = items.map((item, i) => (i === at ? applyNode(current, nodePatch) : item));
    } else if (nodePatch.kind !== undefined) {
      items = [...items, addedNode(id, nodePatch, items.filter((item) => item.kind !== "input" && item.kind !== "output").length)];
    }
  }
  let links = settings.nodes.links;
  const removed = new Set(patch.remove ?? []);
  if (removed.size > 0) {
    items = items.filter((item) => !removed.has(item.id));
    links = links.filter((link) => !removed.has(link.from.node) && !removed.has(link.to.node));
  }
  if (patch.links !== undefined) links = patch.links;
  return { nodes: { items: inCanonicalOrder(items), links } };
}

// ---------------------------------------------------------------------------
// What changed between two documents (undo and redo)
// ---------------------------------------------------------------------------

/** The two patches of one change: `before` puts the touched fields back, `after` makes the change again. */
export interface GraphDiff {
  before: SettingsPatch;
  after: SettingsPatch;
}

/** A node as a patch that adds it whole: every field with the node's `kind`. */
export function nodeAsPatch(item: NodeItem): NodePatch {
  const { id: _id, ...fields } = item;
  const patch = clone(fields) as NodePatch;
  // The list of removals in a patch is a list patch: the whole list is a `set`.
  if (item.kind === "removal") patch.removals = { set: clone(item.removals) };
  // A container's `graph` in a patch is a patch of its inner graph, from the default (Input → Output), not a graph (`docs/35` section 11).
  if (item.kind === "agent_grade") {
    const inner = diffGraph(innerAsDocument(undefined), innerAsDocument(item.graph))?.after;
    if (inner) patch.graph = inner;
    else delete patch.graph;
  }
  return patch;
}

/** The row fields that differ, as the two row patches of `masks.edit`; null when the rows are the same. */
function diffRow(before: MaskItem, after: MaskItem): { before: MaskPatch; after: MaskPatch } | null {
  const b: Record<string, unknown> = {};
  const a: Record<string, unknown> = {};
  for (const key of Object.keys(after)) {
    if (key === "kind" || key === "strokes") continue;
    const was = (before as unknown as Record<string, unknown>)[key];
    const now = (after as unknown as Record<string, unknown>)[key];
    if (!same(was, now)) {
      b[key] = clone(was);
      a[key] = clone(now);
    }
  }
  if (before.kind === "brush" && after.kind === "brush" && !same(before.strokes, after.strokes)) {
    const was = before.strokes;
    const now = after.strokes;
    const prefix = (shorter: BrushStroke[], longer: BrushStroke[]): boolean => shorter.length < longer.length && shorter.every((s, i) => same(s, longer[i]));
    if (prefix(was, now)) {
      // A stroke drawn: an append, and its inverse is to keep the strokes there were (`docs/23` section 3.7).
      a.strokes_append = clone(now.slice(was.length));
      b.strokes_keep = was.length;
    } else if (prefix(now, was)) {
      a.strokes_keep = now.length;
      b.strokes_append = clone(was.slice(now.length));
    } else {
      a.strokes = clone(now);
      b.strokes = clone(was);
    }
  }
  return Object.keys(a).length === 0 ? null : { before: b as MaskPatch, after: a as MaskPatch };
}

function diffMasks(before: CorrectorItem["masks"], after: CorrectorItem["masks"]): { before: MasksPatch; after: MasksPatch } | null {
  const b: MasksPatch = {};
  const a: MasksPatch = {};
  if (before.invert !== after.invert) {
    b.invert = before.invert;
    a.invert = after.invert;
  }
  if ((before.combine ?? "add") !== (after.combine ?? "add")) {
    b.combine = before.combine ?? "add";
    a.combine = after.combine ?? "add";
  }
  if (!same(before.items, after.items)) {
    const rowsMatch = before.items.length === after.items.length && before.items.every((row, i) => row.kind === (after.items[i] as MaskItem).kind);
    if (rowsMatch) {
      // The same rows, some of them changed: a row patch for each, so a drag on one row never carries the others.
      const bEdit: Record<string, MaskPatch> = {};
      const aEdit: Record<string, MaskPatch> = {};
      after.items.forEach((row, i) => {
        const d = diffRow(before.items[i] as MaskItem, row);
        if (d) {
          bEdit[String(i)] = d.before;
          aEdit[String(i)] = d.after;
        }
      });
      b.edit = bEdit;
      a.edit = aEdit;
    } else {
      b.items = clone(before.items);
      a.items = clone(after.items);
    }
  }
  return Object.keys(a).length === 0 ? null : { before: b, after: a };
}

/**
 * What changed between two documents, as the patches that undo and redo it; null when nothing did. It diffs per node and for the links
 * (`docs/23` section 3.7): an entry holds the nodes a change touched and only the fields of them that differ (a field whole, except that
 * `grade` and `trim` go one level further, so a contrast change is a contrast and nothing else, and masks go by row: a Brush stroke is
 * a `strokes_append` and its inverse a `strokes_keep`). A node only `after` has is added whole with its `kind` (and `remove`s on the
 * way back), one only `before` has is in `remove` (and comes back whole), and `links` are given whole when they differ.
 */
export function diffGraph(before: DevelopSettings, after: DevelopSettings): GraphDiff | null {
  const b: SettingsPatch = {};
  const a: SettingsPatch = {};
  const bNodes: Record<string, NodePatch> = {};
  const aNodes: Record<string, NodePatch> = {};
  const was = new Map(before.nodes.items.map((item) => [item.id, item]));
  const now = new Map(after.nodes.items.map((item) => [item.id, item]));
  for (const item of after.nodes.items) {
    const old = was.get(item.id);
    if (!old) {
      aNodes[String(item.id)] = nodeAsPatch(item);
      b.remove = [...(b.remove ?? []), item.id];
      continue;
    }
    const nb: Record<string, unknown> = {};
    const na: Record<string, unknown> = {};
    // The keys of both: a note, a summary or an inner graph that went back to its default is left out of the document, not null in it.
    for (const key of new Set([...Object.keys(item), ...Object.keys(old)])) {
      if (key === "id" || key === "kind") continue;
      const left = (old as unknown as Record<string, unknown>)[key];
      const right = (item as unknown as Record<string, unknown>)[key];
      const empty = key === "note" || key === "summary" ? "" : undefined;
      const oldValue = left === undefined ? empty : left;
      const newValue = right === undefined ? empty : right;
      if (same(oldValue, newValue)) continue;
      if (newValue === undefined && key !== "graph") continue;
      if ((key === "grade" || key === "trim") && isObject(oldValue) && isObject(newValue)) {
        const gb: Record<string, unknown> = {};
        const ga: Record<string, unknown> = {};
        for (const field of Object.keys(newValue)) {
          if (same(oldValue[field], newValue[field])) continue;
          gb[field] = clone(oldValue[field]);
          ga[field] = clone(newValue[field]);
        }
        nb[key] = gb;
        na[key] = ga;
      } else if (key === "graph" && item.kind === "agent_grade" && old.kind === "agent_grade") {
        // The inside of a container is diffed as a graph of its own, so that an undo inside it is a patch of the inner graph (`docs/35` section 11).
        const d = diffGraph(innerAsDocument(old.graph), innerAsDocument(item.graph));
        if (d) {
          nb[key] = d.before;
          na[key] = d.after;
        }
      } else if (key === "removals" && item.kind === "removal" && old.kind === "removal") {
        // The list goes back as it was: a `set` each way, one undo step for a stroke (`docs/37` section 6.3).
        nb[key] = { set: clone(old.removals) };
        na[key] = { set: clone(item.removals) };
      } else if (key === "masks" && isCardItem(item) && isCardItem(old)) {
        const d = diffMasks(old.masks, item.masks);
        if (d) {
          nb[key] = d.before;
          na[key] = d.after;
        }
      } else {
        nb[key] = clone(oldValue);
        na[key] = clone(newValue);
      }
    }
    if (Object.keys(na).length > 0) {
      bNodes[String(item.id)] = nb as NodePatch;
      aNodes[String(item.id)] = na as NodePatch;
    }
  }
  for (const item of before.nodes.items) {
    if (now.has(item.id)) continue;
    bNodes[String(item.id)] = nodeAsPatch(item);
    a.remove = [...(a.remove ?? []), item.id];
  }
  if (Object.keys(aNodes).length > 0) a.nodes = aNodes;
  if (Object.keys(bNodes).length > 0) b.nodes = bNodes;
  if (!same(before.nodes.links, after.nodes.links)) {
    b.links = clone(before.nodes.links);
    a.links = clone(after.nodes.links);
  }
  return isEmptyPatch(a) && isEmptyPatch(b) ? null : { before: b, after: a };
}

// ---------------------------------------------------------------------------
// Ungroup (`docs/35` section 4.5)
// ---------------------------------------------------------------------------

/** Why Ungroup is refused, in the core's sentences. */
export const UNGROUP_TEXT = {
  notAContainer: (id: number) => `Node ${id} is not a Reference Grade, so there is nothing to ungroup.`,
  tooManyNodes: "A photo can have up to 64 nodes.",
} as const;

/** The most numbered nodes a photo can have, Main included (`docs/23` section 3.5). */
const MAX_NODES = 64;

/**
 * The page's mirror of `DevelopSettings::ungrouped` (`crates/ym-core/src/settings/ungroup.rs`): the inner nodes of Reference Grade `container`
 * become ordinary nodes with new ids (the next free ones, in the order of the inner places), linked as they were inside; a Strength below 1
 * becomes a Layer "Strength" at that opacity over what fed the container, with the inner result on its input 2 through a Parallel "Pass" of one
 * input. A bypassed container, or one that passes its picture through, becomes its nodes as a branch nothing reads.
 *
 * @throws Error with the core's sentence when the node is not a container or the result would have more than 64 nodes.
 */
export function ungroupContainer(settings: DevelopSettings, container: number): UngroupPlan & { settings: DevelopSettings } {
  const node = settings.nodes.items.find((item): item is AgentGradeItem => item.kind === "agent_grade" && item.id === container);
  if (!node) throw new Error(UNGROUP_TEXT.notAContainer(container));
  const inner = node.graph ?? defaultInnerGraph();
  const innerNodes = inner.items.filter((item): item is NodeItem => "kind" in item);
  const at = node.pos;
  const place = (item: NodeItem): NodePos => ("pos" in item ? item.pos : [0, 0]);
  const order = [...innerNodes].sort((a, b) => place(a)[0] - place(b)[0] || place(a)[1] - place(b)[1] || (a.id as number) - (b.id as number));
  let next = Math.max(container, ...settings.nodes.items.filter((i) => typeof i.id === "number").map((i) => i.id as number));
  const ids = new Map<number, number>();
  for (const item of order) ids.set(item.id as number, ++next);
  const origin: NodePos = [Math.min(...order.map((i) => place(i)[0])), Math.min(...order.map((i) => place(i)[1]))];
  let right = at[0];
  const items: NodeItem[] = settings.nodes.items.filter((i) => i.id !== container);
  for (const item of order) {
    const p = place(item);
    const pos: NodePos = [at[0] + (p[0] - origin[0]), at[1] + (p[1] - origin[1])];
    right = Math.max(right, pos[0]);
    items.push({ ...clone(item), id: ids.get(item.id as number) as number, pos } as unknown as NodeItem);
  }
  const links = settings.nodes.links;
  const picture = (n: NodeId): NodeLink["to"] => ({ node: n, port: "picture" });
  const sPic = links.find((l) => l.to.node === container && l.to.port === "picture")?.from ?? { node: INPUT_ID, port: "picture" as const };
  const sKey = links.find((l) => l.to.node === container && l.to.port === "key")?.from;
  const innerRef = (from: NodeLink["from"]): NodeLink["from"] | undefined => {
    if (from.node === INPUT_ID) return from.port === "picture" ? sPic : from.port === "key" ? sKey : undefined;
    if (from.node === OUTPUT_ID) return undefined;
    const to = ids.get(from.node);
    return to === undefined ? undefined : { node: to, port: from.port };
  };
  const feeding = (port: NodeLink["to"]): NodeLink["from"] | undefined => {
    const link = inner.links.find((l) => l.to.node === port.node && l.to.port === port.port);
    return link ? innerRef(link.from) : undefined;
  };
  const result = feeding(picture(OUTPUT_ID)) ?? sPic;
  const inert = node.bypass || inner.links.some((l) => l.to.node === OUTPUT_ID && l.to.port === "picture" && l.from.node === INPUT_ID && l.from.port === "picture");
  const extra: NodeLink[] = [];
  let strength: [number, number] | null = null;
  let pictureOut = sPic;
  let keyOut = sKey;
  if (!inert) {
    keyOut = feeding({ node: OUTPUT_ID, port: "key" }) ?? sKey;
    if (node.strength < 1) {
      const pass = ++next;
      const layer = ++next;
      items.push({ kind: "parallel", id: pass, name: "Pass", bypass: false, pos: [right + 1, at[1]] });
      items.push({ kind: "layer", id: layer, name: "Strength", bypass: false, pos: [right + 2, at[1]], mode: "normal", opacity: node.strength });
      extra.push({ from: result, to: { node: pass, port: "picture.1" } });
      extra.push({ from: sPic, to: { node: layer, port: "picture.1" } });
      extra.push({ from: { node: pass, port: "picture" }, to: { node: layer, port: "picture.2" } });
      strength = [layer, pass];
      pictureOut = { node: layer, port: "picture" };
    } else {
      pictureOut = result;
    }
  } else {
    pictureOut = sPic;
  }
  const out: NodeLink[] = [];
  for (const l of links) {
    if (l.to.node === container) continue;
    if (l.from.node === container) {
      const from = l.from.port === "picture" ? pictureOut : l.from.port === "key" ? keyOut : undefined;
      if (from) out.push({ from, to: l.to });
    } else out.push(l);
  }
  for (const l of inner.links) {
    const to = typeof l.to.node === "number" ? ids.get(l.to.node) : undefined;
    const from = innerRef(l.from);
    if (to !== undefined && from) out.push({ from, to: { node: to, port: l.to.port } });
  }
  out.push(...extra);
  const numbered = items.filter((i) => i.kind !== "input" && i.kind !== "output").length;
  if (numbered > MAX_NODES) throw new Error(UNGROUP_TEXT.tooManyNodes);
  const after: DevelopSettings = { nodes: { items: inCanonicalOrder(items), links: out } };
  const diff = diffGraph(settings, after);
  return {
    settings: after,
    patch: diff?.after ?? {},
    nodes: order.map((item) => ({ inner: item.id as number, node: ids.get(item.id as number) as number })),
    strength,
  };
}
