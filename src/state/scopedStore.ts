/**
 * The store as the panel inside a Reference Grade sees it (`docs/35` §4.3, §11): the same store, with these differences.
 *
 * - `update` wraps the patch of the inner graph as a patch of the container (`wrapInner`), so each change is one ordinary undo step.
 * - `currentSettings` and `getState().settings` give the inner graph and the inner nodes' values for the photo on screen, so a control that
 *   looks a node up by the id it was given finds it.
 * - While `locked()` is true (the grade runs) `update` sends nothing.
 * - The tools that ask the core about a node by its id (Pick colour, the range, depth and centre picks, Focus plane, the Object and Brush tools,
 *   the stock tiles and the histogram at a node) name the container and the inner node (`innerId`) to the core, and read and write the inner
 *   graph through the container (AG-05b, `docs/35` §16 decision 65). Nothing is refused any more: inside, a tool acts on the node it was
 *   given, never on the node of the photo that has the same number.
 */
import type { NodeId, PhotoId } from "../api/types";
import type { ResolvedSettings } from "../api/types";
import { innerSettings, wrapInner } from "./scope";
import type { AgentGradeItem } from "./settingsGraph";
import type { AppState, AppStore } from "./store";

/** The tools of the store that name a node of the photo's graph to the core, with the place of their `within` argument (the container's id, last). */
const WITHIN_AT = {
  pickColor: 3,
  pickUniform: 3,
  pickRange: 4,
  pickDepth: 4,
  pickCentre: 3,
  pickLight: 4,
  focusPlane: 2,
  findObject: 4,
  clickObject: 6,
  removeLastObjectPoint: 3,
  addStroke: 4,
  addProtectStroke: 3,
  filmTile: 4,
  forgetFilmTile: 5,
} as const;

/** What a tool that writes answers while the grade runs and the inside is read only (`docs/35` §4.3): nothing is sent, as `update` sends nothing. */
const LOCKED_ANSWER: Partial<Record<keyof typeof WITHIN_AT, unknown>> = {
  pickColor: undefined,
  pickUniform: false,
  pickRange: undefined,
  pickDepth: undefined,
  pickCentre: false,
  pickLight: false,
  focusPlane: undefined,
  findObject: false,
  clickObject: false,
  removeLastObjectPoint: null,
  addStroke: false,
  addProtectStroke: false,
};

/**
 * The store for the inside of `container` of photo `photoId`. `container` is read through `container()` so the answer follows the settings
 * (an undo can change what is inside).
 */
export function scopedStore(store: AppStore, containerId: number, container: () => AgentGradeItem | undefined, locked: () => boolean = () => false): AppStore {
  let lastRs: ResolvedSettings | undefined;
  let lastContainer: AgentGradeItem | undefined;
  let lastView: ResolvedSettings | undefined;
  const viewOf = (rs: ResolvedSettings | null | undefined): ResolvedSettings | null => {
    const item = container();
    if (!rs || !item) return rs ?? null;
    if (rs === lastRs && item === lastContainer && lastView) return lastView;
    lastRs = rs;
    lastContainer = item;
    lastView = innerSettings(rs, item);
    return lastView;
  };
  const overrides: Record<string, unknown> = {
    // While the grade runs the inside takes no edit (`docs/35` §4.3): the controls are off too, this is the last guard.
    update: (patch: Parameters<AppStore["update"]>[0], final?: boolean, photoId?: PhotoId | null) =>
      locked() ? Promise.resolve() : store.update(wrapInner(containerId, patch), final, photoId ?? store.currentPhoto()?.id ?? null),
    currentSettings: () => viewOf(store.currentSettings()),
    getState: (): AppState => {
      const state = store.getState();
      const id = store.currentPhoto()?.id;
      const rs = id === undefined ? undefined : state.settings[id];
      const view = viewOf(rs);
      return id === undefined || !rs || !view || view === rs ? state : { ...state, settings: { ...state.settings, [id]: view } };
    },
    // The histogram and the scatter at an inner node: `at` is the node's id in the view; the inner In and Out have none to watch.
    watchHistogram: (options: { readout?: boolean; at?: NodeId } = {}) => (typeof options.at === "number" ? store.watchHistogram({ ...options, within: containerId }) : () => undefined),
    watchChromaScatter: (options: { at?: NodeId } = {}) => (typeof options.at === "number" ? store.watchChromaScatter({ ...options, within: containerId }) : () => undefined),
    within: containerId,
  };
  // A tool takes the container's id as its last argument; the ones with an optional photo before it get `undefined` there, which is their default.
  for (const [name, place] of Object.entries(WITHIN_AT)) {
    overrides[name] = (...args: unknown[]) => {
      if (name in LOCKED_ANSWER && locked()) return Promise.resolve(LOCKED_ANSWER[name as keyof typeof WITHIN_AT]);
      const call = Reflect.get(store, name) as (...a: unknown[]) => unknown;
      const given = args.slice(0, place);
      while (given.length < place) given.push(undefined);
      return Reflect.apply(call, store, [...given, containerId]);
    };
  }
  return new Proxy(store, {
    get(target, prop) {
      if (typeof prop === "string" && prop in overrides) return overrides[prop];
      const value = Reflect.get(target, prop, target) as unknown;
      return typeof value === "function" ? (value as (...a: unknown[]) => unknown).bind(target) : value;
    },
    set(target, prop, value) {
      return Reflect.set(target, prop, value, target);
    },
  });
}
