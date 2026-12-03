/**
 * The store as the panel inside a Reference Grade sees it (`docs/35` §4.3, §11): the same store, with three differences.
 *
 * - `update` wraps the patch of the inner graph as a patch of the container (`wrapInner`), so each change is one ordinary undo step.
 * - `currentSettings` and `getState().settings` give the inner graph and the inner nodes' values for the photo on screen, so a control that
 *   looks a node up by the id it was given finds it.
 * - While `locked()` is true (the grade runs) `update` sends nothing.
 * - The tools that ask the core about a node by its id (Pick colour, the Object and Brush masks, histograms at a node) have no inner id in
 *   the core's commands yet; they say so and do nothing, rather than act on a node of the photo that has the same number.
 */
import type { PhotoId } from "../api/types";
import type { ResolvedSettings } from "../api/types";
import { innerSettings, wrapInner } from "./scope";
import type { AgentGradeItem } from "./settingsGraph";
import type { AppState, AppStore } from "./store";

/** What a tool says that cannot reach an inner node yet. */
export const INSIDE_UNAVAILABLE = "That tool can't reach nodes inside a Reference Grade yet. Ungroup the nodes to use it.";

/** The tools of the store that name a node of the photo's graph to the core. */
const UNAVAILABLE_ASYNC = ["pickColor", "pickUniform", "pickRange", "pickDepth", "pickCentre", "focusPlane", "findObject", "clickObject", "removeLastObjectPoint", "addStroke", "addProtectStroke"] as const;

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
    watchHistogram: () => () => undefined,
    watchChromaScatter: () => () => undefined,
  };
  for (const name of UNAVAILABLE_ASYNC) {
    overrides[name] = () => {
      store.reportError({ scope: "render", message: INSIDE_UNAVAILABLE });
      return Promise.resolve(name === "pickColor" ? undefined : name === "removeLastObjectPoint" ? null : false);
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
