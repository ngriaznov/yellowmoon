/**
 * A handle for the end-to-end tests and for people poking at the app in a browser console: outside Tauri,
 * `window.__yellowmoon` holds the mock API the app runs on and the updater. Tests reach the very objects the
 * app uses through it; importing `/src/api.mock.ts` from a test would give a second copy whenever Vite has
 * tacked an HMR timestamp onto the app's own import.
 */
import type { MockApi } from "./api.mock";
import type { GradeRun } from "./state/gradeState";
import type { Updater } from "./updater";

/** What `window.__yellowmoon` holds. */
export interface YellowmoonHooks {
  mockApi: MockApi;
  updater: Updater;
  /** The page's store, set once the app is up: the tests drive state the mock has no road for (a grade run, `docs/35`). */
  store?: {
    setGradeRun(photo: number, node: number, run: GradeRun | null): void;
    /** What the core chose as each Heal's source, and the outline of an Object removal's hole (`docs/37` §15): the mock has no worker to say them. */
    setRemovalSources(photo: number, node: number, sources: Record<number, readonly [number, number]> | null): void;
    setRemovalHoles(photo: number, node: number, holes: Record<number, ReadonlyArray<ReadonlyArray<readonly [number, number]>>> | null): void;
  };
}

declare global {
  interface Window {
    __yellowmoon?: YellowmoonHooks;
  }
}

/** Publishes the hooks on `window`. */
export function installTestHooks(hooks: YellowmoonHooks): void {
  window.__yellowmoon = hooks;
}
