/**
 * The store's part in Show spots (`docs/37` §2.6): view state kept with a Threshold, sent to the core as `{ node, style: "spots", spots }` for the Removal node on
 * show, exclusive with the mask views, and ended by the node, the photo, the Before view and Esc.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "../api.mock";
import type { MockApi } from "../api.mock";
import type { MaskView } from "../api/types";
import { createStore } from "./store";
import type { AppStore } from "./store";

const stops: Array<() => void> = [];
afterEach(() => {
  for (const stop of stops.splice(0)) stop();
});

async function opened(): Promise<{ api: MockApi; store: AppStore; sent: ReturnType<typeof vi.spyOn> }> {
  const api = createMockApi({ speed: Number.POSITIVE_INFINITY, current: 3 });
  const store = createStore(api, 0);
  stops.push(store.connect());
  await store.load();
  await store.openDialog("files");
  api.flush();
  await vi.waitFor(() => expect(store.getState().session?.photos.every((p) => p.status.kind === "ready")).toBe(true));
  await store.setCurrent(4);
  await vi.waitFor(() => expect(store.currentSettings()).not.toBeNull());
  const sent = vi.spyOn(api, "viewportSetMode");
  return { api, store, sent };
}

const views = (sent: ReturnType<typeof vi.spyOn>): Array<MaskView | null> => sent.mock.calls.map((c: unknown[]) => (c[1] ?? null) as MaskView | null);

describe("the store's Show spots", () => {
  it("starts off at Threshold 50 and sends nothing until a Removal node is on show", async () => {
    const { store, sent } = await opened();
    expect(store.getState().removalSpots).toEqual({ on: false, threshold: 50 });
    store.setRemovalSpots({ on: true });
    expect(views(sent)).toEqual([]);
    store.setSpotsNode(2);
    expect(views(sent)).toEqual([{ node: 2, style: "spots", spots: 50 }]);
  });

  it("sends the Threshold when it changes and nothing when it does not", async () => {
    const { store, sent } = await opened();
    store.setSpotsNode(2);
    store.setRemovalSpots({ on: true });
    store.setRemovalSpots({ threshold: 70 });
    store.setRemovalSpots({ threshold: 70 });
    store.setRemovalSpots({ on: false });
    expect(views(sent)).toEqual([
      { node: 2, style: "spots", spots: 50 },
      { node: 2, style: "spots", spots: 70 },
      null,
    ]);
    // The Threshold is kept while the view is off.
    expect(store.getState().removalSpots).toEqual({ on: false, threshold: 70 });
  });

  it("is exclusive with Show mask, the row eyes, Show depth, Show skin areas and the Relight views", async () => {
    const { store } = await opened();
    store.setMaskNode(1);
    store.setSpotsNode(2);
    store.setMaskView({ on: true });
    store.setRemovalSpots({ on: true });
    expect(store.getState().maskView.on).toBe(false);
    for (const turnOn of [
      () => store.setMaskView({ on: true }),
      () => store.setMaskEye(0),
      () => store.setShowDepth(0),
      () => store.setSkinAreas(1),
      () => store.setRelightView("surface_map"),
      () => store.setRelightView("light"),
    ]) {
      store.setRemovalSpots({ on: true });
      expect(store.getState().removalSpots.on).toBe(true);
      turnOn();
      expect(store.getState().removalSpots.on).toBe(false);
      store.setMaskEye(null);
      store.setMaskView({ on: false });
    }
    // And Show spots turns the others off.
    store.setMaskEye(0);
    store.setRemovalSpots({ on: true });
    expect(store.getState().maskEye).toBeNull();
    expect(store.getState().removalSpots.on).toBe(true);
  });

  it("ends with the node, the Before view and the photo", async () => {
    const { store, sent } = await opened();
    store.setSpotsNode(2);
    store.setRemovalSpots({ on: true });
    store.setSpotsNode(3);
    expect(store.getState().removalSpots.on).toBe(false);
    store.setRemovalSpots({ on: true });
    await store.setBefore(true);
    expect(store.getState().removalSpots.on).toBe(false);
    await store.setBefore(false);
    store.setRemovalSpots({ on: true });
    await store.setCurrent(store.getState().session?.photos[0]?.id as number);
    expect(store.getState().removalSpots.on).toBe(false);
    expect(store.getState().maskShown).toBeNull();
  });
});
