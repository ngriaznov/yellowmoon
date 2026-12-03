/**
 * The store's part in choosing a reference (`docs/35` §9, kept from `docs/34` §9.2, RG-12): the file chooser and the strip chooser put the reference the core
 * holds, or the sentence of a refusal, in the node's card, and clear it again. The code is generic over a node id, so a corrector stands in for the node that
 * takes the reference (AG-04, AG-10). Nothing here is a setting: the settings of the photo do not change.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "../api.mock";
import type { MockApi } from "../api.mock";
import { insertAfter } from "./graphOps";
import { cardKey, REFERENCE_TEXT } from "./reference";
import { createStore } from "./store";
import type { AppStore } from "./store";

const stops: Array<() => void> = [];
afterEach(() => {
  for (const stop of stops.splice(0)) stop();
});

/** DSC04204 current with a node (2) after Main. */
async function setup(): Promise<{ api: MockApi; store: AppStore }> {
  const api = createMockApi({ speed: Number.POSITIVE_INFINITY, current: 3 });
  const store = createStore(api, 0);
  stops.push(store.connect());
  await store.load();
  await store.openDialog("files");
  api.flush();
  await vi.waitFor(() => expect(store.getState().session?.photos.every((p) => p.status.kind === "ready")).toBe(true));
  await store.setCurrent(4);
  await vi.waitFor(() => expect(store.currentSettings()).not.toBeNull());
  const outcome = insertAfter(store.currentSettings()!.settings, 1, {});
  if (!outcome.ok) throw new Error(outcome.reason);
  await store.update(outcome.patch, true);
  return { api, store };
}

const photo = (store: AppStore): number => store.currentSettings()!.photo_id;
const card = (store: AppStore) => store.getState().references[cardKey(photo(store), 2)];

describe("choosing a reference file", () => {
  it("puts the label, the notes and the picture in the node's card, and changes no setting", async () => {
    const { api, store } = await setup();
    const before = store.currentSettings()!.settings;
    api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
    await store.chooseReferenceFile(2);
    expect(card(store)?.info).toMatchObject({ node_id: 2, label: "harbour-dusk.jpg", source: "file" });
    expect(card(store)?.error).toBeNull();
    expect(store.currentSettings()!.settings).toEqual(before);
  });

  it("does nothing when the panel is cancelled, and says why a file cannot be used, keeping the reference it had", async () => {
    const { api, store } = await setup();
    api.queueChoice("reference", null);
    await store.chooseReferenceFile(2);
    expect(card(store)).toBeUndefined();
    api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
    await store.chooseReferenceFile(2);
    api.queueChoice("reference", "~/Pictures/damaged.png");
    await store.chooseReferenceFile(2);
    expect(card(store)?.error).toBe(REFERENCE_TEXT.unreadable);
    expect(card(store)?.info?.label).toBe("harbour-dusk.jpg");
    // The next choice clears the sentence; so does dismissing it.
    api.queueChoice("reference", "~/Pictures/ridge.png");
    await store.chooseReferenceFile(2);
    expect(card(store)).toMatchObject({ error: null, info: { label: "ridge.png" } });
    store.dismissReferenceError(photo(store), 2);
    expect(card(store)?.error).toBeNull();
  });

  it("ignores a node the photo does not have", async () => {
    const { store } = await setup();
    await store.chooseReferenceFile(9);
    expect(store.getState().references).toEqual({});
  });
});

describe("choosing a photo of the strip", () => {
  it("shows the strip as a chooser until a photo is chosen, and Esc ends it", async () => {
    const { store } = await setup();
    store.startChoosingReference(2);
    expect(store.getState().choosing).toEqual({ photo: photo(store), node: 2 });
    expect(store.stopChoosingReference()).toBe(true);
    expect(store.getState().choosing).toBeNull();
    expect(store.stopChoosingReference()).toBe(false);
  });

  it("holds the photo as the reference, named by its place in the strip, and refuses the photo being graded", async () => {
    const { store } = await setup();
    const other = store.getState().session!.photos.find((p) => p.id !== photo(store))!;
    store.startChoosingReference(2);
    await store.chooseReferencePhoto(other.id);
    expect(store.getState().choosing).toBeNull();
    expect(card(store)?.info).toMatchObject({ source: "photo", node_id: 2 });
    expect(card(store)?.info?.label).toMatch(/^Photo \d+ of \d+$/);
    store.startChoosingReference(2);
    await store.chooseReferencePhoto(photo(store));
    expect(card(store)?.error).toBe(REFERENCE_TEXT.samePhoto);
  });

  it("lets go of the reference", async () => {
    const { api, store } = await setup();
    api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
    await store.chooseReferenceFile(2);
    await store.clearReference(2);
    expect(card(store)).toMatchObject({ info: null, error: null });
  });
});
