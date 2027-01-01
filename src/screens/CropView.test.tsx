import { act, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { MockInstance } from "vitest";
import type { Api } from "../api";
import type { Crop } from "../api/types";
import { openPhotos, renderApp } from "../test/harness";
import type { Harness } from "../test/harness";
import { runMenuAction } from "../state/menu";
import { inputPatch } from "../state/settingsGraph";

// The open Crop panel changes what is shown, never what is stored (`docs/11-ui.md` §Crop): the panel tells the view what to draw
// (`viewport_set_crop`) and stores once, with Done.

let h: Harness | undefined;
afterEach(() => {
  h?.unmount();
  h = undefined;
});

let views: MockInstance<Api["viewportSetCrop"]>;
let updates: MockInstance<Api["updateSettings"]>;
/** The mock's own `updateSettings`, from before the spy. */
let answerUpdate: Api["updateSettings"];

const CROPPED: Crop = { rect: { x: 0.2, y: 0.1, width: 0.5, height: 0.5 }, angle_deg: 0, aspect: "original" };
const STRAIGHTENED: Crop = { rect: { x: 0.3, y: 0.3, width: 0.4, height: 0.4 }, angle_deg: 3, aspect: "original" };
const CORRECTED: Crop = { ...CROPPED, perspective: { vertical_deg: 8, horizontal_deg: 0, amount: 100, aspect: 0, lines: [] } };
const STORED: Array<[string, Crop | null, number]> = [
  ["the whole photo", null, 0],
  ["a cropped photo", CROPPED, 0],
  ["a straightened photo", STRAIGHTENED, 0],
  ["a turned, cropped photo", CROPPED, 90],
  ["a corrected photo", CORRECTED, 0],
];

/** A photo with this crop, in an album that has no unsaved changes; one step to undo and one to redo. */
async function setup(crop: Crop | null = CROPPED, orientation = 0): Promise<void> {
  h = renderApp({ current: 3, picked: [2, 3, 4] });
  await openPhotos(h);
  await act(async () => {
    await h!.store.update(inputPatch({ crop, orientation: orientation as 0 }));
    await h!.store.update(inputPatch({ light_source: "tungsten" }));
    await h!.store.update(inputPatch({ light_source: "auto" }));
    await h!.store.undo();
    await h!.store.saveAlbum(true);
  });
  await waitFor(() => expect(h!.store.albumState()?.edited).toBe(false));
  views = vi.spyOn(h.api, "viewportSetCrop");
  answerUpdate = h.api.updateSettings;
  updates = vi.spyOn(h.api, "updateSettings");
}

const input = () => h!.store.currentSettings()!.values.input;
const view = () => views.mock.calls.at(-1)?.[1];
const panel = () => screen.getByRole("complementary", { name: "Crop" });
const stored = () => ({
  settings: h!.store.currentSettings()!.settings,
  undo: h!.store.getState().canUndo,
  redo: h!.store.getState().canRedo,
  edited: h!.store.albumState()?.edited,
});

async function startCrop(): Promise<void> {
  await h!.user.click(screen.getByRole("button", { name: "Crop" }));
  await screen.findByRole("complementary", { name: "Crop" });
}
async function press(name: RegExp): Promise<void> {
  await h!.user.click(within(panel()).getByRole("button", { name }));
}
async function closed(): Promise<void> {
  await screen.findByRole("complementary", { name: "Tools" });
  await act(() => h!.api.flush());
}
const rotate = async (): Promise<void> => press(/Rotate 90°/);

describe("looking changes nothing", () => {
  it.each(STORED)("opening and cancelling on %s", async (_, crop, orientation) => {
    await setup(crop, orientation);
    const before = stored();
    expect([before.undo, before.redo, before.edited]).toEqual([true, true, false]);
    await startCrop();
    // The view is asked at once for the whole photo as the stored crop has it.
    expect(views.mock.calls[0]).toEqual([h!.store.currentPhoto()!.id, { angle_deg: crop?.angle_deg ?? 0, orientation, perspective: crop?.perspective ?? null }]);
    expect(stored()).toEqual(before);
    await press(/^Cancel/);
    await closed();
    expect(view()).toBeNull();
    expect(updates).not.toHaveBeenCalled();
    expect(stored()).toEqual(before);
  });

  it("changes in the panel are the view's alone, and Cancel leaves no trace", async () => {
    await setup();
    const before = stored();
    await startCrop();
    await rotate();
    expect(view()).toMatchObject({ orientation: 90 });
    await h!.user.click(within(panel()).getByRole("button", { name: "Reset" }));
    expect(view()).toEqual({ angle_deg: 0, orientation: 0, perspective: null });
    await rotate();
    expect(stored()).toEqual(before);
    await press(/^Cancel/);
    await closed();
    expect(updates).not.toHaveBeenCalled();
    expect(stored()).toEqual(before);
  });

  it("an album saved while the panel is open holds the stored crop", async () => {
    await setup();
    await startCrop();
    await rotate();
    await act(async () => void (await h!.store.saveAlbum(false)));
    const path = h!.store.albumState()!.path;
    await press(/^Cancel/);
    await closed();
    await act(async () => {
      await h!.store.closeSession();
      await h!.store.openAlbum(path);
      await h!.api.flush();
    });
    await waitFor(() => expect(h!.store.currentSettings()).toBeTruthy());
    expect([input().crop, input().orientation]).toEqual([CROPPED, 0]);
  });
});

describe("Done", () => {
  it.each(STORED)("without a change on %s is no step and no edit", async (_, crop, orientation) => {
    await setup(crop, orientation);
    const before = stored();
    await startCrop();
    await press(/^Done/);
    await closed();
    // A crop that the panel shows as it is stored is sent as it is stored.
    expect(stored()).toEqual(before);
    expect(view()).toBeNull();
  });

  it("stores once, as one step, and ends the view only when the core has answered", async () => {
    await setup();
    await startCrop();
    await rotate();
    const order: string[] = [];
    views.mockClear();
    let answer = (): void => {};
    updates.mockImplementationOnce(async (id, patch) => {
      await new Promise<void>((resolve) => (answer = resolve));
      order.push("stored");
      return answerUpdate(id, patch);
    });
    views.mockImplementation(async (_, crop) => void order.push(crop === null ? "view ended" : "view"));
    await press(/^Done/);
    // Still open, still showing the draft.
    expect(panel()).toBeInTheDocument();
    expect(order).toEqual([]);
    // A second Done or a Cancel meanwhile does nothing.
    await h!.user.keyboard("{Escape}");
    expect(panel()).toBeInTheDocument();
    await act(async () => answer());
    await closed();
    expect(updates).toHaveBeenCalledTimes(1);
    expect(order).toEqual(["stored", "view ended"]);
    expect(input().orientation).toBe(90);
    await act(async () => void (await h!.store.undo()));
    expect([input().crop, input().orientation]).toEqual([CROPPED, 0]);
  });

  it("that the core refuses keeps the panel open with its draft", async () => {
    await setup();
    await startCrop();
    await rotate();
    h!.api.failNext("updateSettings", { scope: "render", message: "The photo couldn't be drawn. Try the change again." });
    await press(/^Done/);
    await act(() => h!.api.flush());
    expect(panel()).toBeInTheDocument();
    expect(view()).toMatchObject({ orientation: 90 });
    expect(input().orientation).toBe(0);
    await press(/^Done/);
    await closed();
    expect(input().orientation).toBe(90);
  });

  it("says the crop is finished when Done was taken, not when the core refuses it", async () => {
    await setup();
    await startCrop();
    await rotate();
    const finish = async (): Promise<void> => {
      (document.activeElement as HTMLElement).blur();
      await h!.user.keyboard("{Enter}");
      await act(() => h!.api.flush());
    };
    h!.api.failNext("updateSettings", { scope: "render", message: "The photo couldn't be drawn. Try the change again." });
    await finish();
    expect(panel()).toBeInTheDocument();
    expect(screen.queryByText(/Crop finished/)).not.toBeInTheDocument();
    await finish();
    await closed();
    expect(await screen.findByText(/Crop finished/)).toBeInTheDocument();
  });
});

describe("while the panel is open", () => {
  it("undo and redo do nothing, from the keys and from the menu", async () => {
    await setup();
    const before = stored();
    await startCrop();
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await h!.user.keyboard("{Meta>}{Shift>}z{/Shift}{/Meta}");
    await act(async () => {
      await runMenuAction(h!.store, "undo");
      await runMenuAction(h!.store, "redo");
    });
    expect(updates).not.toHaveBeenCalled();
    expect(stored()).toEqual(before);
    await press(/^Cancel/);
    await closed();
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(updates).toHaveBeenCalled());
  });

  it("⌘E starts no export and shows none until the panel is closed", async () => {
    await setup();
    const start = vi.spyOn(h!.api, "exportStart");
    await startCrop();
    await h!.user.keyboard("{Meta>}e{/Meta}");
    expect(panel()).toBeInTheDocument();
    expect(screen.queryByRole("complementary", { name: "Export" })).toBeNull();
    expect(start).not.toHaveBeenCalled();
  });

  it.each([
    ["another photo is chosen", async () => h!.user.click(screen.getByRole("button", { name: /DSC04205/ }))],
    ["the photo is removed", async () => act(async () => void (await h!.store.removeCurrentPhoto()))],
    ["the session is closed", async () => act(async () => void (await h!.store.closeSession()))],
  ])("the view ends when %s, and nothing is stored", async (_, leave) => {
    await setup();
    await startCrop();
    await rotate();
    await leave();
    await waitFor(() => expect(view()).toBeNull());
    expect(screen.queryByRole("complementary", { name: "Crop" })).toBeNull();
    expect(updates).not.toHaveBeenCalled();
    expect(h!.store.isCropOpen()).toBe(false);
  });
});
