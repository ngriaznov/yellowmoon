import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "../api.mock";
import type { MenuAction } from "../api/types";
import { checkNotice, runMenuAction } from "./menu";
import { createStore } from "./store";
import { mainGradePatch } from "./settingsGraph";

/** A manual contrast or saturation (`docs/19` section 5: Auto or a value). */
const manual = (value: number) => ({ kind: "manual", value }) as const;

describe("checkNotice (Check for Updates…)", () => {
  it("says an update that was just found downloads when the cell is pressed", () => {
    expect(checkNotice({ kind: "available", version: "0.2.0" }, { phase: "available", version: "0.2.0" })).toBe(
      "Version 0.2.0 is available. It downloads when you press Update available.",
    );
  });

  it("does not point at 'Update available' while the update downloads", () => {
    expect(checkNotice({ kind: "available", version: "0.2.0" }, { phase: "downloading", version: "0.2.0", percent: 30 })).toBe("Version 0.2.0 is downloading.");
    expect(checkNotice({ kind: "available", version: "0.2.0" }, { phase: "downloading", version: "0.2.0" })).toBe("Version 0.2.0 is downloading.");
  });

  it("does not point at 'Update available' once the update is ready", () => {
    expect(checkNotice({ kind: "available", version: "0.2.0" }, { phase: "ready", version: "0.2.0" })).toBe("Version 0.2.0 is ready. Press Update ready to restart.");
  });

  it("says when there is nothing new, and when the check failed", () => {
    expect(checkNotice({ kind: "up_to_date" }, { phase: "idle" })).toBe("Yellowmoon is up to date.");
    expect(checkNotice({ kind: "error", message: "offline" }, { phase: "error", message: "offline" })).toBe(
      "Yellowmoon couldn't check for updates. Check your internet connection and try again.",
    );
  });
});

describe("the Edit menu's settings items", () => {
  const stops: Array<() => void> = [];
  afterEach(() => {
    for (const stop of stops.splice(0)) stop();
  });

  it("copy, paste and paste to picked do what the buttons and the keys do", async () => {
    const api = createMockApi({ speed: Number.POSITIVE_INFINITY });
    const store = createStore(api, 0);
    stops.push(store.connect());
    await store.load();
    await store.openDialog("files");
    api.flush();
    await vi.waitFor(() => expect(store.getState().session?.photos.every((p) => p.status.kind === "ready")).toBe(true));
    await store.openPhotos();
    await vi.waitFor(() => expect(store.currentSettings()).not.toBeNull());
    await store.update(mainGradePatch({ contrast: manual(30) }));
    const copy = vi.spyOn(store, "copySettings");
    const paste = vi.spyOn(store, "pasteSettings");

    await runMenuAction(store, "copy_settings");
    expect(copy).toHaveBeenCalledTimes(1);
    expect(store.getState().copied?.source).toBe("DSC04201");
    await runMenuAction(store, "paste_settings");
    expect(paste).toHaveBeenLastCalledWith("this");
    await runMenuAction(store, "paste_settings_to_picked");
    expect(paste).toHaveBeenLastCalledWith("picked");
    // Nobody is picked.
    expect(store.getState().notice).toBe("No photos are picked.");
  });

  it("arrive from the shell as menu_action events", async () => {
    const api = createMockApi({ speed: Number.POSITIVE_INFINITY });
    const store = createStore(api, 0);
    const handler = vi.fn();
    store.menuHandler = handler;
    stops.push(store.connect());
    for (const action of ["copy_settings", "paste_settings", "paste_settings_to_picked"] as const) {
      api.emitEvent("menu_action", { action });
      expect(handler).toHaveBeenLastCalledWith(action, undefined);
    }
  });
});

describe("the View menu's Nodes item", () => {
  it("asks the Photos screen to toggle the node view, unless a dialog is open or no screen listens", async () => {
    const store = createStore(createMockApi({ speed: Number.POSITIVE_INFINITY }), 0);
    // No Photos screen: nothing happens, and nothing throws.
    await runMenuAction(store, "nodes");
    const command = vi.fn(() => true);
    store.shortcutCommand = command;
    await runMenuAction(store, "nodes");
    expect(command).toHaveBeenCalledTimes(1);
    store.openOverlay("preferences");
    await runMenuAction(store, "nodes");
    expect(command).toHaveBeenCalledTimes(1);
  });
});

describe("the menu items of the single keys (docs/28 A-P11)", () => {
  const ITEMS: [MenuAction, { action: string; look?: number }][] = [
    ["crop", { action: "crop" }],
    ["auto_crop", { action: "auto-crop" }],
    ["draw_lines", { action: "draw-lines" }],
    ["pick_white", { action: "pick-white" }],
    ["remove_photo", { action: "remove-photo" }],
    ["bypass_node", { action: "bypass-node" }],
    ["mask_view", { action: "mask-view" }],
    ["look_1", { action: "pick-look", look: 1 }],
    ["look_5", { action: "pick-look", look: 5 }],
    ["look_9", { action: "pick-look", look: 9 }],
  ];

  it.each(ITEMS)("%s runs the key's own handler, whatever the switch says, and not under a dialog", async (item, shortcut) => {
    const store = createStore(createMockApi({ speed: Number.POSITIVE_INFINITY }), 0);
    await store.setPreferences({ single_key_shortcuts: false });
    const command = vi.fn(() => true);
    store.shortcutCommand = command;
    await runMenuAction(store, item);
    expect(command).toHaveBeenCalledExactlyOnceWith(shortcut);
    store.openOverlay("preferences");
    await runMenuAction(store, item);
    expect(command).toHaveBeenCalledTimes(1);
  });

  it("do nothing, and throw nothing, with no Photos screen", async () => {
    const store = createStore(createMockApi({ speed: Number.POSITIVE_INFINITY }), 0);
    for (const [item] of ITEMS) await runMenuAction(store, item);
  });
});

describe("the Looks menu's preset items and File › Save (docs/30 section 8, docs/31 section 7)", () => {
  const stops: Array<() => void> = [];
  afterEach(() => {
    for (const stop of stops.splice(0)) stop();
  });

  async function onPhotos(options: Parameters<typeof createMockApi>[0] = {}) {
    const api = createMockApi({ speed: Number.POSITIVE_INFINITY, presets: 14, ...options });
    const store = createStore(api, 0);
    stops.push(store.connect());
    await store.load();
    await store.openDialog("files");
    api.flush();
    await store.openPhotos();
    await vi.waitFor(() => expect(store.currentSettings()).not.toBeNull());
    return { api, store };
  }

  it("Save Preset opens the dialog, and not while another dialog is open", async () => {
    const { store } = await onPhotos();
    await runMenuAction(store, "save_preset");
    expect(store.getState().presetDialog?.kind).toBe("save");
    store.closeOverlay();
    store.openOverlay("about");
    await runMenuAction(store, "save_preset");
    expect(store.getState().presetDialog).toBeNull();
  });

  it("Apply Preset applies the named preset to the card's Apply to, and does nothing without a name", async () => {
    const { api, store } = await onPhotos();
    const spy = vi.spyOn(api, "presetApply");
    await runMenuAction(store, "apply_preset");
    expect(spy).not.toHaveBeenCalled();
    await runMenuAction(store, "apply_preset", "Cool morning");
    expect(spy).toHaveBeenCalledWith("Cool morning", [store.currentPhoto()!.id]);
    // The shell's event carries the name (`MenuActionEvent.preset`); `App`'s bridge hands both on.
    store.menuHandler = (action, preset) => void runMenuAction(store, action, preset);
    api.emitEvent("menu_action", { action: "apply_preset", preset: "Warm evening" });
    await vi.waitFor(() => expect(spy).toHaveBeenCalledWith("Warm evening", [store.currentPhoto()!.id]));
  });

  it("Import Presets… and New Preset from Exported Photo… use the system panels", async () => {
    const { api, store } = await onPhotos();
    const imports = vi.spyOn(api, "presetsImportDialog");
    await runMenuAction(store, "import_presets");
    expect(imports).toHaveBeenCalled();
    api.queueChoice("exported", null);
    await runMenuAction(store, "new_preset_from_export");
    expect(store.getState().presetDialog).toBeNull();
    api.queueChoice("exported", "/x/DSC04204.jpg");
    await runMenuAction(store, "new_preset_from_export");
    expect(store.getState().presetDialog).toMatchObject({ kind: "save", source: { kind: "file", path: "/x/DSC04204.jpg" } });
  });

  it("Save and Save As… write the album (Save asks where the first time)", async () => {
    const { api, store } = await onPhotos();
    const spy = vi.spyOn(api, "albumSave");
    await runMenuAction(store, "save");
    expect(spy).toHaveBeenLastCalledWith(false);
    expect(store.getState().notice).toMatch(/^Saved the album /);
    await runMenuAction(store, "save_as");
    expect(spy).toHaveBeenLastCalledWith(true);
  });
});
