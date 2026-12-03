/**
 * The reference commands on the mock API (`docs/35` §9, kept from `docs/34` §9.5): a stand-in reference held per node, the errors and notes a file name asks
 * for, and the rules of the core the page relies on (the node must be in the photo, the photo cannot be its own reference). The code is generic over a node
 * id, so a corrector stands in for the node that takes the reference (AG-04). The contract with the shell is `api.test.ts` and the Rust `bindings` test.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "./api.mock";
import type { MockApi } from "./api.mock";
import type { AppError, NodeLink, SettingsPatch } from "./api/types";

const ARW = ["~/Pictures/Lisbon/DSC04201.ARW", "~/Pictures/Lisbon/DSC04202.ARW", "~/Pictures/Lisbon/DSC04203.ARW"];
const picture = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const ADD: SettingsPatch = { nodes: { "2": { kind: "corrector", name: "Match", pos: [1, 0] } }, links: [picture("input", 1), picture(1, 2), picture(2, "output")] };

let api: MockApi;
beforeEach(async () => {
  vi.useFakeTimers();
  api = createMockApi();
  await api.openPaths(ARW);
  api.flush();
  await api.updateSettings(1, ADD);
});
afterEach(() => {
  api.reset();
  vi.useRealTimers();
});

const rejection = async (promise: Promise<unknown>): Promise<AppError> => {
  try {
    await promise;
  } catch (error) {
    return error as AppError;
  }
  throw new Error("expected a rejection");
};

describe("choosing a reference", () => {
  it("holds a file for the node and answers its label, notes and a picture; the settings do not name it", async () => {
    api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
    const info = await api.referenceChooseFile(1, 2);
    expect(info).toMatchObject({ photo_id: 1, node_id: 2, label: "harbour-dusk.jpg", source: "file", notes: [], grey: false });
    expect(info?.thumbnail.startsWith("data:image/svg+xml")).toBe(true);
    expect(JSON.stringify((await api.getSettings(1)).settings)).not.toContain("harbour");
  });

  it("answers null when the panel is cancelled, and a name asks for notes", async () => {
    api.queueChoice("reference", null);
    expect(await api.referenceChooseFile(1, 2)).toBeNull();
    api.queueChoice("reference", "~/Pictures/bars-profile-grey.png");
    const info = await api.referenceChooseFile(1, 2);
    expect(info?.notes).toEqual([
      "Black bars were removed from the reference.",
      "The picture's colour profile couldn't be read, so it is taken as sRGB.",
      "This picture has no colour. The photo will be matched in black and white.",
    ]);
    expect(info?.grey).toBe(true);
  });

  it.each([
    ["damaged.png", "This file can't be read. It may be damaged. Choose another picture."],
    ["photo.HEIC", "Yellowmoon reads JPEG, PNG and TIFF pictures. Save this one as one of those, then choose it again."],
    ["tiny.png", "This picture is too small to match. Use one that is at least 256 pixels on its short side."],
    ["empty.png", "There's no picture inside the black bars. Choose another picture."],
  ])("refuses %s with the core's sentence", async (file, message) => {
    api.queueChoice("reference", `~/Pictures/${file}`);
    expect(await rejection(api.referenceChooseFile(1, 2))).toEqual({ scope: "render", message });
  });

  it("refuses a node the photo does not have", async () => {
    expect((await rejection(api.referenceChooseFile(1, 9))).message).toBe("Node 9 is not in this photo.");
    expect((await rejection(api.referenceChoosePhoto(1, 9, 2, "Photo 2 of 3"))).message).toBe("Node 9 is not in this photo.");
  });

  it("takes a photo of the strip but not the photo itself", async () => {
    expect(await api.referenceChoosePhoto(1, 2, 2, "Photo 2 of 3")).toMatchObject({ label: "Photo 2 of 3", source: "photo" });
    expect(await rejection(api.referenceChoosePhoto(1, 2, 1, "Photo 1 of 3"))).toEqual({ scope: "render", message: "That's the photo you're grading. Choose another." });
  });

  it("lets go of a reference: the node's settings are not touched", async () => {
    api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
    await api.referenceChooseFile(1, 2);
    const before = await api.getSettings(1);
    await api.clearReference(1, 2);
    expect(await api.getSettings(1)).toEqual(before);
  });
});
