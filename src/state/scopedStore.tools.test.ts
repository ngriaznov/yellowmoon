/**
 * The tools that name a node to the core, inside a Reference Grade (`docs/35` §4.3, §16 decision 65, AG-05b), against the mock: each one reads and writes the
 * inner graph through the container, names the container and the inner node (`innerId`) to the core, and never acts on the node of the photo that has the
 * same number. The view's ids are the inner ids shifted up by one (`state/scope.ts`), so inner node 1 is node 2 here.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "../api.mock";
import type { MockApi } from "../api.mock";
import type { BrushStroke, MaskItem, NodeLink, SettingsPatch } from "../api/types";
import { newMask } from "./maskRows";
import { containerOf, innerView } from "./scope";
import { scopedStore } from "./scopedStore";
import { nodeOf } from "./settingsGraph";
import type { AgentGradeItem, BlurItem, CorrectorItem } from "./settingsGraph";
import { createStore } from "./store";
import type { AppStore } from "./store";

const stops: Array<() => void> = [];
afterEach(() => {
  vi.restoreAllMocks();
  for (const stop of stops.splice(0)) stop();
  localStorage.clear();
  sessionStorage.clear();
});

const pic = (from: number | "input" | "output", to: number | "input" | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } }) as NodeLink;
const ROWS = (): MaskItem[] => [newMask("object"), newMask("color_range"), newMask("brush"), newMask("depth")];
/** Node 2 of the photo is an ordinary corrector with a row of its own, so a tool that reached for it by mistake would be seen. Container 3 holds a corrector (inner 1) and a Zoom blur (inner 2). */
const SEED: SettingsPatch = {
  nodes: {
    "2": { kind: "corrector", name: "Outside", pos: [1, 0], masks: { invert: false, items: ROWS() } },
    "3": {
      kind: "agent_grade",
      name: "Reference Grade",
      pos: [2, 0],
      graph: {
        nodes: {
          "1": { kind: "corrector", name: "Warm", pos: [0, 0], masks: { invert: false, items: ROWS() } },
          "2": { kind: "blur", name: "Zoom", type: "zoom", pos: [1, 0] },
          "3": { kind: "film", name: "Film", pos: [2, 0] },
        },
        links: [pic("input", 1), pic(1, 2), pic(2, 3), pic(3, "output")],
      },
    },
  },
  links: [pic("input", 1), pic(1, 2), pic(2, 3), pic(3, "output")],
};

async function seeded(): Promise<{ api: MockApi; store: AppStore; scoped: AppStore }> {
  const api = createMockApi({ speed: Number.POSITIVE_INFINITY, current: 3, initialSettings: { DSC04204: SEED } });
  const store = createStore(api, 0);
  stops.push(store.connect());
  await store.load();
  await store.openDialog("files");
  api.flush();
  await vi.waitFor(() => expect(store.getState().session?.photos.every((p) => p.status.kind === "ready")).toBe(true));
  await store.setCurrent((await api.sessionState()).photos[3]!.id);
  await vi.waitFor(() => expect(containerOf(store.currentSettings()?.settings, 3)).toBeDefined());
  store.setViewportRect({ x: 0, y: 0, width: 1500, height: 1000, scale: 1 });
  const scoped = scopedStore(store, 3, () => containerOf(store.currentSettings()?.settings, 3));
  return { api, store, scoped };
}

const inside = (store: AppStore): AgentGradeItem => containerOf(store.currentSettings()?.settings, 3) as AgentGradeItem;
const innerNode = (store: AppStore, inner: number): CorrectorItem => inside(store).graph!.items.find((i) => i.id === inner) as unknown as CorrectorItem;
const innerRows = (store: AppStore): MaskItem[] => innerNode(store, 1).masks.items;
const outsideRows = (store: AppStore): MaskItem[] => (nodeOf(store.currentSettings()!.settings, 2) as CorrectorItem).masks.items;
const HILL = { kind: "point", x: 0.5, y: 0.7, positive: true } as const;

describe("Pick colour inside a Reference Grade", () => {
  it("reads the colour at the inner node and puts the pin in the inner node, as one undo step", async () => {
    const { api, store, scoped } = await seeded();
    const sample = vi.spyOn(api, "sampleChroma");
    // Node 2 of the view is inner node 1: the core is asked with the container (3) and the inner id (1).
    await scoped.pickColor(20, 20, 2);
    expect(sample).toHaveBeenCalledWith(20, 20, 3, undefined, undefined, 1);
    expect(innerNode(store, 1).grade?.color_warp.pins).toHaveLength(1);
    expect((nodeOf(store.currentSettings()!.settings, 2) as CorrectorItem).grade?.color_warp.pins ?? []).toHaveLength(0);
    await store.undo();
    expect(innerNode(store, 1).grade?.color_warp.pins ?? []).toHaveLength(0);
  });

  it("the range pick reads at the node's input and sets the centre of the inner row", async () => {
    const { api, store, scoped } = await seeded();
    const sample = vi.spyOn(api, "sampleChroma");
    await scoped.pickRange(20, 20, 2, 1);
    expect(sample).toHaveBeenCalledWith(20, 20, 3, "node_input", undefined, 1);
    const row = innerRows(store)[1] as Extract<MaskItem, { kind: "color_range" }>;
    expect(row.center).not.toEqual([0, 0]);
    expect((outsideRows(store)[1] as Extract<MaskItem, { kind: "color_range" }>).center).toEqual([0, 0]);
  });

  it("is refused with the core's sentence for a node the container does not have, and changes nothing", async () => {
    const { store, scoped } = await seeded();
    const before = JSON.stringify(store.currentSettings()?.settings);
    await scoped.pickColor(20, 20, 9);
    expect(store.getState().error?.message).toBe("That node is not inside this Reference Grade.");
    expect(JSON.stringify(store.currentSettings()?.settings)).toBe(before);
  });
});

describe("the Object tool inside a Reference Grade", () => {
  it("asks for the inner row and writes the found points into it, as one patch of the container", async () => {
    const { api, store, scoped } = await seeded();
    const find = vi.spyOn(api, "maskFind");
    const sent = vi.spyOn(api, "updateSettings");
    expect(await scoped.findObject(2, 0, HILL)).toBe(true);
    // The container (3), the inner id (1) as the last argument, the row.
    expect(find).toHaveBeenCalledWith(expect.anything(), 3, 0, HILL, 1);
    expect(sent).toHaveBeenCalledTimes(1);
    expect(sent.mock.calls[0]![1]).toEqual({ nodes: { "3": { graph: { nodes: { "1": { masks: { edit: { "0": { points: [[0.5, 0.7, true]], box: null } } } } } } } } });
    expect((innerRows(store)[0] as Extract<MaskItem, { kind: "object" }>).points).toEqual([[0.5, 0.7, true]]);
    expect((outsideRows(store)[0] as Extract<MaskItem, { kind: "object" }>).points).toEqual([]);
    // Taking the last point back is the same road.
    expect(await scoped.removeLastObjectPoint(2, 0)).toBe(0);
    expect((innerRows(store)[0] as Extract<MaskItem, { kind: "object" }>).points).toEqual([]);
    await store.undo();
    expect((innerRows(store)[0] as Extract<MaskItem, { kind: "object" }>).points).toEqual([[0.5, 0.7, true]]);
  });

  it("a click on the photo is mapped and sent the same way", async () => {
    const { api, store, scoped } = await seeded();
    const find = vi.spyOn(api, "maskFind");
    await scoped.clickObject(2, 0, "add", false, [750, 700]);
    expect(find.mock.calls[0]!.slice(1, 3)).toEqual([3, 0]);
    expect(find.mock.calls[0]![4]).toBe(1);
    expect(innerRows(store)[0]).toMatchObject({ kind: "object" });
  });
});

describe("the Brush, the depth tools and Pick centre inside a Reference Grade", () => {
  const stroke: BrushStroke = { size: 0.03, hardness: 0.5, erase: false, points: [[0.2, 0.2], [0.2, 0.9]] };

  it("a stroke is appended to the inner row", async () => {
    const { store, scoped } = await seeded();
    expect(await scoped.addStroke(2, 2, stroke)).toBe(true);
    expect((innerRows(store)[2] as Extract<MaskItem, { kind: "brush" }>).strokes).toEqual([stroke]);
    expect((outsideRows(store)[2] as Extract<MaskItem, { kind: "brush" }>).strokes).toEqual([]);
    await store.undo();
    expect((innerRows(store)[2] as Extract<MaskItem, { kind: "brush" }>).strokes).toEqual([]);
  });

  it("Pick depth and Focus plane write the inner Depth row", async () => {
    const { store, scoped } = await seeded();
    const far = (rows: MaskItem[]): number => (rows[3] as Extract<MaskItem, { kind: "depth" }>).far;
    const was = far(innerRows(store));
    await scoped.pickDepth(750, 700, 2, 3);
    expect(far(innerRows(store))).not.toBe(was);
    expect(far(outsideRows(store))).toBe(was);
    await scoped.focusPlane(2, 3);
    expect(far(outsideRows(store))).toBe(was);
  });

  it("Pick centre sets the centre of the inner Zoom blur, and refuses a node that is not a Blur node", async () => {
    const { store, scoped } = await seeded();
    expect(await scoped.pickCentre(375, 250, 3)).toBe(true);
    const blur = inside(store).graph!.items.find((i) => i.id === 2) as unknown as BlurItem;
    expect(blur.zoom.center[0]).toBeCloseTo(0.25, 1);
    expect(await scoped.pickCentre(375, 250, 2)).toBe(false);
  });
});

describe("the stock tiles and the histograms inside a Reference Grade", () => {
  it("name the container and the inner node, and keep the inner node's tiles apart from the photo's", async () => {
    const { api, store, scoped } = await seeded();
    const tile = vi.spyOn(api, "filmTile");
    await scoped.filmTile(store.currentPhoto()!.id, 4, "kodak_ektar_100", "k");
    expect(tile).toHaveBeenCalledWith(store.currentPhoto()!.id, 3, "kodak_ektar_100", 3);
  });

  it("watch an inner node's histogram and scatter by path, and the inner In and Out not at all", async () => {
    const { api, scoped } = await seeded();
    const histogram = vi.spyOn(api, "histogram");
    const scatter = vi.spyOn(api, "chromaScatter");
    const stopHistogram = scoped.watchHistogram({ readout: false, at: 2 });
    const stopScatter = scoped.watchChromaScatter({ at: 2 });
    await vi.waitFor(() => expect(histogram).toHaveBeenCalledWith(expect.anything(), 3, 1));
    await vi.waitFor(() => expect(scatter).toHaveBeenCalledWith(expect.anything(), 3, 1));
    stopHistogram();
    stopScatter();
    histogram.mockClear();
    scoped.watchHistogram({ at: "input" })();
    expect(histogram).not.toHaveBeenCalled();
  });
});

describe("while the grade runs", () => {
  it("a tool that writes sends nothing", async () => {
    const { store } = await seeded();
    const locked = scopedStore(store, 3, () => containerOf(store.currentSettings()?.settings, 3), () => true);
    const before = JSON.stringify(store.currentSettings()?.settings);
    expect(await locked.findObject(2, 0, HILL)).toBe(false);
    expect(await locked.addStroke(2, 2, { size: 0.03, hardness: 0.5, erase: false, points: [[0.2, 0.2]] })).toBe(false);
    await locked.pickColor(20, 20, 2);
    expect(JSON.stringify(store.currentSettings()?.settings)).toBe(before);
    expect(innerView(inside(store)).nodes.items.length).toBeGreaterThan(2);
  });
});
