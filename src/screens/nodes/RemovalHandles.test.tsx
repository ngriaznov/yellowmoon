/**
 * The Object Removal node on the photo (`docs/37` §2.2, §2.3, §2.5; OR-17): the Spot tool (a click, a drag to size, the halo round the cursor), the Removal Brush (a
 * stroke joins the selected Brush removal, a new removal when none is selected or with ⇧), the Object click (`mask_find` on the removal, nothing found, one undo
 * step), the outlines of the holes, the selected removal's handles, the Heal's source outline joined by a line and its drag (one undo step, a manual source), Refresh
 * and Reset source from the photo, Esc, and the keys on a handle. The screen runs on the mock, as in a browser; the photo cell is 600 × 400 and the photo (3:2)
 * fills it: a place in the cell is x / 600, y / 400 in the photo frame, and a long edge is 600 px.
 */
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MockOptions } from "../../api.mock";
import type { MaskFindResult, NodeLink, Removal, SettingsPatch } from "../../api/types";
import { newRemovalRow } from "../../state/removalUi";
import { nodeOf } from "../../state/settingsGraph";
import type { RemovalItem } from "../../state/settingsGraph";
import { openPhotos, openTab, renderApp, tools } from "../../test/harness";
import type { Harness, UpdateSpy } from "../../test/harness";
import { mockRect } from "../../test/raf";

let h: Harness | undefined;
let windowHeight = window.innerHeight;
beforeEach(() => {
  windowHeight = window.innerHeight;
  Object.defineProperty(window, "innerHeight", { value: 900, configurable: true, writable: true });
});
afterEach(() => {
  h?.unmount();
  h = undefined;
  Object.defineProperty(window, "innerHeight", { value: windowHeight, configurable: true, writable: true });
});

const picture = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const spot = (id: number, center: [number, number] = [0.3, 0.2], extra: Partial<Removal> = {}, radius = 0.004): Removal => ({
  ...newRemovalRow({ kind: "spot", center, radius, grow: 0 }, id),
  ...extra,
});
const stroke = (points: Array<[number, number]>, size = 0.008) => ({ size, hardness: 0.5, erase: false, points });
const brushRemoval = (id: number): Removal => newRemovalRow({ kind: "brush", strokes: [stroke([[0.1, 0.1], [0.4, 0.1]])], grow: 0, refine: 0 }, id);
const objectRemoval = (id: number, points: Array<[number, number, boolean]> = []): Removal => newRemovalRow({ kind: "object", points, box: null, grow: 0.2, refine: 0.5 }, id);

/** Main, then an Object Removal node (2), then the Output. */
const WITH_REMOVAL = (removals: Removal[]): SettingsPatch => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

async function setup(removals: Removal[] = [], options: MockOptions = {}): Promise<UpdateSpy> {
  h = renderApp({ current: 3, picked: [2, 3, 4], initialSettings: { DSC04204: WITH_REMOVAL(removals) }, ...options });
  await openPhotos(h);
  await openTab(h, "Light");
  await h.user.keyboard("n");
  await waitFor(() => expect(screen.getByRole("button", { name: "Nodes" })).toHaveAttribute("aria-pressed", "true"));
  fireEvent.click(screen.getByRole("button", { name: /^Node 2, Object Removal/ }));
  await waitFor(() => expect(screen.getByRole("button", { name: /^Node 2, Object Removal/ })).toHaveAttribute("aria-pressed", "true"));
  const cell = document.querySelector<HTMLElement>("[data-viewport]")!;
  mockRect(cell, { left: 0, top: 0, width: 600, height: 400 });
  await h.api.viewportSetRect({ x: 0, y: 0, width: 600, height: 400, scale: 1 });
  await act(async () => {
    fireEvent(window, new Event("resize"));
  });
  await waitFor(() => expect(layer()).not.toBeNull());
  return vi.spyOn(h.api, "updateSettings");
}

const patches = (spy: UpdateSpy): SettingsPatch[] => spy.mock.calls.map((c) => c[1] as SettingsPatch);
const layer = (): HTMLElement | null => document.querySelector<HTMLElement>("[data-removal-handles]");
const toolLayer = (): HTMLElement => document.querySelector<HTMLElement>("[data-removal-tool]")!;
const brushLayer = (): HTMLElement => document.querySelector<HTMLElement>("[data-brush-layer]")!;
const node = (): RemovalItem => nodeOf(h!.store.currentSettings()!.settings, 2) as RemovalItem;
const photoId = (): number => h!.store.currentSettings()!.photo_id;
const outline = (id: number): HTMLElement | null => document.querySelector<HTMLElement>(`[data-removal-outline="${id}"]`);
const handle = (kind: string): HTMLElement | null => document.querySelector<HTMLElement>(`[data-removal-handle="${kind}"]`);
const card = (name: string): HTMLElement => within(tools()).getByRole("region", { name });

/** A press and a release at a place of the cell (CSS pixels), with ⌥ or ⇧ when asked. */
function click(target: HTMLElement, x: number, y: number, keys: { alt?: boolean; shift?: boolean } = {}): void {
  fireEvent.pointerDown(target, { clientX: x, clientY: y, button: 0, buttons: 1, pointerId: 1, altKey: keys.alt ?? false, shiftKey: keys.shift ?? false });
  fireEvent.pointerUp(window, { clientX: x, clientY: y, pointerId: 1 });
}
function drag(target: HTMLElement, from: [number, number], to: [number, number], keys: { alt?: boolean; shift?: boolean } = {}): void {
  fireEvent.pointerDown(target, { clientX: from[0], clientY: from[1], button: 0, buttons: 1, pointerId: 1, altKey: keys.alt ?? false, shiftKey: keys.shift ?? false });
  fireEvent.pointerMove(window, { clientX: (from[0] + to[0]) / 2, clientY: (from[1] + to[1]) / 2, pointerId: 1 });
  fireEvent.pointerMove(window, { clientX: to[0], clientY: to[1], pointerId: 1 });
  fireEvent.pointerUp(window, { clientX: to[0], clientY: to[1], pointerId: 1 });
}
const settle = async (): Promise<void> => {
  await act(async () => {
    await Promise.resolve();
  });
};
const sourcesOf = (id: number, offset: [number, number]): void => act(() => h!.store.setRemovalSources(photoId(), 2, { [id]: offset }));

describe("the Spot tool", () => {
  it("is ready on a new node: a click places a spot of 0.4 % of the long edge, selects it and is one undo step", async () => {
    const spy = await setup();
    expect(toolLayer()).toHaveAttribute("data-removal-tool", "spot");
    click(toolLayer(), 300, 200);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    expect(patches(spy)).toEqual([{ nodes: { "2": { removals: { add: [newRemovalRow({ kind: "spot", center: [0.5, 0.5], radius: 0.004, grow: 0 }, 0)] } } } }]);
    expect(h!.store.getState().removalSelected[2]).toBe(1);
    expect(screen.getByText("Removal · Spot")).toBeInTheDocument();
    await h!.store.undo();
    expect(node().removals).toHaveLength(0);
  });

  it("sets the radius by a drag from its centre: 30 px of a 600 px long edge is 0.05", async () => {
    await setup();
    drag(toolLayer(), [300, 200], [330, 200]);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    const select = node().removals[0]!.select;
    expect(select).toEqual({ kind: "spot", center: [0.5, 0.5], radius: 0.05, grow: 0 });
  });

  it("holds the radius to the stored range and takes a drag under 3 px for a click", async () => {
    await setup();
    drag(toolLayer(), [300, 200], [302, 200]);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    expect((node().removals[0]!.select as { radius: number }).radius).toBe(0.004);
    drag(toolLayer(), [100, 100], [500, 100]);
    await waitFor(() => expect(node().removals).toHaveLength(2));
    expect((node().removals[1]!.select as { radius: number }).radius).toBe(0.1);
  });

  it("draws a halo round the cursor so that it can be seen at Fit", async () => {
    await setup();
    fireEvent.pointerMove(toolLayer(), { clientX: 120, clientY: 90 });
    const cursor = await waitFor(() => {
      const found = document.querySelector<SVGGElement>("[data-removal-cursor]");
      expect(found).not.toBeNull();
      return found!;
    });
    const ring = cursor.querySelector<SVGCircleElement>(".ym-removal-cursor__ring")!;
    const halo = cursor.querySelector<SVGCircleElement>(".ym-removal-cursor__halo")!;
    expect(ring.getAttribute("cx")).toBe("120");
    // 0.4 % of 600 px is 2.4 px: the ring is never under 4 px, and the halo is wider than the ring.
    expect(Number(ring.getAttribute("r"))).toBeGreaterThanOrEqual(4);
    expect(Number(halo.getAttribute("r"))).toBeGreaterThan(Number(ring.getAttribute("r")));
    fireEvent.pointerLeave(toolLayer());
    await waitFor(() => expect(document.querySelector("[data-removal-cursor]")).toBeNull());
  });

  it("places no spot where the press is on the paper round the photo", async () => {
    await setup();
    const spy = vi.spyOn(h!.api, "viewportMapPoints").mockResolvedValue([null] as never);
    click(toolLayer(), 10, 10);
    await settle();
    expect(node().removals).toHaveLength(0);
    spy.mockRestore();
  });
});

describe("the Removal Brush", () => {
  async function brushTool(removals: Removal[] = []): Promise<UpdateSpy> {
    const spy = await setup(removals);
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Brush" }));
    await waitFor(() => expect(brushLayer()).not.toBeNull());
    return spy;
  }

  it("starts a new Brush removal when none is selected, at the Removal Brush's size 0.008 and hardness 0.5", async () => {
    await brushTool();
    drag(brushLayer(), [100, 100], [300, 100]);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    const select = node().removals[0]!.select;
    expect(select.kind).toBe("brush");
    if (select.kind !== "brush") return;
    expect(select.strokes).toHaveLength(1);
    expect(select.strokes[0]).toMatchObject({ size: 0.008, hardness: 0.5, erase: false });
    expect(select.strokes[0]!.points[0]).toEqual([0.1667, 0.25]);
    expect(select.strokes[0]!.points.at(-1)).toEqual([0.5, 0.25]);
    expect(select.grow).toBe(0);
    expect(screen.getByText("Removal · Brush")).toBeInTheDocument();
  });

  it("adds the next stroke to the selected Brush removal as one patch and one undo step", async () => {
    await brushTool([brushRemoval(1)]);
    const before = h!.store.getState().removalSelected[2];
    expect(before).toBeUndefined();
    drag(brushLayer(), [100, 200], [200, 200]);
    await waitFor(() => expect((node().removals[0]!.select as { strokes: unknown[] }).strokes).toHaveLength(2));
    expect(node().removals).toHaveLength(1);
    await h!.store.undo();
    expect((node().removals[0]!.select as { strokes: unknown[] }).strokes).toHaveLength(1);
  });

  it("makes a new removal for a stroke held with ⇧, and for a stroke when the selected removal is a Spot", async () => {
    await brushTool([brushRemoval(1)]);
    drag(brushLayer(), [100, 200], [200, 200], { shift: true });
    await waitFor(() => expect(node().removals).toHaveLength(2));
    expect(h!.store.getState().removalSelected[2]).toBe(2);
    h!.store.selectRemoval(2, 2);
    await act(async () => {
      await h!.store.placeSpot(photoId(), 2, [0.7, 0.7]);
    });
    expect(node().removals).toHaveLength(3);
    drag(brushLayer(), [300, 300], [400, 300]);
    await waitFor(() => expect(node().removals).toHaveLength(4));
    expect(node().removals[3]!.select.kind).toBe("brush");
  });

  it("an ⌥-drag with no Brush removal to take paint from changes nothing", async () => {
    await brushTool();
    drag(brushLayer(), [100, 100], [200, 100], { alt: true });
    await settle();
    await settle();
    expect(node().removals).toHaveLength(0);
  });

  it("an ⌥-drag on the selected Brush removal adds an eraser stroke to it", async () => {
    await brushTool([brushRemoval(1)]);
    drag(brushLayer(), [100, 100], [200, 100], { alt: true });
    await waitFor(() => expect((node().removals[0]!.select as { strokes: unknown[] }).strokes).toHaveLength(2));
    expect((node().removals[0]!.select as { strokes: Array<{ erase: boolean }> }).strokes[1]!.erase).toBe(true);
  });
});

describe("the Object click", () => {
  async function objectTool(removals: Removal[] = [], options: MockOptions = {}): Promise<UpdateSpy> {
    const spy = await setup(removals, options);
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Click object" }));
    await waitFor(() => expect(toolLayer()).toHaveAttribute("data-removal-tool", "object"));
    return spy;
  }
  /** The mock's mountain is the hill at the middle of the lower half: (300, 280) is on it, (120, 40) is sky. */
  const HILL: [number, number] = [300, 280];
  const SKY: [number, number] = [120, 40];

  it("adds a removal with the found point, Grow 0.2 and Refine 0.5, selects it, and its undo takes it away whole", async () => {
    await objectTool();
    click(toolLayer(), ...HILL);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    await waitFor(() => expect((node().removals[0]!.select as { points: unknown[] }).points).toHaveLength(1));
    expect(node().removals[0]!.select).toEqual({ kind: "object", points: [[0.5, 0.7, true]], box: null, grow: 0.2, refine: 0.5 });
    expect(h!.store.getState().removalSelected[2]).toBe(1);
    expect(screen.getByText("Removal · Object")).toBeInTheDocument();
    expect(await screen.findByText(/^Object found/)).toBeInTheDocument();
    await h!.store.undo();
    expect(node().removals).toHaveLength(0);
  });

  it("says that nothing was found, and leaves no removal and no step to undo", async () => {
    const spy = await objectTool();
    click(toolLayer(), ...SKY);
    await waitFor(() => expect(screen.getByText("Nothing found there. Click another part of the object, or draw a box.")).toBeInTheDocument());
    await waitFor(() => expect(node().removals).toHaveLength(0));
    expect(patches(spy).length).toBeGreaterThan(0);
    // The add and the take-away are one step with no change: nothing to undo.
    const undone = h!.store.getState().settings[photoId()]?.settings;
    await h!.store.undo();
    expect(h!.store.getState().settings[photoId()]?.settings).toEqual(undone);
  });

  it("adds the next click to the selected Object removal, ⌥-click takes a part away, and ⇧-click starts a new removal", async () => {
    await objectTool([objectRemoval(1, [[0.5, 0.7, true]])]);
    click(toolLayer(), 310, 270);
    await waitFor(() => expect((node().removals[0]!.select as { points: unknown[] }).points).toHaveLength(2));
    expect(node().removals).toHaveLength(1);
    click(toolLayer(), 320, 280, { alt: true });
    await waitFor(() => expect((node().removals[0]!.select as { points: unknown[] }).points).toHaveLength(3));
    expect((node().removals[0]!.select as { points: Array<[number, number, boolean]> }).points[2]![2]).toBe(false);
    click(toolLayer(), 300, 290, { shift: true });
    await waitFor(() => expect(node().removals).toHaveLength(2));
    await waitFor(() => expect((node().removals[1]!.select as { points: unknown[] }).points).toHaveLength(1));
  });

  it("makes a box from a drag with the Box tool", async () => {
    await objectTool();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Box" }));
    drag(toolLayer(), [200, 220], [400, 340]);
    await waitFor(() => expect((node().removals[0]?.select as { box?: unknown } | undefined)?.box).toEqual([0.3333, 0.55, 0.6667, 0.85]));
  });

  it("draws the selected Object removal's points", async () => {
    await setup([objectRemoval(1, [[0.5, 0.7, true], [0.4, 0.6, false]])]);
    await waitFor(() => expect(document.querySelectorAll("[data-object-point]")).toHaveLength(2));
  });
});

describe("the outlines", () => {
  it("draws one for every removal that is on, the selected one marked, and none for one that is off", async () => {
    await setup([spot(3, [0.8, 0.2], { enabled: false }), spot(1), spot(2, [0.6, 0.6])]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    expect(outline(2)).not.toBeNull();
    expect(outline(3)).toBeNull();
    // The last removal is selected when none was chosen.
    expect(outline(2)).toHaveAttribute("data-selected", "true");
    expect(outline(1)).not.toHaveAttribute("data-selected");
    const circle = outline(2)!.querySelector(".ym-removal-outline__ink")!;
    expect(circle.getAttribute("cx")).toBe("360");
    expect(circle.getAttribute("cy")).toBe("240");
  });

  it("draws a Brush removal's painted stroke and none of its eraser", async () => {
    const row = newRemovalRow(
      { kind: "brush", strokes: [stroke([[0.1, 0.5], [0.4, 0.5]], 0.03), { ...stroke([[0.2, 0.5], [0.3, 0.5]]), erase: true }], grow: 0, refine: 0 },
      1,
    );
    await setup([row]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    expect(outline(1)!.querySelectorAll("polyline.ym-removal-outline__fill")).toHaveLength(1);
    // 0.03 of 600 px.
    expect(Number(outline(1)!.querySelector(".ym-removal-outline__fill")!.getAttribute("stroke-width"))).toBeCloseTo(18, 3);
  });

  it("follows the picture: the outline is where the core maps the photo-frame centre (a turn moves it)", async () => {
    await setup([spot(1, [0.25, 0.5])]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    const map = vi.spyOn(h!.api, "viewportMapPoints");
    // A new frame of the core (the zoom or the turn changed) asks again.
    await act(async () => {
      h!.store.queueViewportInput({ kind: "zoom", factor: 1.5, x: 300, y: 200 });
      await h!.store.flushViewportInput();
    });
    await waitFor(() => expect(map).toHaveBeenCalled());
    expect(map.mock.calls.some((c) => c[1] === "photo")).toBe(true);
  });

  it("with the tool off, a click on an outline selects the removal", async () => {
    await setup([spot(1), spot(2, [0.6, 0.6])]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    act(() => h!.store.setRemovalToolOn(false));
    expect(document.querySelector("[data-removal-tool]")).toBeNull();
    fireEvent.click(outline(1)!);
    expect(h!.store.getState().removalSelected[2]).toBe(1);
    await waitFor(() => expect(outline(1)).toHaveAttribute("data-selected", "true"));
  });

  it("is not there on a photo's Before view", async () => {
    await setup([spot(1)]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    await act(async () => {
      await h!.store.setBefore(true);
    });
    await waitFor(() => expect(layer()).toBeNull());
  });
});

describe("the selected spot's handles", () => {
  it("has a centre and a radius handle; dragging the centre moves the spot as one undo step", async () => {
    const spy = await setup([spot(1, [0.3, 0.2], {}, 0.02)]);
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    expect(handle("spot-radius")).not.toBeNull();
    expect(handle("source")).toBeNull();
    act(() => h!.store.setRemovalToolOn(false));
    const centre = handle("spot-centre")!;
    spy.mockClear();
    drag(centre, [180, 80], [240, 160]);
    await waitFor(() => expect((node().removals[0]!.select as { center: [number, number] }).center).toEqual([0.4, 0.4]));
    await settle();
    await waitFor(() => expect(patches(spy).length).toBeGreaterThanOrEqual(2));
    await h!.store.undo();
    expect((node().removals[0]!.select as { center: [number, number] }).center).toEqual([0.3, 0.2]);
  });

  it("sizes the spot by dragging the radius handle: the radius is the distance to the centre", async () => {
    await setup([spot(1, [0.5, 0.5], {}, 0.02)]);
    await waitFor(() => expect(handle("spot-radius")).not.toBeNull());
    act(() => h!.store.setRemovalToolOn(false));
    drag(handle("spot-radius")!, [312, 188], [360, 200]);
    await waitFor(() => expect((node().removals[0]!.select as { radius: number }).radius).toBe(0.1));
  });

  it("nudges the focused centre handle 1 px with an arrow and 10 px with Shift, each press one step, and switches no photo", async () => {
    await setup([spot(1, [0.5, 0.5], {}, 0.02)]);
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    const centre = handle("spot-centre")!;
    centre.focus();
    const photoBefore = h!.store.currentPhoto()?.id;
    fireEvent.keyDown(centre, { key: "ArrowRight" });
    await waitFor(() => expect((node().removals[0]!.select as { center: [number, number] }).center).toEqual([0.5017, 0.5]));
    fireEvent.keyDown(handle("spot-centre")!, { key: "ArrowDown", shiftKey: true });
    await waitFor(() => expect((node().removals[0]!.select as { center: [number, number] }).center[1]).toBe(0.525));
    expect(h!.store.currentPhoto()?.id).toBe(photoBefore);
  });

  it("grows the spot with the arrow keys on its radius handle", async () => {
    await setup([spot(1, [0.5, 0.5], {}, 0.02)]);
    await waitFor(() => expect(handle("spot-radius")).not.toBeNull());
    fireEvent.keyDown(handle("spot-radius")!, { key: "ArrowRight", shiftKey: true });
    await waitFor(() => expect((node().removals[0]!.select as { radius: number }).radius).toBeCloseTo(0.0367, 3));
  });

  it("Delete on a handle takes the removal out and does not remove the photo", async () => {
    await setup([spot(1), spot(2, [0.6, 0.6])]);
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    const photoBefore = h!.store.currentPhoto()?.id;
    fireEvent.keyDown(handle("spot-centre")!, { key: "Delete" });
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1]));
    expect(h!.store.currentPhoto()?.id).toBe(photoBefore);
    expect(h!.store.selectedRemoval(photoId(), 2)?.id).toBe(1);
  });

  it("a Delete or Backspace with Shift, Alt, Cmd or Ctrl on a handle removes nothing", async () => {
    await setup([spot(1), spot(2, [0.6, 0.6])]);
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    for (const key of ["Delete", "Backspace"]) for (const modifier of ["shiftKey", "altKey", "metaKey", "ctrlKey"]) fireEvent.keyDown(handle("spot-centre")!, { key, [modifier]: true });
    await settle();
    expect(node().removals.map((r) => r.id)).toEqual([1, 2]);
  });

  it("a held Delete on a handle takes out one removal, and on the last one neither the node nor the photo", async () => {
    await setup([spot(1), spot(2, [0.6, 0.6])]);
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    const photos = h!.store.getState().session!.photos.length;
    fireEvent.keyDown(handle("spot-centre")!, { key: "Delete" });
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1]));
    await waitFor(() => expect(handle("spot-centre")).not.toBeNull());
    fireEvent.keyDown(handle("spot-centre")!, { key: "Delete", repeat: true });
    await settle();
    expect(node().removals.map((r) => r.id)).toEqual([1]);
    fireEvent.keyDown(handle("spot-centre")!, { key: "Delete" });
    await waitFor(() => expect(node().removals).toEqual([]));
    fireEvent.keyDown(document.body, { key: "Delete", repeat: true });
    await settle();
    fireEvent.keyDown(document.activeElement!, { key: "Delete", repeat: true });
    await settle();
    expect(node()).toBeDefined();
    expect(h!.store.getState().session!.photos).toHaveLength(photos);
  });
});

describe("the Heal's source", () => {
  it("has no source outline until the core says where it copies from, and none for a Fill", async () => {
    await setup([spot(1)]);
    await waitFor(() => expect(outline(1)).not.toBeNull());
    expect(handle("source")).toBeNull();
    expect(document.querySelector("[data-removal-source]")).toBeNull();
    sourcesOf(1, [0.1, 0.05]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    await h!.user.click(within(card("Selected removal")).getByRole("radio", { name: "Fill" }));
    await waitFor(() => expect(handle("source")).toBeNull());
    expect(document.querySelector("[data-removal-line]")).toBeNull();
  });

  it("draws the hole's shape moved by the offset, joined to the hole by a line", async () => {
    await setup([spot(1, [0.3, 0.2])]);
    sourcesOf(1, [0.1, 0.1]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    const source = document.querySelector<SVGCircleElement>("[data-removal-source]")!;
    // The spot is at (180, 80); an offset of 0.1 of a 600 px long edge is 60 px both ways.
    expect(source.getAttribute("cx")).toBe("240");
    expect(source.getAttribute("cy")).toBe("140");
    const line = document.querySelector<SVGLineElement>("[data-removal-line]")!;
    expect([line.getAttribute("x1"), line.getAttribute("y1"), line.getAttribute("x2"), line.getAttribute("y2")]).toEqual(["180", "80", "240", "140"]);
    expect(handle("source")!.style.left).toBe("240px");
  });

  it("draws the manual source at its own offset, whatever the core chose", async () => {
    await setup([spot(1, [0.3, 0.2], { source: { mode: "offset", offset: [0.05, 0] } })]);
    sourcesOf(1, [0.2, 0.2]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    expect(document.querySelector("[data-removal-source]")!.getAttribute("cx")).toBe("210");
  });

  it("a drag of the source sets a manual offset as one undo step, and an undo gives the automatic source back", async () => {
    const spy = await setup([spot(1, [0.3, 0.2])]);
    sourcesOf(1, [0.1, 0.1]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    act(() => h!.store.setRemovalToolOn(false));
    spy.mockClear();
    drag(handle("source")!, [240, 140], [300, 200]);
    // The hole is at (0.3, 0.2): the handle at (0.5, 0.5) is 0.2 long edges across and, over a 3:2 frame, 0.2 down.
    await waitFor(() => expect(node().removals[0]!.source).toEqual({ mode: "offset", offset: [0.2, 0.2] }));
    await settle();
    await h!.store.undo();
    expect(node().removals[0]!.source).toEqual({ mode: "auto" });
    expect(patches(spy).every((p) => Object.keys((p.nodes ?? {})["2"] ?? {}).join() === "removals")).toBe(true);
  });

  it("holds the offset to 0.30 each way", async () => {
    await setup([spot(1, [0.1, 0.1])]);
    sourcesOf(1, [0.1, 0.1]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    act(() => h!.store.setRemovalToolOn(false));
    drag(handle("source")!, [120, 80], [590, 390]);
    await waitFor(() => expect(node().removals[0]!.source).toEqual({ mode: "offset", offset: [0.3, 0.3] }));
  });

  it("moves with the arrow keys: 1 px, 10 with Shift, as a manual source", async () => {
    await setup([spot(1, [0.3, 0.2])]);
    sourcesOf(1, [0.1, 0.1]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    fireEvent.keyDown(handle("source")!, { key: "ArrowLeft", shiftKey: true });
    // The handle was at (240, 140); 10 px left is 230: an offset of (230 - 180) / 600.
    await waitFor(() => expect(node().removals[0]!.source).toEqual({ mode: "offset", offset: [0.0833, 0.1] }));
  });

  it("Refresh and Reset source are on the photo's own menu of the source handle", async () => {
    await setup([spot(1)]);
    sourcesOf(1, [0.1, 0.1]);
    await waitFor(() => expect(handle("source")).not.toBeNull());
    fireEvent.contextMenu(handle("source")!);
    const menu = await screen.findByRole("menu", { name: "Source actions" });
    expect(within(menu).getByRole("menuitem", { name: "Reset source" })).toHaveAttribute("aria-disabled", "true");
    await h!.user.click(within(menu).getByRole("menuitem", { name: "Try another source" }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(1));
    fireEvent.contextMenu(handle("source")!);
    const again = await screen.findByRole("menu", { name: "Source actions" });
    await h!.user.click(within(again).getByRole("menuitem", { name: "Reset source" }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(0));
    expect(node().removals[0]!.source).toEqual({ mode: "auto" });
  });

  it("Refresh in the panel replaces a manual source with the next candidate", async () => {
    await setup([spot(1, [0.3, 0.2], { source: { mode: "offset", offset: [0.1, 0] } })]);
    await h!.user.click(within(card("Selected removal")).getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(1));
    expect(node().removals[0]!.source).toEqual({ mode: "auto" });
  });
});

describe("Esc and the tool", () => {
  it("Esc turns the tool off and leaves the outlines and handles; a click on a tool starts it again", async () => {
    await setup([spot(1)]);
    expect(toolLayer()).not.toBeNull();
    await h!.user.keyboard("{Escape}");
    await waitFor(() => expect(h!.store.getState().removalToolOn).toBe(false));
    expect(document.querySelector("[data-removal-tool]")).toBeNull();
    expect(outline(1)).not.toBeNull();
    expect(handle("spot-centre")).not.toBeNull();
    // The same tool, clicked again.
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Spot" }));
    await waitFor(() => expect(toolLayer()).not.toBeNull());
  });

  it("Esc ends the Brush tool too", async () => {
    await setup([spot(1)]);
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Brush" }));
    await waitFor(() => expect(brushLayer()).not.toBeNull());
    await h!.user.keyboard("{Escape}");
    await waitFor(() => expect(document.querySelector("[data-brush-layer]")).toBeNull());
    expect(outline(1)).not.toBeNull();
  });

  it("the tool is on again on another photo", async () => {
    await setup([spot(1)]);
    act(() => h!.store.setRemovalToolOn(false));
    await act(async () => {
      await h!.store.setCurrent(2);
    });
    expect(h!.store.getState().removalToolOn).toBe(true);
  });
});

describe("a cursor is never missing (owner's finding 4, 2026-12-15)", () => {
  const ring = (): SVGGElement | null => document.querySelector<SVGGElement>("[data-removal-cursor]");

  it("hides the system's cursor only while the ring stands in for it", async () => {
    await setup();
    // No pointer seen yet: no ring, so the crosshair of the layer shows.
    expect(toolLayer()).not.toHaveAttribute("data-ring");
    fireEvent.pointerMove(toolLayer(), { clientX: 120, clientY: 90 });
    await waitFor(() => expect(ring()).not.toBeNull());
    expect(toolLayer()).toHaveAttribute("data-ring");
    fireEvent.pointerLeave(toolLayer());
    await waitFor(() => expect(ring()).toBeNull());
    expect(toolLayer()).not.toHaveAttribute("data-ring");
  });

  it("shows the ring as soon as the pointer enters, before it moves", async () => {
    await setup();
    fireEvent.pointerEnter(toolLayer(), { clientX: 200, clientY: 100 });
    await waitFor(() => expect(ring()).not.toBeNull());
  });

  it("a press whose release never came ends at the next move with no button down, sends nothing, and the ring follows again", async () => {
    const spy = await setup();
    fireEvent.pointerDown(toolLayer(), { clientX: 100, clientY: 100, button: 0, buttons: 1, pointerId: 1 });
    await waitFor(() => expect(document.querySelector("[data-removal-live]")).not.toBeNull());
    // The pointer is up (outside the window, say) but no pointerup came: it moves over the photo with no button down.
    fireEvent.pointerMove(toolLayer(), { clientX: 140, clientY: 120, buttons: 0, pointerType: "mouse", pointerId: 1 });
    await waitFor(() => expect(document.querySelector("[data-removal-live]")).toBeNull());
    await waitFor(() => expect(ring()?.querySelector(".ym-removal-cursor__ring")?.getAttribute("cx")).toBe("140"));
    expect(patches(spy)).toEqual([]);
    expect(node().removals).toHaveLength(0);
    // And the tool still works: the next click places a spot.
    click(toolLayer(), 300, 200);
    await waitFor(() => expect(node().removals).toHaveLength(1));
  });

  it("a Ctrl-click (the context menu on a Mac) is no spot, shows no menu and leaves the tool as it was", async () => {
    await setup();
    fireEvent.pointerDown(toolLayer(), { clientX: 100, clientY: 100, button: 0, buttons: 1, pointerId: 1, ctrlKey: true });
    const menu = fireEvent.contextMenu(toolLayer(), { clientX: 100, clientY: 100 });
    expect(menu).toBe(false);
    await waitFor(() => expect(document.querySelector("[data-removal-live]")).toBeNull());
    expect(node().removals).toHaveLength(0);
    fireEvent.pointerMove(toolLayer(), { clientX: 150, clientY: 100 });
    await waitFor(() => expect(ring()).not.toBeNull());
  });

  it("the window losing the focus ends a press that is on", async () => {
    await setup();
    fireEvent.pointerDown(toolLayer(), { clientX: 100, clientY: 100, button: 0, buttons: 1, pointerId: 1 });
    await waitFor(() => expect(document.querySelector("[data-removal-live]")).not.toBeNull());
    act(() => {
      fireEvent.blur(window);
    });
    await waitFor(() => expect(document.querySelector("[data-removal-live]")).toBeNull());
    expect(node().removals).toHaveLength(0);
  });

  it("the ring is back after the Object tool found something, after Esc and a click on the tool, and after the node is chosen again", async () => {
    await setup();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Click object" }));
    click(toolLayer(), 300, 200);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Spot" }));
    fireEvent.pointerMove(toolLayer(), { clientX: 120, clientY: 90 });
    await waitFor(() => expect(ring()).not.toBeNull());
    // Esc, then a click on the tool.
    await h!.user.keyboard("{Escape}");
    await waitFor(() => expect(document.querySelector("[data-removal-tool]")).toBeNull());
    expect(within(card("Tools")).getByText("The tool is off. Click a tool to use it again.")).toBeInTheDocument();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Spot" }));
    fireEvent.pointerMove(toolLayer(), { clientX: 130, clientY: 90 });
    await waitFor(() => expect(ring()?.querySelector(".ym-removal-cursor__ring")?.getAttribute("cx")).toBe("130"));
  });
});

describe("the Brush's cursor is never missing (owner's finding 4)", () => {
  it("a question the core does not answer is not the paper: the circle stays and the layer keeps its crosshair", async () => {
    await setup();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Brush" }));
    await waitFor(() => expect(brushLayer()).not.toBeNull());
    const spy = vi.spyOn(h!.api, "viewportMapPoints").mockRejectedValue(new Error("the viewport is busy"));
    fireEvent.pointerMove(brushLayer(), { clientX: 200, clientY: 100 });
    await settle();
    expect(document.querySelector("[data-brush-cursor]")).not.toBeNull();
    expect(brushLayer()).not.toHaveAttribute("data-paper");
    expect(brushLayer()).toHaveAttribute("data-cursor");
    // The core answers again: the next move measures the circle.
    spy.mockRestore();
    fireEvent.pointerMove(brushLayer(), { clientX: 210, clientY: 100 });
    await waitFor(() => expect(Number(document.querySelector("[data-brush-cursor]")!.getAttribute("data-radius"))).toBeGreaterThan(1));
    // The paper (a place the core has no photo point for) still takes the circle away.
    vi.spyOn(h!.api, "viewportMapPoints").mockResolvedValue([null] as never);
    fireEvent.pointerMove(brushLayer(), { clientX: 400, clientY: 300 });
    await waitFor(() => expect(brushLayer()).toHaveAttribute("data-paper"));
    expect(brushLayer()).not.toHaveAttribute("data-cursor");
  });

  it("a stroke whose release never came ends at the next move with no button down, and the cursor follows again", async () => {
    const spy = await setup();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Brush" }));
    await waitFor(() => expect(brushLayer()).not.toBeNull());
    fireEvent.pointerDown(brushLayer(), { clientX: 100, clientY: 100, button: 0, buttons: 1, pointerId: 1 });
    await waitFor(() => expect(brushLayer()).toHaveAttribute("data-stroking"));
    fireEvent.pointerMove(brushLayer(), { clientX: 160, clientY: 100, buttons: 0, pointerType: "mouse", pointerId: 1 });
    await waitFor(() => expect(brushLayer()).not.toHaveAttribute("data-stroking"));
    expect(patches(spy)).toEqual([]);
    expect(node().removals).toHaveLength(0);
    fireEvent.pointerMove(brushLayer(), { clientX: 220, clientY: 100 });
    await waitFor(() => expect(document.querySelector<HTMLElement>("[data-brush-cursor]")!.style.left).toBe("220px"));
  });
});

describe("the size of a spot (owner's finding 5, 2026-12-15)", () => {
  it("the ring of a drag is the size being set, smaller than the starting ring too", async () => {
    await setup();
    fireEvent.pointerDown(toolLayer(), { clientX: 300, clientY: 200, button: 0, buttons: 1, pointerId: 1 });
    fireEvent.pointerMove(window, { clientX: 307, clientY: 200, pointerId: 1 });
    const live = await waitFor(() => {
      const found = document.querySelector<SVGGElement>("[data-removal-live] .ym-removal-cursor__ring");
      expect(found).not.toBeNull();
      return found!;
    });
    // The ring is the distance from the press, then 3 px, which is under the idle ring's 4 px minimum.
    expect(Number(live.getAttribute("r"))).toBeCloseTo(7, 1);
    fireEvent.pointerMove(window, { clientX: 303, clientY: 200, pointerId: 1 });
    await waitFor(() => expect(Number(document.querySelector("[data-removal-live] .ym-removal-cursor__ring")!.getAttribute("r"))).toBeCloseTo(3, 1));
    fireEvent.pointerUp(window, { clientX: 303, clientY: 200, pointerId: 1 });
    await waitFor(() => expect(node().removals).toHaveLength(1));
    // 3 px of a 600 px long edge is 0.005.
    expect((node().removals[0]!.select as { radius: number }).radius).toBe(0.005);
  });

  it("a drag that ends on the paper round the photo sets the size it was dragged to, not the starting size", async () => {
    await setup();
    // The press is on the photo, the release is off it: the core has no place for the second point.
    const real = h!.api.viewportMapPoints.bind(h!.api);
    vi.spyOn(h!.api, "viewportMapPoints").mockImplementation(async (points, from) => {
      const mapped = await real(points, from);
      return mapped.map((p, i) => (points.length === 2 && i === 1 ? null : p)) as never;
    });
    drag(toolLayer(), [300, 200], [330, 200]);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    // 30 px of a 600 px long edge.
    expect((node().removals[0]!.select as { radius: number }).radius).toBeCloseTo(0.05, 3);
  });

  it("a click places the Tools card's Size, not always 0.4 %", async () => {
    await setup();
    act(() => h!.store.setRemovalSpotRadius(0.02));
    click(toolLayer(), 300, 200);
    await waitFor(() => expect(node().removals).toHaveLength(1));
    expect((node().removals[0]!.select as { radius: number }).radius).toBe(0.02);
  });
});

describe("the row while a click is being found", () => {
  const box = { kind: "box", x0: 0.4, y0: 0.4, x1: 0.6, y1: 0.6 } as const;
  const row = (name: RegExp): HTMLElement | null => screen.queryByRole("button", { name });
  /** A find the test answers when it likes. */
  const held = () => {
    let answer!: (result: MaskFindResult) => void;
    vi.spyOn(h!.api, "maskFind").mockImplementation(() => new Promise<MaskFindResult>((resolve) => (answer = resolve)));
    return (result: MaskFindResult) => act(async () => answer(result));
  };
  const empty: Removal = { id: 1, select: { kind: "object", points: [], box: null, refine: 0.5, grow: 0.2 }, method: "auto", source: { mode: "auto" }, variant: 0, edge: 30, enabled: true };

  it("says Finding… for a new removal, and the removal goes again when nothing is found", async () => {
    await setup();
    const answer = held();
    act(() => void h!.store.findRemovalObject(photoId(), 2, box));
    await waitFor(() => expect(row(/^Removal 1, Finding…$/)).not.toBeNull());
    await answer({ kind: "nothing" });
    await waitFor(() => expect(row(/^Removal 1,/)).toBeNull());
  });

  it("says Finding… for an empty removal, and asks for the click again when nothing is found", async () => {
    await setup([empty]);
    const answer = held();
    expect(row(/^Removal 1, Click the object on this photo\.$/)).not.toBeNull();
    act(() => void h!.store.findRemovalObject(photoId(), 2, box));
    await waitFor(() => expect(row(/^Removal 1, Finding…$/)).not.toBeNull());
    await answer({ kind: "nothing" });
    await waitFor(() => expect(row(/^Removal 1, Click the object on this photo\.$/)).not.toBeNull());
  });

  it("says Finding… until the found selection is there, also on a removal that has one", async () => {
    await setup([empty]);
    let answer = held();
    act(() => void h!.store.findRemovalObject(photoId(), 2, box));
    await waitFor(() => expect(row(/^Removal 1, Finding…$/)).not.toBeNull());
    await answer({ kind: "found", points: [], box: [0.4, 0.4, 0.6, 0.6], took_ms: 400 });
    await waitFor(() => expect(row(/^Removal 1, Fill$/)).not.toBeNull());
    answer = held();
    act(() => void h!.store.findRemovalObject(photoId(), 2, box));
    await waitFor(() => expect(row(/^Removal 1, Fill · Finding…$/)).not.toBeNull());
    await answer({ kind: "nothing" });
    await waitFor(() => expect(row(/^Removal 1, Fill$/)).not.toBeNull());
  });
});
