/**
 * The Object Removal node's panel (`docs/37` §2, §6.2; OR-16): the Tools card, the Removals list (select, eye, delete, add, undo), Method, Source and Refresh, Grow and Edge,
 * the head's lines and the states' sentences. The screen runs on the mock, as in a browser.
 */
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { NodeLink, Removal, SettingsPatch } from "../../api/types";
import { newRemovalRow, REMOVAL_TEXT } from "../../state/removalUi";
import type { RemovalPhase } from "../../state/removalUi";
import { nodeOf } from "../../state/settingsGraph";
import type { RemovalItem } from "../../state/settingsGraph";
import { openPhotos, openTab, renderApp, tools } from "../../test/harness";
import type { Harness, UpdateSpy } from "../../test/harness";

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
const spot = (id: number, extra: Partial<Removal> = {}, radius = 0.004): Removal => ({ ...newRemovalRow({ kind: "spot", center: [0.3, 0.2], radius, grow: 0 }, id), ...extra });
const brush = (id: number): Removal => newRemovalRow({ kind: "brush", strokes: [{ size: 0.008, hardness: 0.5, erase: false, points: [[0.1, 0.1], [0.4, 0.2]] }], grow: 0, refine: 0 }, id);
const object = (id: number): Removal => newRemovalRow({ kind: "object", points: [], box: null, grow: 0.2, refine: 0.5 }, id);

/** Main, then an Object Removal node (2), then the Output. */
const WITH_REMOVAL = (removals: Removal[], more: Record<string, unknown> = {}): SettingsPatch => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals }, ...more } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

async function setup(settings: SettingsPatch = WITH_REMOVAL([spot(1), brush(2), spot(3, {}, 0.05)])): Promise<UpdateSpy> {
  h = renderApp({ current: 3, picked: [2, 3, 4], initialSettings: { DSC04204: settings } });
  await openPhotos(h);
  await openTab(h, "Light");
  await h.user.keyboard("n");
  await waitFor(() => expect(screen.getByRole("button", { name: "Nodes" })).toHaveAttribute("aria-pressed", "true"));
  fireEvent.click(screen.getByRole("button", { name: /^Node 2, Object Removal/ }));
  await waitFor(() => expect(screen.getByRole("button", { name: /^Node 2, Object Removal/ })).toHaveAttribute("aria-pressed", "true"));
  return vi.spyOn(h.api, "updateSettings");
}

const patches = (spy: UpdateSpy): SettingsPatch[] => spy.mock.calls.map((c) => c[1] as SettingsPatch);
const node = (): RemovalItem => nodeOf(h!.store.currentSettings()!.settings, 2) as RemovalItem;
const card = (name: string): HTMLElement => within(tools()).getByRole("region", { name });
const rows = (): HTMLElement[] => within(card("Removals")).getAllByRole("listitem");
const row = (id: number): HTMLElement => rows().find((r) => r.dataset.id === String(id))!;
const photoId = (): number => h!.store.currentSettings()!.photo_id;
const phases = (list: Record<number, RemovalPhase>): void => act(() => h!.store.setRemovalPhases(photoId(), 2, list));
const head = (): string => tools().querySelector(".ym-nodehead")?.textContent ?? "";

describe("the Removal tab", () => {
  it("has the four cards, the Spot tool ready and its line", async () => {
    await setup();
    expect(within(tools()).getByRole("tab", { name: "Removal" })).toBeInTheDocument();
    for (const name of ["Tools", "Removals", "Selected removal", "View"]) expect(card(name)).toBeInTheDocument();
    const toolsCard = card("Tools");
    expect(within(toolsCard).getAllByRole("radio").map((r) => r.textContent)).toEqual(["Click object", "Brush", "Spot"]);
    expect(within(toolsCard).getByRole("radio", { name: "Spot" })).toHaveAttribute("aria-checked", "true");
    expect(within(toolsCard).getByText(REMOVAL_TEXT.toolLine.spot)).toBeInTheDocument();
    expect(head()).toContain("3 removals");
  });

  it("says what to do on an empty list, and shows the Tools card's options per tool", async () => {
    await setup(WITH_REMOVAL([]));
    expect(head()).toContain("No removals");
    expect(within(card("Removals")).getByText(REMOVAL_TEXT.emptyList)).toBeInTheDocument();
    expect(within(card("Tools")).getByText("Click an object, paint over it, or place a spot.")).toBeInTheDocument();
    expect(within(tools()).queryByRole("region", { name: "Selected removal" })).toBeNull();
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Click object" }));
    expect(h!.store.getState().removalTool).toBe("object");
    expect(within(card("Tools")).getAllByRole("radio").map((r) => r.textContent)).toEqual(["Click object", "Brush", "Spot", "Add point", "Remove point", "Box"]);
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Brush" }));
    expect(within(card("Tools")).getByRole("textbox", { name: "Size value" })).toHaveValue("17");
    expect(within(card("Tools")).getByRole("textbox", { name: "Hardness value" })).toHaveValue("50");
  });
});

describe("the Removals list", () => {
  it("lists a row per removal with its name and the method it resolved to, and selects the last", async () => {
    await setup();
    expect(rows().map((r) => r.querySelector(".ym-mask-row__name")?.textContent)).toEqual(["Removal 1", "Removal 2", "Removal 3"]);
    expect(rows().map((r) => r.querySelector(".ym-mask-row__sub")?.textContent)).toEqual(["Heal", "Heal", "Fill"]);
    expect(row(3)).toHaveAttribute("data-selected");
  });

  it("selects a row by a click: window state, no patch", async () => {
    const spy = await setup();
    await h!.user.click(within(row(1)).getByRole("button", { name: /^Removal 1/ }));
    expect(row(1)).toHaveAttribute("data-selected");
    expect(row(3)).not.toHaveAttribute("data-selected");
    expect(h!.store.getState().removalSelected[2]).toBe(1);
    expect(patches(spy)).toHaveLength(0);
  });

  it("the eye turns one removal off as one patch, and one undo turns it on", async () => {
    const spy = await setup();
    await h!.user.click(within(row(2)).getByRole("button", { name: REMOVAL_TEXT.eyeOn }));
    await waitFor(() => expect(node().removals[1]!.enabled).toBe(false));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toEqual({ removals: { change: [{ id: 2, enabled: false }] } });
    expect(within(row(2)).getByRole("button", { name: REMOVAL_TEXT.eyeOff })).toBeInTheDocument();
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().removals[1]!.enabled).toBe(true));
  });

  it("delete takes the removal out as one patch, selects the one before, and one undo brings it back", async () => {
    const spy = await setup();
    await h!.user.click(within(row(3)).getByRole("button", { name: /^Delete this removal/ }));
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1, 2]));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toEqual({ removals: { remove: [3] } });
    expect(row(2)).toHaveAttribute("data-selected");
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1, 2, 3]));
  });

  it("Delete on the list takes the selected removal out", async () => {
    await setup();
    await h!.user.click(within(row(1)).getByRole("button", { name: /^Removal 1/ }));
    await h!.user.keyboard("{Delete}");
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([2, 3]));
  });

  it("a Delete or Backspace with Shift, Alt, Cmd or Ctrl on the list removes nothing", async () => {
    const spy = await setup();
    const target = within(row(3)).getByRole("button", { name: /^Removal 3/ });
    target.focus();
    for (const key of ["Delete", "Backspace"]) for (const modifier of ["shiftKey", "altKey", "metaKey", "ctrlKey"]) fireEvent.keyDown(target, { key, [modifier]: true });
    await act(async () => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(patches(spy)).toHaveLength(0);
    expect(node().removals.map((r) => r.id)).toEqual([1, 2, 3]);
  });

  it("a held Delete on the list takes out one removal, and on the last one neither the node nor the photo", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2)]));
    const photos = h!.store.getState().session!.photos.length;
    const press = async (repeat: boolean): Promise<void> => {
      fireEvent.keyDown(document.activeElement!, { key: "Delete", repeat });
      await act(async () => new Promise((resolve) => setTimeout(resolve, 50)));
    };
    within(row(2)).getByRole("button", { name: /^Removal 2/ }).focus();
    await press(false);
    for (let i = 0; i < 3; i++) await press(true);
    expect(node().removals.map((r) => r.id)).toEqual([1]);
    await press(false);
    for (let i = 0; i < 3; i++) await press(true);
    // The keys that come before the card has taken the focus find it on the page.
    fireEvent.keyDown(document.body, { key: "Delete", repeat: true });
    await act(async () => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(node().removals).toEqual([]);
    expect(h!.store.getState().session!.photos).toHaveLength(photos);
  });

  it("adds a removal as one patch with the next free id, selects it, and one undo takes it out", async () => {
    const spy = await setup();
    let id: number | null = null;
    await act(async () => {
      id = await h!.store.addRemoval(photoId(), 2, { kind: "spot", center: [0.6, 0.6], radius: 0.004, grow: 0 });
    });
    expect(id).toBe(4);
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1, 2, 3, 4]));
    expect(patches(spy)).toHaveLength(1);
    expect(h!.store.getState().removalSelected[2]).toBe(4);
    expect(head()).toContain("4 removals");
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1, 2, 3]));
  });

  it("says Click the object on this photo for an Object removal with nothing marked", async () => {
    await setup(WITH_REMOVAL([object(1)]));
    expect(row(1).querySelector(".ym-mask-row__sub")?.textContent).toBe("Click the object on this photo.");
  });
});

describe("the Selected removal card", () => {
  it("Method writes one change, and the line under it follows", async () => {
    const spy = await setup(WITH_REMOVAL([spot(1)]));
    const selected = (): HTMLElement => card("Selected removal");
    expect(within(selected()).getByRole("radio", { name: "Auto" })).toHaveAttribute("aria-checked", "true");
    expect(within(selected()).getByText("Auto: healing")).toBeInTheDocument();
    await h!.user.click(within(selected()).getByRole("radio", { name: "Fill" }));
    await waitFor(() => expect(node().removals[0]!.method).toBe("fill"));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, method: "fill" }] } });
    expect(within(selected()).getByText(REMOVAL_TEXT.filledFrom)).toBeInTheDocument();
    expect(within(selected()).queryByRole("button", { name: "Refresh" })).toBeNull();
    await h!.user.click(within(selected()).getByRole("radio", { name: "Heal" }));
    await waitFor(() => expect(node().removals[0]!.method).toBe("heal"));
    expect(within(selected()).getByText(REMOVAL_TEXT.healLine)).toBeInTheDocument();
  });

  it("Refresh takes the next source, wrapping after 8, and Reset source goes back to automatic", async () => {
    const spy = await setup(WITH_REMOVAL([spot(1)]));
    const selected = (): HTMLElement => card("Selected removal");
    expect(within(selected()).getByText("Automatic")).toBeInTheDocument();
    expect(within(selected()).getByRole("button", { name: REMOVAL_TEXT.resetSource })).toBeDisabled();
    await h!.user.click(within(selected()).getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(1));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, source: { mode: "auto" }, variant: 1 }] } });
    expect(within(selected()).getByText(/^Source 2 of 8\./)).toBeInTheDocument();
    await h!.user.click(within(selected()).getByRole("button", { name: REMOVAL_TEXT.resetSource }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(0));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, source: { mode: "auto" }, variant: 0 }] } });
  });

  it("Refresh wraps at 8, and a source set by hand says so, with Reset source on", async () => {
    await setup(WITH_REMOVAL([spot(1, { variant: 7 })]));
    const selected = (): HTMLElement => card("Selected removal");
    await h!.user.click(within(selected()).getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(node().removals[0]!.variant).toBe(0));
    h!.unmount();
    await setup(WITH_REMOVAL([spot(1, { source: { mode: "offset", offset: [0.1, -0.02] } })]));
    expect(within(selected()).getByText("By hand")).toBeInTheDocument();
    expect(within(selected()).getByRole("button", { name: REMOVAL_TEXT.resetSource })).toBeEnabled();
    await h!.user.click(within(selected()).getByRole("button", { name: REMOVAL_TEXT.resetSource }));
    await waitFor(() => expect(node().removals[0]!.source).toEqual({ mode: "auto" }));
  });

  it("Grow and Edge write one change each, a typed value", async () => {
    const spy = await setup(WITH_REMOVAL([spot(1)]));
    const type = async (label: string, text: string): Promise<void> => {
      const box = within(card("Selected removal")).getByRole("textbox", { name: `${label} value` });
      await h!.user.click(box);
      await h!.user.clear(box);
      await h!.user.type(box, `${text}{Enter}`);
    };
    await type("Grow", "20");
    await waitFor(() => expect(node().removals[0]!.select).toMatchObject({ kind: "spot", grow: 0.2 }));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, select: { kind: "spot", center: [0.3, 0.2], radius: 0.004, grow: 0.2 } }] } });
    await type("Edge", "60");
    await waitFor(() => expect(node().removals[0]!.edge).toBe(60));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, edge: 60 }] } });
  });

  it("a placed spot has a Size: a typed value is its radius on the log scale, one change; an Object or a Brush removal has none", async () => {
    const spy = await setup(WITH_REMOVAL([spot(1)]));
    const size = within(card("Selected removal")).getByRole("textbox", { name: "Size value" });
    // 0.004 of the long edge is 39 on the 0 to 100 scale (0.0005 to 0.1).
    expect(size).toHaveValue("39");
    await h!.user.click(size);
    await h!.user.clear(size);
    await h!.user.type(size, "100{Enter}");
    await waitFor(() => expect(node().removals[0]!.select).toMatchObject({ kind: "spot", radius: 0.1 }));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ removals: { change: [{ id: 1, select: { kind: "spot", center: [0.3, 0.2], radius: 0.1, grow: 0 } }] } });
    await h!.user.click(size);
    await h!.user.clear(size);
    await h!.user.type(size, "0{Enter}");
    await waitFor(() => expect(node().removals[0]!.select).toMatchObject({ radius: 0.0005 }));
    await h!.store.undo();
    await waitFor(() => expect(node().removals[0]!.select).toMatchObject({ radius: 0.1 }));
  });

  it("an Object removal has no Size in its card", async () => {
    await setup(WITH_REMOVAL([newRemovalRow({ kind: "object", points: [[0.5, 0.5, true]], box: null, grow: 0.2, refine: 0.5 }, 1)]));
    expect(within(card("Selected removal")).queryByRole("textbox", { name: "Size value" })).toBeNull();
  });

  it("the Spot tool's own Size is the next click's radius; the Brush tool has its own", async () => {
    await setup(WITH_REMOVAL([]));
    const tools = card("Tools");
    const size = within(tools).getByRole("textbox", { name: "Size value" });
    expect(size).toHaveValue("39");
    await h!.user.click(size);
    await h!.user.clear(size);
    await h!.user.type(size, "60{Enter}");
    await waitFor(() => expect(h!.store.getState().removalSpotRadius).toBeCloseTo(0.0005 * Math.pow(200, 0.6), 4));
    await h!.user.click(within(tools).getByRole("radio", { name: "Brush" }));
    expect(within(tools).getByRole("textbox", { name: "Size value" })).toHaveValue("17");
    await h!.user.click(within(tools).getByRole("radio", { name: "Click object" }));
    expect(within(tools).queryByRole("textbox", { name: "Size value" })).toBeNull();
  });

  it("an Object removal starts at Grow +20 and Edge 30", async () => {
    await setup(WITH_REMOVAL([newRemovalRow({ kind: "object", points: [[0.5, 0.5, true]], box: null, grow: 0.2, refine: 0.5 }, 1)]));
    expect(within(card("Selected removal")).getByRole("textbox", { name: "Grow value" })).toHaveValue("+20");
    expect(within(card("Selected removal")).getByRole("textbox", { name: "Edge value" })).toHaveValue("30");
  });
});

describe("the states", () => {
  it("the head says Finding… (n of m) while removals are being found, and the row says so", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2), spot(3), spot(4), spot(5)]));
    phases({ 3: { phase: "finding" }, 4: { phase: "finding" }, 5: { phase: "finding" } });
    await waitFor(() => expect(head()).toContain("Finding… (2 of 5)"));
    expect(row(3).querySelector(".ym-mask-row__sub")?.textContent).toBe("Heal · Finding…");
    phases({});
    await waitFor(() => expect(head()).toContain("5 removals"));
  });

  it("a removal that can't be made says why in the Selected removal card, and the head says Can't be made", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2)]));
    phases({ 2: { phase: "failed", reason: "no_source" } });
    await waitFor(() => expect(head()).toContain("Can't be made"));
    expect(row(2).querySelector(".ym-mask-row__sub")?.textContent).toBe("Heal · Can't be made");
    expect(within(card("Selected removal")).getByRole("alert")).toHaveTextContent("Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.");
    phases({ 2: { phase: "failed", reason: "too_big" } });
    expect(within(card("Selected removal")).getByRole("alert")).toHaveTextContent("This area is too big to remove. Mark a smaller part, or remove it in pieces.");
    phases({ 2: { phase: "failed", reason: "nothing_found" } });
    expect(within(card("Selected removal")).getByRole("alert")).toHaveTextContent("Nothing found there. Click another part of the object, or draw a box.");
  });

  it("a skin removal says it copies from skin only, and a small face says so", async () => {
    await setup(WITH_REMOVAL([spot(1)]));
    phases({ 1: { phase: "ready", skin: "skin" } });
    expect(within(card("Selected removal")).getByText(REMOVAL_TEXT.skinOnly)).toBeInTheDocument();
    phases({ 1: { phase: "ready", skin: "small_face" } });
    expect(within(card("Selected removal")).getByText(REMOVAL_TEXT.smallFace)).toBeInTheDocument();
  });

  it("the head says Bypassed, and Reset takes every removal out as one undo step", async () => {
    const spy = await setup(WITH_REMOVAL([spot(1), spot(2)], { bypass: true }));
    expect(head()).toContain("Bypassed");
    spy.mockClear();
    await h!.user.click(within(tools()).getByRole("button", { name: "Reset this node" }));
    await waitFor(() => expect(node().removals).toEqual([]));
    expect(patches(spy)).toHaveLength(1);
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().removals).toHaveLength(2));
  });
});

describe("Show spots", () => {
  it("is a switch and a Threshold of 50 in the View card, window state with no patch", async () => {
    const spy = await setup();
    const view = card("View");
    const toggle = within(view).getByRole("button", { name: "Show spots" });
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    expect(within(view).getByRole("textbox", { name: "Threshold value" })).toHaveValue("50");
    await h!.user.click(toggle);
    expect(h!.store.getState().removalSpots.on).toBe(true);
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    expect(patches(spy)).toHaveLength(0);
  });
});

describe("Add a spot in the middle", () => {
  const button = (): HTMLElement => within(card("Tools")).getByRole("button", { name: REMOVAL_TEXT.addSpot });
  const centre = (): [number, number] => (node().removals.at(-1)!.select as { center: [number, number] }).center;
  const CELL = { x: 0, y: 0, width: 600, height: 400, scale: 1 };

  /** The cell has a size, so the handles are drawn over it. */
  async function placed(settings: SettingsPatch): Promise<UpdateSpy> {
    const spy = await setup(settings);
    const cell = document.querySelector<HTMLElement>("[data-viewport]")!;
    cell.getBoundingClientRect = () => ({ left: 0, top: 0, width: 600, height: 400, right: 600, bottom: 400, x: 0, y: 0, toJSON: () => ({}) }) as DOMRect;
    await act(async () => {
      fireEvent(window, new Event("resize"));
      await h!.api.viewportSetRect(CELL);
    });
    return spy;
  }

  it("is the Spot tool's alone", async () => {
    await setup();
    expect(button()).not.toHaveAttribute("aria-disabled");
    for (const tool of ["Brush", "Click object"]) {
      await h!.user.click(within(card("Tools")).getByRole("radio", { name: tool }));
      expect(within(card("Tools")).queryByRole("button", { name: REMOVAL_TEXT.addSpot })).toBeNull();
    }
    await h!.user.click(within(card("Tools")).getByRole("radio", { name: "Spot" }));
    expect(button()).toBeInTheDocument();
  });

  it("adds one spot of the Spot tool's size in the middle at Fit, selects it, focuses its centre handle, and one undo takes it out", async () => {
    const spy = await placed(WITH_REMOVAL([spot(1)]));
    act(() => h!.store.setRemovalSpotRadius(0.02));
    spy.mockClear();
    await h!.user.click(button());
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1, 2]));
    expect(node().removals[1]!.select).toMatchObject({ kind: "spot", radius: 0.02 });
    expect(centre()[0]).toBeCloseTo(0.5, 3);
    expect(centre()[1]).toBeCloseTo(0.5, 3);
    expect(patches(spy)).toHaveLength(1);
    expect(h!.store.getState().removalSelected[2]).toBe(2);
    await waitFor(() => expect(document.activeElement).toBe(document.querySelector('[data-removal-handle="spot-centre"]')));
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().removals.map((r) => r.id)).toEqual([1]));
  });

  it("asks the core for the middle of the cell, so a zoomed and panned view gets the middle of what is on screen", async () => {
    await placed(WITH_REMOVAL([]));
    const real = h!.api.viewportMapPoints.bind(h!.api);
    // The mock's picture neither zooms nor pans, so the view does here: 2x, moved a fifth of the cell, mapped as the core maps it.
    const asked: unknown[] = [];
    vi.spyOn(h!.api, "viewportMapPoints").mockImplementation(async (points, from) => {
      if (from !== "cell") return real(points, from);
      asked.push(points);
      return points.map(([x, y]) => [0.25 + (x / 600) * 0.5 + 0.2, (y / 400) * 0.5] as [number, number]);
    });
    await h!.user.click(button());
    await waitFor(() => expect(node().removals).toHaveLength(1));
    expect(asked[0]).toEqual([[300, 200]]);
    expect(centre()).toEqual([0.7, 0.25]);
  });

  it("goes through the crop: the middle of a cropped photo is the middle of the crop", async () => {
    await placed({ ...WITH_REMOVAL([]), nodes: { ...WITH_REMOVAL([]).nodes, input: { crop: { rect: { x: 0.4, y: 0.2, width: 0.4, height: 0.4 }, angle_deg: 0, aspect: "original" } } } } as SettingsPatch);
    await h!.user.click(button());
    await waitFor(() => expect(node().removals).toHaveLength(1));
    expect(centre()[0]).toBeCloseTo(0.6, 3);
    expect(centre()[1]).toBeCloseTo(0.4, 3);
  });

  it("leaves the focus alone when the person has moved on before the handle is drawn", async () => {
    await placed(WITH_REMOVAL([]));
    const real = h!.api.viewportMapPoints.bind(h!.api);
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    // The middle is answered at once; the places of the handle's drawing wait.
    vi.spyOn(h!.api, "viewportMapPoints").mockImplementation(async (points, from) => {
      if (from === "photo") await held;
      return real(points, from);
    });
    await h!.user.click(button());
    await waitFor(() => expect(node().removals).toHaveLength(1));
    const elsewhere = within(card("Tools")).getByRole("radio", { name: "Spot" });
    elsewhere.focus();
    await act(async () => release());
    await waitFor(() => expect(h!.store.getState().removalSpotFocus).toBeNull());
    expect(document.activeElement).toBe(elsewhere);
  });

  it("turns the tool on again after Esc", async () => {
    await placed(WITH_REMOVAL([]));
    act(() => h!.store.setRemovalToolOn(false));
    await h!.user.click(button());
    expect(h!.store.getState().removalToolOn).toBe(true);
    await waitFor(() => expect(node().removals).toHaveLength(1));
  });

  it.each([
    ["at 200 removals", WITH_REMOVAL(Array.from({ length: 200 }, (_, i) => spot(i + 1))), false, REMOVAL_TEXT.addSpotFull],
    ["on a bypassed node", WITH_REMOVAL([spot(1)], { bypass: true }), false, REMOVAL_TEXT.addSpotBypassed],
    ["in the Before view", WITH_REMOVAL([spot(1)]), true, REMOVAL_TEXT.addSpotBefore],
  ])("is off %s and says why", async (_, settings, before, why) => {
    const spy = await placed(settings);
    if (before) await act(() => h!.store.setBefore(true));
    spy.mockClear();
    expect(button()).toHaveAttribute("aria-disabled", "true");
    expect(button()).toHaveAccessibleDescription(why);
    await h!.user.click(button());
    await act(async () => new Promise((resolve) => setTimeout(resolve, 20)));
    expect(patches(spy)).toHaveLength(0);
  });
});

describe("the View card", () => {
  it("says how to see the mask, and the Threshold has its tooltip", async () => {
    await setup();
    expect(within(card("View")).getByText("To see the mask, click Show mask in the toolbar or press M.")).toBeInTheDocument();
    await h!.user.hover(within(card("View")).getByRole("textbox", { name: "Threshold value" }));
    expect((await screen.findByRole("tooltip")).textContent).toContain("How faint a mark has to be to show. Higher shows fainter marks.");
  });
});
