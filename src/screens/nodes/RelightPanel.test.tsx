/**
 * The Relight node's panel (`docs/36` §2.1 to §2.8, §6.3; RL-15): the head, the tabs and their keys, the Type control, each type's rows and copy, the light ball, the
 * Exposure trim's Reset at +1.0 EV, and values kept across a type switch. The screen runs on the mock, as in a browser.
 */
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MockOptions } from "../../api.mock";
import type { NodeLink, SettingsPatch } from "../../api/types";
import { nodeOf } from "../../state/settingsGraph";
import type { RelightItem } from "../../state/settingsGraph";
import { openPhotos, openTab, renderApp, tools } from "../../test/harness";
import { mockRect } from "../../test/raf";
import type { Harness, UpdateSpy } from "../../test/harness";
import { RELIGHT_TEXT } from "./relightParts";

let h: Harness | undefined;
let windowHeight = window.innerHeight;
beforeEach(() => {
  windowHeight = window.innerHeight;
  Object.defineProperty(window, "innerHeight", {
    value: 900,
    configurable: true,
    writable: true,
  });
});
afterEach(() => {
  h?.unmount();
  h = undefined;
  Object.defineProperty(window, "innerHeight", {
    value: windowHeight,
    configurable: true,
    writable: true,
  });
});

const picture = (from: number | "input", to: number | "output"): NodeLink => ({
  from: { node: from, port: "picture" },
  to: { node: to, port: "picture" },
});

/** Main, then a Relight node (2), then the Output. */
const WITH_RELIGHT = (more: Record<string, unknown> = {}): SettingsPatch => ({
  nodes: { "2": { kind: "relight", name: "Relight", pos: [1, 0], ...more } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

async function setup(
  settings: SettingsPatch = WITH_RELIGHT(),
  more: MockOptions = {},
): Promise<UpdateSpy> {
  h = renderApp({
    current: 3,
    picked: [2, 3, 4],
    initialSettings: { DSC04204: settings },
    ...more,
  });
  await openPhotos(h);
  await openTab(h, "Light");
  await h.user.keyboard("n");
  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Nodes" })).toHaveAttribute(
      "aria-pressed",
      "true",
    ),
  );
  fireEvent.click(screen.getByRole("button", { name: /^Node 2, Relight/ }));
  await waitFor(() =>
    expect(
      screen.getByRole("button", { name: /^Node 2, Relight/ }),
    ).toHaveAttribute("aria-pressed", "true"),
  );
  return vi.spyOn(h.api, "updateSettings");
}

const patches = (spy: UpdateSpy): SettingsPatch[] =>
  spy.mock.calls.map((c) => c[1] as SettingsPatch);
const node = (): RelightItem =>
  nodeOf(h!.store.currentSettings()!.settings, 2) as RelightItem;
const card = (name: string): HTMLElement =>
  within(tools()).getByRole("region", { name });
const typeControl = (): HTMLElement =>
  within(card("Light")).getByRole("radiogroup", { name: "Light type" });
const typeRadio = (name: string): HTMLElement =>
  within(typeControl()).getByRole("radio", { name });
const field = (
  label: string,
  where: HTMLElement = card("Light"),
): HTMLInputElement =>
  within(where).getByRole("textbox", {
    name: `${label} value`,
  }) as HTMLInputElement;
async function type(
  label: string,
  text: string,
  where?: HTMLElement,
): Promise<void> {
  const box = field(label, where);
  await h!.user.click(box);
  await h!.user.clear(box);
  await h!.user.type(box, `${text}{Enter}`);
}
const headLine = (): string =>
  tools().querySelector(".ym-nodehead__line")?.textContent ?? "";
const ball = (): HTMLElement =>
  within(card("Light")).getByRole("slider", { name: "Light direction" });

describe("the Relight node's head and tabs", () => {
  it("says the type in the head, and has the tabs Relight, Light, Colour, Curve, Mask with the Relight tab open", async () => {
    await setup();
    expect(
      within(tools()).getByRole("heading", { name: "Relight" }),
    ).toBeInTheDocument();
    expect(headLine()).toBe("Directional");
    const tabs = within(tools()).getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual([
      "Relight",
      "Light",
      "Colour",
      "Curve",
      "Mask",
    ]);
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
  });

  it("selects the tabs with ⌘1 to ⌘5", async () => {
    await setup();
    const selected = (): string | undefined =>
      within(tools())
        .getAllByRole("tab")
        .find((t) => t.getAttribute("aria-selected") === "true")?.textContent ??
      undefined;
    const names = ["Relight", "Light", "Colour", "Curve", "Mask"];
    for (const [i, name] of names.entries()) {
      await h!.user.keyboard(`{Meta>}${i + 1}{/Meta}`);
      await waitFor(() => expect(selected()).toBe(name));
    }
  });

  it("says Finding surfaces… and Can't be made in the head, and the note has Try again", async () => {
    await setup();
    const photo = h!.store.currentPhoto()!.id;
    act(() =>
      h!.store.setSurface(photo, 2, { phase: "finding", message: null }),
    );
    await waitFor(() => expect(headLine()).toBe("Finding surfaces…"));
    act(() =>
      h!.store.setSurface(photo, 2, {
        phase: "failed",
        message: "The surface can't be made: the surface model did not finish.",
      }),
    );
    await waitFor(() => expect(headLine()).toBe("Can't be made"));
    expect(
      within(card("Light")).getByText(/The surface can't be made/),
    ).toBeInTheDocument();
    // The core is asked once, for the photo; the page says Finding surfaces… at once.
    const retry = vi.spyOn(h!.api, "retrySurface").mockResolvedValue(undefined);
    await h!.user.click(
      within(card("Light")).getByRole("button", { name: "Try again" }),
    );
    await waitFor(() => expect(headLine()).toBe("Finding surfaces…"));
    expect(retry).toHaveBeenCalledExactlyOnceWith(photo);
    expect(
      within(card("Light")).queryByRole("button", { name: "Try again" }),
    ).toBeNull();
  });

  it("follows the core's surface_state: finding, can't be made with the sentence and Try again, and ready", async () => {
    await setup();
    const photo = h!.store.currentPhoto()!.id;
    const say = (
      phase: "finding" | "ready" | "failed",
      message: string | null = null,
    ): void =>
      act(() =>
        h!.api.emitEvent("surface_state", { photo_id: photo, phase, message }),
      );
    say("finding");
    await waitFor(() => expect(headLine()).toBe("Finding surfaces…"));
    say(
      "failed",
      "The surface can't be made: the model stopped before it finished.",
    );
    await waitFor(() => expect(headLine()).toBe("Can't be made"));
    expect(
      within(card("Light")).getByText(/the model stopped before it finished/),
    ).toBeInTheDocument();
    // Try again marks the node at once; the core's next word is the photo's.
    vi.spyOn(h!.api, "retrySurface").mockResolvedValue(undefined);
    await h!.user.click(
      within(card("Light")).getByRole("button", { name: "Try again" }),
    );
    await waitFor(() => expect(headLine()).toBe("Finding surfaces…"));
    say(
      "failed",
      "The surface can't be made: the model stopped before it finished.",
    );
    await waitFor(() => expect(headLine()).toBe("Can't be made"));
    say("ready");
    await waitFor(() => expect(headLine()).toBe("Directional"));
    expect(
      within(card("Light")).queryByRole("button", { name: "Try again" }),
    ).toBeNull();
    // Another photo's surface is not this node's.
    act(() =>
      h!.api.emitEvent("surface_state", {
        photo_id: photo + 1,
        phase: "failed",
        message: "x",
      }),
    );
    expect(headLine()).toBe("Directional");
  });

  it("offers Relight in Add node, and turns it off with the sentence when the copy has no surface model", async () => {
    const open = async (): Promise<HTMLElement> => {
      await h!.user.click(screen.getByRole("button", { name: "Add node" }));
      return screen.findByRole("menu", { name: "Add node" });
    };
    await setup();
    const there = within(await open()).getByRole("menuitem", {
      name: /^Relight/,
    });
    expect(there).not.toHaveAttribute("aria-disabled", "true");
    h!.unmount();
    await setup(WITH_RELIGHT(), { surfaceModel: false });
    await waitFor(() => expect(h!.store.getState().surfaceModel).toBe(false));
    const menu = await open();
    const item = within(menu).getByRole("menuitem", { name: /^Relight/ });
    expect(item).toHaveAttribute("aria-disabled", "true");
    expect(item).toHaveTextContent(
      "Relight needs the surface model. Reinstall the app.",
    );
  });
});

describe("the Relight tab", () => {
  it("opens on Directional: the Type control, the ball, Azimuth 315°, Elevation 45°, Softness 20 and the two lines", async () => {
    await setup();
    expect(
      within(typeControl())
        .getAllByRole("radio")
        .map((r) => r.textContent),
    ).toEqual(["Directional", "Point", "Spot", "Fill"]);
    expect(typeRadio("Directional")).toHaveAttribute("aria-checked", "true");
    expect(field("Azimuth").value).toBe("315°");
    expect(field("Elevation").value).toBe("45°");
    expect(field("Softness").value).toBe("20");
    expect(ball()).toHaveAttribute(
      "aria-valuetext",
      "From the upper left, 45° up",
    );
    expect(
      within(card("Light")).getByText(RELIGHT_TEXT.directional),
    ).toBeInTheDocument();
    expect(
      within(card("Light")).getByText(RELIGHT_TEXT.strengthLine),
    ).toBeInTheDocument();
    expect(
      within(card("Light")).queryByRole("button", { name: "Reset light" }),
    ).toBeNull();
  });

  it("has Point's rows with Pick position (off to start), Height 5, Reach 15 and Softness", async () => {
    await setup(WITH_RELIGHT({ light: { type: "point" } }));
    const light = card("Light");
    expect(
      within(light).getByRole("button", { name: "Pick position" }),
    ).toHaveAttribute("aria-pressed", "false");
    expect(
      within(light).getByText(RELIGHT_TEXT.positionStart),
    ).toBeInTheDocument();
    expect(field("Height").value).toBe("5");
    expect(field("Reach").value).toBe("15");
    expect(field("Softness").value).toBe("20");
    expect(within(light).getByText(RELIGHT_TEXT.point)).toBeInTheDocument();
    expect(
      within(light).queryByRole("slider", { name: "Light direction" }),
    ).toBeNull();
  });

  it("has Spot's rows: both picks, Height 25, Reach 60, Beam angle 50°, Beam edge 40 and Softness", async () => {
    await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    const light = card("Light");
    expect(
      within(light).getByRole("button", { name: "Pick position" }),
    ).toHaveAttribute("aria-pressed", "false");
    expect(
      within(light).getByRole("button", { name: "Pick target" }),
    ).toHaveAttribute("aria-pressed", "false");
    expect(
      within(light).getByText(RELIGHT_TEXT.targetStart),
    ).toBeInTheDocument();
    expect([
      field("Height").value,
      field("Reach").value,
      field("Beam angle").value,
      field("Beam edge").value,
      field("Softness").value,
    ]).toEqual(["25", "60", "50°", "40", "20"]);
    expect(within(light).getByText(RELIGHT_TEXT.spot)).toBeInTheDocument();
  });

  it("has Fill's rows: the ball at 0° and 0°, Spread 0, Occlusion 60, Radius 20, and no Softness", async () => {
    await setup(WITH_RELIGHT({ light: { type: "fill" } }));
    const light = card("Light");
    expect(field("Azimuth").value).toBe("0°");
    expect(field("Elevation").value).toBe("0°");
    expect([
      field("Spread").value,
      field("Occlusion").value,
      field("Radius").value,
    ]).toEqual(["0", "60", "20"]);
    expect(
      within(light).queryByRole("textbox", { name: "Softness value" }),
    ).toBeNull();
    expect(within(light).getByText(RELIGHT_TEXT.fill)).toBeInTheDocument();
    expect(ball()).toHaveAttribute("aria-valuetext", "From the top, 0° up");
  });

  it("switches type with one patch that changes the type alone, and each type keeps its values", async () => {
    const spy = await setup();
    await type("Softness", "50");
    await waitFor(() => expect(node().light.softness).toBe(50));
    spy.mockClear();
    await h!.user.click(typeRadio("Point"));
    await waitFor(() => expect(node().light.type).toBe("point"));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toEqual({ light: { type: "point" } });
    await type("Reach", "40");
    await waitFor(() => expect(node().light.point.reach).toBe(40));
    await h!.user.click(typeRadio("Fill"));
    await type("Occlusion", "30");
    await waitFor(() => expect(node().light.fill.occlusion).toBe(30));
    await h!.user.click(typeRadio("Directional"));
    await waitFor(() => expect(field("Azimuth").value).toBe("315°"));
    expect(field("Softness").value).toBe("50");
    await h!.user.click(typeRadio("Point"));
    await waitFor(() => expect(field("Reach").value).toBe("40"));
    await h!.user.click(typeRadio("Fill"));
    await waitFor(() => expect(field("Occlusion").value).toBe("30"));
  });

  it("writes a slider as one partial patch of its type's group", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    spy.mockClear();
    await type("Beam edge", "70");
    await waitFor(() => expect(node().light.spot.beam_edge).toBe(70));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { spot: { beam_edge: 70 } },
    });
  });

  it("writes Fill's Spread, Occlusion, Radius and direction as partial patches of the fill group", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "fill" } }));
    spy.mockClear();
    await type("Spread", "40");
    await waitFor(() => expect(node().light.fill.spread).toBe(40));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { fill: { spread: 40 } },
    });
    await type("Occlusion", "80");
    await waitFor(() => expect(node().light.fill.occlusion).toBe(80));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { fill: { occlusion: 80 } },
    });
    await type("Radius", "35");
    await waitFor(() => expect(node().light.fill.radius).toBe(35));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { fill: { radius: 35 } },
    });
    await type("Elevation", "50");
    await waitFor(() => expect(node().light.fill.elevation_deg).toBe(50));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { fill: { elevation_deg: 50 } },
    });
    // Directional's own direction is untouched.
    expect(node().light.directional.azimuth_deg).toBe(315);
  });

  it("dims Radius while Occlusion is 0", async () => {
    await setup(
      WITH_RELIGHT({ light: { type: "fill", fill: { occlusion: 0 } } }),
    );
    await waitFor(() =>
      expect(
        within(card("Light")).getByRole("slider", { name: "Radius" }),
      ).toHaveAttribute("data-disabled"),
    );
  });

  it("shows the card's Reset only when the light differs, and Reset puts the light back as one undo step", async () => {
    const spy = await setup(
      WITH_RELIGHT({ light: { type: "point", softness: 60 } }),
    );
    spy.mockClear();
    await h!.user.click(
      within(card("Light")).getByRole("button", { name: "Reset light" }),
    );
    await waitFor(() => expect(node().light.type).toBe("directional"));
    expect(patches(spy)).toHaveLength(1);
    expect(node().light.softness).toBe(20);
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().light.type).toBe("point"));
    expect(node().light.softness).toBe(60);
  });
});

describe("the light ball", () => {
  it("moves with the arrow keys: left and right the azimuth, up and down the elevation, Shift by 10°, Home straight on", async () => {
    const spy = await setup();
    spy.mockClear();
    ball().focus();
    await h!.user.keyboard("{ArrowRight}");
    await waitFor(() => expect(node().light.directional.azimuth_deg).toBe(316));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      light: { directional: { azimuth_deg: 316, elevation_deg: 45 } },
    });
    await h!.user.keyboard("{Shift>}{ArrowLeft}{/Shift}");
    await waitFor(() => expect(node().light.directional.azimuth_deg).toBe(306));
    await h!.user.keyboard("{ArrowDown}");
    await waitFor(() =>
      expect(node().light.directional.elevation_deg).toBe(44),
    );
    await h!.user.keyboard("{Home}");
    await waitFor(() =>
      expect(node().light.directional.elevation_deg).toBe(90),
    );
    expect(ball()).toHaveAttribute(
      "aria-valuetext",
      "From the camera, straight on",
    );
  });

  it("wraps the azimuth past 359° and keeps the elevation inside 0° to 90°", async () => {
    await setup(
      WITH_RELIGHT({
        light: { directional: { azimuth_deg: 359, elevation_deg: 90 } },
      }),
    );
    ball().focus();
    await h!.user.keyboard("{ArrowRight}{ArrowUp}");
    await waitFor(() => expect(node().light.directional.azimuth_deg).toBe(0));
    expect(node().light.directional.elevation_deg).toBe(90);
  });
});

describe("the Light and Colour tabs of a Relight node", () => {
  it("reads the Exposure trim as +1.00 and Reset puts +1.0 back, as one patch", async () => {
    const spy = await setup();
    await h!.user.keyboard("{Meta>}2{/Meta}");
    await waitFor(() =>
      expect(screen.getByRole("tab", { name: "Light" })).toHaveAttribute(
        "aria-selected",
        "true",
      ),
    );
    const exposure = card("Exposure");
    expect(field("Exposure trim", exposure).value).toBe("+1.00");
    await type("Exposure trim", "-1", exposure);
    await waitFor(() => expect(node().trim.exposure_ev).toBe(-1));
    spy.mockClear();
    await h!.user.click(
      within(exposure).getByRole("button", { name: "Reset" }),
    );
    await waitFor(() => expect(node().trim.exposure_ev).toBe(1));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toMatchObject({
      trim: { exposure_ev: 1 },
    });
    expect(field("Exposure trim", exposure).value).toBe("+1.00");
  });

  it("writes the Temperature trim to the node", async () => {
    const spy = await setup();
    await h!.user.keyboard("{Meta>}3{/Meta}");
    await waitFor(() =>
      expect(screen.getByRole("tab", { name: "Colour" })).toHaveAttribute(
        "aria-selected",
        "true",
      ),
    );
    spy.mockClear();
    await type("Temperature", "40", card("Temperature and tint"));
    await waitFor(() => expect(node().trim.temperature).toBe(40));
    expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({
      trim: { temperature: 40 },
    });
  });
});

describe("Add node > Relight", () => {
  it("adds the node after the selected one, selects it on its Relight tab, and Directional at +1.0 EV with no mask", async () => {
    h = renderApp({ current: 3, picked: [2, 3, 4] });
    await openPhotos(h);
    await openTab(h, "Light");
    await h.user.keyboard("n");
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Nodes" })).toHaveAttribute(
        "aria-pressed",
        "true",
      ),
    );
    await h.user.click(screen.getByRole("button", { name: "Add node" }));
    await h.user.click(
      await screen.findByRole("menuitem", { name: /^Relight/ }),
    );
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: /^Node 2, Relight/ }),
      ).toHaveAttribute("aria-pressed", "true"),
    );
    expect(screen.getByRole("tab", { name: "Relight" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(typeRadio("Directional")).toHaveAttribute("aria-checked", "true");
    expect(node().trim.exposure_ev).toBe(1);
    expect(node().masks.items).toEqual([]);
    await h.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() =>
      expect(nodeOf(h!.store.currentSettings()!.settings, 2)).toBeUndefined(),
    );
  });
});

describe("dragging the light ball", () => {
  it("moves Azimuth and Elevation together and undoes as one step", async () => {
    await setup();
    const el = ball();
    mockRect(el, { left: 0, top: 0, width: 128, height: 128 });
    // From the centre to the right rim: azimuth 90°, elevation 0°.
    fireEvent.pointerDown(el, {
      pointerId: 1,
      button: 0,
      clientX: 64,
      clientY: 64,
    });
    fireEvent.pointerMove(el, { pointerId: 1, clientX: 100, clientY: 64 });
    await waitFor(() => expect(node().light.directional.azimuth_deg).toBe(90));
    fireEvent.pointerMove(el, { pointerId: 1, clientX: 200, clientY: 64 });
    fireEvent.pointerUp(el, { pointerId: 1, clientX: 200, clientY: 64 });
    await waitFor(() =>
      expect(node().light.directional).toEqual({
        azimuth_deg: 90,
        elevation_deg: 0,
      }),
    );
    expect(field("Azimuth").value).toBe("90°");
    expect(field("Elevation").value).toBe("0°");
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() =>
      expect(node().light.directional).toEqual({
        azimuth_deg: 315,
        elevation_deg: 45,
      }),
    );
  });
});

describe("the View card (docs/36 §15)", () => {
  const toggle = (name: string): HTMLElement =>
    within(card("View")).getByRole("button", { name });
  const lastView = (spy: ReturnType<typeof vi.spyOn>) =>
    (spy.mock.calls.at(-1)?.[1] ?? null) as {
      node: number;
      style: string;
    } | null;

  it("has Show surface map and Show light, which show the node's views in the viewer and send no patch", async () => {
    const updates = await setup();
    const sent = vi.spyOn(h!.api, "viewportSetMode");
    updates.mockClear();
    const surface = toggle("Show surface map");
    const light = toggle("Show light");
    expect(surface).toHaveAttribute("aria-pressed", "false");
    expect(light).toHaveAttribute("aria-pressed", "false");
    await h!.user.click(surface);
    expect(surface).toHaveAttribute("aria-pressed", "true");
    expect(lastView(sent)).toEqual({ node: 2, style: "surface_map" });
    // One at a time.
    await h!.user.click(light);
    expect(surface).toHaveAttribute("aria-pressed", "false");
    expect(light).toHaveAttribute("aria-pressed", "true");
    expect(lastView(sent)).toEqual({ node: 2, style: "light" });
    await h!.user.click(light);
    expect(light).toHaveAttribute("aria-pressed", "false");
    expect(lastView(sent)).toBeNull();
    expect(updates).not.toHaveBeenCalled();
  });

  it("is exclusive with Show mask, Show depth, the row eyes and Show skin areas, and Esc ends it", async () => {
    await setup();
    const sent = vi.spyOn(h!.api, "viewportSetMode");
    const light = toggle("Show light");
    await h!.user.click(light);
    expect(h!.store.getState().relightView).toBe("light");
    // Show mask (M) turns it off.
    await h!.user.keyboard("m");
    expect(light).toHaveAttribute("aria-pressed", "false");
    expect(h!.store.getState().maskView.on).toBe(true);
    // And the view turns Show mask off.
    await h!.user.click(light);
    expect(h!.store.getState().maskView.on).toBe(false);
    for (const turnOn of [
      () => h!.store.setMaskEye(0),
      () => h!.store.setShowDepth(0),
      () => h!.store.setSkinAreas(0),
    ]) {
      act(() => turnOn());
      expect(h!.store.getState().relightView).toBeNull();
      expect(light).toHaveAttribute("aria-pressed", "false");
      await h!.user.click(light);
      expect(h!.store.getState().maskEye).toBeNull();
      expect(h!.store.getState().showDepth).toBeNull();
      expect(h!.store.getState().skinAreas).toBeNull();
    }
    await h!.user.keyboard("{Escape}");
    await waitFor(() => expect(lastView(sent)).toBeNull());
    expect(h!.store.getState().relightView).toBeNull();
  });
});

describe("the light's handles on the photo (RL-16)", () => {
  /** The photo cell, 600 x 400, and the mock told so: its own mapping answers for it. */
  async function placeCell(): Promise<void> {
    const cell = document.querySelector<HTMLElement>("[data-viewport]")!;
    mockRect(cell, { left: 0, top: 0, width: 600, height: 400 });
    await h!.api.viewportSetRect({ x: 0, y: 0, width: 600, height: 400, scale: 1 });
    await act(async () => {
      fireEvent(window, new Event("resize"));
    });
  }
  const layer = (): HTMLElement | null =>
    document.querySelector<HTMLElement>("[data-light-handles]");
  const source = (): HTMLElement =>
    screen.getByRole("button", { name: /^Light position/ });
  const aim = (): HTMLElement =>
    screen.getByRole("button", { name: /^Light target/ });
  const pickButton = (name: string): HTMLElement =>
    within(card("Light")).getByRole("button", { name });
  const catcher = (): HTMLElement | null =>
    document.querySelector<HTMLElement>("[data-light-catch]");

  it("shows the source with its Reach ring for a Point, and no target; a Spot adds the target, the line and the beam's outline; Directional and Fill have none", async () => {
    await setup(WITH_RELIGHT({ light: { type: "point", point: { position: [0.25, 0.5], reach: 15 } } }));
    await placeCell();
    await waitFor(() => expect(layer()).not.toBeNull());
    await waitFor(() => expect(parseFloat(source().style.left)).toBeCloseTo(150, 3));
    expect(parseFloat(source().style.top)).toBeCloseTo(200, 3);
    expect(screen.queryByRole("button", { name: /^Light target/ })).toBeNull();
    // Reach 15 is 0.3 long edges, and a long edge of this photo is 600 px. The mock's surface is `rho = 2^(1 - 2x)` (RL-16b): at x 0.25 the surface is
    // 2^0.5 as far as the median, so the ring is drawn 2^0.5 times smaller.
    await waitFor(() => expect(layer()!.querySelector("[data-light-reach]")).not.toBeNull());
    await waitFor(() => expect(parseFloat(layer()!.querySelector("[data-light-reach]")!.getAttribute("r")!)).toBeCloseTo(180 / 2 ** 0.5, 2));
    expect(layer()!.querySelector("[data-light-cone]")).toBeNull();
    await h!.user.click(within(card("Light")).getByRole("radio", { name: "Spot" }));
    await waitFor(() => expect(aim()).toBeInTheDocument());
    await waitFor(() => expect(layer()!.querySelector("[data-light-cone]")).not.toBeNull());
    expect(layer()!.querySelector("line")).not.toBeNull();
    // The Spot's own values: position (0.3, 0.3), target (0.6, 0.6), Height 25, beam 50°; Reach 60 is 1.2 long edges.
    await waitFor(() => expect(parseFloat(source().style.left)).toBeCloseTo(180, 3));
    expect(parseFloat(aim().style.left)).toBeCloseTo(360, 3);
    expect(parseFloat(aim().style.top)).toBeCloseTo(240, 3);
    // The beam's outline from the light's own geometry at the mock's surface (aspect 1.5, f~ 1.39): the source at rho 2^0.4, the target at 2^-0.2.
    const place = (x: number, y: number, rho: number): [number, number, number] => [rho * (x - 0.5), (rho * (y - 0.5)) / 1.5, -rho * 1.39];
    const hp = place(0.3, 0.3, 2 ** 0.4);
    const tp = place(0.6, 0.6, 2 ** -0.2);
    const lift = 0.25 / Math.hypot(hp[0], hp[1], hp[2]);
    const d = Math.hypot(tp[0] - hp[0] * (1 - lift), tp[1] - hp[1] * (1 - lift), tp[2] - hp[2] * (1 - lift));
    const cone = ((d * Math.tan((25 * Math.PI) / 180)) / 2 ** -0.2) * 600;
    await waitFor(() => expect(parseFloat(layer()!.querySelector("[data-light-cone]")!.getAttribute("r")!)).toBeCloseTo(cone, 2));
    await h!.user.click(within(card("Light")).getByRole("radio", { name: "Fill" }));
    await waitFor(() => expect(layer()).toBeNull());
    await h!.user.click(within(card("Light")).getByRole("radio", { name: "Directional" }));
    expect(layer()).toBeNull();
  });

  it("is on the Relight tab only", async () => {
    await setup(WITH_RELIGHT({ light: { type: "point" } }));
    await placeCell();
    await waitFor(() => expect(layer()).not.toBeNull());
    await h!.user.click(within(tools()).getByRole("tab", { name: /^Mask/ }));
    await waitFor(() => expect(layer()).toBeNull());
    await h!.user.click(within(tools()).getByRole("tab", { name: /^Relight/ }));
    await waitFor(() => expect(layer()).not.toBeNull());
  });

  it("a drag of the source writes the position where the pointer is, a patch per move, and is one undo step", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "point" } }));
    await placeCell();
    await waitFor(() => expect(source()).toBeInTheDocument());
    spy.mockClear();
    fireEvent.pointerDown(source(), { clientX: 180, clientY: 120, button: 0, buttons: 1, pointerId: 1 });
    fireEvent.pointerMove(window, { clientX: 360, clientY: 240, pointerId: 1 });
    await waitFor(() => expect(node().light.point.position).toEqual([0.6, 0.6]));
    fireEvent.pointerMove(window, { clientX: 420, clientY: 300, pointerId: 1 });
    await waitFor(() => expect(node().light.point.position).toEqual([0.7, 0.75]));
    fireEvent.pointerUp(window, { clientX: 420, clientY: 300, pointerId: 1 });
    await waitFor(() => expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ light: { point: { position: [0.7, 0.75] } } }));
    await waitFor(() => expect(h!.store.getState().canUndo).toBe(true));
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().light.point.position).toEqual([0.3, 0.3]));
    expect(h!.store.getState().canUndo).toBe(false);
  });

  it("a drag of the target writes the target and leaves the position", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    await placeCell();
    await waitFor(() => expect(aim()).toBeInTheDocument());
    spy.mockClear();
    fireEvent.pointerDown(aim(), { clientX: 360, clientY: 240, button: 0, buttons: 1, pointerId: 1 });
    fireEvent.pointerMove(window, { clientX: 450, clientY: 100, pointerId: 1 });
    await waitFor(() => expect(node().light.spot.target).toEqual([0.75, 0.25]));
    fireEvent.pointerUp(window, { clientX: 450, clientY: 100, pointerId: 1 });
    await waitFor(() => expect(patches(spy).at(-1)!.nodes!["2"]).toEqual({ light: { spot: { target: [0.75, 0.25] } } }));
    expect(node().light.spot.position).toEqual([0.3, 0.3]);
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().light.spot.target).toEqual([0.6, 0.6]));
  });

  it("the arrow keys nudge the focused handle 1 px, Shift 10 px, each one undo step", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    await placeCell();
    await waitFor(() => expect(aim()).toBeInTheDocument());
    act(() => source().focus());
    spy.mockClear();
    await h!.user.keyboard("{ArrowRight}");
    await waitFor(() => expect(node().light.spot.position).toEqual([0.3017, 0.3]));
    await h!.user.keyboard("{Shift>}{ArrowDown}{/Shift}");
    await waitFor(() => expect(node().light.spot.position).toEqual([0.3017, 0.325]));
    expect(patches(spy)).toHaveLength(2);
    act(() => aim().focus());
    await h!.user.keyboard("{ArrowLeft}");
    await waitFor(() => expect(node().light.spot.target).toEqual([0.5983, 0.6]));
    expect(node().light.spot.position).toEqual([0.3017, 0.325]);
  });

  it("Pick position is a toggle: on, a click on the photo sets the position as one patch and ends the pick; one undo and Reset put it back", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "point" } }));
    await placeCell();
    await h!.user.click(pickButton("Pick position"));
    expect(pickButton("Pick position")).toHaveAttribute("aria-pressed", "true");
    expect(within(card("Light")).getByText(RELIGHT_TEXT.picking)).toBeInTheDocument();
    const catch_ = await waitFor(() => {
      expect(catcher()).not.toBeNull();
      return catcher()!;
    });
    mockRect(catch_.parentElement!, { left: 0, top: 0, width: 600, height: 400 });
    spy.mockClear();
    fireEvent.click(catch_, { clientX: 450, clientY: 100 });
    await waitFor(() => expect(node().light.point.position).toEqual([0.75, 0.25]));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toEqual({ light: { point: { position: [0.75, 0.25] } } });
    await waitFor(() => expect(pickButton("Pick position")).toHaveAttribute("aria-pressed", "false"));
    expect(catcher()).toBeNull();
    expect(within(card("Light")).getByText(RELIGHT_TEXT.moved)).toBeInTheDocument();
    await h!.user.keyboard("{Meta>}z{/Meta}");
    await waitFor(() => expect(node().light.point.position).toEqual([0.3, 0.3]));
    // Reset sets the default as one patch.
    act(() => void h!.store.update({ nodes: { "2": { light: { point: { position: [0.9, 0.9] } } } } } as SettingsPatch, true));
    await waitFor(() => expect(node().light.point.position).toEqual([0.9, 0.9]));
    spy.mockClear();
    await h!.user.click(within(card("Light")).getByRole("button", { name: RELIGHT_TEXT.resetPosition }));
    await waitFor(() => expect(node().light.point.position).toEqual([0.3, 0.3]));
    expect(patches(spy)).toHaveLength(1);
  });

  it("Pick target sets a Spot's target, and the two picks exclude each other", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    await placeCell();
    await h!.user.click(pickButton("Pick position"));
    await h!.user.click(pickButton("Pick target"));
    expect(pickButton("Pick position")).toHaveAttribute("aria-pressed", "false");
    expect(pickButton("Pick target")).toHaveAttribute("aria-pressed", "true");
    const catch_ = await waitFor(() => {
      expect(catcher()).not.toBeNull();
      return catcher()!;
    });
    mockRect(catch_.parentElement!, { left: 0, top: 0, width: 600, height: 400 });
    spy.mockClear();
    fireEvent.click(catch_, { clientX: 150, clientY: 300 });
    await waitFor(() => expect(node().light.spot.target).toEqual([0.25, 0.75]));
    expect(patches(spy)).toHaveLength(1);
    expect(patches(spy)[0]!.nodes!["2"]).toEqual({ light: { spot: { target: [0.25, 0.75] } } });
    expect(node().light.spot.position).toEqual([0.3, 0.3]);
    await waitFor(() => expect(pickButton("Pick target")).toHaveAttribute("aria-pressed", "false"));
  });

  it("Esc ends a pick and changes nothing; so do the toggle and a change of type", async () => {
    const spy = await setup(WITH_RELIGHT({ light: { type: "spot" } }));
    await placeCell();
    spy.mockClear();
    await h!.user.click(pickButton("Pick position"));
    await waitFor(() => expect(catcher()).not.toBeNull());
    await h!.user.keyboard("{Escape}");
    await waitFor(() => expect(pickButton("Pick position")).toHaveAttribute("aria-pressed", "false"));
    expect(catcher()).toBeNull();
    await h!.user.click(pickButton("Pick target"));
    await h!.user.click(pickButton("Pick target"));
    expect(pickButton("Pick target")).toHaveAttribute("aria-pressed", "false");
    await h!.user.click(pickButton("Pick target"));
    await h!.user.click(within(card("Light")).getByRole("radio", { name: "Point" }));
    await waitFor(() => expect(catcher()).toBeNull());
    expect(patches(spy).filter((p) => (p.nodes?.["2"] as { light?: { spot?: unknown; point?: unknown } } | undefined)?.light?.spot)).toHaveLength(0);
    expect(node().light.spot.target).toEqual([0.6, 0.6]);
  });

  it("a click on the paper around the photo sets nothing and the pick stays on", async () => {
    await setup(WITH_RELIGHT({ light: { type: "point" } }));
    const cell = document.querySelector<HTMLElement>("[data-viewport]")!;
    mockRect(cell, { left: 0, top: 0, width: 300, height: 400 });
    await h!.api.viewportSetRect({ x: 0, y: 0, width: 300, height: 400, scale: 1 });
    await act(async () => {
      fireEvent(window, new Event("resize"));
    });
    await h!.user.click(pickButton("Pick position"));
    const catch_ = await waitFor(() => {
      expect(catcher()).not.toBeNull();
      return catcher()!;
    });
    mockRect(catch_.parentElement!, { left: 0, top: 0, width: 300, height: 400 });
    fireEvent.click(catch_, { clientX: 150, clientY: 5 });
    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    expect(node().light.point.position).toEqual([0.3, 0.3]);
    expect(pickButton("Pick position")).toHaveAttribute("aria-pressed", "true");
  });

  it("Spot's Pick target is not on for a Point", async () => {
    await setup(WITH_RELIGHT({ light: { type: "point" } }));
    expect(within(card("Light")).queryByRole("button", { name: "Pick target" })).toBeNull();
  });
});
