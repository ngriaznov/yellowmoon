import { act, fireEvent, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { lensCentre } from "./crop/Magnifier";
import { openPhotos, renderApp, valueOf } from "../test/harness";

async function inCrop() {
  const app = await renderApp();
  await openPhotos(app);
  const views = vi.spyOn(app.api, "viewportSetCrop");
  fireEvent.keyDown(window, { key: "c" });
  await act(() => app.api.flush());
  const card = screen.getByRole("region", { name: "Perspective" });
  /** What the open panel has the view show; nothing of it is stored. */
  const view = () => views.mock.calls.at(-1)![1]!;
  return { app, card, view, slider: (name: string) => within(card).getByRole("slider", { name }) };
}

const stored = (app: Awaited<ReturnType<typeof renderApp>>) => {
  return app.store.currentSettings()!.values.input.crop;
};

describe("the Perspective card", () => {
  it("has the words and the four sliders at rest", async () => {
    const { card, slider } = await inCrop();
    expect(within(card).getByRole("button", { name: /Draw lines/ })).toHaveAttribute("aria-pressed", "false");
    expect(within(card).getByText("or press", { exact: false })).toHaveTextContent("or press K");
    expect(within(card).getByRole("button", { name: "Reset perspective" })).toBeInTheDocument();
    expect(["Vertical", "Horizontal", "Amount", "Aspect"].map((n) => slider(n).getAttribute("aria-valuenow"))).toEqual(["0", "0", "100", "0"]);
    expect(slider("Vertical")).toHaveAttribute("aria-valuemin", "-30");
    expect(slider("Amount")).toHaveAttribute("aria-valuemax", "120");
    expect(slider("Aspect")).toHaveAttribute("aria-valuemax", "50");
    expect(card.querySelector(".ym-row-note")).toBeNull();
  });

  it("shows what to draw while Draw lines is on, and says it", async () => {
    const { app, card } = await inCrop();
    const button = within(card).getByRole("button", { name: /Draw lines/ });
    fireEvent.click(button);
    await act(() => app.api.flush());
    expect(button).toHaveAttribute("aria-pressed", "true");
    expect(within(card).getByText("Drag along an edge that should be upright or level.")).toBeInTheDocument();
    fireEvent.click(button);
    expect(card.querySelector(".ym-row-note")).toBeNull();
    expect(button).toHaveAttribute("aria-pressed", "false");
  });

  it("stores a slider, keeps it over Done, and Cancel leaves the stored one", async () => {
    const { app, view, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "ArrowRight" });
    await act(() => app.api.flush());
    expect(valueOf("Vertical")).toBe("+0.1°");
    expect(stored(app)).toBeNull();
    expect(view().perspective).toMatchObject({ vertical_deg: 0.1, horizontal_deg: 0, amount: 100, aspect: 0, lines: [] });
    fireEvent.click(screen.getByRole("button", { name: /^Done/ }));
    await act(() => app.api.flush());
    expect(stored(app)?.perspective?.vertical_deg).toBe(0.1);
    fireEvent.keyDown(window, { key: "c" });
    await act(() => app.api.flush());
    const again = screen.getByRole("slider", { name: "Vertical" });
    expect(again).toHaveAttribute("aria-valuenow", "0.1");
    fireEvent.keyDown(again, { key: "End" });
    await act(() => app.api.flush());
    fireEvent.click(screen.getByRole("button", { name: /^Cancel/ }));
    await act(() => app.api.flush());
    expect(stored(app)?.perspective?.vertical_deg).toBe(0.1);
  });

  it("Reset clears the sliders and leaves Straighten", async () => {
    const { app, card, view, slider } = await inCrop();
    fireEvent.keyDown(screen.getByRole("slider", { name: "Straighten" }), { key: "ArrowRight" });
    for (const name of ["Vertical", "Horizontal", "Aspect", "Amount"]) fireEvent.keyDown(slider(name), { key: "ArrowLeft" });
    await act(() => app.api.flush());
    expect(view().perspective).toMatchObject({ vertical_deg: -0.1, horizontal_deg: -0.1, aspect: -1, amount: 99 });
    expect(valueOf("Aspect")).toBe("−1");
    expect(valueOf("Amount")).toBe("99%");
    fireEvent.click(within(card).getByRole("button", { name: "Reset perspective" }));
    await act(() => app.api.flush());
    expect(view().perspective).toBeNull();
    expect(view().angle_deg).toBe(0.1);
  });

  it("the Frame card's Reset leaves the correction", async () => {
    const { app, view, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "End" });
    const frame = screen.getByRole("region", { name: "Frame" });
    fireEvent.click(within(frame).getByRole("button", { name: "Reset" }));
    await act(() => app.api.flush());
    expect(slider("Vertical")).toHaveAttribute("aria-valuenow", "30");
    expect(view().perspective?.vertical_deg).toBe(30);
  });

  it("Rotate turns the correction with the photo", async () => {
    const { app, view, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "PageUp" });
    fireEvent.click(screen.getByRole("button", { name: "Rotate 90°" }));
    await act(() => app.api.flush());
    expect(slider("Vertical")).toHaveAttribute("aria-valuenow", "0");
    expect(Math.abs(Number(slider("Horizontal").getAttribute("aria-valuenow")))).toBeCloseTo(1, 1);
    expect(view().perspective).toBeTruthy();
  });

  it("says when a correction is at its limit", async () => {
    const { app, card, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "End" });
    fireEvent.keyDown(slider("Horizontal"), { key: "End" });
    fireEvent.keyDown(slider("Amount"), { key: "End" });
    await act(() => app.api.flush());
    expect(within(card).getByText("This is as far as the photo can be corrected.")).toBeInTheDocument();
  });
});

describe("Draw lines", () => {
  // jsdom lays nothing out: every element is the 1200 × 800 cell, which the mock's 3:2 photo fills.
  beforeEach(() => {
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({ x: 0, y: 0, left: 0, top: 0, right: 1200, bottom: 800, width: 1200, height: 800, toJSON: () => ({}) });
  });
  afterEach(() => vi.restoreAllMocks());

  const layer = (): HTMLElement => document.querySelector<HTMLElement>(".ym-lines")!;

  async function settle(app: Awaited<ReturnType<typeof renderApp>>) {
    for (let i = 0; i < 4; i++) await act(() => app.api.flush());
  }

  async function drag(app: Awaited<ReturnType<typeof renderApp>>, from: [number, number], to: [number, number], on: Element = layer()) {
    fireEvent.pointerDown(on, { button: 0, clientX: from[0], clientY: from[1] });
    await settle(app);
    fireEvent.pointerMove(window, { clientX: to[0], clientY: to[1] });
    await settle(app);
    fireEvent.pointerUp(window, { clientX: to[0], clientY: to[1] });
    await settle(app);
  }

  async function drawing() {
    const app = await inCrop();
    const solve = vi.spyOn(app.app.api, "solvePerspective");
    fireEvent.keyDown(window, { key: "k" });
    await settle(app.app);
    return { ...app, solve };
  }

  const LEFT: [[number, number], [number, number]] = [
    [360, 120],
    [300, 680],
  ];
  const RIGHT: [[number, number], [number, number]] = [
    [840, 120],
    [900, 680],
  ];
  const names = () => [...document.querySelectorAll(".ym-lines button")].map((b) => b.getAttribute("aria-label"));

  it("K turns the tool on and off; the frame has no handles meanwhile", async () => {
    const { app, card } = await drawing();
    const button = within(card).getByRole("button", { name: /Draw lines/ });
    expect(button).toHaveAttribute("aria-pressed", "true");
    expect(layer()).not.toBeNull();
    expect(screen.queryByRole("button", { name: /Crop top left corner/ })).toBeNull();
    expect(screen.getByRole("group", { name: "Crop frame" })).not.toHaveAttribute("tabindex");
    fireEvent.keyDown(window, { key: "k" });
    await settle(app);
    expect(button).toHaveAttribute("aria-pressed", "false");
    expect(layer()).toBeNull();
    expect(screen.getByRole("button", { name: /Crop top left corner/ })).toBeInTheDocument();
  });

  it("one line sets Straighten only, two set Vertical, and the lines have names", async () => {
    const { app, view, solve } = await drawing();
    await drag(app, ...LEFT);
    expect(solve).toHaveBeenCalledTimes(1);
    expect(view().perspective).toMatchObject({ vertical_deg: 0, horizontal_deg: 0 });
    expect(view().angle_deg).not.toBe(0);
    await drag(app, ...RIGHT);
    expect(view().perspective?.lines).toHaveLength(2);
    expect(Math.abs(view().perspective!.vertical_deg)).toBeGreaterThan(3);
    expect(names()).toEqual([
      "Vertical line 1",
      "Vertical line 1, top end",
      "Vertical line 1, bottom end",
      "Vertical line 2",
      "Vertical line 2, top end",
      "Vertical line 2, bottom end",
    ]);
    expect(screen.queryByText("Drag along an edge that should be upright or level.")).toBeNull();
  });

  it("a click draws nothing", async () => {
    const { app, solve } = await drawing();
    await drag(app, [300, 300], [302, 301]);
    expect(solve).not.toHaveBeenCalled();
  });

  it("a third line of a kind replaces the older, and a line of the other kind the lines that are there", async () => {
    const { app, solve } = await drawing();
    await drag(app, ...LEFT);
    await drag(app, ...RIGHT);
    await drag(app, [600, 100], [610, 700]);
    expect(solve.mock.calls.at(-1)![1]).toHaveLength(2);
    // The photo under the pointer is the corrected one, so the place is near the middle, not on it.
    expect(solve.mock.calls.at(-1)![1][1]!.from[0]).toBeCloseTo(0.5, 1);
    await drag(app, [200, 400], [1000, 420]);
    expect(solve.mock.calls.at(-1)![1].map((l) => l.kind)).toEqual(["level"]);
  });

  it("lines that cross are refused in red and say so; the ones before stay", async () => {
    const { app, view, card } = await drawing();
    await drag(app, ...LEFT);
    const before = view().perspective;
    await drag(app, [200, 120], [500, 680]);
    expect(within(card).getByText("These two lines cross. Draw them along edges that run the same way.")).toBeInTheDocument();
    expect(document.querySelector(".ym-line[data-refused]")).not.toBeNull();
    expect(document.querySelector(".ym-line__cross")).not.toBeNull();
    expect(view().perspective).toEqual(before);
  });

  const SHORT = "That line is too short. Draw a longer one.";
  const CROSSING = "These two lines cross. Draw them along edges that run the same way.";
  const note = (card: HTMLElement): string | null => card.querySelector(".ym-row-note")?.textContent ?? null;
  const said = (): string => (document.querySelector('[data-screen="photos"] > [aria-live="polite"]')?.textContent ?? "").trim();
  const click = (app: Awaited<ReturnType<typeof renderApp>>) => drag(app, [600, 300], [600, 300]);
  /** Time stands still from here, until `wait` moves it. */
  const stop = () => vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  const wait = (ms: number) => act(async () => void vi.advanceTimersByTime(ms));

  it.each([
    ["a click on the photo", [600, 300] as [number, number], [600, 300] as [number, number], 0],
    ["a drag the page takes for a click", [300, 300] as [number, number], [302, 301] as [number, number], 0],
    // Long enough to be a line on the screen, and under a hundredth of the photo's diagonal for the core.
    ["a drag the core finds too short", [600, 300] as [number, number], [600, 310] as [number, number], 1],
  ])("%s says the line is too short, on the card and to a screen reader", async (_, from, to, solves) => {
    const { app, card, solve } = await drawing();
    await drag(app, from, to);
    expect(solve).toHaveBeenCalledTimes(solves);
    expect(note(card)).toBe(SHORT);
    expect(said()).toBe(SHORT);
    expect(names()).toEqual([]);
  });

  it("the sentence stays 4 seconds, and a second refusal starts the time again", async () => {
    const { app, card } = await drawing();
    stop();
    await click(app);
    await wait(3000);
    await click(app);
    await wait(3999);
    expect(note(card)).toBe(SHORT);
    await wait(1);
    expect(note(card)).toBe("Drag along an edge that should be upright or level.");
    vi.useRealTimers();
  });

  it("a press on a line or on an end that is there says nothing", async () => {
    const { app, card, solve } = await drawing();
    await drag(app, ...LEFT);
    solve.mockClear();
    await drag(app, [330, 400], [330, 400], document.querySelector(".ym-line__hit")!);
    // A click on an end: pressed and let go where it is.
    fireEvent.pointerDown(screen.getByRole("button", { name: "Vertical line 1, bottom end" }), { button: 0, clientX: 300, clientY: 680 });
    fireEvent.pointerUp(window, { clientX: 300, clientY: 680 });
    await settle(app);
    expect(solve).not.toHaveBeenCalled();
    expect(note(card)).not.toBe(SHORT);
    expect(said()).not.toBe(SHORT);
  });

  it("says nothing for a click on the paper", async () => {
    const { app, card } = await drawing();
    const answer = holdStart(app);
    await click(app);
    await answer(null);
    await settle(app);
    expect(note(card)).not.toBe(SHORT);
  });

  it("an end dragged until the line is too short puts the line back and says so", async () => {
    const { app, card, view } = await drawing();
    await drag(app, ...LEFT);
    const before = view();
    const end = screen.getByRole("button", { name: "Vertical line 1, bottom end" });
    const box = () => [end.style.left, end.style.top];
    const at = box();
    // Onto 4 px from the other end, where that one is drawn now (one line has straightened the view).
    const other = screen.getByRole("button", { name: "Vertical line 1, top end" });
    await drag(app, [300, 680], [parseFloat(other.style.left), parseFloat(other.style.top) + 4], end);
    expect(note(card)).toBe(SHORT);
    expect(said()).toBe(SHORT);
    expect(box()).toEqual(at);
    expect(view()).toEqual(before);
  });

  it("an end moved by the arrows until the line is too short puts the line back and says so", async () => {
    const { app, card, view } = await drawing();
    await drag(app, [600, 300], [600, 340]);
    const before = view();
    const end = screen.getByRole("button", { name: "Vertical line 1, top end" });
    const at = end.style.top;
    for (let i = 0; i < 4; i++) {
      fireEvent.keyDown(end, { key: "ArrowDown", shiftKey: true });
      await settle(app);
    }
    fireEvent.keyUp(end, { key: "ArrowDown" });
    await settle(app);
    expect(note(card)).toBe(SHORT);
    expect(end.style.top).toBe(at);
    expect(view()).toEqual(before);
  });

  it.each([
    ["a good line", async (app: Awaited<ReturnType<typeof renderApp>>) => drag(app, ...LEFT)],
    ["Reset perspective", async () => void fireEvent.click(screen.getByRole("button", { name: "Reset perspective" }))],
    ["putting the tool away", async () => void fireEvent.keyDown(window, { key: "k" })],
  ])("the sentence goes at once with %s", async (_, act_) => {
    const { app, card } = await drawing();
    stop();
    await click(app);
    await act_(app);
    await settle(app);
    expect(note(card)).not.toBe(SHORT);
    vi.useRealTimers();
  });

  it("the sentence goes with the panel: Crop opened again has none", async () => {
    const { app } = await drawing();
    stop();
    await click(app);
    fireEvent.click(screen.getByRole("button", { name: /^Cancel/ }));
    await settle(app);
    fireEvent.keyDown(window, { key: "c" });
    await settle(app);
    expect(note(screen.getByRole("region", { name: "Perspective" }))).toBeNull();
    vi.useRealTimers();
  });

  it("one sentence at most: the last refusal wins", async () => {
    const { app, card } = await drawing();
    await drag(app, ...LEFT);
    await drag(app, [200, 120], [500, 680]);
    expect(note(card)).toBe(CROSSING);
    await click(app);
    expect(note(card)).toBe(SHORT);
    expect(document.querySelector(".ym-line[data-refused]")).toBeNull();
    await drag(app, [200, 120], [500, 680]);
    expect(note(card)).toBe(CROSSING);
    expect(card.querySelectorAll(".ym-row-note")).toHaveLength(1);
  });

  it("Delete removes a line, and Vertical by hand removes them all while Amount keeps them", async () => {
    const { app, view, slider } = await drawing();
    await drag(app, ...LEFT);
    await drag(app, ...RIGHT);
    fireEvent.keyDown(slider("Amount"), { key: "ArrowLeft" });
    await settle(app);
    expect(view().perspective?.lines).toHaveLength(2);
    fireEvent.keyDown(screen.getByRole("button", { name: "Vertical line 2" }), { key: "Delete" });
    await settle(app);
    expect(view().perspective?.lines).toHaveLength(1);
    fireEvent.keyDown(slider("Vertical"), { key: "ArrowRight" });
    await settle(app);
    expect(view().perspective?.lines).toEqual([]);
    expect(names()).toEqual([]);
  });

  it("the arrows move an end, Shift ten times as far, and the core is asked when the key is let go", async () => {
    const { app, view, solve } = await drawing();
    await drag(app, ...LEFT);
    solve.mockClear();
    const end = screen.getByRole("button", { name: "Vertical line 1, top end" });
    const before = view().perspective!.lines[0]!.from;
    fireEvent.keyDown(end, { key: "ArrowRight", shiftKey: true });
    await settle(app);
    fireEvent.keyDown(end, { key: "ArrowRight" });
    await settle(app);
    expect(solve).not.toHaveBeenCalled();
    fireEvent.keyUp(end, { key: "ArrowRight" });
    await settle(app);
    expect(solve).toHaveBeenCalledTimes(1);
    expect((view().perspective!.lines[0]!.from[0] - before[0]) * 1200).toBeCloseTo(11, 0);
  });

  it("the pointer moves an end; nothing is asked until it is let go", async () => {
    const { app, solve } = await drawing();
    await drag(app, ...LEFT);
    solve.mockClear();
    const end = screen.getByRole("button", { name: "Vertical line 1, bottom end" });
    fireEvent.pointerDown(end, { button: 0, clientX: 300, clientY: 680 });
    fireEvent.pointerMove(window, { clientX: 340, clientY: 680 });
    await settle(app);
    expect(solve).not.toHaveBeenCalled();
    fireEvent.pointerUp(window, { clientX: 340, clientY: 680 });
    await settle(app);
    expect(solve).toHaveBeenCalledTimes(1);
  });

  it("the first Esc puts the tool away, the second cancels the crop", async () => {
    const { app } = await drawing();
    await drag(app, ...LEFT);
    fireEvent.keyDown(window, { key: "Escape" });
    await settle(app);
    expect(layer()).toBeNull();
    expect(screen.getByRole("complementary", { name: "Crop" })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    await settle(app);
    expect(screen.queryByRole("complementary", { name: "Crop" })).toBeNull();
    expect(stored(app)?.perspective).toBeUndefined();
    expect(stored(app)?.angle_deg ?? 0).toBe(0);
  });

  it("shows the magnifier while a line is drawn, up and to the left, and not after", async () => {
    const { app } = await drawing();
    const patch = vi.spyOn(app.api, "perspectivePatch");
    fireEvent.pointerDown(layer(), { button: 0, clientX: 600, clientY: 400 });
    await settle(app);
    fireEvent.pointerMove(window, { clientX: 620, clientY: 600 });
    await settle(app);
    const lens = document.querySelector<HTMLElement>(".ym-lens")!;
    expect(lens.style.left).toBe("490px");
    expect(lens.style.top).toBe("508px");
    expect(lens.querySelector("img")!.getAttribute("src")).toMatch(/^data:image\/svg/);
    expect(patch.mock.calls.at(-1)![2]).toBe(168 * (window.devicePixelRatio || 1));
    fireEvent.pointerUp(window, { clientX: 620, clientY: 600 });
    await settle(app);
    expect(document.querySelector(".ym-lens")).toBeNull();
  });

  it("shows no magnifier when the patch fails", async () => {
    const { app } = await drawing();
    vi.spyOn(app.api, "perspectivePatch").mockRejectedValue(new Error("no patch"));
    fireEvent.pointerDown(layer(), { button: 0, clientX: 600, clientY: 400 });
    await settle(app);
    fireEvent.pointerMove(window, { clientX: 620, clientY: 600 });
    await settle(app);
    expect(document.querySelector(".ym-lens")).toBeNull();
    fireEvent.pointerUp(window, { clientX: 620, clientY: 600 });
    await settle(app);
  });

  /** Holds back the answer to where the press is, until `answer` is called; the later ones come at once. */
  function holdStart(app: Awaited<ReturnType<typeof renderApp>>) {
    const map = app.store.mapPoints.bind(app.store);
    let answer: (place?: null) => void = () => {};
    let held = false;
    vi.spyOn(app.store, "mapPoints").mockImplementation((points, from) => {
      if (from !== "cell" || held) return map(points, from);
      held = true;
      const real = map(points, from);
      return new Promise((resolve) => (answer = (place) => void (place === null ? resolve([null]) : real.then(resolve))));
    });
    return (place?: null) => act(async () => answer(place));
  }

  it("draws the line when the answer for its start comes after the release", async () => {
    const { app, solve } = await drawing();
    const answer = holdStart(app);
    await drag(app, ...LEFT);
    expect(solve).not.toHaveBeenCalled();
    await answer();
    await settle(app);
    expect(solve).toHaveBeenCalledTimes(1);
    expect(solve.mock.calls[0]![1][0]!.from[0]).toBeCloseTo(0.3, 3);
  });

  it("draws nothing when that late answer says the press was on the paper", async () => {
    const { app, solve } = await drawing();
    const answer = holdStart(app);
    await drag(app, ...LEFT);
    await answer(null);
    await settle(app);
    expect(solve).not.toHaveBeenCalled();
    expect(names()).toEqual([]);
  });

  it("drops a solve's limit sentence when a slider is moved by hand; a correction at its own limit keeps it", async () => {
    const { app, card, slider } = await drawing();
    const sentence = "This is as far as the photo can be corrected.";
    vi.spyOn(app.api, "solvePerspective").mockResolvedValue({ kind: "solved", vertical_deg: 5, horizontal_deg: 0, straighten_deg: 0, limited: true });
    await drag(app, ...LEFT);
    expect(within(card).getByText(sentence)).toBeInTheDocument();
    fireEvent.keyDown(slider("Amount"), { key: "PageDown" });
    await settle(app);
    expect(within(card).queryByText(sentence)).toBeNull();
    for (const name of ["Vertical", "Horizontal", "Amount"]) fireEvent.keyDown(slider(name), { key: "End" });
    await settle(app);
    expect(within(card).getByText(sentence)).toBeInTheDocument();
  });

  it("an answer that arrives after the panel closed is ignored", async () => {
    const { app } = await drawing();
    let answer: (a: Awaited<ReturnType<typeof app.api.solvePerspective>>) => void = () => {};
    vi.spyOn(app.api, "solvePerspective").mockReturnValue(new Promise((resolve) => (answer = resolve)));
    await drag(app, ...LEFT);
    fireEvent.click(screen.getByRole("button", { name: /^Cancel/ }));
    await settle(app);
    await act(async () => answer({ kind: "solved", vertical_deg: 9, horizontal_deg: 0, straighten_deg: 1, limited: false }));
    await settle(app);
    expect(stored(app)?.perspective).toBeUndefined();
  });
});

describe("where the magnifier goes", () => {
  it("is up and to the left, and the other way near those edges", () => {
    expect(lensCentre([600, 400])).toEqual([470, 308]);
    expect(lensCentre([100, 400])).toEqual([230, 308]);
    expect(lensCentre([600, 100])).toEqual([470, 192]);
  });
});
