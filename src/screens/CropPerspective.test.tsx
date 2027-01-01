import { act, fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { openPhotos, renderApp, valueOf } from "../test/harness";

async function inCrop() {
  const app = await renderApp();
  await openPhotos(app);
  fireEvent.keyDown(window, { key: "c" });
  await act(() => app.api.flush());
  const card = screen.getByRole("region", { name: "Perspective" });
  return { app, card, slider: (name: string) => within(card).getByRole("slider", { name }) };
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
    const { app, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "ArrowRight" });
    await act(() => app.api.flush());
    expect(valueOf("Vertical")).toBe("+0.1°");
    expect(stored(app)?.perspective).toMatchObject({ vertical_deg: 0.1, horizontal_deg: 0, amount: 100, aspect: 0, lines: [] });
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
    const { app, card, slider } = await inCrop();
    fireEvent.keyDown(screen.getByRole("slider", { name: "Straighten" }), { key: "ArrowRight" });
    for (const name of ["Vertical", "Horizontal", "Aspect", "Amount"]) fireEvent.keyDown(slider(name), { key: "ArrowLeft" });
    await act(() => app.api.flush());
    expect(stored(app)?.perspective).toMatchObject({ vertical_deg: -0.1, horizontal_deg: -0.1, aspect: -1, amount: 99 });
    expect(valueOf("Aspect")).toBe("−1");
    expect(valueOf("Amount")).toBe("99%");
    fireEvent.click(within(card).getByRole("button", { name: "Reset perspective" }));
    await act(() => app.api.flush());
    expect(stored(app)?.perspective).toBeUndefined();
    expect(stored(app)?.angle_deg).toBe(0.1);
  });

  it("the Frame card's Reset leaves the correction", async () => {
    const { app, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "End" });
    const frame = screen.getByRole("region", { name: "Frame" });
    fireEvent.click(within(frame).getByRole("button", { name: "Reset" }));
    await act(() => app.api.flush());
    expect(slider("Vertical")).toHaveAttribute("aria-valuenow", "30");
    expect(stored(app)?.perspective?.vertical_deg).toBe(30);
  });

  it("Rotate turns the correction with the photo", async () => {
    const { app, slider } = await inCrop();
    fireEvent.keyDown(slider("Vertical"), { key: "PageUp" });
    fireEvent.click(screen.getByRole("button", { name: "Rotate 90°" }));
    await act(() => app.api.flush());
    expect(slider("Vertical")).toHaveAttribute("aria-valuenow", "0");
    expect(Math.abs(Number(slider("Horizontal").getAttribute("aria-valuenow")))).toBeCloseTo(1, 1);
    expect(stored(app)?.perspective).toBeDefined();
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
