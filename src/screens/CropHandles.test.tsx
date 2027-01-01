import { screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { Crop, NormRect, Perspective } from "../api/types";
import { openPhotos, renderApp } from "../test/harness";
import type { Harness } from "../test/harness";
import { canvasOf, outlineOf, isInside, planOf } from "./crop/cropMath";
import { correctionOf } from "./crop/perspective";
import { inputPatch } from "../state/settingsGraph";

// A corner handle with a locked aspect, from the keyboard: an arrow that moves the corner inwards makes the frame smaller, one that moves
// it outwards larger; the shape stays, the opposite corner stays, and the frame stays inside the photo.

let h: Harness | undefined;
afterEach(() => {
  h?.unmount();
  h = undefined;
});

const frame = (): HTMLElement => screen.getByRole("group", { name: /Crop frame/ });
const shown = (): NormRect => {
  const of = (p: "left" | "top" | "width" | "height"): number => Number.parseFloat(frame().style[p]) / 100;
  return { x: of("left"), y: of("top"), width: of("width"), height: of("height") };
};

async function open(crop: Crop): Promise<void> {
  h = renderApp({ current: 3 });
  await openPhotos(h);
  await h.store.update(inputPatch({ crop }));
  await h.user.click(screen.getByRole("button", { name: "Crop" }));
  await screen.findByRole("complementary", { name: "Crop" });
}

async function press(corner: string, key: string, shift = true): Promise<void> {
  screen.getByRole("button", { name: new RegExp(`Crop ${corner} corner`) }).focus();
  await h!.user.keyboard(shift ? `{Shift>}{${key}}{/Shift}` : `{${key}}`);
}

const MIDDLE: Crop = { rect: { x: 0.2, y: 0.2, width: 0.6, height: 0.6 }, angle_deg: 0, aspect: "original" };
/** Each corner with the arrows that take it inwards, and the opposite corner, which stays. */
const CORNERS = [
  { name: "top left", inward: ["ArrowRight", "ArrowDown"], outward: ["ArrowLeft", "ArrowUp"], stays: (r: NormRect) => [r.x + r.width, r.y + r.height] },
  { name: "top right", inward: ["ArrowLeft", "ArrowDown"], outward: ["ArrowRight", "ArrowUp"], stays: (r: NormRect) => [r.x, r.y + r.height] },
  { name: "bottom right", inward: ["ArrowLeft", "ArrowUp"], outward: ["ArrowRight", "ArrowDown"], stays: (r: NormRect) => [r.x, r.y] },
  { name: "bottom left", inward: ["ArrowRight", "ArrowUp"], outward: ["ArrowLeft", "ArrowDown"], stays: (r: NormRect) => [r.x + r.width, r.y] },
];
const CASES = CORNERS.flatMap((c) => [
  ...c.inward.map((key) => [c.name, key, "smaller", -1, c.stays] as const),
  ...c.outward.map((key) => [c.name, key, "larger", 1, c.stays] as const),
]);

describe("a corner handle with a locked aspect", () => {
  it.each(CASES)("%s, %s makes the frame %s", async (corner, key, _, sign, stays) => {
    await open(MIDDLE);
    const before = shown();
    await press(corner, key);
    const after = shown();
    // The step is a twentieth of the photo along the arrow's axis; the other side follows.
    expect(after.width - before.width).toBeCloseTo(sign * 0.05, 3);
    expect(after.height - before.height).toBeCloseTo(sign * 0.05, 3);
    stays(after).forEach((v, i) => expect(v).toBeCloseTo(stays(before)[i]!, 3));
  });

  it("outwards at the photo's edge stays on the photo", async () => {
    await open({ rect: { x: 0.4, y: 0.4, width: 0.6, height: 0.6 }, angle_deg: 0, aspect: "original" });
    await press("bottom right", "ArrowRight");
    await press("bottom right", "ArrowDown");
    expect(shown()).toEqual({ x: 0.4, y: 0.4, width: 0.6, height: 0.6 });
  });

  it("under a correction shrinks, and grows no further than the corrected photo", async () => {
    const perspective: Perspective = { vertical_deg: 12, horizontal_deg: 0, amount: 100, aspect: 0, lines: [] };
    await open({ ...MIDDLE, rect: { x: 0.35, y: 0.35, width: 0.3, height: 0.3 }, perspective });
    const before = shown();
    await press("bottom right", "ArrowUp");
    expect(shown().width).toBeCloseTo(before.width - 0.05, 3);
    for (let i = 0; i < 20; i++) await press("top left", "ArrowLeft");
    const photo = h!.store.currentPhoto()!;
    const plan = planOf(correctionOf(perspective, photo.focal_diagonals)!, canvasOf(photo.width_px, photo.height_px, 0))!;
    const grown = shown();
    expect(grown.width).toBeGreaterThan(before.width);
    // To the overlay's hundredth of a percent.
    const within = { x: grown.x + 1e-4, y: grown.y + 1e-4, width: grown.width - 2e-4, height: grown.height - 2e-4 };
    expect(isInside(within, 0, canvasOf(photo.width_px, photo.height_px, 0), 0, outlineOf(plan, 0))).toBe(true);
    expect(grown.width / grown.height).toBeCloseTo(before.width / before.height, 2);
  });
});
