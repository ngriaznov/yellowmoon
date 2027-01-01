// @vitest-environment node
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  constrainFrame,
  fitInOutline,
  fitInside,
  FULL_RECT,
  isInside,
  largestInOutline,
  outlineOf,
  planOf,
  rectRatioPx,
} from "./cropMath";
import type { Correction, Outline, Point, Rect } from "./cropMath";

const fixture = (name: string): string => new URL(`../../../crates/ym-core/tests/fixtures/${name}`, import.meta.url).pathname;
const frames = JSON.parse(readFileSync(fixture("perspective_frames.json"), "utf8")) as {
  cases: Array<{ corners: Outline["corners"]; width: number; height: number; margin: number; rect: Rect; fit: Rect; aspect: number; largest: Rect }>;
};

const close = (got: Rect, want: Rect, tol: number, what: string): void => {
  for (const k of ["x", "y", "width", "height"] as const) expect(Math.abs(got[k] - want[k]), `${what} ${k}`).toBeLessThanOrEqual(tol);
};

describe("the frame functions are the core's", () => {
  it("fit and largest answer the core's fixture to 1e-9", () => {
    expect(frames.cases.length).toBe(80);
    frames.cases.forEach((c, i) => {
      const outline: Outline = { corners: c.corners, size: { width: c.width, height: c.height } };
      close(fitInOutline(c.rect, outline, c.margin), c.fit, 1e-9, `fit ${i}`);
      close(largestInOutline(c.aspect, outline, c.margin), c.largest, 1e-9, `largest ${i}`);
    });
  });
});

const CANVAS = { width: 6000, height: 4000 };
const correction = (over: Partial<Correction> = {}): Correction => ({ vertical_deg: 0, horizontal_deg: 0, amount: 100, aspect: 0, focal_diagonals: 35 / 43.27, ...over });

describe("the crop canvas", () => {
  it("is the canvas itself without a correction, and the frames are today's", () => {
    const plan = planOf(correction(), CANVAS)!;
    expect(plan.factor).toBeCloseTo(1, 12);
    expect(plan.limited).toBe(false);
    for (const angle of [0, 2.5, -7]) {
      const margin = angle === 0 ? 0 : 2;
      const got = fitInOutline(FULL_RECT, outlineOf(plan, angle), margin);
      close(got, fitInside(FULL_RECT, angle, CANVAS), 1e-6, `angle ${angle}`);
    }
  });

  it("grows with the angles, never below 1, and stops at the limits", () => {
    for (const v of [-30, -10, 5, 30])
      for (const h of [-30, 0, 20])
        for (const aspect of [-50, 0, 50])
          for (const focal of [0.35, 0.8, 5]) {
            const p = planOf(correction({ vertical_deg: v, horizontal_deg: h, aspect, focal_diagonals: focal }), CANVAS)!;
            expect(p.factor).toBeGreaterThanOrEqual(1);
            expect(p.factor).toBeLessThanOrEqual(2 + 1e-9);
            expect(p.size.width / p.size.height).toBeCloseTo(1.5, 12);
            if (!p.limited) expect(p.vertical_deg).toBeCloseTo(v, 9);
            else expect(Math.abs(p.vertical_deg)).toBeLessThan(Math.abs(v) + 1e-9);
          }
    // A very wide lens at the largest angles is past the limits.
    expect(planOf(correction({ vertical_deg: 30, horizontal_deg: 30, focal_diagonals: 0.3 }), CANVAS)!.limited).toBe(true);
    expect(planOf(correction(), { width: 0, height: 100 })).toBeNull();
  });

  it("keeps the largest frame inside, and a frame shrunk or dragged stays inside", () => {
    const plan = planOf(correction({ vertical_deg: 14.5, horizontal_deg: -6 }), CANVAS)!;
    const outline = outlineOf(plan, -0.3);
    const largest = largestInOutline(1.5, outline);
    expect(rectRatioPx(largest, 1.5)).toBeCloseTo(1.5, 9);
    expect(isInside(largest, -0.3, CANVAS, 2, outline)).toBe(true);
    expect(isInside(FULL_RECT, -0.3, CANVAS, 2, outline)).toBe(false);
    const small = { x: 0.35, y: 0.35, width: 0.3, height: 0.3 };
    for (const [dx, dy] of [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [1, 1],
      [-1, -1],
    ]) {
      const to = { ...small, x: small.x + dx!, y: small.y + dy! };
      const got = constrainFrame(small, to, -0.3, CANVAS, true, 2, outline);
      expect(isInside(got, -0.3, CANVAS, 2, outline), `${dx},${dy}`).toBe(true);
      expect(got.width).toBeCloseTo(small.width, 12);
    }
    const grown = constrainFrame(small, { x: 0, y: 0, width: 1, height: 1 }, -0.3, CANVAS, true, 2, outline);
    expect(isInside(grown, -0.3, CANVAS, 2, outline)).toBe(true);
    expect(grown.width).toBeGreaterThan(small.width);
  });
});

interface PlanCase extends Correction {
  width: number;
  height: number;
  angle_deg: number;
  factor: number;
  size: Point;
  centre: Point;
  stretch: Point;
  corners: Point[];
  applied_vertical_deg: number;
  applied_horizontal_deg: number;
  limited: boolean;
  outline: Point[];
}

describe("the plan is the core's", () => {
  const { cases } = JSON.parse(readFileSync(fixture("perspective_plan.json"), "utf8")) as { cases: PlanCase[] };

  it("answers the core's fixture to 1e-9 of the canvas", () => {
    expect(cases.length).toBe(64);
    cases.forEach((c, i) => {
      const plan = planOf(c, { width: c.width, height: c.height })!;
      expect(plan, `case ${i}`).not.toBeNull();
      const outline = outlineOf(plan, c.angle_deg);
      const scale = Math.max(c.width, c.height);
      const near = (got: readonly number[], want: readonly number[], by: number): void =>
        want.forEach((w, k) => expect(Math.abs(got[k]! - w) / by, `case ${i}`).toBeLessThan(1e-9));
      near([plan.factor, ...plan.stretch], [c.factor, ...c.stretch], 1);
      near([plan.size.width, plan.size.height], c.size, scale);
      near(plan.centre, c.centre, scale);
      near(plan.corners.flat(), c.corners.flat(), scale);
      near([plan.vertical_deg, plan.horizontal_deg], [c.applied_vertical_deg, c.applied_horizontal_deg], 1);
      expect(plan.limited, `case ${i}`).toBe(c.limited);
      near([outline.size.width, outline.size.height], c.size, scale);
      near(outline.corners.flat(), c.outline.flat(), scale);
    });
  });
});
