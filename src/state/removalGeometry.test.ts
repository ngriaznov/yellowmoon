/** The maths of the Object Removal handles (`docs/37` §2.2, §2.3): shapes, the source offset, a drag's radius and the keys' steps. */
import { describe, expect, it } from "vitest";
import { frameUnits } from "../screens/nodes/maskGeometry";
import {
  centreOf,
  moved,
  nudgeOf,
  offsetBetween,
  shapesOf,
  shifted,
  sourceOffsetOf,
  spotRadiusFrom,
  thinned,
} from "./removalGeometry";
import { newRemovalRow } from "./removalUi";

const landscape = frameUnits(1.5);

describe("shapesOf", () => {
  it("is a circle for a Spot, its radius widened by Grow (±1 % of the long edge at ±1)", () => {
    const r = newRemovalRow({ kind: "spot", center: [0.3, 0.2], radius: 0.004, grow: 0.5 }, 1);
    const [shape] = shapesOf(r, undefined);
    expect(shape).toMatchObject({ kind: "circle", centre: [0.3, 0.2] });
    expect((shape as { radius: number }).radius).toBeCloseTo(0.009, 10);
  });

  it("is a band for each painted stroke and none for an eraser", () => {
    const r = newRemovalRow(
      {
        kind: "brush",
        strokes: [
          { size: 0.01, hardness: 0.5, erase: false, points: [[0.1, 0.1], [0.2, 0.1]] },
          { size: 0.01, hardness: 0.5, erase: true, points: [[0.1, 0.1]] },
        ],
        grow: -0.5,
        refine: 0,
      },
      1,
    );
    const shapes = shapesOf(r, undefined);
    expect(shapes).toHaveLength(1);
    expect(shapes[0]).toMatchObject({ kind: "band", width: 0.0005 });
  });

  it("is the outline the core gave for an Object, and nothing before", () => {
    const r = newRemovalRow({ kind: "object", points: [[0.5, 0.5, true]], box: null, grow: 0.2, refine: 0.5 }, 1);
    expect(shapesOf(r, undefined)).toEqual([]);
    const ring: Array<[number, number]> = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6]];
    expect(shapesOf(r, [ring])).toEqual([{ kind: "poly", points: ring }]);
    expect(shapesOf(r, [[[0.1, 0.1], [0.2, 0.2]]])).toEqual([]);
  });
});

describe("the source", () => {
  it("is the hole's shape moved by the offset, which is in long edges whatever the frame", () => {
    // Over a 3:2 frame a long edge is 1 across and 1.5 times the frame's height down.
    const [mx, my] = moved([0.3, 0.2], [0.1, 0.1], landscape);
    expect(mx).toBeCloseTo(0.4, 10);
    expect(my).toBeCloseTo(0.35, 10);
    const portrait = frameUnits(2 / 3);
    const [x, y] = moved([0.5, 0.5], [0.1, 0.1], portrait);
    expect(x).toBeCloseTo(0.5 + 0.1 / (2 / 3), 10);
    expect(y).toBeCloseTo(0.6, 10);
    expect(shifted({ kind: "circle", centre: [0.3, 0.2], radius: 0.01 }, [0.1, 0], landscape)).toEqual({ kind: "circle", centre: [0.4, 0.2], radius: 0.01 });
  });

  it("is the manual offset, else what the core chose, else nothing", () => {
    const auto = newRemovalRow({ kind: "spot", center: [0.3, 0.2], radius: 0.004, grow: 0 }, 1);
    expect(sourceOffsetOf(auto, undefined)).toBeNull();
    expect(sourceOffsetOf(auto, [0.1, 0.2])).toEqual([0.1, 0.2]);
    expect(sourceOffsetOf({ ...auto, source: { mode: "offset", offset: [0.05, 0] } }, [0.1, 0.2])).toEqual([0.05, 0]);
  });

  it("a drag's offset is the distance between the hole's middle and the pointer in long edges, held to ±0.30 and to four decimals", () => {
    expect(offsetBetween([0.3, 0.2], [0.5, 0.5], landscape)).toEqual([0.2, 0.2]);
    expect(offsetBetween([0.1, 0.1], [0.99, 0.99], landscape)).toEqual([0.3, 0.3]);
    expect(offsetBetween([0.5, 0.5], [0.0001, 0.0001], landscape)).toEqual([-0.3, -0.3]);
    expect(offsetBetween([0.3, 0.2], [0.4321, 0.2], landscape)).toEqual([0.1321, 0]);
  });

  it("the middle of the hole is the middle of the box round all its shapes", () => {
    const c = centreOf([{ kind: "circle", centre: [0.2, 0.2], radius: 0.01 }, { kind: "band", points: [[0.6, 0.5], [0.8, 0.5]], width: 0.01 }], landscape);
    expect(c![0]).toBeCloseTo(0.5, 10);
    expect(c![1]).toBeCloseTo(0.35, 10);
    expect(centreOf([], landscape)).toBeNull();
  });
});

describe("the gestures' numbers", () => {
  it("a spot's radius is the distance to the centre in long edges, held to 0.0005 to 0.1", () => {
    expect(spotRadiusFrom([0.5, 0.5], [0.55, 0.5], landscape)).toBe(0.05);
    expect(spotRadiusFrom([0.5, 0.5], [0.5, 0.5], landscape)).toBe(0.0005);
    expect(spotRadiusFrom([0.1, 0.1], [0.9, 0.9], landscape)).toBe(0.1);
  });

  it("an arrow is 1 px and Shift 10 px; any other key is no nudge", () => {
    expect(nudgeOf("ArrowRight", false)).toEqual([1, 0]);
    expect(nudgeOf("ArrowUp", true)).toEqual([0, -10]);
    expect(nudgeOf("a", false)).toBeNull();
  });

  it("a long path is thinned to a few hundred points, keeping the first and the last", () => {
    const path: Array<[number, number]> = Array.from({ length: 5000 }, (_, i) => [i / 5000, 0.5]);
    const out = thinned(path);
    expect(out.length).toBeLessThanOrEqual(401);
    expect(out[0]).toBe(path[0]);
    expect(out.at(-1)).toBe(path.at(-1));
    expect(thinned(path.slice(0, 10))).toHaveLength(10);
  });
});

describe("a Spot's Size scale", () => {
  it("runs the radius range 0.0005 to 0.1 over 0 to 100 on a log scale, and the field inverts it", async () => {
    const { spotSizeField, spotSizeSlider, spotRadiusFromPx } = await import("./removalGeometry");
    expect(spotSizeSlider(0.0005)).toBeCloseTo(0, 6);
    expect(spotSizeSlider(0.1)).toBeCloseTo(100, 6);
    expect(spotSizeSlider(0.004)).toBeCloseTo(39.2, 1);
    expect(spotSizeField(0)).toBe(0.0005);
    expect(spotSizeField(100)).toBe(0.1);
    for (const r of [0.0005, 0.001, 0.004, 0.02, 0.1]) expect(spotSizeField(spotSizeSlider(r))).toBeCloseTo(r, 5);
    // Outside the scale it is held.
    expect(spotSizeField(-5)).toBe(0.0005);
    expect(spotSizeField(500)).toBe(0.1);
    expect(spotSizeSlider(1)).toBeCloseTo(100, 6);
    expect(spotRadiusFromPx(30, 600)).toBe(0.05);
    expect(spotRadiusFromPx(1, 6000)).toBe(0.0005);
    expect(spotRadiusFromPx(900, 600)).toBe(0.1);
  });
});
