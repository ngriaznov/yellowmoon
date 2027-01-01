// @vitest-environment node
import { describe, expect, it } from "vitest";
import type { Perspective, PerspectiveLine } from "../../api/types";
import { outlineOf, planOf } from "./cropMath";
import type { Canvas, Outline, Point } from "./cropMath";
import {
  addLine,
  correctionOf,
  endName,
  kindOf,
  lineName,
  meeting,
  MIXED_LINES,
  NO_PERSPECTIVE,
  storedPerspective,
  turnPerspective,
} from "./perspective";

const CANVAS: Canvas = { width: 6000, height: 4000 };
const FOCAL = 35 / 43.27;

const outlineFor = (p: Perspective, angle: number, canvas: Canvas): Outline => {
  const c = correctionOf(p, FOCAL) ?? { ...NO_PERSPECTIVE, focal_diagonals: FOCAL };
  return outlineOf(planOf(c, canvas)!, angle);
};

/** The outline turned a quarter clockwise on its crop canvas: (x, y) goes to (H − y, x). */
const turnedOutline = (o: Outline): Point[] => o.corners.map(([x, y]): Point => [o.size.height - y, x]);

describe("a quarter turn of a correction", () => {
  const cases: Array<[string, Partial<Perspective>, number]> = [
    ["vertical", { vertical_deg: 14.5 }, -0.3],
    ["horizontal", { horizontal_deg: -12 }, 0],
    ["both with straighten and aspect", { vertical_deg: 9, horizontal_deg: 7, aspect: 12 }, 2.5],
    ["a part of the angles", { vertical_deg: 20, horizontal_deg: -10, amount: 80 }, -4],
    ["aspect alone", { aspect: -30 }, 1],
  ];

  // The crop canvas is the box of the turned camera's picture before Straighten, which the turn splits anew: the outline is the same
  // shape, elsewhere on a canvas of another size.
  it.each(cases)("%s: the corrected outline turned is the outline of the turned correction", (_name, over, angle) => {
    const p = { ...NO_PERSPECTIVE, ...over };
    const before = outlineFor(p, angle, CANVAS);
    const turned = turnPerspective(p, angle, FOCAL, CANVAS);
    const after = outlineFor(turned.perspective, turned.angle_deg, { width: CANVAS.height, height: CANVAS.width });
    // Corner k of the turned picture is corner k − 1 of the one before.
    const expected = turnedOutline(before);
    const shift = [after.corners[0]![0] - expected[3]![0], after.corners[0]![1] - expected[3]![1]];
    after.corners.forEach(([x, y], k) => {
      const [ex, ey] = expected[(k + 3) % 4]!;
      expect(x - shift[0]!).toBeCloseTo(ex, 5);
      expect(y - shift[1]!).toBeCloseTo(ey, 5);
    });
    expect(after.size.width / after.size.height).toBeCloseTo(CANVAS.height / CANVAS.width, 12);
    expect(turned.perspective.aspect).toBe(-p.aspect || 0);
  });

  it("four turns are the correction again", () => {
    let p: Perspective = { ...NO_PERSPECTIVE, vertical_deg: 11, horizontal_deg: -6, aspect: 8, amount: 90 };
    let angle = 1.5;
    let canvas = CANVAS;
    for (let i = 0; i < 4; i++) {
      const t = turnPerspective(p, angle, FOCAL, canvas);
      [p, angle, canvas] = [t.perspective, t.angle_deg, { width: canvas.height, height: canvas.width }];
    }
    expect(p.vertical_deg).toBeCloseTo(11, 8);
    expect(p.horizontal_deg).toBeCloseTo(-6, 8);
    expect(p.aspect).toBe(8);
    expect(angle).toBeCloseTo(1.5, 8);
  });

  it("exchanges the kinds of the lines; a lines-only correction keeps Straighten", () => {
    const line: PerspectiveLine = { kind: "vertical", from: [0.1, 0.1], to: [0.1, 0.9] };
    const t = turnPerspective({ ...NO_PERSPECTIVE, lines: [line] }, 2, FOCAL, CANVAS);
    expect(t.perspective.lines).toEqual([{ ...line, kind: "level" }]);
    expect(t.angle_deg).toBe(2);
    expect(t.perspective.vertical_deg).toBe(0);
  });

  it("at Amount 0 the sliders still change places", () => {
    const t = turnPerspective({ ...NO_PERSPECTIVE, vertical_deg: 10, amount: 0 }, 0, FOCAL, CANVAS);
    expect(Math.abs(t.perspective.horizontal_deg)).toBeCloseTo(10, 8);
    expect(t.perspective.vertical_deg).toBeCloseTo(0, 8);
  });
});

describe("what the crop keeps", () => {
  it("is nothing with angles and Aspect at 0 and no line, whatever Amount says", () => {
    expect(storedPerspective(null)).toBeNull();
    expect(storedPerspective({ ...NO_PERSPECTIVE, amount: 40 })).toBeNull();
    expect(storedPerspective({ ...NO_PERSPECTIVE, aspect: 1 })).not.toBeNull();
    expect(storedPerspective({ ...NO_PERSPECTIVE, lines: [{ kind: "level", from: [0, 0], to: [1, 0] }] })).not.toBeNull();
    expect(correctionOf({ ...NO_PERSPECTIVE, vertical_deg: 10, amount: 0 }, FOCAL)).toBeNull();
  });
});

describe("the lines", () => {
  const line = (kind: PerspectiveLine["kind"], n: number): PerspectiveLine => ({ kind, from: [n / 10, 0], to: [n / 10, 1] });
  const [v1, v2, v3, l1] = [line("vertical", 1), line("vertical", 2), line("vertical", 3), line("level", 4)];

  it("ships with both kinds together off", () => expect(MIXED_LINES).toBe(false));

  it.each([true, false])("a third line of a kind replaces the older (mixed %s)", (mixed) => {
    expect(addLine([], v1, mixed)).toEqual([v1]);
    expect(addLine([v1], v2, mixed)).toEqual([v1, v2]);
    expect(addLine([v1, v2], v3, mixed)).toEqual([v2, v3]);
  });

  it("with both kinds off a line of the other kind replaces the lines that are there", () => {
    expect(addLine([v1, v2], l1, false)).toEqual([l1]);
  });

  it("with both kinds on up to two of each are kept", () => {
    const l2 = line("level", 5);
    expect(addLine([v1, v2], l1, true)).toEqual([v1, v2, l1]);
    expect(addLine(addLine([v1, v2], l1, true), l2, true)).toEqual([v1, v2, l1, l2]);
  });

  it("is vertical nearer to upright, level otherwise", () => {
    expect(kindOf([0, 0], [10, 30])).toBe("vertical");
    expect(kindOf([0, 0], [30, 10])).toBe("level");
    expect(kindOf([0, 30], [0, 0])).toBe("vertical");
  });

  it("names lines and ends as seen", () => {
    expect(lineName([v1, l1, v2], 2)).toBe("Vertical line 2");
    expect(lineName([v1, l1, v2], 1)).toBe("Level line 1");
    expect(endName("vertical", [0, 5], [0, 50])).toBe("top end");
    expect(endName("vertical", [0, 50], [0, 5])).toBe("bottom end");
    expect(endName("level", [5, 0], [50, 0])).toBe("left end");
    expect(endName("level", [50, 0], [5, 0])).toBe("right end");
  });

  it("finds where two lines meet", () => {
    expect(meeting([0, 0], [1, 1], [0, 2], [1, 1.5])).toEqual([4 / 3, 4 / 3]);
    expect(meeting([0, 0], [1, 0], [0, 1], [1, 1])).toBeNull();
  });
});
