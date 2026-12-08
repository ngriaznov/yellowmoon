import { describe, expect, it } from "vitest";
import { beamRadius, coneRadius, heldRho, placeOf, reachLength, ringLength } from "./RelightHandles";

const DEPTH = { f_tilde: 1.39, aspect: 1.5 };

describe("the Reach ring's radius (docs/36 §2.4, RL-16b)", () => {
  it("is R / rho: a surface twice as far shows the ring half as big", () => {
    expect(reachLength(25)).toBeCloseTo(0.5, 12);
    expect(ringLength(25, 1)).toBeCloseTo(0.5, 12);
    expect(ringLength(25, 2)).toBeCloseTo(0.25, 12);
    expect(ringLength(25, 0.5)).toBeCloseTo(1, 12);
    // R keeps its floor of 0.02 long edges before the division.
    expect(ringLength(0, 1)).toBeCloseTo(0.02, 12);
    expect(ringLength(0, 4)).toBeCloseTo(0.005, 12);
  });

  it("is the median distance's drawing with no answer, for sky and for anything that is not a number", () => {
    for (const none of [null, undefined, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(heldRho(none)).toBe(1);
      expect(ringLength(25, none)).toBeCloseTo(0.5, 12);
    }
  });

  it("holds rho to the stored range, 1/64 to 64, so the ring is never zero or huge", () => {
    expect(heldRho(1000)).toBe(64);
    expect(heldRho(0)).toBe(1 / 64);
    expect(heldRho(-3)).toBe(1 / 64);
    expect(ringLength(25, 1000)).toBeCloseTo(0.5 / 64, 12);
    expect(ringLength(25, 0)).toBeCloseTo(0.5 * 64, 12);
    expect(ringLength(25, 0.3)).toBeCloseTo(0.5 / 0.3, 12);
  });
});

describe("the beam's outline (docs/36 §2.4, RL-16b)", () => {
  const medianDepth = { ...DEPTH, source: 1, target: 1 };

  it("places a point at rho (a, b, -f~) in long edges, the long edge being the unit", () => {
    expect(placeOf([0.5, 0.5], 1, DEPTH)).toEqual([0, 0, -1.39]);
    const [x, y, z] = placeOf([1, 0], 2, DEPTH);
    expect(x).toBeCloseTo(1, 12);
    expect(y).toBeCloseTo(-2 * 0.5 / 1.5, 12);
    expect(z).toBeCloseTo(-2.78, 12);
    // A tall frame: the short side is the width.
    const [tx, ty] = placeOf([1, 1], 1, { f_tilde: 1.39, aspect: 0.5 });
    expect(tx).toBeCloseTo(0.25, 12);
    expect(ty).toBeCloseTo(0.5, 12);
  });

  it("is the flat median-distance outline for a source on the axis and rho 1 under both handles", () => {
    const lateral = Math.hypot(0.2, 0.1);
    const t: [number, number] = [0.5 + 0.2, 0.5 + 0.1 * 1.5];
    const r = beamRadius([0.5, 0.5], t, 25, 50, medianDepth);
    expect(r).toBeCloseTo(coneRadius(lateral, 25, 50), 12);
  });

  it("is d tan(half the beam) over rho at the target: a far target is a smaller outline, a near one a larger", () => {
    const at = (target: number) => beamRadius([0.5, 0.5], [0.5, 0.5], 20, 60, { ...DEPTH, source: 1, target });
    // Straight down the axis: the light is Height in front of the surface at rho 1, and the target is at rho_t: d = f (rho_t - 1) + Height.
    const tan = Math.tan((30 * Math.PI) / 180);
    expect(at(1)).toBeCloseTo(0.2 * tan, 12);
    const far = Math.abs(1.39 * (2 - 1) + 0.2) * tan;
    expect(at(2)).toBeCloseTo(far / 2, 12);
    const near = Math.abs(1.39 * (0.5 - 1) + 0.2) * tan;
    expect(at(0.5)).toBeCloseTo(near / 0.5, 12);
  });

  it("falls back to rho 1 under a handle on the sky", () => {
    const sky = beamRadius([0.3, 0.2], [0.6, 0.6], 25, 50, { ...DEPTH, source: null, target: null });
    expect(sky).toBeCloseTo(beamRadius([0.3, 0.2], [0.6, 0.6], 25, 50, { ...DEPTH, source: 1, target: 1 }), 12);
  });
});
