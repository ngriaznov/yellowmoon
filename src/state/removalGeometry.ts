/**
 * What a removal looks like on the photo (`docs/37` §2.2, §2.5; OR-17): the shapes of its hole as the settings give them, the source outline of a Heal (the hole moved
 * by the source's offset), the maths of a drag, and the keys' steps. Pure, in the photo frame: the page never converts between the photo and the screen, the core's
 * `viewport_map_points` does (`RemovalHandles`). Lengths are fractions of the long edge `L`, as every size of the node is.
 */
import type { Removal, RemovalSelect, RemovalStroke } from "../api/types";
import { fromIso, toIso } from "../screens/nodes/maskGeometry";
import type { FrameUnits, Pt } from "../screens/nodes/maskGeometry";

/** A Spot's radius range (`docs/37` §6.1), as fractions of the long edge. */
export const SPOT_RADIUS_RANGE: readonly [number, number] = [0.0005, 0.1];

/** A click of the Spot tool with no drag makes a spot of this radius: 0.4 % of the long edge (`docs/37` §2.2). */
export const DEFAULT_SPOT_RADIUS = 0.004;

/** A source offset is held to this many long edges each way (`docs/37` §6.1). */
export const SOURCE_REACH = 0.3;

/** A drag of the Spot tool shorter than this on screen (CSS pixels) is a click: the spot has the starting radius. */
export const SPOT_DRAG_MIN_PX = 3;

/** How far the arrow keys move a handle on screen (CSS pixels), ten times as far with Shift (`docs/23` §7.6, as the mask handles and the light's). */
export const NUDGE_PX = 1;

/** How many points of a long brush stroke the outline is drawn with at most: the outline is a picture, the stroke keeps all its points. */
export const MAX_DRAWN_POINTS = 400;

/** How far Grow reaches past the selection's edge: ±1 of the field is ±1 % of the long edge (`docs/37` §2.4). */
export const GROW_REACH = 0.01;

/** A shape of a hole, in the photo frame. */
export type Shape =
  /** A round shape (a Spot): its centre and radius in long edges. */
  | { kind: "circle"; centre: Pt; radius: number }
  /** A painted band (a Brush's stroke): the points of its path and its width in long edges. */
  | { kind: "band"; points: Pt[]; width: number }
  /** A closed outline (what the core says of an Object's hole). */
  | { kind: "poly"; points: Pt[] };

const clamp = (n: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, n));
const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** The radius of a Spot's hole: its radius and what Grow adds (never less than the smallest spot). */
export const spotReach = (select: Extract<RemovalSelect, { kind: "spot" }>): number => Math.max(SPOT_RADIUS_RANGE[0], select.radius + select.grow * GROW_REACH);

/** Every `n`-th point of a long path, the first and the last always kept: what the outline is drawn with. */
export function thinned(points: readonly Pt[], limit = MAX_DRAWN_POINTS): Pt[] {
  if (points.length <= limit) return [...points];
  const step = Math.ceil(points.length / limit);
  const out = points.filter((_, i) => i % step === 0);
  const last = points[points.length - 1];
  if (last && out[out.length - 1] !== last) out.push(last);
  return out;
}

/**
 * The shapes of a removal's hole as the settings say. A Spot is a circle, a Brush is its painted strokes (an eraser stroke takes paint away, which a path cannot
 * draw, so only the painting is outlined), an Object is the outline the core gave (`removalHoles`) or nothing: its points and box are drawn instead, by the
 * layer, for the selected one.
 */
export function shapesOf(removal: Removal, hole: ReadonlyArray<ReadonlyArray<Pt>> | undefined): Shape[] {
  const select = removal.select;
  if (select.kind === "spot") return [{ kind: "circle", centre: select.center, radius: spotReach(select) }];
  if (select.kind === "brush") {
    return select.strokes
      .filter((s: RemovalStroke) => !s.erase && s.points.length > 0)
      .map((s) => ({ kind: "band" as const, points: thinned(s.points), width: Math.max(0.0005, s.size + 2 * select.grow * GROW_REACH) }));
  }
  return (hole ?? []).filter((ring) => ring.length >= 3).map((ring) => ({ kind: "poly" as const, points: thinned(ring) }));
}

/** The points of a shape that decide where it is. */
export function pointsOf(shape: Shape): Pt[] {
  return shape.kind === "circle" ? [shape.centre] : shape.points;
}

/** The middle of the box round all the shapes, in the photo frame; null when there is no shape. */
export function centreOf(shapes: readonly Shape[], units: FrameUnits): Pt | null {
  const flat = shapes.flatMap((s) => pointsOf(s).map((p) => toIso(p, units)));
  if (flat.length === 0) return null;
  const xs = flat.map((p) => p[0]);
  const ys = flat.map((p) => p[1]);
  return fromIso([(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2], units);
}

/** A point moved by an offset given in long edges. */
export function moved(point: Pt, offset: readonly [number, number], units: FrameUnits): Pt {
  return [point[0] + offset[0] / units.w, point[1] + offset[1] / units.h];
}

/** A shape moved by an offset given in long edges: the hole's shape where the source's texture comes from (`docs/37` §2.3). */
export function shifted(shape: Shape, offset: readonly [number, number], units: FrameUnits): Shape {
  if (shape.kind === "circle") return { ...shape, centre: moved(shape.centre, offset, units) };
  return { ...shape, points: shape.points.map((p) => moved(p, offset, units)) };
}

/** The offset to a point from another, in long edges (the unit of a source's offset), held to the stored range and to four decimals. */
export function offsetBetween(from: Pt, to: Pt, units: FrameUnits): [number, number] {
  const a = toIso(from, units);
  const b = toIso(to, units);
  return [round4(clamp(b[0] - a[0], -SOURCE_REACH, SOURCE_REACH)), round4(clamp(b[1] - a[1], -SOURCE_REACH, SOURCE_REACH))];
}

/** The distance between two photo-frame points in long edges. */
export function lengthBetween(a: Pt, b: Pt, units: FrameUnits): number {
  const p = toIso(a, units);
  const q = toIso(b, units);
  return Math.hypot(q[0] - p[0], q[1] - p[1]);
}

/** A place held to the photo frame and to four decimals. */
export const holdPoint = (p: Pt): Pt => [round4(clamp(p[0], 0, 1)), round4(clamp(p[1], 0, 1))];

/** A Spot's radius from a drag: the distance from its centre to the pointer, held to the stored range and to five decimals. */
export function spotRadiusFrom(centre: Pt, to: Pt, units: FrameUnits): number {
  return Math.round(clamp(lengthBetween(centre, to, units), SPOT_RADIUS_RANGE[0], SPOT_RADIUS_RANGE[1]) * 1e5) / 1e5;
}

/**
 * A Spot's Size on a 1 to 100 slider (`docs/37` §2.2, "Size"): the radius's range 0.0005 to 0.1 of the long edge is a factor of 200, so the slider is logarithmic (each
 * step is the same share of the size, and the smallest spots, dust, are not squeezed into the first pixel of the track). Not rounded, so the knob never jumps.
 */
export const spotSizeSlider = (radius: number): number => (100 * Math.log(clamp(radius, SPOT_RADIUS_RANGE[0], SPOT_RADIUS_RANGE[1]) / SPOT_RADIUS_RANGE[0])) / Math.log(SPOT_RADIUS_RANGE[1] / SPOT_RADIUS_RANGE[0]);

/** The radius (five decimals) of a slider value, the inverse of {@link spotSizeSlider}. */
export const spotSizeField = (value: number): number =>
  Math.round(clamp(SPOT_RADIUS_RANGE[0] * Math.pow(SPOT_RADIUS_RANGE[1] / SPOT_RADIUS_RANGE[0], clamp(value, 0, 100) / 100), SPOT_RADIUS_RANGE[0], SPOT_RADIUS_RANGE[1]) * 1e5) / 1e5;

/** A Spot's radius from a length on screen (CSS pixels) and how long a long edge is on screen (CSS pixels), held to the stored range and to five decimals. */
export function spotRadiusFromPx(px: number, pxPerLongEdge: number): number {
  return Math.round(clamp(px / Math.max(1e-6, pxPerLongEdge), SPOT_RADIUS_RANGE[0], SPOT_RADIUS_RANGE[1]) * 1e5) / 1e5;
}

/** What the arrow keys do to a handle: the step on screen in CSS pixels, or null for any other key. */
export function nudgeOf(key: string, shift: boolean): [number, number] | null {
  const unit = NUDGE_PX * (shift ? 10 : 1);
  switch (key) {
    case "ArrowRight":
      return [unit, 0];
    case "ArrowLeft":
      return [-unit, 0];
    case "ArrowDown":
      return [0, unit];
    case "ArrowUp":
      return [0, -unit];
    default:
      return null;
  }
}

/** The removal's hole has a source to show: a Heal, with an offset the person set or one the core chose. Fill has none. */
export function sourceOffsetOf(removal: Removal, chosen: readonly [number, number] | undefined): [number, number] | null {
  if (removal.source.mode === "offset") return [removal.source.offset[0], removal.source.offset[1]];
  return chosen ? [chosen[0], chosen[1]] : null;
}
