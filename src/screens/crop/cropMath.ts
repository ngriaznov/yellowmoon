/**
 * The geometry of the crop panel (`docs/11-ui.md` §Crop). Rectangles are in image coordinates
 * normalised to [0, 1]², as `crop.rect` is. A "pixel ratio" is width ÷ height measured in the
 * photo's pixels; a rectangle's own width ÷ height is in normalised units, and the two differ by
 * the photo's aspect (`imageAspect`).
 */
import type { CropAspect, NormRect, Orientation } from "../../api/types";

export type Rect = NormRect;

/** The whole photo. */
export const FULL_RECT: Rect = { x: 0, y: 0, width: 1, height: 1 };

/** Smallest side of a crop, as a share of the photo. */
export const MIN_CROP = 0.05;

const EPS = 1e-6;
const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/** Width ÷ height of the photo after its orientation: a quarter turn swaps the sides. */
export function imageAspectOf(widthPx: number, heightPx: number, orientation: Orientation | number): number {
  const turned = orientation % 180 !== 0;
  const w = turned ? heightPx : widthPx;
  const h = turned ? widthPx : heightPx;
  return h > 0 ? w / h : 1.5;
}

/**
 * Where a picture of aspect `imageAspect` sits in a cell of aspect `cellAspect` when it is
 * letterboxed (`object-fit: contain`), as fractions of the cell.
 */
export function fitInCell(cellAspect: number, imageAspect: number): Rect {
  if (imageAspect >= cellAspect) {
    const height = cellAspect / imageAspect;
    return { x: 0, y: (1 - height) / 2, width: 1, height };
  }
  const width = imageAspect / cellAspect;
  return { x: (1 - width) / 2, y: 0, width, height: 1 };
}

/** True when two rectangles are the same to a thousandth. */
export const sameRect = (a: Rect, b: Rect): boolean =>
  Math.abs(a.x - b.x) < 1e-3 && Math.abs(a.y - b.y) < 1e-3 && Math.abs(a.width - b.width) < 1e-3 && Math.abs(a.height - b.height) < 1e-3;

/** A rectangle's width ÷ height in the photo's pixels. */
export const rectRatioPx = (rect: Rect, imageAspect: number): number => (rect.width / rect.height) * imageAspect;

/**
 * The width ÷ height in pixels an aspect preset asks for, or null for Free. `Original` is the
 * photo's own; the others follow the shape the crop already has (a landscape crop stays
 * landscape: 4:5 becomes 5:4).
 */
export function presetRatio(aspect: CropAspect, imageAspect: number, landscape: boolean): number | null {
  const base = { free: null, original: imageAspect, square: 1, four_by_five: 4 / 5, sixteen_by_nine: 16 / 9 }[aspect];
  if (base === null || aspect === "original" || aspect === "square") return base;
  return landscape ? Math.max(base, 1 / base) : Math.min(base, 1 / base);
}

/** The largest rectangle of pixel ratio `ratioPx` that fits inside `rect`, centred in it. */
export function fitRatio(rect: Rect, ratioPx: number, imageAspect: number): Rect {
  const ratioN = ratioPx / imageAspect; // width ÷ height in normalised units
  let width = rect.width;
  let height = width / ratioN;
  if (height > rect.height) {
    height = rect.height;
    width = height * ratioN;
  }
  return { x: rect.x + (rect.width - width) / 2, y: rect.y + (rect.height - height) / 2, width, height };
}

/** The rectangle after the photo turns a quarter turn clockwise: where the same part of the picture is now. */
export function rotateRect90(rect: Rect): Rect {
  return { x: 1 - (rect.y + rect.height), y: rect.x, width: rect.height, height: rect.width };
}

/** Which part of the frame a handle holds. */
export type Handle = "nw" | "n" | "ne" | "e" | "se" | "s" | "sw" | "w";

/** The eight handles, clockwise from the top left. */
export const HANDLES: readonly Handle[] = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

/** Where a handle sits on a rectangle, in the same normalised units. */
export function handlePoint(rect: Rect, handle: Handle): { x: number; y: number } {
  const x = handle.includes("w") ? rect.x : handle.includes("e") ? rect.x + rect.width : rect.x + rect.width / 2;
  const y = handle.includes("n") ? rect.y : handle.includes("s") ? rect.y + rect.height : rect.y + rect.height / 2;
  return { x, y };
}

/** Keeps a rectangle inside the photo by sliding it, without changing its size. */
export function keepInside(rect: Rect): Rect {
  const width = Math.min(1, rect.width);
  const height = Math.min(1, rect.height);
  return { x: clamp(rect.x, 0, 1 - width), y: clamp(rect.y, 0, 1 - height), width, height };
}

/** Moves a rectangle by a distance in normalised units, stopping at the edges of the photo. */
export function moveRect(rect: Rect, dx: number, dy: number): Rect {
  return keepInside({ ...rect, x: rect.x + dx, y: rect.y + dy });
}

/**
 * Where an arrow key takes a corner handle that moves it by (`dx`, `dy`), one of them 0. With the shape locked the other side of the point
 * follows the one the key moves: {@link resizeRect} takes the larger side of a point, so a point moved along one axis alone would never
 * make the frame smaller.
 */
export function nudgedCorner(start: Rect, handle: Handle, dx: number, dy: number, ratioPx: number | null, imageAspect: number): { x: number; y: number } {
  const from = handlePoint(start, handle);
  if (ratioPx === null || handle.length !== 2) return { x: from.x + dx, y: from.y + dy };
  const ratioN = ratioPx / imageAspect;
  const east = handle.includes("e") ? 1 : -1;
  const south = handle.includes("s") ? 1 : -1;
  const width = dx !== 0 ? start.width + east * dx : (start.height + south * dy) * ratioN;
  return { x: from.x + east * (width - start.width), y: from.y + south * (width / ratioN - start.height) };
}

/**
 * Drags one handle of `start` to the point `to`. With `ratioPx` set the shape is locked: a corner
 * keeps the opposite corner still and follows the pointer along the diagonal; an edge moves and
 * the other side grows or shrinks about the middle. Without it every handle just moves its own
 * edges. The result stays inside the photo and is never smaller than `MIN_CROP` a side.
 */
export function resizeRect(
  start: Rect,
  handle: Handle,
  to: { x: number; y: number },
  ratioPx: number | null,
  imageAspect: number,
  min: number = MIN_CROP,
): Rect {
  const left0 = start.x;
  const top0 = start.y;
  const right0 = start.x + start.width;
  const bottom0 = start.y + start.height;
  const pointer = { x: clamp(to.x, 0, 1), y: clamp(to.y, 0, 1) };

  if (ratioPx === null) {
    let left = left0;
    let top = top0;
    let right = right0;
    let bottom = bottom0;
    if (handle.includes("w")) left = clamp(pointer.x, 0, right0 - min);
    if (handle.includes("e")) right = clamp(pointer.x, left0 + min, 1);
    if (handle.includes("n")) top = clamp(pointer.y, 0, bottom0 - min);
    if (handle.includes("s")) bottom = clamp(pointer.y, top0 + min, 1);
    return { x: left, y: top, width: right - left, height: bottom - top };
  }

  const ratioN = ratioPx / imageAspect; // width ÷ height, normalised
  const isCorner = handle.length === 2;
  if (isCorner) {
    const east = handle.includes("e");
    const south = handle.includes("s");
    const anchorX = east ? left0 : right0;
    const anchorY = south ? top0 : bottom0;
    let width = Math.max(Math.abs(pointer.x - anchorX), Math.abs(pointer.y - anchorY) * ratioN);
    // The room between the anchor and the photo's edges, along each axis.
    const roomX = east ? 1 - anchorX : anchorX;
    const roomY = south ? 1 - anchorY : anchorY;
    // Both sides stay at least `min`: the width by itself, and the height through the ratio.
    width = Math.max(width, min, min * ratioN);
    width = Math.min(width, roomX, roomY * ratioN);
    const height = width / ratioN;
    return { x: east ? anchorX : anchorX - width, y: south ? anchorY : anchorY - height, width, height };
  }

  const centerX = start.x + start.width / 2;
  const centerY = start.y + start.height / 2;
  if (handle === "e" || handle === "w") {
    const edge = handle === "e" ? pointer.x : left0;
    const fixed = handle === "e" ? left0 : pointer.x;
    let width = handle === "e" ? edge - fixed : right0 - pointer.x;
    // The height follows the width about the middle, so it must still fit above and below.
    const maxHeight = 2 * Math.min(centerY, 1 - centerY);
    width = clamp(width, min * Math.max(1, ratioN), Math.min(handle === "e" ? 1 - left0 : right0, maxHeight * ratioN));
    const height = width / ratioN;
    return { x: handle === "e" ? left0 : right0 - width, y: centerY - height / 2, width, height };
  }
  let height = handle === "s" ? pointer.y - top0 : bottom0 - pointer.y;
  const maxWidth = 2 * Math.min(centerX, 1 - centerX);
  height = clamp(height, min * Math.max(1, 1 / ratioN), Math.min(handle === "s" ? 1 - top0 : bottom0, maxWidth / ratioN));
  const width = height * ratioN;
  return { x: centerX - width / 2, y: handle === "s" ? top0 : bottom0 - height, width, height };
}

/** True when the rectangle is the whole photo. */
export const isFullRect = (rect: Rect): boolean => sameRect(rect, FULL_RECT) || (rect.width > 1 - EPS && rect.height > 1 - EPS);

// No border in photos (the owner's decision of 2026-10-22, `docs/11-ui.md` §Crop): a straightened photo leaves empty corners on its
// canvas, and the frame must never reach them. The geometry is the core's (`ym_core::pipeline::geometry`): the canvas is the photo after
// its quarter turns, W × H pixels; an output point q of the canvas samples p = c + L(q − c) about the centre c = (W/2, H/2), where
// L(dx, dy) = (cos θ·dx + sin θ·dy, −sin θ·dx + cos θ·dy) and θ is the straighten angle (clockwise positive, y down). A p outside the
// canvas is black. A frame is inside when its four corners sample the photo at least `FIT_MARGIN_PX` from its edge, and it lies on the
// canvas; at θ = 0 it only has to lie on the canvas.

/** The canvas: the photo after its quarter turns, in its full-resolution pixels. */
export interface Canvas {
  width: number;
  height: number;
}

/**
 * How far, in canvas pixels at full resolution, a straightened frame keeps from the edge of the photo: the reduced views round their
 * sides to whole pixels, and the margin keeps their corners filled too (`ym_core::pipeline::geometry::FIT_MARGIN_PX`).
 */
export const FIT_MARGIN_PX = 2;

/** The largest straighten angle that counts as none, in degrees (the core's `ANGLE_EPS_DEG`). */
const ANGLE_EPS_DEG = 1e-9;

/** How far past a bound, in pixels, a corner may be and still count as inside: floating-point noise, not a margin. */
const INSIDE_TOLERANCE_PX = 1e-6;

/** The canvas of a photo of `widthPx × heightPx` turned by `orientation`: a quarter turn swaps the sides. */
export function canvasOf(widthPx: number, heightPx: number, orientation: Orientation | number): Canvas {
  const turned = orientation % 180 !== 0;
  return turned ? { width: heightPx, height: widthPx } : { width: widthPx, height: heightPx };
}

/** Clamps a rectangle to [0, 1]² as the core does: the corner first, then the size. */
function clampToUnit(rect: Rect): Rect {
  const x = clamp(rect.x, 0, 1);
  const y = clamp(rect.y, 0, 1);
  return { x, y, width: clamp(rect.width, 0, 1 - x), height: clamp(rect.height, 0, 1 - y) };
}

/** The straighten map of a canvas: its linear part, its centre and the bounds a sample must keep to. */
interface Straighten {
  cos: number;
  sin: number;
  w: number;
  h: number;
  m: number;
}

function straightenOf(angleDeg: number, canvas: Canvas, marginPx: number): Straighten {
  // As Rust's `f64::to_radians` rounds it.
  const t = angleDeg * (Math.PI / 180);
  const { width: w, height: h } = canvas;
  return { cos: Math.cos(t), sin: Math.sin(t), w, h, m: clamp(marginPx, 0, 0.25 * Math.min(w, h)) };
}

/** Where the canvas point (x, y), in pixels, samples the photo. */
function sampleAt(g: Straighten, x: number, y: number): [number, number] {
  const dx = x - g.w / 2;
  const dy = y - g.h / 2;
  return [g.cos * dx + g.sin * dy + g.w / 2, -g.sin * dx + g.cos * dy + g.h / 2];
}

/** The four corners of a rectangle in canvas pixels. */
function cornersPx(rect: Rect, canvas: Canvas): Array<[number, number]> {
  const left = rect.x * canvas.width;
  const top = rect.y * canvas.height;
  const right = (rect.x + rect.width) * canvas.width;
  const bottom = (rect.y + rect.height) * canvas.height;
  return [
    [left, top],
    [right, top],
    [right, bottom],
    [left, bottom],
  ];
}

const usable = (canvas: Canvas): boolean => canvas.width > 0 && canvas.height > 0;

/**
 * True when the frame shows no empty corner of the photo straightened by `angleDeg` (the rule of `docs/11-ui.md` §Crop): it lies in
 * [0, 1]², and unless the angle is 0 its four corners sample the photo at least `marginPx` from its edge.
 */
export function isInside(rect: Rect, angleDeg: number, canvas: Canvas, marginPx: number = FIT_MARGIN_PX, outline: Outline | null = null): boolean {
  if (outline) return insideOutline(rect, outline, marginPx);
  const tol = INSIDE_TOLERANCE_PX / Math.max(1, canvas.width, canvas.height);
  const onCanvas = rect.x >= -tol && rect.y >= -tol && rect.x + rect.width <= 1 + tol && rect.y + rect.height <= 1 + tol;
  if (!onCanvas) return false;
  if (Math.abs(angleDeg) < ANGLE_EPS_DEG || !usable(canvas)) return true;
  const g = straightenOf(angleDeg, canvas, marginPx);
  const lo = g.m - INSIDE_TOLERANCE_PX;
  return cornersPx(rect, canvas).every(([x, y]) => {
    const [px, py] = sampleAt(g, x, y);
    return px >= lo && px <= g.w - lo && py >= lo && py <= g.h - lo;
  });
}

/**
 * `rect` made to lie inside the photo straightened by `angleDeg`, so that the picture has no empty corner: the same function as the
 * core's `fit_inside` (`ym_core::pipeline::geometry`), step for step.
 *
 * The frame is clamped to [0, 1]² (the corner, then the size). At an angle of 0 that is all, so the whole photo stays exactly the whole
 * photo. Otherwise it shrinks about its own centre, keeping its shape in pixels, by as little as makes its four corners sample the photo at
 * least `marginPx` from its edge and keeps it on the canvas: each corner moves linearly with the scale, so every bound gives its limit
 * directly. A frame already inside is returned as it is. A frame whose centre samples outside the photo becomes the largest frame of its
 * shape centred on the canvas, fitted the same way.
 */
export function fitInside(rect: Rect, angleDeg: number, canvas: Canvas, marginPx: number = FIT_MARGIN_PX): Rect {
  const r = clampToUnit(rect);
  if (Math.abs(angleDeg) < ANGLE_EPS_DEG || !usable(canvas) || r.width <= 0 || r.height <= 0) return r;
  const g = straightenOf(angleDeg, canvas, marginPx);
  const { w, h, m } = g;
  /** The largest scale (at most 1) of the frame centred at (cx, cy) with half sides (a, b) in pixels; null when its centre samples outside. */
  const scale = (cx: number, cy: number, a: number, b: number): number | null => {
    const [px, py] = sampleAt(g, cx, cy);
    if (px < m || px > w - m || py < m || py > h - m) return null;
    let s = 1;
    const limit = (start: number, step: number, lo: number, hi: number): void => {
      if (step > 0) s = Math.min(s, (hi - start) / step);
      else if (step < 0) s = Math.min(s, (lo - start) / step);
    };
    for (const [sx, sy] of [
      [-1, -1],
      [1, -1],
      [-1, 1],
      [1, 1],
    ] as const) {
      const dx = g.cos * sx * a + g.sin * sy * b;
      const dy = -g.sin * sx * a + g.cos * sy * b;
      limit(px, dx, m, w - m);
      limit(py, dy, m, h - m);
      // The canvas itself, unturned.
      limit(cx, sx * a, 0, w);
      limit(cy, sy * b, 0, h);
    }
    return Math.max(s, 0);
  };
  const frame = (cx: number, cy: number, a: number, b: number, s: number): Rect => ({
    x: (cx - s * a) / w,
    y: (cy - s * b) / h,
    width: (2 * s * a) / w,
    height: (2 * s * b) / h,
  });
  const a = 0.5 * r.width * w;
  const b = 0.5 * r.height * h;
  const cx = (r.x + 0.5 * r.width) * w;
  const cy = (r.y + 0.5 * r.height) * h;
  const s = scale(cx, cy, a, b);
  if (s !== null) return s >= 1 ? r : clampToUnit(frame(cx, cy, a, b, s));
  // The centre is outside: the frame of the same shape that fills the canvas, centred, fitted.
  const ratio = a / b;
  const [a2, b2] = ratio >= w / h ? [0.5 * w, (0.5 * w) / ratio] : [0.5 * h * ratio, 0.5 * h];
  // The canvas centre samples itself, which the margin's cap of a quarter of the shorter side keeps inside.
  const s2 = scale(0.5 * w, 0.5 * h, a2, b2) ?? 0;
  return clampToUnit(frame(0.5 * w, 0.5 * h, a2, b2, s2));
}

/** The rectangle a share `t` of the way from `from` to `to`. */
const lerpRect = (from: Rect, to: Rect, t: number): Rect => ({
  x: from.x + t * (to.x - from.x),
  y: from.y + t * (to.y - from.y),
  width: from.width + t * (to.width - from.width),
  height: from.height + t * (to.height - from.height),
});

/**
 * The frame as far from `from` towards `to` as it can go and stay inside: the largest t in [0, 1] for which the rectangle a share t of the
 * way is inside. Every corner, and where it samples the photo, moves linearly with t, and the inside of the photo is convex, so every
 * bound gives its limit directly (the closed form of a bisection between the two). `from` is taken to be inside.
 */
function towards(from: Rect, to: Rect, angleDeg: number, canvas: Canvas, marginPx: number, outline: Outline | null): Rect {
  if (isInside(to, angleDeg, canvas, marginPx, outline)) return to;
  if (outline) return towardsInOutline(from, to, outline, marginPx);
  let t = 1;
  const limit = (start: number, step: number, lo: number, hi: number): void => {
    if (step > 0) t = Math.min(t, (hi - start) / step);
    else if (step < 0) t = Math.min(t, (lo - start) / step);
  };
  const a = cornersPx(from, canvas);
  const b = cornersPx(to, canvas);
  const level = Math.abs(angleDeg) < ANGLE_EPS_DEG || !usable(canvas);
  const g = straightenOf(level ? 0 : angleDeg, canvas, level ? 0 : marginPx);
  for (let k = 0; k < 4; k++) {
    const [ax, ay] = a[k]!;
    const [bx, by] = b[k]!;
    // On the canvas.
    limit(ax, bx - ax, 0, canvas.width);
    limit(ay, by - ay, 0, canvas.height);
    if (level) continue;
    // Where it samples the photo.
    const [pax, pay] = sampleAt(g, ax, ay);
    const [pbx, pby] = sampleAt(g, bx, by);
    limit(pax, pbx - pax, g.m, g.w - g.m);
    limit(pay, pby - pay, g.m, g.h - g.m);
  }
  return lerpRect(from, to, Math.max(0, t));
}

/**
 * A frame moved or resized by a drag or an arrow key (`to`), kept inside the photo straightened by `angleDeg` (`docs/11-ui.md` §Crop).
 * `from` is the frame shown before the step, which is inside. A `to` that is inside is returned as it is, so at an angle of 0 (where
 * `moveRect` and `resizeRect` already keep to the photo) nothing changes. Otherwise:
 *
 * - With the shape locked and the size changing (a handle of a frame with an aspect), the frame goes as far towards `to` as it can along
 *   the straight way between the two, which keeps the shape and the handle's anchor.
 * - Otherwise (a move, or a handle of a Free frame) it goes as far as it can across first and then up or down, so a frame pushed against a
 *   slanted edge slides along it instead of stopping where it first touches.
 */
export function constrainFrame(
  from: Rect,
  to: Rect,
  angleDeg: number,
  canvas: Canvas,
  lockShape: boolean,
  marginPx: number = FIT_MARGIN_PX,
  outline: Outline | null = null,
): Rect {
  if (isInside(to, angleDeg, canvas, marginPx, outline)) return to;
  const resized = Math.abs(to.width - from.width) > 1e-12 || Math.abs(to.height - from.height) > 1e-12;
  if (lockShape && resized) return towards(from, to, angleDeg, canvas, marginPx, outline);
  const across = towards(from, { x: to.x, y: from.y, width: to.width, height: from.height }, angleDeg, canvas, marginPx, outline);
  return towards(across, { x: across.x, y: to.y, width: across.width, height: to.height }, angleDeg, canvas, marginPx, outline);
}

/** The straighten angle as the label of the slider: "0°", "+1.5°", "−12.0°". */
export function angleLabel(degrees: number): string {
  if (Math.abs(degrees) < 0.05) return "0°";
  return `${degrees > 0 ? "+" : "−"}${Math.abs(degrees).toFixed(1)}°`;
}

// ---------------------------------------------------------------------------
// Perspective correction (`docs/40-perspective.md` sections 2 and 3): the port of `ym_core::pipeline::perspective`, step for step.
// The page works the crop canvas and the photo's outline out by itself, in every frame of a drag; positions on the photo are the core's.
// ---------------------------------------------------------------------------

/** The diagonal of a 36 x 24 mm frame, millimetres. */
const DIAGONAL_35MM_MM = 43.27;
/** The 35 mm equivalent focal length of a file that says nothing usable. */
const DEFAULT_FOCAL_35MM = 35;
export const MAX_ANGLE_DEG = 30;
export const MAX_AMOUNT_PCT = 120;
export const MAX_ASPECT = 50;
export const MAX_STRAIGHTEN_DEG = 45;
/** The least third coordinate of a corner, as a part of the centre's. */
const MIN_CORNER_W = 0.5;
/** The largest crop canvas, as a factor of the photo's canvas. */
export const MAX_FACTOR = 2;
const LIMIT_STEPS = 60;

/** The four sliders and the focal length in canvas diagonals (`PhotoSummary.focal_diagonals`). */
export interface Correction {
  vertical_deg: number;
  horizontal_deg: number;
  amount: number;
  aspect: number;
  focal_diagonals: number;
}

export type Point = [number, number];
/** A 3 x 3 projective map, row-major. */
export type Matrix = [[number, number, number], [number, number, number], [number, number, number]];

/** A correction on one canvas: the maps and the crop canvas. */
export interface CorrectionPlan {
  /** `K Rx Ry K^-1`: canvas pixels to pixels of the corrected plane. */
  forward: Matrix;
  /** The inverse. */
  inverse: Matrix;
  /** The centre of the corrected photo's bounding box: where Straighten turns. */
  centre: Point;
  /** The Aspect's factors of width and height. */
  stretch: Point;
  /** The crop canvas, pixels: `factor` times the canvas. */
  size: Canvas;
  factor: number;
  /** The corrected corners from `centre`, before Straighten and the Aspect. */
  corners: [Point, Point, Point, Point];
  /** The angles applied (Amount and limits included), degrees. */
  vertical_deg: number;
  horizontal_deg: number;
  /** The limits were reached: the angles were scaled back. */
  limited: boolean;
}

/** The photo as a convex four-sided outline on the crop canvas, and the canvas itself, which a frame is a fraction of. */
export interface Outline {
  corners: [Point, Point, Point, Point];
  size: Canvas;
}

const bounded = (v: number, max: number): number => (Number.isNaN(v) ? 0 : clamp(v, -max, max));

/** The values held to the sliders' ranges, as `Correction::new`. */
export function normaliseCorrection(c: Correction): Correction {
  return {
    vertical_deg: bounded(c.vertical_deg, MAX_ANGLE_DEG),
    horizontal_deg: bounded(c.horizontal_deg, MAX_ANGLE_DEG),
    amount: Number.isNaN(c.amount) ? 100 : clamp(c.amount, 0, MAX_AMOUNT_PCT),
    aspect: bounded(c.aspect, MAX_ASPECT),
    focal_diagonals:
      Number.isFinite(c.focal_diagonals) && c.focal_diagonals > 0 ? clamp(c.focal_diagonals, 0.05, 200) : DEFAULT_FOCAL_35MM / DIAGONAL_35MM_MM,
  };
}

const rad = (deg: number): number => deg * (Math.PI / 180);
const deg = (r: number): number => r * (180 / Math.PI);

/** The applied angles before the limits, radians. */
function appliedAngles(c: Correction): Point {
  const a = c.amount / 100;
  return [rad(a * c.vertical_deg), rad(a * c.horizontal_deg)];
}

/** No applied angle and no Aspect: the photo stays as it is. */
export function isIdentity(c: Correction): boolean {
  const n = normaliseCorrection(c);
  const [v, h] = appliedAngles(n);
  return [v, h, n.aspect].every((x) => !(Math.abs(x) >= 1e-11));
}

/** `Rx(v) Ry(h)`. */
export function rotation(v: number, h: number): Matrix {
  const [sv, cv] = [Math.sin(v), Math.cos(v)];
  const [sh, ch] = [Math.sin(h), Math.cos(h)];
  return [
    [ch, 0, sh],
    [sv * sh, cv, -sv * ch],
    [-cv * sh, sv, cv * ch],
  ];
}

/** The product `b · a`: the map that applies `a` first. */
export function compose(a: Matrix, b: Matrix): Matrix {
  return [0, 1, 2].map((r) => [0, 1, 2].map((c) => b[r]![0] * a[0]![c]! + b[r]![1] * a[1]![c]! + b[r]![2] * a[2]![c]!)) as unknown as Matrix;
}

/** `(X, Y, W)` of a point. */
export const homogeneous = (m: Matrix, x: number, y: number): [number, number, number] => [
  m[0][0] * x + m[0][1] * y + m[0][2],
  m[1][0] * x + m[1][1] * y + m[1][2],
  m[2][0] * x + m[2][1] * y + m[2][2],
];

/** The image of a point, or null where its third coordinate is not positive. */
export function project(m: Matrix, x: number, y: number): Point | null {
  const [px, py, w] = homogeneous(m, x, y);
  return w > 0 ? [px / w, py / w] : null;
}

/** The corrected photo at the part `t` of the angles, and whether it is within the limits. */
function planAt(c: Correction, canvas: Canvas, t: number): [CorrectionPlan, boolean] {
  const { width: w, height: h } = canvas;
  const f = c.focal_diagonals * Math.hypot(w, h);
  const [v, u] = appliedAngles(c);
  const r = rotation(t * v, t * u);
  const transposed: Matrix = [
    [r[0][0], r[1][0], r[2][0]],
    [r[0][1], r[1][1], r[2][1]],
    [r[0][2], r[1][2], r[2][2]],
  ];
  const shift = (x: number, y: number): Matrix => [
    [1, 0, x],
    [0, 1, y],
    [0, 0, 1],
  ];
  const scale = (x: number, y: number): Matrix => [
    [x, 0, 0],
    [0, y, 0],
    [0, 0, 1],
  ];
  const chain = (rot: Matrix): Matrix =>
    compose(compose(compose(compose(shift(-0.5 * w, -0.5 * h), scale(1 / f, 1 / f)), rot), scale(f, f)), shift(0.5 * w, 0.5 * h));
  const forward = chain(r);
  const inverse = chain(transposed);
  const centreW = homogeneous(forward, 0.5 * w, 0.5 * h)[2];
  let within = true;
  const lo: Point = [Infinity, Infinity];
  const hi: Point = [-Infinity, -Infinity];
  const corners = (
    [
      [0, 0],
      [w, 0],
      [w, h],
      [0, h],
    ] as const
  ).map(([x, y]) => {
    const [px, py, pw] = homogeneous(forward, x, y);
    within = within && pw >= MIN_CORNER_W * centreW;
    const q: Point = [px / pw, py / pw];
    for (const k of [0, 1] as const) {
      lo[k] = Math.min(lo[k], q[k]);
      hi[k] = Math.max(hi[k], q[k]);
    }
    return q;
  });
  const e = c.aspect / 100;
  const ax = Math.pow(2, -e);
  const ay = Math.pow(2, e);
  const factor = Math.max((ax * (hi[0] - lo[0])) / w, (ay * (hi[1] - lo[1])) / h, 1);
  within = within && factor <= MAX_FACTOR;
  const centre: Point = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
  const plan: CorrectionPlan = {
    forward,
    inverse,
    centre,
    stretch: [ax, ay],
    size: { width: factor * w, height: factor * h },
    factor,
    corners: corners.map(([x, y]): Point => [x - centre[0], y - centre[1]]) as CorrectionPlan["corners"],
    vertical_deg: deg(t * v),
    horizontal_deg: deg(t * u),
    limited: false,
  };
  return [plan, within];
}

/** The corrected photo on a canvas, within the limits of `docs/40` section 2.5. Null for an empty canvas. */
export function planOf(correction: Correction, canvas: Canvas): CorrectionPlan | null {
  if (!(Number.isFinite(canvas.width) && Number.isFinite(canvas.height) && usable(canvas))) return null;
  const c = normaliseCorrection(correction);
  const [full, within] = planAt(c, canvas, 1);
  if (within) return full;
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < LIMIT_STEPS; i++) {
    const mid = 0.5 * (lo + hi);
    if (planAt(c, canvas, mid)[1]) lo = mid;
    else hi = mid;
  }
  const plan = planAt(c, canvas, lo)[0];
  plan.limited = true;
  return plan;
}

/** The outline of the corrected photo on the crop canvas after Straighten by `angleDeg` (clockwise) and the Aspect. */
export function outlineOf(plan: CorrectionPlan, angleDeg: number): Outline {
  const t = rad(bounded(angleDeg, 360));
  const [s, c] = [Math.sin(t), Math.cos(t)];
  const [ax, ay] = plan.stretch;
  const mx = 0.5 * plan.size.width;
  const my = 0.5 * plan.size.height;
  return {
    corners: plan.corners.map(([x, y]): Point => [mx + ax * (c * x - s * y), my + ay * (s * x + c * y)]) as Outline["corners"],
    size: plan.size,
  };
}

/** `n · p <= d`, `n` a unit vector. */
interface HalfPlane {
  nx: number;
  ny: number;
  d: number;
}

/** The photo's four edges moved in by the margin, then the crop canvas's four. Null for a shape with nothing in it. */
function halfPlanes(outline: Outline, marginPx: number): HalfPlane[] | null {
  const { width: w, height: h } = outline.size;
  const c = outline.corners;
  if (!(c.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])) && Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0)) return null;
  const m = Number.isNaN(marginPx) ? 0 : clamp(marginPx, 0, 0.25 * Math.min(w, h));
  let area = 0;
  for (let k = 0; k < 4; k++) area += c[k]![0] * c[(k + 1) % 4]![1] - c[(k + 1) % 4]![0] * c[k]![1];
  if (area === 0) return null;
  const sign = area < 0 ? -1 : 1;
  const out: HalfPlane[] = [];
  for (let k = 0; k < 4; k++) {
    const a = c[k]!;
    const b = c[(k + 1) % 4]!;
    const ex = b[0] - a[0];
    const ey = b[1] - a[1];
    const len = Math.sqrt(ex * ex + ey * ey);
    if (len <= 0) return null;
    const nx = (sign * ey) / len;
    const ny = (-sign * ex) / len;
    out.push({ nx, ny, d: nx * a[0] + ny * a[1] - m });
  }
  out.push({ nx: -1, ny: 0, d: 0 }, { nx: 1, ny: 0, d: w }, { nx: 0, ny: -1, d: 0 }, { nx: 0, ny: 1, d: h });
  return out;
}

/** The corner first, then the size, as the core's `clamped`. */
function clamped(r: Rect): Rect {
  const unit = (v: number): number => (Number.isNaN(v) ? 0 : clamp(v, 0, 1));
  const x = unit(r.x);
  const y = unit(r.y);
  return { x, y, width: Math.min(unit(r.width), 1 - x), height: Math.min(unit(r.height), 1 - y) };
}

/**
 * `rect` (fractions of the crop canvas) shrunk about its own centre, keeping its shape in pixels, by as little as puts it inside the
 * outline and the canvas: the core's `fit_in_outline`.
 */
export function fitInOutline(rect: Rect, outline: Outline, marginPx: number = FIT_MARGIN_PX): Rect {
  const r = clamped(rect);
  const planes = halfPlanes(outline, marginPx);
  if (!planes || r.width <= 0 || r.height <= 0) return r;
  const { width: w, height: h } = outline.size;
  const scale = (cx: number, cy: number, a: number, b: number): number | null => {
    let s = 1;
    for (let k = 0; k < planes.length; k++) {
      const p = planes[k]!;
      const room = p.d - (p.nx * cx + p.ny * cy);
      if (k < 4 && room < 0) return null;
      const reach = Math.abs(p.nx) * a + Math.abs(p.ny) * b;
      if (reach > 0) s = Math.min(s, room / reach);
    }
    return Math.max(s, 0);
  };
  const frame = (cx: number, cy: number, a: number, b: number, s: number): Rect =>
    clamped({ x: (cx - s * a) / w, y: (cy - s * b) / h, width: (2 * s * a) / w, height: (2 * s * b) / h });
  const a = 0.5 * r.width * w;
  const b = 0.5 * r.height * h;
  const cx = (r.x + 0.5 * r.width) * w;
  const cy = (r.y + 0.5 * r.height) * h;
  const s = scale(cx, cy, a, b);
  if (s !== null) return s >= 1 - 1e-12 ? r : frame(cx, cy, a, b, s);
  const ratio = a / b;
  const [a2, b2] = ratio >= w / h ? [0.5 * w, (0.5 * w) / ratio] : [0.5 * h * ratio, 0.5 * h];
  const s2 = scale(0.5 * w, 0.5 * h, a2, b2);
  return s2 !== null ? frame(0.5 * w, 0.5 * h, a2, b2, s2) : largestInOutline(ratio, outline, marginPx);
}

/**
 * The largest frame of `ratioPx` (width over height, in pixels) inside the outline and the crop canvas: the core's
 * `largest_in_outline`. Three unknowns and eight edges: every triple is tried; of equally large frames, the middle one.
 */
export function largestInOutline(ratioPx: number, outline: Outline, marginPx: number = FIT_MARGIN_PX): Rect {
  const empty: Rect = { x: 0.5, y: 0.5, width: 0, height: 0 };
  const planes = halfPlanes(outline, marginPx);
  if (!planes) return empty;
  const { width: w, height: h } = outline.size;
  const r = Number.isFinite(ratioPx) && ratioPx > 0 ? clamp(ratioPx, 1e-3, 1e3) : w / h;
  // g · (cx, cy, k) <= d, k half the frame's height.
  type V = [number, number, number];
  const g = planes.map((p): V => [p.nx, p.ny, Math.abs(p.nx) * r + Math.abs(p.ny)]);
  const tolerance = 1e-9 * Math.max(w, h);
  const det3 = (a: V, b: V, c: V): number =>
    a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  const found: V[] = [];
  for (let i = 0; i < 8; i++)
    for (let j = i + 1; j < 8; j++)
      for (let k = j + 1; k < 8; k++) {
        const rows: [V, V, V] = [g[i]!, g[j]!, g[k]!];
        const det = det3(...rows);
        if (Math.abs(det) < 1e-9) continue;
        const d: V = [planes[i]!.d, planes[j]!.d, planes[k]!.d];
        const s = [0, 1, 2].map((column) => {
          const m = rows.map((row, n) => row.map((v, c) => (c === column ? d[n]! : v)) as V) as [V, V, V];
          return det3(...m) / det;
        }) as V;
        if (s[2] >= 0 && g.every((row, n) => row[0] * s[0] + row[1] * s[1] + row[2] * s[2] <= planes[n]!.d + tolerance)) found.push(s);
      }
  const best = found.reduce((most, s) => Math.max(most, s[2]), 0);
  const lo: Point = [Infinity, Infinity];
  const hi: Point = [-Infinity, -Infinity];
  for (const s of found) {
    if (s[2] < best - tolerance) continue;
    for (const k of [0, 1] as const) {
      lo[k] = Math.min(lo[k], s[k]);
      hi[k] = Math.max(hi[k], s[k]);
    }
  }
  if (!Number.isFinite(lo[0]) || !Number.isFinite(lo[1])) return empty;
  const cx = 0.5 * (lo[0] + hi[0]);
  const cy = 0.5 * (lo[1] + hi[1]);
  return clamped({ x: (cx - best * r) / w, y: (cy - best) / h, width: (2 * best * r) / w, height: (2 * best) / h });
}

/** On the canvas and inside the outline with its margin. */
function insideOutline(rect: Rect, outline: Outline, marginPx: number): boolean {
  const planes = halfPlanes(outline, marginPx);
  if (!planes) return true;
  const corners = cornersPx(rect, outline.size);
  return planes.every((p) => corners.every(([x, y]) => p.nx * x + p.ny * y <= p.d + INSIDE_TOLERANCE_PX));
}

/** {@link towards} against an outline: every corner moves linearly with t, and every bound gives its limit directly. */
function towardsInOutline(from: Rect, to: Rect, outline: Outline, marginPx: number): Rect {
  const planes = halfPlanes(outline, marginPx);
  if (!planes) return to;
  let t = 1;
  const a = cornersPx(from, outline.size);
  const b = cornersPx(to, outline.size);
  for (const p of planes)
    for (let k = 0; k < 4; k++) {
      const start = p.nx * a[k]![0] + p.ny * a[k]![1];
      const step = p.nx * b[k]![0] + p.ny * b[k]![1] - start;
      if (step > 0) t = Math.min(t, (p.d - start) / step);
    }
  return lerpRect(from, to, Math.max(0, t));
}
