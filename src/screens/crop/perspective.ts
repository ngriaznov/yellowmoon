/**
 * The Perspective card of the Crop panel as plain functions (`docs/40-perspective.md` §1 to §4.2): the draft's correction, the lines
 * drawn on the photo and the words the card says. The geometry itself is in `cropMath.ts`.
 */
import type { Perspective, PerspectiveLine, PerspectiveLineKind } from "../../api/types";
import { compose, isIdentity, MAX_ANGLE_DEG, MAX_STRAIGHTEN_DEG, planOf, rotation } from "./cropMath";
import type { Canvas, Correction, Matrix } from "./cropMath";

/** off until the first release after 27 March 2027 (docs/40, question 35) */
export const MIXED_LINES = false;

/** The sentences the card says (approved by the owner, `docs/40` question 37). */
export const PERSPECTIVE_LINES = {
  draw: "Drag along an edge that should be upright or level.",
  crossing: "These two lines cross. Draw them along edges that run the same way.",
  limit: "This is as far as the photo can be corrected.",
  short: "That line is too short. Draw a longer one.",
} as const;

/** The correction with everything at rest. */
export const NO_PERSPECTIVE: Perspective = { vertical_deg: 0, horizontal_deg: 0, amount: 100, aspect: 0, lines: [] };

/** What the crop keeps: nothing with both angles and Aspect at 0 and no line, whatever Amount says (`docs/40` §4). */
export function storedPerspective(p: Perspective | null | undefined): Perspective | null {
  return p && (p.vertical_deg !== 0 || p.horizontal_deg !== 0 || p.aspect !== 0 || p.lines.length > 0) ? p : null;
}

/** The numbers the photo is corrected by, or null when it is left as it is. `focalDiagonals` is the photo's. */
export function correctionOf(p: Perspective | null | undefined, focalDiagonals: number): Correction | null {
  if (!p) return null;
  const c: Correction = { vertical_deg: p.vertical_deg, horizontal_deg: p.horizontal_deg, amount: p.amount, aspect: p.aspect, focal_diagonals: focalDiagonals };
  return isIdentity(c) ? null : c;
}

/** The same lines with upright and level exchanged: what a quarter turn does to them. */
export const turnLines = (lines: PerspectiveLine[]): PerspectiveLine[] => lines.map((l) => ({ ...l, kind: l.kind === "vertical" ? "level" : "vertical" }));

const transpose = (m: Matrix): Matrix => [
  [m[0][0], m[1][0], m[2][0]],
  [m[0][1], m[1][1], m[2][1]],
  [m[0][2], m[1][2], m[2][2]],
];

/** A rotation about the view by `t` radians, clockwise with `y` down: Straighten's. */
const roll = (t: number): Matrix => [
  [Math.cos(t), -Math.sin(t), 0],
  [Math.sin(t), Math.cos(t), 0],
  [0, 0, 1],
];

const QUARTER: Matrix = [
  [0, -1, 0],
  [1, 0, 0],
  [0, 0, 1],
];

const tidy = (v: number): number => (Math.abs(v) < 1e-9 ? 0 : v);
const held = (v: number, max: number): number => Math.min(max, Math.max(-max, tidy(v)));
const DEG = Math.PI / 180;

/** `Rz(straighten) · Rx(v) · Ry(h)` (degrees) turned a quarter clockwise, written again in the same form. */
function turnedAngles(v: number, h: number, straighten: number): { v: number; h: number; straighten: number } {
  // The matrix product b · a is `compose(a, b)`.
  const camera = compose(rotation(v * DEG, h * DEG), roll(straighten * DEG));
  const turned = compose(compose(transpose(QUARTER), camera), QUARTER);
  const v2 = Math.asin(Math.min(1, Math.max(-1, turned[2][1])));
  const h2 = Math.atan2(-turned[2][0], turned[2][2]);
  const rest = compose(transpose(rotation(v2, h2)), turned);
  return { v: v2 / DEG, h: h2 / DEG, straighten: Math.atan2(rest[1][0], rest[0][0]) / DEG };
}

/**
 * The correction and Straighten after a quarter turn clockwise of the corrected picture as it is seen (`docs/40` §4.2): the turned
 * camera written again on the new canvas, Aspect with its sign changed, the lines with their kinds exchanged. `canvas` is the photo's
 * canvas before the turn. Where the limits hold the angles back, the ones applied are the ones turned.
 */
export function turnPerspective(p: Perspective, straightenDeg: number, focalDiagonals: number, canvas: Canvas): { perspective: Perspective; angle_deg: number } {
  const a = p.amount / 100;
  const correction = correctionOf(p, focalDiagonals);
  const plan = correction ? planOf(correction, canvas) : null;
  const flipped = { amount: p.amount, aspect: tidy(-p.aspect), lines: turnLines(p.lines) };
  // With no angle applied the sliders are turned by themselves, and Straighten stays.
  const turns = plan && a > 0;
  const t = turns ? turnedAngles(plan.vertical_deg, plan.horizontal_deg, straightenDeg) : turnedAngles(p.vertical_deg, p.horizontal_deg, 0);
  const by = turns ? a : 1;
  return {
    perspective: { ...flipped, vertical_deg: held(t.v / by, MAX_ANGLE_DEG), horizontal_deg: held(t.h / by, MAX_ANGLE_DEG) },
    angle_deg: turns ? held(t.straighten, MAX_STRAIGHTEN_DEG) : straightenDeg,
  };
}

// ---------------------------------------------------------------------------
// Lines
// ---------------------------------------------------------------------------

/** What a line drawn from `a` to `b` on the screen should become: nearer to upright is vertical, the others level. */
export const kindOf = (a: [number, number], b: [number, number]): PerspectiveLineKind => (Math.abs(b[1] - a[1]) >= Math.abs(b[0] - a[0]) ? "vertical" : "level");

/**
 * The lines with `line` added: a third of a kind replaces the older of that kind (question 38). Without `mixed` a line of the other
 * kind replaces the lines that are there.
 */
export function addLine(lines: PerspectiveLine[], line: PerspectiveLine, mixed: boolean = MIXED_LINES): PerspectiveLine[] {
  const kept = mixed ? lines : lines.filter((l) => l.kind === line.kind);
  const same = kept.filter((l) => l.kind === line.kind);
  const older = same.length >= 2 ? same[0] : undefined;
  return [...kept.filter((l) => l !== older), line];
}

/** A line's number among those of its kind, from 1, oldest first. */
export const numberOf = (lines: PerspectiveLine[], index: number): number => lines.slice(0, index + 1).filter((l) => l.kind === lines[index]!.kind).length;

/** "Vertical line 1", "Level line 2". */
export const lineName = (lines: PerspectiveLine[], index: number): string => `${lines[index]!.kind === "vertical" ? "Vertical" : "Level"} line ${numberOf(lines, index)}`;

/** The name of an end on the screen, from where both ends are drawn: "top end" and "bottom end", or "left end" and "right end". */
export function endName(kind: PerspectiveLineKind, here: [number, number], there: [number, number]): string {
  const axis = kind === "vertical" ? 1 : 0;
  const first = here[axis] < there[axis] || (here[axis] === there[axis] && here[1 - axis]! <= there[1 - axis]!);
  if (kind === "vertical") return first ? "top end" : "bottom end";
  return first ? "left end" : "right end";
}

/** Where the lines through `a`, `b` and through `c`, `d` meet, or null for parallel ones. */
export function meeting(a: [number, number], b: [number, number], c: [number, number], d: [number, number]): [number, number] | null {
  const [rx, ry] = [b[0] - a[0], b[1] - a[1]];
  const [sx, sy] = [d[0] - c[0], d[1] - c[1]];
  const det = rx * sy - ry * sx;
  if (Math.abs(det) < 1e-9) return null;
  const t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / det;
  return [a[0] + t * rx, a[1] + t * ry];
}
