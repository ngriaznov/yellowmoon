/**
 * The mock's side of the perspective correction (`docs/40`): where a point of the photo is drawn on the crop canvas, and a small solver
 * from lines to angles, enough for the browser build and the tests. The app's answers are the core's.
 */
import { SVG_HEIGHT, SVG_WIDTH } from "../fixtures/scenes";
import { correctionOf, NO_PERSPECTIVE } from "../screens/crop/perspective";
import { canvasOf, outlineOf, planOf, project, rotation } from "../screens/crop/cropMath";
import type { Canvas, CorrectionPlan } from "../screens/crop/cropMath";
import type { Perspective, PerspectiveLine, PerspectiveSolve } from "./types";

/** The focal length of every photo of the mock, in canvas diagonals: 35 mm. */
export const MOCK_FOCAL_DIAGONALS = 35 / 43.27;

/** A point of the photo as the camera oriented it (fractions) on the canvas after the person's turn (fractions), and back. */
export function turnedPoint(x: number, y: number, orientation: number): [number, number] {
  switch (((orientation % 360) + 360) % 360) {
    case 90:
      return [1 - y, x];
    case 180:
      return [1 - x, 1 - y];
    case 270:
      return [y, 1 - x];
    default:
      return [x, y];
  }
}

/** The crop canvas of a correction after Straighten, and the maps between the photo's canvas (pixels) and it (fractions). */
export interface CanvasMap {
  size: Canvas;
  toCrop: (x: number, y: number) => [number, number];
  fromCrop: (u: number, v: number) => [number, number] | null;
}

export function canvasMap(canvas: Canvas, perspective: Perspective | null | undefined, angleDeg: number): CanvasMap {
  const rest = { ...NO_PERSPECTIVE, focal_diagonals: MOCK_FOCAL_DIAGONALS };
  const plan = planOf(correctionOf(perspective, MOCK_FOCAL_DIAGONALS) ?? rest, canvas) as CorrectionPlan;
  const { size } = outlineOf(plan, angleDeg);
  const t = (angleDeg * Math.PI) / 180;
  const [c, s] = [Math.cos(t), Math.sin(t)];
  const [ax, ay] = plan.stretch;
  return {
    size,
    toCrop: (x, y) => {
      const [px, py] = project(plan.forward, x, y) ?? [x, y];
      const [dx, dy] = [px - plan.centre[0], py - plan.centre[1]];
      return [0.5 + (ax * (c * dx - s * dy)) / size.width, 0.5 + (ay * (s * dx + c * dy)) / size.height];
    },
    fromCrop: (u, v) => {
      const [x, y] = [((u - 0.5) * size.width) / ax, ((v - 0.5) * size.height) / ay];
      return project(plan.inverse, plan.centre[0] + c * x + s * y, plan.centre[1] - s * x + c * y);
    },
  };
}

/** The warp of the browser build's picture (`previewSvg`): the scene's canvas in its own units. */
export function previewWarp(orientation: number, perspective: Perspective, angleDeg: number): CanvasMap {
  return canvasMap(canvasOf(SVG_WIDTH, SVG_HEIGHT, orientation), perspective, angleDeg);
}

const cross = (a: number[], b: number[]): [number, number, number] => [a[1]! * b[2]! - a[2]! * b[1]!, a[2]! * b[0]! - a[0]! * b[2]!, a[0]! * b[1]! - a[1]! * b[0]!];

/** Solves a small symmetric system by elimination; null where it is singular. */
function solveSystem(m: number[][], b: number[]): number[] | null {
  const rows = m.map((row, i) => [...row, b[i]!]);
  for (let k = 0; k < rows.length; k++) {
    const pivot = rows[k]![k]!;
    if (Math.abs(pivot) < 1e-15) return null;
    for (let i = 0; i < rows.length; i++) {
      if (i === k) continue;
      const f = rows[i]![k]! / pivot;
      rows[i] = rows[i]!.map((v, j) => v - f * rows[k]![j]!);
    }
  }
  return rows.map((row, i) => row[rows.length]! / row[i]!);
}

/** `solve_perspective` of the mock: damped Gauss-Newton from all angles at 0. */
export function mockSolvePerspective(canvas: Canvas, lines: PerspectiveLine[], orientation: number, aspect: number): PerspectiveSolve {
  const { width: w, height: h } = canvas;
  const diagonal = Math.hypot(w, h);
  const placed = lines.map((l) => {
    const at = ([x, y]: [number, number]): [number, number] => {
      const [u, v] = turnedPoint(x, y, orientation);
      return [u * w, v * h];
    };
    return { kind: l.kind, from: at(l.from), to: at(l.to) };
  });
  if (placed.some((l) => !(Math.hypot(l.to[0] - l.from[0], l.to[1] - l.from[1]) > 0.01 * diagonal))) return { kind: "too_short" };
  for (const [i, a] of placed.entries())
    for (const b of placed.slice(i + 1).filter((b) => b.kind === a.kind)) {
      const line = (l: typeof a): number[] => cross([...l.from, 1], [...l.to, 1]);
      const [x, y, z] = cross(line(a), line(b));
      if (z !== 0 && x / z >= 0 && x / z <= w && y / z >= 0 && y / z <= h) return { kind: "crossing" };
    }
  const f = MOCK_FOCAL_DIAGONALS * diagonal;
  const normals = placed.map((l) => {
    const ray = ([x, y]: [number, number]): number[] => [(x - w / 2) / f, (y - h / 2) / f, 1];
    const n = cross(ray(l.from), ray(l.to));
    const length = Math.hypot(...n);
    return { kind: l.kind, n: n.map((v) => v / length) };
  });
  const many = lines.length > 1;
  const free = [many && lines.some((l) => l.kind === "vertical"), many && lines.some((l) => l.kind === "level"), true];
  const range = [30, 30, 45].map((d) => (d * Math.PI) / 180);
  const residuals = (x: number[]): number[] => {
    const r = rotation(x[0]!, x[1]!);
    const [s, c] = [Math.sin(x[2]!), Math.cos(x[2]!)];
    const out = normals.map(({ kind, n }) => {
      const t = r.map((row) => row[0] * n[0]! + row[1] * n[1]! + row[2] * n[2]!);
      return kind === "vertical" ? s * t[0]! + c * t[1]! : c * t[0]! - s * t[1]!;
    });
    return [...out, ...x.map((v) => v * 1e-3)];
  };
  const moving = [0, 1, 2].filter((k) => free[k]);
  let x = [0, 0, 0];
  for (let step = 0; step < 40; step++) {
    const r = residuals(x);
    const columns = moving.map((k) => {
      const [a, b] = [1e-6, -1e-6].map((d) => residuals(x.map((v, j) => (j === k ? v + d : v))));
      return a!.map((v, i) => (v - b![i]!) / 2e-6);
    });
    const dot = (a: number[], b: number[]): number => a.reduce((sum, v, i) => sum + v * b[i]!, 0);
    const delta = solveSystem(
      columns.map((a, i) => columns.map((b, j) => dot(a, b) + (i === j ? 1e-9 : 0))),
      columns.map((a) => -dot(a, r)),
    );
    if (!delta) break;
    x = x.map((v, k) => {
      const i = moving.indexOf(k);
      return i < 0 ? v : Math.min(range[k]!, Math.max(-range[k]!, v + Math.max(-0.1, Math.min(0.1, delta[i]!))));
    });
  }
  const [vertical_deg, horizontal_deg, straighten_deg] = x.map((v) => (Math.abs(v) < 1e-9 ? 0 : (v * 180) / Math.PI)) as [number, number, number];
  const plan = planOf({ vertical_deg, horizontal_deg, amount: 100, aspect, focal_diagonals: MOCK_FOCAL_DIAGONALS }, canvas);
  const limited = Math.abs(vertical_deg) >= 30 - 1e-6 || Math.abs(horizontal_deg) >= 30 - 1e-6 || (plan?.limited ?? false);
  return { kind: "solved", vertical_deg, horizontal_deg, straighten_deg, limited };
}
