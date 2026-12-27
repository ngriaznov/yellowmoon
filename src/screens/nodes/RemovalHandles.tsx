import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import type { Removal, PhotoSummary, ResolvedSettings } from "../../api/types";
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from "@/components/glass/context-menu";
import { usePointerDrag } from "../../components";
import { useAppState } from "../../state/context";
import { BOX_MIN_PX, boxPrompt } from "../../state/objectMask";
import {
  centreOf,
  GROW_REACH,
  holdPoint,
  nudgeOf,
  offsetBetween,
  shapesOf,
  shifted,
  SPOT_DRAG_MIN_PX,
  SPOT_RADIUS_RANGE,
  sourceOffsetOf,
  spotRadiusFrom,
  spotRadiusFromPx,
} from "../../state/removalGeometry";
import type { Shape } from "../../state/removalGeometry";
import { hasSource, REMOVAL_TEXT } from "../../state/removalUi";
import type { RemovalPhase, RemovalTool } from "../../state/removalUi";
import type { AppStore } from "../../state/store";
import { BrushLayer } from "./BrushLayer";
import { frameUnits } from "./maskGeometry";
import type { Pt } from "./maskGeometry";
import { ObjectLayer } from "./ObjectLayer";
import { deleteAndKeepFocus } from "./RemovalTab";

/** What the page needs to draw an Object Removal node on the photo: the node, its removals, the selected one and the tool. */
export interface RemovalTarget {
  node: number;
  removals: readonly Removal[];
  /** The selected removal's id: the chosen one, else the last (the panel's rule), or null when there is none. */
  selected: number | null;
  /** The Tools card's tool. */
  tool: RemovalTool;
  /** The tool takes the press (Esc turns it off; the outlines and the handles stay). */
  on: boolean;
}

export interface RemovalHandlesProps extends RemovalTarget {
  store: AppStore;
  photo: PhotoSummary;
  rs: ResolvedSettings;
  /** The cell's size in CSS pixels: a new size, like a new frame, asks the core where everything is drawn. */
  cell: { width: number; height: number };
}

/** A shape as the core placed it, in CSS pixels from the cell's corner. */
type Drawn = { kind: "circle"; centre: Pt; radius: number } | { kind: "band"; points: Pt[]; width: number } | { kind: "poly"; points: Pt[] };

/** One shape to place: whose it is and what it is (the hole, or the Heal's source outline). */
interface Job {
  id: number;
  role: "hole" | "source";
  shape: Shape;
}

/** What the layer draws. */
interface Drawing {
  jobs: Array<{ job: Job; drawn: Drawn | null }>;
  /** The hole's and the source's middles, joined by the line. */
  line: [Pt, Pt] | null;
}

/** The points a shape needs mapped: its own, then the probes that give its size on screen. */
function requestOf(shape: Shape, units: { w: number; h: number }): Pt[] {
  if (shape.kind === "circle") {
    const [x, y] = shape.centre;
    const dx = shape.radius / units.w;
    const dy = shape.radius / units.h;
    return [shape.centre, [x + dx, y], [x - dx, y], [x, y + dy], [x, y - dy]];
  }
  if (shape.kind === "band") {
    const [x, y] = shape.points[0] ?? [0, 0];
    const dx = shape.width / 2 / units.w;
    const dy = shape.width / 2 / units.h;
    return [...shape.points, [x + dx, y], [x - dx, y], [x, y + dy], [x, y - dy]];
  }
  return shape.points;
}

const spanOf = (centre: Pt, probes: ReadonlyArray<Pt | null>): number => {
  const spans = probes.flatMap((p) => (p ? [Math.hypot(p[0] - centre[0], p[1] - centre[1])] : []));
  return spans.length === 0 ? 0 : spans.reduce((sum, s) => sum + s, 0) / spans.length;
};

/** The shape drawn from the core's answers for `requestOf(shape)`, or null when the core could not place it (the paper round the photo). */
function drawnFrom(shape: Shape, mapped: ReadonlyArray<Pt | null>): Drawn | null {
  if (shape.kind === "circle") {
    const centre = mapped[0];
    if (!centre) return null;
    return { kind: "circle", centre, radius: Math.max(1, spanOf(centre, mapped.slice(1))) };
  }
  const n = shape.kind === "band" ? shape.points.length : mapped.length;
  const points = mapped.slice(0, n).filter((p): p is Pt => p !== null);
  if (points.length === 0) return null;
  if (shape.kind === "poly") return points.length >= 3 ? { kind: "poly", points } : null;
  const first = mapped[0];
  const half = first ? spanOf(first, mapped.slice(n)) : 0;
  return { kind: "band", points, width: Math.max(2, half * 2) };
}

const boxOf = (shapes: ReadonlyArray<Drawn | null>): { cx: number; cy: number; r: number } | null => {
  const flat = shapes.flatMap((d) => (d === null ? [] : d.kind === "circle" ? [d.centre] : d.points));
  if (flat.length === 0) return null;
  const xs = flat.map((p) => p[0]);
  const ys = flat.map((p) => p[1]);
  return { cx: (Math.min(...xs) + Math.max(...xs)) / 2, cy: (Math.min(...ys) + Math.max(...ys)) / 2, r: 0 };
};

const poly = (line: ReadonlyArray<Pt>): string => line.map(([x, y]) => `${Math.round(x * 100) / 100},${Math.round(y * 100) / 100}`).join(" ");

/** The handles that can be dragged. */
type HandleKind = "spot-centre" | "spot-radius" | "source";

/** The radius handle sits at 45° up and right of the spot, never nearer than this to its centre, so a small spot's two handles have their 24 px targets apart (WCAG 2.5.8). */
const RADIUS_HANDLE_MIN_PX = 26;
const COS45 = Math.SQRT1_2;

/**
 * The Object Removal node on the photo (`docs/37` §2.2, §2.3, §2.5; OR-17), drawn by the page over the cell as the mask handles and the light's are, at the places the
 * core maps (`viewport_map_points`: the crop, the turn and the lens are the core's; a removal follows them because it is in the photo frame).
 *
 * - **Outlines.** A thin outline round the hole of every removal that is on, the selected one brighter: a Spot's circle, a Brush's painted strokes, and for an Object the
 *   outline the core gave (`removalHoles`), else its points and box for the selected one (`ObjectLayer`). Not part of any render, export or thumbnail.
 * - **The selected removal's handles.** A Spot has its **centre** (drag moves it) and a **radius** handle (drag sizes it); a Heal has its **source**: the hole's shape moved to
 *   where the texture comes from, joined to the hole by a line, with a handle to drag (`source` becomes a manual offset). A drag is a patch per move that folds into one undo
 *   step; the arrow keys move the focused handle 1 px (10 with Shift), Delete takes the removal out (one press, one removal).
 * - **The tools.** With the tool on, **Spot**: a click places a spot of 0.4 % of the long edge, a drag from its centre sets the radius, and the cursor is a ring with a halo so
 *   it can be seen at Fit; **Brush**: `BrushLayer` with the removal's brush, a stroke joins the selected Brush removal or makes a new one (⇧ always makes a new one);
 *   **Object**: a click is a `mask_find` with the Add point or Remove point of the Tools card (⌥-click removes), a drag with Box draws a box.
 *
 * Every place is the core's: nothing in the page converts between the photo and the screen.
 */
export function RemovalHandles({ store, photo, rs, cell, node, removals, selected, tool, on }: RemovalHandlesProps) {
  const frame = useAppState((s) => s.stats);
  const zoom = useAppState((s) => s.zoom);
  const mode = useAppState((s) => s.objectMode);
  const brush = useAppState((s) => s.removalBrush);
  const startRadius = useAppState((s) => s.removalSpotRadius);
  const sources = useAppState((s) => s.removalSources[photo.id]?.[node]);
  const holes = useAppState((s) => s.removalHoles[photo.id]?.[node]);
  const phases = useAppState((s) => s.removalPhases[rs.photo_id]?.[node]) as Readonly<Record<number, RemovalPhase>> | undefined;
  const units = useMemo(() => frameUnits(photo.width_px / Math.max(1, photo.height_px)), [photo.width_px, photo.height_px]);
  const maskId = useId();
  const root = useRef<HTMLDivElement>(null);

  const visible = useMemo(() => removals.filter((r) => r.enabled), [removals]);
  const selection = removals.find((r) => r.id === selected) ?? null;

  // The shapes to place: every visible removal's hole, and the selected Heal's source outline (the hole moved by the offset).
  const { jobs, offset, holeCentre } = useMemo(() => {
    const list: Job[] = [];
    let offsetOf: [number, number] | null = null;
    let centre: Pt | null = null;
    for (const r of visible) {
      const shapes = shapesOf(r, holes?.[r.id] as ReadonlyArray<ReadonlyArray<Pt>> | undefined);
      for (const shape of shapes) list.push({ id: r.id, role: "hole", shape });
      if (r.id === selected && shapes.length > 0 && hasSource(r, phases?.[r.id])) {
        offsetOf = sourceOffsetOf(r, sources?.[r.id]);
        centre = centreOf(shapes, units);
        if (offsetOf) for (const shape of shapes) list.push({ id: r.id, role: "source", shape: shifted(shape, offsetOf, units) });
      }
    }
    return { jobs: list, offset: offsetOf, holeCentre: centre };
  }, [visible, holes, selected, phases, sources, units]);

  const [drawing, setDrawing] = useState<Drawing | null>(null);
  useEffect(() => {
    let live = true;
    if (jobs.length === 0) {
      setDrawing({ jobs: [], line: null });
      return;
    }
    const requests = jobs.map((j) => requestOf(j.shape, units));
    const flat = requests.flat();
    // The line joins the hole's middle to the source's: two more places.
    const sourceCentre = holeCentre && offset ? centreOf(jobs.filter((j) => j.role === "source").map((j) => j.shape), units) : null;
    const extra: Pt[] = holeCentre && sourceCentre ? [holeCentre, sourceCentre] : [];
    void store.mapPoints([...flat, ...extra], "photo").then((mapped) => {
      if (!live || !mapped) return;
      let at = 0;
      const placed = jobs.map((job, i) => {
        const n = (requests[i] as Pt[]).length;
        const drawn = drawnFrom(job.shape, mapped.slice(at, at + n));
        at += n;
        return { job, drawn };
      });
      const a = extra.length === 2 ? mapped[at] : null;
      const b = extra.length === 2 ? mapped[at + 1] : null;
      setDrawing({ jobs: placed, line: a && b ? [a, b] : null });
    });
    return () => {
      live = false;
    };
  }, [store, jobs, units, holeCentre, offset, cell.width, cell.height, frame, zoom, photo.id]);

  // How long a long edge is on screen at the middle of the photo, for the Spot tool's cursor (the starting radius is a fraction of it).
  const [pxPerL, setPxPerL] = useState(0);
  useEffect(() => {
    let live = true;
    if (!on || tool !== "spot") return;
    const e = 0.01;
    void store
      .mapPoints(
        [
          [0.5, 0.5],
          [0.5 + e / units.w, 0.5],
          [0.5 - e / units.w, 0.5],
          [0.5, 0.5 + e / units.h],
          [0.5, 0.5 - e / units.h],
        ],
        "photo",
      )
      .then((mapped) => {
        const c = mapped?.[0];
        if (live && c && mapped) setPxPerL(spanOf(c, mapped.slice(1)) / e);
      });
    return () => {
      live = false;
    };
  }, [store, on, tool, units, cell.width, cell.height, frame, zoom, photo.id]);

  const latest = useRef({ node, photoId: rs.photo_id, selection, units, mode, tool, holeCentre, startRadius, pxPerL });
  latest.current = { node, photoId: rs.photo_id, selection, units, mode, tool, holeCentre, startRadius, pxPerL };

  /** The pointer's place in the cell, in CSS pixels from its corner. */
  const cellPoint = (event: { clientX: number; clientY: number }, box: DOMRect | undefined = root.current?.getBoundingClientRect()): Pt =>
    box ? [event.clientX - box.left, event.clientY - box.top] : [event.clientX, event.clientY];

  // ---- the handles --------------------------------------------------------------------------------------------------------------------------------------

  const [held, setHeld] = useState<{ kind: HandleKind; at: Pt } | null>(null);
  const drag = useRef<{ kind: HandleKind; id: number; next: Pt | null; busy: boolean; last: (() => void) | null; done: Array<() => void> } | null>(null);

  /** What dragging a handle to a place of the photo changes in the removal `r`: its `select` or its `source`; null when the place is no change. */
  const editFor = (kind: HandleKind, r: Removal, place: Pt): Parameters<AppStore["changeRemoval"]>[3] | null => {
    const u = latest.current.units;
    if (kind === "spot-centre") return r.select.kind === "spot" ? { select: { ...r.select, center: holdPoint(place) } } : null;
    if (kind === "spot-radius") {
      if (r.select.kind !== "spot") return null;
      // The handle is on the hole's edge, so Grow's share comes off the distance: the stored radius is the selection's own.
      const reach = spotRadiusFrom(r.select.center, place, u) - r.select.grow * GROW_REACH;
      return { select: { ...r.select, radius: Math.round(Math.min(SPOT_RADIUS_RANGE[1], Math.max(SPOT_RADIUS_RANGE[0], reach)) * 1e5) / 1e5 } };
    }
    const centre = latest.current.holeCentre;
    return centre ? { source: { mode: "offset", offset: offsetBetween(centre, place, u) } } : null;
  };

  const write = (kind: HandleKind, id: number, place: Pt, final: boolean): (() => void) | null => {
    const r = latest.current.selection;
    if (!r || r.id !== id) return null;
    const edit = editFor(kind, r, place);
    if (!edit) return null;
    const { node: n, photoId } = latest.current;
    void store.changeRemoval(photoId, n, id, edit, final);
    return () => void store.changeRemoval(photoId, n, id, edit, true);
  };

  const run = async (g: NonNullable<typeof drag.current>): Promise<void> => {
    if (g.busy) return;
    g.busy = true;
    try {
      while (g.next) {
        const at = g.next;
        g.next = null;
        const mapped = await store.mapPoints([at], "cell");
        const place = mapped?.[0];
        // On the paper around the photo the pointer has no place in it: the handle stays where it was.
        if (!place) continue;
        g.last = write(g.kind, g.id, place, false) ?? g.last;
      }
    } finally {
      g.busy = false;
      for (const wake of g.done.splice(0)) wake();
    }
  };

  const onHandleDown = usePointerDrag({
    start: (event: ReactPointerEvent<Element>) => {
      const hit = (event.target as HTMLElement).closest<HTMLElement>("[data-removal-handle]");
      const r = latest.current.selection;
      if (!hit || !r) return false;
      const kind = hit.dataset.removalHandle as HandleKind;
      event.stopPropagation();
      event.preventDefault();
      drag.current = { kind, id: r.id, next: null, busy: false, last: null, done: [] };
      setHeld({ kind, at: cellPoint(event) });
      return true;
    },
    move: (event: PointerEvent) => {
      const g = drag.current;
      if (!g) return;
      const at = cellPoint(event);
      setHeld({ kind: g.kind, at });
      g.next = at;
      void run(g);
    },
    end: () => {
      const g = drag.current;
      drag.current = null;
      setHeld(null);
      if (!g) return;
      // The release waits for the move still being answered, then sends the last edit as the gesture's one undo step. A press that never moved changes nothing.
      const finish = (): void => g.last?.();
      if (g.busy) g.done.push(finish);
      else finish();
    },
  });

  const onHandleKey = async (event: KeyboardEvent<HTMLButtonElement>, kind: HandleKind, at: Pt): Promise<void> => {
    const r = latest.current.selection;
    if (!r) return;
    if (event.key === "Delete" || event.key === "Backspace") {
      // As in the Masks card: a key with a modifier is not this one, and a key held down takes out one removal.
      if (event.shiftKey || event.altKey || event.metaKey || event.ctrlKey) return;
      // Delete belongs to the handle: it takes the removal out and does not take the photo out of the filmstrip.
      event.preventDefault();
      event.stopPropagation();
      if (!event.repeat) void deleteAndKeepFocus(store, latest.current.photoId, latest.current.node, r.id);
      return;
    }
    const step = nudgeOf(event.key, event.shiftKey);
    if (!step) return;
    // The arrows belong to the handle: they switch no photo.
    event.preventDefault();
    event.stopPropagation();
    // The radius handle: right and up grow the spot, left and down shrink it, by that many pixels along the way out from its centre.
    let to: Pt = [at[0] + step[0], at[1] + step[1]];
    if (kind === "spot-radius" && spot) {
      const grown = Math.max(0.5, spot.radius + step[0] - step[1]);
      to = [spot.centre[0] + grown * COS45, spot.centre[1] - grown * COS45];
    }
    const mapped = await store.mapPoints([to], "cell");
    const place = mapped?.[0];
    if (place) write(kind, r.id, place, true);
  };

  // ---- the tools ----------------------------------------------------------------------------------------------------------------------------------------

  const [cursor, setCursor] = useState<Pt | null>(null);
  const [spotLive, setSpotLive] = useState<{ at: Pt; radius: number } | null>(null);
  const [band, setBand] = useState<{ from: Pt; to: Pt } | null>(null);
  const gesture = useRef<{ from: Pt; last: Pt; box: DOMRect | undefined; alt: boolean; shift: boolean; moved: boolean } | null>(null);

  const finishTool = async (g: NonNullable<typeof gesture.current>, to: Pt): Promise<void> => {
    const { node: n, photoId, tool: t, mode: m } = latest.current;
    if (t === "spot") {
      const mapped = await store.mapPoints(g.moved && Math.hypot(to[0] - g.from[0], to[1] - g.from[1]) >= SPOT_DRAG_MIN_PX ? [g.from, to] : [g.from], "cell");
      const centre = mapped?.[0];
      // A press on the paper around the photo is not a place in it: no spot.
      if (!centre) return;
      const edge = mapped?.[1];
      const { startRadius: start, pxPerL: scale } = latest.current;
      const dragged = g.moved && Math.hypot(to[0] - g.from[0], to[1] - g.from[1]) >= SPOT_DRAG_MIN_PX;
      // A drag that ends on the paper round the photo has no place in it: its length on screen, at the scale of the photo's middle, is the radius (not the starting one).
      const radius = !dragged ? start : edge ? spotRadiusFrom(centre, edge, latest.current.units) : scale > 0 ? spotRadiusFromPx(Math.hypot(to[0] - g.from[0], to[1] - g.from[1]), scale) : start;
      await store.placeSpot(photoId, n, centre, radius);
      return;
    }
    if (m === "box" && !g.alt && g.moved && Math.abs(to[0] - g.from[0]) >= BOX_MIN_PX && Math.abs(to[1] - g.from[1]) >= BOX_MIN_PX) {
      const mapped = await store.mapPoints([g.from, to], "cell");
      const a = mapped?.[0];
      const b = mapped?.[1];
      if (a && b) await store.findRemovalObject(photoId, n, boxPrompt(a, b), g.shift);
      return;
    }
    if (g.moved && Math.hypot(to[0] - g.from[0], to[1] - g.from[1]) >= BOX_MIN_PX) return;
    await store.clickRemovalObject(photoId, n, m, g.alt, g.from, g.shift);
  };

  /**
   * Forgets a press whose release never came (the pointer let go outside the window, a Ctrl-click that opened the system's menu, the window lost the focus mid-press:
   * WKWebView does not always send `pointerup` or `pointercancel` for these). Without it the gesture stays "on", the ring waits for a pointer that is already up, and
   * the cursor is gone until the photo is changed. Sends nothing.
   */
  const drop = (): void => {
    if (!gesture.current) return;
    gesture.current = null;
    setBand(null);
    setSpotLive(null);
  };
  useEffect(() => {
    window.addEventListener("blur", drop);
    return () => window.removeEventListener("blur", drop);
    // `drop` reads refs and setters only.
  }, []);

  const onToolDown = usePointerDrag({
    start: (event: ReactPointerEvent<Element>) => {
      // The press is the tool's, not the photo's: a drag does not pan the photo while the tool is on (Esc ends the tool).
      event.stopPropagation();
      event.preventDefault();
      const box = root.current?.getBoundingClientRect();
      const from = cellPoint(event, box);
      gesture.current = { from, last: from, box, alt: event.altKey, shift: event.shiftKey, moved: false };
      setCursor(from);
      if (latest.current.tool === "spot") setSpotLive({ at: from, radius: 0 });
      return true;
    },
    move: (event: PointerEvent) => {
      const g = gesture.current;
      if (!g) return;
      const to = cellPoint(event, g.box);
      g.last = to;
      const away = Math.hypot(to[0] - g.from[0], to[1] - g.from[1]);
      if (away >= 3) g.moved = true;
      if (latest.current.tool === "spot") setSpotLive({ at: g.from, radius: away >= SPOT_DRAG_MIN_PX ? away : 0 });
      if (latest.current.tool === "object" && latest.current.mode === "box" && !g.alt && g.moved) setBand({ from: g.from, to });
    },
    end: (event, cancelled) => {
      const g = gesture.current;
      gesture.current = null;
      setBand(null);
      setSpotLive(null);
      if (event) setCursor(cellPoint(event, g?.box));
      if (!g || cancelled) return;
      void finishTool(g, event ? cellPoint(event, g.box) : g.last);
    },
  });

  // ---- what is drawn ------------------------------------------------------------------------------------------------------------------------------------

  const placed = drawing?.jobs ?? [];
  const holeDrawn = placed.filter((p) => p.job.role === "hole");
  const sourceDrawn = placed.filter((p) => p.job.role === "source");
  const sourceBox = boxOf(sourceDrawn.map((p) => p.drawn));
  const sourceAt: Pt | null = held?.kind === "source" ? held.at : sourceBox ? [sourceBox.cx, sourceBox.cy] : null;
  const selectedHole = selection ? holeDrawn.filter((p) => p.job.id === selection.id) : [];
  const spotDrawn = selection?.select.kind === "spot" ? selectedHole.find((p) => p.drawn?.kind === "circle")?.drawn : null;
  const spot = spotDrawn?.kind === "circle" ? spotDrawn : null;
  const centreAt: Pt | null = held?.kind === "spot-centre" ? held.at : spot ? spot.centre : null;
  const reach = spot ? Math.max(spot.radius, RADIUS_HANDLE_MIN_PX) : 0;
  const radiusAt: Pt | null = held?.kind === "spot-radius" ? held.at : spot ? [spot.centre[0] + reach * COS45, spot.centre[1] - reach * COS45] : null;
  const objectRow = selection?.select.kind === "object" ? { points: selection.select.points, box: selection.select.box } : null;
  const toolOn = on;
  const spotCursorRadius = Math.max(4, startRadius * pxPerL);
  // While a drag sets the size the ring is the size: the distance from the press, whatever the starting size is (a spot smaller than that can be set too).
  const liveRadius = spotLive && spotLive.radius > 0 ? spotLive.radius : spotCursorRadius;
  // The system's cursor is hidden only while the ring stands in for it: with no ring (the pointer not seen yet, a press that was lost) the crosshair shows.
  const ringShown = toolOn && tool === "spot" && ((cursor !== null && !spotLive) || spotLive !== null);

  // A spot added by the Tools card's button (`docs/37` §2.2): its centre handle takes the focus when it has been drawn, so the arrows move it. Not when the person has
  // moved on: another removal, photo or node, or the focus somewhere other than on the button that asked.
  const wanted = useAppState((s) => s.removalSpotFocus);
  useEffect(() => {
    if (!wanted) return;
    const same = wanted.photo === rs.photo_id && wanted.node === node && wanted.id === selection?.id;
    if (same && !spot) return;
    const now = document.activeElement;
    if (same && (!now || now === document.body || now.hasAttribute("data-add-spot"))) root.current?.querySelector<HTMLElement>('[data-removal-handle="spot-centre"]')?.focus();
    store.clearRemovalSpotFocus();
  });
  useEffect(() => () => store.clearRemovalSpotFocus(), [store]);

  const hit = (id: number): { onClick: () => void } => ({ onClick: () => store.selectRemoval(node, id) });

  return (
    <div ref={root} className="ym-removal-handles" data-removal-handles="" data-tool-on={toolOn || undefined} data-dragging={held ? "true" : undefined} onDoubleClick={(e) => e.stopPropagation()}>
      <svg className="ym-removal-handles__svg" width={cell.width} height={cell.height} viewBox={`0 0 ${cell.width} ${cell.height}`} aria-hidden="true" focusable="false">
        <defs>
          {holeDrawn.map(({ job, drawn }, i) =>
            drawn?.kind === "band" ? (
              <mask key={i} id={`${maskId}-${i}`} maskUnits="userSpaceOnUse" x={0} y={0} width={cell.width} height={cell.height}>
                <rect width={cell.width} height={cell.height} fill="#fff" />
                <polyline points={poly(drawn.points)} fill="none" stroke="#000" strokeWidth={Math.max(0, drawn.width - 2.5)} strokeLinecap="round" strokeLinejoin="round" data-job={job.id} />
              </mask>
            ) : null,
          )}
        </defs>
        {holeDrawn.map(({ job, drawn }, i) => {
          if (!drawn) return null;
          const isSelected = job.id === selected;
          const common = { "data-removal-outline": job.id, "data-selected": isSelected || undefined } as const;
          if (drawn.kind === "circle") {
            return (
              <g key={i} className="ym-removal-outline" {...common} {...hit(job.id)}>
                <circle className="ym-removal-outline__under" cx={drawn.centre[0]} cy={drawn.centre[1]} r={drawn.radius} />
                <circle className="ym-removal-outline__ink" cx={drawn.centre[0]} cy={drawn.centre[1]} r={drawn.radius} />
              </g>
            );
          }
          if (drawn.kind === "poly") {
            return (
              <g key={i} className="ym-removal-outline" {...common} {...hit(job.id)}>
                <polygon className="ym-removal-outline__under" points={poly(drawn.points)} />
                <polygon className="ym-removal-outline__ink" points={poly(drawn.points)} />
              </g>
            );
          }
          // A painted band: its outline is the band drawn a little wider, with the band's own width cut out of it.
          return (
            <g key={i} className="ym-removal-outline ym-removal-outline--band" {...common} {...hit(job.id)}>
              <polyline className="ym-removal-outline__fill" points={poly(drawn.points)} strokeWidth={drawn.width} />
              <polyline className="ym-removal-outline__ring" points={poly(drawn.points)} strokeWidth={drawn.width + 1.5} mask={`url(#${maskId}-${i})`} />
            </g>
          );
        })}
        {drawing?.line ? <line className="ym-removal-source__line" data-removal-line="" x1={drawing.line[0][0]} y1={drawing.line[0][1]} x2={(held?.kind === "source" ? held.at : drawing.line[1])[0]} y2={(held?.kind === "source" ? held.at : drawing.line[1])[1]} /> : null}
        {sourceDrawn.map(({ drawn }, i) => {
          if (!drawn) return null;
          // While the handle is dragged the source outline follows the pointer on the page; the core's answer to the patch puts it where the render uses it.
          const shift: Pt = held?.kind === "source" && sourceBox ? [held.at[0] - sourceBox.cx, held.at[1] - sourceBox.cy] : [0, 0];
          const at = (p: Pt): Pt => [p[0] + shift[0], p[1] + shift[1]];
          if (drawn.kind === "circle") return <circle key={`s${i}`} className="ym-removal-source" data-removal-source="" cx={at(drawn.centre)[0]} cy={at(drawn.centre)[1]} r={drawn.radius} />;
          if (drawn.kind === "poly") return <polygon key={`s${i}`} className="ym-removal-source" data-removal-source="" points={poly(drawn.points.map(at))} />;
          return <polyline key={`s${i}`} className="ym-removal-source ym-removal-source--band" data-removal-source="" points={poly(drawn.points.map(at))} strokeWidth={drawn.width} />;
        })}
        {band ? (
          <rect
            className="ym-object-box__band"
            data-object-band=""
            x={Math.min(band.from[0], band.to[0])}
            y={Math.min(band.from[1], band.to[1])}
            width={Math.abs(band.to[0] - band.from[0])}
            height={Math.abs(band.to[1] - band.from[1])}
          />
        ) : null}
        {spotLive ? (
          <g className="ym-removal-cursor" data-removal-live="">
            <circle className="ym-removal-cursor__halo" cx={spotLive.at[0]} cy={spotLive.at[1]} r={liveRadius + 6} />
            <circle className="ym-removal-cursor__ring" cx={spotLive.at[0]} cy={spotLive.at[1]} r={liveRadius} data-radius={Math.round(liveRadius * 100) / 100} />
          </g>
        ) : null}
        {toolOn && tool === "spot" && cursor && !spotLive ? (
          <g className="ym-removal-cursor" data-removal-cursor="">
            <circle className="ym-removal-cursor__halo" cx={cursor[0]} cy={cursor[1]} r={spotCursorRadius + 6} />
            <circle className="ym-removal-cursor__ring" cx={cursor[0]} cy={cursor[1]} r={spotCursorRadius} data-radius={Math.round(spotCursorRadius * 100) / 100} />
            <circle className="ym-removal-cursor__dot" cx={cursor[0]} cy={cursor[1]} r={1.5} />
          </g>
        ) : null}
      </svg>
      {objectRow && photo && rs ? <ObjectLayer store={store} photo={photo} rs={rs} cell={cell} tool={false} node={node} index={-1} row={objectRow} /> : null}
      {toolOn && tool === "brush" ? (
        <BrushLayer
          store={store}
          photo={photo}
          rs={rs}
          cell={cell}
          node={node}
          index={-1}
          removal={{
            brush: { size: brush.size, hardness: brush.hardness, erase: false },
            commit: (stroke, photoId, shift) => store.paintRemoval(photoId, node, stroke, shift),
          }}
        />
      ) : null}
      {toolOn && tool !== "brush" ? (
        <div
          className="ym-removal-tool"
          data-removal-tool={tool}
          data-mode={tool === "object" ? mode : undefined}
          data-ring={ringShown || undefined}
          aria-hidden="true"
          onPointerDown={onToolDown}
          onPointerEnter={(event) => setCursor(cellPoint(event))}
          onPointerMove={(event) => {
            // A move with no button down while a press is on: the release was lost. The press ends here, so the ring follows again.
            if (gesture.current && event.buttons === 0 && event.pointerType === "mouse") drop();
            if (!gesture.current) setCursor(cellPoint(event));
          }}
          onPointerLeave={() => {
            if (!gesture.current) setCursor(null);
          }}
          onContextMenu={(event) => {
            // Ctrl-click is a right click on a Mac: the press is not a stroke, and the menu would take its release.
            event.preventDefault();
            drop();
          }}
          // A double click places two spots or finds twice; it does not zoom the photo.
          onDoubleClick={(event) => event.stopPropagation()}
        />
      ) : null}
      {!(toolOn && tool === "brush") && selection && (centreAt || sourceAt) ? (
        <div className="ym-removal-handles__buttons" onPointerDown={onHandleDown}>
          {radiusAt ? (
            <button
              type="button"
              className="ym-removal-handle"
              data-kind="radius"
              data-removal-handle="spot-radius"
              aria-label={`Size of removal ${selection.id}. The arrow keys change it.`}
              style={{ left: radiusAt[0], top: radiusAt[1] }}
              onKeyDown={(event) => void onHandleKey(event, "spot-radius", radiusAt)}
            />
          ) : null}
          {centreAt ? (
            <button
              type="button"
              className="ym-removal-handle"
              data-kind="centre"
              data-removal-handle="spot-centre"
              aria-label={`Spot of removal ${selection.id}. The arrow keys move it.`}
              style={{ left: centreAt[0], top: centreAt[1] }}
              onKeyDown={(event) => void onHandleKey(event, "spot-centre", centreAt)}
            />
          ) : null}
          {sourceAt ? (
            // The photo's own menu of the source (right click, or the menu key on the focused handle): the same two as the panel's.
            <ContextMenu>
              <ContextMenuTrigger asChild>
                <button
                  type="button"
                  className="ym-removal-handle"
                  data-kind="source"
                  data-removal-handle="source"
                  aria-label={`Source of removal ${selection.id}. The arrow keys move it.`}
                  style={{ left: sourceAt[0], top: sourceAt[1] }}
                  onKeyDown={(event) => void onHandleKey(event, "source", sourceAt)}
                />
              </ContextMenuTrigger>
              <ContextMenuContent aria-label="Source actions">
                <ContextMenuItem onSelect={() => void store.refreshRemovalSource(rs.photo_id, node, selection.id)}>{REMOVAL_TEXT.refreshTip}</ContextMenuItem>
                <ContextMenuItem
                  disabled={selection.source.mode === "auto" && selection.variant === 0}
                  onSelect={() => void store.resetRemovalSource(rs.photo_id, node, selection.id)}
                >
                  {REMOVAL_TEXT.resetSource}
                </ContextMenuItem>
              </ContextMenuContent>
            </ContextMenu>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
