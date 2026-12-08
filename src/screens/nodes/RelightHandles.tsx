import { PlusIcon, SunIcon } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import type { NodePatch, PhotoSummary, ResolvedSettings } from "../../api/types";
import { usePointerDrag } from "../../components";
import { useAppState } from "../../state/context";
import { patchOf } from "../../state/settingsGraph";
import type { AppStore } from "../../state/store";
import type { Pt } from "./maskGeometry";

/** The two handles of a Point or Spot light. */
export type LightHandle = "position" | "target";

/** What the page needs to draw the handles of the selected Point or Spot node. */
export interface RelightHandlesTarget {
  /** The Relight node. */
  node: number;
  /** Its type: a Spot has the target handle, the line and the cone's outline too. */
  type: "point" | "spot";
  /** Position, a point of the photo frame (0 to 1 each way). */
  position: [number, number];
  /** Target of a Spot, a point of the photo frame. */
  target: [number, number];
  /** Height, 0 to 100. */
  height: number;
  /** Reach, 0 to 100. */
  reach: number;
  /** A Spot's full beam angle in degrees. */
  beam_deg: number;
  /** Pick position or Pick target is on: a click on the photo sets that point. */
  picking: LightHandle | null;
  /** A click on the photo with a pick on, in CSS pixels from the cell's corner. The screen ends the pick when the point was set. */
  onPick: (point: { x: number; y: number }) => void;
}

export interface RelightHandlesProps extends RelightHandlesTarget {
  store: AppStore;
  photo: PhotoSummary;
  rs: ResolvedSettings;
  /** The cell's size in CSS pixels: a new size, like a new frame, asks the core where the handles are drawn. */
  cell: { width: number; height: number };
}

/** An arrow key moves the focused handle this many CSS pixels, ten times as far with Shift (`docs/23` §7.6, as the mask handles). */
const NUDGE_PX = 1;

const hold = (v: number): number => Math.round(Math.min(1, Math.max(0, v)) * 1e4) / 1e4;

/** Reach as a length in long edges of the picture at its median distance: `R = max(0.02, Reach / 100 * 2)` (`docs/36` §4.2). */
export const reachLength = (reach: number): number => Math.max(0.02, (reach / 100) * 2);

/** `rho` is held to the stored range, as the core's code is (`docs/36` §3.2). */
export const RHO_LIMIT = 64;

/** `rho`, held to 1/64 to 64; anything that is not a number, and no answer, is 1: the median distance, as the core takes sky (`docs/36` §4.2). */
export const heldRho = (rho: number | null | undefined): number => (rho === null || rho === undefined || !Number.isFinite(rho) ? 1 : Math.min(RHO_LIMIT, Math.max(1 / RHO_LIMIT, rho)));

/**
 * The radius of the Reach ring on the photo, in long edges: a ball of `R` (`reachLength`) in the surface's own length is seen `rho` times smaller when the surface is
 * `rho` times as far as the median distance, so `R / rho` (`docs/36` §2.4). With no answer `rho` is 1, the old drawing.
 */
export const ringLength = (reach: number, rho: number | null | undefined): number => reachLength(reach) / heldRho(rho);

/**
 * The radius of the beam's outline at the target with no surface answer, in long edges: the distance from the light to the target (the way across the photo,
 * `lateral`, and the Height in front of the surface) times the tangent of half the opening, for a flat surface at the median distance.
 */
export const coneRadius = (lateral: number, height: number, beam_deg: number): number => Math.hypot(lateral, height / 100) * Math.tan((beam_deg / 2) * (Math.PI / 180));

/** What `relight_surface_depth` answered (`SurfaceDepth`), for the two handles. */
export interface HandleDepth {
  /** The focal length in long edges at the median distance. */
  f_tilde: number;
  /** The frame's width over its height. */
  aspect: number;
  /** `rho` under the source handle, or null for sky (taken as 1). */
  source: number | null;
  /** `rho` under the target handle, or null for sky (taken as 1). */
  target: number | null;
}

/** The place of a photo-frame point at `rho`, in long edges of the median distance, as the core's `P = rho (a, b, -f~)` (`docs/36` §4.2). */
export function placeOf(share: [number, number], rho: number | null | undefined, depth: { f_tilde: number; aspect: number }): [number, number, number] {
  const wide = depth.aspect >= 1;
  const r = heldRho(rho);
  return [r * (share[0] - 0.5) * (wide ? 1 : depth.aspect), r * (share[1] - 0.5) * (wide ? 1 / depth.aspect : 1), -r * depth.f_tilde];
}

/**
 * The radius of the beam's outline on the photo, in long edges, from the light's law (`docs/36` §4.2 and §2.4). The light sits on the camera's ray through the
 * source, `Height / 100` toward the camera from the surface there: `P_l = P_h + (Height / 100) c`, `c = -P_h / |P_h|`. The beam's axis runs from `P_l` to the
 * surface at the target, `P_t`, so at the target the cone's radius is `d tan(theta_o)` with `d = |P_t - P_l|` and `theta_o` half the Beam angle (the circle across
 * the axis there). A length at the target's depth is seen `rho_t` times smaller, so the outline's radius on the photo is `d tan(theta_o) / rho_t`. At `rho = 1`
 * under both handles and the source on the optical axis this is `coneRadius`.
 */
export function beamRadius(source: [number, number], target: [number, number], height: number, beam_deg: number, depth: HandleDepth): number {
  const h = placeOf(source, depth.source, depth);
  const t = placeOf(target, depth.target, depth);
  const reach = Math.hypot(h[0], h[1], h[2]);
  const lift = reach > 0 ? height / 100 / reach : 0;
  // P_l = P_h + (Height / 100) * (-P_h / |P_h|) = P_h (1 - lift)
  const l: [number, number, number] = [h[0] * (1 - lift), h[1] * (1 - lift), h[2] * (1 - lift)];
  const d = Math.hypot(t[0] - l[0], t[1] - l[1], t[2] - l[2]);
  return (d * Math.tan((beam_deg / 2) * (Math.PI / 180))) / heldRho(depth.target);
}

/**
 * The handles of a Point or Spot light on the photo (`docs/36` §2.4, RL-16), drawn by the page over the cell as the Zoom centre and the Radial mask's centre are,
 * at the place the core maps (`viewport_map_points`; the page never converts). The **source** handle (a small sun) sits at Position with a dashed Reach ring
 * round it; a Spot adds the **target** handle (a cross), a line to it and the outline of the beam at the target. A drag writes the point where the pointer is,
 * a patch per move that folds into one undo step; the arrow keys move the focused handle 1 px, Shift 10 px, each press one step. With Pick position or Pick
 * target on, a click anywhere on the photo sets that point (`onPick`) and the handles stay draggable.
 */
export function RelightHandles({ store, photo, rs, node, type, position, target, height, reach, beam_deg, picking, onPick, cell }: RelightHandlesProps) {
  const frame = useAppState((s) => s.stats);
  const zoom = useAppState((s) => s.zoom);
  const root = useRef<HTMLDivElement>(null);
  const spot = type === "spot";
  const [drawn, setDrawn] = useState<{ position: Pt; target: Pt; long: number } | null>(null);
  // While a handle is dragged it is drawn where the pointer is; the rest catches up with the next answer of the core.
  const [held, setHeld] = useState<{ which: LightHandle; at: Pt } | null>(null);
  const [px, py] = position;
  const [tx, ty] = target;

  useEffect(() => {
    let live = true;
    // The two handles, then the frame's corner and its two neighbours: the picture's size in the cell sets how long a long edge is.
    void store
      .mapPoints(
        [
          [px, py],
          [tx, ty],
          [0, 0],
          [1, 0],
          [0, 1],
        ],
        "photo",
      )
      .then((mapped) => {
        const [a, b, o, r, d] = mapped ?? [];
        if (!live || !a || !b || !o || !r || !d) return;
        setDrawn({ position: a, target: b, long: Math.max(Math.hypot(r[0] - o[0], r[1] - o[1]), Math.hypot(d[0] - o[0], d[1] - o[1])) });
      });
    return () => {
      live = false;
    };
  }, [store, px, py, tx, ty, cell.width, cell.height, frame, zoom, photo.id]);

  // The surface's depth under the two handles (`relight_surface_depth`): the ring and the outline are drawn at it. The core reads what its cache has and starts
  // nothing, so one question per move is cheap; the answer of a move that has been passed is dropped. No answer (no surface yet, or none at all) draws at the
  // median distance, `rho` 1: the ring never goes away or jumps to zero. A surface that becomes ready asks again.
  const surfacePhase = useAppState((s) => s.surfaceOfPhoto[photo.id]?.phase);
  const [depth, setDepth] = useState<HandleDepth | null>(null);
  useEffect(() => {
    let live = true;
    void store
      .surfaceDepth(
        photo.id,
        [
          [px, py],
          [tx, ty],
        ],
      )
      .then((answer) => {
        if (!live) return;
        setDepth(answer ? { f_tilde: answer.f_tilde, aspect: answer.aspect, source: answer.rho[0] ?? null, target: answer.rho[1] ?? null } : null);
      });
    return () => {
      live = false;
    };
  }, [store, photo.id, px, py, tx, ty, surfacePhase]);

  const latest = useRef({ node, photoId: rs.photo_id, type });
  latest.current = { node, photoId: rs.photo_id, type };

  /** The pointer's place in the cell, in CSS pixels from its corner. */
  const cellPoint = (event: { clientX: number; clientY: number }): Pt => {
    const box = root.current?.getBoundingClientRect();
    return box ? [event.clientX - box.left, event.clientY - box.top] : [event.clientX, event.clientY];
  };

  const write = (which: LightHandle, at: Pt, final: boolean): void => {
    const { node: n, photoId, type: t } = latest.current;
    const point: [number, number] = [hold(at[0]), hold(at[1])];
    void store.update(patchOf(n, { light: { [t]: which === "position" ? { position: point } : { target: point } } } as NodePatch), final, photoId);
  };

  // The gesture: the moves not yet answered (the core maps one pointer position at a time and the latest counts) and the place of the last answer, which
  // the release sends as the final patch.
  const gesture = useRef<{ which: LightHandle; next: Pt | null; busy: boolean; last: Pt | null; done: Array<() => void> } | null>(null);

  const drive = async (g: NonNullable<typeof gesture.current>): Promise<void> => {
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
        g.last = place;
        write(g.which, place, false);
      }
    } finally {
      g.busy = false;
      for (const wake of g.done.splice(0)) wake();
    }
  };

  const onPointerDown = usePointerDrag({
    start: (event: ReactPointerEvent<Element>) => {
      const hit = (event.target as HTMLElement).closest<HTMLElement>("[data-light-handle]");
      if (!hit) return false;
      const which = hit.dataset.lightHandle === "target" ? "target" : "position";
      event.stopPropagation();
      event.preventDefault();
      gesture.current = { which, next: null, busy: false, last: null, done: [] };
      setHeld({ which, at: cellPoint(event) });
      return true;
    },
    move: (event: PointerEvent) => {
      const g = gesture.current;
      if (!g) return;
      const at = cellPoint(event);
      setHeld({ which: g.which, at });
      g.next = at;
      void drive(g);
    },
    end: () => {
      const g = gesture.current;
      gesture.current = null;
      setHeld(null);
      if (!g) return;
      // The release waits for the move still being answered, then sends the last place as the gesture's one undo step. A press that never moved changes nothing.
      const finish = (): void => {
        if (g.last) write(g.which, g.last, true);
      };
      if (g.busy) g.done.push(finish);
      else finish();
    },
  });

  const onKeyDown = async (event: KeyboardEvent<HTMLButtonElement>, which: LightHandle, at: Pt): Promise<void> => {
    const unit = NUDGE_PX * (event.shiftKey ? 10 : 1);
    const dx = event.key === "ArrowRight" ? unit : event.key === "ArrowLeft" ? -unit : 0;
    const dy = event.key === "ArrowDown" ? unit : event.key === "ArrowUp" ? -unit : 0;
    if (dx === 0 && dy === 0) return;
    // The arrows belong to the handle: they switch no photo.
    event.preventDefault();
    event.stopPropagation();
    const mapped = await store.mapPoints([[at[0] + dx, at[1] + dy]], "cell");
    const place = mapped?.[0];
    if (place) write(which, place, true);
  };

  const source = held?.which === "position" ? held.at : (drawn?.position ?? null);
  const aim = held?.which === "target" ? held.at : (drawn?.target ?? null);
  const long = drawn?.long ?? 0;
  const ring = long > 0 ? ringLength(reach, depth?.source) * long : 0;
  const lateral = source && aim && long > 0 ? Math.hypot(aim[0] - source[0], aim[1] - source[1]) / long : 0;
  // With the surface's answer the outline is drawn from the light's own geometry; without it, for a flat surface at the median distance.
  const coneLength = depth ? beamRadius(position, target, height, beam_deg, depth) : coneRadius(lateral, height, beam_deg);
  const cone = spot && long > 0 ? coneLength * long : 0;
  return (
    <div
      ref={root}
      className="ym-mask-handles ym-light-handles"
      data-light-handles=""
      data-picking={picking ?? undefined}
      data-dragging={held ? "true" : undefined}
      onPointerDown={onPointerDown}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      {picking ? (
        <div
          className="ym-zoom-centre__catch"
          data-light-catch=""
          onClick={(event) => {
            const [x, y] = cellPoint(event);
            onPick({ x, y });
          }}
        />
      ) : null}
      {source ? (
        <>
          <svg className="ym-mask-handles__svg" width={cell.width} height={cell.height} viewBox={`0 0 ${cell.width} ${cell.height}`} aria-hidden="true" focusable="false">
            {ring > 0 ? <circle className="ym-light-handles__reach" data-light-reach="" cx={source[0]} cy={source[1]} r={ring} /> : null}
            {spot && aim ? (
              <>
                <line className="ym-light-handles__axis" x1={source[0]} y1={source[1]} x2={aim[0]} y2={aim[1]} />
                {cone > 0 ? <circle className="ym-light-handles__cone" data-light-cone="" cx={aim[0]} cy={aim[1]} r={cone} /> : null}
              </>
            ) : null}
          </svg>
          {spot && aim ? (
            <button
              type="button"
              className="ym-light-handle"
              data-kind="target"
              data-light-handle="target"
              aria-label="Light target. The arrow keys move it."
              style={{ left: aim[0], top: aim[1] }}
              onKeyDown={(event) => void onKeyDown(event, "target", aim)}
            >
              <PlusIcon aria-hidden="true" />
            </button>
          ) : null}
          <button
            type="button"
            className="ym-light-handle"
            data-kind="source"
            data-light-handle="position"
            aria-label="Light position. The arrow keys move it."
            style={{ left: source[0], top: source[1] }}
            onKeyDown={(event) => void onKeyDown(event, "position", source)}
          >
            <SunIcon aria-hidden="true" />
          </button>
        </>
      ) : null}
    </div>
  );
}
