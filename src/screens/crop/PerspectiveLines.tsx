import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import type { PerspectiveLine, PhotoSummary, ResolvedSettings } from "../../api/types";
import { usePointerDrag } from "../../components";
import { useAppState } from "../../state/context";
import type { AppStore } from "../../state/store";
import { MagnifierView, useMagnifier } from "./Magnifier";
import { endName, kindOf, lineName, meeting } from "./perspective";
import type { PerspectiveSession } from "./useCropSession";

type Pt = [number, number];
/** A line's two ends in CSS pixels of the cell. */
type Ends = [Pt, Pt];

/** An arrow key moves an end this many CSS pixels, ten times as far with Shift (as a mask's handle). */
const NUDGE_PX = 1;
/** A press that travels less than this is a click, not a line. */
const DRAW_MIN_PX = 8;

export interface PerspectiveLinesProps {
  store: AppStore;
  photo: PhotoSummary;
  rs: ResolvedSettings;
  /** The cell's size in CSS pixels. */
  cell: { width: number; height: number };
  session: PerspectiveSession;
}

/** What the pointer or a key is doing: drawing a new line, or moving end `end` of line `index`. */
interface Gesture {
  target: { index: number; end: 0 | 1 } | null;
  from: Pt;
  /** The place asked for last and not yet mapped. */
  next: Pt | null;
  busy: boolean;
  done: Array<() => void>;
  /** The latest place that is on the photo: on the screen, and as fractions of the photo. */
  last: { screen: Pt; photo: Pt } | null;
  /** Where on the photo a new line starts (null on the paper): asked for at the press, and answered in its own time. */
  start: Promise<Pt | null>;
}

const distance = (a: Pt, b: Pt): number => Math.hypot(b[0] - a[0], b[1] - a[1]);
const path = ([a, b]: Ends): string => `M${a[0]} ${a[1]}L${b[0]} ${b[1]}`;
const cross = ([x, y]: Pt): string => `M${x - 13} ${y}h8M${x + 5} ${y}h8M${x} ${y - 13}v8M${x} ${y + 5}v8`;

function Line({ ends, kind, selected, refused }: { ends: Ends; kind: PerspectiveLine["kind"]; selected?: boolean; refused?: boolean }) {
  const r = selected ? 9 : 6;
  return (
    <g className="ym-line" data-selected={selected || undefined} data-refused={refused || undefined}>
      <path className="ym-line__case" d={path(ends)} />
      <path className="ym-line__ink" data-kind={kind} d={path(ends)} />
      {ends.map(([x, y], i) => (
        <g key={i}>
          <circle className="ym-line__endcase" cx={x} cy={y} r={r + 2.5} />
          <circle className="ym-line__end" cx={x} cy={y} r={r} />
        </g>
      ))}
    </g>
  );
}

/** A refused line: both lines carried on, dotted, to where they meet, with a cross there. */
function Meeting({ a, b }: { a: Ends; b: Ends }) {
  const at = meeting(a[0], a[1], b[0], b[1]);
  if (!at) return null;
  const nearer = (e: Ends): Pt => (distance(e[0], at) < distance(e[1], at) ? e[0] : e[1]);
  return (
    <g>
      <path className="ym-line__extend" d={`${path([nearer(a), at])}${path([nearer(b), at])}`} />
      <path className="ym-line__cross" d={`M${at[0] - 6} ${at[1] - 6}l12 12M${at[0] + 6} ${at[1] - 6}l-12 12`} />
    </g>
  );
}

/**
 * The lines of Draw lines over the photo (`docs/40` §1). They are kept as places on the photo and drawn where `viewport_map_points` says
 * those are, so that they follow the zoom, the pan, the correction and the lens's bend. A line is drawn by a drag; its ends are moved by a
 * drag or the arrow keys, and the core is asked for the angles when the pointer, or the key, is let go.
 */
export function PerspectiveLines({ store, photo, rs, cell, session }: PerspectiveLinesProps) {
  const { lines, selected, refused, viewKey } = session;
  const frame = useAppState((s) => s.stats);
  const zoom = useAppState((s) => s.zoom);
  const root = useRef<HTMLDivElement>(null);
  const [placed, setPlaced] = useState<Ends[]>([]);
  const [wrong, setWrong] = useState<Ends[]>([]);
  /** The line being drawn. */
  const [live, setLive] = useState<Ends | null>(null);
  /** The end under the pointer or the key, drawn where it is asked to be while the core answers. */
  const [held, setHeld] = useState<{ index: number; end: 0 | 1; at: Pt } | null>(null);
  const gesture = useRef<Gesture | null>(null);
  const latest = useRef(session);
  latest.current = session;
  const magnifier = useMagnifier(store, photo.id);

  useEffect(() => {
    let current = true;
    const points = lines.flatMap((l): Pt[] => [l.from, l.to]);
    const bad = refused ? [refused.line, ...(refused.other ? [refused.other] : [])].flatMap((l): Pt[] => [l.from, l.to]) : [];
    const pairs = (mapped: Pt[]): Ends[] => Array.from({ length: mapped.length / 2 }, (_, i): Ends => [mapped[2 * i]!, mapped[2 * i + 1]!]);
    void store.mapPoints([...points, ...bad], "photo").then((mapped) => {
      if (!current || !mapped || mapped.some((p) => !p)) return;
      const all = pairs(mapped as Pt[]);
      setPlaced(all.slice(0, lines.length));
      setWrong(all.slice(lines.length));
    });
    return () => {
      current = false;
    };
  }, [store, lines, refused, viewKey, rs, cell.width, cell.height, frame, zoom, photo.id]);

  const cellPoint = (event: { clientX: number; clientY: number }): Pt => {
    const box = root.current?.getBoundingClientRect();
    return box ? [event.clientX - box.left, event.clientY - box.top] : [event.clientX, event.clientY];
  };

  /** Maps the gesture's latest place, one at a time; a moved end goes to the session as it is mapped. */
  const drive = async (g: Gesture): Promise<void> => {
    if (g.busy) return;
    g.busy = true;
    try {
      while (g.next) {
        const screen = g.next;
        g.next = null;
        const place = (await store.mapPoints([screen], "cell"))?.[0];
        // On the paper around the photo the pointer has no place in it: the end stays where it was.
        if (!place) continue;
        g.last = { screen, photo: place };
        magnifier.ask(place, screen);
        const line = g.target ? latest.current.lines[g.target.index] : undefined;
        if (g.target && line) latest.current.move(g.target.index, g.target.end === 0 ? { ...line, from: place } : { ...line, to: place });
      }
    } finally {
      g.busy = false;
      for (const wake of g.done.splice(0)) wake();
    }
  };

  const after = (g: Gesture, then: () => void): void => {
    if (g.busy) g.done.push(then);
    else then();
  };

  const focusLine = (index: number, end?: 0 | 1): void => {
    const name = end === undefined ? `[data-line="${index}"]:not([data-end])` : `[data-line="${index}"][data-end="${end}"]`;
    root.current?.querySelector<HTMLButtonElement>(name)?.focus();
  };

  const onPointerDown = usePointerDrag({
    start: (event: ReactPointerEvent<Element>) => {
      event.stopPropagation();
      event.preventDefault();
      const at = cellPoint(event);
      const target = (event.target as Element).closest<HTMLElement>("[data-line]");
      const index = target ? Number(target.dataset.line) : null;
      if (index !== null && target?.dataset.end !== undefined) {
        const end = Number(target.dataset.end) as 0 | 1;
        latest.current.select(index);
        focusLine(index, end);
        gesture.current = { target: { index, end }, from: at, next: null, busy: false, done: [], last: null, start: Promise.resolve(null) };
        const line = latest.current.lines[index];
        const ends = placed[index];
        if (line && ends) {
          magnifier.point(ends[end], ends[end === 0 ? 1 : 0]);
          magnifier.ask(end === 0 ? line.from : line.to, ends[end]);
        }
        return true;
      }
      if (index !== null) {
        latest.current.select(index);
        focusLine(index);
        return false;
      }
      latest.current.select(null);
      root.current?.focus();
      // The line starts where the press is, if that is on the photo.
      const start = store.mapPoints([at], "cell").then((mapped) => mapped?.[0] ?? null);
      gesture.current = { target: null, from: at, next: at, busy: false, done: [], last: null, start };
      return true;
    },
    move: (event: PointerEvent) => {
      const g = gesture.current;
      if (!g) return;
      const at = cellPoint(event);
      if (g.target) {
        setHeld({ ...g.target, at });
        const other = placed[g.target.index]?.[g.target.end === 0 ? 1 : 0];
        if (other) magnifier.point(at, other);
      } else if (distance(g.from, at) >= DRAW_MIN_PX) {
        setLive([g.from, at]);
        magnifier.point(at, g.from);
      }
      g.next = at;
      void drive(g);
    },
    end: (event, cancelled) => {
      const g = gesture.current;
      gesture.current = null;
      if (!g) return;
      const released = event ? cellPoint(event) : g.from;
      magnifier.hide();
      after(g, () => {
        setHeld(null);
        setLive(null);
        if (g.target) latest.current.settle(g.target.index);
        else if (!cancelled) {
          const short = distance(g.from, released) < DRAW_MIN_PX;
          const drawn = g.last;
          // The core answers in any order: the start may still be on its way. A press on the paper starts no line and says nothing.
          void g.start.then((from) => {
            if (!from) return;
            if (short) latest.current.short();
            else if (drawn) latest.current.add({ kind: kindOf(g.from, drawn.screen), from, to: drawn.photo });
          });
        }
      });
    },
  });

  /** A key's move of an end; the core is asked when the key is let go. */
  const nudge = useRef<Gesture | null>(null);
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number, end?: 0 | 1): void => {
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault();
      event.stopPropagation();
      nudge.current = null;
      setHeld(null);
      magnifier.hide();
      // The focus stays with the lines: on the one before, or on the layer.
      const left = latest.current.lines.length - 1;
      latest.current.remove(index);
      if (left > 0) focusLine(Math.max(0, index - 1));
      else root.current?.focus();
      return;
    }
    const unit = NUDGE_PX * (event.shiftKey ? 10 : 1);
    const dx = event.key === "ArrowRight" ? unit : event.key === "ArrowLeft" ? -unit : 0;
    const dy = event.key === "ArrowDown" ? unit : event.key === "ArrowUp" ? -unit : 0;
    if (dx === 0 && dy === 0) return;
    // The arrows belong to the lines: they switch no photo.
    event.preventDefault();
    event.stopPropagation();
    const now = placed[index];
    if (end === undefined || !now) return;
    let g = nudge.current;
    if (!g || g.target?.index !== index || g.target.end !== end) {
      g = { target: { index, end }, from: now[end], next: null, busy: false, done: [], last: null, start: Promise.resolve(null) };
      nudge.current = g;
    }
    g.from = [g.from[0] + dx, g.from[1] + dy];
    setHeld({ index, end, at: g.from });
    magnifier.point(g.from, now[end === 0 ? 1 : 0]);
    g.next = g.from;
    void drive(g);
  };

  const onKeyUp = (event: KeyboardEvent<HTMLButtonElement>): void => {
    const g = nudge.current;
    if (!g?.target || !event.key.startsWith("Arrow")) return;
    nudge.current = null;
    magnifier.hideSoon();
    const { index } = g.target;
    after(g, () => {
      setHeld(null);
      latest.current.settle(index);
    });
  };

  const shown = placed.slice(0, lines.length).map((ends, i): Ends => (held?.index === i ? (held.end === 0 ? [held.at, ends[1]] : [ends[0], held.at]) : ends));

  return (
    <div ref={root} className="ym-lines" tabIndex={-1} onPointerDown={onPointerDown} onDoubleClick={(e) => e.stopPropagation()}>
      <svg className="ym-lines__svg" width={cell.width} height={cell.height} viewBox={`0 0 ${cell.width} ${cell.height}`} aria-hidden="true" focusable="false">
        {shown.map((ends, i) => (
          <Line key={i} ends={ends} kind={lines[i]!.kind} selected={selected === i} />
        ))}
        {refused && wrong[0] ? (
          <>
            <Line ends={wrong[0]} kind={refused.line.kind} refused />
            {wrong[1] ? <Meeting a={wrong[0]} b={wrong[1]} /> : null}
          </>
        ) : null}
        {live ? (
          <g className="ym-line">
            <path className="ym-line__case" d={path(live)} />
            <path className="ym-line__ink" d={path(live)} />
            <circle className="ym-line__endcase" cx={live[0][0]} cy={live[0][1]} r={8.5} />
            <circle className="ym-line__end" cx={live[0][0]} cy={live[0][1]} r={6} />
            <path className="ym-line__case" d={cross(live[1])} />
            <path className="ym-line__ink" d={cross(live[1])} />
          </g>
        ) : null}
        {/* The lines themselves, wider than they look, take the press. */}
        {shown.map((ends, i) => (
          <path key={i} className="ym-line__hit" data-line={i} d={path(ends)} />
        ))}
      </svg>
      {shown.map((ends, i) => {
        const name = lineName(lines, i);
        const select = (): void => latest.current.select(i);
        return (
          <div key={i} role="group" aria-label={name}>
            <button
              type="button"
              className="ym-line__button"
              data-line={i}
              aria-label={name}
              aria-pressed={selected === i}
              style={{ left: (ends[0][0] + ends[1][0]) / 2, top: (ends[0][1] + ends[1][1]) / 2 }}
              onFocus={select}
              onKeyDown={(event) => onKeyDown(event, i)}
            />
            {([0, 1] as const).map((end) => (
              <button
                key={end}
                type="button"
                className="ym-line__button"
                data-line={i}
                data-end={end}
                aria-label={`${name}, ${endName(lines[i]!.kind, ends[end], ends[end === 0 ? 1 : 0])}`}
                style={{ left: ends[end][0], top: ends[end][1] }}
                onFocus={select}
                onKeyDown={(event) => onKeyDown(event, i, end)}
                onKeyUp={onKeyUp}
                onBlur={magnifier.hide}
              />
            ))}
          </div>
        );
      })}
      {magnifier.lens ? <MagnifierView lens={magnifier.lens} scale={100 / (store.fitPercentExact() ?? 100)} /> : null}
    </div>
  );
}
