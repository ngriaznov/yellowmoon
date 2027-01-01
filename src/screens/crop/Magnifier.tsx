import { useCallback, useEffect, useRef, useState } from "react";
import type { PhotoId } from "../../api/types";
import type { AppStore } from "../../state/store";

/** The magnifier's diameter in CSS pixels. */
export const LENS_PX = 168;
/** How far its centre is from the pointer, across and down: up and to the left, or the other way near those edges. */
const AWAY_X = 130;
const AWAY_Y = 92;
/** How long it stays after an arrow key is let go. */
const LINGER_MS = 1000;

type Pt = [number, number];

export interface Lens {
  /** Where the point is on the screen now, and the other end of its line. */
  at: Pt;
  other: Pt;
  /** The last patch that arrived and where its point was on the screen then; null until one has, or after one failed. */
  picture: { url: string; at: Pt } | null;
}

export interface Magnifier {
  lens: Lens | null;
  /** The point is at `at` on the screen now. */
  point: (at: Pt, other: Pt) => void;
  /** Asks for the photo around `photo` (fractions), which is at `at` on the screen. One request at a time; the latest wins. */
  ask: (photo: Pt, at: Pt) => void;
  hide: () => void;
  hideSoon: () => void;
}

export function useMagnifier(store: AppStore, photoId: PhotoId): Magnifier {
  const [lens, setLens] = useState<Lens | null>(null);
  const next = useRef<{ photo: Pt; at: Pt } | null>(null);
  const busy = useRef(false);
  /** Counts the times the lens was put away: a patch asked for before is not used. */
  const generation = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const stopTimer = useCallback(() => {
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = null;
  }, []);

  const hide = useCallback(() => {
    stopTimer();
    generation.current += 1;
    next.current = null;
    setLens(null);
  }, [stopTimer]);

  useEffect(() => hide, [hide, photoId]);

  const point = useCallback(
    (at: Pt, other: Pt) => {
      stopTimer();
      setLens((l) => ({ at, other, picture: l?.picture ?? null }));
    },
    [stopTimer],
  );

  const ask = useCallback(
    (photo: Pt, at: Pt) => {
      next.current = { photo, at };
      if (busy.current) return;
      busy.current = true;
      void (async () => {
        while (next.current) {
          const wanted = next.current;
          next.current = null;
          const asked = generation.current;
          const url = await store.perspectivePatch(photoId, wanted.photo, Math.round(LENS_PX * (window.devicePixelRatio || 1)));
          if (asked === generation.current) setLens((l) => l && { ...l, picture: url ? { url, at: wanted.at } : null });
        }
        busy.current = false;
      })();
    },
    [store, photoId],
  );

  const hideSoon = useCallback(() => {
    stopTimer();
    timer.current = setTimeout(hide, LINGER_MS);
  }, [stopTimer, hide]);

  return { lens, point, ask, hide, hideSoon };
}

/** Where the lens's centre goes for a point of the cell. */
export function lensCentre([x, y]: Pt): Pt {
  const r = LENS_PX / 2;
  return [x - AWAY_X - r < 0 ? x + AWAY_X : x - AWAY_X, y - AWAY_Y - r < 0 ? y + AWAY_Y : y - AWAY_Y];
}

/**
 * The lens itself. `scale` is how much larger it shows the photo than the screen does (100 % over the fit): until the next patch is
 * there, the last one is shifted so that the point stays under the cross hair.
 */
export function MagnifierView({ lens, scale }: { lens: Lens; scale: number }) {
  if (!lens.picture) return null;
  const { at, other, picture } = lens;
  const [cx, cy] = lensCentre(at);
  const r = LENS_PX / 2;
  const c = r + 4;
  const length = Math.hypot(other[0] - at[0], other[1] - at[1]);
  const toward: Pt = length > 0 ? [(other[0] - at[0]) / length, (other[1] - at[1]) / length] : [0, 0];
  const hair = `M${c} ${c}l${toward[0] * r} ${toward[1] * r}`;
  const cross = `M${c - 13} ${c}h8M${c + 5} ${c}h8M${c} ${c - 13}v8M${c} ${c + 5}v8`;
  return (
    <div className="ym-lens" style={{ left: cx, top: cy }} aria-hidden="true">
      <div className="ym-lens__picture">
        <img src={picture.url} alt="" draggable={false} style={{ transform: `translate(${(picture.at[0] - at[0]) * scale}px, ${(picture.at[1] - at[1]) * scale}px)` }} />
      </div>
      <svg className="ym-lens__marks" width={LENS_PX + 8} height={LENS_PX + 8} focusable="false">
        <path className="ym-line__case" d={`${hair}${cross}`} />
        <path className="ym-line__ink" d={`${hair}${cross}`} />
        <circle className="ym-lens__out" cx={c} cy={c} r={r + 2} />
        <circle className="ym-lens__rim" cx={c} cy={c} r={r} />
      </svg>
    </div>
  );
}
