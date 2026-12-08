import { useRef } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import { TooltipTrigger } from "@/components/glass/tooltip";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import { useFrameEmitter, useGestureCallback } from "../../components/hooks";
import { holdGesture } from "../../state/gestureHold";
import { RELIGHT_TEXT } from "./relightParts";

/** The ball's side in px (`design/relight/mockup-notes.md` §3: 128 px is the floor). */
export const BALL_SIZE = 128;
/** How far the puck travels from the centre at the rim (grazing), in px. */
const TRAVEL = BALL_SIZE / 2 - 8;

const RAD = Math.PI / 180;

/** Where the puck is, from the centre of the ball, in px: the angle round the ball is the azimuth, the distance `cos(elevation)` of the travel (`docs/36` §2.4). */
export function puckAt(azimuth: number, elevation: number): { x: number; y: number } {
  const r = Math.cos(elevation * RAD) * TRAVEL;
  return { x: Math.sin(azimuth * RAD) * r, y: -Math.cos(azimuth * RAD) * r };
}

/** The azimuth and elevation of a point `dx`, `dy` px from the ball's centre (y down); at the centre the azimuth stays what it was. */
export function directionAt(dx: number, dy: number, was: number): { azimuth: number; elevation: number } {
  const r = Math.min(1, Math.hypot(dx, dy) / TRAVEL);
  const elevation = Math.acos(r) / RAD;
  const azimuth = r < 1e-3 ? was : (((Math.atan2(dx, -dy) / RAD) % 360) + 360) % 360;
  return { azimuth: Math.round(azimuth) % 360, elevation: Math.round(elevation) };
}

const SIDES = ["the top", "the upper right", "the right", "the lower right", "the bottom", "the lower left", "the left", "the upper left"] as const;

/** What the ball says of the light in words: "From the upper left, 45° up" (`aria-valuetext`), and its first part for the line beside it. */
export function directionWords(azimuth: number, elevation: number): { side: string; text: string } {
  const side = SIDES[Math.round((((azimuth % 360) + 360) % 360) / 45) % 8] ?? "the top";
  const text = elevation >= 89.5 ? "From the camera, straight on" : `From ${side}`;
  return { side: text, text: elevation >= 89.5 ? text : `${text}, ${Math.round(elevation)}° up` };
}

export interface LightBallProps {
  /** Degrees clockwise from the top, 0 to 359. */
  azimuth: number;
  /** Degrees, 0 (grazing) to 90 (straight on). */
  elevation: number;
  /** How softly the light wraps (0 to 100): a wider soft edge on the ball. */
  softness: number;
  /** The node's Temperature trim (−100 to 100): the ball is tinted warm or cool. */
  temperature: number;
  /** A change: `final` is false while the puck is dragged (one per frame), and true for a key and for the release. */
  onChange: (azimuth: number, elevation: number, final: boolean) => void;
  disabled?: boolean;
}

/**
 * The light ball (`docs/36` §2.4; our own design): a shaded sphere with a puck on it. Dragging the puck sets Azimuth and Elevation together; the arrow keys move
 * it by 1° (Shift 10°), Home puts it straight on. The sphere is drawn as a gradient lit from the same direction (the highlight sits where the light lands), the
 * terminator widens with Softness and the tint follows Temperature. It is a panel control with the accessible name "Light direction"; the sliders beside it are
 * the plain controls.
 */
export function LightBall({ azimuth, elevation, softness, temperature, onChange, disabled = false }: LightBallProps) {
  const ball = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const hold = useRef<(() => void) | null>(null);
  const latest = useRef({ azimuth, elevation });
  latest.current = { azimuth, elevation };
  const report = useGestureCallback(onChange);
  const frames = useFrameEmitter<{ azimuth: number; elevation: number }>((v) => report.current(v.azimuth, v.elevation, false));

  const fromPointer = (event: PointerEvent<HTMLDivElement>): { azimuth: number; elevation: number } => {
    const box = (ball.current ?? event.currentTarget).getBoundingClientRect();
    const scale = box.width > 0 ? BALL_SIZE / box.width : 1;
    return directionAt((event.clientX - (box.left + box.width / 2)) * scale, (event.clientY - (box.top + box.height / 2)) * scale, latest.current.azimuth);
  };
  const end = (): void => {
    hold.current?.();
    hold.current = null;
    report.end();
    dragging.current = false;
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (disabled || event.metaKey || event.ctrlKey || event.altKey) return;
    const step = event.shiftKey ? 10 : 1;
    let { azimuth: az, elevation: el } = latest.current;
    switch (event.key) {
      case "ArrowRight":
        az += step;
        break;
      case "ArrowLeft":
        az -= step;
        break;
      case "ArrowUp":
        el += step;
        break;
      case "ArrowDown":
        el -= step;
        break;
      case "Home":
        el = 90;
        break;
      default:
        return;
    }
    event.preventDefault();
    event.stopPropagation();
    onChange((((az % 360) + 360) % 360), Math.min(90, Math.max(0, el)), true);
  };

  const puck = puckAt(azimuth, elevation);
  // The light's direction on the screen: where the highlight is, as a share of the ball. Softness widens the lit side.
  const lx = 50 + 50 * Math.sin(azimuth * RAD) * Math.cos(elevation * RAD);
  const ly = 50 - 50 * Math.cos(azimuth * RAD) * Math.cos(elevation * RAD);
  const wide = 30 + softness * 0.5;
  const warm = Math.max(0, temperature) / 100;
  const cool = Math.max(0, -temperature) / 100;
  const lit = `rgb(${Math.round(236 + 19 * warm - 40 * cool)}, ${Math.round(236 - 10 * warm - 14 * cool)}, ${Math.round(236 - 70 * warm + 19 * cool)})`;
  const sphere = `radial-gradient(circle at ${lx.toFixed(1)}% ${ly.toFixed(1)}%, ${lit} 0%, ${lit} ${(wide * 0.25).toFixed(0)}%, #5c5c60 ${wide.toFixed(0)}%, #1b1b1e 100%)`;
  const words = directionWords(azimuth, elevation);

  return (
    <OptionalTooltip text={disabled ? null : RELIGHT_TEXT.ballTip} side="top">
      <TooltipTrigger asChild>
        <div
          ref={ball}
          className="ym-relight__ball"
          role="slider"
          tabIndex={disabled ? -1 : 0}
          aria-label="Light direction"
          aria-orientation="horizontal"
          aria-valuemin={0}
          aria-valuemax={359}
          aria-valuenow={Math.round(azimuth)}
          aria-valuetext={words.text}
          aria-disabled={disabled || undefined}
          data-disabled={disabled || undefined}
          style={{ width: BALL_SIZE, height: BALL_SIZE }}
          onKeyDown={onKeyDown}
          onPointerDown={(event) => {
            if (disabled || event.button !== 0) return;
            event.currentTarget.focus();
            event.currentTarget.setPointerCapture?.(event.pointerId);
            dragging.current = true;
            hold.current?.();
            hold.current = holdGesture();
            report.begin();
            frames.push(fromPointer(event));
          }}
          onPointerMove={(event) => {
            if (dragging.current) frames.push(fromPointer(event));
          }}
          onPointerUp={(event) => {
            if (!dragging.current) return;
            frames.cancel();
            const to = fromPointer(event);
            report.current(to.azimuth, to.elevation, true);
            end();
          }}
          onPointerCancel={() => {
            frames.cancel();
            end();
          }}
        >
          <span className="ym-relight__sphere" style={{ background: sphere }} aria-hidden="true" />
          <span className="ym-relight__rim" aria-hidden="true" />
          <span className="ym-relight__centre" aria-hidden="true" />
          <span className="ym-relight__puck" aria-hidden="true" style={{ transform: `translate(${puck.x.toFixed(1)}px, ${puck.y.toFixed(1)}px)` }} />
        </div>
      </TooltipTrigger>
    </OptionalTooltip>
  );
}
