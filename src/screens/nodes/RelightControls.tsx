import { CrosshairIcon } from "lucide-react";
import { TooltipTrigger } from "@/components/glass/tooltip";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import { Button, ResetLink, Slider } from "../../components";
import { newRelight } from "../../state/settingsGraph";
import { LightBall } from "./LightBall";
import { directionWords } from "./LightBall";
import { RELIGHT_TEXT, Tip } from "./relightParts";
import type { RelightControlProps } from "./relightParts";

/** The light's values of a new node, which the sliders' Reset and double click go back to (`docs/36` §2.2). */
const DEFAULTS = newRelight(0, [0, 0]).light;

const degrees = (v: number): string => `${Math.round(v)}°`;
const plain = (v: number): string => `${Math.round(v)}`;

/** Softness, the last row of the Light card for Directional, Point and Spot (`docs/36` §2.2). */
function SoftnessRow({ item, send }: RelightControlProps) {
  return (
    <Tip text={RELIGHT_TEXT.softnessTip}>
      <Slider label="Softness" value={item.light.softness} min={0} max={100} step={1} defaultValue={DEFAULTS.softness} format={plain} onChange={(softness, final) => send({ light: { softness } }, final)} />
    </Tip>
  );
}

/** The ball with its line, and the Azimuth and Elevation sliders: Directional's and Fill's direction (`docs/36` §2.4). */
function DirectionRows({ item, send, type }: RelightControlProps & { type: "directional" | "fill" }) {
  const own = item.light[type];
  const start = DEFAULTS[type];
  const set = (azimuth_deg: number, elevation_deg: number, final: boolean): void => send({ light: { [type]: { azimuth_deg, elevation_deg } } }, final);
  const words = directionWords(own.azimuth_deg, own.elevation_deg);
  return (
    <>
      <div className="ym-relight__ballrow">
        <LightBall azimuth={own.azimuth_deg} elevation={own.elevation_deg} softness={type === "fill" ? 40 : item.light.softness} temperature={item.trim.temperature} onChange={set} />
        <div className="ym-relight__ballnote">
          <strong className="ym-relight__ballname">{words.side}</strong>
          <span className="ym-relight__line">{RELIGHT_TEXT.ballHint}</span>
        </div>
      </div>
      <Tip text={RELIGHT_TEXT.azimuthTip}>
        <Slider label="Azimuth" value={own.azimuth_deg} min={0} max={359} step={1} defaultValue={start.azimuth_deg} format={degrees} onChange={(azimuth_deg, final) => send({ light: { [type]: { azimuth_deg } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.elevationTip}>
        <Slider label="Elevation" value={own.elevation_deg} min={0} max={90} step={1} defaultValue={start.elevation_deg} format={degrees} onChange={(elevation_deg, final) => send({ light: { [type]: { elevation_deg } } }, final)} />
      </Tip>
    </>
  );
}

/** Directional: the ball, Azimuth, Elevation and Softness. */
export function DirectionalControls(props: RelightControlProps) {
  return (
    <>
      <DirectionRows {...props} type="directional" />
      <SoftnessRow {...props} />
    </>
  );
}

/**
 * A Pick toggle with its line and its Reset (`docs/36` §2.4, RL-16). On, a click on the photo sets the point as one patch and ends the pick (the page keeps the
 * mode, as Pick centre of a Zoom blur; Esc and the toggle end it); Reset puts the point back as one patch.
 */
function PickRow({ name, line, tip, moved, reset, resetLabel, on, onToggle }: { name: string; line: string; tip: string; moved: boolean; reset: () => void; resetLabel: string; on: boolean; onToggle: () => void }) {
  return (
    <div className="ym-relight__pick" role="group" aria-label={name.replace("Pick ", "")}>
      <OptionalTooltip text={tip} side="top">
        <TooltipTrigger asChild>
          <span className="ym-relight-tip ym-relight-tip--inline">
            <Button variant="header" size="sm" pressed={on} icon={<CrosshairIcon aria-hidden="true" />} onClick={onToggle}>
              {name}
            </Button>
          </span>
        </TooltipTrigger>
      </OptionalTooltip>
      <span className="ym-relight__line ym-relight__pick-line">{on ? RELIGHT_TEXT.picking : line}</span>
      {moved ? <ResetLink aria-label={resetLabel} onClick={reset} /> : null}
    </div>
  );
}

const sameTo = (a: readonly [number, number], b: readonly [number, number]): boolean => a[0] === b[0] && a[1] === b[1];

/** Point: Pick position, Height, Reach and Softness. */
export function PointControls(props: RelightControlProps) {
  const { item, send, picking = null, onPick } = props;
  const own = item.light.point;
  const moved = !sameTo(own.position, DEFAULTS.point.position);
  return (
    <>
      <PickRow
        name="Pick position"
        line={moved ? RELIGHT_TEXT.moved : RELIGHT_TEXT.positionStart}
        tip={RELIGHT_TEXT.pickPositionTip}
        moved={moved}
        resetLabel={RELIGHT_TEXT.resetPosition}
        on={picking === "position"}
        onToggle={() => onPick?.(picking === "position" ? null : "position")}
        reset={() => send({ light: { point: { position: DEFAULTS.point.position } } })}
      />
      <Tip text={RELIGHT_TEXT.heightTip}>
        <Slider label="Height" value={own.height} min={0} max={100} step={1} defaultValue={DEFAULTS.point.height} format={plain} onChange={(height, final) => send({ light: { point: { height } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.reachTip}>
        <Slider label="Reach" value={own.reach} min={0} max={100} step={1} defaultValue={DEFAULTS.point.reach} format={plain} onChange={(reach, final) => send({ light: { point: { reach } } }, final)} />
      </Tip>
      <SoftnessRow {...props} />
    </>
  );
}

/** Spot: Pick position, Pick target, Height, Reach, Beam angle, Beam edge and Softness. */
export function SpotControls(props: RelightControlProps) {
  const { item, send, picking = null, onPick } = props;
  const own = item.light.spot;
  const start = DEFAULTS.spot;
  const positionMoved = !sameTo(own.position, start.position);
  const targetMoved = !sameTo(own.target, start.target);
  return (
    <>
      <PickRow
        name="Pick position"
        line={positionMoved ? RELIGHT_TEXT.moved : RELIGHT_TEXT.positionStart}
        tip={RELIGHT_TEXT.pickPositionTip}
        moved={positionMoved}
        resetLabel={RELIGHT_TEXT.resetPosition}
        on={picking === "position"}
        onToggle={() => onPick?.(picking === "position" ? null : "position")}
        reset={() => send({ light: { spot: { position: start.position } } })}
      />
      <PickRow
        name="Pick target"
        line={targetMoved ? RELIGHT_TEXT.moved : RELIGHT_TEXT.targetStart}
        tip={RELIGHT_TEXT.pickTargetTip}
        moved={targetMoved}
        resetLabel={RELIGHT_TEXT.resetTarget}
        on={picking === "target"}
        onToggle={() => onPick?.(picking === "target" ? null : "target")}
        reset={() => send({ light: { spot: { target: start.target } } })}
      />
      <Tip text={RELIGHT_TEXT.heightTip}>
        <Slider label="Height" value={own.height} min={0} max={100} step={1} defaultValue={start.height} format={plain} onChange={(height, final) => send({ light: { spot: { height } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.reachTip}>
        <Slider label="Reach" value={own.reach} min={0} max={100} step={1} defaultValue={start.reach} format={plain} onChange={(reach, final) => send({ light: { spot: { reach } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.beamTip}>
        <Slider label="Beam angle" value={own.beam_deg} min={10} max={120} step={1} defaultValue={start.beam_deg} format={degrees} onChange={(beam_deg, final) => send({ light: { spot: { beam_deg } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.beamEdgeTip}>
        <Slider label="Beam edge" value={own.beam_edge} min={0} max={100} step={1} defaultValue={start.beam_edge} format={plain} onChange={(beam_edge, final) => send({ light: { spot: { beam_edge } } }, final)} />
      </Tip>
      <SoftnessRow {...props} />
    </>
  );
}

/** Fill: the ball, Azimuth and Elevation, then Spread, Occlusion and Radius (Radius is off while Occlusion is 0, when it does nothing; `docs/36` §4.7). */
export function FillControls(props: RelightControlProps) {
  const { item, send } = props;
  const own = item.light.fill;
  const start = DEFAULTS.fill;
  return (
    <>
      <DirectionRows {...props} type="fill" />
      <Tip text={RELIGHT_TEXT.spreadTip}>
        <Slider label="Spread" value={own.spread} min={0} max={100} step={1} defaultValue={start.spread} format={plain} onChange={(spread, final) => send({ light: { fill: { spread } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.occlusionTip}>
        <Slider label="Occlusion" value={own.occlusion} min={0} max={100} step={1} defaultValue={start.occlusion} format={plain} onChange={(occlusion, final) => send({ light: { fill: { occlusion } } }, final)} />
      </Tip>
      <Tip text={RELIGHT_TEXT.radiusTip}>
        <Slider label="Radius" value={own.radius} min={0} max={100} step={1} defaultValue={start.radius} format={plain} disabled={own.occlusion === 0} onChange={(radius, final) => send({ light: { fill: { radius } } }, final)} />
      </Tip>
    </>
  );
}
