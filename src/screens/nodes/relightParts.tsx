import type { ReactNode } from "react";
import { TooltipTrigger } from "@/components/glass/tooltip";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import type { NodePatch, RelightType } from "../../api/types";
import type { RelightItem } from "../../state/settingsGraph";

/** The copy of the Relight tab (`docs/36` §2; `design/relight/`). British spelling, short plain sentences. */
export const RELIGHT_TEXT = {
  typeLabel: "Light type",
  cardTitle: "Light",
  cardReset:
    "Sets the type and every type's values back to the defaults. Strength, colour and masks stay.",
  strengthLine: "Strength and colour are in the Light and Colour tabs.",
  directional: "The same light from one direction across the photo.",
  point: "A light at a point. It fades with distance.",
  spot: "A beam from one point to another.",
  fill: "Soft light from a whole side, like daylight from the sky or a window.",
  softnessTip: "How softly the light wraps round surfaces.",
  azimuthTip:
    "The direction the light comes from, clockwise from the top of the picture.",
  elevationTip:
    "0° is grazing, along the picture. 90° is from the camera, straight on.",
  heightTip: "How far the light is in front of the surface.",
  reachTip: "How far the light reaches before it fades out.",
  beamTip: "The full opening of the beam.",
  beamEdgeTip: "How soft the edge of the beam is. 0 is hard.",
  spreadTip: "How far the light reaches round to surfaces that face away.",
  occlusionTip:
    "How much less light reaches crevices and the space under things.",
  radiusTip: "How far a crevice looks for things above it.",
  ballHint:
    "Drag the dot, or use the sliders. Arrow keys move it 1°, with Shift 10°.",
  ballTip: "Drag the dot to move the light. Arrow keys move it 1°, Shift 10°.",
  pickPositionTip: "Click the photo to place the light. Esc ends the pick.",
  pickTargetTip: "Click the photo to aim the beam. Esc ends the pick.",
  picking: "Click the photo or drag the handle.",
  positionStart: "Upper left of the photo.",
  targetStart: "Lower right of the photo.",
  moved: "Moved from the start.",
  resetPosition: "Reset position",
  resetTarget: "Reset target",
  viewTitle: "View",
  showSurfaceMap: "Show surface map",
  showSurfaceMapTip: "Show which way each part of the photo faces, as colour.",
  showLight: "Show light",
  showLightTip: "Show the light as grey. White is full light.",
  failedDefault: "The surface can't be made: the surface model did not finish.",
  tryAgain: "Try again",
} as const;

/**
 * Which types have a kernel that renders them. All four are on: the format holds every type's values and the light runs for each (`docs/36` §14).
 * Set a type to `false` to grey it out (or to cut it) without touching anything else.
 */
export const RELIGHT_TYPE_READY: Readonly<Record<RelightType, boolean>> = {
  directional: true,
  point: true,
  spot: true,
  fill: true,
};

/** What a type's controls get: the node, and a writer of one patch of the node (a drag sends one per frame; they fold into one undo step). */
export interface RelightControlProps {
  item: RelightItem;
  /** Writes a partial of the node as one patch. `final` is false while a slider or the ball is dragged. */
  send: (partial: NodePatch, final?: boolean) => void;
  /** Which of Pick position and Pick target is on (`docs/36` §2.4). */
  picking?: "position" | "target" | null;
  /** Turns a pick on, or off (null). */
  onPick?: (mode: "position" | "target" | null) => void;
}

/** A control with its one-line tooltip. */
export function Tip({ text, children }: { text: string; children: ReactNode }) {
  return (
    <OptionalTooltip text={text} side="top">
      <TooltipTrigger asChild>
        <div className="ym-relight-tip">{children}</div>
      </TooltipTrigger>
    </OptionalTooltip>
  );
}
