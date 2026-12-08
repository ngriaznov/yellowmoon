import { InfoIcon, LayersIcon, LightbulbIcon } from "lucide-react";
import { useEffect } from "react";
import { Item, ItemContent } from "@/components/glass/item";
import { Button, Card, ResetLink, Segmented } from "../../components";
import type { SegmentedOption } from "../../components";
import type { RelightType, ResolvedSettings } from "../../api/types";
import { RELIGHT_TYPE_NAME } from "../../state/graphOps";
import { nodeOf, newRelight, patchOf } from "../../state/settingsGraph";
import type { RelightItem } from "../../state/settingsGraph";
import { surfaceOf, type AppStore } from "../../state/store";
import { useAppState } from "../../state/context";
import {
  DirectionalControls,
  FillControls,
  PointControls,
  SpotControls,
} from "./RelightControls";
import { RELIGHT_TEXT, RELIGHT_TYPE_READY } from "./relightParts";
import type { RelightControlProps } from "./relightParts";

const TYPES: readonly RelightType[] = ["directional", "point", "spot", "fill"];

/** Whether the light differs from a new node's (the trims, the grade and the masks do not count). */
function changed(item: RelightItem): boolean {
  return (
    JSON.stringify(item.light) !== JSON.stringify(newRelight(0, [0, 0]).light)
  );
}

export interface RelightTabProps {
  store: AppStore;
  rs: ResolvedSettings;
  node: number;
  item: RelightItem;
  /** Which of Pick position and Pick target is on, and how to turn one on or off (null). */
  pickingLight?: "position" | "target" | null;
  onPickLight?: (mode: "position" | "target" | null) => void;
}

/**
 * A Relight node's Relight tab (`docs/36` §2.1 to §2.4, §2.8): the Light card holds the Type control, the chosen type's controls, its line and the line that says
 * where the strength and colour are. Every control writes the node as one patch (`light`, a partial group); a drag is a patch per frame that folds into one undo step.
 * Switching type changes `type` alone, so each type keeps its values. When the surface can't be made the card says so, with Try again. The View card holds **Show surface map**
 * and **Show light** (`docs/36` §2.5, RL-17): two toggles side by side, views like Show depth (no patch, no undo step), exclusive with Show mask, the row eyes and Show depth;
 * they end with the tab.
 */
export function RelightTab({ store, rs, node, item, pickingLight = null, onPickLight }: RelightTabProps) {
  const send: RelightControlProps["send"] = (partial, final = true) =>
    void store.update(patchOf(node, partial), final, rs.photo_id);
  const surface = useAppState((s) => surfaceOf(s, rs.photo_id, node));
  const type = item.light.type;
  const options: ReadonlyArray<SegmentedOption<RelightType>> = TYPES.map(
    (value) => ({
      value,
      label: RELIGHT_TYPE_NAME[value],
      disabled: !RELIGHT_TYPE_READY[value] && value !== type,
    }),
  );
  const controls = { item, send, picking: pickingLight, onPick: onPickLight };
  const view = useAppState((s) => s.relightView);
  // The views belong to the tab: they end when it goes (another tab, another node, the photo).
  useEffect(
    () => () => {
      if (store.getState().relightView !== null) store.setRelightView(null);
    },
    [store],
  );
  return (
    <>
      <Card
        title={RELIGHT_TEXT.cardTitle}
        action={
          changed(item) ? (
            <ResetLink
              size="card"
              aria-label="Reset light"
              title={RELIGHT_TEXT.cardReset}
              onClick={() => send({ light: newRelight(0, [0, 0]).light })}
            />
          ) : undefined
        }
      >
        <div className="ym-relight__type">
          <Segmented
            options={options}
            value={type}
            onChange={(next) => send({ light: { type: next } })}
            label={RELIGHT_TEXT.typeLabel}
          />
        </div>
        {type === "directional" ? <DirectionalControls {...controls} /> : null}
        {type === "point" ? <PointControls {...controls} /> : null}
        {type === "spot" ? <SpotControls {...controls} /> : null}
        {type === "fill" ? <FillControls {...controls} /> : null}
        <p className="ym-relight__line ym-relight__what">
          {RELIGHT_TEXT[type]}
        </p>
        <Item
          variant="muted"
          size="sm"
          className="ym-relight__note"
          role="note"
        >
          <InfoIcon aria-hidden="true" />
          <ItemContent>{RELIGHT_TEXT.strengthLine}</ItemContent>
        </Item>
        {surface?.phase === "failed" ? (
          <Item
            variant="muted"
            size="sm"
            className="ym-relight__note"
            role="status"
            data-failed=""
          >
            <InfoIcon aria-hidden="true" />
            <ItemContent>
              {surface.message ?? RELIGHT_TEXT.failedDefault}{" "}
              <ResetLink
                label={RELIGHT_TEXT.tryAgain}
                aria-label="Try again"
                onClick={() => void store.retrySurface(rs.photo_id, node)}
              />
            </ItemContent>
          </Item>
        ) : null}
      </Card>
      <Card title={RELIGHT_TEXT.viewTitle} last>
        <div className="ym-relight__views">
          <Button
            variant="header"
            size="sm"
            pressed={view === "surface_map"}
            icon={<LayersIcon aria-hidden="true" />}
            title={RELIGHT_TEXT.showSurfaceMapTip}
            onClick={() =>
              store.setRelightView(
                view === "surface_map" ? null : "surface_map",
              )
            }
          >
            {RELIGHT_TEXT.showSurfaceMap}
          </Button>
          <Button
            variant="header"
            size="sm"
            pressed={view === "light"}
            icon={<LightbulbIcon aria-hidden="true" />}
            title={RELIGHT_TEXT.showLightTip}
            onClick={() =>
              store.setRelightView(view === "light" ? null : "light")
            }
          >
            {RELIGHT_TEXT.showLight}
          </Button>
        </div>
      </Card>
    </>
  );
}

/** The node's item from the resolved settings, or null when it is not a Relight node. */
export function relightItemOf(
  rs: ResolvedSettings,
  node: number,
): RelightItem | null {
  const item = nodeOf(rs.settings, node);
  return item?.kind === "relight" ? item : null;
}
