import { onlyATooltipTookIt } from "../../components/tooltipEscape";
import type { ReactNode } from "react";
import type { NodeId, PhotoSummary, ResolvedSettings } from "../../api/types";
import { NODE_TABS, panelKindOf, TabBar, tabPanelProps } from "../../components";
import type { TabId } from "../../components";
import { Spinner } from "@/components/glass/spinner";
import { Button } from "../../components";
import { useAppState } from "../../state/context";
import { cardStates, relightLine } from "../../state/graphOps";
import { removalHeadLine } from "../../state/removalUi";
import { GRADING_TEXT } from "../../state/gradeState";
import { isReady } from "../../state/photo";
import { nodeOf } from "../../state/settingsGraph";
import { surfaceOf, type AppStore } from "../../state/store";
import { facesLine } from "./faceModel";
import { AgentGradeBody } from "./AgentGradeBody";
import { NodeHead } from "./NodeHead";
import { NodeMoreMenu } from "./NodeMoreMenu";
import { NodeTab } from "./NodeTabs";
import { useFaces } from "./useFaces";
import type { NodeGraphActions } from "./useNodeGraph";

export interface NodePanelProps {
  store: AppStore;
  photo: PhotoSummary | null;
  rs: ResolvedSettings | null;
  /** The selected node. */
  node: NodeId;
  /** The tab it shows (one of `NODE_TABS` of its kind). */
  tab: TabId;
  onTab: (tab: TabId) => void;
  /** What the head's buttons and the More menu do (`useNodeGraph`). */
  graph: NodeGraphActions;
  /** The Colour tab's picks: Pick white (the Input's) and Pick colour (a corrector's), kept by `Photos`. */
  pickingWhite: boolean;
  onPickWhite: (on: boolean) => void;
  pickingColor: boolean;
  onPickColor: (on: boolean) => void;
  /** The Mask tab's pick: Pick colour of a Colour range. */
  pickingRange: boolean;
  onPickRange: (on: boolean) => void;
  /** Pick depth of a Depth row is on, and turns it on or off (`docs/23` §7.6). */
  pickingDepth?: boolean;
  onPickDepth?: (on: boolean) => void;
  /** Pick colour of a Colour Uniform node's target is on, and turns it on or off (`docs/32` §2.1). */
  pickingUniform?: boolean;
  onPickUniform?: (on: boolean) => void;
  /** Pick centre of a Zoom blur (`docs/33` §2.2) is on, and turns it on or off. */
  pickingCentre?: boolean;
  onPickCentre?: (on: boolean) => void;
  /** Which of Pick position and Pick target of a Point or Spot light is on (`docs/36` §2.4), and turns one on or off (null). */
  pickingLight?: "position" | "target" | null;
  onPickLight?: (mode: "position" | "target" | null) => void;
  /** The row at the foot: Copy settings and Paste, which act on the whole photo here too. */
  foot: ReactNode;
  /** Full screen: the panel is not shown. */
  hidden?: boolean;
  /** Inside a Reference Grade: its number for the chips (`docs/35` §4.2). Null in the photo's graph. */
  scope?: { number: number } | null;
  /** The grade is running and the inside is read only: a banner says so and the controls are off (`docs/35` §4.3). */
  readOnly?: boolean;
  /** The banner's Cancel (Esc) and Esc in a Reference Grade's panel: stops the run (`store.cancelGrade`). Without it the banner has no button. */
  onCancelGrade?: () => void;
  /** *Show nodes* of a Reference Grade's panel: goes inside. */
  onShowNodes?: (id: NodeId, inner?: number) => void;
  /** More › Ungroup nodes of a Reference Grade. */
  onUngroup?: (id: NodeId) => void;
}

/**
 * The tool panel of the node view (`docs/23` §7.5): it edits the selected node. A compact head (`NodeHead`: the number chip, the name, the
 * quiet line, Bypass, Reset and More), the tabs of the node's kind (Input RAW · Lens · Light · Colour · Detail, a corrector Light · Colour
 * · Curve · Mask, the Output Look · Detail), the cards of the tab (`NodeTab`) and the foot row. There is no title block, no Automatic
 * card and no Tone card here, and no notice of what the simple view cannot show. Every control writes the selected node.
 */
export function NodePanel({ store, photo, rs, node, tab, onTab, graph, pickingWhite, onPickWhite, pickingColor, onPickColor, pickingRange, onPickRange, pickingDepth = false, onPickDepth, pickingUniform = false, onPickUniform, pickingCentre = false, onPickCentre, pickingLight = null, onPickLight, foot, hidden, scope = null, readOnly = false, onCancelGrade, onShowNodes, onUngroup }: NodePanelProps) {
  const item = rs ? nodeOf(rs.settings, node) : undefined;
  // A Face Refinement node's head says how many faces there are (`face_state`); the panel asks the core when it opens.
  const faces = useFaces(store, photo?.id ?? null, item?.kind === "face_refinement");
  // Esc in a Reference Grade's panel, or in the panel of a node inside it while it grades, cancels the grade (`docs/35` §5.6); the screen does not leave the node view on it.
  const running = useAppState((s) => (photo && typeof node === "number" ? s.gradeRuns[photo.id]?.[node]?.kind === "grading" : false));
  // A Relight node's head says what its surface is doing (`docs/36` §2.8).
  const surface = useAppState((s) => (photo && typeof node === "number" ? surfaceOf(s, photo.id, node) : undefined));
  // An Object Removal node's head says what its removals are doing (`docs/37` §2.1).
  const phases = useAppState((s) => (photo && typeof node === "number" ? s.removalPhases[photo.id]?.[node] : undefined));
  const removalProgress = useAppState((s) => (photo ? (s.removalProgress[photo.id] ?? null) : null));
  if (!photo || !rs || !item || !isReady(photo)) {
    return (
      <aside aria-label="Tools" className="ym-tools" data-node-panel hidden={hidden || undefined}>
        <div className="ym-tools__scroll">
          {photo ? (
            <p className="ym-tools__notice">
              {photo.status.kind === "skipped" ? "There is nothing to adjust: this file can't be opened." : "This photo can be adjusted when it is developed."}
            </p>
          ) : null}
        </div>
        <div className="ym-tools__foot" role="group" aria-label="Copy and paste settings">
          {foot}
        </div>
      </aside>
    );
  }
  const settings = rs.settings;
  const marker = item.kind === "input" || item.kind === "output";
  // The Output has no More; neither have the inner Input and Output.
  const more =
    item.kind === "output" || (scope && marker) ? undefined : (
      <NodeMoreMenu
        settings={settings}
        node={node}
        side="bottom"
        buttonClassName="ym-nodehead__btn"
        readOnly={readOnly}
        onEditNote={() => graph.startNote(node)}
        onUngroup={item.kind === "agent_grade" && onUngroup ? () => onUngroup(node) : undefined}
        onRename={() => graph.startRename(node, "head")}
        onMoveEarlier={graph.moveEarlier}
        onMoveLater={graph.moveLater}
        onLink={graph.connect}
        onRemoveLink={graph.disconnect}
        onDelete={() => graph.deleteNode(node)}
      />
    );
  return (
    <aside
      aria-label="Tools"
      className="ym-tools"
      data-node-panel
      data-node-kind={item.kind}
      hidden={hidden || undefined}
      onKeyDown={(event) => {
        if (event.key !== "Escape" || !((item.kind === "agent_grade" && running) || readOnly) || !onCancelGrade || (event.defaultPrevented && !onlyATooltipTookIt(event.nativeEvent))) return;
        event.preventDefault();
        event.stopPropagation();
        onCancelGrade();
      }}
    >
      <NodeHead
        settings={settings}
        node={node}
        renaming={graph.renaming === node && graph.renamingIn === "head"}
        onStartRename={() => graph.startRename(node, "head")}
        onRename={(name) => graph.finishRename(node, name)}
        onBypass={graph.toggleBypass}
        onReset={graph.resetNode}
        scope={scope}
        readOnly={readOnly}
        noting={graph.noting === node}
        onStartNote={() => graph.startNote(node)}
        onNote={(text) => graph.finishNote(node, text)}
        line={item.kind === "removal" ? removalHeadLine(item, cardStates(settings).get(item.id as number)?.live === false, phases, removalProgress) : item.kind === "face_refinement" ? facesLine(faces) : item.kind === "relight" ? relightLine(item.bypass, cardStates(settings).get(item.id as number)?.live === false, item.light.type, surface?.phase) : undefined}
        more={more}
      />
      {readOnly ? (
        <div className="ym-grading" role="status" data-grading-banner>
          <Spinner aria-hidden="true" />
          <span>{GRADING_TEXT}</span>
          {onCancelGrade ? (
            <Button variant="secondary" size="sm" onClick={onCancelGrade}>
              Cancel (Esc)
            </Button>
          ) : null}
        </div>
      ) : null}
      {scope && marker ? null : <TabBar value={tab} onChange={onTab} tabs={NODE_TABS[panelKindOf(item.kind)]} />}
      <div className="ym-tools__scroll" data-readonly={readOnly || undefined} inert={readOnly || undefined} {...(scope && marker ? {} : tabPanelProps(tab))}>
        {item.kind === "agent_grade" && typeof node === "number" ? (
          <AgentGradeBody
            store={store}
            photoId={photo.id}
            node={node}
            item={item}
            tab={tab}
            number={cardStates(settings).get(node)?.number ?? 0}
            onEnter={(id, inner) => onShowNodes?.(id, inner)}
          />
        ) : scope && marker ? (
          <p className="ym-tools__notice">{item.kind === "input" ? "Every node inside starts from this picture." : "This is the picture the Reference Grade gives back."}</p>
        ) : (
        <NodeTab
          key={String(node)}
          store={store}
          photo={photo}
          rs={rs}
          node={node}
          tab={tab}
          pickingWhite={pickingWhite}
          onPickWhite={onPickWhite}
          pickingColor={pickingColor}
          onPickColor={onPickColor}
          pickingRange={pickingRange}
          onPickRange={onPickRange}
          pickingDepth={pickingDepth}
          onPickDepth={onPickDepth}
          pickingUniform={pickingUniform}
          onPickUniform={onPickUniform}
          pickingCentre={pickingCentre}
          onPickCentre={onPickCentre}
          pickingLight={pickingLight}
          onPickLight={onPickLight}
          graph={graph}
        />
        )}
      </div>
      <div className="ym-tools__foot" role="group" aria-label="Copy and paste settings">
        {foot}
      </div>
    </aside>
  );
}
