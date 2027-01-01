import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { Aurora } from "@/components/glass/aurora";
import {
  ChevronDownIcon,
  CropIcon,
  SquareSplitHorizontalIcon,
} from "lucide-react";
import type {
  ColorSpace,
  NodeId,
  PhotoSummary,
  RenderStats,
  ResolvedSettings,
  ViewportMode,
} from "../api/types";
import {
  Button,
  FIRST_NODE_TAB,
  Filmstrip,
  filmstripCaption,
  NODE_FOR_SIMPLE_TAB,
  NODE_TABS,
  NodesGlyph,
  panelKindOf,
  simpleTabOf,
  TAB_IDS,
  TabBar,
  tabPanelProps,
  TitleBlock,
  useLatest,
  useStableCallback,
  useTabShortcuts,
  useWindowDrop,
} from "../components";
import { exportModel } from "../export/model";
import { cellLabel, summarise } from "../export/run";
import type { FilmstripPhoto, PanelKind, TabId } from "../components";
import { perfCount } from "../perf";
import {
  useAppState,
  useCurrentPhoto,
  useCurrentSettings,
  useStore,
} from "../state/context";
import { maskRowKinds } from "../state/maskRows";
import { REFERENCE_TEXT } from "../state/reference";
import { lookLabeller, looksInDisplayOrder } from "../state/looks";
import { folderSubline, folderTitle, isReady, photoName } from "../state/photo";
import { cardStates, MASK_KIND_NAME } from "../state/graphOps";
import { isGrading } from "../state/gradeState";
import {
  containerOf,
  firstInnerNode,
  heldBy,
  innerId,
  innerPictureKey,
  innerSettings,
} from "../state/scope";
import { scopedStore } from "../state/scopedStore";
import { withLive } from "../state/gradePanel";
import {
  hiddenByPhoto,
  hiddenFromSimpleView,
  INPUT_ID,
  isCardItem,
  MAIN_ID,
  masksOf,
  nodeOf,
  OUTPUT_ID,
} from "../state/settingsGraph";
import type { AppStore } from "../state/store";
import type { Shortcut } from "../state/shortcuts";
import { rememberFocus, restoreFocus } from "../state/focusMemory";
import { announceFacts, announcementFor } from "../state/announce";
import type { Announced } from "../state/announce";
import { useAnnouncer } from "../state/useAnnouncer";
import { useShortcuts } from "../state/useShortcuts";
import {
  fitZoomExact,
  fitZoomOf,
  showsWhole,
  ZOOMS,
  zoomKey,
  zoomStep,
} from "../state/zoom";
import { CropPanel } from "./crop/CropPanel";
import { useCropSession } from "./crop/useCropSession";
import { ExportPanel } from "./export/ExportPanel";
import { ExportCell, Header } from "./Header";
import { Menu } from "./Menu";
import { OpenReading } from "./OpenReading";
import { Divider } from "./nodes/Divider";
import { GraphArea } from "./nodes/GraphArea";
import type { GraphAreaProps } from "./nodes/GraphArea";
import { useGraphView } from "./nodes/graphView";
import { hasHandles } from "./nodes/maskGeometry";
import { NodePanel } from "./nodes/NodePanel";
import { nodesGlyphText, NodesNotice } from "./nodes/NodesNotice";
import { useNodeGraph } from "./nodes/useNodeGraph";
import { useNodeLayout } from "./nodes/useNodeLayout";
import type { PickMode } from "./PickLayer";
import { PhotoView } from "./PhotoView";
import { lookSlugOf } from "./preview";
import { useFullScreen } from "./useFullScreen";
import { ColorTab } from "./tools/ColorTab";
import { TabPane } from "./tools/pane";
import { CurveTab } from "./tools/CurveTab";
import { DetailTab } from "./tools/DetailTab";
import { LensTab } from "./tools/LensTab";
import { LightTab } from "./tools/LightTab";
import { LookTab } from "./tools/LookTab";
import { RawTab } from "./tools/RawTab";

const SPACE_LABELS: Record<ColorSpace, string> = {
  srgb: "sRGB",
  display_p3: "Display P3",
  rec2020: "Rec.2020",
};

/** "Neural · 42 ms · Display P3": the demosaic path, the last render time and the output space. */
export function statusText(stats: RenderStats): string {
  return `${stats.path === "neural" ? "Neural" : "Classical"} · ${Math.round(stats.ms)} ms · ${SPACE_LABELS[stats.space]}`;
}

/** "Neural · Display P3": the export header's status, without a render time (nothing is being rendered there). */
export function exportStatusText(stats: RenderStats): string {
  return `${stats.path === "neural" ? "Neural" : "Classical"} · ${SPACE_LABELS[stats.space]}`;
}

/** The filmstrip only draws again when its photos or the selection change, not on every slider frame. */
const PhotoStrip = memo(Filmstrip);

/**
 * Where "4 of 12 · 3 picked" is shown. The shipped answer is the filmstrip's own caption. Variant (a) puts it in the header
 * beside the status text instead (windows 1440 px and wider; narrower ones keep the caption, there is no room); `?count=header` turns
 * it on in the dev page so that both can be looked at.
 */
const COUNT_IN_HEADER =
  import.meta.env.DEV &&
  typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).get("count") === "header";

/** Variant (a): the count as a second piece of the header's status text, in the same type. */
function HeaderCount({
  photos,
  currentId,
  mode,
}: {
  photos: readonly FilmstripPhoto[];
  currentId: number | string | null;
  mode: "browse" | "export";
}) {
  return (
    <span className="ym-status ym-status--count">
      {filmstripCaption(photos, currentId, mode)}
    </span>
  );
}

/** The header's status text. It reads `render_stats` itself, so a frame drawn by the viewport redraws this span and not the screen. */
function StatusText({ forExport = false }: { forExport?: boolean }) {
  const text = useAppState((s) =>
    s.stats
      ? forExport
        ? exportStatusText(s.stats)
        : statusText(s.stats)
      : null,
  );
  return text === null ? null : <span className="ym-status">{text}</span>;
}

/** What the zoom button says and which entry of its menu is the current one, from the zoom, the core's Fit figure and an estimate of it. */
function zoomView(
  zoom: ViewportMode,
  stats: RenderStats | null,
  estimate: number | null,
): { label: string; key: string } {
  // The Fit zoom, not rounded: a fixed zoom no larger than it is Fit to the core (50 % where Fit is 62 %). The core's own figure
  // (`render_stats.fit_percent`, which counts the lens crop, the straighten angle and the crop) once it has drawn a frame, else the
  // estimate from the photo and the cell, which is all the mock has.
  const fit = fitZoomOf(stats, estimate);
  const whole = showsWhole(zoom, fit);
  const fitPercent = fit === null ? null : Math.round(fit);
  const label =
    whole || zoom.kind === "fit"
      ? fitPercent === null
        ? "Fit"
        : `Fit ${fitPercent}%`
      : `${Math.round(zoom.value)}%`;
  return { label, key: zoomKey(whole ? { kind: "fit" } : zoom) };
}

interface ZoomMenuProps {
  store: AppStore;
  photo: PhotoSummary | null;
  /** The Input's orientation and crop, which decide the Fit zoom's estimate. Two fields, not the Input: an Exposure drag changes the Input and must not draw the menu. */
  orientation: ResolvedSettings["values"]["input"]["orientation"] | undefined;
  crop: ResolvedSettings["values"]["input"]["crop"] | undefined;
  /** The photo cell's size, for the estimate of the Fit zoom. */
  cell: { width: number; height: number; scale: number } | null;
}

/** The header's zoom button and menu. It reads the zoom and `render_stats` itself: a wheel zoom or a frame redraws this button only. */
const ZoomMenu = memo(function ZoomMenu({
  store,
  photo,
  orientation,
  crop,
  cell,
}: ZoomMenuProps) {
  const estimate =
    cell && photo
      ? fitZoomExact(
          cell,
          photo,
          orientation === undefined
            ? null
            : { orientation, crop: crop ?? null },
        )
      : null;
  const label = useAppState((s) => zoomView(s.zoom, s.stats, estimate).label);
  const key = useAppState((s) => zoomView(s.zoom, s.stats, estimate).key);
  return (
    <Menu
      label="Zoom"
      options={ZOOMS.map((z) => ({ value: z.key, label: z.label }))}
      value={key}
      onSelect={(next) => {
        const z = ZOOMS.find((item) => item.key === next);
        if (z) void store.setZoom(z.mode);
      }}
      trigger={({ ref, ...props }) => (
        <Button
          variant="header"
          className="ym-fit"
          ref={ref}
          title="Zoom (Z toggles Fit and 100%, F full screen)"
          {...props}
        >
          {label}
          <ChevronDownIcon data-icon="inline-end" aria-hidden="true" />
        </Button>
      )}
    />
  );
});

/**
 * The header's "Add photos" button: the system's file dialog for ARW files, and what is chosen goes into the session after the
 * photos that are open (⌘O does the same; ⇧⌘O or a drop adds a folder). It is off while a dialog or an open is under way, so a second
 * click cannot ask twice.
 */
const AddPhotosButton = memo(function AddPhotosButton({
  store,
}: {
  store: AppStore;
}) {
  const opening = useAppState((s) => s.opening);
  const reading = useAppState((s) => s.openProgress !== null);
  if (reading) return <OpenReading variant="header" />;
  return (
    <Button
      variant="header"
      disabled={opening}
      onClick={() => void store.openDialog("files")}
      title="Add photos (⌘O)"
    >
      Add photos
    </Button>
  );
});

/**
 * "Copy settings" and "Paste" (⇧⌘C, ⇧⌘V; the Edit menu has them and "Paste Settings to Picked" too), in the row at the foot of the tool
 * panel: the header has no room for them at its narrowest (`docs/11` §Copy and paste settings). Copy needs a photo that is developed;
 * Paste needs something copied as well, and its title names the photo the settings came from.
 */
const CopyPasteButtons = memo(function CopyPasteButtons({
  store,
  canCopy,
}: {
  store: AppStore;
  canCopy: boolean;
}) {
  const source = useAppState((s) => s.copied?.source ?? null);
  return (
    <>
      <Button
        variant="header"
        disabled={!canCopy}
        onClick={() => void store.copySettings()}
        title="Copy the settings of this photo (⇧⌘C)"
      >
        Copy settings
      </Button>
      <Button
        variant="header"
        disabled={!canCopy || source === null}
        onClick={() => void store.pasteSettings("this")}
        title={
          source === null
            ? "Copy the settings of a photo first (⇧⌘C)"
            : `Paste the settings of ${source} (⇧⌘V)`
        }
      >
        Paste
      </Button>
    </>
  );
});

interface HeaderActionsProps {
  store: AppStore;
  photo: PhotoSummary | null;
  orientation: ResolvedSettings["values"]["input"]["orientation"] | undefined;
  crop: ResolvedSettings["values"]["input"]["crop"] | undefined;
  cell: { width: number; height: number; scale: number } | null;
  before: boolean;
  cropping: boolean;
  /** Crop needs settings to crop. */
  canCrop: boolean;
  nodesOn: boolean;
  onCrop: () => void;
  onNodes: () => void;
}

/**
 * Before, Crop, Nodes, Add photos and the zoom menu. They are data and two stable callbacks, so a tick of a slider drag, which gives the
 * screen new settings, does not draw them (U-02).
 */
const HeaderActions = memo(function HeaderActions({
  store,
  photo,
  orientation,
  crop,
  cell,
  before,
  cropping,
  canCrop,
  nodesOn,
  onCrop,
  onNodes,
}: HeaderActionsProps) {
  return (
    <>
      <Button
        variant="header"
        pressed={before}
        onClick={() => void store.toggleBefore()}
        title="Before and after (\)"
        icon={<SquareSplitHorizontalIcon aria-hidden="true" />}
      >
        <span className="ym-header-label">Before</span>
      </Button>
      <Button
        variant="header"
        pressed={cropping}
        disabled={!canCrop}
        onClick={onCrop}
        title="Crop (C)"
        icon={<CropIcon aria-hidden="true" />}
      >
        <span className="ym-header-label">Crop</span>
      </Button>
      <Button
        variant="header"
        pressed={nodesOn}
        disabled={cropping}
        onClick={onNodes}
        title="Nodes (N)"
        data-focus-home="nodes"
        icon={<NodesGlyph />}
      >
        <span className="ym-header-label">Nodes</span>
      </Button>
      <AddPhotosButton store={store} />
      <ZoomMenu
        store={store}
        photo={photo}
        orientation={orientation}
        crop={crop}
        cell={cell}
      />
    </>
  );
});

/**
 * The Export cell of the header. It reads the run and the picks itself, so a tile finishing in an export redraws this button, not the
 * screen.
 */
function ExportCellContainer({ store }: { store: AppStore }) {
  const exporting = useAppState((s) => s.panel === "export");
  // While the panel is open it says where the export is; the cell keeps its name, as in the mockup.
  const label = useAppState((s) => {
    if (s.panel === "export") return "Export";
    if (s.exportRun) return cellLabel(s.exportRun);
    const nPicked = s.session?.picked.length ?? 0;
    return nPicked > 1 ? `Export ${nPicked}` : "Export";
  });
  const progress = useAppState((s) =>
    s.panel !== "export" && s.exportRun?.phase === "running"
      ? summarise(s.exportRun).percent
      : undefined,
  );
  return (
    <ExportCell
      label={label}
      current={exporting}
      progress={progress}
      onClick={() =>
        store.getState().panel === "export"
          ? store.closeExport()
          : store.openExport()
      }
    />
  );
}

interface GraphHostProps extends Omit<
  GraphAreaProps,
  "expanded" | "onToggleExpanded" | "hidden"
> {
  /** The node view is on. Off, the graph stays built and hidden. */
  active: boolean;
  /** The divider's place and Expand (`useNodeLayout`), as values and stable functions: the host is drawn again only when one of them changes. */
  editor: number;
  area: number;
  min: number;
  max: number;
  expanded: boolean;
  onResize: (editorPx: number) => void;
  onNudge: (deltaPx: number) => void;
  onResetDivider: () => void;
  onToggleExpanded: () => void;
}

/** Whether two sets of props hold the same values, one by one. */
function sameProps<P extends object>(a: P, b: P): boolean {
  const x = a as Record<string, unknown>;
  const y = b as Record<string, unknown>;
  const keys = Object.keys(x);
  return (
    keys.length === Object.keys(y).length &&
    keys.every((key) => Object.is(x[key], y[key]))
  );
}

/**
 * The divider and the graph of the node view. Opening the node view builds the graph (xyflow, the cards, their shadows), which takes 300 to
 * 500 ms; the first opening pays it and closing only hides it, so the next opening is a change of `hidden` (U-02). While it is hidden
 * it is not drawn again when the screen draws, and while it is shown it is drawn again only when its props change: the settings it gets are
 * the graph's view of them (`useGraphView`), the same object through a drag of the panel's sliders. Both sit in one landmark, "Node graph area".
 */
const GraphHost = memo(
  function GraphHost({
    active,
    editor,
    area,
    min,
    max,
    expanded,
    onResize,
    onNudge,
    onResetDivider,
    onToggleExpanded,
    ...graph
  }: GraphHostProps) {
    return (
      // The wrapper is the landmark the divider needs (axe `region`: every element belongs to one): it is `display: contents`, so the divider
      // and the graph stay grid items of the screen, and it is hidden with them (`.ym-node-view[hidden]` stays `display: none`).
      <div
        role="region"
        aria-label="Node graph area"
        className="ym-node-view"
        hidden={!active || undefined}
      >
        <Divider
          editor={editor}
          area={area}
          min={min}
          max={max}
          onResize={onResize}
          onNudge={onNudge}
          onReset={onResetDivider}
          hidden={!active}
        />
        <GraphArea
          {...graph}
          expanded={expanded}
          onToggleExpanded={onToggleExpanded}
          hidden={!active}
        />
      </div>
    );
  },
  (prev, next) => (!prev.active && !next.active) || sameProps(prev, next),
);

/**
 * The Photos screen (`design/mockups/photos.html`, `docs/11-ui.md` §Photos): the header with
 * Before, Crop, Nodes, Add photos and the zoom menu, the photo, the filmstrip and the tool panel with its
 * seven tabs. The Crop panel and the Export panel replace the tool panel. F shows the photo alone, filling the window
 * (`docs/11` §Full screen). Nodes (N) is the node view (`docs/23` §7.1, layout A): the photo on top, a divider, the graph under it in
 * place of the filmstrip (its toolbar holds the photo switcher), the panel as before. Which view is on, the divider and Expand belong to the
 * window, as the tab does: nothing about them is saved.
 */
export function Photos() {
  perfCount("Photos");
  const store = useStore();
  const { text: announced, announcer } = useAnnouncer();
  const session = useAppState((s) => s.session);
  const looks = useAppState((s) => s.looks);
  const before = useAppState((s) => s.before);
  const thumbnails = useAppState((s) => s.thumbnails);
  const photo = useCurrentPhoto();
  const realRs = useCurrentSettings();
  // While a grade runs the screen shows the agent's latest round (`docs/35` §4.3): the settings with the live round folded in. The store's own are untouched.
  const gradePanels = useAppState((s) => s.gradePanels);
  const rs = useMemo(
    () => withLive(realRs, photo?.id ?? null, gradePanels),
    [realRs, photo?.id, gradePanels],
  );

  // What changes often is read where it is shown, not here: the zoom and `render_stats` by the zoom button and the status text, the
  // export run by the Export cell. A frame drawn by the viewport or a tile finished by an export does not redraw this screen.
  const panel = useAppState((s) => s.panel);
  // What only the Export panel needs is not subscribed to while it is closed: the settings of every photo change with each slider move.
  const exportScope = useAppState((s) =>
    s.panel === "export" ? s.exportScope : null,
  );
  const exportOptions = useAppState((s) =>
    s.panel === "export" ? s.exportOptions : null,
  );
  const settings = useAppState((s) =>
    s.panel === "export" ? s.settings : null,
  );
  const preferences = useAppState((s) =>
    s.panel === "export" ? s.preferences : null,
  );
  const overlay = useAppState((s) => s.overlay);
  const [tab, setTab] = useState<TabId>("look");
  // The tabs that were opened: they stay mounted (hidden) so that coming back to one is a change of `hidden`, not a build.
  const visited = useRef<Set<TabId>>(new Set());
  // The simple view (today's Photos) or the node view (`docs/23`), and the node the graph is on. Both are the window's: nothing is kept.
  const [view, setView] = useState<"simple" | "nodes">("simple");
  // The node view takes the keyboard focus when it opens and gives it back when it closes (`docs/11` §Node view): `moveFocusWith` is called
  // in the event that changes the view, where the focused control is still the one to come back to, and the effect below moves the focus
  // once the view is drawn.
  const nodesFocus = useRef<"in" | "out" | null>(null);
  const moveFocusWith = (direction: "in" | "out"): void => {
    if (direction === "in") rememberFocus("nodes");
    nodesFocus.current = direction;
  };
  const [selectedNode, setSelectedNode] = useState<NodeId>(MAIN_ID);
  // The Reference Grade the node view is inside, or null in the photo's graph (`docs/35` §4). It is the window's: nothing is kept.
  const [scope, setScope] = useState<number | null>(null);
  // The tab each kind of node shows in the node view; nodes of one kind share it (`docs/23` §7.5 *Tab memory*).
  const [nodeTabs, setNodeTabs] =
    useState<Record<PanelKind, TabId>>(FIRST_NODE_TAB);
  // Pick white (Colour › White balance, or W) or Pick colour (Colour › Colour warp): one crosshair layer over the photo, so the two are
  // exclusive. `asked` is what was asked for, and on which node (a node change ends a pick: `docs/23` §8); `picking` (below, once the crop,
  // the tab and the node are known) is what is on.
  const [asked, setAsked] = useState<{ mode: PickMode; node: NodeId } | null>(
    null,
  );
  // Files dropped anywhere on the window are added to the session, as on Start (`docs/11` §Photos); a dialog takes the drop away.
  const { dragging } = useWindowDrop({
    onDrop: (paths) => void store.openPaths(paths),
    enabled: overlay === null,
  });
  const [cell, setCell] = useState<{
    width: number;
    height: number;
    scale: number;
  } | null>(null);
  const crop = useCropSession(store, photo, rs, (sentence) => announcer.say(sentence));
  // The tabs are kept while the tool panel is the panel; when Crop, the Export panel or the node view replaces it they go with it, and the next
  // time only the tab on show is built (not all that were ever opened at once).
  if (!crop.session && panel === "tools" && view === "simple")
    visited.current.add(tab);
  else visited.current.clear();

  const ordered = useMemo(() => looksInDisplayOrder(looks ?? []), [looks]);
  // The look chip names the look alone, so a title that two libraries share says which one it is ("Film · LogC3").
  const lookName = useMemo(() => {
    const label = lookLabeller(looks ?? []);
    const byId = new Map((looks ?? []).map((l) => [l.id, l]));
    return (id: string): string => {
      const look = byId.get(id);
      return look ? label(look) : lookSlugOf(id);
    };
  }, [looks]);

  const photos = session?.photos ?? [];
  const cropping = crop.active;
  // The node the graph and the panel are on: the one that was chosen while the photo has it (an undo may take it away), else Main.
  // Inside a Reference Grade the graph, the panel and the keys work on the inner graph as the view has it (`state/scope.ts`).
  const container = containerOf(rs?.settings, scope);
  const inside = scope !== null && container !== undefined;
  const viewRs = useMemo(
    () => (rs && container ? innerSettings(rs, container) : rs),
    [rs, container],
  );
  const graphSettings = viewRs?.settings ?? null;
  const selectedItem = graphSettings
    ? nodeOf(graphSettings, selectedNode)
    : undefined;
  const onNode = selectedItem
    ? selectedNode
    : inside && container
      ? firstInnerNode(container)
      : MAIN_ID;
  // The run of the container the view is inside: while it grades, the inside is read only (`docs/35` §4.3).
  const gradeRuns = useAppState((s) => s.gradeRuns);
  // Claude Code or Antigravity grades now (`AutoStatus.effective`): the Reference Grade entry of Add node is on (`docs/35` §2.5).
  useEffect(() => {
    // The cached read starts no program (`docs/22` D7); `auto_status_changed` keeps it right after.
    if (view === "nodes") void store.refreshAutoCached();
  }, [view, store]);
  const surfaceModelMissing = !useAppState((s) => s.surfaceModel);
  const agentAvailable = useAppState(
    (s) => s.auto?.effective === "claude" || s.auto?.effective === "agy",
  );
  const runsOfPhoto = photo ? gradeRuns[photo.id] : undefined;
  const runOf = useCallback(
    (id: NodeId) => (typeof id === "number" ? runsOfPhoto?.[id] : undefined),
    [runsOfPhoto],
  );
  const readOnly =
    inside && isGrading(scope === null ? undefined : runsOfPhoto?.[scope]);
  const readOnlyNow = useLatest(readOnly);

  // A Film node has the corrector's panel until its own tabs are built (F-09, `docs/24` §4.1).
  const onKind: PanelKind = selectedItem
    ? panelKindOf(selectedItem.kind)
    : "corrector";
  // A corrector and a Film node both have masks (`docs/24` section 4.3).
  const hasMasks =
    onKind === "corrector" ||
    onKind === "film" ||
    onKind === "face_refinement" ||
    onKind === "color_uniform" ||
    onKind === "blur" ||
    onKind === "relight";
  const nodeTab = nodeTabs[onKind];
  const nodeTabList = NODE_TABS[onKind];
  const onNodeNow = useLatest(onNode);
  // Pick white and Pick colour belong to the Colour tab (`docs/11` §Pick white, §Colour warp; in the node view the Input's Colour tab has
  // Pick white and a corrector's has Pick colour): a mode is on only while that tab is the one shown, in the tool panel (the Export and Crop
  // panels replace it), and only on the node it was asked on. It is read from the tab and the node, not switched off at each way of
  // leaving, so a click on a tab, ⌘1 to ⌘7, the Look tab's links, a click on another card and the panels all end it in the same render that
  // hides the tab: the layer is gone at once and takes no click. Leaving the screen (Start, the wizard) unmounts this one, and with it the mode.
  const colourShown =
    panel === "tools" &&
    (view === "nodes" ? nodeTab : tab) === "color" &&
    !cropping;
  // The Mask tab's pick (Pick colour of a Colour range, `docs/23` §7.6) belongs to the Mask tab of the node view and to the Colour range row
  // that is selected: it ends with the tab, the node or the photo, as the others do, and with the row.
  const maskRow = useAppState((s) => s.maskRow);
  const maskRows = isCardItem(selectedItem) ? selectedItem.masks.items : [];
  const rowIndex =
    maskRow !== null && maskRow < maskRows.length ? maskRow : null;
  const selectedMask = rowIndex === null ? undefined : maskRows[rowIndex];
  const rangeShown =
    panel === "tools" &&
    view === "nodes" &&
    nodeTab === "mask" &&
    hasMasks &&
    !cropping &&
    selectedMask?.kind === "color_range" &&
    selectedMask.enabled;
  // Pick depth (`docs/23` §7.6) is the same for the selected Depth row.
  const depthShown =
    panel === "tools" &&
    view === "nodes" &&
    nodeTab === "mask" &&
    hasMasks &&
    !cropping &&
    selectedMask?.kind === "depth" &&
    selectedMask.enabled;
  // Pick colour of a Colour Uniform node's target (`docs/32` §2.1) belongs to the Compress tab of that node.
  const uniformShown =
    panel === "tools" &&
    view === "nodes" &&
    nodeTab === "compress" &&
    selectedItem?.kind === "color_uniform" &&
    !cropping;
  // Pick centre of a Zoom blur (`docs/33` §2.2) belongs to the Blur tab of a Blur node whose type is Zoom.
  const centreShown =
    panel === "tools" &&
    view === "nodes" &&
    nodeTab !== "mask" &&
    selectedItem?.kind === "blur" &&
    selectedItem.type === "zoom" &&
    !cropping;
  // Pick position and Pick target of a Point or Spot light (`docs/36` §2.4) belong to the Relight tab of a Relight node of that type (a target is a Spot's).
  const lightShown =
    panel === "tools" &&
    view === "nodes" &&
    nodeTab === "relight" &&
    selectedItem?.kind === "relight" &&
    (selectedItem.light.type === "point" || selectedItem.light.type === "spot") &&
    !cropping;
  const picking: PickMode | null =
    asked !== null &&
    asked.node === onNode &&
    (asked.mode === "range"
      ? rangeShown
      : asked.mode === "depth"
        ? depthShown
        : asked.mode === "uniform"
          ? uniformShown
          : asked.mode === "centre"
            ? centreShown
            : asked.mode === "position"
              ? lightShown
              : asked.mode === "target"
                ? lightShown && selectedItem?.kind === "relight" && selectedItem.light.type === "spot"
                : colourShown)
      ? asked.mode
      : null;
  /** Starts a pick on the selected node, or ends it (null). */
  const setPicking = useCallback(
    (mode: PickMode | null, node?: NodeId): void => {
      setAsked(
        mode === null ? null : { mode, node: node ?? onNodeNow.current },
      );
    },
    [onNodeNow],
  );
  // What was asked for is forgotten with it, so coming back to Colour finds the mode off. A photo that changes, by whatever road (the
  // filmstrip, the arrows, Delete, an undo of a removal), ends it too, if it is not ended already.
  useEffect(() => {
    if (asked !== null && picking === null) setAsked(null);
  }, [asked, picking]);
  const photoId = photo?.id ?? null;
  useEffect(() => {
    setPicking(null);
    // A node of the last photo may not be on this one; switching photos leaves a Reference Grade first (`docs/35` §4.4).
    setSelectedNode(MAIN_ID);
    setScope(null);
  }, [photoId, setPicking]);
  // The selected pin of the colour warp is an index into one node's pins: another node starts with none.
  useEffect(() => {
    store.selectWarpPin(null);
    // A mask row is an index into one node's rows: another node starts with none selected.
    store.selectMaskRow(null);
  }, [store, onNode]);
  // Full screen (F): the photo alone. The Export panel and Crop need the panel, so neither shares the window with it.
  const fullScreen = useFullScreen(!cropping && panel !== "export");
  // The node view's layout is on while the view is and the window is not full screen (the photo alone is the whole window then).
  const nodesOn = view === "nodes" && !fullScreen.on;
  const nodeLayout = useNodeLayout(nodesOn);
  // Focus in and out of the node view. In: the first control of the graph area, "Add node" at the start of the toolbar, so Tab goes on into the
  // graph and its card, and ← and → still step photos (a focus on the card would make them move between nodes). Out: the control that had the
  // focus when the view opened, else the header's Nodes button; the graph is hidden and `inert` by then, so the focus has fallen to `body`.
  useEffect(() => {
    const direction = nodesFocus.current;
    nodesFocus.current = null;
    if (direction === "out") {
      restoreFocus("nodes", () =>
        document.querySelector<HTMLElement>('[data-focus-home="nodes"]'),
      );
      return;
    }
    if (direction === "in")
      document
        .querySelector<HTMLElement>(".ym-graph__bar button")
        ?.focus({ preventScroll: true });
  }, [view]);
  // The Export panel gives the focus back when it closes (Esc, Done, ← Back to photos, the header's Export cell, a tab shortcut): to the control
  // that had it when ⌘E or the cell opened the panel (`AppStore.openExport`), else to the header's Export button.
  const wasExporting = useRef(false);
  useEffect(() => {
    if (wasExporting.current && panel !== "export")
      restoreFocus("export", () =>
        document.querySelector<HTMLElement>('[data-focus-home="export"]'),
      );
    wasExporting.current = panel === "export";
  }, [panel]);
  // The graph is built the first time the node view opens and stays built (hidden) when it closes, for the photo it was built for: another photo
  // builds it again on the next opening (xyflow fits the view to a canvas that has a size).
  const graphFor = useRef<number | string | null | undefined>(undefined);
  if (nodesOn) graphFor.current = photo?.id ?? null;
  const showGraph =
    nodesOn ||
    (graphFor.current !== undefined &&
      graphFor.current === (photo?.id ?? null));
  // Show mask (`docs/23` §5.8): the core draws the mask of the corrector the node view has selected. It is on only while the node view is (not
  // in the simple view or full screen), not while Crop or Export shows, and only on a corrector: the Input and the Output have no mask. The
  // view's on and style are the store's and come back with the node; the core is told when any of them changes, and for a new photo.
  const maskOn = useAppState((s) => s.maskView.on);
  const viewMaskNode =
    nodesOn &&
    !cropping &&
    panel !== "export" &&
    graphSettings !== null &&
    // An Object Removal node has no mask rows, but Show mask shows its holes (its key `w k`, `docs/37` §2.5).
    (hasMasks || onKind === "removal") &&
    typeof onNode === "number"
      ? onNode
      : null;
  // The core is told the container and the inner id (`MaskView.inner`, `docs/35` §3.3), not the view's number.
  const maskNode = viewMaskNode === null ? null : (scope ?? viewMaskNode);
  const maskInner =
    viewMaskNode !== null && scope !== null ? innerId(viewMaskNode) : null;
  const photoOnScreen = photo?.id ?? null;
  useEffect(() => {
    store.setMaskNode(maskNode, maskInner);
  }, [store, maskNode, maskInner, photoOnScreen]);
  // Leaving the screen ends it.
  useEffect(() => () => store.setMaskNode(null), [store]);
  // A mask row's eye is an index into the node's rows (`docs/23` §7.6): it ends when the rows come to be other rows (one is added, removed or moved,
  // an undo, a paste), and when a pick starts. The node, the photo, the Before view and Esc end it in the store and below.
  const maskRowsKey = `${photoOnScreen}:${scope ?? ""}:${viewMaskNode}:${maskRowKinds(graphSettings, viewMaskNode)}`;
  useEffect(() => store.setMaskEye(null), [store, maskRowsKey]);
  useEffect(() => {
    if (picking !== null) store.setMaskEye(null);
  }, [store, picking]);
  // The photos whose graph has more than the simple view shows (a glyph on their thumbnails): a Map that is the same while the answer is.
  const hiddenNodes = useAppState((s) => hiddenByPhoto(s.settings));
  // A Colour Uniform node that was just added opens on its Compress tab with Pick colour on (`docs/32` §4).
  // A Blur node that was just added opens on its Blur tab (`docs/33` §4).
  const onAdded = useCallback(
    (
      id: NodeId,
      kind: "color_uniform" | "blur" | "relight" | "removal" | "agent_grade",
    ): void => {
      if (kind === "agent_grade") {
        // A new Reference Grade opens on its Grade tab, asking for a reference (`docs/35` §2.5).
        setNodeTabs((was) => ({ ...was, agent_grade: "grade" }));
        return;
      }
      if (kind === "removal") {
        // A new Object Removal node opens on its Removal tab, with the Spot tool ready (`docs/37` §2.7).
        setNodeTabs((was) => ({ ...was, removal: "removal" }));
        store.setRemovalTool("spot");
        return;
      }
      if (kind === "relight") {
        // A new Relight node opens on its Relight tab (`docs/36` §2.8).
        setNodeTabs((was) => ({ ...was, relight: "relight" }));
        return;
      }
      if (kind === "blur") {
        setNodeTabs((was) => ({ ...was, blur: "blur" }));
        return;
      }
      setNodeTabs((was) => ({ ...was, color_uniform: "compress" }));
      setAsked({ mode: "uniform", node: id });
    },
    [store],
  );
  // Inside a Reference Grade the panel and the graph's operations talk to the scoped store: it wraps what they send as a patch of the
  // container and reads the inner graph back (`state/scopedStore.ts`).
  const scoped = useMemo(
    () =>
      scope === null
        ? store
        : scopedStore(
            store,
            scope,
            () =>
              containerOf(
                withLive(
                  store.currentSettings(),
                  store.currentPhoto()?.id ?? null,
                  store.getState().gradePanels,
                )?.settings,
                scope,
              ),
            () => readOnlyNow.current,
          ),
    [store, scope, readOnlyNow],
  );
  const graph = useNodeGraph({
    store: scoped,
    settings: graphSettings,
    photoId: photo?.id ?? null,
    selected: onNode,
    select: setSelectedNode,
    onAdded,
    scope,
    readOnly,
  });
  const rsNow = useLatest(rs);
  const scopeNow = useLatest(scope);
  // The focus goes to a card once the graph is drawn again for the other graph: the selected card inside, the container when leaving.
  const cardFocus = useRef<NodeId | null>(null);
  /**
   * Goes inside Reference Grade `id` (`docs/35` §4.2): a double click on its card, Enter, *Show nodes*, and the Nodes tab of AG-10 with
   * `inner` (the inner id of the node to select). The first inner node is selected when none is named.
   */
  const enter = useCallback(
    (id: NodeId, inner?: number): void => {
      const target = containerOf(
        rsNow.current?.settings,
        typeof id === "number" ? id : null,
      );
      if (!target || typeof id !== "number") return;
      setPicking(null);
      setScope(id);
      const first = inner !== undefined ? inner + 1 : firstInnerNode(target);
      setSelectedNode(first);
      cardFocus.current = first;
      announcer.say(
        `Inside ${target.name}, ${heldBy(target)} ${heldBy(target) === 1 ? "node" : "nodes"}.`,
      );
    },
    [rsNow, setPicking, announcer],
  );
  /** Leaves the container: the container is selected again (`docs/35` §4.4). */
  const leave = useCallback((): void => {
    const was = scopeNow.current;
    if (was === null) return;
    setPicking(null);
    setScope(null);
    setSelectedNode(was);
    cardFocus.current = was;
    announcer.say("Back in the graph.");
  }, [scopeNow, setPicking, announcer]);
  // An undo that takes the container away leaves it too.
  useEffect(() => {
    if (scope !== null && !container && rs) setScope(null);
  }, [scope, container, rs]);
  useEffect(() => {
    const target = cardFocus.current;
    if (target === null) return;
    cardFocus.current = null;
    requestAnimationFrame(() =>
      requestAnimationFrame(() =>
        document
          .querySelector<HTMLElement>(`[data-node-card="${String(target)}"]`)
          ?.focus({ preventScroll: true }),
      ),
    );
  }, [scope]);
  /** More › Ungroup nodes: the container's nodes become ordinary nodes of the photo's graph, one undo step (`docs/35` §4.5). */
  const ungroup = useCallback(
    (id: NodeId): void => {
      if (typeof id !== "number") return;
      void store.ungroupNodes(id).then((plan) => {
        if (!plan) return;
        setScope(null);
        setSelectedNode(plan.nodes[0]?.node ?? MAIN_ID);
        cardFocus.current = plan.nodes[0]?.node ?? MAIN_ID;
      });
    },
    [store],
  );
  const graphView = useGraphView(graphSettings);
  // A card shows the picture after its node (`docs/23` §5.7), which the store asks the core for while the node view is on (when a change
  // has landed, never during a drag). Until a node's first picture arrives its card shows the photo's thumbnail, the filmstrip's.
  useEffect(
    () => (nodesOn ? store.watchNodeThumbnails() : undefined),
    [store, nodesOn],
  );
  const nodePictures = useAppState((s) =>
    photo ? s.nodeThumbnails[photo.id] : undefined,
  );
  const photoThumbnail = photo ? thumbnails[photo.id] : undefined;
  // Inside a Reference Grade a card shows the picture the core made for that inner node (kept under `innerPictureKey`).
  const thumbnailOf = useCallback(
    (id: NodeId): string | undefined =>
      (typeof id === "number"
        ? nodePictures?.[
            scope === null ? id : innerPictureKey(scope, innerId(id))
          ]
        : undefined) ?? photoThumbnail,
    [nodePictures, photoThumbnail, scope],
  );

  // In the Export panel the filmstrip dims the photos that won't be exported.
  const included = useMemo(
    () =>
      panel === "export" && settings && exportScope && exportOptions
        ? exportModel(
            { session, settings, looks, preferences },
            exportScope,
            exportOptions,
          ).included
        : null,
    [panel, session, settings, looks, preferences, exportScope, exportOptions],
  );

  const strip: FilmstripPhoto[] = useMemo(
    () =>
      photos.map((p) => {
        const nodes = hiddenNodes.get(p.id);
        return {
          id: p.id,
          name: photoName(p.file_name),
          src: thumbnails[p.id],
          status:
            p.status.kind === "ready"
              ? "ready"
              : p.status.kind === "skipped"
                ? "failed"
                : "developing",
          picked: p.picked,
          included: included?.has(p.id) ?? false,
          nodes: nodes ? nodesGlyphText(nodes) : undefined,
        };
      }),
    [photos, thumbnails, included, hiddenNodes],
  );

  // Choose reference › Photo in the strip (`docs/35` §9, kept from `docs/34` §9.2): the filmstrip takes the graph's place while a node is choosing its reference in the node view.
  // The photo being graded is off ("This photo"), and so is one still developing or that could not be opened ("Developing"), each with its tooltip.
  const choosing = useAppState((s) => s.choosing);
  const chooserOn =
    choosing !== null &&
    panel === "tools" &&
    nodesOn &&
    !cropping &&
    choosing.photo === photo?.id &&
    choosing.node === onNode;
  useEffect(() => {
    if (choosing !== null && !chooserOn) store.stopChoosingReference();
  }, [store, choosing, chooserOn]);
  const chooser = useMemo(
    () =>
      chooserOn
        ? {
            photos: strip.map((p) =>
              p.id === photo?.id
                ? {
                    ...p,
                    off: REFERENCE_TEXT.samePhoto,
                    badge: REFERENCE_TEXT.chooserThisPhoto,
                  }
                : p.status !== "ready"
                  ? {
                      ...p,
                      off: REFERENCE_TEXT.notReady,
                      badge:
                        p.status === "developing"
                          ? REFERENCE_TEXT.chooserDeveloping
                          : undefined,
                    }
                  : p,
            ),
            currentId: photo?.id ?? null,
            onChoose: (id: number | string) =>
              void store.chooseReferencePhoto(id as number),
          }
        : undefined,
    [chooserOn, strip, photo?.id, store],
  );

  /** Leaving a photo ends a crop in progress without keeping it. */
  const cropSession = useLatest(crop.session);
  // The filmstrip's windowed range: the shell makes again a thumbnail it let go of while the photo was out of sight (`docs/26` H-11).
  const onStripInView = useCallback(
    (ids: number[]) => store.thumbnailsInView(ids),
    [store],
  );
  const select = useCallback(
    (id: number | string) => {
      cropSession.current?.cancel();
      setPicking(null);
      void store.setCurrent(Number(id));
    },
    [store, cropSession],
  );
  const togglePickOf = useCallback(
    (id: number | string) => void store.togglePick(Number(id)),
    [store],
  );
  /**
   * Remove from filmstrip (the thumbnail's menu, Delete): a crop or a pick in progress ends first, as when another photo is chosen,
   * so nothing is left of a mode on a photo that is gone.
   */
  const removePhoto = useCallback(
    (id: number | string) => {
      cropSession.current?.cancel();
      setPicking(null);
      void store.removePhotos([Number(id)]);
    },
    [store, cropSession],
  );
  const removePicked = useCallback(() => {
    cropSession.current?.cancel();
    setPicking(null);
    void store.removePickedPhotos();
  }, [store, cropSession]);

  /** ← and →. A crop in progress stays: leaving it is a click on another photo or on Cancel. */
  const stepPhoto = (direction: -1 | 1): Promise<void> | void => {
    if (crop.session) return;
    setPicking(null);
    return store.step(direction);
  };

  /**
   * The Nodes button and N: the other view. Picking ends, as it does on any change of what the cell is for (`docs/11` §Pick white). Entering
   * the node view selects the node and the tab that match the tab the simple view stands on: Look → Output › Look, Lens → Input › Lens,
   * Light → Main › Light, Colour → Main › Colour, Detail → Input › Detail, Curve → Main › Curve, RAW → Input › RAW (`docs/23` §7.5, §14
   * decision 21).
   */
  const toggleNodes = (): void => {
    setPicking(null);
    if (view === "simple") {
      const target = NODE_FOR_SIMPLE_TAB[simpleTabOf(tab)];
      setSelectedNode(
        target.kind === "input"
          ? INPUT_ID
          : target.kind === "output"
            ? OUTPUT_ID
            : MAIN_ID,
      );
      setNodeTabs((was) => ({ ...was, [target.kind]: target.tab }));
    }
    moveFocusWith(view === "simple" ? "in" : "out");
    setView((was) => (was === "nodes" ? "simple" : "nodes"));
  };
  /** "Open nodes" of the simple view's notice: the node view, with Main selected (on the simple tab's tab when Main has it). */
  const openNodes = (): void => {
    setPicking(null);
    moveFocusWith("in");
    setSelectedNode(MAIN_ID);
    const target = NODE_FOR_SIMPLE_TAB[simpleTabOf(tab)];
    if (target.kind === "corrector")
      setNodeTabs((was) => ({ ...was, corrector: target.tab }));
    setView("nodes");
  };

  const showTab = (next: TabId): void => {
    fullScreen.leave();
    store.setPanel("tools");
    setTab(next);
  };
  /** A tab of the selected node (a click, or ⌘1 to ⌘5): the node's kind remembers it. */
  const showNodeTab = useStableCallback((next: TabId): void => {
    store.setPanel("tools");
    setNodeTabs((was) => ({ ...was, [onKind]: next }));
  });
  // ⌘1 to ⌘7 are the simple view's tabs; in the node view ⌘1 to ⌘5 are the selected node's own (a corrector's four, the Output's two).
  useTabShortcuts(
    (next) => {
      fullScreen.leave();
      if (view === "nodes") showNodeTab(next);
      else showTab(next);
    },
    !cropping && overlay === null,
    view === "nodes" ? nodeTabList : undefined,
  );

  // The zoom and the Fit zoom are read when the key is pressed, not at each render: this screen does not follow them.
  const zoomBy = (delta: number): Promise<void> =>
    store.setZoom(
      zoomStep(store.getState().zoom, delta, store.fitPercentExact()),
    );
  const toggleZoom = (): Promise<void> => store.toggleZoom();

  const startCrop = (): void => {
    if (!rs || !photo || !isReady(photo)) return;
    setPicking(null);
    store.setPanel("tools");
    crop.start();
  };
  // Pick white, from the White balance card's toggle. It turns Pick colour off, and ends itself after one click.
  const setPickingWhite = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "white", node: onNodeNow.current }
          : was?.mode === "white"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // W: opens the Colour tab and starts Pick white; W again ends it. Leaving the Export panel for the tab is what ⌘4 does. In the node view
  // the Input is where the photo's white is set: W selects it first and opens its Colour tab (`docs/23` §8).
  const togglePickWhite = (): void => {
    if (!rs || !photo || !isReady(photo) || cropping) return;
    if (picking === "white") {
      setPicking(null);
      return;
    }
    store.setPanel("tools");
    if (view === "nodes") {
      // The Input that holds the photo's white is the photo's, not the container's: W leaves a Reference Grade first.
      setScope(null);
      setSelectedNode(INPUT_ID);
      setNodeTabs((was) => ({ ...was, input: "color" }));
      setPicking("white", INPUT_ID);
    } else {
      setTab("color");
      setPicking("white");
    }
  };
  // Pick colour, from the Colour warp card's toggle. It turns Pick white off, and stays on for several clicks until Esc or the toggle.
  const setPickingColor = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "color", node: onNodeNow.current }
          : was?.mode === "color"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // Pick colour of a Colour range, from its card's toggle (or when the row is added). Exclusive with the other two; stays on for several clicks.
  const setPickingRange = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "range", node: onNodeNow.current }
          : was?.mode === "range"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // Pick colour of a Colour Uniform node's target, from its Target card's toggle (or when the node is added). Exclusive with the others; ends with each pick that sets the target.
  const setPickingUniform = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "uniform", node: onNodeNow.current }
          : was?.mode === "uniform"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // Pick depth of a Depth row, from its card's toggle (or when the row is added). Exclusive with the picks above; stays on for several clicks.
  const setPickingDepth = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "depth", node: onNodeNow.current }
          : was?.mode === "depth"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // Pick centre of a Zoom blur, from its Centre line's toggle. Exclusive with the others; it ends with one click that lands on the photo, with Esc and with the toggle.
  const setPickingCentre = useCallback(
    (on: boolean): void => {
      setAsked((was) =>
        on
          ? { mode: "centre", node: onNodeNow.current }
          : was?.mode === "centre"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // Pick position and Pick target of a light, from the toggles of the Relight tab. Exclusive with the others and with each other; each ends with one click that
  // lands on the photo, with Esc and with the toggle.
  const setPickingLight = useCallback(
    (mode: "position" | "target" | null): void => {
      setAsked((was) =>
        mode !== null
          ? { mode, node: onNodeNow.current }
          : was?.mode === "position" || was?.mode === "target"
            ? null
            : was,
      );
    },
    [onNodeNow],
  );
  // A click with Pick colour on reads the chroma at the input of the selected node's warp and puts the pin in that node (`docs/23` §7.5).
  const pickedNode =
    view === "nodes" && typeof onNode === "number" ? onNode : MAIN_ID;
  const onPicked = useCallback(
    (point: { x: number; y: number }): void => {
      // Inside a Reference Grade the picks that name a node go through the scoped store, which names the container and the inner node to the core
      // (`state/scopedStore.ts`, AG-05b); Pick white is the photo's own and stays on the store.
      if (picking === "color") {
        void scoped.pickColor(point.x, point.y, pickedNode);
        return;
      }
      if (picking === "centre") {
        // One `zoom.center` patch; a click on the paper around the photo sets nothing and the pick stays on.
        if (typeof onNode === "number")
          void scoped
            .pickCentre(point.x, point.y, onNode)
            .then((set) => set && setPicking(null));
        return;
      }
      if (picking === "position" || picking === "target") {
        // One patch of the light's point; a click on the paper around the photo sets nothing and the pick stays on.
        if (typeof onNode === "number")
          void scoped
            .pickLight(point.x, point.y, onNode, picking)
            .then((set) => set && setPicking(null));
        return;
      }
      if (picking === "uniform") {
        // The first pick of the node is one patch with the target, the amounts and the Colour range row (`docs/32` §2.3). A pick that sets the target
        // turns Pick colour off, so the button shows unpressed (the owner, 2026-11-21); a click on the paper sets nothing and the pick stays on.
        if (typeof onNode === "number")
          void scoped
            .pickUniform(point.x, point.y, onNode)
            .then((set) => set && setPicking(null));
        return;
      }
      if (picking === "range") {
        // The chroma at the node, set as the centre of the selected Colour range row (`docs/23` §7.6).
        if (rowIndex !== null && typeof onNode === "number")
          void scoped.pickRange(point.x, point.y, onNode, rowIndex);
        return;
      }
      if (picking === "depth") {
        // The band around the depth under the click, set on the selected Depth row (`docs/23` §4.8).
        if (rowIndex !== null && typeof onNode === "number")
          void scoped.pickDepth(point.x, point.y, onNode, rowIndex);
        return;
      }
      setPicking(null);
      void store.pickWhite(point.x, point.y);
    },
    [store, scoped, picking, pickedNode, setPicking, rowIndex, onNode],
  );
  // The handles of the selected row of the selected node (`docs/23` §7.6 *On the photo*): in the node view, whatever tab the panel shows; none
  // while Crop or Export shows (the graph is read only), none while a pick is on (PhotoView), none for a row that is off or a kind with no handles.
  const maskHandles = useMemo(
    () =>
      nodesOn &&
      !cropping &&
      panel !== "export" &&
      hasMasks &&
      typeof onNode === "number" &&
      rowIndex !== null &&
      hasHandles(selectedMask)
        ? { node: onNode, index: rowIndex, row: selectedMask }
        : null,
    [nodesOn, cropping, panel, onKind, onNode, rowIndex, selectedMask],
  );
  // The Zoom centre on the photo (`docs/33` §2.2): the handle of the selected Zoom blur's centre, on the Blur tab, in the node view; with Pick centre on the click
  // that sets it too (also in full screen, where the pick stays on). Crop, Export and Before hide it, as they hide the handles.
  const zoomCentre = useMemo(
    () =>
      (nodesOn || picking === "centre") &&
      !cropping &&
      panel !== "export" &&
      nodeTab !== "mask" &&
      selectedItem?.kind === "blur" &&
      selectedItem.type === "zoom" &&
      typeof onNode === "number"
        ? {
            node: onNode,
            center: selectedItem.zoom.center,
            picking: picking === "centre",
            onPick: onPicked,
          }
        : null,
    [
      nodesOn,
      cropping,
      panel,
      nodeTab,
      selectedItem,
      onNode,
      picking,
      onPicked,
    ],
  );
  // The light's handles on the photo (`docs/36` §2.4): the source of the selected Point or Spot node, with its Reach ring, and a Spot's target and beam, while its
  // Relight tab is open (in full screen too, where a pick stays on). Crop, Export and Before hide them.
  const relightHandles = useMemo(
    () =>
      (nodesOn || picking === "position" || picking === "target") &&
      !cropping &&
      panel !== "export" &&
      nodeTab === "relight" &&
      selectedItem?.kind === "relight" &&
      (selectedItem.light.type === "point" || selectedItem.light.type === "spot") &&
      typeof onNode === "number"
        ? {
            node: onNode,
            type: selectedItem.light.type,
            position: selectedItem.light[selectedItem.light.type].position,
            target: selectedItem.light.spot.target,
            height: selectedItem.light[selectedItem.light.type].height,
            reach: selectedItem.light[selectedItem.light.type].reach,
            beam_deg: selectedItem.light.spot.beam_deg,
            picking: picking === "position" || picking === "target" ? picking : null,
            onPick: onPicked,
          }
        : null,
    [nodesOn, cropping, panel, nodeTab, selectedItem, onNode, picking, onPicked],
  );
  // The Brush tool (`docs/23` §7.6): on for the selected Brush row while the store says so (adding a Brush row, a click on it or on Paint or Erase starts it;
  // another row, another node or photo and Esc end it), in the node view with the row on. Crop, Export, Before and a pick hide it (PhotoView draws the pick
  // layer, the crop frame or the brush, never two).
  const brushAsked = useAppState((s) => s.brushTool);
  // A Face Refinement node's Face tab (`docs/27` S-11c): the same Brush tool paints the node's protection, and with the tool off the faces are drawn on the photo.
  const faceTab =
    nodesOn &&
    !cropping &&
    panel !== "export" &&
    selectedItem?.kind === "face_refinement" &&
    nodeTab === "face" &&
    typeof onNode === "number";
  const faceState = useAppState((s) => (photo ? s.faces[photo.id] : undefined));
  const brush = useMemo(
    () =>
      brushAsked && faceTab && typeof onNode === "number"
        ? { node: onNode, index: -1, protect: true }
        : brushAsked &&
            nodesOn &&
            !cropping &&
            panel !== "export" &&
            hasMasks &&
            typeof onNode === "number" &&
            rowIndex !== null &&
            selectedMask?.kind === "brush" &&
            selectedMask.enabled
          ? { node: onNode, index: rowIndex }
          : null,
    [
      brushAsked,
      faceTab,
      nodesOn,
      cropping,
      panel,
      onKind,
      onNode,
      rowIndex,
      selectedMask,
    ],
  );
  const faces = useMemo(
    () =>
      faceTab &&
      !brushAsked &&
      selectedItem?.kind === "face_refinement" &&
      faceState?.phase === "ready" &&
      faceState.faces.length > 0
        ? {
            faces: faceState.faces,
            all: selectedItem.same_for_all && faceState.faces.length > 1,
          }
        : null,
    [faceTab, brushAsked, selectedItem, faceState],
  );
  // The Object row on the photo (`docs/23` §7.6): its points and box are drawn for the selected Object row with the eye on, in the node view, and the tool
  // (on after adding an Object row, a click on one or on a tool; Esc ends it) takes the clicks. Crop, Export, Before and a pick hide it, as they hide the handles.
  const objectAsked = useAppState((s) => s.objectTool);
  const object = useMemo(
    () =>
      nodesOn &&
      !cropping &&
      panel !== "export" &&
      hasMasks &&
      typeof onNode === "number" &&
      rowIndex !== null &&
      selectedMask?.kind === "object" &&
      selectedMask.enabled
        ? { node: onNode, index: rowIndex, row: selectedMask }
        : null,
    [nodesOn, cropping, panel, onKind, onNode, rowIndex, selectedMask],
  );
  // The Object Removal node on the photo (`docs/37` §2.2, §2.5, OR-17): the outlines of its holes, the selected removal's handles and its Heal's source, and the
  // Tools card's tool taking the press while it is on (Esc turns it off). In the node view on the Removal tab; Crop, Export, Before and a pick hide it.
  const removalTool = useAppState((s) => s.removalTool);
  const removalToolOn = useAppState((s) => s.removalToolOn);
  const removalChosen = useAppState((s) => (typeof onNode === "number" ? s.removalSelected[onNode] : undefined));
  const removal = useMemo(() => {
    if (!nodesOn || cropping || panel === "export" || selectedItem?.kind !== "removal" || typeof onNode !== "number") return null;
    const chosen = selectedItem.removals.find((r) => r.id === removalChosen) ?? selectedItem.removals[selectedItem.removals.length - 1] ?? null;
    return { node: onNode, removals: selectedItem.removals, selected: chosen?.id ?? null, tool: removalTool, on: removalToolOn && !selectedItem.bypass };
  }, [nodesOn, cropping, panel, selectedItem, onNode, removalChosen, removalTool, removalToolOn]);
  // Show spots (`docs/37` §2.6): the core draws it for the Removal node whose tab is up; it ends when that goes.
  const spotsNode = removal?.node ?? null;
  useEffect(() => {
    store.setSpotsNode(spotsNode);
  }, [store, spotsNode, photo?.id]);
  useEffect(() => () => store.setSpotsNode(null), [store]);
  const removalChip = removal && removal.selected !== null ? selectedItem?.kind === "removal" ? selectedItem.removals.find((r) => r.id === removal.selected)?.select.kind : undefined : undefined;
  // The look chip says "MASK · LINEAR" while the selected node has a selected mask row (`docs/23` §7.1).
  const showingDepth = useAppState((s) => s.showDepth !== null);
  const relightView = useAppState((s) => s.relightView);
  const maskChip =
    removalChip && !before
      ? `Removal · ${removalChip === "spot" ? "Spot" : removalChip === "brush" ? "Brush" : "Object"}`
      : nodesOn && !cropping && panel !== "export" && relightView !== null
      ? relightView === "light"
        ? "LIGHT"
        : "SURFACE MAP"
      : nodesOn &&
          !cropping &&
          panel !== "export" &&
          showingDepth &&
          selectedMask?.kind === "depth"
        ? "DEPTH"
        : nodesOn && !cropping && panel !== "export" && selectedMask
          ? `MASK · ${(MASK_KIND_NAME[selectedMask.kind] ?? selectedMask.kind).toUpperCase()}`
          : undefined;
  const onRect = useCallback(
    (rect: {
      x: number;
      y: number;
      width: number;
      height: number;
      scale: number;
    }): void => {
      setCell((was) =>
        was &&
        was.width === rect.width &&
        was.height === rect.height &&
        was.scale === rect.scale
          ? was
          : { width: rect.width, height: rect.height, scale: rect.scale },
      );
      // The aurora behind the glass panes must leave the photo's rectangle clear: with the native viewport the photo is a layer behind
      // the transparent page, and anything the page paints there would cover it (`.ym-aurora` masks this rectangle out).
      const root = document.documentElement.style;
      root.setProperty("--cell-x", `${rect.x}px`);
      root.setProperty("--cell-y", `${rect.y}px`);
      root.setProperty("--cell-w", `${rect.width}px`);
      root.setProperty("--cell-h", `${rect.height}px`);
    },
    [],
  );
  useEffect(
    () => () => {
      for (const name of ["--cell-x", "--cell-y", "--cell-w", "--cell-h"])
        document.documentElement.style.removeProperty(name);
    },
    [],
  );

  // What a shortcut did is said in the live region (`docs/28` A-08). The sentence is made after the action has settled, from the store as it
  // then is; a key held down says its last sentence once, at the end.
  const tell = (
    action: Announced,
    held: boolean,
    pending: Promise<unknown> | void,
    on: boolean | (() => boolean) = true,
  ): void => {
    void Promise.resolve(pending).then(() => {
      const state = store.getState();
      announcer.say(
        announcementFor(
          action,
          announceFacts(
            state,
            store.fitPercentExact(),
            typeof on === "function" ? on() : on,
          ),
        ),
        held,
      );
    });
  };
  // The I key of the zoomed photo says the pixel at the middle of the view in the same region (`docs/28` A-10).
  const onReadPixel = useCallback(
    (pixel: string | null) =>
      announcer.say(
        announcementFor("read-pixel", {
          ...announceFacts(store.getState(), store.fitPercentExact()),
          pixel,
        }),
      ),
    [store, announcer],
  );
  // "Place points" (`docs/28` A-11): the Object row's points from the keyboard, on the crosshair layer of Pick white. Return in the Masks card starts it
  // (`store.objectPlacing`); it is on while the selected Object row is on the photo, with no pick and no Before view, and Esc ends it.
  const placingAsked = useAppState((s) => s.objectPlacing);
  const placingOn =
    placingAsked && object !== null && picking === null && !before;
  const objectNow = useLatest(object);
  const photoNow = useLatest(photo);
  /** The points the Object row has now, and the sentence that says so. */
  const sayPoints = useCallback(
    (
      action: "point-added" | "point-removed" | "points-placed",
      positive = true,
    ): void => {
      const target = objectNow.current;
      const id = photoNow.current?.id;
      const item =
        id === undefined || !target
          ? undefined
          : nodeOf(
              scoped.getState().settings[id]?.settings ?? ({} as never),
              target.node,
            );
      const row = masksOf(item)?.items[target?.index ?? -1];
      const points = row?.kind === "object" ? row.points.length : 0;
      announcer.say(
        announcementFor(action, {
          ...announceFacts(store.getState(), store.fitPercentExact()),
          points,
          positive,
        }),
      );
    },
    [store, scoped, announcer, objectNow, photoNow],
  );
  const placing = useMemo(
    () =>
      placingOn
        ? {
            // The click's road: a place in the cell, mapped by the core, the point's sign from the tool (Add point, or Remove point for ⇧Return).
            onPlace: (
              point: { x: number; y: number },
              negative: boolean,
            ): void => {
              const target = objectNow.current;
              const id = photoNow.current?.id ?? null;
              if (!target || id === null) return;
              void scoped
                .clickObject(
                  target.node,
                  target.index,
                  negative ? "remove" : "add",
                  false,
                  [point.x, point.y],
                  id,
                )
                .then((found) => {
                  if (found) sayPoints("point-added", !negative);
                });
            },
            onBack: (): void => {
              const target = objectNow.current;
              const id = photoNow.current?.id ?? null;
              if (!target || id === null) return;
              void scoped
                .removeLastObjectPoint(target.node, target.index, id)
                .then((left) => {
                  if (left !== null) sayPoints("point-removed");
                });
            },
          }
        : null,
    [placingOn, scoped, objectNow, photoNow, sayPoints],
  );
  // The mode ends with the row on the photo (Crop, Export, the node view's Mask tab left for another photo...); Before only hides it.
  useEffect(() => {
    if (placingAsked && object === null) store.setObjectPlacing(false);
  }, [store, placingAsked, object]);
  useEffect(() => {
    store.announce = (action, on) => tell(action, false, undefined, on);
    return () => {
      store.announce = null;
    };
  });
  // Full screen, from F, Esc or the system's menu, says how to leave it, once on entering; leaving empties the region.
  const wasFull = useRef(false);
  useEffect(() => {
    if (fullScreen.on) announcer.say("Full screen. Press F or Esc to leave.");
    else if (wasFull.current) announcer.clear();
    wasFull.current = fullScreen.on;
  }, [fullScreen.on, announcer]);
  const onShortcut = (shortcut: Shortcut, held = false, key = ""): boolean => {
    switch (shortcut.action) {
      case "open-files":
        void store.openDialog("files");
        return true;
      case "open-folder":
        void store.openDialog("folder");
        return true;
      case "export":
        fullScreen.leave();
        store.openExport();
        return true;
      case "close-session":
        void store.requestCloseSession();
        return true;
      case "undo": {
        // The draft of an open crop is not in the history, and a change behind the panel would surprise (`docs/11` §Crop).
        if (crop.session) return true;
        const can = store.getState().canUndo;
        tell("undo", held, store.undo(), can);
        return true;
      }
      case "redo": {
        if (crop.session) return true;
        const can = store.getState().canRedo;
        tell("redo", held, store.redo(), can);
        return true;
      }
      case "previous-photo":
        if (!crop.session) tell("previous-photo", held, stepPhoto(-1));
        return true;
      case "next-photo":
        if (!crop.session) tell("next-photo", held, stepPhoto(1));
        return true;
      case "toggle-pick":
        tell("toggle-pick", held, store.togglePick());
        return true;
      case "remove-photo":
        // The Export panel works on the photos as they are; Back to photos, then remove. The node view has no filmstrip: its Delete is
        // the graph's (`delete-node`), never a photo's.
        if (panel === "export" || view === "nodes") return false;
        void store.removeCurrentPhoto();
        return true;
      // The graph's keys (`docs/23` §7.7): Delete (the selected link, else the selected node), B, and ⌥← and ⌥→. Not while the graph is
      // read only (Crop, Export).
      case "delete-node":
      case "bypass-node":
      case "move-node-earlier":
      case "move-node-later":
        if (view !== "nodes" || cropping || panel === "export") return false;
        // Inside a Reference Grade, Backspace with nothing to delete (a link is not selected, and the In or the Out is) leaves it (`docs/35` §4.4).
        if (
          shortcut.action === "delete-node" &&
          key === "Backspace" &&
          scope !== null &&
          graph.selectedLink === null &&
          (onNode === INPUT_ID || onNode === OUTPUT_ID)
        ) {
          leave();
          return true;
        }
        if (shortcut.action === "delete-node") graph.deleteSelection();
        else if (shortcut.action === "bypass-node") {
          // Said only where the graph can bypass the node (not the Input, the Output or a glyph's splitter and combiner).
          const kind = selectedItem?.kind;
          if (
            selectedItem &&
            kind !== "input" &&
            kind !== "output" &&
            kind !== "splitter" &&
            kind !== "combiner"
          )
            tell("bypass-node", held, undefined, !selectedItem.bypass);
          graph.toggleBypass();
        } else if (shortcut.action === "move-node-earlier") graph.moveEarlier();
        else graph.moveLater();
        return true;
      // Show or hide the mask of the selected corrector (`docs/23` §7.7): not on the Input or the Output, and not while the graph is read only.
      case "mask-view":
        if (
          view !== "nodes" ||
          cropping ||
          panel === "export" ||
          maskNode === null
        )
          return false;
        store.toggleMaskView();
        tell("mask-view", held, undefined, () => store.getState().maskView.on);
        return true;
      case "pick-all":
        tell("pick-all", held, store.pickAll());
        return true;
      case "pick-look": {
        const look = ordered[(shortcut.look ?? 0) - 1];
        if (look) {
          const chosen = store.chooseLook(look.id);
          // Said only if the photo has the look afterwards (a look that is missing, or a photo that is not developed, takes none).
          void chosen.then(() => {
            if (store.currentSettings()?.values.output.look === look.id)
              tell("pick-look", held, undefined);
          });
        }
        return true;
      }
      case "before":
        tell("before", held, store.toggleBefore());
        return true;
      case "toggle-zoom":
        tell("toggle-zoom", held, toggleZoom());
        return true;
      case "zoom-in":
        tell("zoom-in", held, zoomBy(1));
        return true;
      case "zoom-out":
        tell("zoom-out", held, zoomBy(-1));
        return true;
      // Crop and Pick white need the panel (the Colour tab with the result) and the header: full screen ends first.
      case "crop":
        fullScreen.leave();
        if (!cropping) {
          startCrop();
          tell("crop", held, undefined);
        }
        return true;
      case "auto-crop":
        if (!crop.session) return false;
        if (!crop.session.autoLocked)
          tell("auto-crop", held, undefined, !crop.session.draft.auto);
        crop.session.toggleAuto();
        return true;
      case "draw-lines":
        if (!crop.session) return false;
        crop.session.perspective.setDrawing(!crop.session.perspective.drawing);
        return true;
      case "pick-white":
        fullScreen.leave();
        togglePickWhite();
        return true;
      // The node view needs the header and the panel, as Crop does: full screen ends first. Not from the Export panel (the graph is
      // read only there) or while cropping.
      case "nodes":
        if (cropping || panel === "export") return false;
        fullScreen.leave();
        tell("nodes", held, undefined, view === "simple");
        toggleNodes();
        return true;
      case "full-screen":
        // Not from the Export panel or Crop, which are the panel.
        if (cropping || panel === "export") return false;
        fullScreen.toggle();
        return true;
      case "copy-settings":
        void store.copySettings();
        return true;
      case "paste-settings":
        void store.pasteSettings("this");
        return true;
      case "paste-settings-picked":
        void store.pasteSettings("picked");
        return true;
      case "escape":
        // A fit that runs is cancelled first (`docs/34` §9.2: "Cancel (Esc)"), then the strip's chooser ends.
        if (store.stopChoosingReference()) return true;
        if (picking) setPicking(null);
        else if (placing) {
          // The layer is going: the focus goes back to the Object row it was started from.
          store.setObjectPlacing(false);
          sayPoints("points-placed");
          requestAnimationFrame(() =>
            document
              .querySelector<HTMLElement>(
                "[data-mask-rows] li[data-selected] .ym-mask-row__select",
              )
              ?.focus(),
          );
        } else if (store.getState().removalSpots.on) store.setRemovalSpots({ on: false });
        else if (removal?.on && !before) store.setRemovalToolOn(false);
        else if (brush && !before) store.setBrushTool(false);
        else if (object && objectAsked && !before) store.setObjectTool(false);
        else if (
          store.getState().maskEye !== null ||
          store.getState().showDepth !== null ||
          store.getState().skinAreas !== null ||
          store.getState().relightView !== null
        )
          store.setMaskEye(null);
        // The first Esc puts the Draw lines tool away, the next cancels the crop (`docs/40` §1).
        else if (crop.session?.perspective.drawing) crop.session.perspective.setDrawing(false);
        else if (crop.session) crop.session.cancel();
        else if (panel === "export") store.closeExport();
        else if (view === "nodes" && graph.escape()) return true;
        // Esc leaves a Reference Grade when nothing else holds it: no menu, drag or text box reaches here (`docs/35` §4.4).
        else if (view === "nodes" && scope !== null) leave();
        else if (fullScreen.on) fullScreen.leave();
        else return false;
        return true;
      case "confirm":
        // Said only if the core takes the crop: a refused Done leaves the panel open.
        void crop.session?.done().then((taken) => {
          if (taken) tell("confirm", held, undefined);
        });
        return true;
      default:
        return false;
    }
  };
  // The menu items of single keys (View › Nodes, the Photo menu, Looks › Apply Look 1 to 9; `docs/11` §Menus) do what the key does, with
  // the same guards, and work with "Single-key shortcuts" off: the switch is in the matcher, not here. They are not menu shortcuts: the keys type.
  const shortcutRef = useRef(onShortcut);
  shortcutRef.current = onShortcut;
  useEffect(() => {
    store.shortcutCommand = (shortcut) => shortcutRef.current(shortcut);
    return () => {
      store.shortcutCommand = null;
    };
  }, [store]);

  useShortcuts(
    (shortcut, event) => onShortcut(shortcut, event.repeat, event.key),
    {
      // The number keys pick looks on the Look tab, which in the node view is the Output's.
      tab: panel === "tools" ? (view === "nodes" ? nodeTab : tab) : undefined,
      mode: cropping
        ? "crop"
        : picking === "white"
          ? "pick-white"
          : picking === "color" ||
              picking === "range" ||
              picking === "depth" ||
              picking === "uniform" ||
              placing
            ? "pick-color"
            : null,
      nodeView: view === "nodes",
    },
    overlay === null,
  );

  // What the simple view cannot show of this photo (`docs/23` §6); the node view's panel is the node's, so it has no notice.
  const hidden =
    view === "simple" && photo && rs && isReady(photo)
      ? hiddenFromSimpleView(rs.settings)
      : null;

  const copyPaste = (
    <CopyPasteButtons
      store={store}
      canCopy={rs !== null && photo !== null && isReady(photo)}
    />
  );
  let panelNode;
  if (crop.session) {
    panelNode = <CropPanel session={crop.session} />;
  } else if (panel === "export") {
    panelNode = <ExportPanel store={store} />;
  } else if (view === "nodes") {
    // The node view's panel edits the selected node: its head, its kind's tabs and its cards (`docs/23` §7.5).
    panelNode = (
      <NodePanel
        store={scoped}
        photo={photo}
        rs={viewRs}
        scope={
          inside && container
            ? {
                number:
                  cardStates(
                    rs?.settings ??
                      ({ nodes: { items: [], links: [] } } as never),
                  ).get(scope as number)?.number ?? 0,
              }
            : null
        }
        readOnly={readOnly}
        onShowNodes={enter}
        onCancelGrade={() =>
          typeof onNode === "number" && void store.cancelGrade(scope ?? onNode)
        }
        onUngroup={ungroup}
        node={onNode}
        tab={nodeTab}
        onTab={showNodeTab}
        graph={graph}
        pickingWhite={picking === "white"}
        onPickWhite={setPickingWhite}
        pickingColor={picking === "color"}
        onPickColor={setPickingColor}
        pickingRange={picking === "range"}
        onPickRange={setPickingRange}
        pickingDepth={picking === "depth"}
        onPickDepth={setPickingDepth}
        pickingUniform={picking === "uniform"}
        onPickUniform={setPickingUniform}
        pickingCentre={picking === "centre"}
        onPickCentre={setPickingCentre}
        pickingLight={picking === "position" || picking === "target" ? picking : null}
        onPickLight={setPickingLight}
        foot={copyPaste}
        hidden={fullScreen.on}
      />
    );
  } else {
    panelNode = (
      <aside
        aria-label="Tools"
        className="ym-tools"
        hidden={fullScreen.on || undefined}
      >
        <TabBar value={tab} onChange={setTab} />
        {hidden ? <NodesNotice hidden={hidden} onOpen={openNodes} /> : null}
        <div className="ym-tools__scroll" {...tabPanelProps(tab)}>
          {photo && rs && isReady(photo) ? (
            // A tab that was opened once stays mounted and hidden (`TabPane`): switching back mounts nothing. A tab that was never opened is not built.
            TAB_IDS.filter((id) => id === tab || visited.current.has(id)).map(
              (id) => (
                <TabPane key={id} id={id} active={id === tab}>
                  <TitleBlock tab={id} />
                  {id === "look" ? (
                    <LookTab
                      store={store}
                      photo={photo}
                      rs={rs}
                      onOpenTab={setTab}
                    />
                  ) : id === "lens" ? (
                    <LensTab store={store} photo={photo} rs={rs} />
                  ) : id === "light" ? (
                    <LightTab store={store} photo={photo} rs={rs} />
                  ) : id === "color" ? (
                    <ColorTab
                      store={store}
                      photo={photo}
                      rs={rs}
                      pickingWhite={picking === "white"}
                      onPickWhite={setPickingWhite}
                      pickingColor={picking === "color"}
                      onPickColor={setPickingColor}
                    />
                  ) : id === "detail" ? (
                    <DetailTab store={store} photo={photo} rs={rs} />
                  ) : id === "curve" ? (
                    <CurveTab store={store} photo={photo} rs={rs} />
                  ) : (
                    <RawTab store={store} photo={photo} rs={rs} />
                  )}
                </TabPane>
              ),
            )
          ) : (
            <>
              <TitleBlock tab={tab} />
              {photo && !isReady(photo) ? (
                <p className="ym-tools__notice">
                  {photo.status.kind === "skipped"
                    ? "There is nothing to adjust: this file can't be opened."
                    : "This photo can be adjusted when it is developed."}
                </p>
              ) : null}
            </>
          )}
        </div>
        <div
          className="ym-tools__foot"
          role="group"
          aria-label="Copy and paste settings"
        >
          {copyPaste}
        </div>
      </aside>
    );
  }

  const exporting = panel === "export";
  // What the graph says of the container it is inside: its name, its number (for the chips) and what it holds (for the region's name).
  const scopeNumber =
    inside && rs
      ? (cardStates(rs.settings).get(scope as number)?.number ?? 0)
      : 0;
  const scopeInfo = useMemo(
    () =>
      inside && container && scope !== null
        ? {
            id: scope,
            name: container.name,
            number: scopeNumber,
            count: `${heldBy(container)} ${heldBy(container) === 1 ? "node" : "nodes"}`,
          }
        : null,
    [inside, container, scope, scopeNumber],
  );
  const onPreviousPhoto = useStableCallback(() => stepPhoto(-1));
  const onNextPhoto = useStableCallback(() => stepPhoto(1));
  const onToggleMask = useStableCallback(() => store.toggleMaskView());
  const onCropButton = useStableCallback(() =>
    cropping ? crop.session?.cancel() : startCrop(),
  );
  const onNodesButton = useStableCallback(toggleNodes);

  return (
    <div
      className="ym-screen"
      data-screen="photos"
      data-panel={panel}
      data-count={COUNT_IN_HEADER ? "header" : undefined}
      data-dragging={dragging || undefined}
      data-fullscreen={fullScreen.on || undefined}
      data-nodes={nodesOn || undefined}
      style={
        nodesOn
          ? ({
              "--editor-h": `${nodeLayout.editor}px`,
              "--viewer-h": `${nodeLayout.viewer}px`,
            } as CSSProperties)
          : undefined
      }
    >
      <Aurora className="ym-aurora" animate={false} />
      <Header
        titleAs="h1"
        title={session ? folderTitle(session) : "Yellowmoon"}
        subline={session ? folderSubline(session) : ""}
        export={<ExportCellContainer store={store} />}
        hidden={fullScreen.on}
      >
        {exporting ? (
          <>
            <Button variant="header" onClick={() => store.closeExport()}>
              ← Back to photos
            </Button>
            {COUNT_IN_HEADER ? (
              <span className="ym-status-group">
                <StatusText forExport />
                <HeaderCount
                  photos={strip}
                  currentId={photo?.id ?? null}
                  mode="export"
                />
              </span>
            ) : (
              <StatusText forExport />
            )}
          </>
        ) : (
          <>
            <HeaderActions
              store={store}
              photo={photo}
              orientation={rs?.values.input.orientation}
              crop={rs?.values.input.crop}
              cell={cell}
              before={before}
              cropping={cropping}
              canCrop={rs !== null}
              nodesOn={view === "nodes"}
              onCrop={onCropButton}
              onNodes={onNodesButton}
            />
            {picking === "color" ||
            picking === "range" ||
            picking === "uniform" ? (
              // Pick white's hint is a pill on the photo (`PickWhiteHint`); Pick colour's stays in the header (the Colour range's too).
              <span className="ym-status" data-hint="true" role="status">
                Click a colour in the photo.
              </span>
            ) : COUNT_IN_HEADER ? (
              <span className="ym-status-group">
                <StatusText />
                <HeaderCount
                  photos={strip}
                  currentId={photo?.id ?? null}
                  mode="browse"
                />
              </span>
            ) : (
              <StatusText />
            )}
          </>
        )}
      </Header>

      <div className="ym-viewer">
        <PhotoView
          store={scoped}
          photo={photo}
          rs={rs}
          lookName={lookName}
          before={before}
          compactCaption={exporting}
          picking={picking}
          onPicked={onPicked}
          crop={crop.session}
          onRect={onRect}
          maskHandles={maskHandles}
          zoomCentre={zoomCentre}
          relightHandles={relightHandles}
          brush={brush}
          faces={faces}
          object={object}
          objectTool={objectAsked}
          removal={removal}
          placing={placing}
          maskChip={maskChip}
          onReadPixel={onReadPixel}
        />
      </div>

      {showGraph ? (
        <GraphHost
          active={nodesOn}
          editor={nodeLayout.editor}
          area={nodeLayout.area}
          min={nodeLayout.min}
          max={nodeLayout.max}
          expanded={nodeLayout.expanded}
          onResize={nodeLayout.setEditor}
          onNudge={nodeLayout.nudge}
          onResetDivider={nodeLayout.reset}
          onToggleExpanded={nodeLayout.toggleExpanded}
          position={
            session && session.current_index !== null
              ? session.current_index + 1
              : null
          }
          count={photos.length}
          onPrevious={onPreviousPhoto}
          onNext={onNextPhoto}
          settings={graphView}
          photoKey={photo?.id ?? null}
          selected={onNode}
          graph={graph}
          thumbnailOf={thumbnailOf}
          dimmed={cropping || exporting}
          chooser={chooser}
          maskOn={maskOn}
          onToggleMask={onToggleMask}
          scope={scopeInfo}
          onLeave={leave}
          runOf={runOf}
          agentAvailable={agentAvailable}
          surfaceModelMissing={surfaceModelMissing}
          readOnly={readOnly}
          onOpen={enter}
        />
      ) : null}

      <PhotoStrip
        mode={exporting ? "export" : "browse"}
        photos={strip}
        currentId={photo?.id ?? null}
        tab={exporting ? undefined : tab}
        onSelect={select}
        onTogglePick={togglePickOf}
        onRemove={exporting ? undefined : removePhoto}
        onRemovePicked={exporting ? undefined : removePicked}
        onInView={onStripInView}
        hidden={fullScreen.on || nodesOn}
      />

      {panelNode}
      {/* Said once on entering; the hidden header and panel are gone for a screen reader too. */}
      <div className="sr-only" aria-live="polite">
        {announced}
      </div>
    </div>
  );
}
