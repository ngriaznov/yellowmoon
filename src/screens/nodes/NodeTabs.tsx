/**
 * What each tab of each kind of node holds in the node view (`docs/23` §7.5). Where a tab matches one of the simple view's, its cards are
 * the simple view's (the same components), written to the node the panel is on; the node view has no Automatic card, no Tone card and no
 * Re-run (decision 21). The Input's controls write the Input and the Output's the Output; a corrector's write that corrector, Main included
 * (Main keeps its Auto semantics, every other corrector has plain numbers with the detent and Reset at 0).
 */
import { InfoIcon } from "lucide-react";
import { Item, ItemContent } from "@/components/glass/item";
import { AutoToggle, Card, formats, ResetLink, Slider } from "../../components";
import type { NodeId } from "../../api/types";
import type { TabId } from "../../components";
import { cardStates } from "../../state/graphOps";
import { filmsOf, inputPatch, MAIN_ID, nodeOf, patchOf, resolvedCorrector } from "../../state/settingsGraph";
import { ColourBalanceCard, WhiteBalanceCard } from "../tools/ColorTab";
import type { ColorTabProps } from "../tools/ColorTab";
import { ColorWarpCard } from "../tools/ColorWarpCard";
import { ContrastSlider, ExposureSlider } from "../tools/controls";
import { CurveCard } from "../tools/CurveTab";
import { NoiseCard, SharpeningCard } from "../tools/DetailTab";
import { LensTab } from "../tools/LensTab";
import { HdrCard, LightHistogram } from "../tools/LightTab";
import { LookCard } from "../tools/LookTab";
import { RawTab } from "../tools/RawTab";
import { AUTO } from "../tools/shared";
import type { TabProps } from "../tools/shared";
import { OUTPUT_FILM_NOTE } from "./filmData";
import { FaceTab } from "./FaceTab";
import { FilmCard, GrainTab, HalationTab, PrintTab } from "./FilmTabs";
import { MaskTab } from "./MaskTab";
import { BlurTab } from "./BlurTab";
import { RelightTab } from "./RelightTab";
import { RemovalTab } from "./RemovalTab";
import { UniformTab } from "./UniformTab";
import { ChannelsTab, LayerBlendTab, ParallelInputsTab } from "./MixerTabs";
import type { NodeGraphActions } from "./useNodeGraph";

// ---- The Input ------------------------------------------------------------------------------------------------------------------------

/** Input › Light: the histogram (the Input's output) and the Exposure card with the row Exposure only, the AUTO tag and Reset. */
export function InputLightTab({ store, photo, rs }: TabProps) {
  return (
    <>
      <LightHistogram store={store} photo={photo} at="input" />
      <Card
        title="Exposure"
        tag={<AutoToggle isAuto={rs.auto.input.exposure} onAuto={() => void store.update(inputPatch({ exposure: AUTO }))} />}
        action={<ResetLink size="card" onClick={() => void store.update(inputPatch({ exposure: AUTO }), true, rs.photo_id)} />}
      >
        <ExposureSlider store={store} rs={rs} />
      </Card>
    </>
  );
}

/** Input › Colour: the White balance card (light presets, Pick white, Kelvin, Tint), which is all of the tab that belongs to the Input. */
export function InputColourTab({ store, rs, pickingWhite, onPickWhite }: Pick<ColorTabProps, "store" | "rs" | "pickingWhite" | "onPickWhite">) {
  return <WhiteBalanceCard store={store} rs={rs} pickingWhite={pickingWhite} onPickWhite={onPickWhite} />;
}

/** Input › Detail: the capture sharpening (Amount, Radius; the Output row is the Output's) and Noise reduction. */
export function InputDetailTab({ store, rs }: TabProps) {
  return (
    <>
      <SharpeningCard store={store} rs={rs} rows="capture" />
      <NoiseCard store={store} rs={rs} />
    </>
  );
}

// ---- A corrector ----------------------------------------------------------------------------------------------------------------------

/** What the corrector's tabs need: a tab's props and the node. */
export interface CorrectorTabProps extends TabProps {
  /** The corrector the panel is on (Main is 1). */
  node: number;
}

/**
 * Corrector › Light: the histogram at the node's curve input, the Exposure card (Exposure trim, Contrast, Brightness; no AUTO tag, because
 * Auto belongs to the Input) and High dynamic range. On Main Contrast, Highlights, Shadows and Black keep their Auto semantics.
 */
export function CorrectorLightTab({ store, photo, rs, node }: CorrectorTabProps) {
  const main = node === MAIN_ID;
  const values = resolvedCorrector(rs.values, node);
  if (!values) return null;
  // The Exposure trim of a Relight node starts at +1.0 EV, and Reset puts it back there (`docs/36` §2.7, §2.8).
  const start = nodeOf(rs.settings, node)?.kind === "relight" ? 1 : 0;
  return (
    <>
      <LightHistogram store={store} photo={photo} at={main ? undefined : node} />
      <Card
        title="Exposure"
        action={
          <ResetLink
            size="card"
            onClick={() =>
              void store.update(
                patchOf(node, { trim: { exposure_ev: start }, grade: { contrast: main ? AUTO : { kind: "manual", value: 0 }, brightness: 0 } }),
                true,
                rs.photo_id,
              )
            }
          />
        }
      >
        <Slider
          label="Exposure trim"
          value={values.trim.exposure_ev}
          min={-4}
          max={4}
          step={0.01}
          defaultValue={start}
          format={formats.ev}
          onChange={(exposure_ev, final) => void store.update(patchOf(node, { trim: { exposure_ev } }), final, rs.photo_id)}
        />
        <ContrastSlider store={store} rs={rs} node={node} />
        <Slider
          label="Brightness"
          value={values.grade.brightness}
          min={-100}
          max={100}
          defaultValue={0}
          format={formats.signed}
          onChange={(brightness, final) => void store.update(patchOf(node, { grade: { brightness } }), final, rs.photo_id)}
        />
      </Card>
      <HdrCard store={store} rs={rs} node={node} />
    </>
  );
}

/** The corrector's Colour tab's own props: Pick colour acts on this node. */
export interface CorrectorColourProps extends CorrectorTabProps {
  pickingColor?: boolean;
  onPickColor?: (on: boolean) => void;
}

/**
 * Corrector › Colour: Temperature and tint (the trim, −100 to 100 each, no Pick white in this version), Colour balance, and Colour warp,
 * whose scatter and Pick colour are at the input of this node's warp.
 */
export function CorrectorColourTab({ store, photo, rs, node, pickingColor, onPickColor }: CorrectorColourProps) {
  const values = resolvedCorrector(rs.values, node);
  if (!values) return null;
  const send = (partial: { temperature: number } | { tint: number }, final: boolean): void =>
    void store.update(patchOf(node, { trim: partial }), final, rs.photo_id);
  return (
    <>
      <Card title="Temperature and tint" action={<ResetLink size="card" onClick={() => void store.update(patchOf(node, { trim: { temperature: 0, tint: 0 } }), true, rs.photo_id)} />}>
        <Slider
          label="Temperature"
          value={values.trim.temperature}
          min={-100}
          max={100}
          defaultValue={0}
          format={formats.signed}
          onChange={(temperature, final) => send({ temperature }, final)}
        />
        <Slider label="Tint" value={values.trim.tint} min={-100} max={100} defaultValue={0} format={formats.signed} onChange={(tint, final) => send({ tint }, final)} />
      </Card>
      <ColourBalanceCard store={store} rs={rs} node={node} />
      <ColorWarpCard store={store} photo={photo} rs={rs} node={node} pickingColor={pickingColor} onPickColor={onPickColor} />
    </>
  );
}

/** Corrector › Curve: the node's Curve card, with the histogram at the input of its curve behind the plot. */
export function CorrectorCurveTab({ store, photo, rs, node }: CorrectorTabProps) {
  return <CurveCard store={store} photo={photo} rs={rs} node={node} />;
}

// ---- The Output -----------------------------------------------------------------------------------------------------------------------

/** Output › Look: the Look card, today's (Intensity, Apply to, search, the libraries), one look per photo. */
export function OutputLookTab({ store, photo, rs }: TabProps) {
  // The Output's look acts after a live Film node (`docs/24` section 4.6): the note says how to see the print as it is scanned.
  const states = cardStates(rs.settings);
  const filmLive = filmsOf(rs.settings).some((film) => !film.bypass && states.get(film.id as number)?.live !== false);
  return (
    <>
      {filmLive ? (
        <Item variant="muted" size="sm" className="ym-film-note" role="note">
          <InfoIcon aria-hidden="true" />
          <ItemContent>{OUTPUT_FILM_NOTE}</ItemContent>
        </Item>
      ) : null}
      <LookCard store={store} photo={photo} rs={rs} />
    </>
  );
}

/** Output › Detail: the Sharpening card with the Output row only. */
export function OutputDetailTab({ store, rs }: TabProps) {
  return <SharpeningCard store={store} rs={rs} rows="output" />;
}

// ---- The tab a node shows -------------------------------------------------------------------------------------------------------------

/** What `NodeTab` needs: the node and the tab it shows, the photo, and the state of the two picks (`Photos` keeps it). */
export interface NodeTabProps extends TabProps {
  node: NodeId;
  tab: TabId;
  pickingWhite: boolean;
  onPickWhite: (on: boolean) => void;
  pickingColor: boolean;
  onPickColor: (on: boolean) => void;
  /** Pick colour of a Colour range (Mask tab): on, and turns it on or off. */
  pickingRange: boolean;
  onPickRange: (on: boolean) => void;
  pickingDepth?: boolean;
  /** Pick colour of a Colour Uniform node's target is on, and turns it on or off. */
  pickingUniform?: boolean;
  onPickUniform?: (on: boolean) => void;
  /** Pick centre of a Zoom blur is on, and turns it on or off. */
  pickingCentre?: boolean;
  onPickCentre?: (on: boolean) => void;
  /** Which of Pick position and Pick target of a Point or Spot light is on, and turns one on or off (null). */
  pickingLight?: "position" | "target" | null;
  onPickLight?: (mode: "position" | "target" | null) => void;
  onPickDepth?: (on: boolean) => void;
  /** What a row of a mixer's Inputs card does (`docs/25` §5.5). */
  graph?: NodeGraphActions;
}

/** The cards of one tab of one node: the Input's (`node` `"input"`), the Output's (`"output"`) or a corrector's. */
export function NodeTab({ store, photo, rs, node, tab, pickingWhite, onPickWhite, pickingColor, onPickColor, pickingRange, onPickRange, pickingDepth, onPickDepth, pickingUniform = false, onPickUniform, pickingCentre = false, onPickCentre, pickingLight = null, onPickLight, graph }: NodeTabProps) {
  if (node === "input") {
    switch (tab) {
      case "lens":
        return <LensTab store={store} photo={photo} rs={rs} />;
      case "light":
        return <InputLightTab store={store} photo={photo} rs={rs} />;
      case "color":
        return <InputColourTab store={store} rs={rs} pickingWhite={pickingWhite} onPickWhite={onPickWhite} />;
      case "detail":
        return <InputDetailTab store={store} photo={photo} rs={rs} />;
      default:
        return <RawTab store={store} photo={photo} rs={rs} />;
    }
  }
  if (node === "output") {
    return tab === "detail" ? <OutputDetailTab store={store} photo={photo} rs={rs} /> : <OutputLookTab store={store} photo={photo} rs={rs} />;
  }
  const item = nodeOf(rs.settings, node);
  if (typeof node === "number" && graph && (item?.kind === "parallel" || item?.kind === "layer" || item?.kind === "splitter" || item?.kind === "combiner")) {
    if (item.kind === "parallel") return <ParallelInputsTab store={store} photo={photo} rs={rs} node={node} graph={graph} />;
    if (item.kind === "layer") return <LayerBlendTab store={store} photo={photo} rs={rs} node={node} graph={graph} />;
    return <ChannelsTab rs={rs} node={node} />;
  }
  if (item?.kind === "film") {
    switch (tab) {
      case "print":
        return <PrintTab store={store} rs={rs} node={item.id as number} item={item} />;
      case "halation":
        return <HalationTab store={store} rs={rs} node={item.id as number} item={item} />;
      case "grain":
        return <GrainTab store={store} rs={rs} node={item.id as number} item={item} />;
      case "mask":
        return <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />;
      default:
        return <FilmCard store={store} photo={photo} rs={rs} node={item.id as number} item={item} />;
    }
  }
  if (item?.kind === "color_uniform" && typeof node === "number") {
    // Compress is the node's own; Light, Colour and Curve are a corrector's tabs, the same components on this node's trim and grade
    // (`docs/32` §12a.2), and Mask is a corrector's.
    switch (tab) {
      case "mask":
        return <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />;
      case "light":
        return <CorrectorLightTab store={store} photo={photo} rs={rs} node={node} />;
      case "color":
        return <CorrectorColourTab store={store} photo={photo} rs={rs} node={node} pickingColor={pickingColor} onPickColor={onPickColor} />;
      case "curve":
        return <CorrectorCurveTab store={store} photo={photo} rs={rs} node={node} />;
      default:
        return <UniformTab store={store} rs={rs} node={node} item={item} picking={pickingUniform} onPick={onPickUniform ?? (() => undefined)} />;
    }
  }
  if (item?.kind === "relight" && typeof node === "number") {
    // Relight is the node's own; Light, Colour and Curve are a corrector's tabs on this node's trim and grade, and Mask is a corrector's (`docs/36` §2.8).
    switch (tab) {
      case "mask":
        return <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />;
      case "light":
        return <CorrectorLightTab store={store} photo={photo} rs={rs} node={node} />;
      case "color":
        return <CorrectorColourTab store={store} photo={photo} rs={rs} node={node} pickingColor={pickingColor} onPickColor={onPickColor} />;
      case "curve":
        return <CorrectorCurveTab store={store} photo={photo} rs={rs} node={node} />;
      default:
        return <RelightTab store={store} rs={rs} node={node} item={item} pickingLight={pickingLight} onPickLight={onPickLight} />;
    }
  }
  if (item?.kind === "removal" && typeof node === "number") {
    // An Object Removal node has one tab and no trims, grade or masks (`docs/37` §5).
    return <RemovalTab store={store} rs={rs} node={node} item={item} />;
  }
  if (item?.kind === "blur") {
    return tab === "mask" || typeof node !== "number" ? (
      <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />
    ) : (
      <BlurTab store={store} rs={rs} node={node} item={item} pickingCentre={pickingCentre} onPickCentre={onPickCentre} />
    );
  }
  if (item?.kind === "face_refinement") {
    return tab === "mask" ? (
      <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />
    ) : (
      <FaceTab store={store} photo={photo} rs={rs} node={item.id as number} item={item} />
    );
  }
  switch (tab) {
    case "color":
      return <CorrectorColourTab store={store} photo={photo} rs={rs} node={node} pickingColor={pickingColor} onPickColor={onPickColor} />;
    case "curve":
      return <CorrectorCurveTab store={store} photo={photo} rs={rs} node={node} />;
    case "mask":
      return <MaskTab store={store} rs={rs} node={node} pickingRange={pickingRange} onPickRange={onPickRange} pickingDepth={pickingDepth} onPickDepth={onPickDepth} />;
    default:
      return <CorrectorLightTab store={store} photo={photo} rs={rs} node={node} />;
  }
}

