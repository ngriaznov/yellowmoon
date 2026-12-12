import { ChevronDownIcon, ChevronsRightIcon, FilmIcon, FoldHorizontalIcon, LayersIcon, ScanFaceIcon, SlidersVerticalIcon, SplitIcon, SunIcon } from "lucide-react";
import { Fragment } from "react";
import type { ReactNode } from "react";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/glass/dropdown-menu";
import { TooltipTrigger } from "@/components/glass/tooltip";
import { OptionalTooltip } from "@/components/OptionalTooltip";
import { Button } from "../../components";
import { MAX_INNER_NODES } from "../../state/scope";
import { say } from "../../state/gradeCopy";
import { BlurGlyph } from "./BlurGlyph";
import { RemovalGlyph } from "./RemovalGlyph";
import { REMOVAL_TEXT } from "../../state/removalUi";
import { StackGlyph } from "./NodeCard";

/** Most nodes a photo can have, Main included (`docs/23` §3.5). */
const MAX_NODES = 64;

/** What each item of the menu adds, by the number of nodes (`docs/25` §5.1): the item is off when the photo cannot take them all. */
const ADDS = { corrector: 1, film: 1, face_refinement: 1, color_uniform: 1, blur: 1, relight: 1, removal: 1, agent_grade: 1, parallel: 2, layer: 2, trio: 5 } as const;

export interface AddNodeMenuProps {
  /** Adds a corrector after the selected node. Without it the item is off. */
  onAddCorrector?: () => void;
  /** Adds a Film node after the selected node (`docs/24`). Without it the item is off. */
  onAddFilm?: () => void;
  /** Adds a Face Refinement node after the selected node (`docs/27`). Without it the item is off. */
  onAddFaceRefinement?: () => void;
  /** Adds a Colour Uniform node after the selected node, with Pick colour on (`docs/32` §4). Without it the item is off. */
  onAddColorUniform?: () => void;
  /** Adds a Blur node after the selected node, and opens its Blur tab (`docs/33` §4). Without it the item is off. */
  onAddBlur?: () => void;
  /** Adds a Relight node after the selected node, lighting the whole photo (`docs/36` §2.7). Without it the item is off. */
  onAddRelight?: () => void;
  /** Adds an Object Removal node right after Main, whatever is selected, and opens its Removal tab (`docs/37` §5). Without it the item is off. */
  onAddRemoval?: () => void;
  /** This copy of Yellowmoon has no surface model (the shell says so): the Relight item is off, with the sentence as its line (`docs/36` §3.7). */
  surfaceModelMissing?: boolean;
  /** Adds a Reference Grade (an empty container) after the selected node (`docs/35` §2.5). Without it the item is off. */
  onAddAgentGrade?: () => void;
  /**
   * Claude Code or Antigravity is the effective Auto provider (`AutoStatus.effective`, `docs/22` §10.4). The Reference Grade item is always listed;
   * without a provider it is off and its line says what to do. Never offered inside a container (there is no nesting).
   */
  agentAvailable?: boolean;
  /** Adds a Parallel with a corrector beside the selected node (`docs/25` §5.4). */
  onAddParallel?: () => void;
  /** Adds a Layer with a corrector beside the selected node. */
  onAddLayer?: () => void;
  /** Adds a Splitter, three correctors and a Combiner after the selected node. */
  onAddTrio?: () => void;
  /** How many numbered nodes the photo has: an item that adds more than a photo has room for is off, with the sentence as its tooltip. */
  count?: number;
  /**
   * Inside a Reference Grade: the room is 32 nodes, not 64 (`docs/35` §2.2), and the new node goes inside. There is no nesting, so the
   * Reference Grade entry that AG-10 adds to this menu is not offered inside (`refuseInside`).
   */
  inside?: boolean;
  /** The grade is running: the menu is off with this sentence as its tooltip (`docs/35` §4.3). */
  readOnly?: string;
}

/** Why an item is off at this many nodes: "A photo can have up to 64 nodes." when none fits, else how many the item adds; null when it fits. */
export function blockedText(adds: number, count: number, inside = false): string | null {
  const max = inside ? MAX_INNER_NODES : MAX_NODES;
  if (count + adds <= max) return null;
  const room = inside ? "A Reference Grade can hold up to 32 nodes." : "A photo can have up to 64 nodes.";
  if (adds === 1 || count >= max) return room;
  return `This adds ${adds === 2 ? "two" : "five"} nodes, and ${inside ? "a Reference Grade can hold up to 32" : "a photo can have up to 64"}.`;
}

/** The line of the Relight item on a copy without the surface model (`docs/36` §2). */
export const RELIGHT_NO_MODEL = "Relight needs the surface model. Reinstall the app.";

function Line({ name, line }: { name: string; line: string }) {
  return (
    <span className="ym-menu-line">
      <span className="ym-menu-line__name">{name}</span>
      <span className="ym-menu-line__text">{line}</span>
    </span>
  );
}

/**
 * "Add node ▾" (`docs/23` §7.4, `docs/25` §5.1): a glass menu that opens upward from the toolbar, over the photo. Corrector, Film, Face Refinement, Colour Uniform, Blur and Relight add a
 * node after the selected one; after a rule come Parallel, Layer and Splitter and combiner, each with its line. An item is off when the
 * photo has no room for the nodes it adds: at 64 nodes all of them say "A photo can have up to 64 nodes.", Parallel and Layer (two
 * nodes) from 63 and Splitter and combiner (five) from 60 say how many they add. The tooltip is the item's description for a screen reader.
 */
export function AddNodeMenu({ onAddCorrector, onAddFilm, onAddFaceRefinement, onAddColorUniform, onAddBlur, onAddRelight, onAddRemoval, surfaceModelMissing = false, onAddAgentGrade, agentAvailable = false, onAddParallel, onAddLayer, onAddTrio, count = 0, inside = false, readOnly }: AddNodeMenuProps) {
  const items: ReadonlyArray<{ key: keyof typeof ADDS; name: string; line: string; icon: ReactNode; onAdd?: () => void; tip?: string }> = [
    { key: "corrector", name: "Corrector", line: "Grades all or part of the photo.", icon: <SlidersVerticalIcon aria-hidden="true" />, onAdd: onAddCorrector },
    { key: "film", name: "Film", line: "Models a colour negative, a print and a scan.", icon: <FilmIcon aria-hidden="true" />, onAdd: onAddFilm },
    { key: "face_refinement", name: "Face Refinement", line: "Refines each face: skin, under-eyes and teeth.", icon: <ScanFaceIcon aria-hidden="true" />, onAdd: onAddFaceRefinement },
    { key: "color_uniform", name: "Colour Uniform", line: "Pulls colours toward one colour.", icon: <FoldHorizontalIcon aria-hidden="true" />, onAdd: onAddColorUniform },
    { key: "blur", name: "Blur", line: "Soft, lens, motion or zoom blur.", icon: <BlurGlyph size={16} />, onAdd: onAddBlur },
    {
      key: "relight",
      name: "Relight",
      line: surfaceModelMissing ? RELIGHT_NO_MODEL : "Directional, point, spot or fill light.",
      icon: <SunIcon aria-hidden="true" />,
      onAdd: surfaceModelMissing ? undefined : onAddRelight,
    },
    // Right after Main whatever is selected, so the menu says so (the owner's answer, 2026-12-12). Not offered inside a Reference Grade, which has no Main.
    ...(inside
      ? []
      : [{ key: "removal" as const, name: "Object Removal", line: "Remove dust, marks and objects.", icon: <RemovalGlyph size={16} />, onAdd: onAddRemoval, tip: REMOVAL_TEXT.addTip }]),
    ...(inside
      ? []
      : [
          {
            key: "agent_grade" as const,
            name: say("add.name"),
            line: agentAvailable ? say("add.item") : say("add.item.off"),
            icon: <StackGlyph />,
            onAdd: agentAvailable ? onAddAgentGrade : undefined,
          },
        ]),
    { key: "parallel", name: "Parallel", line: "Grade branches side by side.", icon: <ChevronsRightIcon aria-hidden="true" />, onAdd: onAddParallel },
    { key: "layer", name: "Layer", line: "Blend one branch over another.", icon: <LayersIcon aria-hidden="true" />, onAdd: onAddLayer },
    { key: "trio", name: "Splitter and combiner", line: "Split a picture, then join it again.", icon: <SplitIcon aria-hidden="true" />, onAdd: onAddTrio },
  ];
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="header" disabled={readOnly !== undefined} title={readOnly}>
          Add node
          <ChevronDownIcon data-icon="inline-end" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent side="top" align="start" aria-label="Add node" className="ym-add-node-menu">
        {items.map((item) => {
          const blocked = blockedText(ADDS[item.key], count, inside);
          return (
            <Fragment key={item.key}>
              {item.key === "parallel" ? <DropdownMenuSeparator /> : null}
              <OptionalTooltip text={blocked ?? item.tip ?? null} side="right">
                <TooltipTrigger asChild>
                  <DropdownMenuItem
                    disabled={!item.onAdd || blocked !== null}
                    className="data-disabled:pointer-events-auto"
                    aria-description={blocked ?? item.tip}
                    onSelect={() => item.onAdd?.()}
                  >
                    {item.icon}
                    <Line name={item.name} line={item.line} />
                  </DropdownMenuItem>
                </TooltipTrigger>
              </OptionalTooltip>
            </Fragment>
          );
        })}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
