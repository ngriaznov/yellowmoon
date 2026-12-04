/**
 * The view inside a Reference Grade (`docs/35` §4): the container's inner graph shown as a graph of its own.
 *
 * The node view, its operations (`graphOps`) and the panel all work on a `DevelopSettings` and send a `SettingsPatch`. Inside a container
 * they get the inner graph dressed as one (`innerView`), and what they send is wrapped as a patch of the container's `graph`
 * (`wrapInner`), which is the recursive patch of §11: undo, history and the core see an ordinary patch.
 *
 * Two things need care. The inner Input and Output are written without a `kind` (`InnerEnd`), so the view gives them one. And inner ids
 * start at 1, which in the photo's graph is Main, whom a dozen rules name (it cannot be deleted, nothing goes before it). The view
 * therefore shifts every inner id up by {@link INNER_SHIFT}: no node of the view is ever Main, and the shift is undone on the way back.
 */
import type { DevelopSettings, InnerGraph, InnerItem, NodeId, NodeItem, NodeLink, NodePatch, NodeRef, ResolvedCorrector, ResolvedSettings, SettingsPatch } from "../api/types";
import { cardStates } from "./graphOps";
import { say } from "./gradeCopy";
import { MAIN_ID } from "./settingsGraph";
import type { AgentGradeItem } from "./settingsGraph";

/** How far the view moves an inner id: inner node 1 is node 2 of the view. */
export const INNER_SHIFT = 1;

/** The most nodes a container holds (`docs/35` §2.2). */
export const MAX_INNER_NODES = 32;

/** The sentence for a container put inside a container (the core's, `docs/35` §16 decision 5). */
export const NESTING_TEXT = "A Reference Grade can't hold another Reference Grade.";

/** The id a node of the inner graph has in the view. */
export const viewId = (inner: number): number => inner + INNER_SHIFT;
/** The inner id of a node of the view. */
export const innerId = (view: number): number => view - INNER_SHIFT;

const toView = (id: NodeId): NodeId => (typeof id === "number" ? viewId(id) : id);
const toInner = (id: NodeId): NodeId => (typeof id === "number" ? innerId(id) : id);
const refToView = (ref: NodeRef): NodeRef => ({ ...ref, node: toView(ref.node) });
const refToInner = (ref: NodeRef): NodeRef => ({ ...ref, node: toInner(ref.node) });

/** Where the inner Input and Output are given places when the document leaves them out (they are drawn from the cards anyway). */
const END_POS: [number, number] = [0, 0];

/** The container's inner graph as a graph of the photo's shape, with the ids of the view. */
export function innerView(container: AgentGradeItem): DevelopSettings {
  const graph: InnerGraph = container.graph ?? { items: [{ id: "input" }, { id: "output" }], links: [{ from: { node: "input", port: "picture" }, to: { node: "output", port: "picture" } }] };
  const items = graph.items.map((item: InnerItem): NodeItem => {
    if (item.id === "input" || item.id === "output") {
      const { pos } = item as { pos?: [number, number] | null };
      return { kind: item.id, id: item.id, pos: pos ?? END_POS } as unknown as NodeItem;
    }
    return { ...(item as NodeItem), id: toView(item.id) } as NodeItem;
  });
  const links: NodeLink[] = graph.links.map((link) => ({ from: refToView(link.from), to: refToView(link.to) }));
  return { nodes: { items, links } };
}

/** True for the view of an inside: it has no Main. */
export const isInnerView = (settings: DevelopSettings): boolean => !settings.nodes.items.some((item) => item.id === MAIN_ID);

const patchToInner = (patch: SettingsPatch): SettingsPatch => {
  const out: SettingsPatch = {};
  if (patch.nodes) {
    out.nodes = {};
    for (const [key, node] of Object.entries(patch.nodes)) {
      const id = Number(key);
      out.nodes[Number.isInteger(id) && key !== "" ? String(innerId(id)) : key] = node as NodePatch;
    }
  }
  if (patch.remove) out.remove = patch.remove.map(toInner);
  if (patch.links) out.links = patch.links.map((link) => ({ from: refToInner(link.from), to: refToInner(link.to) }));
  return out;
};

/** A patch of the view, as the patch of container `container` that makes it (`docs/35` §11). */
export function wrapInner(container: number, patch: SettingsPatch): SettingsPatch {
  return { nodes: { [String(container)]: { graph: patchToInner(patch) } } };
}

/** The corrector values of an inner node: it has no Auto, so its values are its fields (`docs/23` §3.2). */
function resolvedInner(item: NodeItem): ResolvedCorrector | undefined {
  if (item.kind !== "corrector" && item.kind !== "color_uniform") return undefined;
  const grade = item.grade;
  const percent = (s: { kind: string; value?: number } | undefined): number => (s && s.kind === "manual" ? (s.value ?? 0) : 0);
  const wheel = (s: { kind: string; point?: [number, number] } | undefined): [number, number] => (s && s.kind === "manual" && s.point ? s.point : [0, 0]);
  return {
    id: item.id as number,
    name: item.name,
    bypass: item.bypass,
    pos: item.pos,
    trim: item.trim,
    grade: {
      contrast: percent(grade?.contrast as never),
      brightness: grade?.brightness ?? 0,
      highlights: percent(grade?.highlights as never),
      shadows: percent(grade?.shadows as never),
      white: grade?.white ?? 0,
      black: percent(grade?.black as never),
      color_balance: {
        shadows: wheel(grade?.color_balance.shadows as never),
        midtones: grade?.color_balance.midtones ?? [0, 0],
        highlights: wheel(grade?.color_balance.highlights as never),
      },
      saturation: percent(grade?.saturation as never),
      color_warp: grade?.color_warp ?? { pins: [] },
      curve: grade?.curve as ResolvedCorrector["grade"]["curve"],
    },
    masks: item.masks,
  } as ResolvedCorrector;
}

/**
 * What the panel gets inside a container: the photo's resolved settings with the inner graph as `settings`, and the inner correctors'
 * values in place of the photo's. Main's, the Input's and the Output's values stay the photo's (an inner node reads none of them).
 */
export function innerSettings(rs: ResolvedSettings, container: AgentGradeItem): ResolvedSettings {
  const settings = innerView(container);
  const nodes = settings.nodes.items.map(resolvedInner).filter((n): n is ResolvedCorrector => n !== undefined);
  return { ...rs, settings, values: { ...rs.values, nodes } };
}

/** The container with this id in the photo's graph, or undefined. */
export function containerOf(settings: DevelopSettings | null | undefined, id: number | null): AgentGradeItem | undefined {
  if (id === null || !settings) return undefined;
  const item = settings.nodes.items.find((i) => i.id === id);
  return item?.kind === "agent_grade" ? (item as AgentGradeItem) : undefined;
}

/** How many nodes a container holds (not its Input and Output). */
export const heldBy = (container: Pick<AgentGradeItem, "graph">): number =>
  (container.graph?.items ?? []).filter((item) => item.id !== "input" && item.id !== "output").length;

/** "5 nodes", "1 node", "Empty": what the card and the panel's head say a container holds (`docs/35` §2.4). */
export const countText = (container: Pick<AgentGradeItem, "graph">): string => {
  const held = heldBy(container);
  return held === 0 ? say("count.empty") : say(held === 1 ? "count.one" : "count.many", { n: held });
};

/** The key a node's picture is kept under in the store's table: the inner node of a container has a negative one. */
export const innerPictureKey = (container: number, inner: number): number => -(container * 65536 + inner);

/**
 * Whether a node may be pasted, or put, into a container: a container cannot go inside a container (`docs/35` §4.7).
 * Returns the sentence that says no, or null.
 */
export function refuseInside(kind: NodeItem["kind"]): string | null {
  return kind === "agent_grade" ? NESTING_TEXT : null;
}

/**
 * The id, in the view, of the node a container is entered on: the first inner node in plan order (what the chips number from 1), else
 * the inner Input when nothing is inside (`docs/35` §4.2).
 */
export function firstInnerNode(container: AgentGradeItem): NodeId {
  const view = innerView(container);
  const first = [...cardStates(view).keys()][0];
  return first ?? "input";
}
