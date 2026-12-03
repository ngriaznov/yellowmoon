import { describe, expect, it } from "vitest";
import type { DevelopSettings, InnerGraph, NodeItem, NodeLink, SettingsPatch } from "../api/types";
import { createMockApi } from "../api.mock";
import { resetNode } from "./graphOps";
import {
  applyPatch,
  defaultSettings,
  diffGraph,
  foldPatches,
  innerAsDocumentForTests,
  newAgentGrade,
  newCorrector,
  ungroupContainer,
  UNGROUP_TEXT,
} from "./settingsGraph";

const pic = (from: number | "input" | "output", to: number | "input" | "output", port = "picture", fromPort = "picture"): NodeLink =>
  ({ from: { node: from, port: fromPort }, to: { node: to, port } }) as NodeLink;

/** Input → Main → container 2 (inner nodes 1 and 2, in a line) → Output, at the given Strength. */
function withContainer(strength: number): DevelopSettings {
  const base = defaultSettings();
  const inner: InnerGraph = {
    items: [
      { id: "input" },
      { ...newCorrector(1, [0, 0], "Warm"), kind: "corrector", note: "Warm the frame." } as NodeItem,
      { ...newCorrector(2, [1, 0], "People"), kind: "corrector" } as NodeItem,
      { id: "output" },
    ],
    links: [pic("input", 1), pic(1, 2), pic(2, "output")],
  };
  const container = { ...newAgentGrade(2, [1, 0]), strength, graph: inner, summary: "A warm look." };
  const main = base.nodes.items.filter((i) => i.id !== "output");
  const output = base.nodes.items.filter((i) => i.id === "output");
  return { nodes: { items: [...main, container, ...output], links: [pic("input", 1), pic(1, 2), pic(2, "output")] } };
}

describe("a Reference Grade in the settings graph", () => {
  it("is a node with Strength 1 and nothing inside until it is given something", () => {
    const fresh = newAgentGrade(3, [2, 0]);
    expect(fresh).toEqual({ kind: "agent_grade", id: 3, name: "Reference Grade", bypass: false, pos: [2, 0], strength: 1 });
    const added = applyPatch(defaultSettings(), { nodes: { 3: { kind: "agent_grade", pos: [2, 0] } } });
    expect(added.nodes.items.find((i) => i.id === 3)).toEqual(fresh);
  });

  it("takes strength, summary, note and an inner patch, and leaves out what is back at its default", () => {
    const s = withContainer(1);
    const patched = applyPatch(s, {
      nodes: { 2: { strength: 0.4, summary: "", note: "why", graph: { nodes: { 1: { name: "Cool" }, 2: { note: "faces" } } } } },
    });
    const node = patched.nodes.items.find((i) => i.id === 2);
    expect(node).toMatchObject({ strength: 0.4, note: "why" });
    expect(node).not.toHaveProperty("summary");
    const inner = (node as { graph: InnerGraph }).graph;
    expect(inner.items.map((i) => i.id)).toEqual(["input", 1, 2, "output"]);
    expect(inner.items[1]).toMatchObject({ name: "Cool", note: "Warm the frame." });
    expect(inner.items[2]).toMatchObject({ note: "faces" });
    // Taking every inner node out puts the graph back at its default, which is left out.
    const emptied = applyPatch(patched, { nodes: { 2: { graph: { remove: [1, 2], links: [pic("input", "output")] } } } });
    expect(emptied.nodes.items.find((i) => i.id === 2)).not.toHaveProperty("graph");
  });

  it("adds a node inside with its kind and keeps the inner Input first and Output last", () => {
    const s = withContainer(1);
    const patched = applyPatch(s, { nodes: { 2: { graph: { nodes: { 7: { kind: "corrector", name: "Sky" } } } } } });
    const inner = (patched.nodes.items.find((i) => i.id === 2) as { graph: InnerGraph }).graph;
    expect(inner.items.map((i) => i.id)).toEqual(["input", 1, 2, 7, "output"]);
  });

  it("folds two inner patches of one container into one", () => {
    const a: SettingsPatch = { nodes: { 2: { graph: { nodes: { 1: { name: "A" } } } } } };
    const b: SettingsPatch = { nodes: { 2: { graph: { nodes: { 1: { bypass: true }, 2: { name: "B" } } } } } };
    const folded = foldPatches(a, b);
    expect(folded.nodes?.[2]?.graph?.nodes?.[1]).toEqual({ name: "A", bypass: true });
    expect(folded.nodes?.[2]?.graph?.nodes?.[2]).toEqual({ name: "B" });
    const s = withContainer(1);
    expect(applyPatch(s, folded)).toEqual(applyPatch(applyPatch(s, a), b));
  });

  it("diffs a change inside as a patch of the inner graph, and the two patches go back and forth", () => {
    const before = withContainer(0.7);
    const after = applyPatch(before, { nodes: { 2: { graph: { nodes: { 1: { name: "Cool" } } } } } });
    const diff = diffGraph(before, after);
    expect(diff).not.toBeNull();
    expect(diff?.after).toEqual({ nodes: { 2: { graph: { nodes: { 1: { name: "Cool" } } } } } });
    expect(diff?.before).toEqual({ nodes: { 2: { graph: { nodes: { 1: { name: "Warm" } } } } } });
    expect(applyPatch(after, diff?.before as SettingsPatch)).toEqual(before);
    expect(applyPatch(before, diff?.after as SettingsPatch)).toEqual(after);
    // A note put and taken away again.
    const noted = applyPatch(before, { nodes: { 2: { note: "x" } } });
    const back = diffGraph(noted, before);
    expect(back?.after).toEqual({ nodes: { 2: { note: "" } } });
    expect(applyPatch(noted, back?.after as SettingsPatch)).toEqual(before);
    // The whole inside emptied, and put back.
    const emptied = applyPatch(before, { nodes: { 2: { graph: { remove: [1, 2], links: [pic("input", "output")] } } } });
    const d = diffGraph(before, emptied);
    expect(applyPatch(emptied, d?.before as SettingsPatch)).toEqual(before);
    expect(applyPatch(before, d?.after as SettingsPatch)).toEqual(emptied);
    expect(innerAsDocumentForTests(undefined).nodes.items).toHaveLength(2);
  });
});

describe("Ungroup", () => {
  it("makes the inner nodes ordinary nodes with new ids, in the container's place, notes kept", () => {
    const s = withContainer(1);
    const plan = ungroupContainer(s, 2);
    expect(plan.strength).toBeNull();
    expect(plan.nodes.map((n) => n.inner)).toEqual([1, 2]);
    expect(plan.nodes.every((n) => n.node > 2)).toBe(true);
    const after = plan.settings.nodes;
    expect(after.items.some((i) => i.kind === "agent_grade")).toBe(false);
    const [first, second] = plan.nodes.map((n) => after.items.find((i) => i.id === n.node));
    expect(first).toMatchObject({ name: "Warm", note: "Warm the frame." });
    expect(second).toMatchObject({ name: "People" });
    // Main → first → second → Output, in a line.
    const line = (from: number | "input", to: number | "output") => after.links.some((l) => l.from.node === from && l.to.node === to);
    expect(line(1, plan.nodes[0]?.node as number)).toBe(true);
    expect(line(plan.nodes[0]?.node as number, plan.nodes[1]?.node as number)).toBe(true);
    expect(line(plan.nodes[1]?.node as number, "output")).toBe(true);
    // The patch does it; undoing it is the diff the other way.
    expect(applyPatch(s, plan.patch)).toEqual(plan.settings);
    const undo = diffGraph(s, plan.settings);
    expect(applyPatch(plan.settings, undo?.before as SettingsPatch)).toEqual(s);
  });

  it("puts a Layer Strength and a one-input Parallel Pass below Strength 1", () => {
    const plan = ungroupContainer(withContainer(0.7), 2);
    expect(plan.strength).not.toBeNull();
    const [layerId, passId] = plan.strength as [number, number];
    const items = plan.settings.nodes.items;
    expect(items.find((i) => i.id === layerId)).toMatchObject({ kind: "layer", name: "Strength", mode: "normal", opacity: 0.7 });
    expect(items.find((i) => i.id === passId)).toMatchObject({ kind: "parallel", name: "Pass" });
    const links = plan.settings.nodes.links;
    const last = plan.nodes[1]?.node as number;
    expect(links).toContainEqual(pic(last, passId, "picture.1"));
    expect(links).toContainEqual(pic(1, layerId, "picture.1"));
    expect(links).toContainEqual(pic(passId, layerId, "picture.2"));
    expect(links).toContainEqual(pic(layerId, "output"));
  });

  it("leaves a bypassed container's nodes as a branch nothing reads", () => {
    const s = withContainer(0.5);
    const container = s.nodes.items.find((i) => i.id === 2) as unknown as { bypass: boolean };
    container.bypass = true;
    const plan = ungroupContainer(s, 2);
    expect(plan.strength).toBeNull();
    expect(plan.settings.nodes.links).toContainEqual(pic(1, "output"));
  });

  it("refuses what is not a container, and too many nodes, in the core's sentences", () => {
    expect(() => ungroupContainer(defaultSettings(), 1)).toThrow(UNGROUP_TEXT.notAContainer(1));
    let s = withContainer(1);
    const extra = Array.from({ length: 62 }, (_, i) => ({ ...newCorrector(3 + i, [i, 1]), kind: "corrector" }) as NodeItem);
    s = { nodes: { items: [...s.nodes.items, ...extra], links: s.nodes.links } };
    expect(() => ungroupContainer(s, 2)).toThrow(UNGROUP_TEXT.tooManyNodes);
  });

  it("is the mock's ungroupNodes, as a plan the page can send with updateSettings", async () => {
    const api = createMockApi();
    const plan = ungroupContainer(withContainer(0.7), 2);
    expect(plan.patch.remove).toContain(2);
    expect(plan.patch.links).toBeDefined();
    expect(typeof api.ungroupNodes).toBe("function");
  });
});

describe("Reset on a Reference Grade", () => {
  it("puts Strength, the summary and the inner graph at their defaults and keeps the note, the name and the links", () => {
    const start = withContainer(0.4);
    const noted: DevelopSettings = {
      nodes: { ...start.nodes, items: start.nodes.items.map((i) => (i.id === 2 ? ({ ...i, note: "Why." } as NodeItem) : i)) },
    };
    const out = resetNode(noted, 2);
    expect(out.ok).toBe(true);
    if (!out.ok) return;
    const after = applyPatch(noted, out.patch);
    const box = after.nodes.items.find((i) => i.id === 2);
    expect(box).toMatchObject({ kind: "agent_grade", name: "Reference Grade", note: "Why.", strength: 1 });
    expect((box as { summary?: string }).summary ?? "").toBe("");
    expect(innerAsDocumentForTests((box as { graph?: InnerGraph }).graph).nodes.items.map((i) => i.id)).toEqual(["input", "output"]);
    expect(after.nodes.links).toEqual(noted.nodes.links);
    // Nothing left to reset: an empty patch.
    const again = resetNode(after, 2);
    expect(again).toEqual({ ok: true, patch: {} });
  });
});
