/**
 * The Relight node's graph operations (`docs/36` §2.7, §2.8, §6.3; RL-14): Add node after the selected node, Delete, Reorder, the 64-node limit, Reset with the
 * Exposure trim at +1.0 EV, and the head's line.
 */
import { describe, expect, it } from "vitest";
import type { DevelopSettings, NodeLink, NodePatch, SettingsPatch } from "../api/types";
import { validateGraph } from "../fixtures/graph";
import { headLine, insertAfter, moveEarlier, moveLater, relightLine, remove, resetNode } from "./graphOps";
import type { GraphOutcome } from "./graphOps";
import { applyPatch, defaultSettings, diffGraph, newRelight, nodeOf } from "./settingsGraph";
import type { RelightItem } from "./settingsGraph";

const pic = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const sent = (o: GraphOutcome): SettingsPatch => {
  if (!o.ok) throw new Error(`refused: ${o.reason}`);
  return o.patch;
};
const relightOf = (s: DevelopSettings, id = 2): RelightItem => nodeOf(s, id) as RelightItem;

/** Main, a Relight node (2), then a corrector (3), then the Output. */
function line(extra: Record<string, unknown> = {}): DevelopSettings {
  return applyPatch(defaultSettings(), {
    nodes: { "2": { kind: "relight", name: "Relight", pos: [1, 0], ...extra }, "3": { kind: "corrector", pos: [2, 0] } },
    links: [pic("input", 1), pic(1, 2), pic(2, 3), pic(3, "output")],
  });
}

describe("Add node > Relight", () => {
  it("adds a node named Relight after the selected one: Directional 315 and 45, Exposure +1.0 EV, Softness 20, no mask, and the graph is one the core accepts", () => {
    const before = defaultSettings();
    const outcome = insertAfter(before, 1, { kind: "relight" });
    const after = applyPatch(before, sent(outcome));
    expect(validateGraph(after)).toBeNull();
    const added = relightOf(after);
    expect(added.kind).toBe("relight");
    expect(added.name).toBe("Relight");
    expect(added.trim).toEqual({ exposure_ev: 1, temperature: 0, tint: 0 });
    expect(added.light).toEqual(newRelight(0, [0, 0]).light);
    expect(added.light.type).toBe("directional");
    expect(added.light.directional).toEqual({ azimuth_deg: 315, elevation_deg: 45 });
    expect(added.light.softness).toBe(20);
    expect(added.masks.items).toEqual([]);
    expect(added.grade).toBeUndefined();
    expect(outcome.ok && outcome.select).toBe(2);
    expect(after.nodes.links.some((l) => l.from.node === 1 && l.to.node === 2)).toBe(true);
    expect(after.nodes.links.some((l) => l.from.node === 2 && l.to.node === "output")).toBe(true);
  });

  it("goes after the selected node, not at the end", () => {
    const before = line();
    const after = applyPatch(before, sent(insertAfter(before, 2, { kind: "relight" })));
    const added = after.nodes.items.filter((i) => i.kind === "relight").map((i) => i.id);
    expect(added).toEqual([2, 4]);
    expect(after.nodes.links.some((l) => l.from.node === 2 && l.to.node === 4)).toBe(true);
    expect(after.nodes.links.some((l) => l.from.node === 4 && l.to.node === 3)).toBe(true);
    expect(validateGraph(after)).toBeNull();
  });

  it("each type's group starts at its defaults, so switching type finds the values", () => {
    const light = relightOf(applyPatch(defaultSettings(), sent(insertAfter(defaultSettings(), 1, { kind: "relight" })))).light;
    expect(light.point).toEqual({ position: [0.3, 0.3], height: 5, reach: 15 });
    expect(light.spot).toEqual({ position: [0.3, 0.3], target: [0.6, 0.6], height: 25, reach: 60, beam_deg: 50, beam_edge: 40 });
    expect(light.fill).toEqual({ azimuth_deg: 0, elevation_deg: 0, spread: 0, occlusion: 60, radius: 20 });
  });

  it("undoes as one step", () => {
    const before = defaultSettings();
    const after = applyPatch(before, sent(insertAfter(before, 1, { kind: "relight" })));
    const diff = diffGraph(before, after);
    expect(diff).not.toBeNull();
    expect(nodeOf(applyPatch(after, diff!.before), 2)).toBeUndefined();
  });

  it("is refused at 64 nodes with the sentence, and allowed at 63", () => {
    const ids = Array.from({ length: 64 }, (_, i) => i + 1);
    const chain = (n: number): DevelopSettings => {
      const nodes: Record<string, NodePatch> = Object.fromEntries(ids.slice(0, n).map((id) => [id, id === 1 ? {} : { kind: "corrector" as const, pos: [id - 1, 0] as [number, number] }]));
      return applyPatch(defaultSettings(), { nodes, links: [pic("input", 1), ...ids.slice(1, n).map((id) => pic(id - 1, id)), pic(n, "output")] });
    };
    const full = insertAfter(chain(64), 64, { kind: "relight" });
    expect(full.ok ? null : full.reason).toBe("A photo can have up to 64 nodes.");
    const room = chain(63);
    const after = applyPatch(room, sent(insertAfter(room, 63, { kind: "relight" })));
    expect(after.nodes.items.filter((i) => i.kind === "relight")).toHaveLength(1);
    expect(after.nodes.items.filter((i) => i.kind !== "input" && i.kind !== "output")).toHaveLength(64);
  });
});

describe("a Relight node in the graph", () => {
  it("is deleted with its links, the neighbours joined", () => {
    const before = line();
    const after = applyPatch(before, sent(remove(before, 2)));
    expect(nodeOf(after, 2)).toBeUndefined();
    expect(after.nodes.links.some((l) => l.from.node === 1 && l.to.node === 3)).toBe(true);
    expect(validateGraph(after)).toBeNull();
  });

  it("is reordered like a corrector", () => {
    const before = line();
    const later = applyPatch(before, sent(moveLater(before, 2)));
    expect(later.nodes.links.some((l) => l.from.node === 3 && l.to.node === 2)).toBe(true);
    const back = applyPatch(later, sent(moveEarlier(later, 2)));
    expect(back.nodes.links.some((l) => l.from.node === 1 && l.to.node === 2)).toBe(true);
    expect(validateGraph(later)).toBeNull();
  });

  it("is refused a move before Main as any node is", () => {
    const outcome = moveEarlier(line(), 2);
    expect(outcome.ok ? null : outcome.reason).toBe("Nothing can go before Main.");
  });
});

describe("Reset on a Relight node", () => {
  it("puts the type, every type's values and the trims back, with the Exposure trim at +1.0 EV, and keeps the masks, name and bypass", () => {
    const before = line({
      name: "Lamp",
      bypass: true,
      trim: { exposure_ev: -2, temperature: 30, tint: -5 },
      light: { type: "spot", softness: 80, directional: { azimuth_deg: 10 }, fill: { radius: 90 } },
      masks: { invert: false, items: [{ kind: "radial", mode: "add" }] },
    });
    const after = applyPatch(before, sent(resetNode(before, 2)));
    const node = relightOf(after);
    expect(node.light).toEqual(newRelight(0, [0, 0]).light);
    expect(node.trim).toEqual({ exposure_ev: 1, temperature: 0, tint: 0 });
    expect(node.name).toBe("Lamp");
    expect(node.bypass).toBe(true);
    expect(node.masks.items).toHaveLength(1);
  });

  it("does nothing on a node that is already a new node's", () => {
    const outcome = resetNode(line(), 2);
    expect(outcome.ok && "patch" in outcome && Object.keys(outcome.patch.nodes ?? {}).length).toBeFalsy();
  });

  it("puts a grade back to neutral when the node has one", () => {
    const before = line({ grade: { brightness: 12 } });
    expect(relightOf(before).grade?.brightness).toBe(12);
    const node = relightOf(applyPatch(before, sent(resetNode(before, 2))));
    expect(node.grade?.brightness ?? 0).toBe(0);
  });
});

describe("the head's line", () => {
  it("names the type, and says Bypassed, Not connected, Finding surfaces… and Can't be made first", () => {
    expect(headLine(line(), 2)).toBe("Directional");
    for (const [type, name] of [["point", "Point"], ["spot", "Spot"], ["fill", "Fill"]] as const) expect(headLine(line({ light: { type } }), 2)).toBe(name);
    expect(headLine(line({ bypass: true }), 2)).toBe("Bypassed");
    expect(relightLine(false, true, "point")).toBe("Not connected");
    expect(relightLine(false, false, "point", "finding")).toBe("Finding surfaces…");
    expect(relightLine(false, false, "point", "failed")).toBe("Can't be made");
    expect(relightLine(false, false, "point", "ready")).toBe("Point");
    expect(relightLine(true, false, "point", "failed")).toBe("Bypassed");
  });
});
