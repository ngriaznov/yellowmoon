/**
 * The Object Removal node's graph operations (`docs/37` §5, §6.3; OR-16): Add node right after Main whatever is selected, Delete, Reorder, the 64-node limit, Reset,
 * and the simple view's notice.
 */
import { describe, expect, it } from "vitest";
import type { DevelopSettings, NodeLink, NodePatch, SettingsPatch } from "../api/types";
import { validateGraph } from "../fixtures/graph";
import { nodesNoticeText } from "../screens/nodes/NodesNotice";
import { headLine, insertAfter, moveEarlier, moveLater, remove, resetNode } from "./graphOps";
import type { GraphOutcome } from "./graphOps";
import { applyPatch, defaultSettings, diffGraph, hiddenFromSimpleView, newRemoval, nodeOf } from "./settingsGraph";
import type { RemovalItem } from "./settingsGraph";
import { newRemovalRow } from "./removalUi";

const pic = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const sent = (o: GraphOutcome): SettingsPatch => {
  if (!o.ok) throw new Error(`refused: ${o.reason}`);
  return o.patch;
};
const removalOf = (s: DevelopSettings, id = 2): RemovalItem => nodeOf(s, id) as RemovalItem;
const spot = newRemovalRow({ kind: "spot", center: [0.3, 0.1], radius: 0.004, grow: 0 }, 1);

/** Main (1), a corrector (2), a Removal node (3), then the Output. */
function chain(extra: Record<string, unknown> = {}): DevelopSettings {
  const { removals, ...rest } = extra;
  return applyPatch(defaultSettings(), {
    nodes: { "2": { kind: "corrector", pos: [1, 0] }, "3": { kind: "removal", name: "Object Removal", pos: [2, 0], ...rest, ...(removals ? { removals: { set: removals as never } } : {}) } },
    links: [pic("input", 1), pic(1, 2), pic(2, 3), pic(3, "output")],
  });
}

describe("Add node > Object Removal", () => {
  it("adds an empty node named Object Removal that the core accepts, selected", () => {
    const before = defaultSettings();
    const outcome = insertAfter(before, 1, { kind: "removal" });
    const after = applyPatch(before, sent(outcome));
    expect(validateGraph(after)).toBeNull();
    expect(removalOf(after)).toMatchObject({ kind: "removal", name: "Object Removal", bypass: false, removals: [] });
    expect(removalOf(after)).toEqual({ ...newRemoval(2, removalOf(after).pos), pos: removalOf(after).pos });
    expect(outcome.ok && outcome.select).toBe(2);
  });

  it("goes right after Main whatever is selected: another corrector, the Input, the Output", () => {
    const base = applyPatch(defaultSettings(), {
      nodes: { "2": { kind: "corrector", pos: [1, 0] }, "3": { kind: "corrector", pos: [2, 0] } },
      links: [pic("input", 1), pic(1, 2), pic(2, 3), pic(3, "output")],
    });
    for (const selected of [3, 2, "input", "output"] as const) {
      const after = applyPatch(base, sent(insertAfter(base, selected, { kind: "removal" })));
      expect(validateGraph(after)).toBeNull();
      expect(after.nodes.links.some((l) => l.from.node === 1 && l.to.node === 4)).toBe(true);
      expect(after.nodes.links.some((l) => l.from.node === 4 && l.to.node === 2)).toBe(true);
      expect(after.nodes.links.some((l) => l.from.node === 1 && l.to.node === 2)).toBe(false);
    }
  });

  it("undoes as one step", () => {
    const before = defaultSettings();
    const after = applyPatch(before, sent(insertAfter(before, 1, { kind: "removal" })));
    const diff = diffGraph(before, after);
    expect(diff).not.toBeNull();
    expect(nodeOf(applyPatch(after, diff!.before), 2)).toBeUndefined();
  });

  it("is refused at 64 nodes with the sentence, and allowed at 63", () => {
    const ids = Array.from({ length: 64 }, (_, i) => i + 1);
    const make = (n: number): DevelopSettings => {
      const nodes: Record<string, NodePatch> = Object.fromEntries(ids.slice(0, n).map((id) => [id, id === 1 ? {} : { kind: "corrector" as const, pos: [id - 1, 0] as [number, number] }]));
      return applyPatch(defaultSettings(), { nodes, links: [pic("input", 1), ...ids.slice(1, n).map((id) => pic(id - 1, id)), pic(n, "output")] });
    };
    const full = insertAfter(make(64), 64, { kind: "removal" });
    expect(full.ok ? null : full.reason).toBe("A photo can have up to 64 nodes.");
    const after = applyPatch(make(63), sent(insertAfter(make(63), 63, { kind: "removal" })));
    expect(after.nodes.items.filter((i) => i.kind === "removal")).toHaveLength(1);
    expect(after.nodes.items.filter((i) => i.kind !== "input" && i.kind !== "output")).toHaveLength(64);
  });
});

describe("an Object Removal node in the graph", () => {
  it("is deleted with its links, the neighbours joined", () => {
    const before = chain();
    const after = applyPatch(before, sent(remove(before, 3)));
    expect(nodeOf(after, 3)).toBeUndefined();
    expect(after.nodes.links.some((l) => l.from.node === 2 && l.to.node === "output")).toBe(true);
    expect(validateGraph(after)).toBeNull();
  });

  it("is reordered like a corrector, and refused a move before Main", () => {
    const before = chain();
    const earlier = applyPatch(before, sent(moveEarlier(before, 3)));
    expect(earlier.nodes.links.some((l) => l.from.node === 1 && l.to.node === 3)).toBe(true);
    const back = applyPatch(earlier, sent(moveLater(earlier, 3)));
    expect(back.nodes.links.some((l) => l.from.node === 2 && l.to.node === 3)).toBe(true);
    const first = applyPatch(defaultSettings(), sent(insertAfter(defaultSettings(), 1, { kind: "removal" })));
    const outcome = moveEarlier(first, 2);
    expect(outcome.ok ? null : outcome.reason).toBe("Nothing can go before Main.");
  });

  it("counts in the simple view's notice with the other nodes", () => {
    const hidden = hiddenFromSimpleView(chain());
    expect(hidden).toEqual({ kind: "nodes", count: 3 });
    expect(nodesNoticeText(hidden!)).toBe("This photo has 3 nodes. These controls change the input, the output and node 1, Main.");
    const one = applyPatch(defaultSettings(), sent(insertAfter(defaultSettings(), 1, { kind: "removal" })));
    expect(nodesNoticeText(hiddenFromSimpleView(one)!)).toContain("This photo has 2 nodes.");
  });
});

describe("Reset on an Object Removal node", () => {
  it("takes out every removal and keeps the name, the bypass and the links", () => {
    const before = chain({ name: "Dust", bypass: true, removals: [spot, { ...spot, id: 2 }] });
    expect(removalOf(before, 3).removals).toHaveLength(2);
    const after = applyPatch(before, sent(resetNode(before, 3)));
    expect(removalOf(after, 3)).toMatchObject({ name: "Dust", bypass: true, removals: [] });
    expect(after.nodes.links).toEqual(before.nodes.links);
  });

  it("does nothing on a node with no removals", () => {
    const outcome = resetNode(chain(), 3);
    expect(outcome.ok && "patch" in outcome && Object.keys(outcome.patch.nodes ?? {}).length).toBeFalsy();
  });
});

describe("the card's line", () => {
  it("counts the removals, and says Bypassed first", () => {
    expect(headLine(chain(), 3)).toBe("No removals");
    expect(headLine(chain({ removals: [spot] }), 3)).toBe("1 removal");
    expect(headLine(chain({ removals: [spot, { ...spot, id: 2 }, { ...spot, id: 3 }] }), 3)).toBe("3 removals");
    expect(headLine(chain({ bypass: true, removals: [spot] }), 3)).toBe("Bypassed");
  });
});
