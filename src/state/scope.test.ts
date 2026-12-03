/** The view inside a Reference Grade (`docs/35` §4, AG-05): the inner graph dressed as a photo's, and the way back as a recursive patch. */
import { describe, expect, it } from "vitest";
import type { DevelopSettings, InnerGraph, NodeItem, NodeLink } from "../api/types";
import { MAX_NODES } from "../fixtures/graph";
import { GRAPH_OP_TEXT, hasPatch, insertAfter, setNote } from "./graphOps";
import { applyPatch, defaultSettings, newAgentGrade, newCorrector } from "./settingsGraph";
import type { AgentGradeItem } from "./settingsGraph";
import { containerOf, countText, firstInnerNode, heldBy, innerId, innerPictureKey, innerSettings, innerView, isInnerView, MAX_INNER_NODES, NESTING_TEXT, refuseInside, viewId, wrapInner } from "./scope";

const pic = (from: number | "input" | "output", to: number | "input" | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } }) as NodeLink;

function container(count: number): AgentGradeItem {
  const items: InnerGraph["items"] = [{ id: "input" }];
  const links: NodeLink[] = [];
  for (let i = 1; i <= count; i++) {
    items.push({ ...newCorrector(i, [i - 1, 0], `Node ${i}`), kind: "corrector" } as NodeItem);
    links.push(pic(i === 1 ? "input" : i - 1, i));
  }
  items.push({ id: "output" });
  links.push(pic(count === 0 ? "input" : count, "output"));
  return { ...newAgentGrade(2, [1, 0]), graph: { items, links } } as AgentGradeItem;
}

function photoWith(c: AgentGradeItem): DevelopSettings {
  const base = defaultSettings();
  const others = base.nodes.items.filter((i) => i.id !== "output");
  return { nodes: { items: [...others, c, ...base.nodes.items.filter((i) => i.id === "output")], links: [pic("input", 1), pic(1, 2), pic(2, "output")] } };
}

describe("the inner view", () => {
  it("shifts every inner id by one so that no inner node is Main, and gives the ends a kind and a place", () => {
    const view = innerView(container(3));
    const ids = view.nodes.items.map((i) => i.id);
    expect(ids).toEqual(["input", 2, 3, 4, "output"]);
    expect(view.nodes.items[0]).toMatchObject({ kind: "input", pos: [0, 0] });
    expect(view.nodes.items[4]).toMatchObject({ kind: "output" });
    expect(isInnerView(view)).toBe(true);
    expect(isInnerView(defaultSettings())).toBe(false);
    expect(viewId(1)).toBe(2);
    expect(innerId(2)).toBe(1);
    expect(view.nodes.links[1]).toEqual(pic(2, 3));
  });

  it("is Input to Output for a container that holds nothing", () => {
    const view = innerView(newAgentGrade(2, [1, 0]) as AgentGradeItem);
    expect(view.nodes.items.map((i) => i.id)).toEqual(["input", "output"]);
    expect(view.nodes.links).toEqual([pic("input", "output")]);
  });

  it("turns a patch of the view into the recursive patch of the container, un-shifted, and applying it changes the inside", () => {
    const c = container(2);
    const photo = photoWith(c);
    const wrapped = wrapInner(2, {
      nodes: { "2": { name: "Cool" }, "4": { kind: "corrector", pos: [2, 0] } },
      links: [pic(3, 4), pic(4, "output")],
      remove: [3],
    });
    expect(wrapped).toEqual({
      nodes: { "2": { graph: { nodes: { "1": { name: "Cool" }, "3": { kind: "corrector", pos: [2, 0] } }, links: [pic(2, 3), pic(3, "output")], remove: [2] } } },
    });
    const after = containerOf(applyPatch(photo, wrapped), 2)!;
    const names = after.graph!.items.map((i) => ("name" in i ? i.name : i.id));
    expect(names).toContain("Cool");
    expect(after.graph!.items.some((i) => i.id === 2)).toBe(false);
  });

  it("gives the panel the inner correctors' values", () => {
    const c = container(2);
    const rs = { settings: photoWith(c), values: { nodes: [] } } as never;
    const inner = innerSettings(rs, c);
    expect(inner.settings.nodes.items).toHaveLength(4);
    expect(inner.values.nodes.map((n) => n.id)).toEqual([2, 3]);
  });
});

describe("what a container says about itself", () => {
  it("counts the nodes it holds, not its ends", () => {
    expect(heldBy(container(3))).toBe(3);
    expect(countText(container(0))).toBe("Empty");
    expect(countText(container(1))).toBe("1 node");
    expect(countText(container(5))).toBe("5 nodes");
    expect(countText(newAgentGrade(2, [1, 0]) as AgentGradeItem)).toBe("Empty");
  });

  it("is found by id, and only when it is a container", () => {
    const photo = photoWith(container(1));
    expect(containerOf(photo, 2)?.kind).toBe("agent_grade");
    expect(containerOf(photo, 1)).toBeUndefined();
    expect(containerOf(photo, null)).toBeUndefined();
    expect(containerOf(null, 2)).toBeUndefined();
  });

  it("is entered on its first node in plan order, or on the In when it is empty", () => {
    expect(firstInnerNode(container(3))).toBe(2);
    expect(firstInnerNode(container(0))).toBe("input");
  });

  it("keeps the pictures of inner nodes under keys that no node of the photo has", () => {
    expect(innerPictureKey(2, 1)).toBeLessThan(0);
    expect(innerPictureKey(2, 1)).not.toBe(innerPictureKey(3, 1));
    expect(innerPictureKey(2, 1)).not.toBe(innerPictureKey(2, 2));
  });

  it("does not let a container into a container, and says why in plain words", () => {
    expect(refuseInside("agent_grade")).toBe(NESTING_TEXT);
    expect(refuseInside("corrector")).toBeNull();
    expect(NESTING_TEXT).not.toMatch(/container/i);
  });
});

describe("the graph operations inside", () => {
  it("add inside, where there is no Main: a node goes after the In, and the limit is 32", () => {
    const view = innerView(container(0));
    const out = insertAfter(view, "input");
    expect(out).toMatchObject({ ok: true, select: 2 });
    expect(out.ok && Object.keys(out.patch.nodes ?? {})).toEqual(["2"]);

    const full = innerView(container(MAX_INNER_NODES));
    const refused = insertAfter(full, "input");
    expect(refused).toEqual({ ok: false, reason: GRAPH_OP_TEXT.tooManyInside });
    expect(MAX_INNER_NODES).toBeLessThan(MAX_NODES);
    expect(GRAPH_OP_TEXT.tooManyInside).not.toMatch(/container/i);
  });

  it("sets a note: trimmed, at most 240 characters, nothing when it did not change, never on the In or the Out", () => {
    const view = innerView(container(2));
    expect(setNote(view, 2, "  Warm.  ")).toMatchObject({ ok: true, patch: { nodes: { "2": { note: "Warm." } } } });
    const long = setNote(view, 2, "x".repeat(300));
    if (long.ok) expect((long.patch.nodes!["2"] as { note: string }).note).toHaveLength(240);
    expect(hasPatch(setNote(view, 2, ""))).toBe(false);
    expect(setNote(view, "input", "x")).toEqual({ ok: false, reason: GRAPH_OP_TEXT.noNote });
    expect(setNote(view, 99, "x").ok).toBe(false);
  });
});
