/** The store as the panel inside a Reference Grade sees it, the grade runs table, and Ungroup (`docs/35` §4.3, §4.5, §11), against the mock. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "../api.mock";
import type { InnerGraph, NodeItem, NodeLink, SettingsPatch } from "../api/types";
import { containerOf, innerPictureKey } from "./scope";
import { INSIDE_UNAVAILABLE, scopedStore } from "./scopedStore";
import { defaultSettings, newAgentGrade, newCorrector } from "./settingsGraph";
import type { AgentGradeItem } from "./settingsGraph";
import { createStore } from "./store";

const pic = (from: number | "input" | "output", to: number | "input" | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } }) as NodeLink;

const inner: InnerGraph = {
  items: [{ id: "input" }, { ...newCorrector(1, [0, 0], "Warm"), kind: "corrector" } as NodeItem, { ...newCorrector(2, [1, 0], "People"), kind: "corrector" } as NodeItem, { id: "output" }],
  links: [pic("input", 1), pic(1, 2), pic(2, "output")],
};
const SEED: SettingsPatch = {
  nodes: { "2": { kind: "agent_grade", name: "Reference Grade", pos: [1, 0], strength: 0.5, summary: "A warm look.", graph: { nodes: { "1": { kind: "corrector", name: "Warm", pos: [0, 0] }, "2": { kind: "corrector", name: "People", pos: [1, 0] } }, links: inner.links } } },
  links: [pic("input", 1), pic(1, 2), pic(2, "output")],
};

const stops: Array<() => void> = [];
afterEach(() => {
  for (const stop of stops.splice(0)) stop();
  localStorage.clear();
  sessionStorage.clear();
});

async function seeded() {
  const api = createMockApi({ speed: Number.POSITIVE_INFINITY, current: 3, initialSettings: { DSC04204: SEED } });
  const store = createStore(api, 0);
  stops.push(store.connect());
  await store.load();
  await store.openDialog("files");
  api.flush();
  await vi.waitFor(() => expect(store.getState().session?.photos.every((p) => p.status.kind === "ready" || p.status.kind === "skipped")).toBe(true));
  await store.openPhotos();
  await vi.waitFor(() => expect(containerOf(store.currentSettings()?.settings, 2)).toBeDefined());
  return { api, store };
}

describe("the grade runs table", () => {
  it("is set and cleared by one call, and only changes when the run does", async () => {
    const { store } = await seeded();
    const seen: unknown[] = [];
    stops.push(store.subscribe(() => seen.push(store.getState().gradeRuns)));
    store.setGradeRun(4, 2, { kind: "grading", round: 1, of: 6 });
    expect(store.getState().gradeRuns[4]?.[2]).toEqual({ kind: "grading", round: 1, of: 6 });
    const count = seen.length;
    store.setGradeRun(4, 2, { kind: "grading", round: 1, of: 6 });
    expect(seen.length).toBe(count);
    store.setGradeRun(4, 2, null);
    expect(store.getState().gradeRuns[4]?.[2]).toBeUndefined();
  });
});

describe("the store inside", () => {
  it("shows the inner graph as the photo's settings and sends a patch of the container, one undo step", async () => {
    const { store } = await seeded();
    const scoped = scopedStore(store, 2, () => containerOf(store.currentSettings()?.settings, 2));
    expect(scoped.currentSettings()?.settings.nodes.items.map((i) => i.id)).toEqual(["input", 2, 3, "output"]);
    await scoped.update({ nodes: { "2": { name: "Cool" } } }, true);
    const after = containerOf(store.currentSettings()?.settings, 2) as AgentGradeItem;
    expect(after.graph!.items.find((i) => i.id === 1)).toMatchObject({ name: "Cool" });
    await store.undo();
    const undone = containerOf(store.currentSettings()?.settings, 2) as AgentGradeItem;
    expect(undone.graph!.items.find((i) => i.id === 1)).toMatchObject({ name: "Warm" });
  });

  it("changes nothing while the grade runs", async () => {
    const { store } = await seeded();
    let locked = true;
    const scoped = scopedStore(store, 2, () => containerOf(store.currentSettings()?.settings, 2), () => locked);
    await scoped.update({ nodes: { "2": { name: "Cool" } } }, true);
    expect((containerOf(store.currentSettings()?.settings, 2) as AgentGradeItem).graph!.items.find((i) => i.id === 1)).toMatchObject({ name: "Warm" });
    locked = false;
    await scoped.update({ nodes: { "2": { name: "Cool" } } }, true);
    expect((containerOf(store.currentSettings()?.settings, 2) as AgentGradeItem).graph!.items.find((i) => i.id === 1)).toMatchObject({ name: "Cool" });
  });

  it("says that a tool which names a node of the photo cannot reach an inner node, and does nothing", async () => {
    const { store } = await seeded();
    const scoped = scopedStore(store, 2, () => containerOf(store.currentSettings()?.settings, 2));
    const before = JSON.stringify(store.currentSettings()?.settings);
    await scoped.pickColor?.(2, [0.5, 0.5] as never, "a" as never).catch(() => undefined);
    expect(store.getState().error?.message).toBe(INSIDE_UNAVAILABLE);
    expect(JSON.stringify(store.currentSettings()?.settings)).toBe(before);
  });
});

describe("pictures and masks inside", () => {
  it("keeps an inner node's thumbnail apart from the photo's node of the same number", () => {
    expect(innerPictureKey(2, 1)).not.toBe(1);
    expect(innerPictureKey(2, 2)).not.toBe(2);
  });

  it("carries the inner node in the mask view", async () => {
    const { store } = await seeded();
    store.setMaskView({ on: true });
    store.setMaskNode(2, 3);
    expect(store.getState().maskShown).toMatchObject({ node: 2, inner: 3 });
    store.setMaskNode(2);
    expect(store.getState().maskShown?.inner).toBeUndefined();
    store.setMaskNode(null);
    expect(store.getState().maskShown).toBeNull();
  });
});

describe("Ungroup nodes", () => {
  it("applies the core's patch as one undo step: a Strength below 1 becomes a Layer and a Parallel", async () => {
    const { store } = await seeded();
    const plan = await store.ungroupNodes(2);
    expect(plan).not.toBeNull();
    const items = store.currentSettings()!.settings.nodes.items;
    expect(items.some((i) => i.kind === "agent_grade")).toBe(false);
    expect(items.some((i) => i.kind === "layer")).toBe(true);
    expect(items.some((i) => i.kind === "parallel")).toBe(true);
    await store.undo();
    expect(containerOf(store.currentSettings()?.settings, 2)).toBeDefined();
  });

  it("is not offered for a node that is not a container", async () => {
    const { store } = await seeded();
    expect(await store.ungroupNodes(1)).toBeNull();
    expect(defaultSettings()).toBeDefined();
    expect(newAgentGrade(9, [0, 0]).kind).toBe("agent_grade");
  });
});
