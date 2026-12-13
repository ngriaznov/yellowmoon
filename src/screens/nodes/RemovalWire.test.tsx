/**
 * The Object Removal node's wire to the core (`docs/37` §3.3, OR-06b): `removal_state` sets each removal's phase, each Heal's source and each Object's hole outline,
 * the head says "Finding… (n of m)" from the core's progress, a failed removal shows the core's sentence with "Try again" when it can change, and a node the core no
 * longer lists is forgotten. The mock's own worker goes finding, then one analysis at a time, then ready. The screen runs on the mock, as in a browser.
 */
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { NodeLink, Removal, RemovalRowState, RemovalState, SettingsPatch } from "../../api/types";
import { methodLines, newRemovalRow, removalHeadLine } from "../../state/removalUi";
import { openPhotos, openTab, renderApp, tools } from "../../test/harness";
import type { Harness } from "../../test/harness";

let h: Harness | undefined;
let windowHeight = window.innerHeight;
beforeEach(() => {
  windowHeight = window.innerHeight;
  Object.defineProperty(window, "innerHeight", { value: 900, configurable: true, writable: true });
});
afterEach(() => {
  h?.unmount();
  h = undefined;
  Object.defineProperty(window, "innerHeight", { value: windowHeight, configurable: true, writable: true });
});

const picture = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const spot = (id: number, radius = 0.004): Removal => newRemovalRow({ kind: "spot", center: [0.3, 0.2], radius, grow: 0 }, id);
const heal = (id: number): Removal => ({ ...spot(id), method: "heal" });
const object = (id: number): Removal => newRemovalRow({ kind: "object", points: [[0.5, 0.5, true]], box: null, grow: 0.2, refine: 0.5 }, id, "fill");

const WITH_REMOVAL = (removals: Removal[]): SettingsPatch => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

async function setup(settings: SettingsPatch, speed?: number, removal: "off" | "ok" | "fail" = "off"): Promise<void> {
  h = renderApp({ current: 3, picked: [2, 3, 4], initialSettings: { DSC04204: settings }, removal, ...(speed === undefined ? {} : { speed }) });
  await openPhotos(h);
  await openTab(h, "Light");
  await h.user.keyboard("n");
  await waitFor(() => expect(screen.getByRole("button", { name: "Nodes" })).toHaveAttribute("aria-pressed", "true"));
  fireEvent.click(screen.getByRole("button", { name: /^Node 2, Object Removal/ }));
  await waitFor(() => expect(screen.getByRole("button", { name: /^Node 2, Object Removal/ })).toHaveAttribute("aria-pressed", "true"));
}

const photoId = (): number => h!.store.currentSettings()!.photo_id;
const head = (): string => tools().querySelector(".ym-nodehead")?.textContent ?? "";
const card = (name: string): HTMLElement => within(tools()).getByRole("region", { name });

const rowState = (id: number, extra: Partial<RemovalRowState> = {}): RemovalRowState => ({
  id,
  phase: "ready",
  reason: null,
  message: null,
  retry: false,
  resolved: null,
  skin: null,
  pieces: null,
  source: null,
  hole: [],
  ...extra,
});
const say = (state: Partial<RemovalState> & Pick<RemovalState, "nodes">): void =>
  act(() => h!.api.emitEvent("removal_state", { photo_id: photoId(), progress: null, ...state }));

describe("removal_state", () => {
  it("fills the phases, the sources and the holes, and the head counts the core's progress", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2), object(3)]), Number.POSITIVE_INFINITY);
    // The mock's worker has gone by; the core's word is the photo's now.
    say({
      progress: { done: 1, total: 3 },
      nodes: [{ node: 2, removals: [rowState(1, { resolved: "heal", source: [0.04, -0.03] }), rowState(2, { phase: "finding" }), rowState(3, { phase: "finding" })] }],
    });
    await waitFor(() => expect(head()).toContain("Finding… (1 of 3)"));
    const s = h!.store.getState();
    expect(s.removalProgress[photoId()]).toEqual({ done: 1, total: 3 });
    expect(s.removalPhases[photoId()]?.[2]?.[1]).toEqual({ phase: "ready", resolved: "heal" });
    expect(s.removalPhases[photoId()]?.[2]?.[2]).toEqual({ phase: "finding" });
    expect(s.removalSources[photoId()]?.[2]).toEqual({ 1: [0.04, -0.03] });
    // The next word: two are made, the Object has its hole.
    const ring: Array<[number, number]> = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]];
    say({
      progress: { done: 2, total: 3 },
      nodes: [{ node: 2, removals: [rowState(1, { resolved: "heal", source: [0.04, -0.03] }), rowState(2, { resolved: "heal", source: [0.05, 0] }), rowState(3, { phase: "finding" })] }],
    });
    await waitFor(() => expect(head()).toContain("Finding… (2 of 3)"));
    say({
      progress: null,
      nodes: [{ node: 2, removals: [rowState(1, { resolved: "heal" }), rowState(2, { resolved: "heal" }), rowState(3, { resolved: "fill", hole: [ring] })] }],
    });
    await waitFor(() => expect(head()).toContain("3 removals"));
    const after = h!.store.getState();
    expect(after.removalProgress[photoId()]).toBeUndefined();
    expect(after.removalHoles[photoId()]?.[2]).toEqual({ 3: [ring] });
    expect(after.removalSources[photoId()]?.[2]).toEqual({});
  });

  it("carries the skin note into the phase, and the Method line says it", async () => {
    await setup(WITH_REMOVAL([heal(1), heal(2)]), Number.POSITIVE_INFINITY);
    say({
      nodes: [{ node: 2, removals: [rowState(1, { resolved: "heal", skin: "skin" }), rowState(2, { resolved: "heal", skin: "small_face" })] }],
    });
    await waitFor(() => expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[1]?.skin).toBe("skin"));
    const phases = h!.store.getState().removalPhases[photoId()]?.[2];
    expect(phases?.[1]).toEqual({ phase: "ready", resolved: "heal", skin: "skin" });
    expect(phases?.[2]?.skin).toBe("small_face");
    expect(methodLines(heal(1), phases?.[1])).toContain("Copying from skin only.");
    expect(methodLines(heal(2), phases?.[2])).toContain("Face too small to find. Copying from the whole photo.");
  });

  it("shows a face with nothing to copy from as its own sentence", async () => {
    await setup(WITH_REMOVAL([spot(1)]), Number.POSITIVE_INFINITY);
    const sentence = "Nothing to copy from on this face. Mark a smaller area.";
    say({ nodes: [{ node: 2, removals: [rowState(1, { phase: "failed", reason: "no_skin_source", message: sentence })] }] });
    await waitFor(() => expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[1]?.reason).toBe("no_skin_source"));
    expect(card("Selected removal")).toHaveTextContent(sentence);
  });

  it("a failed removal shows the core's own sentence, and Try again only where it can change", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2, 0.1)]), Number.POSITIVE_INFINITY);
    const sentence = "This area is too big to remove. Mark a smaller part, or remove it in pieces.";
    say({
      nodes: [{ node: 2, removals: [rowState(1), rowState(2, { phase: "failed", reason: "too_big", message: sentence })] }],
    });
    await waitFor(() => expect(head()).toContain("Can't be made"));
    expect(within(card("Selected removal")).getByText(sentence)).toBeInTheDocument();
    expect(within(card("Selected removal")).queryByRole("button", { name: "Try again" })).toBeNull();
    // A failure of the picture can be tried again: the removal says Finding… at once, and the core is asked once.
    const picturesFailed = "The picture for this removal could not be read. Try again.";
    say({ nodes: [{ node: 2, removals: [rowState(1), rowState(2, { phase: "failed", message: picturesFailed, retry: true })] }] });
    const retry = vi.spyOn(h!.api, "retryRemovals").mockResolvedValue(undefined);
    await h!.user.click(await within(card("Selected removal")).findByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledExactlyOnceWith(photoId());
    await waitFor(() => expect(head()).toContain("Finding…"));
    expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[2]).toEqual({ phase: "finding" });
    // The core's next word is the photo's.
    say({ nodes: [{ node: 2, removals: [rowState(1), rowState(2, { resolved: "heal" })] }] });
    await waitFor(() => expect(head()).toContain("2 removals"));
  });

  it("forgets a node the core no longer lists", async () => {
    await setup(WITH_REMOVAL([spot(1)]), Number.POSITIVE_INFINITY);
    say({ nodes: [{ node: 2, removals: [rowState(1, { phase: "failed", message: "x" })] }] });
    await waitFor(() => expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[1]?.phase).toBe("failed"));
    say({ nodes: [] });
    await waitFor(() => expect(h!.store.getState().removalPhases[photoId()]?.[2]).toBeUndefined());
    expect(h!.store.getState().removalSources[photoId()]?.[2]).toBeUndefined();
  });

  it("is another photo's word when the photo is another", async () => {
    await setup(WITH_REMOVAL([spot(1)]), Number.POSITIVE_INFINITY);
    act(() => h!.api.emitEvent("removal_state", { photo_id: photoId() + 1, progress: { done: 0, total: 1 }, nodes: [{ node: 2, removals: [rowState(1, { phase: "finding" })] }] }));
    expect(head()).not.toContain("Finding");
    expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[1]?.phase).not.toBe("finding");
  });
});

describe("mask_find on a removal", () => {
  it("is refused with the core's sentence for an id that is not an Object removal, and answers for an Object removal", async () => {
    await setup(WITH_REMOVAL([spot(1), object(2)]), Number.POSITIVE_INFINITY);
    const click = { kind: "point", x: 0.5, y: 0.5, positive: true } as const;
    const sentence = "That removal is not an Object removal. Select an Object removal and try again.";
    for (const id of [1, 9]) await expect(h!.api.maskFind(photoId(), 2, id, click)).rejects.toMatchObject({ scope: "mask", message: sentence });
    const answer = await h!.api.maskFind(photoId(), 2, 2, { kind: "box", x0: 0.1, y0: 0.1, x1: 0.9, y1: 0.9 });
    expect(["found", "nothing"]).toContain(answer.kind);
  });
});

describe("the head's count", () => {
  const item = { kind: "removal", id: 2, bypass: false, removals: [spot(1), spot(2), spot(3), spot(4), spot(5)] } as unknown as Parameters<typeof removalHeadLine>[0];
  const phases = { 1: { phase: "ready" }, 2: { phase: "ready" }, 3: { phase: "finding" }, 4: { phase: "finding" }, 5: { phase: "finding" } } as const;
  it("is the core's analyses made, added to those that were ready before the pass began, and at least 1", () => {
    // Two were ready before; the pass has to make three and has made none: the head says 2 of 5 (the spec's example).
    expect(removalHeadLine(item, false, phases, { done: 0, total: 3 })).toBe("Finding… (2 of 5)");
    expect(removalHeadLine(item, false, phases, { done: 1, total: 3 })).toBe("Finding… (3 of 5)");
    // Without the core's word the page counts the phases, which come to the same number.
    expect(removalHeadLine(item, false, phases)).toBe("Finding… (2 of 5)");
    const none = { 1: { phase: "finding" }, 2: { phase: "finding" }, 3: { phase: "finding" }, 4: { phase: "finding" }, 5: { phase: "finding" } } as const;
    expect(removalHeadLine(item, false, none, { done: 0, total: 5 })).toBe("Finding… (1 of 5)");
  });
});

describe("the mock's removal worker", () => {
  it("goes finding with the pass's progress, one analysis at a time, then ready, and shows a hole too big as the core's sentence", async () => {
    await setup(WITH_REMOVAL([spot(1), spot(2), spot(3, 0.1)]), 4, "ok");
    const seen: Array<{ progress: RemovalState["progress"]; phases: string[] }> = [];
    const off = h!.api.on("removal_state", (e) => seen.push({ progress: e.progress, phases: e.nodes.flatMap((n) => n.removals.map((r) => r.phase)) }));
    // Any change of the removals makes a pass; a drag of the radius of the first.
    await h!.store.update({ nodes: { "2": { removals: { change: [{ id: 1, select: { kind: "spot", center: [0.3, 0.2], radius: 0.006, grow: 0 } }] } } } } as SettingsPatch, true, photoId());
    await waitFor(() => expect(head()).toContain("Finding…"), { timeout: 3000 });
    await waitFor(() => expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[3]?.phase).toBe("failed"), { timeout: 5000 });
    await waitFor(() => expect(h!.store.getState().removalProgress[photoId()]).toBeUndefined(), { timeout: 5000 });
    off();
    expect(seen[0]?.progress).toEqual({ done: 0, total: 3 });
    expect(seen[0]?.phases).toEqual(["finding", "finding", "finding"]);
    expect(seen.at(-1)?.progress).toBeNull();
    expect(seen.at(-1)?.phases).toEqual(["ready", "ready", "failed"]);
    const dones = seen.flatMap((s) => (s.progress ? [s.progress.done] : []));
    expect(dones).toEqual([...dones].sort((a, b) => a - b));
    expect(head()).toContain("Can't be made");
    expect(h!.store.getState().removalPhases[photoId()]?.[2]?.[3]?.message).toBe("This area is too big to remove. Mark a smaller part, or remove it in pieces.");
  });
});
