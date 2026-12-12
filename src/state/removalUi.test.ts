/** What the Object Removal panel says (`docs/37` §2, §6.2; OR-16): the resolved method, the lines, the states' sentences and the head. */
import { describe, expect, it } from "vitest";
import type { Removal, RemovalNode } from "../api/types";
import { emptySelection, exportRefusedText, methodLines, newRemovalRow, reasonText, removalHeadLine, resolvedMethod, rowLine } from "./removalUi";
import type { RemovalPhase } from "./removalUi";

const spot = (id: number, radius = 0.004, extra: Partial<Removal> = {}): Removal => ({ ...newRemovalRow({ kind: "spot", center: [0.5, 0.5], radius, grow: 0 }, id), ...extra });
const object = (id: number, points: [number, number, boolean][] = []): Removal => newRemovalRow({ kind: "object", points, box: null, grow: 0.2, refine: 0.5 }, id);
const node = (removals: Removal[], bypass = false): RemovalNode => ({ id: 2, name: "Object Removal", bypass, pos: [1, 0], removals });

describe("the method a row resolved to", () => {
  it("is the person's choice, else the core's word, else the page's reading of a thin or small mark", () => {
    expect(resolvedMethod(spot(1, 0.004, { method: "fill" }))).toBe("fill");
    expect(resolvedMethod(spot(1, 0.004, { method: "heal" }))).toBe("heal");
    expect(resolvedMethod(spot(1))).toBe("heal");
    expect(resolvedMethod(spot(1, 0.05))).toBe("fill");
    expect(resolvedMethod(spot(1, 0.05), { phase: "ready", resolved: "both" })).toBe("both");
    expect(resolvedMethod(object(1, [[0.5, 0.5, true]]))).toBe("fill");
  });
  it("names Heal, Fill and Heal and fill on the row", () => {
    expect(rowLine(spot(1))).toBe("Heal");
    expect(rowLine(spot(1, 0.05))).toBe("Fill");
    expect(rowLine(spot(1), { phase: "ready", resolved: "both" })).toBe("Heal and fill");
    expect(rowLine(spot(1, 0.05, { method: "auto" }), { phase: "ready", resolved: "both" })).toBe("Heal and fill");
  });
});

describe("the row's sub-line", () => {
  it("never writes Ready, and adds Finding… or Can't be made after the method", () => {
    expect(rowLine(spot(1), { phase: "ready" })).toBe("Heal");
    expect(rowLine(spot(1), { phase: "finding" })).toBe("Heal · Finding…");
    expect(rowLine(spot(1, 0.05, { method: "fill" }), { phase: "failed", reason: "no_source" })).toBe("Fill · Can't be made");
  });
  it("says what to do for an empty selection, whatever the state", () => {
    expect(emptySelection(object(1).select)).toBe(true);
    expect(rowLine(object(1), { phase: "finding" })).toBe("Click the object on this photo.");
    expect(rowLine(object(1, [[0.4, 0.4, true]]))).toBe("Fill");
  });
});

describe("the line under Method", () => {
  it("says what Auto chose, what Heal does and what Fill does", () => {
    expect(methodLines(spot(1))).toEqual(["Auto: healing"]);
    expect(methodLines(spot(1, 0.05))).toEqual(["Auto: filling", "Filled from the rest of the photo."]);
    expect(methodLines(spot(1), { phase: "ready", resolved: "both", pieces: 3 })).toEqual(["Auto: healing and filling · 3 pieces"]);
    expect(methodLines(spot(1, 0.004, { method: "heal" }))).toEqual(["Copies a nearby patch and matches its tone."]);
    expect(methodLines(spot(1, 0.004, { method: "fill" }))).toEqual(["Filled from the rest of the photo."]);
  });
  it("adds the skin notes", () => {
    expect(methodLines(spot(1), { phase: "ready", skin: "skin" })).toEqual(["Auto: healing", "Copying from skin only."]);
    expect(methodLines(spot(1), { phase: "ready", skin: "small_face" })).toEqual(["Auto: healing", "Face too small to find. Copying from the whole photo."]);
  });
});

describe("the sentences of the states", () => {
  it("are the spec's, word for word", () => {
    expect(reasonText("no_source")).toBe("Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.");
    expect(reasonText("no_skin_source")).toBe("Nothing to copy from on this face. Mark a smaller area.");
    expect(reasonText("too_big")).toBe("This area is too big to remove. Mark a smaller part, or remove it in pieces.");
    expect(reasonText("nothing_found")).toBe("Nothing found there. Click another part of the object, or draw a box.");
    expect(reasonText("model_missing")).toBe("The removal model is missing. Reinstall the app.");
  });
  it("writes an export refused for the first removal that can't be made", () => {
    expect(exportRefusedText(3, "no_source")).toBe("Removal 3 can't be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again.");
  });
});

describe("the head's line", () => {
  const some = node([spot(1), spot(2), spot(3), spot(4), spot(5)]);
  const phases = (list: Record<number, RemovalPhase>): Record<number, RemovalPhase> => list;
  it("counts the removals", () => {
    expect(removalHeadLine(node([]), false)).toBe("No removals");
    expect(removalHeadLine(node([spot(1)]), false)).toBe("1 removal");
    expect(removalHeadLine(some, false)).toBe("5 removals");
  });
  it("says Finding… (n of m) with the ones that have their answer, at least 1", () => {
    expect(removalHeadLine(some, false, phases({ 3: { phase: "finding" }, 4: { phase: "finding" }, 5: { phase: "finding" } }))).toBe("Finding… (2 of 5)");
    expect(removalHeadLine(node([spot(1)]), false, phases({ 1: { phase: "finding" } }))).toBe("Finding… (1 of 1)");
  });
  it("does not count an empty selection or an eye that is off", () => {
    const list = node([spot(1), object(2), spot(3, 0.004, { enabled: false })]);
    expect(removalHeadLine(list, false, phases({ 1: { phase: "finding" }, 2: { phase: "finding" }, 3: { phase: "finding" } }))).toBe("Finding… (1 of 1)");
  });
  it("says Can't be made, then Not connected and Bypassed first of all", () => {
    expect(removalHeadLine(some, false, phases({ 2: { phase: "failed", reason: "too_big" }, 3: { phase: "finding" } }))).toBe("Can't be made");
    expect(removalHeadLine(some, true, phases({ 2: { phase: "failed", reason: "too_big" } }))).toBe("Not connected");
    expect(removalHeadLine(node(some.removals, true), true)).toBe("Bypassed");
  });
});
