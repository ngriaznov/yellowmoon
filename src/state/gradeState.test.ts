/** The badge of a Reference Grade card and the read-only inside (`docs/35` §2.4, §4.3): one place to read the state from. */
import { describe, expect, it } from "vitest";
import { cardBadge, GRADING_TEXT, isGrading, runOf } from "./gradeState";

describe("the badge", () => {
  it("says Not graded without a summary and Graded with one", () => {
    expect(cardBadge({})).toEqual({ kind: "not_graded", label: "Not graded" });
    expect(cardBadge({ summary: "" })).toEqual({ kind: "not_graded", label: "Not graded" });
    expect(cardBadge({ summary: "A warm look." })).toEqual({ kind: "graded", label: "Graded" });
  });

  it("lets a run say what it is, whatever the node holds", () => {
    expect(cardBadge({ summary: "x" }, { kind: "grading", round: 3, of: 6 })).toEqual({ kind: "grading", label: "Grading · 3 of 6" });
    expect(cardBadge({}, { kind: "stopped" }).label).toBe("Stopped");
    expect(cardBadge({}, { kind: "error" }).label).toBe("Error");
  });

  it("makes the inside read only only while it grades", () => {
    expect(isGrading({ kind: "grading", round: 1, of: 6 })).toBe(true);
    expect(isGrading({ kind: "stopped" })).toBe(false);
    expect(isGrading({ kind: "error" })).toBe(false);
    expect(isGrading(undefined)).toBe(false);
    expect(GRADING_TEXT).toBe("Grading… Cancel to edit.");
  });

  it("reads a run by photo and container", () => {
    const runs = { 4: { 2: { kind: "stopped" as const } } };
    expect(runOf(runs, 4, 2)).toEqual({ kind: "stopped" });
    expect(runOf(runs, 4, 3)).toBeUndefined();
    expect(runOf(runs, 5, 2)).toBeUndefined();
    expect(runOf(runs, null, 2)).toBeUndefined();
  });
});
