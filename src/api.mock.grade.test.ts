/**
 * The grade commands on the mock API (`docs/35` §5, AG-09): three plausible rounds ending `done`, the consent, cancel and the rounds kept for the session. The contract
 * with the shell is `api.test.ts` and the Rust `bindings` test; the Rust side is `crates/ym-agents/tests/grade_service.rs`.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createMockApi } from "./api.mock";
import type { MockApi } from "./api.mock";
import type { GradeEnded, GradeProgress, GradeRoundEvent, NodeLink, SettingsPatch } from "./api/types";

const ARW = ["~/Pictures/Lisbon/DSC04201.ARW", "~/Pictures/Lisbon/DSC04202.ARW"];
const picture = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const ADD: SettingsPatch = { nodes: { "2": { kind: "agent_grade", name: "Matched", pos: [1, 0] } }, links: [picture("input", 1), picture(1, 2), picture(2, "output")] };

let api: MockApi;
beforeEach(async () => {
  vi.useFakeTimers();
  api = createMockApi();
  await api.openPaths(ARW);
  api.flush();
  await api.updateSettings(1, ADD);
  api.queueChoice("reference", "~/Pictures/harbour-dusk.jpg");
  await api.referenceChooseFile(1, 2);
});
afterEach(() => {
  api.reset();
  vi.useRealTimers();
});

describe("grading with the mock", () => {
  it("does not start without the person's yes", async () => {
    await expect(api.startGrade(1, 2, "claude", false)).rejects.toMatchObject({ message: expect.any(String) });
  });

  it("makes three rounds, tells them and ends done with one patch", async () => {
    await api.gradeConsentSet("claude", true);
    const progress: GradeProgress[] = [];
    const rounds: GradeRoundEvent[] = [];
    const ended: GradeEnded[] = [];
    api.on("grade_progress", (e) => progress.push(e));
    api.on("grade_round", (e) => rounds.push(e));
    api.on("grade_ended", (e) => ended.push(e));
    await api.startGrade(1, 2, "claude", false);
    await vi.runAllTimersAsync();
    expect(progress[0]).toMatchObject({ round: 0, line: "Preparing", stage: "preparing" });
    expect(progress.map((p) => p.line)).toContain("Reading the look · Asking Claude Code");
    expect(progress.map((p) => p.line)).toContain("Round 1 of 6 · Asking Claude Code");
    expect(rounds.map((r) => r.entry.round)).toEqual([0, 1, 2, 3]);
    // Each round carries the container's patch (its inner graph and summary) and its summary, for the inside to show live; the last is the end's.
    expect(rounds.every((r) => r.patch !== null && r.summary !== "")).toBe(true);
    expect(rounds[3]?.patch).toEqual(ended[0]?.patch);
    expect(ended).toHaveLength(1);
    expect(ended[0]).toMatchObject({ end: "done", message: "Graded in 3 rounds", kept_round: 3 });
    expect(ended[0]?.patch).not.toBeNull();
    const kept = await api.gradeRounds(1, 2);
    expect(kept.filter((r) => r.in_use).map((r) => r.round)).toEqual([3]);
    const used = await api.useGradeRound(1, 2, 1);
    expect(used.round).toBe(1);
    expect(used.patch).toEqual(rounds[1]?.patch ?? null);
    expect((await api.gradeRounds(1, 2)).filter((r) => r.in_use).map((r) => r.round)).toEqual([1]);
  });

  it("cancel keeps the rounds there are", async () => {
    await api.gradeConsentSet("agy", true);
    const ended: GradeEnded[] = [];
    api.on("grade_ended", (e) => ended.push(e));
    await api.startGrade(1, 2, "agy", false);
    expect(await api.cancelGrade(1, 2)).toBe(true);
    await vi.runAllTimersAsync();
    expect(ended[0]?.end).toBe("stopped");
    expect(ended[0]?.message).toBe("Cancelled. Nothing was changed.");
    expect(await api.cancelGrade(1, 2)).toBe(false);
  });

  it("ends as the option says: an error after two rounds, a cap, a small model", async () => {
    await api.gradeConsentSet("claude", true);
    const ended: GradeEnded[] = [];
    api.on("grade_ended", (e) => ended.push(e));
    const play = async (grade: NonNullable<Parameters<typeof api.configure>[0]["grade"]>) => {
      api.configure({ grade });
      await api.startGrade(1, 2, "claude", false);
      await vi.runAllTimersAsync();
      return ended[ended.length - 1] as GradeEnded;
    };
    expect(await play({ outcome: "error" })).toMatchObject({ end: "error", message: "Claude Code reported a rate limit. Your grade is back to round 2.", kept_round: 2 });
    expect(await play({ outcome: "rounds" })).toMatchObject({ end: "stopped", message: "Stopped after 6 rounds", kept_round: 6 });
    expect(await play({ outcome: "minutes" })).toMatchObject({ end: "stopped", message: "Stopped after 30 minutes" });
    const small = await play({ small: true });
    expect(small.notice).toMatch(/small model/);
    expect(small.model).toBe("claude-haiku-4");
  });

  it("holds at a round until it is cancelled", async () => {
    await api.gradeConsentSet("claude", true);
    const progress: GradeProgress[] = [];
    const ended: GradeEnded[] = [];
    api.on("grade_progress", (e) => progress.push(e));
    api.on("grade_ended", (e) => ended.push(e));
    api.configure({ grade: { hold: 2 } });
    await api.startGrade(1, 2, "claude", false);
    await vi.advanceTimersByTimeAsync(2000);
    expect(progress[progress.length - 1]?.line).toBe("Round 2 of 6 · Asking Claude Code");
    expect(ended).toHaveLength(0);
    await api.cancelGrade(1, 2);
    await vi.advanceTimersByTimeAsync(200);
    expect(ended[0]).toMatchObject({ end: "stopped", message: "Cancelled. Your grade is at round 1.", kept_round: 1 });
  });
});
