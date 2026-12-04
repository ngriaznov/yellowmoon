import { describe, expect, it } from "vitest";
import type { GradeEnded, GradeProgress, GradeRoundEvent, GradeRoundInfo, ResolvedSettings, SettingsPatch } from "../api/types";
import { ended, EMPTY_PANEL, panelKey, progressed, roundDone, roundLine, roundTitle, stageText, withLive, withRounds } from "./gradePanel";

const entry = (round: number): GradeRoundInfo => ({ round, sentence: `s${round}`, summary: `t${round}`, flagged: false, thumbnail: "x", in_use: false });
const patch = { nodes: { "2": { kind: "agent_grade", graph: { nodes: {}, links: [] } } } } as unknown as SettingsPatch;
const round = (n: number, p: SettingsPatch | null = patch): GradeRoundEvent => ({ photo_id: 4, node_id: 2, entry: entry(n), patch: p, summary: `look ${n}` });
const progress = (r: number): GradeProgress => ({ photo_id: 4, node_id: 2, stage: "asking", round: r, of: 6, line: "", sentence: null, notice: null });

describe("the panel's state", () => {
  it("says the round and the stage in the words of the table", () => {
    expect(roundLine({ round: 0, of: 6 })).toBe("Reading the look");
    expect(roundLine({ round: 3, of: 6 })).toBe("Round 3 of 6");
    expect(stageText("asking", "Claude Code")).toBe("Asking Claude Code");
    expect(stageText("measuring", "Claude Code")).toBe("Measuring");
    expect(roundTitle(0)).toBe("Structure");
    expect(roundTitle(2)).toBe("Round 2");
  });

  it("keeps the rounds, the structure pass starts the list over, and the live round is the latest patch", () => {
    let panel = progressed(EMPTY_PANEL, progress(0));
    expect(panel.progress?.round).toBe(0);
    panel = roundDone(panel, round(0));
    panel = roundDone(panel, round(1));
    panel = roundDone(panel, round(2, null));
    expect(panel.rounds.map((r) => r.round)).toEqual([0, 1, 2]);
    expect(panel.live?.summary).toBe("look 1");
    expect(roundDone(panel, round(0)).rounds.map((r) => r.round)).toEqual([0]);
    expect(withRounds(panel, [entry(1)]).rounds).toHaveLength(1);
  });

  it("drops the live round and the progress at the end, and keeps the outcome and the notice", () => {
    let panel = roundDone(progressed(EMPTY_PANEL, progress(1)), round(1));
    const e: GradeEnded = { photo_id: 4, node_id: 2, end: "error", message: "A rate limit.", kept_round: 1, summary: "", patch: null, model: null, notice: "small" } as GradeEnded;
    panel = ended(panel, e);
    expect(panel.live).toBeNull();
    expect(panel.progress).toBeNull();
    expect(panel.outcome).toEqual({ end: "error", message: "A rate limit.", keptRound: 1 });
    expect(panel.notice).toBe("small");
    expect(progressed(panel, progress(1)).outcome).toBeNull();
  });
});

describe("withLive", () => {
  const rs = { photo_id: 4, settings: { nodes: { items: [], links: [] } } } as unknown as ResolvedSettings;

  it("returns the very same settings when no round is live, and for the same inputs", () => {
    const panels = { [panelKey(4, 2)]: EMPTY_PANEL };
    expect(withLive(rs, 4, panels)).toBe(rs);
    expect(withLive(rs, null, panels)).toBe(rs);
    expect(withLive(null, 4, panels)).toBeNull();
  });

  it("folds a live round into what is shown only, for its own photo, and memoises", () => {
    const live = roundDone(EMPTY_PANEL, round(1));
    const panels = { [panelKey(4, 2)]: live };
    const shown = withLive(rs, 4, panels);
    expect(shown).not.toBe(rs);
    expect(shown?.settings).not.toBe(rs.settings);
    expect(rs.settings.nodes.items).toHaveLength(0);
    expect(withLive(rs, 4, panels)).toBe(shown);
    expect(withLive(rs, 5, panels)).toBe(rs);
  });
});
