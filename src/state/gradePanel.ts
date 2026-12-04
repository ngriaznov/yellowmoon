/**
 * What the panel of a Reference Grade container knows of its grade, for the session (`docs/35` §8, AG-10): the last step, the rounds, the round that is
 * showing live inside, and how the grade ended. Nothing here is saved (rule 4): it is dropped with the session, and the core keeps the rounds
 * itself (`grade_rounds`), so a panel that opens later asks for them again.
 *
 * The reducers are pure; the store calls them from the grade events (`AppStore`'s `onGradeProgress`, `onGradeRound`, `onGradeEnded`).
 */
import type { AutoProvider, GradeEnded, GradeProgress, GradeRoundEvent, GradeRoundInfo, NodeId, PhotoId, ResolvedSettings, SettingsPatch } from "../api/types";
import { say } from "./gradeCopy";
import { applyPatch } from "./settingsGraph";

/** The round that is showing live inside the container while the grade runs (`docs/35` §4.3): never applied, never an undo step. */
export interface LiveRound {
  /** The container as one patch from what the photo holds, with the round's inner graph, notes and summary in it. */
  patch: SettingsPatch;
  /** The look the round says. */
  summary: string;
}

/** How the last grade ended, for the Grade tab. */
export interface GradeOutcome {
  end: GradeEnded["end"];
  /** The core's sentence: "Graded in 4 rounds", "Stopped after 6 rounds", the error with the round kept. */
  message: string;
  keptRound: number | null;
}

/** One container's panel state. */
export interface GradePanelState {
  /** The last step of the running grade (the stage, the round, the agent's last sentence); null when no grade runs. */
  progress: GradeProgress | null;
  /** The rounds of the last grade, oldest first. */
  rounds: readonly GradeRoundInfo[];
  /** The latest round of the running grade, for the inside; null when no grade runs or no round has got through. */
  live: LiveRound | null;
  /** How the last grade ended; null before one, and while another runs. */
  outcome: GradeOutcome | null;
  /** The sentence for a small model (§7.4), once one has answered. */
  notice: string | null;
  /** The sentence of a grade that could not start (no reference, the program is not signed in); null otherwise. */
  refusal: string | null;
  /** The program the last grade was asked of. */
  provider: AutoProvider | null;
}

/** A panel with nothing in it. */
export const EMPTY_PANEL: GradePanelState = { progress: null, rounds: [], live: null, outcome: null, notice: null, refusal: null, provider: null };

/** The key of a container's panel state: the photo and the node. */
export const panelKey = (photo: PhotoId, node: NodeId): string => `${photo}:${String(node)}`;

/** A grade starts: what the last one left is dropped, the rounds of the old grade stay until the structure pass replaces them. */
export function started(panel: GradePanelState, provider: AutoProvider): GradePanelState {
  return { ...EMPTY_PANEL, rounds: panel.rounds, provider };
}

/** A step: the line, the stage and the agent's last sentence; the notice of a small model rides along. */
export function progressed(panel: GradePanelState, e: GradeProgress): GradePanelState {
  return { ...panel, progress: e, notice: e.notice ?? panel.notice, refusal: null, outcome: null };
}

/** A round got through: its entry joins the history (the structure pass starts it over), and its graph is what shows inside. */
export function roundDone(panel: GradePanelState, e: GradeRoundEvent): GradePanelState {
  const kept = e.entry.round === 0 ? [] : panel.rounds.filter((r) => r.round !== e.entry.round);
  const rounds = [...kept, e.entry];
  return { ...panel, rounds, live: e.patch ? { patch: e.patch, summary: e.summary } : panel.live };
}

/** The grade is over: the live round goes (the end's patch is applied by the store), and the outcome and the notice are kept. */
export function ended(panel: GradePanelState, e: GradeEnded): GradePanelState {
  return {
    ...panel,
    progress: null,
    live: null,
    outcome: { end: e.end, message: e.message, keptRound: e.kept_round },
    notice: e.notice ?? panel.notice,
  };
}

/** The history as the core now holds it (which round is in use moved). */
export function withRounds(panel: GradePanelState, rounds: readonly GradeRoundInfo[]): GradePanelState {
  return { ...panel, rounds };
}

/** The bold line while a grade runs: "Round 3 of 6", or "Reading the look" for the structure pass. */
export const roundLine = (progress: Pick<GradeProgress, "round" | "of">): string =>
  progress.round === 0 ? say("grade.round0") : say("grade.round", { round: progress.round, of: progress.of });

/** The stage while a grade runs: "Preparing", "Asking Claude Code", "Rendering", "Measuring". */
export const stageText = (stage: GradeProgress["stage"], toolName: string): string =>
  stage === "asking" ? say("grade.stage.asking", { tool: toolName }) : say(`grade.stage.${stage}` as const);

/** The title of a round in the Rounds tab: "Structure" for round 0, else "Round n". */
export const roundTitle = (round: number): string => (round === 0 ? say("rounds.structure") : say("rounds.round", { n: round }));

let lastShown: { rs: ResolvedSettings; photo: PhotoId; panels: Readonly<Record<string, GradePanelState>>; out: ResolvedSettings } | null = null;

/**
 * The photo's settings as the screen shows them while a grade runs: each container with a live round (`docs/35` §4.3) has that round's inner graph, notes and
 * summary folded in. The store's own settings are never touched, so nothing is an undo step and the end's patch lands on what the photo really holds.
 * The same object comes back while nothing changed, so a view can compare it with the one it drew.
 */
export function withLive(rs: ResolvedSettings | null, photo: PhotoId | null, panels: Readonly<Record<string, GradePanelState>>): ResolvedSettings | null {
  if (!rs || photo === null) return rs;
  if (lastShown && lastShown.rs === rs && lastShown.photo === photo && lastShown.panels === panels) return lastShown.out;
  let settings = rs.settings;
  for (const [key, panel] of Object.entries(panels)) {
    if (panel.live && key.startsWith(`${photo}:`)) settings = applyPatch(settings, panel.live.patch);
  }
  const out = settings === rs.settings ? rs : { ...rs, settings };
  lastShown = { rs, photo, panels, out };
  return out;
}
