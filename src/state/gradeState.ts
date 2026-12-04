/**
 * What a Reference Grade container says about its grade (`docs/35` §2.4): the badge on its card and whether its inside is read only.
 *
 * The grade itself is AG-09 and AG-10. Until they land, the only state that comes from data is the container's own: it is *Graded* when it
 * holds the agent's summary and *Not graded* when it does not. The run the grade service is in is kept in one place, the store's
 * `gradeRuns` (`AppStore.setGradeRun`), so AG-10 has one call to make; the card, the panel and the read-only inside all read it here.
 */
import type { PhotoId } from "../api/types";
import { say } from "./gradeCopy";
import type { AgentGradeItem } from "./settingsGraph";

/** A grade that is running or that ended without being done. `Graded` is not a run: it is read from the node (`summary`). */
export type GradeRun =
  | { kind: "grading"; /** The round that is running, from 1. */ round: number; /** How many rounds there can be. */ of: number; /** What the service is doing (`Asking Claude Code`). */ stage?: string }
  | { kind: "stopped" }
  | { kind: "error" };

/** The runs of one photo, by container id. */
export type GradeRuns = Readonly<Record<number, GradeRun>>;

/** The state a card's badge shows. */
export type BadgeKind = "not_graded" | "grading" | "graded" | "stopped" | "error";

/** A card's badge: what it says and which state it is. */
export interface CardBadge {
  kind: BadgeKind;
  label: string;
}

/** What the controls inside a container say while it is grading (`docs/35` §4.3). */
export const GRADING_TEXT = say("inside.ro");

/** The badge of a container: its run when there is one, else *Graded* when it holds a summary and *Not graded* when it does not. */
export function cardBadge(node: Pick<AgentGradeItem, "summary">, run?: GradeRun): CardBadge {
  if (run?.kind === "grading") return { kind: "grading", label: say("badge.grading", { round: run.round, of: run.of }) };
  if (run?.kind === "stopped") return { kind: "stopped", label: say("badge.stopped") };
  if (run?.kind === "error") return { kind: "error", label: say("badge.error") };
  return (node.summary ?? "") === "" ? { kind: "not_graded", label: say("badge.not_graded") } : { kind: "graded", label: say("badge.graded") };
}

/** True while the grade runs: the inside of the container is read only. */
export const isGrading = (run: GradeRun | undefined): boolean => run?.kind === "grading";

/** The run of a container of a photo, from the store's table. */
export function runOf(runs: Readonly<Record<PhotoId, GradeRuns>>, photo: PhotoId | null, node: number): GradeRun | undefined {
  return photo === null ? undefined : runs[photo]?.[node];
}
