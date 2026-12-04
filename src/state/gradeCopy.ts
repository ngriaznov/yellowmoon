/**
 * Every sentence of Reference Grade in one table (`docs/35` §8.4, AG-10): the panel, the consent dialog, the card's badges and counts, the Add node
 * entry, the notices and the errors. A key is `where.what`; a sentence with a `{name}` in it is filled by {@link say}. `docs/35` §8.4 holds the same table
 * and a test (`gradeCopy.node.test.ts`) fails when the two differ, so a sentence changes in both places.
 *
 * Three groups. `COPY` is what the page says itself. `CORE_COPY` is what the core says and the page only shows (`GradeEnded.message`,
 * the notice of a small model, the errors of a refused start): the page never writes those, the mock repeats them, and they are listed here so the
 * table is whole. `ELSEWHERE` names the sentences that other files already hold (the breadcrumb, the screen reader's region, Ungroup): a test checks
 * that each is still there.
 *
 * No imports: `components/tabs.ts` reads its tab labels from here.
 */

/** What the page says itself, by key. */
export const COPY = {
  // The Add node menu (§2.5).
  "add.name": "Reference Grade",
  "add.item": "Match a reference picture with Claude Code or Antigravity.",
  "add.item.off": "Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.",
  // The tabs of the panel (§8).
  "tab.grade": "Grade",
  "tab.rounds": "Rounds",
  "tab.nodes": "Nodes",
  // The card (§2.4): its count and its badge. The panel's head says the count too.
  "count.empty": "Empty",
  "count.one": "{n} node",
  "count.many": "{n} nodes",
  "badge.not_graded": "Not graded",
  "badge.grading": "Grading · {round} of {of}",
  "badge.graded": "Graded",
  "badge.stopped": "Stopped",
  "badge.error": "Error",
  // The Grade tab (§8.1).
  "ref.title": "Reference",
  "ref.none": "No reference",
  "ref.choose": "Choose reference…",
  "ref.menu.file": "Image file…",
  "ref.menu.photo": "Photo in the strip",
  "ref.clear": "Clear",
  "grade.title": "Grade",
  "grade.button": "Grade",
  "grade.again": "Grade again",
  "grade.again.menu": "Start over",
  "grade.hint.none": "Choose a picture to match.",
  "grade.hint.ready": "Press Grade to match the photo to this picture.",
  "grade.hint.provider": "Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.",
  "grade.round": "Round {round} of {of}",
  "grade.round0": "Reading the look",
  "grade.stage.preparing": "Preparing",
  "grade.stage.asking": "Asking {tool}",
  "grade.stage.rendering": "Rendering",
  "grade.stage.measuring": "Measuring",
  "grade.cancel": "Cancel (Esc)",
  "grade.strength": "Strength",
  "grade.show": "Show nodes",
  // The Rounds tab (§8.2).
  "rounds.title": "Rounds",
  "rounds.hint": "this session",
  "rounds.empty": "Rounds appear here while Reference Grade works.",
  "rounds.round": "Round {n}",
  "rounds.structure": "Structure",
  "rounds.use": "Use this round",
  "rounds.inuse": "In use",
  "rounds.note": "Rounds are kept until you close this photo.",
  // The Nodes tab (§8.3).
  "nodes.title": "Nodes",
  "nodes.hint": "in the order they run",
  "nodes.empty": "Nothing inside yet. Choose a reference and press Grade.",
  "nodes.film": "Film",
  "nodes.row.aria": "Show node {chip} {name} inside Reference Grade",
  // While the grade runs (§4.3).
  "inside.ro": "Grading… Cancel to edit.",
  // The consent dialog (§7.5), with its program's names. `{tool}` is Claude Code or Antigravity.
  "consent.title": "Grade with {tool}?",
  "consent.body.claude":
    "Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Claude Code sends them to Anthropic, or to the service it is set up to use, with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run.",
  "consent.body.agy":
    "Reference Grade sends Antigravity the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Antigravity sends them to Google with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run.",
  "consent.cancel": "Cancel",
  "consent.agree": "Grade with {tool}",
} as const;

/** A key of {@link COPY}. */
export type CopyKey = keyof typeof COPY;

/** What the core says and the page shows as it is (§5.4, §5.5, §7.4; `docs/35` §16 decision 59). The page never writes these. */
export const CORE_COPY = {
  "end.done": "Graded in {n} rounds",
  "end.done.one": "Graded in 1 round",
  "end.cap.rounds": "Stopped after 6 rounds",
  "end.cap.time": "Stopped after 20 minutes",
  "end.cancel": "Cancelled. Your grade is at round {n}.",
  "end.cancel.structure": "Cancelled. Your grade is at the structure pass.",
  "end.cancel.none": "Cancelled. Nothing was changed.",
  "end.error": "Claude Code reported a rate limit. Your grade is back to round 3.",
  "end.error.none": "Claude Code reported a rate limit. Your nodes are as they were before the grade.",
  "model.small": "Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code.",
  "start.reference": "Choose a reference picture first.",
  "start.busy": "This node is already being graded.",
} as const;

/** Sentences that other files already hold, by key: the file that holds each. A test reads the file and finds the text. */
export const ELSEWHERE: Readonly<Record<string, { text: string; file: string }>> = {
  "inside.crumb": { text: "Graph path", file: "src/screens/nodes/Breadcrumb.tsx" },
  "inside.region": { text: "Inside ${scope.name}, ${scope.count}", file: "src/screens/nodes/GraphArea.tsx" },
  "inside.in": { text: "In", file: "src/screens/nodes/NodeMarker.tsx" },
  "more.ungroup": { text: "Ungroup nodes", file: "src/screens/nodes/NodeMoreMenu.tsx" },
  "inside.nesting": { text: "A Reference Grade can't hold another Reference Grade.", file: "src/state/scope.ts" },
  "add.inner.room": { text: "A Reference Grade can hold up to 32 nodes.", file: "src/state/graphOps.ts" },
};

/** Fills the `{name}` places of a sentence. */
export function fill(template: string, vars: Readonly<Record<string, string | number>> = {}): string {
  return template.replace(/\{(\w+)\}/g, (_, name: string) => String(vars[name] ?? `{${name}}`));
}

/** A sentence of {@link COPY}, its `{name}` places filled. */
export function say(key: CopyKey, vars?: Readonly<Record<string, string | number>>): string {
  return fill(COPY[key], vars);
}
