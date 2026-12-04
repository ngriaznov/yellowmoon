import { expect } from "@playwright/test";
import type { Page } from "@playwright/test";
import { configureMock, openApp, openPhotos } from "./app";

/** The photo the container specs open: DSC04204, id 4 (`mockCurrent: 3`). */
export const AGENT_MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;

const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });

/** The notes the agent wrote (`design/agent-grade/`): the drawing's names, the spec's examples. */
export const AGENT_NOTES = {
  1: "Warm the frame and lower its key to the reference's.",
  2: "Mute the greens and turn them a little yellow, as in the reference.",
  3: "Keep the face warm and a little lighter than the frame.",
} as const;

/** The summary of a graded container. */
export const AGENT_SUMMARY = "A warm, low-key look with crushed blacks and muted greens; faces kept warm.";

/**
 * Main, then a Reference Grade (2) holding three correctors (inner 1, 2, 3, in a line), then the Output; the container's own place is one unit
 * right of Main. `summary` empty makes it *Not graded*.
 */
export function containerGraph(options: { summary?: string; inner?: number; strength?: number } = {}) {
  const count = options.inner ?? 3;
  const names = ["Global look", "Greens", "People", "Grain", "Vignette"];
  const nodes: Record<string, unknown> = {};
  for (let i = 1; i <= count; i++) {
    nodes[String(i)] = {
      kind: "corrector",
      name: names[i - 1] ?? `Node ${i}`,
      pos: [i - 1, 0],
      ...(AGENT_NOTES[i as 1 | 2 | 3] ? { note: AGENT_NOTES[i as 1 | 2 | 3] } : {}),
      ...(i === 3 ? { masks: { items: [{ kind: "linear", enabled: true }] } } : {}),
    };
  }
  const links = [link("input", 1)];
  for (let i = 1; i < count; i++) links.push(link(i, i + 1));
  links.push(link(count, "output"));
  return {
    nodes: {
      "2": {
        kind: "agent_grade",
        name: "Reference Grade",
        pos: [1, 0],
        strength: options.strength ?? 1,
        ...(options.summary === undefined ? { summary: AGENT_SUMMARY } : options.summary === "" ? {} : { summary: options.summary }),
        ...(count > 0 ? { graph: { nodes, links } } : {}),
      },
    },
    links: [link("input", 1), link(1, 2), link(2, "output")],
  };
}

/** Opens the node view of DSC04204 with a Reference Grade (2), selected (a click on its card), and waits for its panel. */
export async function containerView(page: Page, options: Parameters<typeof containerGraph>[0] = {}): Promise<void> {
  await openApp(page, AGENT_MOCKUP);
  await configureMock(page, { initialSettings: { DSC04204: containerGraph(options) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Reference Grade/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Reference Grade/ })).toHaveAttribute("aria-pressed", "true");
}

/** The store the page runs on (`window.__yellowmoon.store`), for driving what the mock has no road for: a grade run. */
export async function setGradeRun(page: Page, photo: number, node: number, run: unknown): Promise<void> {
  await page.evaluate(([p, n, r]) => window.__yellowmoon!.store!.setGradeRun(p as number, n as number, r as never), [photo, node, run] as const);
}

/** The mock's settings of a photo (the page's own store holds the same). */
export async function settingsOf(page: Page, id = 4): Promise<{ nodes: { items: Array<Record<string, any>>; links: Array<Record<string, any>> } }> {
  return page.evaluate(async (photo) => (await window.__yellowmoon!.mockApi.getSettings(photo)).settings as never, id);
}

/** Goes inside the Reference Grade (2) with a double-click on its card, and waits for the view. */
export async function enterContainer(page: Page): Promise<void> {
  await page.getByRole("button", { name: /^Node 2, Reference Grade/ }).dblclick({ position: { x: 20, y: 60 } });
  await expect(page.getByRole("region", { name: /^Inside Reference Grade/ })).toBeVisible();
  await page.waitForTimeout(400);
}

/** The programs the panel specs run on: Claude Code is Auto's program and both questions were answered (the Reference Grade one only when `asked` is off). */
export const AGENT_PROGRAM = { mockProviders: "claude", mockAutoProvider: "claude", mockConsent: "claude", mockGradeConsent: "claude" } as const;

/**
 * The node view of DSC04204 on `options` of the mock (`mockGrade`, the providers), with a Reference Grade (2) selected when `graph` is given (`{ inner: 0, summary: "" }` is
 * an empty one), else the plain graph. The panel's states of `docs/35` §8 and AG-10's screenshots start here.
 */
export async function agentPanel(page: Page, options: Record<string, string | number>, graph?: Parameters<typeof containerGraph>[0]): Promise<void> {
  await openApp(page, { ...AGENT_MOCKUP, ...options });
  if (graph) await configureMock(page, { initialSettings: { DSC04204: containerGraph(graph) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  if (graph) {
    await page.getByRole("button", { name: /^Node 2, Reference Grade/ }).click();
    await expect(page.getByRole("button", { name: /^Node 2, Reference Grade/ })).toHaveAttribute("aria-pressed", "true");
  }
}

/** Chooses the mock's reference file (`harbour-dusk.jpg`) on the Grade tab. */
export async function chooseMockReference(page: Page): Promise<void> {
  const tools = page.getByRole("complementary", { name: "Tools" });
  await tools.getByRole("button", { name: "Choose reference…" }).click();
  await page.getByRole("menuitem", { name: "Image file…" }).click();
  await expect(page.getByTestId("reference-name")).toHaveText("harbour-dusk.jpg");
}

/** Presses Grade (or Grade again) in the panel. */
export async function pressGrade(page: Page): Promise<void> {
  await page.getByRole("complementary", { name: "Tools" }).getByRole("button", { name: /^Grade( again)?$/ }).click();
}
