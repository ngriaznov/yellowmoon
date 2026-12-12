import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";

// The Object Removal node's wire to the core (`docs/37` §3.3, milestone OR, OR-06b) in a browser on the mock API: the mock's removal worker says every removal is finding,
// then one analysis at a time ("Finding… (n of m)"), then ready; a hole too big is "Can't be made" with the core's sentence; a failure of the picture offers Try again.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;

const picture = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const spotRow = (id: number, center: [number, number], radius = 0.004) => ({
  id,
  select: { kind: "spot", center, radius, grow: 0 },
  method: "auto",
  source: { mode: "auto" },
  variant: 0,
  edge: 30,
  enabled: true,
});
const REMOVAL_GRAPH = (removals: unknown[]) => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

const tools = (page: Page): Locator => page.getByRole("complementary", { name: "Tools" });
const head = (page: Page): Locator => tools(page).locator(".ym-nodehead");
const card = (page: Page, name: string): Locator => tools(page).getByRole("region", { name });
const rowSub = (page: Page, id: number): Locator => card(page, "Removals").locator(`[data-id="${id}"] .ym-mask-row__sub`);

/**
 * Opens the photo with an empty Object Removal node selected, slows the mock down (1.2 s for each analysis, so that a poll sees each step) and then gives the
 * node its removals as the page does: one patch, which makes the worker's pass.
 */
async function removalView(page: Page, removals: unknown[], query: Record<string, string | number> = {}): Promise<void> {
  await openApp(page, { ...MOCKUP, mockRemoval: "ok", ...query });
  await configureMock(page, { initialSettings: { DSC04204: REMOVAL_GRAPH([]) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Object Removal/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Object Removal/ })).toHaveAttribute("aria-pressed", "true");
  await configureMock(page, { speed: 0.25 });
  await page.evaluate(
    async (rows) => {
      const { mockApi } = window.__yellowmoon!;
      const w = window as unknown as { __states: unknown[] };
      w.__states = [];
      await mockApi.on("removal_state", (e) => void w.__states.push(e));
      const state = await mockApi.sessionState();
      const photo = state.photos[state.current_index ?? 0]!.id;
      // The page's own store (the hook's type lists only what the tests drive by hand): one patch, as the page sends it.
      const store = window.__yellowmoon!.store as unknown as { update(patch: unknown, undoable: boolean, photo: number): Promise<void> };
      await store.update({ nodes: { "2": { removals: { add: rows } } } }, true, photo);
    },
    removals,
  );
}

test.describe("the removal worker on the mock", () => {
  test("a removal goes finding, then the head counts the analyses, then it is ready", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page, [spotRow(1, [0.2, 0.3]), spotRow(2, [0.5, 0.5]), spotRow(3, [0.7, 0.4])]);
    await expect(head(page)).toContainText("Finding… (1 of 3)");
    await expect(rowSub(page, 3)).toHaveText("Heal · Finding…");
    await expect(head(page)).toContainText("Finding… (2 of 3)");
    // The first analysis is in by then: its row has no state any more.
    await expect(rowSub(page, 1)).toHaveText("Heal");
    await expect(head(page)).toContainText("3 removals");
    await expect(rowSub(page, 3)).toHaveText("Heal");
    // The core's word is kept for the page to draw: each Heal's source.
    const heard = await page.evaluate(() => (window as unknown as { __states: Array<{ nodes: Array<{ removals: Array<{ id: number; source: unknown }> }> }> }).__states);
    const rows = heard[heard.length - 1]!.nodes[0]!.removals;
    expect(Object.fromEntries(rows.map((r) => [r.id, r.source]))).toEqual({ 1: [0.04, -0.03], 2: [0.04, -0.03], 3: [0.04, -0.03] });
    expect(problems).toEqual([]);
  });

  test("a hole that is too big is Can't be made with the core's sentence, and the others are made", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page, [spotRow(1, [0.2, 0.3]), spotRow(2, [0.5, 0.5], 0.1)]);
    await expect(head(page)).toContainText("Finding…");
    await expect(head(page)).toContainText("Can't be made");
    // The last removal is the selected one.
    await expect(card(page, "Selected removal").getByRole("alert")).toContainText("This area is too big to remove. Mark a smaller part, or remove it in pieces.");
    await expect(rowSub(page, 2)).toHaveText("Fill · Can't be made");
    await expect(rowSub(page, 1)).toHaveText("Heal");
    // The reason is the selection's: there is nothing to try again.
    await expect(card(page, "Selected removal").getByRole("button", { name: "Try again" })).toHaveCount(0);
    expect(problems).toEqual([]);
  });

  test("a failure of the picture says so, and Try again makes the removal", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page, [spotRow(1, [0.2, 0.3])], { mockRemoval: "fail" });
    await expect(head(page)).toContainText("Can't be made");
    await expect(card(page, "Selected removal").getByRole("alert")).toContainText("The picture for this removal could not be read. Try again.");
    await card(page, "Selected removal").getByRole("button", { name: "Try again" }).click();
    await expect(head(page)).toContainText("Finding…");
    await expect(head(page)).toContainText("1 removal");
    await expect(card(page, "Selected removal").getByRole("alert")).toHaveCount(0);
    expect(problems).toEqual([]);
  });
});
