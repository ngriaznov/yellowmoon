import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { pendingScreen } from "./helpers/compare";
import { REMOVAL_HOLE, REMOVAL_LIST, removalBrush, removalObject, removalSpot, removalView } from "./helpers/states";

// The reference pictures of the Object Removal node (`design/screenshots-c2/photos-object-removal-*.png`, OR-20), after the states of `design/object-removal/`. The
// photo is the mock's drawing and the mock draws no fix, so the pictures show the page: the panel, the marks on the photo and the menu. The owner looks at them before
// they are committed (docs/15, OR-20); until then each test only checks its state and takes the picture (`pendingScreen`).

const tools = (page: Page) => page.getByRole("complementary", { name: "Tools" });
const head = (page: Page) => tools(page).locator(".ym-nodehead__line");
const outlines = (page: Page) => page.locator("[data-removal-outline]");

/** Six specks on the sky of the mock's scene. */
const DUST = [[0.14, 0.12], [0.27, 0.22], [0.38, 0.09], [0.52, 0.18], [0.67, 0.11], [0.83, 0.2]].map(([x, y], i) => removalSpot(i + 1, [x!, y!], 0.004 + (i % 3) * 0.001));

test.describe("Object Removal", () => {
  test("the Add node menu with Object Removal (photos-object-removal-add-node.png)", async ({ page }) => {
    await removalView(page);
    await page.getByRole("button", { name: "Add node" }).click();
    // The pointer is moved there, not hovered: a hover scrolls the menu, which closes the tooltip.
    const item = (await page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Object Removal/ }).boundingBox())!;
    const pointer = { x: item.x + item.width / 2, y: item.y + item.height / 2 };
    await page.mouse.move(pointer.x, pointer.y);
    await expect(page.getByRole("tooltip")).toHaveText("The node goes right after Main, whatever is selected.");
    await pendingScreen(page, "photos-object-removal-add-node", { pointer });
  });

  test("a new node with the Spot tool's cursor (photos-object-removal-new.png)", async ({ page }) => {
    await removalView(page);
    await expect(head(page)).toHaveText("No removals");
    const cell = (await page.locator("[data-viewport]").boundingBox())!;
    const pointer = { x: cell.x + cell.width * 0.55, y: cell.y + cell.height * 0.3 };
    await page.mouse.move(pointer.x, pointer.y);
    await expect(page.locator("[data-removal-cursor]")).toBeVisible();
    await pendingScreen(page, "photos-object-removal-new", { pointer });
  });

  test("dust spots on a sky (photos-object-removal-dust.png)", async ({ page }) => {
    await removalView(page, { removals: DUST, select: 4, words: { 4: { source: [0.05, -0.02] } } });
    await expect(outlines(page)).toHaveCount(6);
    await expect(head(page)).toHaveText("6 removals");
    await pendingScreen(page, "photos-object-removal-dust");
  });

  test("a Heal with its source and the line to it (photos-object-removal-heal.png)", async ({ page }) => {
    await removalView(page, { removals: [removalSpot(1, [0.42, 0.72], 0.025, { method: "heal" })], words: { 1: { source: [0.14, -0.04] } } });
    await expect(page.locator("[data-removal-line]")).toHaveCount(1);
    await expect(page.locator("[data-removal-source]")).toHaveCount(1);
    await pendingScreen(page, "photos-object-removal-heal");
  });

  test("a brush stroke along a line (photos-object-removal-brush.png)", async ({ page }) => {
    await removalView(page, {
      removals: [removalBrush(1, [[0.12, 0.88], [0.3, 0.82], [0.5, 0.86], [0.72, 0.8]])],
      tool: "Brush",
      words: { 1: { source: [0.0, -0.05] } },
    });
    await expect(outlines(page)).toHaveCount(1);
    await expect(page.getByText("Removal · Brush")).toBeVisible();
    await pendingScreen(page, "photos-object-removal-brush");
  });

  test("an Object click and its outline (photos-object-removal-object.png)", async ({ page }) => {
    await removalView(page, { removals: [removalObject(1)], tool: "Click object", words: { 1: { resolved: "fill", hole: [REMOVAL_HOLE] } } });
    await expect(outlines(page)).toHaveCount(1);
    await expect(page.locator("[data-object-point]")).toHaveCount(1);
    await pendingScreen(page, "photos-object-removal-object");
  });

  test("a Fill (photos-object-removal-fill.png)", async ({ page }) => {
    await removalView(page, { removals: [removalSpot(1, [0.55, 0.62], 0.04, { method: "fill" })], words: { 1: { resolved: "fill" } } });
    await expect(tools(page)).toContainText("Filled from the rest of the photo.");
    await pendingScreen(page, "photos-object-removal-fill");
  });

  test("Show spots (photos-object-removal-show-spots.png)", async ({ page }) => {
    await removalView(page, { removals: DUST, select: 4 });
    await tools(page).getByRole("button", { name: "Show spots" }).click();
    await expect(page.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-mask-view/);
    await tools(page).getByRole("region", { name: "View" }).scrollIntoViewIfNeeded();
    await pendingScreen(page, "photos-object-removal-show-spots");
  });

  test("the head and a row while the removals are found (photos-object-removal-finding.png)", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST, progress: { done: 1, total: 2 }, words: { 3: { phase: "finding" }, 4: { phase: "finding" } } });
    await expect(head(page)).toHaveText("Finding… (3 of 4)");
    await pendingScreen(page, "photos-object-removal-finding");
  });

  test("a removal that can't be made (photos-object-removal-failed.png)", async ({ page }) => {
    await removalView(page, {
      removals: REMOVAL_LIST,
      words: { 4: { phase: "failed", reason: "too_big", message: "This area is too big to remove. Mark a smaller part, or remove it in pieces." } },
    });
    await expect(head(page)).toHaveText("Can't be made");
    await tools(page).getByRole("alert").scrollIntoViewIfNeeded();
    await expect(tools(page).getByRole("alert")).toBeInViewport({ ratio: 1 });
    await pendingScreen(page, "photos-object-removal-failed");
  });

  test("the list with several removals (photos-object-removal-list.png)", async ({ page }) => {
    await removalView(page, {
      removals: [...REMOVAL_LIST, removalSpot(5, [0.8, 0.3], 0.006, { enabled: false }), removalSpot(6, [0.34, 0.6], 0.005)],
      select: 2,
      words: { 2: { source: [0.08, 0.05] }, 3: { resolved: "heal" }, 4: { resolved: "fill", hole: [REMOVAL_HOLE] } },
    });
    await expect(head(page)).toHaveText("6 removals");
    await pendingScreen(page, "photos-object-removal-list");
  });
});
