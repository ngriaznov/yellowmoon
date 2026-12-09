import { expect, test } from "@playwright/test";
import { compareScreen } from "./helpers/compare";
import { relightView } from "./helpers/states";

// The reference pictures of the Relight node (`design/screenshots-c2/photos-relight-*.png`, RL-20), the states of `design/relight/`: the Relight tab of each type (Point
// with its handle and Reach ring, Spot with its target and the beam's outline), Show surface map and Show light, the head while the surface is made, and the Add node menu
// without the surface model. The owner looks at the pictures before they are committed (docs/15, RL-20); until then the pictures are not in the repository.

const tools = (page: import("@playwright/test").Page) => page.getByRole("complementary", { name: "Tools" });

test.describe("Relight", () => {
  test("Directional (photos-relight-directional.png)", async ({ page }) => {
    await relightView(page);
    await compareScreen(page, "photos-relight-directional");
  });

  test("Point with its handle and Reach ring (photos-relight-point.png)", async ({ page }) => {
    await relightView(page, { light: { type: "point", point: { position: [0.62, 0.4], height: 5, reach: 25 } } });
    await expect(page.getByRole("button", { name: /^Light position/ })).toBeVisible();
    await expect(page.locator("[data-light-reach]")).toHaveCount(1);
    await compareScreen(page, "photos-relight-point");
  });

  test("Spot with its target and the beam's cone (photos-relight-spot.png)", async ({ page }) => {
    await relightView(page, { light: { type: "spot", spot: { position: [0.25, 0.3], target: [0.6, 0.6] } } });
    await expect(page.getByRole("button", { name: /^Light target/ })).toBeVisible();
    await expect(page.locator("[data-light-cone]")).toHaveCount(1);
    await compareScreen(page, "photos-relight-spot");
  });

  test("Fill (photos-relight-fill.png)", async ({ page }) => {
    await relightView(page, { light: { type: "fill" } });
    await compareScreen(page, "photos-relight-fill");
  });

  test("Point with Pick position on (photos-relight-point-pick.png)", async ({ page }) => {
    await relightView(page, { light: { type: "point" }, picking: "position" });
    await expect(page.locator("[data-light-catch]")).toBeVisible();
    await compareScreen(page, "photos-relight-point-pick", { pointer: { x: 520, y: 330 } });
  });

  test("Show surface map (photos-relight-surface-map.png)", async ({ page }) => {
    await relightView(page);
    await tools(page).getByRole("button", { name: "Show surface map" }).click();
    await expect(page.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-mask-view/);
    await compareScreen(page, "photos-relight-surface-map");
  });

  test("Show light (photos-relight-show-light.png)", async ({ page }) => {
    await relightView(page);
    await tools(page).getByRole("button", { name: "Show light" }).click();
    await expect(page.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-mask-view/);
    await compareScreen(page, "photos-relight-show-light");
  });

  test("the head while the surface is made (photos-relight-finding.png)", async ({ page }) => {
    await relightView(page);
    await page.evaluate(() => window.__yellowmoon!.mockApi.emitEvent("surface_state", { photo_id: 4, phase: "finding", message: null } as never));
    await expect(tools(page).locator(".ym-nodehead__line")).toHaveText("Finding surfaces…");
    await compareScreen(page, "photos-relight-finding");
  });

  test("the head when the surface can't be made (photos-relight-failed.png)", async ({ page }) => {
    await relightView(page, { surface: "failed" });
    await expect(tools(page).locator(".ym-nodehead__line")).toHaveText("Can't be made");
    await compareScreen(page, "photos-relight-failed");
  });

  test("the Add node menu with Relight (photos-relight-add-node.png)", async ({ page }) => {
    await relightView(page);
    await page.getByRole("button", { name: "Add node" }).click();
    await expect(page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Relight/ })).toBeVisible();
    await page.waitForTimeout(500);
    await compareScreen(page, "photos-relight-add-node");
  });

  test("the Add node menu without the surface model: Relight off, with its sentence (photos-relight-add-node-off.png)", async ({ page }) => {
    await relightView(page, { query: { mockSurface: "missing" } });
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Relight/ });
    await expect(item).toHaveAttribute("aria-disabled", "true");
    await page.waitForTimeout(500);
    await compareScreen(page, "photos-relight-add-node-off");
  });
});
