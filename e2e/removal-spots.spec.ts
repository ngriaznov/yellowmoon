import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";

// Show spots (`docs/37` §2.6, OR-18) in a browser on the mock API: the View card's button and Threshold send the core `{ node, style: "spots", spots }`, the viewport shows
// the stand-in frame, and the view ends with Esc, the Before view and a mask view.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;
const picture = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const GRAPH = {
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: [] } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
};

const tools = (page: Page): Locator => page.getByRole("complementary", { name: "Tools" });

test("Show spots draws the spots view, takes the Threshold and ends with Esc and Before", async ({ page }) => {
  const problems = watchErrors(page);
  await openApp(page, { ...MOCKUP, mockRemoval: "ok" });
  await configureMock(page, { initialSettings: { DSC04204: GRAPH } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Object Removal/ }).click();
  const modes = (): Promise<unknown> => page.evaluate(() => window.__yellowmoon!.mockApi.viewport.maskView);
  const picture = async (): Promise<string> =>
    decodeURIComponent(((await page.locator(".ym-photo-cell__image").getAttribute("src")) ?? "").replace(/^data:image\/svg\+xml;charset=utf-8,/, ""));
  const view = tools(page).getByRole("region", { name: "View" });
  const button = view.getByRole("button", { name: "Show spots" });
  await button.click();
  await expect(button).toHaveAttribute("aria-pressed", "true");
  await expect.poll(modes).toEqual({ node: 2, style: "spots", spots: 50 });
  await expect.poll(picture).toContain('data-mask-view="spots"');
  // The Threshold goes to the core with the view.
  const slider = view.getByRole("slider", { name: "Threshold" });
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await expect.poll(async () => ((await modes()) as { spots?: number } | null)?.spots).toBeGreaterThan(50);
  // Esc ends it.
  await page.keyboard.press("Escape");
  await expect(button).toHaveAttribute("aria-pressed", "false");
  await expect.poll(picture).not.toContain('data-mask-view="spots"');
  expect(await modes()).toBeNull();
  // The Before view ends it too.
  await button.click();
  await expect.poll(picture).toContain('data-mask-view="spots"');
  await page.getByRole("button", { name: "Before", exact: true }).click();
  await expect(button).toHaveAttribute("aria-pressed", "false");
  expect(problems).toEqual([]);
});
