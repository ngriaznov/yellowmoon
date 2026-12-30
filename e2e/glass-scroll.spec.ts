import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { openApp, openPhotos } from "./helpers/app";

// A glass surface that scrolls must be no larger inside than it is: the rim (`.glass-liquid::before`, 1 px outside the box) made it
// 1 px too large on each axis, so an engine that always shows scroll bars (WebKitGTK; a Mac used with a mouse) drew two of them.

async function photos(page: Page): Promise<void> {
  await openApp(page, { mockCurrent: 3, mockPicked: "2,3,4", mockPresets: 2 });
  await openPhotos(page);
}

/** How far the inside is larger than the box, across and down, and whether the rim is drawn. */
const spare = (surface: Locator) =>
  surface.evaluate((el) => ({
    across: el.scrollWidth - el.clientWidth,
    down: el.scrollHeight - el.clientHeight,
    scrolls: getComputedStyle(el).overflowY,
  }));

const fits = { across: 0, down: 0, scrolls: "auto" };

async function savePreset(page: Page): Promise<Locator> {
  await page.getByRole("button", { name: "Save…", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Save preset" });
  await expect(dialog).toBeVisible();
  return dialog;
}

test.describe("glass surfaces that scroll", () => {
  test("a dialog that fits has nothing to scroll", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 1100 });
    await photos(page);
    const dialog = await savePreset(page);
    expect(await spare(dialog)).toEqual(fits);
  });

  test("a dialog too long for its window still scrolls to its last control", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 420 });
    await photos(page);
    const dialog = await savePreset(page);
    const last = dialog.getByRole("checkbox", { name: "Nodes" });
    await expect(last).not.toBeInViewport();
    await dialog.locator("[data-slot=dialog-body]").hover();
    await page.mouse.wheel(0, 2000);
    await expect(last).toBeInViewport({ ratio: 1 });
    await expect(dialog.getByRole("button", { name: "Save", exact: true })).toBeInViewport({ ratio: 1 });
  });

  test("a menu, a select list and a popover that fit have nothing to scroll", async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 1100 });
    await photos(page);
    // A context menu.
    await page.getByRole("button", { name: / preset$/ }).first().click({ button: "right" });
    expect(await spare(page.getByRole("menu"))).toEqual(fits);
    await page.keyboard.press("Escape");
    // A dropdown menu.
    await page.keyboard.press("n");
    await page.getByRole("button", { name: "Add node" }).click();
    const menu = page.getByRole("menu", { name: "Add node" });
    expect(await spare(menu)).toEqual(fits);
    await menu.getByRole("menuitem", { name: /^Film/ }).click();
    // A popover: the film stocks.
    await page.getByRole("button", { name: /^Stock, / }).click();
    const popover = page.getByRole("dialog", { name: "Film stocks" });
    await expect(popover).toBeVisible();
    expect(await spare(popover)).toEqual(fits);
    await page.keyboard.press("Escape");
    // A select list: the list inside it is Radix's own scroller, the glass around it must have nothing to scroll.
    await page.keyboard.press("Meta+,");
    await page.getByRole("dialog", { name: "Preferences" }).getByRole("combobox").first().click();
    const list = page.locator("[data-slot=select-content]");
    await expect(list).toBeVisible();
    expect(await spare(list)).toMatchObject({ across: 0, down: 0 });
  });
});
