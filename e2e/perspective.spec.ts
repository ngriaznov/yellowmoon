import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { openApp, openPhotos } from "./helpers/app";

// The Perspective card of Crop mode and its lines (docs/40), against the mocked core.

const panel = (page: Page) => page.getByRole("complementary", { name: "Crop" });
const value = (page: Page, name: string) => page.getByRole("textbox", { name: `${name} value` });
const drawButton = (page: Page) => panel(page).getByRole("button", { name: /Draw lines/ });

async function inCrop(page: Page): Promise<void> {
  await openApp(page);
  await openPhotos(page);
  await page.keyboard.press("c");
  await expect(panel(page).getByRole("region", { name: "Perspective" })).toBeVisible();
}

/** A drag over the photo, in fractions of the picture as the crop shows it. */
async function line(page: Page, from: [number, number], to: [number, number], release = true): Promise<void> {
  const box = (await page.locator(".ym-crop__image").boundingBox())!;
  const at = ([x, y]: [number, number]) => [box.x + x * box.width, box.y + y * box.height] as const;
  await page.mouse.move(...at(from));
  await page.mouse.down();
  await page.mouse.move(...at(to), { steps: 8 });
  if (release) await page.mouse.up();
}

const LEFT = [
  [0.3, 0.15],
  [0.25, 0.85],
] as const;
const RIGHT = [
  [0.7, 0.15],
  [0.75, 0.85],
] as const;
const ends = (page: Page) => page.locator(".ym-line__button[data-end]");

async function twoLines(page: Page): Promise<void> {
  await drawButton(page).click();
  await line(page, [...LEFT[0]], [...LEFT[1]]);
  await expect(ends(page)).toHaveCount(2);
  await line(page, [...RIGHT[0]], [...RIGHT[1]]);
  await expect(ends(page)).toHaveCount(4);
  await expect(value(page, "Vertical")).not.toHaveValue("0°");
}

test("two upright lines set Vertical and the photo and frame follow", async ({ page }) => {
  await inCrop(page);
  const before = await page.locator(".ym-photo-cell__image").getAttribute("src");
  await twoLines(page);
  expect(await page.locator(".ym-photo-cell__image").getAttribute("src")).not.toBe(before);
  const image = (await page.locator(".ym-crop__image").boundingBox())!;
  const frame = (await page.getByRole("group", { name: "Crop frame" }).boundingBox())!;
  expect(frame.width).toBeLessThan(image.width - 10);
  // A third line of a kind replaces the older one.
  await line(page, [0.5, 0.15], [0.51, 0.85]);
  await expect(ends(page)).toHaveCount(4);
});

test("the magnifier shows the photo while a line is drawn", async ({ page }) => {
  await inCrop(page);
  await drawButton(page).click();
  await line(page, [0.6, 0.3], [0.62, 0.7], false);
  await expect(page.locator(".ym-lens img")).toBeVisible();
  await expect(page.locator(".ym-lens")).toHaveCSS("width", "168px");
  await page.mouse.up();
  await expect(page.locator(".ym-lens")).toHaveCount(0);
});

test("lines that cross are refused and then go", async ({ page }) => {
  await inCrop(page);
  await drawButton(page).click();
  await line(page, [...LEFT[0]], [...LEFT[1]]);
  await line(page, [0.15, 0.2], [0.45, 0.8]);
  await expect(panel(page).getByText("These two lines cross. Draw them along edges that run the same way.")).toBeVisible();
  await expect(page.locator(".ym-line__cross")).toHaveCount(1);
  await expect(page.locator(".ym-line[data-refused]")).toHaveCount(0, { timeout: 10_000 });
  await expect(ends(page)).toHaveCount(2);
});

test("K, Delete, the arrow keys and Esc twice", async ({ page }) => {
  await inCrop(page);
  await page.keyboard.press("k");
  await expect(drawButton(page)).toHaveAttribute("aria-pressed", "true");
  await line(page, [...LEFT[0]], [...LEFT[1]]);
  await line(page, [...RIGHT[0]], [...RIGHT[1]]);
  await expect(ends(page)).toHaveCount(4);
  const was = await value(page, "Vertical").inputValue();
  const end = page.getByRole("button", { name: "Vertical line 2, bottom end" });
  await end.focus();
  await page.keyboard.press("Shift+ArrowRight");
  await page.keyboard.press("Shift+ArrowRight");
  await expect(value(page, "Vertical")).not.toHaveValue(was);
  await page.keyboard.press("Delete");
  await expect(ends(page)).toHaveCount(2);
  await page.keyboard.press("Escape");
  await expect(drawButton(page)).toHaveAttribute("aria-pressed", "false");
  await expect(drawButton(page)).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("complementary", { name: "Tools" })).toBeVisible();
});

test("Reset, Rotate, Auto crop, and a reopen with Cancel", async ({ page }) => {
  await inCrop(page);
  await twoLines(page);
  const vertical = await value(page, "Vertical").inputValue();
  await panel(page).getByRole("button", { name: /^Done/ }).click();
  await page.keyboard.press("c");
  await expect(value(page, "Vertical")).toHaveValue(vertical);
  await panel(page).getByRole("button", { name: "Rotate 90°" }).click();
  await expect(value(page, "Horizontal")).not.toHaveValue("0°");
  await panel(page).getByRole("button", { name: "Auto crop" }).click();
  await expect(panel(page).getByRole("status")).toContainText(/Cropped|No better frame/);
  await expect(value(page, "Horizontal")).not.toHaveValue("0°");
  await panel(page).getByRole("button", { name: "Reset perspective" }).click();
  await expect(value(page, "Horizontal")).toHaveValue("0°");
  await panel(page).getByRole("button", { name: /^Cancel/ }).click();
  await page.keyboard.press("c");
  await expect(value(page, "Vertical")).toHaveValue(vertical);
});

for (const size of [
  { name: "a small window", width: 1180, height: 760 },
  { name: "a tall window", width: 1200, height: 1300 },
]) {
  test(`in ${size.name} the card is reached and lines can be drawn`, async ({ page }) => {
    await page.setViewportSize(size);
    await inCrop(page);
    await panel(page).getByRole("slider", { name: "Aspect" }).last().scrollIntoViewIfNeeded();
    await expect(panel(page).getByRole("button", { name: /^Done/ })).toBeInViewport();
    await twoLines(page);
  });
}
