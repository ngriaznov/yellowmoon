import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { openApp, openPhotos, watchErrors } from "./helpers/app";

// The filmstrip's row stops at --filmstrip-max-h (172 px); a window that is tall for its width gives the rest to the photo cell
// (`docs/11` §Photos).

/** Width, height, the cell's height and the strip row's height. The first six are common windows: their numbers are those from before
 * the row had a maximum. */
const SIZES = [
  [1180, 760, 520, 165],
  [1440, 900, 693.33, 131.67],
  [1470, 956, 713.33, 167.67],
  [1512, 982, 741.33, 165.67],
  [1728, 1117, 885.33, 156.67],
  [1920, 1175, 976, 124],
  [1180, 900, 653, 172],
  [1180, 1040, 793, 172],
  [1280, 1024, 777, 172],
  [1280, 1415, 1168, 172],
] as const;

async function photos(page: Page): Promise<void> {
  await openApp(page, { mockCurrent: 3, mockPicked: "2,3,4" });
  await openPhotos(page);
}

const box = async (page: Page, selector: string) => (await page.locator(selector).first().boundingBox())!;

/** A difference of at most a tenth of a pixel. */
const near = (value: number, expected: number) => expect(Math.abs(value - expected), `${value} is not ${expected}`).toBeLessThan(0.1);

async function check(page: Page, [width, height, cellH, stripH]: (typeof SIZES)[number]): Promise<void> {
  await page.setViewportSize({ width, height });
  const header = await box(page, ".ym-header");
  const cell = await box(page, "[data-viewport]");
  const strip = await box(page, ".ym-filmstrip");
  const thumb = await box(page, ".ym-filmstrip__thumb");
  near(header.height, 75);
  near(cell.y, header.y + header.height);
  near(strip.y, cell.y + cell.height);
  near(strip.y + strip.height, height);
  near(cell.height, cellH);
  near(strip.height, stripH);
  // As wide as before the maximum: 3:2 of what the shortest strip leaves, or the whole column.
  near(cell.width, Math.min(width - 400, (height - 199) * 1.5));
  // The thumbnail is the row less its rim and the 24 px inset above and below.
  near(thumb.height, stripH - 49);
  near(thumb.width, thumb.height * 1.5);
  // The aurora's cut-out is the cell.
  const mask = await page.evaluate(() => ["--cell-x", "--cell-y", "--cell-w", "--cell-h"].map((n) => parseFloat(document.documentElement.style.getPropertyValue(n))));
  [cell.x, cell.y, cell.width, cell.height].forEach((value, i) => near(mask[i]!, value));
}

test.describe("the filmstrip's maximum height", () => {
  for (const panel of ["tools", "export"] as const) {
    test(`holds at every window size, with the ${panel} panel`, async ({ page }) => {
      const problems = watchErrors(page);
      await photos(page);
      if (panel === "export") {
        await page.keyboard.press("Meta+e");
        await expect(page.locator('[data-panel="export"]')).toBeVisible();
      }
      for (const size of SIZES) {
        await test.step(`${size[0]} × ${size[1]}`, () => expect(() => check(page, size)).toPass({ timeout: 5_000 }));
      }
      expect(problems).toEqual([]);
    });
  }

  test("keeps the crop frame on the picture in a cell taller than 3:2", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 1415 });
    await photos(page);
    await page.getByRole("button", { name: "Crop", exact: true }).click();
    const picture = page.locator(".ym-crop__image");
    for (const turned of [false, true]) {
      if (turned) await page.getByRole("button", { name: "Rotate 90°" }).click();
      await expect(async () => {
        const cell = await box(page, "[data-viewport]");
        const found = (await picture.boundingBox())!;
        // The photo contained in the cell: 3:2 lies across it, 2:3 (turned) fills its height less than its width.
        const aspect = turned ? 2 / 3 : 3 / 2;
        const width = Math.min(cell.width, cell.height * aspect);
        near(found.width, width);
        near(found.height, width / aspect);
        near(found.x, cell.x + (cell.width - width) / 2);
        near(found.y, cell.y + (cell.height - width / aspect) / 2);
      }).toPass({ timeout: 5_000 });
    }
  });
});
