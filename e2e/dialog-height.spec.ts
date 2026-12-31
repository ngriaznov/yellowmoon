import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { dropFiles, openApp, openPhotos } from "./helpers/app";
import { STATES } from "./helpers/states";

// Every dialog in the smallest window the app can have (`src-tauri/tauri.conf.json`: 1180 x 760) and in the default one. A dialog
// taller than its window keeps its title and its buttons in view and scrolls its body (`docs/11`); it used to scroll as a whole,
// and the wheel over the body moved nothing.

const state = (name: string) => async (page: Page): Promise<void> => {
  const found = STATES.find(([n]) => n === name);
  if (!found) throw new Error(`there is no page state called ${name}`);
  await found[1](page);
};

async function presets(page: Page): Promise<void> {
  await openApp(page, { mockCurrent: 3, mockPicked: "2,3,4", mockPresets: 3 });
  await openPhotos(page);
}

const fromTile = (item: string) => async (page: Page): Promise<void> => {
  await presets(page);
  await page.getByRole("button", { name: "Warm evening preset" }).click({ button: "right" });
  await page.getByRole("menuitem", { name: item }).click();
};

/** Every dialog of the app, by its name, with how to open it. */
const DIALOGS: ReadonlyArray<readonly [string, (page: Page) => Promise<void>]> = [
  ["Preferences", state("20-dialog-preferences")],
  ["Preferences with Apple's Auto", state("34-dialog-preferences-apple-auto")],
  ["Preferences with Apple's instructions open", state("35-dialog-preferences-apple-instructions")],
  ["the consent to send photos", state("41-dialog-consent")],
  ["Import LUTs and look files", state("21-dialog-import-cube")],
  ["About", state("22-dialog-about")],
  ["an export is running", state("23-dialog-close-session")],
  ["Save preset", state("86-dialog-save-preset")],
  ["replace a preset on saving", state("87-dialog-replace-preset")],
  ["save the album", state("89-dialog-album-question")],
  ["the consent to Grade", state("112-agent-consent")],
  ["Rename preset", fromTile("Rename…")],
  ["update a preset", fromTile("Update from This Photo")],
  [
    "replace a preset on import",
    async (page) => {
      await presets(page);
      await dropFiles(page, ["Warm evening.ympreset"]);
    },
  ],
];

for (const [width, height] of [
  [1180, 760],
  [1440, 900],
] as const) {
  test.describe(`dialogs in a ${width} x ${height} window`, () => {
    test.use({ viewport: { width, height } });
    for (const [name, open] of DIALOGS) {
      test(`${name}: the title and the buttons are in view, and the body scrolls`, async ({ page }) => {
        await open(page);
        // The consent questions lie over another dialog, which is inert then: the one on top is the last.
        const dialog = page.locator("[data-slot=dialog-content]").last();
        await expect(dialog.getByRole("heading").first()).toBeInViewport({ ratio: 1 });
        const last = dialog.locator("[data-slot=dialog-footer] button").last();
        await expect(last).toBeInViewport({ ratio: 1 });
        // Only the body scrolls, and the wheel over it reaches its end.
        const body = dialog.locator("[data-slot=dialog-body]");
        expect(await dialog.evaluate((el) => el.scrollHeight - el.clientHeight)).toBe(0);
        const rest = () => body.evaluate((el) => el.scrollHeight - el.clientHeight - el.scrollTop);
        const long = (await rest()) > 1;
        await expect.poll(async () => (await line(body)) !== "none").toBe(long);
        if (long) {
          // In the body's side margin: a text field under the pointer keeps the wheel to itself (`global.css`).
          await body.hover({ position: { x: 8, y: 40 } });
          await page.mouse.wheel(0, 4000);
          await expect.poll(rest).toBeLessThan(1);
          await expect(last).toBeInViewport({ ratio: 1 });
          await expect.poll(() => line(body)).toBe("none");
        }
      });
    }
  });
}

test("the keyboard's focus scrolls a long body, under a title and buttons that stay", async ({ page }) => {
  await page.setViewportSize({ width: 1180, height: 760 });
  await state("86-dialog-save-preset")(page);
  const dialog = page.getByRole("dialog", { name: "Save preset" });
  const last = dialog.getByRole("checkbox", { name: "Nodes" });
  await dialog.getByRole("textbox", { name: "Name" }).focus();
  for (let i = 0; i < 8; i++) await page.keyboard.press("Tab");
  await expect(last).toBeFocused();
  await expect(last).toBeInViewport({ ratio: 1 });
  await expect(dialog.getByRole("heading", { name: "Save preset" })).toBeInViewport({ ratio: 1 });
  await expect(dialog.getByRole("button", { name: "Save" })).toBeInViewport({ ratio: 1 });
});

/** The line above the buttons (`docs/11`): the body's shadow, `none` when there is no line. */
const line = (body: Locator) => body.evaluate((el) => getComputedStyle(el).boxShadow);

test("a line above the buttons while there is more below, gone at the end, and it takes no room", async ({ page }) => {
  await page.setViewportSize({ width: 1180, height: 760 });
  await state("86-dialog-save-preset")(page);
  const dialog = page.getByRole("dialog", { name: "Save preset" });
  const body = dialog.locator("[data-slot=dialog-body]");
  const footer = dialog.locator("[data-slot=dialog-footer]");
  await expect.poll(() => line(body)).not.toBe("none");
  const boxes = async () => [await body.boundingBox(), await footer.boundingBox()];
  const withLine = await boxes();
  await body.evaluate((el) => (el.scrollTop = el.scrollHeight));
  await expect.poll(() => line(body)).toBe("none");
  expect(await boxes()).toEqual(withLine);
  await body.evaluate((el) => (el.scrollTop = 0));
  await expect.poll(() => line(body)).not.toBe("none");
});

test("the line follows the window's size and the content's", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1400 });
  await state("86-dialog-save-preset")(page);
  const body = page.getByRole("dialog", { name: "Save preset" }).locator("[data-slot=dialog-body]");
  await expect(body).toBeVisible();
  expect(await line(body)).toBe("none");
  await page.setViewportSize({ width: 1180, height: 760 });
  await expect.poll(() => line(body)).not.toBe("none");
  await page.setViewportSize({ width: 1440, height: 1400 });
  await expect.poll(() => line(body)).toBe("none");
  // Content that grows while the window stays: the first block of the body, made taller than the window.
  await body.evaluate((el) => ((el.firstElementChild as HTMLElement).style.minHeight = "2000px"));
  await expect.poll(() => line(body)).not.toBe("none");
  await body.evaluate((el) => ((el.firstElementChild as HTMLElement).style.minHeight = ""));
  await expect.poll(() => line(body)).toBe("none");
});
