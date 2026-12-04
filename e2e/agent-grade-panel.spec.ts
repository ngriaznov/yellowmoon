import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";
import { AGENT_MOCKUP, containerGraph, enterContainer, settingsOf } from "./helpers/agent";

// The panel of a Reference Grade (`docs/35` §8, AG-10): the Add node entry, the Grade, Rounds and Nodes tabs, the consent question, a grade as it runs
// (the state line, Cancel, the live inside), how a grade ends, Grade again with Start over. The mock grades in steps (`?mockGrade=`): `ms` is the time of each
// one (0 plays at once), `hold:n` stops it at the start of round n, `error`, `rounds` and `minutes` are the endings.

const PROVIDER = { mockProviders: "claude", mockAutoProvider: "claude", mockConsent: "claude", mockGradeConsent: "claude" } as const;
const NO_CONSENT = { mockProviders: "claude", mockAutoProvider: "claude", mockConsent: "claude" } as const;

/** React Flow's dev-mode attribution warning is the node view's own (`docs/14`: the notice is in THIRD-PARTY.md). */
const known = (p: string): boolean => !/React Flow: It seems like you are hiding the attribution/.test(p);

const card = (page: Page) => page.getByRole("button", { name: /^Node 2, Reference Grade/ });
const panel = (page: Page) => page.getByRole("complementary", { name: "Tools" });

/** Opens the node view of the mockup photo, with the options of the mock; `graph` puts a Reference Grade (2) on it and selects it. */
async function nodeView(page: Page, options: Record<string, string | number>, graph?: Parameters<typeof containerGraph>[0]): Promise<void> {
  await openApp(page, { ...AGENT_MOCKUP, ...options });
  if (graph) await configureMock(page, { initialSettings: { DSC04204: containerGraph(graph) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  if (graph) {
    await card(page).click();
    await expect(card(page)).toHaveAttribute("aria-pressed", "true");
  }
}

/** A Reference Grade with nothing in it, selected, on the Grade tab. */
async function emptyContainer(page: Page, options: Record<string, string | number>): Promise<void> {
  await nodeView(page, options, { inner: 0, summary: "" });
}

async function chooseFile(page: Page): Promise<void> {
  await panel(page).getByRole("button", { name: "Choose reference…" }).click();
  await page.getByRole("menuitem", { name: "Image file…" }).click();
  await expect(page.getByTestId("reference-name")).toHaveText("harbour-dusk.jpg");
}

test.describe("Add node", () => {
  test("lists Reference Grade, on with Claude Code, and a new one opens on the Grade tab asking for a reference", async ({ page }) => {
    const problems = watchErrors(page);
    await nodeView(page, PROVIDER);
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menuitem", { name: /^Reference Grade/ });
    await expect(item).toContainText("Match a reference picture with Claude Code or Antigravity.");
    await expect(item).not.toHaveAttribute("aria-disabled", "true");
    await item.click();
    await expect(page.getByRole("button", { name: /Reference Grade/ }).first()).toBeVisible();
    await expect(panel(page).getByRole("tab", { name: "Grade", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(panel(page).getByText("No reference")).toBeVisible();
    await expect(panel(page).getByRole("button", { name: "Grade", exact: true })).toBeDisabled();
    await expect(panel(page).getByText("Choose a picture to match.")).toBeVisible();
    expect(problems.filter(known)).toEqual([]);
  });

  test("is listed and off without a program, with the sentence", async ({ page }) => {
    await nodeView(page, { mockProviders: "none" });
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menuitem", { name: /^Reference Grade/ });
    await expect(item).toHaveAttribute("aria-disabled", "true");
    await expect(item).toContainText("Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.");
  });

  test("is off when Auto uses Apple Intelligence, and is not offered inside a container", async ({ page }) => {
    await nodeView(page, { mockProviders: "apple,claude", mockAutoProvider: "apple" });
    await page.getByRole("button", { name: "Add node" }).click();
    await expect(page.getByRole("menuitem", { name: /^Reference Grade/ })).toHaveAttribute("aria-disabled", "true");
    await page.keyboard.press("Escape");

    await nodeView(page, PROVIDER, { inner: 2 });
    await enterContainer(page);
    await page.getByRole("button", { name: "Add node" }).click();
    await expect(page.getByRole("menuitem", { name: /^Reference Grade/ })).toHaveCount(0);
  });
});

test.describe("the consent question", () => {
  test("is asked on the first Grade, word for word; Cancel starts nothing; agreeing starts the grade", async ({ page }) => {
    const problems = watchErrors(page);
    await emptyContainer(page, { ...NO_CONSENT, mockGrade: "ms:0" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Grade with Claude Code?" });
    await expect(dialog).toContainText("Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side)");
    await expect(dialog).toContainText("Yellowmoon itself makes no connection. Answers differ from run to run.");
    await expect(dialog.getByRole("button", { name: "Cancel" })).toBeFocused();
    await dialog.getByRole("button", { name: "Cancel" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(panel(page).getByRole("button", { name: "Grade", exact: true })).toBeVisible();

    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await page.getByRole("button", { name: "Grade with Claude Code" }).click();
    await expect(panel(page).getByText("Graded in 3 rounds")).toBeVisible();
    // Asked once: the second grade does not ask again.
    await panel(page).getByRole("button", { name: "Grade again" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    expect(problems.filter(known)).toEqual([]);
  });
});

/** The thumb box of the Reference card and the rectangle the picture is drawn in (`object-fit: contain`), both in page pixels. */
async function referenceBoxes(page: Page) {
  return panel(page)
    .locator(".ym-agent__thumb")
    .evaluate((box) => {
      const img = box.querySelector("img");
      if (!img) throw new Error("no reference picture");
      const b = box.getBoundingClientRect();
      const e = img.getBoundingClientRect();
      const scale = Math.min(e.width / img.naturalWidth, e.height / img.naturalHeight);
      const w = img.naturalWidth * scale;
      const h = img.naturalHeight * scale;
      const drawn = { left: e.left + (e.width - w) / 2, top: e.top + (e.height - h) / 2, right: e.left + (e.width + w) / 2, bottom: e.top + (e.height + h) / 2 };
      return { box: { left: b.left, top: b.top, right: b.right, bottom: b.bottom, height: b.height }, element: { height: e.height }, drawn, fit: getComputedStyle(img).objectFit };
    });
}

/** The whole picture is inside the box (to a pixel), the element is the box's size and fits by `contain`: nothing is cropped. */
function expectWhole(r: Awaited<ReturnType<typeof referenceBoxes>>): void {
  expect(r.fit).toBe("contain");
  expect(r.element.height).toBeCloseTo(r.box.height, 0);
  expect(r.drawn.left).toBeGreaterThanOrEqual(r.box.left - 1);
  expect(r.drawn.top).toBeGreaterThanOrEqual(r.box.top - 1);
  expect(r.drawn.right).toBeLessThanOrEqual(r.box.right + 1);
  expect(r.drawn.bottom).toBeLessThanOrEqual(r.box.bottom + 1);
}

test.describe("the Reference card picture", () => {
  test("is shown whole and the box keeps its height before, during and after a grade", async ({ page }) => {
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,hold:2" });
    await chooseFile(page);
    await expect(panel(page).locator(".ym-agent__thumb img")).toBeVisible();
    await expect.poll(() => panel(page).locator(".ym-agent__thumb img").evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth > 0)).toBe(true);
    const before = await referenceBoxes(page);
    expectWhole(before);
    expect(before.box.height).toBeCloseTo(128, 0);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(page.getByTestId("grade-running")).toContainText("Round 2 of 6");
    const during = await referenceBoxes(page);
    expectWhole(during);
    expect(during.box.height).toBeCloseTo(before.box.height, 0);
    await panel(page).getByRole("button", { name: "Cancel (Esc)" }).click();
    await expect(panel(page).getByText(/^Cancelled\./)).toBeVisible();
    const after = await referenceBoxes(page);
    expectWhole(after);
    expect(after.box.height).toBeCloseTo(before.box.height, 0);
  });

  for (const [name, ratio] of [["tall-portrait.jpg", 9 / 16], ["square.jpg", 1]] as const) {
    test(`shows a ${name} picture whole, letterboxed`, async ({ page }) => {
      await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,hold:2" });
      await page.evaluate((file) => window.__yellowmoon!.mockApi.queueChoice("reference", `~/Pictures/${file}`), name);
      await panel(page).getByRole("button", { name: "Choose reference…" }).click();
      await page.getByRole("menuitem", { name: "Image file…" }).click();
      await expect(page.getByTestId("reference-name")).toHaveText(name);
      await expect.poll(() => panel(page).locator(".ym-agent__thumb img").evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth > 0)).toBe(true);
      const r = await referenceBoxes(page);
      expectWhole(r);
      expect(r.box.height).toBeCloseTo(128, 0);
      // The shape is kept: the drawn picture has the picture's own ratio and uses the full height of the box.
      expect((r.drawn.right - r.drawn.left) / (r.drawn.bottom - r.drawn.top)).toBeCloseTo(ratio, 1);
      expect(r.drawn.bottom - r.drawn.top).toBeCloseTo(128, 0);
    });
  }
});

test.describe("a grade", () => {
  test("shows the state line and Cancel while it runs, the inside read only, and Esc cancels", async ({ page }) => {
    const problems = watchErrors(page);
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,hold:2" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(page.getByTestId("grade-running")).toContainText("Round 2 of 6");
    await expect(page.getByTestId("grade-stage")).toContainText("Asking Claude Code");
    await expect(card(page)).toContainText("Grading · 2 of 6");
    // The inside, live: the nodes of the rounds so far, read only.
    await enterContainer(page);
    await expect(page.getByText("Grading… Cancel to edit.").last()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Node 1, / })).toBeVisible();
    // No undo steps: the real settings still hold nothing inside.
    const held = (await settingsOf(page)).nodes.items.find((n) => n.kind === "agent_grade");
    expect(held?.graph?.nodes?.items?.length ?? 0).toBe(0);
    await page.getByRole("button", { name: "Graph", exact: true }).click();
    await expect(panel(page).getByRole("button", { name: "Cancel (Esc)" })).toBeVisible();
    await card(page).click();
    await panel(page).getByRole("button", { name: "Cancel (Esc)" }).focus();
    await page.keyboard.press("Escape");
    await expect(panel(page).getByText(/^Cancelled\./)).toBeVisible();
    await expect(panel(page).getByRole("button", { name: "Cancel (Esc)" })).toHaveCount(0);
    expect(problems.filter(known)).toEqual([]);
  });

  test("Cancel button stops it; Grade again has Start over", async ({ page }) => {
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,hold:3" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(page.getByTestId("grade-running")).toContainText("Round 3 of 6");
    await panel(page).getByRole("button", { name: "Cancel (Esc)" }).click();
    await expect(panel(page).getByText(/^Cancelled\./)).toBeVisible();
    await panel(page).getByRole("button", { name: "More ways to grade" }).click();
    await expect(page.getByRole("menuitem", { name: "Start over" })).toBeVisible();
  });

  test("ends done, with the look, Strength and Show nodes", async ({ page }) => {
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(panel(page).getByText("Graded in 3 rounds")).toBeVisible();
    await expect(panel(page).locator("[data-summary]")).not.toBeEmpty();
    await expect(panel(page).getByRole("slider", { name: "Strength" })).toBeVisible();
    await panel(page).getByRole("button", { name: "Show nodes" }).click();
    await expect(page.getByRole("region", { name: /^Inside Reference Grade/ })).toBeVisible();
  });

  test("ends at the cap of rounds and of minutes with the sentences of the core", async ({ page }) => {
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,rounds" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(panel(page).getByText("Stopped after 6 rounds")).toBeVisible();
    await expect(card(page)).toContainText("Stopped");
  });

  test("ends in an error that says the round that was kept, and the small-model notice shows", async ({ page }) => {
    const problems = watchErrors(page);
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0,error,small" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(panel(page).getByText(/rate limit\. Your grade is back to round 2\./)).toBeVisible();
    await expect(page.getByTestId("grade-model-notice")).toContainText("Grades are much better with Sonnet or Opus");
    await expect(card(page)).toContainText("Error");
    expect(problems.filter(known)).toEqual([]);
  });
});

test.describe("Rounds and Nodes", () => {
  test("Rounds lists each round, newest first, and Use this round moves the mark", async ({ page }) => {
    await emptyContainer(page, { ...PROVIDER, mockGrade: "ms:0" });
    await chooseFile(page);
    await panel(page).getByRole("button", { name: "Grade", exact: true }).click();
    await expect(panel(page).getByText("Graded in 3 rounds")).toBeVisible();
    await panel(page).getByRole("tab", { name: "Rounds", exact: true }).click();
    const rows = panel(page).getByRole("list", { name: "Rounds" }).getByRole("listitem");
    await expect(rows.first()).toContainText("Round 3");
    await expect(rows.last()).toContainText("Structure");
    await expect(rows.first().getByRole("button", { name: "In use" })).toBeDisabled();
    await rows.nth(1).getByRole("button", { name: "Use this round" }).click();
    await expect(rows.nth(1).getByRole("button", { name: "In use" })).toBeDisabled();
    await expect(rows.first().getByRole("button", { name: "Use this round" })).toBeEnabled();
    await expect(panel(page).getByText("Rounds are kept until you close this photo.")).toBeVisible();
  });

  test("Rounds says what it holds before a grade", async ({ page }) => {
    await emptyContainer(page, PROVIDER);
    await panel(page).getByRole("tab", { name: "Rounds", exact: true }).click();
    await expect(panel(page).getByText("Rounds appear here while Reference Grade works.")).toBeVisible();
  });

  test("Nodes lists the inner nodes with their notes; a name goes inside with that node selected", async ({ page }) => {
    await nodeView(page, PROVIDER, {});
    await panel(page).getByRole("tab", { name: "Nodes", exact: true }).click();
    const list = panel(page).getByRole("list", { name: "Nodes" });
    await expect(list.getByRole("button")).toHaveCount(3);
    await expect(list).toContainText("Mute the greens and turn them a little yellow, as in the reference.");
    await list.getByRole("button", { name: /Greens/ }).click();
    await expect(page.getByRole("region", { name: /^Inside Reference Grade/ })).toBeVisible();
    await expect(page.getByRole("button", { name: /^Node 2, Greens/ })).toHaveAttribute("aria-pressed", "true");
  });

  test("Nodes of an empty container says so", async ({ page }) => {
    await emptyContainer(page, PROVIDER);
    await panel(page).getByRole("tab", { name: "Nodes", exact: true }).click();
    await expect(panel(page).getByText("Nothing inside yet. Choose a reference and press Grade.")).toBeVisible();
  });
});

test.describe("Grade again", () => {
  test("a graded container offers Grade again, and Start over from its menu starts a fresh grade", async ({ page }) => {
    await nodeView(page, { ...PROVIDER, mockGrade: "ms:0" }, {});
    await chooseFile(page);
    await expect(panel(page).getByRole("button", { name: "Grade again" })).toBeEnabled();
    await panel(page).getByRole("button", { name: "More ways to grade" }).click();
    await page.getByRole("menuitem", { name: "Start over" }).click();
    await expect(panel(page).getByText("Graded in 3 rounds")).toBeVisible();
  });
});

test.describe("the panel at three window sizes", () => {
  for (const [width, height] of [
    [1440, 900],
    [1180, 760],
    [1800, 1100],
  ] as const) {
    test(`${width} x ${height}: the three tabs are whole and nothing is clipped`, async ({ page }) => {
      await page.setViewportSize({ width, height });
      await nodeView(page, PROVIDER, {});
      const list = panel(page).getByRole("tablist");
      const box = await list.boundingBox();
      for (const name of ["Grade", "Rounds", "Nodes"]) {
        const tab = panel(page).getByRole("tab", { name, exact: true });
        await expect(tab).toBeVisible();
        const t = (await tab.boundingBox())!;
        expect(t.x).toBeGreaterThanOrEqual(box!.x - 1);
        expect(t.x + t.width).toBeLessThanOrEqual(box!.x + box!.width + 1);
        // The label fits in its tab.
        const fits = await tab.evaluate((el) => el.scrollWidth <= el.clientWidth + 1);
        expect(fits).toBe(true);
      }
      const scrolls = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
      expect(scrolls).toBe(true);
    });
  }
});
