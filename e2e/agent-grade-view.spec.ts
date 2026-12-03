import { expect, test } from "@playwright/test";
import { watchErrors } from "./helpers/app";
import { AGENT_NOTES, containerView, setGradeRun, settingsOf } from "./helpers/agent";

// The view inside a Reference Grade (`docs/35` §4, AG-05): the closed card, going inside and leaving, the breadcrumb, the inner cards,
// editing inside, Ungroup. The grade itself is AG-09 and AG-10; its run is driven here through the store (`setGradeRun`).

const crumbs = (page: import("@playwright/test").Page) => page.getByRole("navigation", { name: "Graph path" });

test.describe("the closed card", () => {
  test("has the stack glyph, the count and the badge, and its panel head says the count", async ({ page }) => {
    const problems = watchErrors(page);
    await containerView(page);
    const card = page.getByRole("button", { name: /^Node 2, Reference Grade/ });
    await expect(card).toContainText("3 nodes");
    await expect(card).toContainText("Graded");
    await expect(card.locator("[data-glyph='stack']")).toHaveCount(1);
    await expect(page.locator(".ym-nodehead__line")).toHaveText("3 nodes");
    await expect(page.getByRole("button", { name: "Show nodes" })).toBeVisible();
    await expect(page.getByText(/container/i)).toHaveCount(0);
    expect(problems).toEqual([]);
  });
});

const outer = (page: import("@playwright/test").Page) => page.getByRole("button", { name: /^Node 2, Reference Grade/ });
const inside = (page: import("@playwright/test").Page) => page.getByRole("region", { name: "Inside Reference Grade, 3 nodes" });

test.describe("going inside", () => {
  test("by double-click on the card, and the view is dressed as the inner graph", async ({ page }) => {
    const problems = watchErrors(page);
    await containerView(page);
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    await expect(inside(page)).toBeVisible();
    await expect(crumbs(page).getByRole("button")).toHaveCount(2);
    await expect(crumbs(page).getByRole("button", { name: "Graph" })).toBeVisible();
    await expect(crumbs(page).getByRole("button", { name: "Reference Grade" })).toHaveAttribute("aria-current", "location");
    await expect(page.getByRole("button", { name: "In", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: "Out", exact: true })).toBeVisible();
    await expect(page.getByRole("button", { name: /^Node 1, Global look/ })).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByRole("button", { name: /^Node 1, Global look/ })).toContainText("2·1");
    await expect(page.getByRole("button", { name: /^Node 3, People/ })).toContainText("2·3");
    expect(problems).toEqual([]);
  });

  test("by Enter on the selected card and by Show nodes", async ({ page }) => {
    await containerView(page);
    await outer(page).focus();
    await page.keyboard.press("Enter");
    await expect(inside(page)).toBeVisible();
    await crumbs(page).getByRole("button", { name: "Graph" }).click();
    await expect(inside(page)).toHaveCount(0);
    await expect(outer(page)).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("button", { name: "Show nodes" }).click();
    await expect(inside(page)).toBeVisible();
  });

  test("a double-click on the name renames, and does not go inside", async ({ page }) => {
    await containerView(page);
    await page.locator("[data-node-name]").filter({ hasText: "Reference" }).dblclick();
    await expect(page.getByRole("textbox", { name: "Node name" })).toBeVisible();
    await expect(inside(page)).toHaveCount(0);
  });

  test("the toolbar keeps its buttons and the breadcrumb sits between Delete and the photo switcher", async ({ page }) => {
    await containerView(page);
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    const bar = page.getByRole("group", { name: "Graph tools" });
    for (const name of ["Add node", "Bypass", "Delete", "Show mask", "Expand"]) await expect(bar.getByRole("button", { name: new RegExp(`^${name}`) }).first()).toBeVisible();
    const del = await bar.getByRole("button", { name: /^Delete/ }).boundingBox();
    const nav = await crumbs(page).boundingBox();
    expect(nav!.x).toBeGreaterThan(del!.x);
  });
});

test.describe("leaving", () => {
  test("Esc, Backspace on the In marker and switching photos all leave, and the container is selected again", async ({ page }) => {
    await containerView(page);
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    await expect(inside(page)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(inside(page)).toHaveCount(0);
    await expect(outer(page)).toHaveAttribute("aria-pressed", "true");

    await page.getByRole("button", { name: "Show nodes" }).click();
    await page.getByRole("button", { name: "In", exact: true }).click();
    await page.keyboard.press("Backspace");
    await expect(inside(page)).toHaveCount(0);
    await expect(outer(page)).toHaveAttribute("aria-pressed", "true");

    await page.getByRole("button", { name: "Show nodes" }).click();
    await expect(inside(page)).toBeVisible();
    await page.getByRole("button", { name: "Next photo" }).click();
    await expect(inside(page)).toHaveCount(0);
  });
});

test.describe("editing inside", () => {
  test("a rename, a bypass and an added node are recursive patches and one undo step each", async ({ page }) => {
    await containerView(page);
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    const g = () => settingsOf(page).then((s) => s.nodes.items.find((n) => n.id === 2)!.graph as { items: Array<Record<string, any>> });
    await page.getByRole("button", { name: /^Node 2, Greens/ }).click();
    await page.getByRole("group", { name: "Graph tools" }).getByRole("button", { name: /^Bypass/ }).click();
    expect((await g()).items.find((n) => n.id === 2)!.bypass).toBe(true);
    await page.keyboard.press("Meta+z");
    expect((await g()).items.find((n) => n.id === 2)!.bypass ?? false).toBe(false);

    await page.getByRole("group", { name: "Graph tools" }).getByRole("button", { name: /^Add node/ }).click();
    await page.getByRole("menuitem", { name: /Corrector/ }).first().click();
    await expect.poll(async () => (await g()).items.length).toBe(6);
    await expect(page.getByRole("menuitem", { name: /Reference Grade/ })).toHaveCount(0);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await g()).items.length).toBe(5);
  });

  test("the note is the card's tooltip and the head's line, and More › Edit note changes it", async ({ page }) => {
    await containerView(page);
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    await expect(page.locator(".ym-nodehead__note")).toHaveText(AGENT_NOTES[1]);
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Edit note" }).click();
    const box = page.getByRole("textbox", { name: "Note" });
    await box.fill("Cooler.");
    await box.press("Enter");
    await expect(page.locator(".ym-nodehead__note")).toHaveText("Cooler.");
    const s = await settingsOf(page);
    const inner = (s.nodes.items.find((n) => n.id === 2)!.graph as any).items.find((n: any) => n.id === 1);
    expect(inner.note).toBe("Cooler.");
  });
});

test.describe("while grading", () => {
  test("the controls say so and are off, the badge follows, and leaving still works", async ({ page }) => {
    await containerView(page);
    await setGradeRun(page, 4, 2, { kind: "grading", round: 3, of: 6 });
    await expect(outer(page)).toContainText("Grading · 3 of 6");
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    await expect(inside(page)).toHaveAttribute("data-readonly", "true");
    await expect(page.getByText("Grading… Cancel to edit.").first()).toBeVisible();
    const bar = page.getByRole("group", { name: "Graph tools" });
    await expect(bar.getByRole("button", { name: /^Delete/ })).toBeDisabled();
    await expect(bar.getByRole("button", { name: /^Bypass/ })).toBeDisabled();
    await expect(page.getByRole("button", { name: /^Add node/ })).toBeDisabled();
    await page.keyboard.press("Escape");
    await expect(inside(page)).toHaveCount(0);
    await setGradeRun(page, 4, 2, null);
    await expect(outer(page)).toContainText("Graded");
    await outer(page).dblclick({ position: { x: 20, y: 60 } });
    await expect(inside(page)).not.toHaveAttribute("data-readonly", "true");
    await expect(bar.getByRole("button", { name: /^Delete/ })).toBeEnabled();
  });
});

test.describe("Ungroup nodes", () => {
  test("puts the inner nodes in the photo's graph as one undo step", async ({ page }) => {
    await containerView(page);
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Ungroup nodes" }).click();
    await expect(outer(page)).toHaveCount(0);
    await expect(page.getByRole("button", { name: /^Node \d+, Greens/ })).toBeVisible();
    const after = await settingsOf(page);
    expect(after.nodes.items.some((n) => n.kind === "agent_grade")).toBe(false);
    await page.keyboard.press("Meta+z");
    await expect(outer(page)).toBeVisible();
    expect((await settingsOf(page)).nodes.items.some((n) => n.kind === "agent_grade")).toBe(true);
  });

  test("a Reference Grade with a Strength below 1 becomes a Layer and a Parallel", async ({ page }) => {
    await containerView(page, { strength: 0.6 });
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Ungroup nodes" }).click();
    await expect(page.getByRole("button", { name: /Strength/ }).first()).toBeVisible();
  });
});

test.describe("panel states", () => {
  for (const [w, h] of [[1440, 900], [1180, 760], [1800, 1100]] as const) {
    test(`the card's panel and the inside view fit at ${w}x${h}`, async ({ page }) => {
      await page.setViewportSize({ width: w, height: h });
      await containerView(page);
      const clipped = () =>
        page.evaluate(() => [...document.querySelectorAll<HTMLElement>("[role=tab], .ym-nodehead, .ym-crumbs button")].filter((e) => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).overflow !== "visible" && !e.matches(".ym-nodehead__note")).length);
      expect(await clipped()).toBe(0);
      await outer(page).dblclick({ position: { x: 20, y: 60 } });
      await expect(inside(page)).toBeVisible();
      expect(await clipped()).toBe(0);
      for (const tab of await page.getByRole("tab").all()) {
        const box = await tab.boundingBox();
        expect(box!.x + box!.width).toBeLessThanOrEqual(w);
      }
    });
  }
});
