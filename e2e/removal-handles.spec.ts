import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";

// The Object Removal node's handles on the photo and its tools (`docs/37` §2.2, §2.3, §2.5, milestone OR, OR-17) in a browser on the mock API: a spot (a click and a drag
// to size), a brush stroke, an Object click (and nothing found), the hole outlines, a drag of the Heal's source and Refresh, Esc, and the keyboard path through the
// handles. The mock draws no fix, so the tests look at what the page draws over the photo and at the settings it sends. The reference screenshots are OR-20's.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;
/** DSC04204 is photo 4 on the mock. */
const PHOTO = 4;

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

/** Main, then an Object Removal node (2), then the Output. */
const REMOVAL_GRAPH = (removals: unknown[]) => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

type Removal = { id: number; select: Record<string, any>; source: Record<string, any>; variant: number };
const removalsOf = async (page: Page): Promise<Removal[]> =>
  page.evaluate(async (photo) => {
    const settings = (await window.__yellowmoon!.mockApi.getSettings(photo)).settings as { nodes: { items: Array<Record<string, any>> } };
    return (settings.nodes.items.find((i) => i.kind === "removal")?.removals ?? []) as never;
  }, PHOTO);

async function removalView(page: Page, removals: unknown[] = []): Promise<void> {
  await openApp(page, MOCKUP);
  await configureMock(page, { initialSettings: { DSC04204: REMOVAL_GRAPH(removals) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Object Removal/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Object Removal/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("[data-removal-handles]")).toBeVisible();
}

const tools = (page: Page): Locator => page.getByRole("complementary", { name: "Tools" });
const card = (page: Page, name: string): Locator => tools(page).getByRole("region", { name });
const toolRadio = (page: Page, name: string): Locator => card(page, "Tools").getByRole("radio", { name, exact: true });
const outline = (page: Page, id: number): Locator => page.locator(`[data-removal-outline="${id}"]`);
const handle = (page: Page, kind: string): Locator => page.locator(`[data-removal-handle="${kind}"]`);
/** Lets go of the focus so that a key press is the window's. */
const blur = (page: Page) => page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());

/** Where a point of the photo frame is in the page, as the mock's core maps it (the page never converts). */
async function at(page: Page, x: number, y: number): Promise<{ x: number; y: number }> {
  const box = (await page.locator("[data-viewport]").boundingBox())!;
  const [mapped] = await page.evaluate(([px, py]) => window.__yellowmoon!.mockApi.viewportMapPoints([[px, py]], "photo"), [x, y] as const);
  return { x: box.x + mapped![0], y: box.y + mapped![1] };
}

test.describe("the Spot tool", () => {
  test("a click places a spot, a drag sets its radius, a halo follows the cursor, and one undo takes a spot away", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page);
    await expect(toolRadio(page, "Spot")).toBeChecked();
    const centre = await at(page, 0.5, 0.5);
    await page.mouse.move(centre.x, centre.y);
    await expect(page.locator("[data-removal-cursor] .ym-removal-cursor__halo")).toBeVisible();
    await page.mouse.click(centre.x, centre.y);
    await expect.poll(async () => (await removalsOf(page)).length).toBe(1);
    expect((await removalsOf(page))[0]!.select).toEqual({ kind: "spot", center: [0.5, 0.5], radius: 0.004, grow: 0 });
    await expect(page.getByText("Removal · Spot")).toBeVisible();
    await expect(outline(page, 1)).toBeVisible();
    // A drag from another place sets the radius.
    const from = await at(page, 0.3, 0.3);
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(from.x + 40, from.y, { steps: 4 });
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page)).length).toBe(2);
    const radius = (await removalsOf(page))[1]!.select.radius as number;
    expect(radius).toBeGreaterThan(0.01);
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await removalsOf(page)).length).toBe(1);
    expect(problems.filter((p) => !p.includes("React Flow"))).toEqual([]);
  });
});

test.describe("the Removal Brush", () => {
  test("a stroke makes a Brush removal at 0.008, the next one joins it, and ⇧ starts another", async ({ page }) => {
    await removalView(page);
    await toolRadio(page, "Brush").click();
    await expect(page.locator("[data-brush-layer]")).toBeVisible();
    const a = await at(page, 0.2, 0.3);
    const b = await at(page, 0.5, 0.3);
    await page.mouse.move(a.x, a.y);
    await page.mouse.down();
    await page.mouse.move(b.x, b.y, { steps: 6 });
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page)).length).toBe(1);
    const first = (await removalsOf(page))[0]!.select;
    expect(first.kind).toBe("brush");
    expect(first.strokes[0].size).toBe(0.008);
    await expect(page.getByText("Removal · Brush")).toBeVisible();
    const c = await at(page, 0.2, 0.5);
    const d = await at(page, 0.5, 0.5);
    await page.mouse.move(c.x, c.y);
    await page.mouse.down();
    await page.mouse.move(d.x, d.y, { steps: 6 });
    await page.mouse.up();
    await expect.poll(async () => ((await removalsOf(page))[0]!.select.strokes as unknown[]).length).toBe(2);
    expect(await removalsOf(page)).toHaveLength(1);
    await page.keyboard.down("Shift");
    await page.mouse.move(c.x, c.y + 40);
    await page.mouse.down();
    await page.mouse.move(d.x, d.y + 40, { steps: 6 });
    await page.mouse.up();
    await page.keyboard.up("Shift");
    await expect.poll(async () => (await removalsOf(page)).length).toBe(2);
  });
});

test.describe("the Object click", () => {
  test("a click on the object adds a removal with the found point, and a click on the sky says nothing was found", async ({ page }) => {
    await removalView(page);
    await toolRadio(page, "Click object").click();
    const sky = await at(page, 0.2, 0.1);
    await page.mouse.click(sky.x, sky.y);
    await expect(page.getByText("Nothing found there. Click another part of the object, or draw a box.")).toBeVisible();
    expect(await removalsOf(page)).toHaveLength(0);
    const hill = await at(page, 0.5, 0.7);
    await page.mouse.click(hill.x, hill.y);
    await expect.poll(async () => (await removalsOf(page))[0]?.select.points?.length).toBe(1);
    expect((await removalsOf(page))[0]!.select).toMatchObject({ kind: "object", grow: 0.2, refine: 0.5 });
    await expect(page.getByText("Removal · Object")).toBeVisible();
    await expect(page.locator("[data-object-point]")).toHaveCount(1);
  });
});

test.describe("the source of a Heal", () => {
  test("a drag of the source handle sets a manual source as one undo step, and Refresh takes the next candidate", async ({ page }) => {
    await removalView(page, [{ ...spotRow(1, [0.3, 0.3], 0.01), method: "heal" }]);
    await page.evaluate(() => window.__yellowmoon!.store!.setRemovalSources(4, 2, { 1: [0.1, 0.1] }));
    await expect(handle(page, "source")).toBeVisible();
    await expect(page.locator("[data-removal-source]")).toHaveCount(1);
    await expect(page.locator("[data-removal-line]")).toHaveCount(1);
    await page.keyboard.press("Escape");
    const from = await handle(page, "source").boundingBox();
    const to = await at(page, 0.7, 0.6);
    await page.mouse.move(from!.x + from!.width / 2, from!.y + from!.height / 2);
    await page.mouse.down();
    await page.mouse.move(to.x, to.y, { steps: 6 });
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page))[0]!.source.mode).toBe("offset");
    const offset = (await removalsOf(page))[0]!.source.offset as [number, number];
    expect(offset[0]).toBeGreaterThan(0.25);
    expect(offset[1]).toBeGreaterThan(0.1);
    await expect(card(page, "Selected removal").getByText("By hand")).toBeVisible();
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await removalsOf(page))[0]!.source.mode).toBe("auto");
    await card(page, "Selected removal").getByRole("button", { name: "Refresh" }).click();
    await expect.poll(async () => (await removalsOf(page))[0]!.variant).toBe(1);
    // The photo's own menu of the handle has the same two.
    await handle(page, "source").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Reset source" }).click();
    await expect.poll(async () => (await removalsOf(page))[0]!.variant).toBe(0);
  });
});

test.describe("Esc and the keyboard", () => {
  test("Esc leaves the tool and keeps the outlines; a click on a tool starts it again", async ({ page }) => {
    await removalView(page, [spotRow(1, [0.4, 0.4], 0.01)]);
    await expect(page.locator("[data-removal-tool]")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.locator("[data-removal-tool]")).toHaveCount(0);
    await expect(outline(page, 1)).toBeVisible();
    await toolRadio(page, "Spot").click();
    await expect(page.locator("[data-removal-tool]")).toBeVisible();
  });

  test("the arrows move the focused spot, Shift ten times as far, and Delete takes the removal out", async ({ page }) => {
    await removalView(page, [spotRow(1, [0.4, 0.4], 0.01), spotRow(2, [0.6, 0.6], 0.01)]);
    await page.keyboard.press("Escape");
    const centre = handle(page, "spot-centre");
    await centre.focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await removalsOf(page))[1]!.select.center[0]).toBeGreaterThan(0.6);
    const after = (await removalsOf(page))[1]!.select.center[0] as number;
    await page.keyboard.press("Shift+ArrowRight");
    await expect.poll(async () => (await removalsOf(page))[1]!.select.center[0]).toBeGreaterThan(after + 0.005);
    await page.keyboard.press("Delete");
    await expect.poll(async () => (await removalsOf(page)).length).toBe(1);
    // The photo is still there: Delete on a handle is the removal's.
    await expect(page.locator("[data-viewport]")).toBeVisible();
    expect(await removalsOf(page)).toHaveLength(1);
  });
});
