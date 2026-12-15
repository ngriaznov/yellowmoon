import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";

// The Object Removal tools on the photo, in a browser on the mock API (`docs/37` §2.2, "As built" OR-17 and the 2026-12-15 fix): the size of a Spot (a click, a drag, the
// Tools card's Size, a placed spot's Size), and a cursor that is never missing (after an Object find, after Esc, after the node is chosen again, after a zoom and a pan, and
// after the pointer leaves and comes back), with no photo switch between.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;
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
const REMOVAL_GRAPH = (removals: unknown[]) => ({
  nodes: { "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

type Removal = { id: number; select: Record<string, any> };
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
const ring = (page: Page): Locator => page.locator("[data-removal-cursor] .ym-removal-cursor__ring");
const layerCursor = (page: Page): Promise<string> => page.locator("[data-removal-tool]").evaluate((el) => getComputedStyle(el).cursor);

async function at(page: Page, x: number, y: number): Promise<{ x: number; y: number }> {
  const box = (await page.locator("[data-viewport]").boundingBox())!;
  const [mapped] = await page.evaluate(([px, py]) => window.__yellowmoon!.mockApi.viewportMapPoints([[px, py]], "photo"), [x, y] as const);
  return { x: box.x + mapped![0], y: box.y + mapped![1] };
}

/** The pointer rests on the photo and the ring is under it, the system's cursor hidden. */
async function expectRingAt(page: Page, x: number, y: number): Promise<void> {
  await page.mouse.move(x, y);
  await page.mouse.move(x + 3, y + 2);
  await expect(ring(page)).toBeVisible();
  expect(await layerCursor(page)).toBe("none");
}

test.describe("the size of a spot", () => {
  test("a click places the Tools card's size, a drag sets the size it was dragged to, a small drag too", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page);
    const a = await at(page, 0.3, 0.3);
    await page.mouse.click(a.x, a.y);
    await expect.poll(async () => (await removalsOf(page)).length).toBe(1);
    expect((await removalsOf(page))[0]!.select.radius).toBe(0.004);
    // The Tools card's Size is the next click's radius.
    const size = card(page, "Tools").getByRole("textbox", { name: "Size value" });
    await size.fill("70");
    await size.press("Enter");
    const b = await at(page, 0.6, 0.3);
    await page.mouse.click(b.x, b.y);
    await expect.poll(async () => (await removalsOf(page)).length).toBe(2);
    const startRadius = (await removalsOf(page))[1]!.select.radius as number;
    expect(startRadius).toBeCloseTo(0.0005 * Math.pow(200, 0.7), 4);
    // A drag sets the radius to the distance dragged: 40 px, then a small 6 px one, smaller than the starting ring.
    const cell = (await page.locator("[data-viewport]").boundingBox())!;
    const edgePx = Math.max(cell.width, cell.height);
    const c = await at(page, 0.3, 0.7);
    await page.mouse.move(c.x, c.y);
    await page.mouse.down();
    await page.mouse.move(c.x + 40, c.y, { steps: 5 });
    await expect(page.locator("[data-removal-live] .ym-removal-cursor__ring")).toHaveAttribute("data-radius", "40");
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page)).length).toBe(3);
    expect((await removalsOf(page))[2]!.select.radius as number).toBeCloseTo(40 / edgePx, 2);
    const d = await at(page, 0.7, 0.7);
    await page.mouse.move(d.x, d.y);
    await page.mouse.down();
    await page.mouse.move(d.x + 6, d.y, { steps: 3 });
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page)).length).toBe(4);
    expect((await removalsOf(page))[3]!.select.radius as number).toBeCloseTo(6 / edgePx, 2);
    expect(problems.filter((p) => !p.includes("React Flow"))).toEqual([]);
  });

  test("a placed spot's Size slider sets its radius, one undo step for a whole drag, and the handle on the photo follows", async ({ page }) => {
    await removalView(page, [spotRow(1, [0.5, 0.5], 0.004)]);
    const selected = card(page, "Selected removal");
    const knob = selected.getByRole("slider", { name: "Size" });
    await expect(knob).toBeVisible();
    await expect(selected.getByRole("textbox", { name: "Size value" })).toHaveValue("39");
    const before = await page.locator('[data-removal-handle="spot-radius"]').boundingBox();
    const box = (await knob.boundingBox())!;
    const track = (await selected.getByRole("slider", { name: "Size" }).locator("xpath=ancestor::span[@data-slot='slider']").boundingBox()) ?? box;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(track.x + track.width * 0.7, box.y + box.height / 2, { steps: 8 });
    await page.mouse.move(track.x + track.width * 0.95, box.y + box.height / 2, { steps: 4 });
    await page.mouse.up();
    await expect.poll(async () => (await removalsOf(page))[0]!.select.radius as number).toBeGreaterThan(0.01);
    await expect.poll(async () => (await page.locator('[data-removal-handle="spot-radius"]').boundingBox())!.x).toBeGreaterThan(before!.x + 5);
    // The whole drag is one undo step.
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await removalsOf(page))[0]!.select.radius as number).toBe(0.004);
  });
});

test.describe("a cursor is never missing", () => {
  test("the Spot's ring shows after an Object find, after Esc and a click on the tool, and after the node is chosen again", async ({ page }) => {
    await removalView(page);
    const p = await at(page, 0.4, 0.4);
    await expectRingAt(page, p.x, p.y);
    // An Object find, then back to the Spot tool.
    await toolRadio(page, "Click object").click();
    expect(await layerCursor(page)).toBe("crosshair");
    const hill = await at(page, 0.5, 0.7);
    await page.mouse.click(hill.x, hill.y);
    await expect.poll(async () => (await removalsOf(page))[0]?.select.points?.length).toBe(1);
    await expect(page.locator("[data-removal-tool]")).toBeVisible();
    expect(await layerCursor(page)).toBe("crosshair");
    await toolRadio(page, "Spot").click();
    await expectRingAt(page, p.x, p.y);
    // Esc ends the tool and the card says so; a click on a tool starts it again.
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
    await page.keyboard.press("Escape");
    await expect(page.locator("[data-removal-tool]")).toHaveCount(0);
    await expect(card(page, "Tools").getByText("The tool is off. Click a tool to use it again.")).toBeVisible();
    await toolRadio(page, "Spot").click();
    await expectRingAt(page, p.x, p.y);
    // The node chosen again (another node, then this one).
    await page.getByRole("button", { name: /^Node 1, Main/ }).click();
    await expect(page.locator("[data-removal-handles]")).toHaveCount(0);
    await page.getByRole("button", { name: /^Node 2, Object Removal/ }).click();
    await expect(page.locator("[data-removal-tool]")).toBeVisible();
    await expectRingAt(page, p.x, p.y);
  });

  test("the ring is back after a zoom and a pan, and after the pointer leaves the photo and comes back", async ({ page }) => {
    await removalView(page);
    const p = await at(page, 0.5, 0.5);
    await expectRingAt(page, p.x, p.y);
    await page.evaluate(() => window.__yellowmoon!.mockApi.viewportInput({ kind: "zoom", factor: 2, x: 0.5, y: 0.5 } as never));
    await page.evaluate(() => window.__yellowmoon!.mockApi.viewportInput({ kind: "pan", dx: 30, dy: 10 }));
    const q = await at(page, 0.5, 0.5);
    await expectRingAt(page, q.x, q.y);
    // Out over the panel and back.
    await page.mouse.move(1380, 450);
    await expect(ring(page)).toHaveCount(0);
    expect(await layerCursor(page)).toBe("crosshair");
    await expectRingAt(page, q.x, q.y);
  });

  test("a press whose release the webview never sent does not leave the ring gone: the next move over the photo brings it back", async ({ page }) => {
    await removalView(page);
    const p = await at(page, 0.5, 0.5);
    await page.mouse.move(p.x, p.y);
    // The press is dispatched, the release is lost: the page sees a pointerdown and then moves with no button down.
    await page.evaluate(
      ([x, y]) => {
        const el = document.querySelector("[data-removal-tool]")!;
        el.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true, clientX: x, clientY: y, button: 0, buttons: 1, pointerId: 7, pointerType: "mouse" }));
      },
      [p.x, p.y] as const,
    );
    await expect(page.locator("[data-removal-live]")).toBeVisible();
    await page.mouse.move(p.x + 30, p.y + 10);
    await page.mouse.move(p.x + 33, p.y + 12);
    await expect(page.locator("[data-removal-live]")).toHaveCount(0);
    await expect(ring(page)).toBeVisible();
    expect(await removalsOf(page)).toHaveLength(0);
  });

  test("the Brush's circle follows the pointer and the crosshair shows before it is seen", async ({ page }) => {
    await removalView(page);
    await toolRadio(page, "Brush").click();
    await expect(page.locator("[data-brush-layer]")).toBeVisible();
    const p = await at(page, 0.5, 0.5);
    await page.mouse.move(p.x, p.y);
    await page.mouse.move(p.x + 4, p.y + 3);
    await expect(page.locator("[data-brush-cursor]")).toBeVisible();
    expect(await page.locator("[data-brush-layer]").evaluate((el) => getComputedStyle(el).cursor)).toBe("none");
    await page.mouse.move(1380, 450);
    await expect(page.locator("[data-brush-cursor]")).toHaveCount(0);
    expect(await page.locator("[data-brush-layer]").evaluate((el) => getComputedStyle(el).cursor)).toBe("crosshair");
    // The Brush's Size is in the Tools card.
    await expect(card(page, "Tools").getByRole("slider", { name: "Size" })).toBeVisible();
  });
});
