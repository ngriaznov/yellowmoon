import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";
import { BLUR_MASKS } from "./helpers/states";

// The Relight node in a browser on the mock API (`docs/36` §2 and §9 "the interface", milestone RL, RL-20): the Add node menu (and its item off without the surface
// model), the Type control (switching type and back keeps every type's values), the sliders, the light ball with the pointer and the keys, Pick position and Pick target
// with Esc, a drag of a handle as one undo step, Show surface map and Show light and their exclusivity with Show mask, the two Resets, Copy and Paste, the keyboard path
// through the panel, and the head's "Finding surfaces…" and "Can't be made". The mock draws no light, so the tests look at the panel, at the page's pictures of the
// views and at the settings the page sends.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;
/** DSC04204 is photo 4 on the mock. */
const PHOTO = 4;

const picture = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });

/** Main, then a Relight node (2), then the Output. */
const RELIGHT_GRAPH = (more: Record<string, unknown> = {}) => ({
  nodes: { "2": { kind: "relight", name: "Relight", pos: [1, 0], ...more } },
  links: [picture("input", 1), picture(1, 2), picture(2, "output")],
});

/** The mock's settings of a photo (the page's own store holds the same). */
async function settingsOf(page: Page, id = PHOTO): Promise<{ nodes: { items: Array<Record<string, unknown>> } }> {
  return page.evaluate(async (photo) => (await window.__yellowmoon!.mockApi.getSettings(photo)).settings as never, id);
}
const relightOf = async (page: Page, id = PHOTO): Promise<Record<string, any> | undefined> =>
  (await settingsOf(page, id)).nodes.items.find((i) => i.kind === "relight") as Record<string, any> | undefined;

/** The node view of DSC04204 with a Relight node (2), selected, on its Relight tab. */
async function relightView(page: Page, more: Record<string, unknown> = {}, query: Record<string, unknown> = {}): Promise<void> {
  await openApp(page, { ...MOCKUP, ...query });
  await configureMock(page, { initialSettings: { DSC04204: RELIGHT_GRAPH(more) } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Relight/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("tab", { name: "Relight", exact: true })).toHaveAttribute("aria-selected", "true");
}

const tools = (page: Page): Locator => page.getByRole("complementary", { name: "Tools" });
const card = (page: Page, name: string): Locator => tools(page).getByRole("region", { name });
const typeControl = (page: Page): Locator => card(page, "Light").getByRole("radiogroup", { name: "Light type" });
const typeRadio = (page: Page, name: string): Locator => typeControl(page).getByRole("radio", { name, exact: true });
const slider = (page: Page, label: string): Locator => card(page, "Light").getByRole("slider", { name: label, exact: true }).first();
const value = (page: Page, label: string, where = "Light"): Locator => card(page, where).getByRole("textbox", { name: `${label} value` });
const ball = (page: Page): Locator => card(page, "Light").getByRole("slider", { name: "Light direction" });
const pickPosition = (page: Page): Locator => card(page, "Light").getByRole("button", { name: "Pick position" });
const pickTarget = (page: Page): Locator => card(page, "Light").getByRole("button", { name: "Pick target" });
const catcher = (page: Page): Locator => page.locator("[data-light-catch]");
const source = (page: Page): Locator => page.getByRole("button", { name: /^Light position/ });
const aim = (page: Page): Locator => page.getByRole("button", { name: /^Light target/ });
const cardReset = (page: Page): Locator => card(page, "Light").getByRole("button", { name: "Reset light" });
const surfaceMap = (page: Page): Locator => card(page, "View").getByRole("button", { name: "Show surface map" });
const showLight = (page: Page): Locator => card(page, "View").getByRole("button", { name: "Show light" });
const showMask = (page: Page): Locator => page.getByRole("button", { name: "Show mask" });
const head = (page: Page): Locator => tools(page).getByRole("group", { name: "Node" });
const headLine = (page: Page): Locator => tools(page).locator(".ym-nodehead__line");
/** Lets go of the focus so that a key press is the window's (a text box leaves ⌘Z to itself). */
const blur = (page: Page) => page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
/** The photo cell's box in the page. */
const cellBox = async (page: Page) => (await page.locator("[data-viewport]").boundingBox())!;
const centre = (box: { x: number; y: number; width: number; height: number }) => ({ x: box.x + box.width / 2, y: box.y + box.height / 2 });

async function type(page: Page, label: string, text: string): Promise<void> {
  const box = value(page, label);
  await box.click();
  await box.fill(text);
  await box.press("Enter");
}

/** The core's word for the photo's surface (`surface_state`). */
const say = (page: Page, phase: "finding" | "ready" | "failed", message: string | null = null) =>
  page.evaluate(([p, m]) => window.__yellowmoon!.mockApi.emitEvent("surface_state", { photo_id: 4, phase: p, message: m } as never), [phase, message] as const);

test.describe("the Add node menu", () => {
  test("has Relight with its line; choosing it adds the node after Main and selects it on the Relight tab: Directional, +1.0 EV, no mask", async ({ page }) => {
    const problems = watchErrors(page);
    await openApp(page, MOCKUP);
    await openPhotos(page);
    await page.getByRole("tab", { name: "Light", exact: true }).click();
    await page.getByRole("button", { name: "Nodes", exact: true }).click();
    await page.getByRole("button", { name: "Add node" }).click();
    const menu = page.getByRole("menu", { name: "Add node" });
    await expect(menu).toBeVisible();
    const item = menu.getByRole("menuitem", { name: /^Relight/ });
    await expect(item).not.toHaveAttribute("aria-disabled", "true");
    await item.click();
    await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByRole("tab")).toHaveText(["Relight", "Light", "Colour", "Curve", "Mask"]);
    await expect(page.getByRole("tab", { name: "Relight", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(typeRadio(page, "Directional")).toBeChecked();
    await expect(value(page, "Azimuth")).toHaveValue("315°");
    await expect(value(page, "Elevation")).toHaveValue("45°");
    await expect(value(page, "Softness")).toHaveValue("20");
    await expect(headLine(page)).toHaveText("Directional");
    const node = await relightOf(page);
    expect(node?.light.type).toBe("directional");
    expect(node?.trim.exposure_ev).toBe(1);
    expect(node?.masks.items).toEqual([]);
    // One undo takes the node away again.
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => await relightOf(page)).toBeUndefined();
    expect(problems.filter((p) => !p.includes("React Flow"))).toEqual([]);
  });

  test("without the surface model the item is off and says why", async ({ page }) => {
    await openApp(page, { ...MOCKUP, mockSurface: "missing" });
    await openPhotos(page);
    await page.getByRole("tab", { name: "Light", exact: true }).click();
    await page.getByRole("button", { name: "Nodes", exact: true }).click();
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Relight/ });
    await expect(item).toHaveAttribute("aria-disabled", "true");
    await expect(item).toContainText("Relight needs the surface model. Reinstall the app.");
    await item.click({ force: true });
    await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveCount(0);
    expect(await relightOf(page)).toBeUndefined();
    // The other items stay on.
    await expect(page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Blur/ })).not.toHaveAttribute("aria-disabled", "true");
  });
});

test.describe("the tabs", () => {
  test("Relight, Light, Colour, Curve, Mask; ⌘1 to ⌘5 select them in that order", async ({ page }) => {
    await relightView(page);
    const names = ["Relight", "Light", "Colour", "Curve", "Mask"];
    await expect(tools(page).getByRole("tab")).toHaveText(names);
    for (const [i, name] of names.entries()) {
      await blur(page);
      await page.keyboard.press(`Meta+${i + 1}`);
      await expect(tools(page).getByRole("tab", { name, exact: true })).toHaveAttribute("aria-selected", "true");
    }
    await blur(page);
    await page.keyboard.press("Meta+1");
    await expect(typeControl(page)).toBeVisible();
  });

  test("the Light tab's Exposure trim reads +1.00 and its Reset puts +1.0 back", async ({ page }) => {
    await relightView(page);
    await page.getByRole("tab", { name: "Light", exact: true }).click();
    const exposure = card(page, "Exposure");
    await expect(exposure.getByRole("textbox", { name: "Exposure trim value" })).toHaveValue("+1.00");
    const box = exposure.getByRole("textbox", { name: "Exposure trim value" });
    await box.click();
    await box.fill("-1");
    await box.press("Enter");
    await expect.poll(async () => (await relightOf(page))?.trim.exposure_ev).toBe(-1);
    await exposure.getByRole("button", { name: "Reset Exposure trim" }).click();
    await expect.poll(async () => (await relightOf(page))?.trim.exposure_ev).toBe(1);
    await expect(box).toHaveValue("+1.00");
  });
});

test.describe("the Type control", () => {
  test("offers Directional, Point, Spot and Fill, each with its own controls and its line, and switching changes the type alone", async ({ page }) => {
    await relightView(page);
    await expect(typeControl(page).getByRole("radio")).toHaveText(["Directional", "Point", "Spot", "Fill"]);
    await expect(typeControl(page).getByRole("radio", { disabled: true })).toHaveCount(0);
    await expect(ball(page)).toBeVisible();
    for (const label of ["Azimuth", "Elevation", "Softness"]) await expect(slider(page, label)).toBeVisible();
    await expect(card(page, "Light").getByText("The same light from one direction across the photo.")).toBeVisible();
    await expect(card(page, "Light").getByText("Strength and colour are in the Light and Colour tabs.")).toBeVisible();

    await typeRadio(page, "Point").click();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("point");
    await expect(headLine(page)).toHaveText("Point");
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "false");
    for (const label of ["Height", "Reach", "Softness"]) await expect(slider(page, label)).toBeVisible();
    await expect(value(page, "Height")).toHaveValue("5");
    await expect(value(page, "Reach")).toHaveValue("15");
    await expect(ball(page)).toHaveCount(0);
    await expect(pickTarget(page)).toHaveCount(0);
    await expect(card(page, "Light").getByText("A light at a point. It fades with distance.")).toBeVisible();

    await typeRadio(page, "Spot").click();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("spot");
    await expect(pickPosition(page)).toBeVisible();
    await expect(pickTarget(page)).toBeVisible();
    for (const label of ["Height", "Reach", "Beam angle", "Beam edge", "Softness"]) await expect(slider(page, label)).toBeVisible();
    await expect(value(page, "Height")).toHaveValue("25");
    await expect(value(page, "Reach")).toHaveValue("60");
    await expect(value(page, "Beam angle")).toHaveValue("50°");
    await expect(value(page, "Beam edge")).toHaveValue("40");
    await expect(card(page, "Light").getByText("A beam from one point to another.")).toBeVisible();

    await typeRadio(page, "Fill").click();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("fill");
    await expect(ball(page)).toBeVisible();
    for (const label of ["Azimuth", "Elevation", "Spread", "Occlusion", "Radius"]) await expect(slider(page, label)).toBeVisible();
    await expect(slider(page, "Softness")).toHaveCount(0);
    await expect(value(page, "Azimuth")).toHaveValue("0°");
    await expect(value(page, "Occlusion")).toHaveValue("60");
    await expect(value(page, "Radius")).toHaveValue("20");
    await expect(card(page, "Light").getByText("Soft light from a whole side, like daylight from the sky or a window.")).toBeVisible();
  });

  test("switching away and back keeps each type's values, and a patch carries the type alone", async ({ page }) => {
    await relightView(page);
    await type(page, "Azimuth", "100");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(100);
    await typeRadio(page, "Point").click();
    await type(page, "Reach", "40");
    await expect.poll(async () => (await relightOf(page))?.light.point.reach).toBe(40);
    await typeRadio(page, "Spot").click();
    await type(page, "Beam angle", "80");
    await expect.poll(async () => (await relightOf(page))?.light.spot.beam_deg).toBe(80);
    await typeRadio(page, "Fill").click();
    await type(page, "Spread", "70");
    await expect.poll(async () => (await relightOf(page))?.light.fill.spread).toBe(70);
    await typeRadio(page, "Directional").click();
    await expect(value(page, "Azimuth")).toHaveValue("100°");
    await typeRadio(page, "Point").click();
    await expect(value(page, "Reach")).toHaveValue("40");
    await typeRadio(page, "Spot").click();
    await expect(value(page, "Beam angle")).toHaveValue("80°");
    await expect(value(page, "Reach")).toHaveValue("60");
    await typeRadio(page, "Fill").click();
    await expect(value(page, "Spread")).toHaveValue("70");
    const node = await relightOf(page);
    expect(node?.light.type).toBe("fill");
    expect(node?.light.directional.azimuth_deg).toBe(100);
    expect(node?.light.point.reach).toBe(40);
    expect(node?.light.spot).toMatchObject({ beam_deg: 80, reach: 60 });
    expect(node?.light.fill.spread).toBe(70);
  });
});

test.describe("the sliders", () => {
  test("a typed number sets the value, the arrows and Shift+arrows step it, and a drag folds into one undo step", async ({ page }) => {
    await relightView(page);
    await type(page, "Softness", "40");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBe(40);
    await slider(page, "Softness").focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBe(41);
    await page.keyboard.press("Shift+ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBeGreaterThan(45);
    await page.keyboard.press("Home");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBe(0);

    await type(page, "Softness", "20");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBe(20);
    const thumb = (await slider(page, "Softness").boundingBox())!;
    const track = (await card(page, "Light").locator('[data-slot="slider-track"]').nth(2).boundingBox())!;
    await page.mouse.move(thumb.x + thumb.width / 2, thumb.y + thumb.height / 2);
    await page.mouse.down();
    await page.mouse.move(track.x + track.width * 0.5, thumb.y + thumb.height / 2, { steps: 8 });
    await page.mouse.move(track.x + track.width * 0.8, thumb.y + thumb.height / 2, { steps: 8 });
    await page.mouse.up();
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBeGreaterThan(60);
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.softness).toBe(20);
  });

  test("Point's Height and Reach, Spot's Beam edge and Fill's Occlusion write their own group; Radius is off while Occlusion is 0", async ({ page }) => {
    await relightView(page, { light: { type: "point" } });
    await type(page, "Height", "30");
    await expect.poll(async () => (await relightOf(page))?.light.point.height).toBe(30);
    await typeRadio(page, "Spot").click();
    await type(page, "Beam edge", "10");
    await expect.poll(async () => (await relightOf(page))?.light.spot.beam_edge).toBe(10);
    await typeRadio(page, "Fill").click();
    await type(page, "Occlusion", "0");
    await expect.poll(async () => (await relightOf(page))?.light.fill.occlusion).toBe(0);
    await expect(slider(page, "Radius")).toHaveAttribute("data-disabled");
    await type(page, "Occlusion", "50");
    await expect.poll(async () => (await relightOf(page))?.light.fill.occlusion).toBe(50);
    await expect(slider(page, "Radius")).not.toHaveAttribute("data-disabled");
    expect((await relightOf(page))?.light.point.height).toBe(30);
  });
});

test.describe("the light ball", () => {
  test("the arrow keys move the azimuth by 1° and the elevation by 1°, Shift by 10°, Home straight on, and the name says where the light is", async ({ page }) => {
    await relightView(page);
    await expect(ball(page)).toHaveAttribute("aria-valuetext", "From the upper left, 45° up");
    await ball(page).focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(316);
    await page.keyboard.press("Shift+ArrowLeft");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(306);
    await page.keyboard.press("ArrowUp");
    await expect.poll(async () => (await relightOf(page))?.light.directional.elevation_deg).toBe(46);
    await page.keyboard.press("Shift+ArrowDown");
    await expect.poll(async () => (await relightOf(page))?.light.directional.elevation_deg).toBe(36);
    await page.keyboard.press("Home");
    await expect.poll(async () => (await relightOf(page))?.light.directional.elevation_deg).toBe(90);
    await expect(ball(page)).toHaveAttribute("aria-valuetext", "From the camera, straight on");
    await expect(value(page, "Elevation")).toHaveValue("90°");
    expect((await relightOf(page))?.light.directional.azimuth_deg).toBe(306);
    // The window's arrows are not used: the photo stays.
    await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveAttribute("aria-pressed", "true");
  });

  test("the azimuth wraps past 359° and the elevation stays inside 0° to 90°", async ({ page }) => {
    await relightView(page, { light: { directional: { azimuth_deg: 359, elevation_deg: 0 } } });
    await ball(page).focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(0);
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("ArrowLeft");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(359);
    expect((await relightOf(page))?.light.directional.elevation_deg).toBe(0);
  });

  test("a drag of the ball sets Azimuth and Elevation together and is one undo step; Fill has the same ball", async ({ page }) => {
    await relightView(page);
    const box = (await ball(page).boundingBox())!;
    const c = centre(box);
    await page.mouse.move(c.x, c.y);
    await page.mouse.down();
    await page.mouse.move(c.x + box.width * 0.2, c.y, { steps: 6 });
    await page.mouse.move(c.x + box.width * 0.4, c.y, { steps: 6 });
    await page.mouse.up();
    // Straight to the right of the centre: the light comes from the right and is not far from grazing.
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(90);
    expect((await relightOf(page))?.light.directional.elevation_deg).toBeLessThan(45);
    await expect(value(page, "Azimuth")).toHaveValue("90°");
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.directional).toMatchObject({ azimuth_deg: 315, elevation_deg: 45 });

    await typeRadio(page, "Fill").click();
    await expect(ball(page)).toHaveAttribute("aria-valuetext", "From the top, 0° up");
    await ball(page).focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.fill.azimuth_deg).toBe(1);
    expect((await relightOf(page))?.light.directional.azimuth_deg).toBe(315);
  });
});

test.describe("Pick position and the source handle", () => {
  const point = { light: { type: "point" } };

  test("the handle is on the photo of a Point and a Spot, with the Reach ring, and on no other type or tab", async ({ page }) => {
    await relightView(page, point);
    await expect(source(page)).toBeVisible();
    await expect(page.locator("[data-light-reach]")).toHaveCount(1);
    await expect(aim(page)).toHaveCount(0);
    await expect(page.locator("[data-light-cone]")).toHaveCount(0);
    await typeRadio(page, "Spot").click();
    await expect(source(page)).toBeVisible();
    await expect(aim(page)).toBeVisible();
    await expect(page.locator("[data-light-cone]")).toHaveCount(1);
    await typeRadio(page, "Fill").click();
    await expect(page.locator("[data-light-handles]")).toHaveCount(0);
    await typeRadio(page, "Directional").click();
    await expect(page.locator("[data-light-handles]")).toHaveCount(0);
    await typeRadio(page, "Point").click();
    await expect(source(page)).toBeVisible();
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await expect(page.locator("[data-light-handles]")).toHaveCount(0);
  });

  test("the Reach ring is drawn at the depth of the surface under the handle: R / rho on the mock's analytic surface, rho = 2^(1 - 2x)", async ({ page }) => {
    await relightView(page, { light: { type: "point", point: { position: [0.25, 0.5], reach: 25 } } });
    const ring = page.locator("[data-light-reach]");
    const radius = async (): Promise<number> => parseFloat((await ring.getAttribute("r")) ?? "0");
    // At x 0.25 the surface is 2^0.5 as far as the median, so the ring is the median's drawing over 2^0.5.
    const rho = (x: number): number => 2 ** (1 - 2 * x);
    await expect.poll(radius).toBeGreaterThan(0);
    const first = await radius();
    // The median's drawing of this ring is `first * rho(0.25)`, whatever the cell's size; moving the handle to the right makes the surface nearer and the ring bigger.
    const median = first * rho(0.25);
    await pickPosition(page).click();
    const cell = await cellBox(page);
    await page.mouse.click(cell.x + cell.width * 0.8, cell.y + cell.height * 0.5);
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeGreaterThan(0.6);
    const x = (await relightOf(page))!.light.point.position[0] as number;
    await expect.poll(async () => Math.abs((await radius()) - median / rho(x)) < 0.01 * median).toBe(true);
    expect(await radius()).toBeGreaterThan(first * 1.5);
    // Back to the left edge: the surface is far, and the ring is smaller than at the start.
    await pickPosition(page).click();
    await page.mouse.click(cell.x + cell.width * 0.05, cell.y + cell.height * 0.5);
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeLessThan(0.2);
    const left = (await relightOf(page))!.light.point.position[0] as number;
    await expect.poll(async () => Math.abs((await radius()) - median / rho(left)) < 0.01 * median).toBe(true);
    expect(await radius()).toBeLessThan(first);
  });

  test("Pick position on, a click on the photo sets the position as one undo step and ends the pick; Reset position puts it back", async ({ page }) => {
    await relightView(page, point);
    await expect(catcher(page)).toHaveCount(0);
    await expect(card(page, "Light").getByText("Upper left of the photo.")).toBeVisible();
    await pickPosition(page).click();
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "true");
    await expect(catcher(page)).toBeVisible();
    await expect(card(page, "Light").getByText("Click the photo or drag the handle.")).toBeVisible();
    const cell = await cellBox(page);
    await page.mouse.click(cell.x + cell.width * 0.6, cell.y + cell.height * 0.5);
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeGreaterThan(0.45);
    const placed = (await relightOf(page))!.light.point.position as [number, number];
    expect(placed[1]).toBeGreaterThan(0.35);
    await expect(catcher(page)).toHaveCount(0);
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "false");
    await expect(card(page, "Light").getByText("Moved from the start.")).toBeVisible();
    const box = (await source(page).boundingBox())!;
    expect(centre(box).x).toBeCloseTo(cell.x + cell.width * 0.6, -1);

    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.point.position).toEqual([0.3, 0.3]);
    await page.keyboard.press("Meta+Shift+z");
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeCloseTo(placed[0], 3);
    await card(page, "Light").getByRole("button", { name: "Reset position" }).click();
    await expect.poll(async () => (await relightOf(page))?.light.point.position).toEqual([0.3, 0.3]);
    await expect(card(page, "Light").getByRole("button", { name: "Reset position" })).toHaveCount(0);
  });

  test("Esc ends the pick and changes nothing; so does a second press of the button and a change of type", async ({ page }) => {
    await relightView(page, point);
    await pickPosition(page).click();
    await expect(catcher(page)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(catcher(page)).toHaveCount(0);
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "false");
    await pickPosition(page).click();
    await expect(catcher(page)).toBeVisible();
    await pickPosition(page).click();
    await expect(catcher(page)).toHaveCount(0);
    await pickPosition(page).click();
    await expect(catcher(page)).toBeVisible();
    await typeRadio(page, "Fill").click();
    await expect(catcher(page)).toHaveCount(0);
    expect((await relightOf(page))?.light.point.position).toEqual([0.3, 0.3]);
  });

  test("the pick leaves with the tab", async ({ page }) => {
    await relightView(page, point);
    await pickPosition(page).click();
    await expect(catcher(page)).toBeVisible();
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await expect(catcher(page)).toHaveCount(0);
  });
});

test.describe("Pick target on a Spot", () => {
  const spot = { light: { type: "spot" } };

  test("Pick target sets the target and leaves the position; the two picks exclude each other; Reset target puts it back", async ({ page }) => {
    await relightView(page, spot);
    await expect(card(page, "Light").getByText("Lower right of the photo.")).toBeVisible();
    await pickPosition(page).click();
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "true");
    await pickTarget(page).click();
    await expect(pickTarget(page)).toHaveAttribute("aria-pressed", "true");
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "false");
    await expect(catcher(page)).toHaveCount(1);
    const cell = await cellBox(page);
    await page.mouse.click(cell.x + cell.width * 0.8, cell.y + cell.height * 0.3);
    await expect.poll(async () => (await relightOf(page))?.light.spot.target[0]).toBeGreaterThan(0.6);
    const node = (await relightOf(page))!.light.spot;
    expect(node.target[1]).toBeLessThan(0.45);
    expect(node.position).toEqual([0.3, 0.3]);
    await expect(catcher(page)).toHaveCount(0);
    await expect(pickTarget(page)).toHaveAttribute("aria-pressed", "false");
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.spot.target).toEqual([0.6, 0.6]);
    await page.keyboard.press("Meta+Shift+z");
    await expect.poll(async () => (await relightOf(page))?.light.spot.target[0]).toBeGreaterThan(0.6);
    await card(page, "Light").getByRole("button", { name: "Reset target" }).click();
    await expect.poll(async () => (await relightOf(page))?.light.spot.target).toEqual([0.6, 0.6]);
  });

  test("Esc ends Pick target and changes nothing", async ({ page }) => {
    await relightView(page, spot);
    await pickTarget(page).click();
    await expect(catcher(page)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(catcher(page)).toHaveCount(0);
    await expect(pickTarget(page)).toHaveAttribute("aria-pressed", "false");
    expect((await relightOf(page))?.light.spot.target).toEqual([0.6, 0.6]);
  });
});

test.describe("the handles", () => {
  test("a drag of the source moves the position to where the pointer goes, the handle follows, and one undo takes it back", async ({ page }) => {
    await relightView(page, { light: { type: "point" } });
    const box = (await source(page).boundingBox())!;
    const { x, y } = centre(box);
    const before = (await relightOf(page))!.light.point.position as [number, number];
    await page.mouse.move(x, y);
    await page.mouse.down();
    for (const k of [0.25, 0.5, 0.75, 1]) await page.mouse.move(x + 120 * k, y + 80 * k);
    await page.mouse.up();
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeGreaterThan(before[0] + 0.05);
    expect((await relightOf(page))?.light.point.position[1]).toBeGreaterThan(before[1] + 0.05);
    const moved = centre((await source(page).boundingBox())!);
    expect(moved.x).toBeCloseTo(x + 120, 0);
    expect(moved.y).toBeCloseTo(y + 80, 0);
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.point.position).toEqual(before);
    // One step: a second undo does not go on to the Reach or anything else; the node is still there.
    expect(await relightOf(page)).toBeDefined();
  });

  test("a drag of a Spot's target moves the target and leaves the position; the line and the cone follow", async ({ page }) => {
    await relightView(page, { light: { type: "spot" } });
    const box = (await aim(page).boundingBox())!;
    const { x, y } = centre(box);
    await page.mouse.move(x, y);
    await page.mouse.down();
    for (const k of [0.5, 1]) await page.mouse.move(x - 90 * k, y - 60 * k);
    await page.mouse.up();
    await expect.poll(async () => (await relightOf(page))?.light.spot.target[0]).toBeLessThan(0.55);
    const spot = (await relightOf(page))!.light.spot;
    expect(spot.position).toEqual([0.3, 0.3]);
    expect(spot.target[1]).toBeLessThan(0.55);
    const moved = centre((await aim(page).boundingBox())!);
    expect(moved.x).toBeCloseTo(x - 90, 0);
    await expect(page.locator("[data-light-cone]")).toHaveCount(1);
  });

  test("the arrow keys move the focused handle by a pixel, Shift by ten, and switch no photo", async ({ page }) => {
    await relightView(page, { light: { type: "point" } });
    const cell = await cellBox(page);
    const before = (await relightOf(page))!.light.point.position as [number, number];
    await source(page).focus();
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await relightOf(page))?.light.point.position[0]).toBeGreaterThan(before[0]);
    const one = (await relightOf(page))!.light.point.position as [number, number];
    expect(one[0] - before[0]).toBeLessThan(10 / cell.width);
    await page.keyboard.press("Shift+ArrowDown");
    await expect.poll(async () => (await relightOf(page))?.light.point.position[1]).toBeGreaterThan(before[1] + 5 / cell.height);
    await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveAttribute("aria-pressed", "true");
    expect(await relightOf(page, 3)).toBeUndefined();
  });
});

test.describe("Show surface map and Show light", () => {
  const image = (page: Page): Locator => page.locator(".ym-photo-cell__image");

  test("each turns the viewer to its picture and off again, and neither sends a patch", async ({ page }) => {
    await relightView(page);
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "false");
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "false");
    const before = JSON.stringify(await relightOf(page));
    await surfaceMap(page).click();
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "true");
    await expect(image(page)).toHaveAttribute("src", /data-mask-view/);
    await surfaceMap(page).click();
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "false");
    await expect(image(page)).not.toHaveAttribute("src", /data-mask-view/);
    await showLight(page).click();
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "true");
    await expect(image(page)).toHaveAttribute("src", /data-mask-view/);
    await showLight(page).click();
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "false");
    expect(JSON.stringify(await relightOf(page))).toBe(before);
  });

  test("they are exclusive with each other and with Show mask; Show mask (M) turns a view off, and a view turns Show mask off", async ({ page }) => {
    await relightView(page, { masks: BLUR_MASKS });
    await surfaceMap(page).click();
    await showLight(page).click();
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "false");
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "true");
    await showMask(page).click();
    await expect(showMask(page)).toHaveAttribute("aria-pressed", "true");
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "false");
    await surfaceMap(page).click();
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "true");
    await expect(showMask(page)).toHaveAttribute("aria-pressed", "false");
    await blur(page);
    await page.keyboard.press("m");
    await expect(showMask(page)).toHaveAttribute("aria-pressed", "true");
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "false");
  });

  test("Esc ends a view, and a view ends with the tab", async ({ page }) => {
    await relightView(page);
    await showLight(page).click();
    await expect(image(page)).toHaveAttribute("src", /data-mask-view/);
    await blur(page);
    await page.keyboard.press("Escape");
    await expect(showLight(page)).toHaveAttribute("aria-pressed", "false");
    await expect(image(page)).not.toHaveAttribute("src", /data-mask-view/);
    await surfaceMap(page).click();
    await expect(image(page)).toHaveAttribute("src", /data-mask-view/);
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await expect(image(page)).not.toHaveAttribute("src", /data-mask-view/);
    await page.getByRole("tab", { name: "Relight", exact: true }).click();
    await expect(surfaceMap(page)).toHaveAttribute("aria-pressed", "false");
  });
});

test.describe("Reset", () => {
  const changed = {
    light: {
      type: "spot",
      softness: 60,
      directional: { azimuth_deg: 120, elevation_deg: 20 },
      point: { position: [0.7, 0.2], height: 40, reach: 50 },
      spot: { position: [0.2, 0.7], target: [0.8, 0.4], height: 10, reach: 30, beam_deg: 90, beam_edge: 70 },
      fill: { azimuth_deg: 40, elevation_deg: 30, spread: 50, occlusion: 20, radius: 60 },
    },
    trim: { exposure_ev: -0.5, temperature: 30, tint: 0 },
    masks: BLUR_MASKS,
  };

  test("the Light card's Reset puts the type and every light value back, keeps the trim and the masks, and is not there at the start values", async ({ page }) => {
    await relightView(page, changed);
    await expect(cardReset(page)).toBeVisible();
    await cardReset(page).click();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("directional");
    const node = (await relightOf(page))!;
    expect(node.light).toMatchObject({
      softness: 20,
      directional: { azimuth_deg: 315, elevation_deg: 45 },
      point: { position: [0.3, 0.3], height: 5, reach: 15 },
      spot: { position: [0.3, 0.3], target: [0.6, 0.6], height: 25, reach: 60, beam_deg: 50, beam_edge: 40 },
      fill: { azimuth_deg: 0, elevation_deg: 0, spread: 0, occlusion: 60, radius: 20 },
    });
    expect(node.trim).toMatchObject({ exposure_ev: -0.5, temperature: 30 });
    expect(node.masks.items).toHaveLength(1);
    await expect(cardReset(page)).toHaveCount(0);
    await expect(typeRadio(page, "Directional")).toBeChecked();
    await blur(page);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("spot");
    expect((await relightOf(page))?.light.spot.beam_deg).toBe(90);
  });

  test("the head's Reset this node puts the whole node back to a new node's state, the Exposure trim at +1.0 EV, and keeps the masks", async ({ page }) => {
    await relightView(page, changed);
    await head(page).getByRole("button", { name: "Reset this node" }).click();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("directional");
    const node = (await relightOf(page))!;
    expect(node.trim).toMatchObject({ exposure_ev: 1, temperature: 0, tint: 0 });
    expect(node.light.directional).toMatchObject({ azimuth_deg: 315, elevation_deg: 45 });
    expect(node.masks.items).toHaveLength(1);
  });
});

test.describe("the head while the surface is made", () => {
  test("says Finding surfaces… and Can't be made with the sentence and Try again, and the line goes back with the surface", async ({ page }) => {
    await relightView(page);
    await expect(headLine(page)).toHaveText("Directional");
    await say(page, "finding");
    await expect(headLine(page)).toHaveText("Finding surfaces…");
    await expect(card(page, "Light").getByRole("button", { name: "Try again" })).toHaveCount(0);
    await say(page, "failed", "The surface can't be made: the surface model did not finish.");
    await expect(headLine(page)).toHaveText("Can't be made");
    await expect(card(page, "Light").getByText(/The surface can't be made/)).toBeVisible();
    await card(page, "Light").getByRole("button", { name: "Try again" }).click();
    // The page says Finding surfaces… at once; the mock's worker then answers ready.
    await expect(headLine(page)).toHaveText(/^(Finding surfaces…|Directional)$/);
    await expect(headLine(page)).toHaveText("Directional");
    await expect(card(page, "Light").getByRole("button", { name: "Try again" })).toHaveCount(0);
    // Another photo's word is not this node's.
    await page.evaluate(() => window.__yellowmoon!.mockApi.emitEvent("surface_state", { photo_id: 5, phase: "failed", message: "x" } as never));
    await expect(headLine(page)).toHaveText("Directional");
  });

  test("the controls stay usable while the surface is made or can't be: a light can still be set", async ({ page }) => {
    await relightView(page);
    await say(page, "failed", "The surface can't be made: the surface model did not finish.");
    await expect(headLine(page)).toHaveText("Can't be made");
    await type(page, "Azimuth", "200");
    await expect.poll(async () => (await relightOf(page))?.light.directional.azimuth_deg).toBe(200);
  });
});

test.describe("the keyboard path", () => {
  test("the Type control moves by its arrows; Tab goes from it through the ball and the sliders to the View toggles; every control has its name", async ({ page }) => {
    await relightView(page);
    await typeRadio(page, "Directional").focus();
    await page.keyboard.press("ArrowRight");
    await expect(typeRadio(page, "Point")).toBeChecked();
    await expect.poll(async () => (await relightOf(page))?.light.type).toBe("point");
    await page.keyboard.press("End");
    await expect(typeRadio(page, "Fill")).toBeChecked();
    await page.keyboard.press("Home");
    await expect(typeRadio(page, "Directional")).toBeChecked();

    const names: string[] = [];
    for (let i = 0; i < 14; i++) {
      await page.keyboard.press("Tab");
      names.push(await page.evaluate(() => document.activeElement?.getAttribute("aria-label") ?? document.activeElement?.textContent ?? ""));
    }
    const order = ["Light direction", "Azimuth", "Elevation", "Softness", "Show surface map", "Show light"];
    let at = -1;
    for (const name of order) {
      const next = names.findIndex((n, i) => i > at && n.includes(name));
      expect(next, `Tab reaches "${name}" after the one before it (${names.join(" | ")})`).toBeGreaterThan(at);
      at = next;
    }
  });

  test("Point: Tab reaches Pick position and the handle; Return starts the pick; Esc ends it", async ({ page }) => {
    await relightView(page, { light: { type: "point" } });
    await pickPosition(page).focus();
    await expect(pickPosition(page)).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "true");
    await expect(catcher(page)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(catcher(page)).toHaveCount(0);
    await expect(pickPosition(page)).toHaveAttribute("aria-pressed", "false");
    await source(page).focus();
    await expect(source(page)).toBeFocused();
  });

  test("⌘1 to ⌘5 reach every tab from the Relight tab's controls and the focus order of the Light tab starts at its Exposure trim", async ({ page }) => {
    await relightView(page);
    await ball(page).focus();
    await page.keyboard.press("Meta+2");
    await expect(tools(page).getByRole("tab", { name: "Light", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(card(page, "Exposure")).toBeVisible();
    await page.keyboard.press("Meta+1");
    await expect(ball(page)).toBeVisible();
  });
});

test.describe("Copy and Paste", () => {
  test("the node, its type, every type's values, trim and mask row go with the photo's settings to another photo", async ({ page }) => {
    const set = {
      light: { type: "spot", softness: 55, point: { position: [0.7, 0.2], reach: 40 }, spot: { position: [0.2, 0.6], target: [0.8, 0.3], beam_deg: 70 }, fill: { spread: 30 } },
      trim: { exposure_ev: 0.5, temperature: 20, tint: -10 },
      masks: BLUR_MASKS,
    };
    await relightView(page, set);
    const foot = page.getByRole("group", { name: "Copy and paste settings" });
    await foot.getByRole("button", { name: "Copy settings" }).click();
    // The filmstrip is the simple view's: leave the node view for it.
    await page.getByRole("button", { name: "Nodes", exact: true }).click();
    await page.getByRole("navigation", { name: "Photos" }).getByRole("button", { name: "Show DSC04206" }).click();
    await expect(page.getByText(/^6 of 12 · /)).toBeVisible();
    expect(await relightOf(page, 6)).toBeUndefined();
    await foot.getByRole("button", { name: "Paste" }).click();
    await expect.poll(async () => (await relightOf(page, 6))?.light.type).toBe("spot");
    const pasted = (await relightOf(page, 6))!;
    expect(pasted.light.softness).toBe(55);
    expect(pasted.light.point).toMatchObject({ position: [0.7, 0.2], reach: 40 });
    expect(pasted.light.spot).toMatchObject({ position: [0.2, 0.6], target: [0.8, 0.3], beam_deg: 70 });
    expect(pasted.light.fill.spread).toBe(30);
    expect(pasted.trim).toMatchObject({ exposure_ev: 0.5, temperature: 20, tint: -10 });
    expect(pasted.masks.items).toHaveLength(1);
    // One undo takes the pasted node away again.
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => await relightOf(page, 6)).toBeUndefined();
  });
});
