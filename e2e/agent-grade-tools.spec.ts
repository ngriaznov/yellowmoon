import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";
import { AGENT_MOCKUP, settingsOf } from "./helpers/agent";

// The tools that name a node to the core, inside a Reference Grade (`docs/35` §4.3, §16 decision 60, AG-05b): Pick colour of a Colour Uniform target, the Object
// tool (a click on the photo) and the overlays drawn on the photo for the selected node's mask. Inside, they act on the inner node, never on the node of the photo
// with the same number, and write the container as one patch (one undo step).

const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });

/** Whole rows, as the core writes them (the mock's validation reads `points`). */
const OBJECT = { kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, points: [], box: null, feather: 0, grow: 0, refine: 0.5 };
const RADIAL = { kind: "radial", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.5], radii: [0.25, 0.18], angle_deg: 0, feather: 0.3 };

/** Main, a corrector (2) with a row of its own, then a Reference Grade (3) holding a Colour Uniform node (inner 1) and a corrector (inner 2) with an Object and a Radial row. */
const GRAPH = {
  nodes: {
    "2": { kind: "corrector", name: "Outside", pos: [1, 0], masks: { invert: false, items: [OBJECT] } },
    "3": {
      kind: "agent_grade",
      name: "Reference Grade",
      pos: [2, 0],
      summary: "A warm look.",
      graph: {
        nodes: {
          "1": { kind: "color_uniform", name: "Uniform", pos: [0, 0], note: "Pull the greens together." },
          "2": { kind: "corrector", name: "Warm", pos: [1, 0], masks: { invert: false, items: [OBJECT, RADIAL] } },
        },
        links: [link("input", 1), link(1, 2), link(2, "output")],
      },
    },
  },
  links: [link("input", 1), link(1, 2), link(2, 3), link(3, "output")],
};

type Item = Record<string, any>;
const container = async (page: Page): Promise<Item> => (await settingsOf(page)).nodes.items.find((i) => i.id === 3) as Item;
const innerNode = async (page: Page, id: number): Promise<Item> => (await container(page)).graph.items.find((i: Item) => i.id === id);
const outside = async (page: Page): Promise<Item> => (await settingsOf(page)).nodes.items.find((i) => i.id === 2) as Item;

async function inside(page: Page): Promise<void> {
  await openApp(page, AGENT_MOCKUP);
  await configureMock(page, { initialSettings: { DSC04204: GRAPH } as never });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 3, Reference Grade/ }).click();
  await page.getByRole("button", { name: /^Node 3, Reference Grade/ }).dblclick({ position: { x: 20, y: 60 } });
  await expect(page.getByRole("region", { name: /^Inside Reference Grade/ })).toBeVisible();
  await page.waitForTimeout(400);
}

const card = (page: Page, name: string): Locator => page.getByRole("complementary", { name: "Tools" }).getByRole("region", { name });
const pickButton = (page: Page): Locator => card(page, "Target").getByRole("button", { name: "Pick colour" });
const pickLayer = (page: Page): Locator => page.getByRole("application", { name: /Pick colour for the target of Colour Uniform/ });
const objectLayer = (page: Page): Locator => page.locator("[data-object-layer]");

test.describe("Pick colour inside a Reference Grade", () => {
  test("sets the target of the inner Colour Uniform node, as one undo step, and leaves the photo's own nodes alone", async ({ page }) => {
    const problems = watchErrors(page);
    await inside(page);
    expect((await innerNode(page, 1)).target).toBeNull();
    await expect(pickLayer(page)).toHaveCount(0);
    await pickButton(page).click();
    await expect(pickButton(page)).toHaveAttribute("aria-pressed", "true");
    await expect(pickLayer(page)).toBeVisible();
    const box = (await pickLayer(page).boundingBox())!;
    await page.mouse.click(box.x + box.width * 0.5, box.y + box.height * 0.3);
    // The target is in the inner node, with the first pick's Colour range row; the pick is off, and no error says the tool cannot reach inside.
    await expect.poll(async () => (await innerNode(page, 1)).target).not.toBeNull();
    expect((await innerNode(page, 1)).masks.items).toHaveLength(1);
    await expect(pickButton(page)).toHaveAttribute("aria-pressed", "false");
    await expect(pickLayer(page)).toHaveCount(0);
    await expect(page.getByRole("alert")).toHaveCount(0);
    expect((await outside(page)).masks.items).toHaveLength(1);
    // One undo takes the whole pick back.
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await innerNode(page, 1)).target).toBeNull();
    expect((await innerNode(page, 1)).masks.items).toHaveLength(0);
    expect(problems.filter((p) => !p.includes("React Flow"))).toEqual([]);
  });
});

test.describe("the Object tool and the overlays inside a Reference Grade", () => {
  test("the row's points are drawn on the photo and a click finds the object in the inner node", async ({ page }) => {
    const problems = watchErrors(page);
    await inside(page);
    await page.getByRole("button", { name: /^Node 2, Warm/ }).click();
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await page.getByRole("button", { name: /^Object mask/ }).click();
    await expect(objectLayer(page)).toHaveAttribute("data-tool", /.*/);
    await expect(page.locator("[data-object-point]")).toHaveCount(0);
    const cell = (await page.locator("[data-viewport]").boundingBox())!;
    await page.mouse.click(cell.x + cell.width * 0.5, cell.y + cell.height * 0.7);
    await expect(page.getByText("Object found · 0.4 s")).toBeVisible();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await expect(page.locator("[data-object-point]")).toHaveCount(1);
    expect((await innerNode(page, 2)).masks.items[0].points).toHaveLength(1);
    // The photo's own node 2 has its Object row untouched.
    expect((await outside(page)).masks.items[0].points).toHaveLength(0);
    await page.keyboard.press("Meta+z");
    await expect.poll(async () => (await innerNode(page, 2)).masks.items[0].points).toHaveLength(0);
    await expect(page.locator("[data-object-point]")).toHaveCount(0);
    expect(problems.filter((p) => !p.includes("React Flow"))).toEqual([]);
  });

  test("the handles of a Radial row are on the photo, and dragging one writes the inner row", async ({ page }) => {
    await inside(page);
    await page.getByRole("button", { name: /^Node 2, Warm/ }).click();
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await page.getByRole("button", { name: /^Radial mask/ }).click();
    const handles = page.locator("[data-mask-handles]");
    await expect(handles).toBeVisible();
    const before = (await innerNode(page, 2)).masks.items[1].center;
    const handle = handles.locator("[data-handle]").first();
    const at = (await handle.boundingBox())!;
    await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2);
    await page.mouse.down();
    await page.mouse.move(at.x + at.width / 2 + 40, at.y + at.height / 2 + 30, { steps: 4 });
    await page.mouse.up();
    await expect.poll(async () => JSON.stringify((await innerNode(page, 2)).masks.items[1].center)).not.toBe(JSON.stringify(before));
    expect((await outside(page)).masks.items).toHaveLength(1);
  });
});

test.describe("leaving", () => {
  test("the overlays are the photo's own node's again, and Object clicks go to the photo's node", async ({ page }) => {
    await inside(page);
    await page.keyboard.press("Escape");
    await expect(page.getByRole("region", { name: /^Inside Reference Grade/ })).toHaveCount(0);
    await page.getByRole("button", { name: /^Node 2, Outside/ }).click();
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await page.getByRole("button", { name: /^Object mask/ }).click();
    const cell = (await page.locator("[data-viewport]").boundingBox())!;
    await page.mouse.click(cell.x + cell.width * 0.5, cell.y + cell.height * 0.7);
    await expect.poll(async () => (await outside(page)).masks.items[0].points).toHaveLength(1);
    expect((await innerNode(page, 2)).masks.items[0].points).toHaveLength(0);
  });
});
