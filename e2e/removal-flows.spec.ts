import { expect, test } from "@playwright/test";
import type { Locator, Page } from "@playwright/test";
import { arrowInList, configureMock, openApp, openPhotos, watchErrors } from "./helpers/app";
import { REMOVAL_LIST, removalSpot, removalView, sayRemovals } from "./helpers/states";

// The flows of the Object Removal node that a person goes through (`docs/37` §9, the Interface row; OR-20), in a browser on the mock API: Add node, the list (select,
// eye, delete, undo), Method, Source, Grow and Edge, Reset, Copy and Paste, delete and reorder of the node, the 64-node limit, Show spots against the other views, and
// the keyboard without a mouse. The marks on the photo themselves (a spot, a stroke, an Object click, the handles) are `removal-handles.spec.ts` and
// `removal-tools.spec.ts`; the core's states are `removal-wire.spec.ts`. The mock draws no fix, so what is checked is what the page shows and the settings it sends.

/** DSC04204 is photo 4 on the mock. */
const PHOTO = 4;
const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;

type Node = Record<string, any>;
const settingsOf = (page: Page, photo = PHOTO): Promise<{ nodes: { items: Node[]; links: Node[] } }> =>
  page.evaluate(async (id) => (await window.__yellowmoon!.mockApi.getSettings(id)).settings as never, photo);
const removalNode = async (page: Page, photo = PHOTO): Promise<Node | undefined> => (await settingsOf(page, photo)).nodes.items.find((i) => i.kind === "removal");
const removals = async (page: Page, photo = PHOTO): Promise<Node[]> => (await removalNode(page, photo))?.removals ?? [];
const ids = async (page: Page): Promise<number[]> => (await removals(page)).map((r) => r.id as number);
/** The picture links, "from>to", sorted. */
const links = async (page: Page): Promise<string[]> =>
  (await settingsOf(page)).nodes.links.filter((l) => l.from.port === "picture").map((l) => `${l.from.node}>${l.to.node}`).sort();

const tools = (page: Page): Locator => page.getByRole("complementary", { name: "Tools" });
const head = (page: Page): Locator => tools(page).locator(".ym-nodehead");
const card = (page: Page, name: string): Locator => tools(page).getByRole("region", { name, exact: true });
const row = (page: Page, id: number): Locator => card(page, "Removals").locator(`li[data-id="${id}"]`);
const rowSelect = (page: Page, id: number): Locator => row(page, id).locator(".ym-mask-row__select");
/** The element around the Removals card: it holds the focus when the list is empty. */
const listCard = (page: Page): Locator => page.locator("[data-removal-card]");
const selected = (page: Page): Locator => card(page, "Selected removal");
const method = (page: Page, name: string): Locator => selected(page).getByRole("radio", { name, exact: true });
const value = (page: Page, name: string): Locator => selected(page).getByRole("textbox", { name: `${name} value` });
const outline = (page: Page, id: number): Locator => page.locator(`[data-removal-outline="${id}"]`);
const nodeCard = (page: Page, name: RegExp): Locator => page.getByRole("button", { name });
/** Lets go of the focus so that a key press is the window's. */
const blur = (page: Page) => page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
const undo = async (page: Page): Promise<void> => {
  await blur(page);
  await page.keyboard.press("Meta+z");
};
/** React Flow's own notices are not this node's. */
const real = (problems: string[]): string[] => problems.filter((p) => !p.includes("React Flow"));

const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });

/** The node view of a graph of Main, then `nodes` in a line, then the Output. */
async function graphView(page: Page, nodes: Record<string, Node>): Promise<void> {
  const chain = ["input", 1, ...Object.keys(nodes).map(Number), "output"] as Array<number | "input" | "output">;
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: { DSC04204: { nodes, links: chain.slice(1).map((to, i) => link(chain[i] as number | "input", to as number | "output")) } } as never,
  });
  await openPhotos(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await expect(page.locator('[data-node-card="1"]')).toBeVisible();
}

test.describe("Add node", () => {
  test("Object Removal goes right after Main whatever is selected, opens its tab with the Spot tool ready, and one undo takes it away", async ({ page }) => {
    const problems = watchErrors(page);
    await graphView(page, { "2": { kind: "corrector", name: "Sky", pos: [1, 0] } });
    await page.locator('[data-node-card="2"]').click();
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Object Removal/ });
    await item.hover();
    await expect(page.getByRole("tooltip")).toHaveText("The node goes right after Main, whatever is selected.");
    await item.click();
    await expect.poll(() => links(page)).toEqual(["1>3", "2>output", "3>2", "input>1"]);
    await expect(nodeCard(page, /^Node \d, Object Removal/)).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByRole("tab", { name: "Removal", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(card(page, "Tools").getByRole("radio", { name: "Spot", exact: true })).toBeChecked();
    await expect(card(page, "Tools")).toContainText("Click an object, paint over it, or place a spot.");
    await expect(card(page, "Removals")).toContainText("Nothing is marked yet. Each thing you mark is listed here.");
    await expect(head(page)).toContainText("No removals");
    // The photo's layer for the Spot tool is there.
    await expect(page.locator('[data-removal-tool="spot"]')).toBeVisible();
    await undo(page);
    await expect.poll(() => links(page)).toEqual(["1>2", "2>output", "input>1"]);
    expect(await removalNode(page)).toBeUndefined();
    expect(real(problems)).toEqual([]);
  });

  test("Object Removal is off at 64 nodes, with 'A photo can have up to 64 nodes.'", async ({ page }) => {
    const nodes: Record<string, Node> = {};
    for (let id = 2; id <= 64; id++) nodes[String(id)] = { kind: "corrector", name: `N${id}`, pos: [(id - 1) % 16, Math.floor((id - 1) / 16)] };
    await graphView(page, nodes);
    await expect(page.locator('[data-node-card="64"]')).toBeAttached();
    await page.getByRole("button", { name: "Add node" }).click();
    const item = page.getByRole("menuitem", { name: /^Object Removal/ });
    await expect(item).toHaveAttribute("aria-disabled", "true");
    await expect(item).toHaveAccessibleDescription("A photo can have up to 64 nodes.");
    await item.click({ force: true });
    expect((await settingsOf(page)).nodes.items.filter((i) => i.kind === "removal")).toHaveLength(0);
  });
});

test.describe("the list", () => {
  test("a click on a row selects it, the eye turns its removal off, delete takes it out, and each is one undo step", async ({ page }) => {
    const problems = watchErrors(page);
    await removalView(page, { removals: REMOVAL_LIST });
    await expect(head(page)).toContainText("4 removals");
    // The last one is selected when none was chosen.
    await expect(rowSelect(page, 4)).toHaveAttribute("aria-pressed", "true");
    await rowSelect(page, 2).click();
    await expect(rowSelect(page, 2)).toHaveAttribute("aria-pressed", "true");
    await expect(rowSelect(page, 4)).toHaveAttribute("aria-pressed", "false");
    await expect(outline(page, 2)).toHaveAttribute("data-selected", "true");
    await expect(outline(page, 1)).not.toHaveAttribute("data-selected", "true");
    // The eye: the row says Off, the outline goes, the setting is stored; undo puts it back.
    await row(page, 2).getByRole("button", { name: "Turn this removal off." }).click();
    await expect(rowSelect(page, 2)).toHaveAccessibleName("Removal 2, Heal · Off");
    await expect(outline(page, 2)).toHaveCount(0);
    await expect.poll(async () => (await removals(page))[1]!.enabled).toBe(false);
    await undo(page);
    await expect.poll(async () => (await removals(page))[1]!.enabled).toBe(true);
    await expect(outline(page, 2)).toHaveCount(1);
    // Delete: the row and the outline go, the selection moves to the one above; one undo brings it back whole.
    const before = await removals(page);
    await row(page, 2).getByRole("button", { name: "Delete this removal. (Removal 2)" }).click();
    await expect.poll(() => ids(page)).toEqual([1, 3, 4]);
    await expect(rowSelect(page, 1)).toHaveAttribute("aria-pressed", "true");
    await expect(outline(page, 2)).toHaveCount(0);
    await undo(page);
    await expect.poll(() => removals(page)).toEqual(before);
    expect(real(problems)).toEqual([]);
  });

  test("Delete on a row takes that list's removal out and never the node, however often it is pressed; the focus stays in the list", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST });
    await rowSelect(page, 4).focus();
    await page.keyboard.press("Delete");
    await expect.poll(() => ids(page)).toEqual([1, 2, 3]);
    await expect(rowSelect(page, 3)).toBeFocused();
    await page.keyboard.press("Backspace");
    await expect.poll(() => ids(page)).toEqual([1, 2]);
    await expect(rowSelect(page, 2)).toBeFocused();
    // The row's own delete button, from the keyboard: the focus goes to the row that is selected next.
    await row(page, 2).getByRole("button", { name: "Delete this removal. (Removal 2)" }).focus();
    await page.keyboard.press("Enter");
    await expect.poll(() => ids(page)).toEqual([1]);
    await expect(rowSelect(page, 1)).toBeFocused();
    await page.keyboard.press("Delete");
    await expect.poll(() => ids(page)).toEqual([]);
    // The list is empty; the key still does not reach the graph. The card takes the focus a frame after its last row has gone.
    await expect(card(page, "Removals")).toContainText("Nothing is marked yet.");
    await expect(listCard(page)).toBeFocused();
    await page.keyboard.press("Delete");
    await page.keyboard.press("Backspace");
    await expect(nodeCard(page, /^Node 2, Object Removal/)).toBeVisible();
    expect(await removalNode(page)).toBeDefined();
  });

  test("Delete on a handle on the photo leaves the focus in the list, so a second Delete takes out the next removal and not the node", async ({ page }) => {
    await removalView(page, { removals: [removalSpot(1, [0.3, 0.3], 0.01), removalSpot(2, [0.6, 0.6], 0.01)] });
    await page.locator('[data-removal-handle="spot-centre"]').focus();
    await page.keyboard.press("Delete");
    await expect.poll(() => ids(page)).toEqual([1]);
    await expect(rowSelect(page, 1)).toBeFocused();
    await page.keyboard.press("Delete");
    await expect.poll(() => ids(page)).toEqual([]);
    await expect(listCard(page)).toBeFocused();
    await page.keyboard.press("Delete");
    await expect(nodeCard(page, /^Node 2, Object Removal/)).toBeVisible();
  });
});

test.describe("the selected removal", () => {
  test("Method changes the line under it and the Source control, and each choice is one undo step", async ({ page }) => {
    await removalView(page, { removals: [removalSpot(1, [0.4, 0.4])] });
    await expect(method(page, "Auto")).toBeChecked();
    await expect(selected(page)).toContainText("Auto: healing");
    await expect(selected(page).getByRole("button", { name: "Refresh" })).toBeVisible();
    await method(page, "Fill").click();
    await expect(selected(page)).toContainText("Filled from the rest of the photo.");
    await expect(selected(page).getByRole("button", { name: "Refresh" })).toHaveCount(0);
    await expect(rowSelect(page, 1)).toHaveAccessibleName("Removal 1, Fill");
    await expect.poll(async () => (await removals(page))[0]!.method).toBe("fill");
    await method(page, "Heal").click();
    await expect(selected(page)).toContainText("Copies a nearby patch and matches its tone.");
    await expect(selected(page).getByRole("button", { name: "Refresh" })).toBeVisible();
    await expect.poll(async () => (await removals(page))[0]!.method).toBe("heal");
    await undo(page);
    await expect.poll(async () => (await removals(page))[0]!.method).toBe("fill");
    await undo(page);
    await expect.poll(async () => (await removals(page))[0]!.method).toBe("auto");
    await expect(method(page, "Auto")).toBeChecked();
  });

  test("Source is Automatic, Refresh takes the next of the best 8 and Reset source goes back; Grow and Edge are stored", async ({ page }) => {
    await removalView(page, { removals: [removalSpot(1, [0.4, 0.4])] });
    const reset = selected(page).getByRole("button", { name: "Reset source" });
    await expect(selected(page)).toContainText("Automatic");
    await expect(reset).toBeDisabled();
    await selected(page).getByRole("button", { name: "Refresh" }).click();
    await expect(selected(page)).toContainText("Source 2 of 8.");
    await expect.poll(async () => (await removals(page))[0]!.variant).toBe(1);
    await reset.click();
    await expect(selected(page)).not.toContainText("Source 2 of 8.");
    await expect.poll(async () => (await removals(page))[0]!.variant).toBe(0);
    await value(page, "Grow").fill("40");
    await value(page, "Grow").press("Enter");
    await expect.poll(async () => (await removals(page))[0]!.select.grow).toBeCloseTo(0.4, 6);
    await value(page, "Edge").fill("60");
    await value(page, "Edge").press("Enter");
    await expect.poll(async () => (await removals(page))[0]!.edge).toBe(60);
    await undo(page);
    await expect.poll(async () => (await removals(page))[0]!.edge).toBe(30);
  });
});

test.describe("the node", () => {
  test("Reset takes out every removal and keeps the node, its name and its links; one undo brings them back", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST });
    const before = await removals(page);
    await tools(page).getByRole("button", { name: "Reset this node" }).click();
    await expect.poll(() => ids(page)).toEqual([]);
    expect((await removalNode(page))!.name).toBe("Object Removal");
    expect(await links(page)).toEqual(["1>2", "2>output", "input>1"]);
    await expect(head(page)).toContainText("No removals");
    await expect(page.locator("[data-removal-outline]")).toHaveCount(0);
    await undo(page);
    await expect.poll(() => removals(page)).toEqual(before);
  });

  test("Copy settings and Paste carry the spots and strokes to another photo; an Object removal arrives empty and asks for a click", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST });
    const source = await removals(page);
    await blur(page);
    await page.keyboard.press("Meta+Shift+KeyC");
    await expect(page.getByText("Copied the settings of DSC04204.")).toBeVisible();
    await page.getByRole("button", { name: "Next photo" }).click();
    await expect.poll(() => removalNode(page, 5)).toBeUndefined();
    await blur(page);
    await page.keyboard.press("Meta+Shift+KeyV");
    await expect(page.getByText("Pasted the settings of DSC04204.")).toBeVisible();
    await expect.poll(async () => (await removals(page, 5)).length).toBe(4);
    const pasted = await removals(page, 5);
    expect(pasted.slice(0, 3)).toEqual(source.slice(0, 3));
    expect(pasted[3]!.select).toMatchObject({ kind: "object", points: [], box: null });
    await nodeCard(page, /^Node 2, Object Removal/).click();
    await expect(rowSelect(page, 4)).toHaveAccessibleName("Removal 4, Click the object on this photo.");
    // The source photo keeps its click.
    expect((await removals(page))[3]!.select.points).toHaveLength(1);
  });

  test("Delete node reconnects the line and undo brings it back with its removals; Move later and Move earlier change the order", async ({ page }) => {
    await graphView(page, {
      "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: [removalSpot(1, [0.3, 0.3])] } },
      "3": { kind: "corrector", name: "Sky", pos: [2, 0] },
    });
    await nodeCard(page, /^Node 2, Object Removal/).click();
    await tools(page).getByRole("button", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Move later" }).click();
    await expect.poll(() => links(page)).toEqual(["1>3", "2>output", "3>2", "input>1"]);
    await tools(page).getByRole("button", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Move earlier" }).click();
    await expect.poll(() => links(page)).toEqual(["1>2", "2>3", "3>output", "input>1"]);
    expect(await ids(page)).toEqual([1]);
    await page.getByRole("button", { name: "Delete", exact: true }).click();
    await expect.poll(() => links(page)).toEqual(["1>3", "3>output", "input>1"]);
    expect(await removalNode(page)).toBeUndefined();
    await expect(page.locator("[data-removal-handles]")).toHaveCount(0);
    await undo(page);
    await expect.poll(() => links(page)).toEqual(["1>2", "2>3", "3>output", "input>1"]);
    expect(await ids(page)).toEqual([1]);
  });
});

test.describe("the head", () => {
  const name = (page: Page): Locator => head(page).getByRole("heading", { name: "Object Removal" });
  const line = (page: Page): Locator => head(page).locator(".ym-nodehead__line");
  const spots = (n: number) => Array.from({ length: n }, (_, i) => removalSpot(i + 1, [0.04 + i * 0.07, 0.2]));

  for (const n of [4, 9, 12]) {
    test(`with ${n} removals the name stays where it is before, while and after they are found, and the line is ${n < 10 ? "beside" : "under"} it, whole`, async ({ page }) => {
      await removalView(page, { removals: spots(n) });
      const ids = spots(n).map((_, i) => i + 1);
      const finding = Object.fromEntries(ids.map((id) => [id, { phase: "finding" as const }]));
      const boxes: unknown[] = [];
      /** The line says `text` in its place, not cut; the name's box is noted. */
      const look = async (text: string): Promise<void> => {
        await expect(line(page)).toHaveText(text);
        expect(await line(page).evaluate((e) => e.scrollWidth - e.clientWidth), text).toBeLessThanOrEqual(0);
        const [a, b] = [(await name(page).boundingBox())!, (await line(page).boundingBox())!];
        if (n < 10) expect(b.x, text).toBeGreaterThanOrEqual(a.x + a.width);
        else expect(b.y, text).toBeGreaterThanOrEqual(a.y + a.height);
        boxes.push(a);
      };
      await look(`${n} removals`);
      // The widest progress: every one but the last has its answer, then all of them are asked again.
      await sayRemovals(page, ids, finding, { done: n, total: n });
      await look(`Finding… (${n} of ${n})`);
      await sayRemovals(page, ids, finding, { done: 1, total: n });
      await look(`Finding… (1 of ${n})`);
      await sayRemovals(page, ids, { 1: { phase: "failed", reason: "too_big" } });
      await look("Can't be made");
      await sayRemovals(page, ids);
      await look(`${n} removals`);
      for (const box of boxes) expect(box).toEqual(boxes[0]);
    });
  }
});

test("the Tools card does not move between the Spot tool's button and the Object tool's second control", async ({ page }) => {
  await removalView(page, { removals: [removalSpot(1, [0.4, 0.4])] });
  const note = card(page, "Tools").locator(".ym-row-note");
  const spot = (await note.boundingBox())!;
  await card(page, "Tools").getByRole("radio", { name: "Click object", exact: true }).click();
  await expect(note).toContainText("Click the photo to add to the object.");
  expect((await note.boundingBox())!.y).toBe(spot.y);
});

test("a key and its gesture are never broken over two lines in the Tools card's hints", async ({ page }) => {
  // With nothing marked the card says how to start; the tools' own hints show once there is a removal.
  await removalView(page, { removals: [removalSpot(1, [0.4, 0.4])] });
  const hint = card(page, "Tools").locator(".ym-row-note");
  for (const [tool, gestures] of [["Brush", ["⌥-drag", "⇧-drag"]], ["Click object", ["⌥-click", "⇧-click"]]] as const) {
    await card(page, "Tools").getByRole("radio", { name: tool, exact: true }).click();
    await expect(hint).toContainText(gestures[0]);
    for (const gesture of gestures) {
      // The lines the characters of the gesture are drawn on, wherever the text nodes divide it.
      const lines = await hint.evaluate((p, word) => {
        const start = p.textContent!.indexOf(word);
        const tops = new Set<number>();
        const walk = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
        let at = 0;
        for (let node = walk.nextNode(); node; node = walk.nextNode()) {
          for (let i = 0; i < node.textContent!.length; i++, at++) {
            if (at < start || at >= start + word.length) continue;
            const range = document.createRange();
            range.setStart(node, i);
            range.setEnd(node, i + 1);
            tops.add(Math.round(range.getBoundingClientRect().top));
          }
        }
        return tops.size;
      }, gesture);
      expect(lines, gesture).toBe(1);
    }
  }
});

test("the list is in Detail's peach: the selected row's ring and the glyphs; the eye is plain when on, and a failed row says so in red", async ({ page }) => {
  await removalView(page, { removals: REMOVAL_LIST, words: { 4: { phase: "failed", reason: "too_big" } } });
  const peach = await page.evaluate(() => {
    const e = document.body.appendChild(document.createElement("i"));
    e.style.color = "var(--tab-detail)";
    const color = getComputedStyle(e).color;
    e.remove();
    return color;
  });
  await expect(rowSelect(page, 4).locator(".ym-mask-row__icon")).toHaveCSS("color", peach);
  await expect(rowSelect(page, 1).locator(".ym-mask-row__icon")).toHaveCSS("color", peach);
  await expect(row(page, 4)).toHaveCSS("box-shadow", `${peach} 0px 0px 0px 2px`);
  await expect(row(page, 1).locator('[data-tool="eye"]')).toHaveCSS("background-color", "rgba(0, 0, 0, 0)");
  // The row that can't be made says so in red, not in the sub-line's usual colour.
  const sub = (id: number) => row(page, id).locator(".ym-mask-row__sub").evaluate((e) => getComputedStyle(e).color);
  expect(await sub(4)).not.toBe(await sub(1));
});

test.describe("Show spots against the other views", () => {
  const view = (page: Page): Promise<unknown> => page.evaluate(() => window.__yellowmoon!.mockApi.viewport.maskView);
  const spots = (page: Page): Locator => card(page, "View").getByRole("button", { name: "Show spots" });

  test("the toolbar's Show mask and the key M send the node's mask view, and it and Show spots turn each other off", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST });
    const mask = page.getByRole("button", { name: "Show mask" });
    await mask.click();
    await expect(mask).toHaveAttribute("aria-pressed", "true");
    await expect.poll(() => view(page)).toMatchObject({ node: 2 });
    await blur(page);
    await page.keyboard.press("m");
    await expect.poll(() => view(page)).toBeNull();
    await spots(page).click();
    await expect.poll(() => view(page)).toMatchObject({ style: "spots" });
    await blur(page);
    await page.keyboard.press("m");
    await expect(spots(page)).toHaveAttribute("aria-pressed", "false");
    await expect(mask).toHaveAttribute("aria-pressed", "true");
    await expect.poll(async () => ((await view(page)) as { style?: string } | null)?.style).not.toBe("spots");
    await expect.poll(() => view(page)).toMatchObject({ node: 2 });
    await spots(page).click();
    await expect.poll(() => view(page)).toMatchObject({ style: "spots" });
    await expect(mask).toHaveAttribute("aria-pressed", "false");
  });

  test("Show spots ends when another node is chosen and is not on again when this one is", async ({ page }) => {
    await removalView(page, { removals: REMOVAL_LIST });
    await spots(page).click();
    await expect.poll(() => view(page)).toMatchObject({ style: "spots" });
    await page.locator('[data-node-card="1"]').click();
    await expect.poll(() => view(page)).toBeNull();
    await nodeCard(page, /^Node 2, Object Removal/).click();
    await expect(spots(page)).toHaveAttribute("aria-pressed", "false");
    expect(await view(page)).toBeNull();
  });
});

test.describe("without a mouse", () => {
  test("Add node, the removals' rows, the eye, Method, Refresh, Show spots, the handles and Esc all work from the keyboard", async ({ page }) => {
    const problems = watchErrors(page);
    await openApp(page, MOCKUP);
    await configureMock(page, { initialSettings: { DSC04204: { nodes: {}, links: [link("input", 1), link(1, "output")] } } as never });
    await openPhotos(page);
    await blur(page);
    await page.keyboard.press("n");
    await expect(page.getByRole("button", { name: "Add node" })).toBeFocused();
    await page.keyboard.press("Enter");
    // The menu opens on its first item. Each arrow waits for the focus to move (Radix moves it a tick after the key), so the next read is of where it now is.
    await expect(page.getByRole("menuitem", { name: /^Corrector/ })).toBeFocused();
    const item = page.getByRole("menuitem", { name: /^Object Removal/ });
    for (let i = 0; i < 12 && !(await item.evaluate((el) => el === document.activeElement)); i++) await arrowInList(page, "ArrowDown");
    await expect(item).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("tab", { name: "Removal", exact: true })).toHaveAttribute("aria-selected", "true");
    expect(await removalNode(page)).toBeDefined();
    /** Tabs on from where the focus is until it is on `target` (the whole page is one Tab order). */
    const tabTo = async (target: Locator): Promise<void> => {
      for (let i = 0; i < 80; i++) {
        if (await target.evaluate((el) => el === document.activeElement)) return;
        await page.keyboard.press("Tab");
      }
      await expect(target).toBeFocused();
    };
    // Two spots from the keyboard: the button puts one in the middle and gives its centre handle the focus, and the arrows move it.
    const add = card(page, "Tools").getByRole("button", { name: "Add a spot in the middle" });
    const centre = page.locator('[data-removal-handle="spot-centre"]');
    const across = async (i: number): Promise<number> => (await removals(page))[i]!.select.center[0] as number;
    for (const [i, key] of [[0, "Shift+ArrowLeft"], [1, "Shift+ArrowRight"]] as const) {
      await tabTo(add);
      await page.keyboard.press("Enter");
      await expect(rowSelect(page, i + 1)).toHaveAttribute("aria-pressed", "true");
      await expect(centre).toBeFocused();
      const from = await across(i);
      await page.keyboard.press(key);
      if (i === 0) await expect.poll(() => across(i)).toBeLessThan(from);
      else await expect.poll(() => across(i)).toBeGreaterThan(from);
    }
    await tabTo(rowSelect(page, 1));
    await page.keyboard.press("Enter");
    await expect(rowSelect(page, 1)).toHaveAttribute("aria-pressed", "true");
    // The eye, with Space, twice.
    await tabTo(row(page, 1).locator('[data-tool="eye"]'));
    await page.keyboard.press("Space");
    await expect.poll(async () => (await removals(page))[0]!.enabled).toBe(false);
    await page.keyboard.press("Space");
    await expect.poll(async () => (await removals(page))[0]!.enabled).toBe(true);
    // Method with the arrows, Refresh with Return.
    await tabTo(method(page, "Auto"));
    await page.keyboard.press("ArrowRight");
    await expect.poll(async () => (await removals(page))[0]!.method).toBe("heal");
    await tabTo(selected(page).getByRole("button", { name: "Refresh" }));
    await page.keyboard.press("Enter");
    await expect.poll(async () => (await removals(page))[0]!.variant).toBe(1);
    // Show spots with Space, its Threshold with an arrow, Esc ends the view.
    const spots = card(page, "View").getByRole("button", { name: "Show spots" });
    await tabTo(spots);
    await page.keyboard.press("Space");
    await expect(spots).toHaveAttribute("aria-pressed", "true");
    await tabTo(card(page, "View").getByRole("slider", { name: "Threshold" }));
    await page.keyboard.press("ArrowRight");
    await expect(card(page, "View").getByRole("textbox", { name: "Threshold value" })).toHaveValue("51");
    await page.keyboard.press("Escape");
    await expect(spots).toHaveAttribute("aria-pressed", "false");
    // A second Esc ends the tool; the handle of the selected spot is a Tab stop and the arrows move it.
    await page.keyboard.press("Escape");
    await expect(page.locator("[data-removal-tool]")).toHaveCount(0);
    await tabTo(centre);
    const was = await across(0);
    await page.keyboard.press("ArrowRight");
    await expect.poll(() => across(0)).toBeGreaterThan(was);
    expect(real(problems)).toEqual([]);
  });
});

// An open tooltip is the top layer and takes Escape (Radix marks the key as used). Under a view it must not: one Esc closes it and ends the view.
test.describe("Esc with a tooltip over Show spots", () => {
  const spots = (page: Page): Locator => card(page, "View").getByRole("button", { name: "Show spots" });
  const threshold = (page: Page): Locator => card(page, "View").getByRole("slider", { name: "Threshold" });
  const tooltip = (page: Page): Locator => page.locator('[data-slot="tooltip-content"]');

  /** A new Object Removal node with Show spots on, switched on from the keyboard. */
  async function showingSpots(page: Page): Promise<void> {
    await graphView(page, {});
    await page.getByRole("button", { name: "Add node" }).click();
    await page.getByRole("menu", { name: "Add node" }).getByRole("menuitem", { name: /^Object Removal/ }).click();
    await spots(page).focus();
    await page.keyboard.press("Space");
    await expect(spots(page)).toHaveAttribute("aria-pressed", "true");
  }

  test("the pointer resting on the Threshold row: one Esc closes its tooltip and ends the view", async ({ page }) => {
    await showingSpots(page);
    await threshold(page).hover();
    await expect(tooltip(page)).toContainText("How faint a mark has to be");
    await threshold(page).focus();
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("Escape");
    await expect(spots(page)).toHaveAttribute("aria-pressed", "false");
    await expect(tooltip(page)).toHaveCount(0);
  });

  test("a tooltip opened from the keyboard: one Esc closes it and ends the view", async ({ page }) => {
    await showingSpots(page);
    // The Size slider of the Spot tool shows its tooltip when the focus is on it.
    await card(page, "Tools").getByRole("slider", { name: "Size" }).focus();
    await expect(tooltip(page)).toContainText("The size of the next spot");
    await page.keyboard.press("Escape");
    await expect(spots(page)).toHaveAttribute("aria-pressed", "false");
    await expect(tooltip(page)).toHaveCount(0);
  });
});
