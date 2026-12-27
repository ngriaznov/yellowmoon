import { expect } from "@playwright/test";
import type { Browser, BrowserContext, Page } from "@playwright/test";
import { AGENT_PROGRAM, agentPanel, chooseMockReference, containerView, enterContainer, pressGrade, setGradeRun } from "./agent";
import { configureMock, dropFiles, failNext, lookTilesLoaded, openApp, openPhotos, settle, showUpdateReady } from "./app";

// Every page state of the app that can be reached on the mock API: the 30 states of the dark glass interface (C2), the ones its
// screenshots were taken of and its page audit ran over (`e2e/glass.spec.ts`), the two of Colour › Colour warp (2026-10-17), the three of
// Apple Auto (`docs/19`: the Automatic card with Apple's answer, Preferences with its row, and the instructions for Apple's model edited,
// with Reset to default), the two of the Auto providers (`docs/22` section 12.9: Preferences with every provider listed and the dropdown
// open, and the consent dialog), the one of Auto crop (`docs/20`: the Crop panel with Auto on and its note) and the three of the Lens tab
// (`docs/21`: no lens, a lens chosen at its start amounts, and the lens data missing), and the one of Pick white with the CPU note under its hint
// (`docs/23` section 8; state 17 is Pick white alone), the node view with its empty canvas (N-07: the toolbar, the divider, the photo switcher;
// N-08 to N-12 add 43 to 48 (N-12 adds 58 to 61, the Mask tab; N-14 adds 62, a Brush's card with a stroke drawn; N-15 adds 63, a Background's card): N-08 has 43, the graph with its Add node menu open, and two of its own, 51 and 52, the graph with a bypassed,
// a dead and a masked card and a key link, and a selected link) and the simple view of a photo that has four nodes, with the notice (state 49). A state is a function that leaves a
// page in it; the numbers in the names are only an order.

const MOCKUP = { mockCurrent: 3, mockPicked: "2,3,4" } as const;
const LL4 = "ARRI_LookLibrary_LogC4.zip";
const LL3 = "ARRI_LookLibrary_LogC3.zip";

/** The mockup's curves (`src/dev/demoData.ts` has the same numbers). */
const CURVES = {
  luma: [[0, 0], [0.25, 0.191], [0.5, 141 / 255], [0.75, 0.845], [1, 1]],
  red: [[0, 0], [0.25, 0.2], [0.5, 0.57], [0.75, 0.86], [1, 1]],
  green: [[0, 0], [0.5, 0.5], [1, 1]],
  blue: [[0, 0], [0.25, 0.1], [0.5, 0.45], [0.75, 0.82], [1, 1]],
} satisfies Record<string, Array<[number, number]>>;

/** What the mockup's 4th photo has been given: Light's Highlights and Shadows, Colour's wheels and Saturation, a curve. */
const MOCKUP_GRADE = {
  highlights: -18,
  shadows: 12,
  saturation: { kind: "manual", value: 6 },
  color_balance: { shadows: [-0.08, -0.12], midtones: [0, 0], highlights: [0.12, 0.12] },
  curve: CURVES,
} as const;

/**
 * Colour › Colour warp on the mockup's photo: two moving pins (the blue of the sky toward teal, the warm white of the sun toward orange)
 * and a lock in the magentas. `e2e/screenshots.spec.ts` draws the same pins for `photos-color-warp.png`.
 */
export const WARP_PINS = [
  { source: [-0.088, -0.064], target: [-0.13, 0.03], locked: false, range: 0.04, shadows: 1, highlights: 1, pivot_ev: 0, exposure_ev: 0, saturation: 0 },
  { source: [0.028, 0.032], target: [0.11, 0.07], locked: false, range: 0.04, shadows: 1, highlights: 1, pivot_ev: 0, exposure_ev: 0, saturation: 0 },
  { source: [0.12, -0.11], target: [0.12, -0.11], locked: true, range: 0.04, shadows: 1, highlights: 1, pivot_ev: 0, exposure_ev: 0, saturation: 0 },
] as const;

type Options = Record<string, string | number>;

/** Start, with the update cell showing "Update ready" as the screenshots do. */
async function start(page: Page, options: Options = { mockLooks: 0 }): Promise<void> {
  await openApp(page, options);
  await showUpdateReady(page);
}

/**
 * What the mockup's 4th photo has when its graph has four nodes (`design/nodes/04-simple-photo-has-nodes.jpg`): Main, then Mountain, Sky and
 * Warmth in a line (a node patch: the new ids give their kind, the links are the line). It is the mock's `initialSettings` of that photo.
 */
export const FOUR_NODES = {
  nodes: {
    "2": { kind: "corrector", name: "Mountain", pos: [1, 0] },
    "3": { kind: "corrector", name: "Sky", pos: [2, 0] },
    "4": { kind: "corrector", name: "Warmth", pos: [3, 0] },
  },
  links: [
    { from: { node: "input", port: "picture" }, to: { node: 1, port: "picture" } },
    { from: { node: 1, port: "picture" }, to: { node: 2, port: "picture" } },
    { from: { node: 2, port: "picture" }, to: { node: 3, port: "picture" } },
    { from: { node: 3, port: "picture" }, to: { node: 4, port: "picture" } },
    { from: { node: 4, port: "picture" }, to: { node: "output", port: "picture" } },
  ],
} as const;

/**
 * The graph of screens 06 and 07 of `design/nodes` (the node view's cards): Main, then Mountain (an Object mask minus a Radial one, a trim of
 * +0.35 EV), Sky (a Linear mask, a cooler trim) and Warmth (a warmer trim), in a line. It is a node patch like `FOUR_NODES` with the masks and
 * trims that give the cards their glyphs; the mock does not render masks, so only the cards and the panel tell them apart.
 */
export const GRADED_NODES = {
  nodes: {
    "2": {
      kind: "corrector",
      name: "Mountain",
      pos: [1, 0],
      trim: { exposure_ev: 0.35, temperature: 0, tint: 0 },
      // Screen 06's Light tab: Exposure trim +0.35 and Highlights −12 on Mountain.
      grade: { highlights: { kind: "manual", value: -12 } },
      masks: {
        invert: false,
        items: [
          { kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0.5, points: [[0.41, 0.33, true], [0.52, 0.31, true]], box: null },
          { kind: "radial", mode: "subtract", invert: false, enabled: true, opacity: 1, center: [0.55, 0.32], radii: [0.06, 0.03], angle_deg: 0, feather: 0.45 },
        ],
      },
    },
    "3": {
      kind: "corrector",
      name: "Sky",
      pos: [2, 0],
      trim: { exposure_ev: 0, temperature: -18, tint: 4 },
      masks: { invert: false, items: [{ kind: "linear", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.2], angle_deg: 4, feather: 0.25 }] },
    },
    "4": { kind: "corrector", name: "Warmth", pos: [3, 0], trim: { exposure_ev: 0, temperature: 30, tint: 0 } },
  },
  links: FOUR_NODES.links,
} as const;

/** The Photos screen on the mockup's state (DSC04204 current, three picked), with the mockup's settings on the current photo. */
async function photos(page: Page, options: Options = MOCKUP, settings: boolean | Record<string, unknown> = true): Promise<void> {
  await openApp(page, options);
  if (settings) {
    // The settings are a graph of nodes: the grade is node 1's, Main (`docs/23` section 3).
    const extra = settings === true ? {} : settings;
    await configureMock(page, { initialSettings: { DSC04204: { nodes: { "1": { grade: { ...MOCKUP_GRADE, ...extra } } } } } as never });
  }
  await openPhotos(page);
  await showUpdateReady(page);
  await page.waitForTimeout(300);
}

/** The node view of the graph of `GRADED_NODES`, opened with the Nodes button, with `select` (a node's number or "input", "output") on. */
async function nodeViewOfGradedPhoto(page: Page, select: number | "input" | "output" = 2): Promise<void> {
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: { DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, ...GRADED_NODES.nodes }, links: GRADED_NODES.links } } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await expect(page.locator('[data-node-card="4"]')).toBeVisible();
  await page.locator(`[data-node-card="${select}"]`).click();
  await expect(page.locator(`[data-node-card="${select}"]`)).toHaveAttribute("aria-pressed", "true");
  await page.waitForTimeout(400);
}

/**
 * The graph of `GRADED_NODES` with Mountain's masks replaced by `rows`, on the Mask tab of node `select`, the node view open. `kinds` is the mock's
 * `?mockMasks=` (the kinds `mask_kinds` says this machine can make; default: the four that are built).
 */
async function maskTabOfGradedPhoto(page: Page, select: number, rows?: readonly object[], kinds?: string): Promise<void> {
  await openApp(page, kinds ? { ...MOCKUP, mockMasks: kinds } : MOCKUP);
  const mountain = { ...GRADED_NODES.nodes["2"], ...(rows ? { masks: { invert: false, items: rows } } : {}) };
  await configureMock(page, {
    initialSettings: { DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, ...GRADED_NODES.nodes, "2": mountain }, links: GRADED_NODES.links } } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await expect(page.locator('[data-node-card="4"]')).toBeVisible();
  await page.locator(`[data-node-card="${select}"]`).click();
  await expect(page.locator(`[data-node-card="${select}"]`)).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("tab", { name: "Mask", exact: true }).click();
  await expect(page.getByRole("region", { name: "Masks" })).toBeVisible();
  await page.waitForTimeout(400);
}

/** Screen 07b's rows: an Object (two points, Add) and a Radial that is Subtract and inverted. */
export const ROWS_07B = [
  { kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0.5, points: [[0.41, 0.33, true], [0.52, 0.31, true]], box: null },
  { kind: "radial", mode: "subtract", invert: true, enabled: true, opacity: 1, center: [0.55, 0.32], radii: [0.06, 0.03], angle_deg: 0, feather: 0.45 },
] as const;

/** A Brush row with no stroke yet (N-14): the state draws its stroke by hand. */
export const BRUSH_ROW = { kind: "brush", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0, strokes: [] } as const;

/** An Object row with two clicks on the mock's mountain (N-18), with the eye on. */
export const OBJECT_ROW = { kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0.5, points: [[0.42, 0.7, true], [0.6, 0.72, true]], box: null } as const;

/** A Subject row at its defaults (N-19), with the eye on. */
export const SUBJECT_ROW = { kind: "subject", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0.5 } as const;

/** A Background row at its defaults (N-15), with the eye on. */
export const BACKGROUND_ROW = { kind: "background", mode: "add", invert: false, enabled: true, opacity: 1, feather: 0, grow: 0, refine: 0.5, level: 0.5, softness: 0.5 } as const;

/** A Colour range on Warmth (node 4), whose Mask tab it is. */
export const WARMTH_RANGE = { kind: "color_range", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.06, 0.04], width: 0.05, softness: 0.5 } as const;

/** The graph of the Film node's screens (`design/film`): Main, then Film (node 2, Portra 400 on its matching paper) after it, in a line. */
export const FILM_NODES = {
  nodes: { "2": { kind: "film", name: "Film", pos: [1, 0] } },
  links: [
    { from: { node: "input", port: "picture" }, to: { node: 1, port: "picture" } },
    { from: { node: 1, port: "picture" }, to: { node: 2, port: "picture" } },
    { from: { node: 2, port: "picture" }, to: { node: "output", port: "picture" } },
  ],
} as const;

/**
 * The node view of the mockup's photo with a Film node after Main (`design/film`), Film (node 2) selected, on the tab `tab` of its panel.
 * `film` is what the Film node is given besides its defaults (a stock, a mask row).
 */
export async function filmView(page: Page, tab = "Film", film: Record<string, unknown> = {}): Promise<void> {
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: { DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, "2": { ...FILM_NODES.nodes["2"], ...film } }, links: FILM_NODES.links } } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await expect(page.locator('[data-node-card="2"]')).toBeVisible();
  await page.locator('[data-node-card="2"]').click();
  await expect(page.locator('[data-node-card="2"]')).toHaveAttribute("aria-pressed", "true");
  if (tab !== "Film") await page.getByRole("tab", { name: tab, exact: true }).click();
  await expect(page.getByRole("tab", { name: tab, exact: true })).toHaveAttribute("aria-selected", "true");
  await page.waitForTimeout(400);
}

/** The Photos screen as `photos` leaves it, on a photo whose graph has four nodes: Main (with the mockup's grade) and three more. */
async function photosWithNodes(page: Page): Promise<void> {
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: { DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, ...FOUR_NODES.nodes }, links: FOUR_NODES.links } } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.waitForTimeout(300);
}

const tab = async (page: Page, name: string): Promise<void> => {
  await page.getByRole("tab", { name, exact: true }).click();
  await expect(page.getByRole("tab", { name, exact: true })).toHaveAttribute("aria-selected", "true");
  await page.waitForTimeout(300);
};

const wizardNext = (page: Page) => page.locator(".ym-wizard__footer").getByRole("button", { name: /^(Next|Import|Done)/ });

async function wizard(page: Page, extra: Options = {}): Promise<void> {
  await photos(page, { mockLooks: 0, ...MOCKUP, ...extra }, false);
  await page.getByRole("button", { name: "Import ARRI looks →" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Choose what to import" })).toBeVisible();
}

async function toRecognise(page: Page, ...names: string[]): Promise<void> {
  await wizardNext(page).click();
  await expect(page.getByRole("heading", { level: 1, name: "Download from ARRI" })).toBeVisible();
  await dropFiles(page, names);
  await expect(wizardNext(page)).not.toHaveAttribute("aria-disabled", "true");
  await wizardNext(page).click();
  await expect(page.getByRole("table", { name: "What arrived" })).toBeVisible();
  await expect(page.getByText("Checking", { exact: true })).toHaveCount(0);
}

async function exportPanel(page: Page, options: Options = MOCKUP): Promise<void> {
  await photos(page, options);
  await page.keyboard.press("Meta+e");
  await expect(page.getByRole("complementary", { name: "Export" })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Export 3 photos/ })).toBeVisible();
  await page.waitForTimeout(400);
}

const format = async (page: Page, name: string): Promise<void> => {
  await page.getByRole("radiogroup", { name: "Format" }).getByRole("radio", { name }).click();
  await page.waitForTimeout(300);
};

/** The Colour tab with the warp's pins, scrolled to the Colour warp card, its first pin selected and the photo's colours drawn. */
async function colourWarp(page: Page): Promise<void> {
  await photos(page, MOCKUP, { color_warp: { pins: WARP_PINS } });
  await tab(page, "Colour");
  await expect(page.locator('.ym-warp-plane:not([data-scatter-points="0"])')).toBeVisible();
  await page.getByRole("slider", { name: "Pin 1" }).focus();
  await page.locator(".ym-tools__scroll").evaluate((el) => {
    el.scrollTop = el.scrollHeight;
  });
  await page.waitForTimeout(300);
}

/** A state: its name and what leaves a page in it. */
export type PageState = readonly [name: string, open: (page: Page) => Promise<void>];

// ---------------------------------------------------------------------------------------------------------------------------------
// The nodes of docs/25 (X-06, design/mixers/): the mixers' graphs on the mock API, in the node view with one node selected.
// ---------------------------------------------------------------------------------------------------------------------------------

type MixerLink = [string | number, string | number, string?, string?];
const mixerLinks = (list: MixerLink[]) => list.map(([from, to, toPort = "picture", fromPort = "picture"]) => ({ from: { node: from, port: fromPort }, to: { node: to, port: toPort } }));

/** Main feeds Skin (2) and Sky (3), the two inputs of a Parallel (4) that feeds the Output (`design/mixers/02-parallel.jpg`). */
export const PARALLEL_GRAPH = {
  nodes: {
    "2": { kind: "corrector", name: "Skin", pos: [1, -0.5], trim: { exposure_ev: 0.3 }, masks: { invert: false, items: [{ kind: "radial", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.5], radii: [0.3, 0.2], angle_deg: 0, feather: 0.45 }] } },
    "3": { kind: "corrector", name: "Sky", pos: [1, 0.5], trim: { temperature: -20 }, masks: { invert: false, items: [{ kind: "linear", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.3], angle_deg: 0, feather: 0.25 }] } },
    "4": { kind: "parallel", pos: [2, 0] },
  },
  links: mixerLinks([["input", 1], [1, 2], [1, 3], [2, 4, "picture.1"], [3, 4, "picture.2"], [4, "output"]]),
};

/** Main feeds Warmth (2), Glow (3) and Sky (4): the three inputs of a Layer (5) (`design/mixers/03-layer-blend.jpg`). */
export const LAYER_GRAPH = {
  nodes: {
    "2": { kind: "corrector", name: "Warmth", pos: [1, -1], trim: { temperature: 25 } },
    "3": { kind: "corrector", name: "Glow", pos: [1, 0], trim: { exposure_ev: 0.5 }, masks: { invert: false, items: [{ kind: "radial", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.7, 0.3], radii: [0.3, 0.2], angle_deg: 0, feather: 0.6 }] } },
    "4": { kind: "corrector", name: "Sky", pos: [1, 1], trim: { temperature: -20 }, masks: { invert: false, items: [{ kind: "linear", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.3], angle_deg: 0, feather: 0.25 }] } },
    "5": { kind: "layer", pos: [2, 0] },
  },
  links: mixerLinks([["input", 1], [1, 2], [1, 3], [1, 4], [2, 5, "picture.1"], [3, 5, "picture.2"], [4, 5, "picture.3"], [5, "output"]]),
};

/** What the Splitter-and-combiner item makes of Main alone, with Red lifted and Blue lowered (`design/mixers/05-splitter-and-combiner.jpg`). */
export const TRIO_GRAPH = {
  nodes: {
    "2": { kind: "splitter", pos: [1, 0] },
    "3": { kind: "corrector", name: "Red", pos: [2, -1], trim: { exposure_ev: 0.2 } },
    "4": { kind: "corrector", name: "Green", pos: [2, 0] },
    "5": { kind: "corrector", name: "Blue", pos: [2, 1], trim: { exposure_ev: -0.2 } },
    "6": { kind: "combiner", pos: [3, 0] },
  },
  links: mixerLinks([
    ["input", 1], [1, 2], [2, 3, "picture", "red"], [2, 4, "picture", "green"], [2, 5, "picture", "blue"],
    [3, 6, "red"], [4, 6, "green"], [5, 6, "blue"], [6, "output"],
  ]),
};

/** The node view of the mockup's photo with this graph (Main has the mockup's grade), the node `select` clicked, once the pictures are made. */
export async function mixerView(page: Page, graph: { nodes: Record<string, unknown>; links: unknown[] }, select: number | string, tab?: string): Promise<void> {
  await openApp(page, MOCKUP);
  await configureMock(page, { initialSettings: { DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, ...graph.nodes }, links: graph.links } } as never });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await expect(page.locator(`[data-node-card="${select}"]`)).toBeVisible();
  await page.locator(`[data-node-card="${select}"]`).click();
  await expect(page.locator(`[data-node-card="${select}"]`)).toHaveAttribute("aria-pressed", "true");
  if (tab) await page.getByRole("tab", { name: tab, exact: true }).click();
  await page.waitForTimeout(500);
}

/** The Colour Uniform node of `design/colour-uniform/01-node.jpg`: an orange target (Hue 26, Saturation 9.7, Lightness −0.03), Compress 50 / 50 / 0 and the row the first pick adds. */
export const UNIFORM_PICKED = {
  target: { hue_deg: 26, saturation: 9.7, lightness_ev: -0.03 },
  compress: { hue: 50, saturation: 50, lightness: 0 },
  masks: {
    invert: false,
    items: [{ kind: "color_range", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.0872, 0.0425], width: 0.05, softness: 0.5 }],
  },
};

/** The trim and grade a graded Colour Uniform node has in the states (`docs/32` §12a): a half-stop trim, more contrast, less saturation. */
export const UNIFORM_GRADED = {
  trim: { exposure_ev: 0.5, temperature: 0, tint: 0 },
  grade: { contrast: { kind: "manual", value: 15 }, saturation: { kind: "manual", value: -20 } },
};

/**
 * The node view of the mockup's photo with a Colour Uniform node (2) after Main, selected: with the target of `UNIFORM_PICKED` or with none
 * (`picked` false), on its Compress or Mask tab, with Pick colour on (`picking`, the Pick button pressed) and with Show mask on in `show`'s style.
 */
export async function uniformView(
  page: Page,
  opts: { picked?: boolean; tab?: "Compress" | "Light" | "Colour" | "Curve" | "Mask"; picking?: boolean; show?: "Overlay" | "Mask only"; graded?: boolean } = {},
): Promise<void> {
  const { picked = true, tab = "Compress", picking = false, show, graded = false } = opts;
  const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: {
      DSC04204: {
        nodes: { "1": { grade: MOCKUP_GRADE }, "2": { kind: "color_uniform", name: "Uniform", pos: [1, 0], ...(picked ? UNIFORM_PICKED : {}), ...(graded ? UNIFORM_GRADED : {}) } },
        links: [link("input", 1), link(1, 2), link(2, "output")],
      },
    } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Uniform/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Uniform/ })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("tab", { name: tab, exact: true }).click();
  // The row the first pick adds is the selected one (its card shows below the Masks card).
  if (tab === "Mask" && picked) await page.getByRole("button", { name: /^Colour range mask/ }).click();
  if (picking) await page.getByRole("complementary", { name: "Tools" }).getByRole("button", { name: "Pick colour" }).click();
  if (show) {
    await page.getByRole("tab", { name: "Mask", exact: true }).click();
    await page.getByRole("radio", { name: show, exact: true }).click();
    await expect(page.getByRole("button", { name: "Show mask" })).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("tab", { name: tab, exact: true }).click();
  }
  await page.waitForTimeout(500);
}

/** A Radial row for a Blur node's masks, as the Mask tab of a corrector has: the blur shows inside it. */
export const BLUR_MASKS = {
  invert: false,
  items: [{ kind: "radial", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.5], radii: [0.3, 0.2], angle_deg: 0, feather: 0.45 }],
};

/**
 * The node view of the mockup's photo with a Blur node (2) after Main, selected, on its Blur tab (`design/blur/states.jpg`): of `type` (the node's
 * other types keep their start values), with a Radial mask row or none (`masked`), and with Pick centre on (`picking`, Zoom only).
 */
export async function blurView(page: Page, opts: { type?: "soft" | "lens" | "motion" | "zoom"; masked?: boolean; picking?: boolean; more?: Record<string, unknown> } = {}): Promise<void> {
  const { type = "soft", masked = false, picking = false, more = {} } = opts;
  const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
  await openApp(page, MOCKUP);
  await configureMock(page, {
    initialSettings: {
      DSC04204: {
        nodes: { "1": { grade: MOCKUP_GRADE }, "2": { kind: "blur", name: "Blur", pos: [1, 0], type, ...(masked ? { masks: BLUR_MASKS } : {}), ...more } },
        links: [link("input", 1), link(1, 2), link(2, "output")],
      },
    } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Blur/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Blur/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("tab", { name: "Blur", exact: true })).toHaveAttribute("aria-selected", "true");
  if (picking) await page.getByRole("complementary", { name: "Tools" }).getByRole("button", { name: "Pick centre" }).click();
  await page.waitForTimeout(500);
}

/**
 * The node view of the mockup's photo with a Relight node (2) after Main, selected, on its Relight tab (`docs/36` §2.8, `design/relight/`): of the light `type` (a partial `light`
 * group of the node's settings sets the rest), with Pick position or Pick target on (`picking`), and with the surface in the state of `surface`: the mock's own (ready), or "finding" or
 * "failed" said by the core (`surface_state`).
 */
export async function relightView(
  page: Page,
  opts: { light?: Record<string, unknown>; more?: Record<string, unknown>; picking?: "position" | "target"; surface?: "finding" | "failed"; tab?: "Relight" | "Light" | "Colour" | "Curve" | "Mask"; query?: Record<string, string | number> } = {},
): Promise<void> {
  const { light = {}, more = {}, picking, surface, tab = "Relight", query = {} } = opts;
  const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
  await openApp(page, { ...MOCKUP, ...query });
  await configureMock(page, {
    initialSettings: {
      DSC04204: {
        nodes: { "1": { grade: MOCKUP_GRADE }, "2": { kind: "relight", name: "Relight", pos: [1, 0], light, ...more } },
        links: [link("input", 1), link(1, 2), link(2, "output")],
      },
    } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Relight/ }).click();
  await expect(page.getByRole("button", { name: /^Node 2, Relight/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("tab", { name: "Relight", exact: true })).toHaveAttribute("aria-selected", "true");
  if (surface) {
    // The core's word for the photo (`surface_state`); DSC04204 is photo 4 on the mock.
    await page.evaluate(
      (phase) =>
        window.__yellowmoon!.mockApi.emitEvent("surface_state", {
          photo_id: 4,
          phase,
          message: phase === "failed" ? "The surface can't be made: the surface model did not finish." : null,
        } as never),
      surface,
    );
  }
  if (tab !== "Relight") await page.getByRole("tab", { name: tab, exact: true }).click();
  if (picking) await page.getByRole("complementary", { name: "Tools" }).getByRole("button", { name: picking === "position" ? "Pick position" : "Pick target" }).click();
  await page.waitForTimeout(500);
}

/** A Spot removal as the settings hold it (`docs/37` §6.1). */
export const removalSpot = (id: number, center: [number, number], radius = 0.004, more: Record<string, unknown> = {}) => ({
  id,
  select: { kind: "spot", center, radius, grow: 0 },
  method: "auto",
  source: { mode: "auto" },
  variant: 0,
  edge: 30,
  enabled: true,
  ...more,
});

/** A Brush removal of one stroke along `points`, at the Removal Brush's starting size. */
export const removalBrush = (id: number, points: Array<[number, number]>, size = 0.008) => ({
  ...removalSpot(id, [0, 0]),
  select: { kind: "brush", strokes: [{ size, hardness: 0.5, erase: false, points }], grow: 0, refine: 0 },
});

/** An Object removal: two clicks on the hill, at its starting Grow and Refine edges. */
export const removalObject = (id: number, points: Array<[number, number, boolean]> = [[0.5, 0.7, true]]) => ({
  ...removalSpot(id, [0, 0]),
  select: { kind: "object", points, box: null, grow: 0.2, refine: 0.5 },
});

/** What `removal_state` says of one removal, over a made one. */
export type RemovalWord = { phase?: "finding" | "ready" | "failed"; reason?: string | null; message?: string | null; retry?: boolean; resolved?: "heal" | "fill"; skin?: string | null; source?: [number, number] | null; hole?: Array<Array<[number, number]>> };

/**
 * The node view of the mockup's photo with an Object Removal node (2) after Main, selected, on its Removal tab (`docs/37` §2, `design/object-removal/`). `removals` are
 * the node's; `words` is what the core's `removal_state` says of them by id (a removal it does not name is shown as ready); `progress` is the running pass.
 */
/** The core's word for the removals of node 2 (DSC04204 is photo 4 on the mock): each is ready and healed unless `words` says otherwise. */
export async function sayRemovals(page: Page, ids: unknown[], words: Record<number, RemovalWord> = {}, progress: { done: number; total: number } | null = null): Promise<void> {
  await page.evaluate(
    ([list, said, running]) => {
      const rows = list.map((id) => ({ id, phase: "ready", reason: null, message: null, retry: false, resolved: "heal", skin: null, pieces: null, source: null, hole: [], ...(said[id as number] ?? {}) }));
      window.__yellowmoon!.mockApi.emitEvent("removal_state", { photo_id: 4, progress: running, nodes: [{ node: 2, removals: rows }] } as never);
    },
    [ids, words, progress] as const,
  );
}

export async function removalView(
  page: Page,
  opts: {
    removals?: ReadonlyArray<{ id: number }>;
    words?: Record<number, RemovalWord>;
    progress?: { done: number; total: number };
    tool?: "Click object" | "Brush" | "Spot";
    select?: number;
    query?: Record<string, string | number>;
  } = {},
): Promise<void> {
  const { removals = [], words, progress, tool, select, query = {} } = opts;
  const link = (from: number | "input", to: number | "output") => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
  await openApp(page, { ...MOCKUP, ...query });
  await configureMock(page, {
    initialSettings: {
      DSC04204: {
        nodes: { "1": { grade: MOCKUP_GRADE }, "2": { kind: "removal", name: "Object Removal", pos: [1, 0], removals: { set: removals } } },
        links: [link("input", 1), link(1, 2), link(2, "output")],
      },
    } as never,
  });
  await openPhotos(page);
  await showUpdateReady(page);
  await page.getByRole("tab", { name: "Light", exact: true }).click();
  await page.getByRole("button", { name: "Nodes", exact: true }).click();
  await page.getByRole("button", { name: /^Node 2, Object Removal/ }).click();
  await expect(page.getByRole("tab", { name: "Removal", exact: true })).toHaveAttribute("aria-selected", "true");
  if (words || progress) {
    await sayRemovals(page, removals.map((r) => r.id), words, progress);
  }
  const card = page.getByRole("complementary", { name: "Tools" }).getByRole("region", { name: "Tools" });
  if (tool) await card.getByRole("radio", { name: tool, exact: true }).click();
  if (select !== undefined) await page.getByRole("button", { name: new RegExp(`^Removal ${select}, `) }).click();
  await expect(page.locator("[data-removal-handles]")).toBeVisible();
  // The panel's entrance has run to its end (the looping ones, a spinner, do not count).
  await page.waitForFunction(() => document.getAnimations().every((a) => a.playState !== "running" || a.effect?.getTiming().iterations === Infinity));
}

/** The outline the core gives for the Object removal of the states (a ring of the photo frame). */
export const REMOVAL_HOLE: Array<[number, number]> = [[0.44, 0.66], [0.5, 0.63], [0.57, 0.67], [0.56, 0.75], [0.48, 0.77], [0.43, 0.72]];
/** A spot on the sky, a Heal lower down, a stroke along the foot of the hill and an Object: one of each kind of mark. */
export const REMOVAL_LIST = [
  removalSpot(1, [0.22, 0.16]),
  removalSpot(2, [0.63, 0.2], 0.012, { method: "heal" }),
  removalBrush(3, [[0.16, 0.86], [0.3, 0.84], [0.46, 0.87]]),
  removalObject(4),
];

export const STATES: readonly PageState[] = [
  ["01-start-empty", (p) => start(p)],
  [
    "02-start-developing",
    async (p) => {
      await start(p, { mockHold: 5.4, mockLooks: 0 });
      await p.getByRole("button", { name: "Open files…" }).click();
      await expect(p.getByRole("list", { name: "Photos being developed" }).getByText("Ready", { exact: true })).toHaveCount(5);
    },
  ],
  [
    "03-start-ready",
    async (p) => {
      await start(p);
      await p.getByRole("button", { name: "Open files…" }).click();
      await expect(p.getByRole("heading", { level: 2, name: "12 photos ready" })).toBeVisible();
    },
  ],
  [
    "04-start-no-arw",
    async (p) => {
      await start(p);
      await dropFiles(p, ["holiday.jpg", "notes.txt"]);
      await expect(p.getByRole("alert")).toBeVisible();
    },
  ],
  ["05-wizard-1-choose", (p) => wizard(p)],
  [
    "06-wizard-2-get-files",
    async (p) => {
      await wizard(p);
      await wizardNext(p).click();
      await p.getByRole("switch", { name: "Watch my Downloads folder" }).click();
      await expect(p.getByText("Watching Downloads for Look Library · LogC4…")).toBeVisible();
    },
  ],
  [
    "07-wizard-3-recognise",
    async (p) => {
      await wizard(p);
      await toRecognise(p, LL4, LL3, "Warm_Film.cube");
    },
  ],
  [
    "08-wizard-4-importing",
    async (p) => {
      await wizard(p, { mockImportHold: 40 });
      await toRecognise(p, LL4);
      await wizardNext(p).click();
      await expect(p.getByText("of 87 files")).toBeVisible();
    },
  ],
  [
    "09-wizard-5-finish",
    async (p) => {
      await wizard(p);
      await toRecognise(p, LL4);
      await wizardNext(p).click();
      await expect(p.getByRole("heading", { level: 1, name: "Imported" })).toBeVisible({ timeout: 15_000 });
      await wizardNext(p).click();
      await expect(p.getByRole("heading", { level: 1, name: "87 looks ready" })).toBeVisible();
      await expect(p.locator(".ym-wizard__tile-picture img")).toHaveCount(7);
    },
  ],
  [
    "10-tab-look",
    async (p) => {
      await photos(p);
      await lookTilesLoaded(p);
    },
  ],
  ["11-tab-light", async (p) => (await photos(p), tab(p, "Light"))],
  ["12-tab-colour", async (p) => (await photos(p), tab(p, "Colour"))],
  ["13-tab-detail", async (p) => (await photos(p), tab(p, "Detail"))],
  ["14-tab-curve", async (p) => (await photos(p), tab(p, "Curve"))],
  ["15-tab-raw", async (p) => (await photos(p), tab(p, "RAW"))],
  [
    "16-mode-crop",
    async (p) => {
      await photos(p);
      await p.getByRole("button", { name: "Crop", exact: true }).click();
      await p.waitForTimeout(500);
    },
  ],
  [
    "17-mode-pick-white",
    // Pick white is a row of the Colour tab's White balance card (docs/23 section 8): the toggle pressed, the hint as a pill on the photo
    // and the crosshair under the pointer. The header has nothing of it.
    async (p) => {
      await photos(p);
      await tab(p, "Colour");
      await p.getByRole("button", { name: "Pick white", exact: true }).click();
      await expect(p.getByText("Click something neutral: grey or white. Esc cancels.")).toBeVisible();
      await p.mouse.move(420, 300);
      await p.waitForTimeout(300);
    },
  ],
  [
    "18-before-on",
    async (p) => {
      await photos(p);
      await p.getByRole("button", { name: "Before", exact: true }).click();
      await expect(p.getByText("Before · camera default")).toBeVisible();
    },
  ],
  [
    "19-pixel-readout",
    async (p) => {
      await photos(p);
      await p.keyboard.down("Alt");
      await p.mouse.move(380, 330);
      await p.mouse.move(420, 320);
      await p.locator(".ym-photo-cell__readout").waitFor({ timeout: 5000 }).catch(() => undefined);
      await p.waitForTimeout(300);
    },
  ],
  [
    "20-dialog-preferences",
    async (p) => {
      await photos(p);
      await p.keyboard.press("Meta+,");
      await expect(p.getByRole("dialog", { name: "Preferences" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  [
    "21-dialog-import-cube",
    async (p) => {
      await photos(p);
      await p.evaluate(() => {
        const { mockApi } = window.__yellowmoon!;
        mockApi.queueChoice("files", ["~/LUTs/Warm_Film.cube", "~/LUTs/Cool_Day.cube"]);
        mockApi.emitEvent("menu_action", { action: "import_cube" });
      });
      await expect(p.getByRole("dialog", { name: "Import LUTs and look files" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  [
    "22-dialog-about",
    async (p) => {
      await photos(p);
      await p.evaluate(() => window.__yellowmoon!.mockApi.emitEvent("menu_action", { action: "about" }));
      await expect(p.getByRole("dialog", { name: "About Yellowmoon" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  [
    "23-dialog-close-session",
    async (p) => {
      await exportPanel(p, { ...MOCKUP, mockExportHold: 1.45 });
      await p.getByRole("button", { name: /^Export 3 photos/ }).click();
      await p.waitForTimeout(600);
      await p.keyboard.press("Meta+w");
      await expect(p.getByRole("dialog")).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  [
    "24-error-bar",
    async (p) => {
      await start(p);
      await failNext(p, "openDialog", { scope: "open", message: "That folder can't be read. Choose another." });
      await p.getByRole("button", { name: "Open folder…" }).click();
      await expect(p.getByRole("alert")).toBeVisible();
    },
  ],
  ["25-export-jpeg", (p) => exportPanel(p)],
  ["26-export-tiff", async (p) => (await exportPanel(p), format(p, "TIFF"))],
  ["27-export-png", async (p) => (await exportPanel(p), format(p, "PNG"))],
  ["28-export-dng", async (p) => (await exportPanel(p), format(p, "DNG"))],
  [
    "29-export-running",
    async (p) => {
      await exportPanel(p, { ...MOCKUP, mockExportHold: 1.45 });
      await p.getByRole("button", { name: /^Export 3 photos/ }).click();
      await p.waitForTimeout(900);
    },
  ],
  // The same run with the panel closed: the Export cell of the header carries the progress strip.
  [
    "30-export-running-strip",
    async (p) => {
      await exportPanel(p, { ...MOCKUP, mockExportHold: 1.45 });
      await p.getByRole("button", { name: /^Export 3 photos/ }).click();
      await p.waitForTimeout(600);
      await p.getByRole("button", { name: "← Back to photos" }).click();
      await expect(p.locator("[data-export-strip]")).toBeVisible();
    },
  ],
  // Colour › Colour warp (the owner's request of 2026-10-17): the card with two moving pins and a lock, and Pick colour on the photo.
  ["31-colour-warp", (p) => colourWarp(p)],
  [
    "32-mode-pick-colour",
    async (p) => {
      await colourWarp(p);
      await p.getByRole("button", { name: "Pick colour", exact: true }).click();
      await expect(p.getByText("Click a colour in the photo.")).toBeVisible();
      await p.mouse.move(420, 300);
      await p.waitForTimeout(300);
    },
  ],
  // Apple Auto (docs/19 sections 2 and 10), on a Mac where it is available: the Automatic card with a row for each value Apple's answer
  // set, its line and the plan; Preferences with the row "Auto grading" and the instructions under it; and the instructions edited, with
  // Reset to default enabled next to the field.
  [
    "33-tab-look-apple-auto",
    async (p) => {
      await photos(p, { ...MOCKUP, mockAppleAuto: "answered" });
      await expect(p.getByText("Set with Apple Intelligence.")).toBeVisible();
    },
  ],
  [
    "34-dialog-preferences-apple-auto",
    async (p) => {
      await photos(p, { ...MOCKUP, mockAppleAuto: "answered" });
      await p.keyboard.press("Meta+,");
      await expect(p.getByRole("combobox", { name: "Auto grading" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  [
    "35-dialog-preferences-apple-instructions",
    async (p) => {
      await photos(p, { ...MOCKUP, mockAppleAuto: "answered" });
      await p.keyboard.press("Meta+,");
      const field = p.getByRole("textbox", { name: "Instructions for Apple Intelligence" });
      await field.fill("Grade this photo as a warm, quiet documentary still. Keep skin natural and the blacks soft.");
      await field.blur();
      const reset = p.getByRole("button", { name: "Reset to default" });
      await expect(reset).toBeEnabled();
      await reset.scrollIntoViewIfNeeded();
      await p.waitForTimeout(400);
    },
  ],
  // Auto crop (docs/20 section 1, the owner's request of 2026-10-22): the Crop panel with the Frame card's AUTO on, the photo levelled by
  // the mock's 1.4°, its frame drawn over it, and the note under the card.
  [
    "36-crop-auto",
    async (p) => {
      await photos(p);
      await p.getByRole("button", { name: "Crop", exact: true }).click();
      await p.getByRole("button", { name: "Auto crop" }).click();
      await expect(p.getByText("Levelled by 1.4°.")).toBeVisible();
      await p.waitForTimeout(500);
    },
  ],
  // The Lens tab (docs/21 section 1, the owner's request of 2026-10-25): the list of seven lenses with Default chosen and the amounts at
  // 0; Petzval chosen, with its start amounts on the sliders; and the lens data missing (one row off, the sliders off, the note).
  ["37-tab-lens", async (p) => (await photos(p), tab(p, "Lens"))],
  [
    "38-tab-lens-chosen",
    async (p) => {
      await photos(p);
      await tab(p, "Lens");
      await p.getByRole("radio", { name: /^Petzval / }).click();
      await expect(p.getByRole("textbox", { name: "Edges value" })).toHaveValue("70");
      await p.waitForTimeout(300);
    },
  ],
  [
    "39-tab-lens-missing",
    async (p) => {
      await photos(p, { ...MOCKUP, mockLenses: 0 });
      await tab(p, "Lens");
      await expect(p.getByText("Lens data are missing, so lenses can't be used.")).toBeVisible();
    },
  ],
  // The Auto providers (docs/22 section 12.9): Preferences with every provider listed (Apple Intelligence available, Claude Code
  // available, Antigravity signed out) and the dropdown open, with Claude Code the saved choice; and the consent dialog over Preferences
  // when Claude Code is chosen for the first time.
  [
    "40-dialog-preferences-providers",
    async (p) => {
      await photos(p, { ...MOCKUP, mockProviders: "apple,claude,agy:signed_out", mockAutoProvider: "claude", mockConsent: "claude", mockAppleAuto: "answered" });
      await p.keyboard.press("Meta+,");
      const select = p.getByRole("combobox", { name: "Auto grading" });
      await expect(select).toHaveText("Claude Code");
      await select.click();
      await expect(p.getByRole("option", { name: "Antigravity (agy), experimental, not signed in" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  [
    "41-dialog-consent",
    async (p) => {
      await photos(p, { ...MOCKUP, mockProviders: "apple,claude,agy:signed_out", mockAppleAuto: "answered" });
      await p.keyboard.press("Meta+,");
      await p.getByRole("combobox", { name: "Auto grading" }).click();
      await p.getByRole("option", { name: "Claude Code" }).click();
      await expect(p.getByRole("dialog", { name: "Send photos to Claude Code?" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  // The node view (docs/23 section 7.1, N-07 and N-08; screen 05 of design/nodes), opened with the Nodes button: the photo on top, the divider, the
  // graph under it with its toolbar, Main between the Input and the Output with its ports and the line under its link, the zoom control, the
  // photo switcher in place of the filmstrip, the panel as before.
  [
    "42-nodes-default",
    async (p) => {
      await photos(p);
      // The node view opens on the node and the tab of the simple view's tab: Light is Main's (N-09, `docs/23` §7.5).
      await tab(p, "Light");
      await p.getByRole("button", { name: "Nodes", exact: true }).click();
      await expect(p.getByRole("separator", { name: "Resize the graph" })).toBeVisible();
      await expect(p.getByRole("group", { name: "Photos" })).toContainText("4 of 12");
      await expect(p.locator('[data-node-card="1"]')).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // The Add node menu over the graph (screen 06): Mountain selected in the graded graph, the menu opened upward from the button.
  [
    "43-nodes-add-node",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 2);
      await p.getByRole("button", { name: "Add node" }).click();
      await expect(p.getByRole("menu", { name: "Add node" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  // The graph with every state a card has (N-08): a masked card with both mask glyphs, a bypassed one, one that is not connected to the output
  // (dimmed), a key link in the mask accent and the Input selected.
  [
    "51-nodes-graph-states",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 3);
      await p.keyboard.press("b");
      await expect(p.locator('[data-node-card="3"]')).toHaveAccessibleName(/bypassed/);
      // Sky's key feeds Warmth's key input; Sky's picture comes from Main, which leaves Mountain with nothing after it (dead).
      const from = await p.locator('.ym-port__hit[data-port-node="3"][data-port-name="key"][data-port-side="out"]').boundingBox();
      const to = await p.locator('.ym-port__hit[data-port-node="4"][data-port-name="key"][data-port-side="in"]').boundingBox();
      await p.mouse.move(from!.x + from!.width / 2, from!.y + from!.height / 2);
      await p.mouse.down();
      await p.mouse.move(to!.x + to!.width / 2, to!.y + to!.height / 2, { steps: 10 });
      await p.mouse.up();
      await expect(p.locator('.react-flow__edge[data-id="3.key>4.key"]')).toHaveCount(1);
      const main = await p.locator('.ym-port__hit[data-port-node="1"][data-port-name="picture"][data-port-side="out"]').boundingBox();
      const sky = await p.locator('.ym-port__hit[data-port-node="3"][data-port-name="picture"][data-port-side="in"]').boundingBox();
      await p.mouse.move(main!.x + main!.width / 2, main!.y + main!.height / 2);
      await p.mouse.down();
      await p.mouse.move(sky!.x + sky!.width / 2, sky!.y + sky!.height / 2, { steps: 10 });
      await p.mouse.up();
      await expect(p.locator('[data-node-card="2"]')).toHaveAccessibleName(/not connected/);
      await p.waitForTimeout(300);
    },
  ],
  // A selected link (N-08): thick and yellow, with the Delete link menu from a right click on it.
  [
    "52-nodes-link-selected",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 2);
      const a = await p.locator('.ym-port__hit[data-port-node="2"][data-port-name="picture"][data-port-side="out"]').boundingBox();
      const b = await p.locator('.ym-port__hit[data-port-node="3"][data-port-name="picture"][data-port-side="in"]').boundingBox();
      const at = { x: (a!.x + a!.width / 2 + b!.x + b!.width / 2) / 2, y: a!.y + a!.height / 2 };
      await p.mouse.click(at.x, at.y, { button: "right" });
      await expect(p.getByRole("menuitem", { name: "Delete link" })).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // The node's panel (docs/23 section 7.5, N-09): the Input's Colour tab with the White balance card (screen 10 of design/nodes), a corrector's
  // Light tab with the trim card (screen 06) and its Colour tab with Temperature and tint and the Colour warp (screen 09), and the Output's
  // Look tab (screen 11). The graph is the graded one of the mockups, with the node on the graph selected.
  [
    "53-nodes-input-colour",
    async (p) => {
      await nodeViewOfGradedPhoto(p, "input");
      await tab(p, "Colour");
      await expect(p.getByRole("button", { name: "Pick white" })).toBeVisible();
    },
  ],
  [
    "54-nodes-corrector-light",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 2);
      await expect(p.getByRole("slider", { name: "Exposure trim" })).toBeVisible();
      await expect(p.locator(".ym-histogram path").first()).toHaveAttribute("d", /L/);
    },
  ],
  [
    "55-nodes-corrector-colour",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 3);
      await tab(p, "Colour");
      await expect(p.getByRole("slider", { name: "Temperature" })).toBeVisible();
      await expect(p.locator('.ym-warp-plane:not([data-scatter-points="0"])')).toBeVisible();
    },
  ],
  [
    "56-nodes-output-look",
    async (p) => {
      await nodeViewOfGradedPhoto(p, "output");
      await expect(p.getByRole("slider", { name: "Intensity" })).toBeVisible();
    },
  ],
  // Show mask (docs/23 section 5.8 and 7.6, N-11): Mountain's Mask tab with the Masks card and the View card under it, the view on (the toolbar's
  // Show mask pressed, the Overlay segment chosen). Mountain has an Object and a Radial row; the mock draws the Radial over the photo.
  [
    "57-nodes-mask-view",
    async (p) => {
      await nodeViewOfGradedPhoto(p, 2);
      await tab(p, "Mask");
      await p.getByRole("radio", { name: "Overlay" }).click();
      await expect(p.getByRole("group", { name: "Graph tools" }).getByRole("button", { name: "Show mask" })).toHaveAttribute("aria-pressed", "true");
      await expect(p.getByRole("region", { name: "View" })).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // The Mask tab (docs/23 section 7.6, N-12). The Masks card with two rows, as screen 07b has them: an Object (Add, selected, so its ring shows) and a Radial that
  // is Subtract and inverted (its Invert pressed in the mask accent).
  [
    "58-nodes-masks-two-rows",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, ROWS_07B);
      await p.getByRole("button", { name: "Object mask, 2 points" }).click();
      await expect(p.getByRole("button", { name: "Object mask, 2 points" })).toHaveAttribute("aria-pressed", "true");
      await expect(p.getByRole("button", { name: "Invert this mask" }).nth(1)).toHaveAttribute("aria-pressed", "true");
      await p.waitForTimeout(300);
    },
  ],
  // The Add mask menu (screen 08): to the left of the panel, over the photo and the graph, with all three groups (the mock says this machine can make every kind).
  [
    "59-nodes-add-mask-menu",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, ROWS_07B, "all");
      await p.getByRole("button", { name: "Object mask, 2 points" }).click();
      await p.getByRole("button", { name: "Add mask" }).click();
      await expect(p.getByRole("menu", { name: "Add mask" })).toBeVisible();
      await expect(p.getByRole("menuitem")).toHaveCount(10);
      await p.waitForTimeout(400);
    },
  ],
  // A Linear's card with its handles on the photo (screen 09): Sky's Linear selected, the card with Angle, Feather and Opacity under the Masks card, the centre line,
  // the dashed start and end lines and the rotate handle over the photo, and the chip "MASK · LINEAR".
  [
    "60-nodes-linear-card-handles",
    async (p) => {
      await maskTabOfGradedPhoto(p, 3);
      await p.getByRole("button", { name: /^Linear mask/ }).click();
      await expect(p.getByRole("region", { name: "Linear" })).toBeVisible();
      await expect(p.getByRole("button", { name: /^Rotate the Linear mask/ })).toBeVisible();
      await expect(p.getByText("MASK · LINEAR")).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // Pick colour of a Colour range: its card with the toggle pressed, the crosshair over the photo and the hint in the header.
  [
    "61-nodes-colour-range-picking",
    async (p) => {
      await openApp(p, MOCKUP);
      await configureMock(p, {
        initialSettings: {
          DSC04204: { nodes: { "1": { grade: MOCKUP_GRADE }, ...GRADED_NODES.nodes, "4": { ...GRADED_NODES.nodes["4"], masks: { invert: false, items: [WARMTH_RANGE] } } }, links: GRADED_NODES.links },
        } as never,
      });
      await openPhotos(p);
      await showUpdateReady(p);
      await p.getByRole("tab", { name: "Light", exact: true }).click();
      await p.getByRole("button", { name: "Nodes", exact: true }).click();
      await expect(p.locator('[data-node-card="4"]')).toBeVisible();
      await p.locator('[data-node-card="4"]').click();
      await p.getByRole("tab", { name: "Mask", exact: true }).click();
      await p.getByRole("button", { name: /^Colour range mask/ }).click();
      await p.getByRole("button", { name: "Pick colour" }).click();
      await expect(p.getByRole("button", { name: "Pick colour" })).toHaveAttribute("aria-pressed", "true");
      await expect(p.getByRole("application", { name: /^Pick colour for the Colour range mask/ })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  // A Brush row (docs/23 section 7.6, N-14): its BRUSH card (Paint · Erase, Size, Hardness, then Refine edges, Feather, Grow, Opacity) with a stroke drawn by hand
  // on the photo, the cursor circle at the brush's size, the mask view on (the mock draws the stroke), and the chip "MASK · BRUSH".
  [
    "62-nodes-brush-card",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, [BRUSH_ROW]);
      await p.getByRole("button", { name: /^Brush mask/ }).click();
      await expect(p.getByRole("region", { name: "Brush" })).toBeVisible();
      await p.getByRole("radio", { name: "Overlay" }).click();
      const cell = (await p.locator("[data-viewport]").boundingBox())!;
      await p.mouse.move(cell.x + cell.width * 0.2, cell.y + cell.height * 0.7);
      await p.mouse.down();
      await p.mouse.move(cell.x + cell.width * 0.5, cell.y + cell.height * 0.55, { steps: 8 });
      await p.mouse.move(cell.x + cell.width * 0.8, cell.y + cell.height * 0.7, { steps: 8 });
      await p.mouse.up();
      await expect(p.getByRole("button", { name: "Brush mask, 1 stroke" })).toBeVisible();
      await expect(p.locator("[data-brush-layer] polyline")).toHaveCount(0);
      await expect(p.locator("[data-brush-cursor]")).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // An Object row (docs/23 section 7.6, N-18; mockup 07): its OBJECT card (Add point · Remove point · Box with its line, then Refine edges at 50, Feather, Grow, Opacity),
  // two clicks on the mountain drawn as circles with a plus, the pill "Object found · 0.4 s" from a third click, the mask view on in Overlay, and the chip "MASK · OBJECT".
  [
    "64-nodes-object-card",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, [OBJECT_ROW]);
      await p.getByRole("button", { name: /^Object mask/ }).click();
      await expect(p.getByRole("region", { name: "Object" })).toBeVisible();
      await p.getByRole("radio", { name: "Overlay" }).click();
      await expect(p.locator("[data-object-layer]")).toHaveAttribute("data-tool", "add");
      await expect(p.locator("[data-object-point]")).toHaveCount(2);
      const cell = (await p.locator("[data-viewport]").boundingBox())!;
      await p.mouse.click(cell.x + cell.width * 0.5, cell.y + cell.height * 0.68);
      await expect(p.getByText("Object found · 0.4 s")).toBeVisible();
      await expect(p.locator("[data-object-point]")).toHaveCount(3);
      await p.waitForTimeout(300);
    },
  ],
  // A Background row (docs/23 section 7.6, N-15): its BACKGROUND card (Level, Softness, then Refine edges, Feather, Grow, Opacity) with the row at "Level 50" (the photo's
  // first frame made its blur map, "Finding…" for 400 ms on the mock, before the state is taken), the mask view on in Overlay (the mock draws the sky as out of focus), and
  // the chip "MASK · BACKGROUND".
  [
    "63-nodes-background-card",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, [BACKGROUND_ROW]);
      await p.getByRole("button", { name: /^Background mask/ }).click();
      await expect(p.getByRole("region", { name: "Background" })).toBeVisible();
      await p.getByRole("radio", { name: "Overlay" }).click();
      await expect(p.getByRole("button", { name: "Background mask, Level 50" })).toBeVisible();
      await expect(p.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-background-row/);
      await p.waitForTimeout(300);
    },
  ],
  // A Subject row (docs/23 section 7.6, N-19): its SUBJECT card (Refine edges at 50, Feather, Grow, Opacity: the raster sliders and nothing else), the row at "Foreground"
  // (the core made the mask in the background, "Finding…" for 500 ms on the mock, before the state is taken), the mask view on in Overlay (the mock draws the far hill),
  // and the chip "MASK · SUBJECT".
  [
    "65-nodes-subject-card",
    async (p) => {
      await maskTabOfGradedPhoto(p, 2, [SUBJECT_ROW]);
      await p.getByRole("button", { name: /^Subject mask/ }).click();
      await expect(p.getByRole("region", { name: "Subject", exact: true })).toBeVisible();
      await p.getByRole("radio", { name: "Overlay" }).click();
      await expect(p.getByRole("button", { name: "Subject mask, Foreground" })).toBeVisible();
      await expect(p.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-vision-row/);
      await p.waitForTimeout(300);
    },
  ],
  // The Film node's screens (docs/24 section 4, task F-09; design/film 01 to 11). The Add node menu with Film under Corrector (01); the Film tab with its Stock, Exposure,
  // Strength and the credit line (02); the Stock picker as tiles, open, every tile made (04); the Print tab (05) and its paper list (05b); a slide stock on the Print
  // tab, dimmed (07); Halation (08c) and Grain (08a); the Mask tab with one Radial row (09); the Output's note (10); About with the film credit (11).
  [
    "66-film-add-node-menu",
    async (p) => {
      await photos(p);
      await p.getByRole("button", { name: "Nodes", exact: true }).click();
      await p.getByRole("button", { name: "Add node" }).click();
      await expect(p.getByRole("menuitem", { name: /Film/ })).toBeVisible();
      await p.getByRole("menuitem", { name: /Film/ }).hover();
      await p.waitForTimeout(300);
    },
  ],
  [
    "67-film-tab",
    async (p) => {
      await filmView(p);
      await expect(p.getByRole("button", { name: "Stock, Kodak Portra 400" })).toBeVisible();
      await expect(p.getByText("Colour negative · ISO 400")).toBeVisible();
    },
  ],
  [
    "68-film-stock-picker",
    async (p) => {
      await filmView(p);
      await p.getByRole("button", { name: /^Stock, / }).click();
      const picker = p.getByRole("dialog", { name: "Film stocks" });
      await expect(picker).toBeVisible();
      await expect(picker.locator("img")).toHaveCount(20, { timeout: 20000 });
      await p.waitForTimeout(400);
    },
  ],
  [
    "69-film-print-tab",
    async (p) => {
      await filmView(p, "Print");
      await expect(p.getByRole("combobox", { name: "Paper" })).toHaveText("Matching paper");
    },
  ],
  [
    "70-film-paper-list",
    async (p) => {
      await filmView(p, "Print");
      await p.getByRole("combobox", { name: "Paper" }).click();
      await expect(p.getByRole("option")).toHaveCount(7);
      await p.waitForTimeout(300);
    },
  ],
  [
    "71-film-slide-print-tab",
    async (p) => {
      await filmView(p, "Print", { film: { stock: "fujifilm_velvia_100" } });
      await expect(p.getByText("Slide film is scanned as it is. There is no print.")).toBeVisible();
    },
  ],
  [
    "72-film-halation-tab",
    async (p) => {
      await filmView(p, "Halation");
      await expect(p.getByRole("slider", { name: "Amount" })).toBeVisible();
    },
  ],
  [
    "73-film-grain-tab",
    async (p) => {
      await filmView(p, "Grain");
      await expect(p.getByRole("slider", { name: "Amount" })).toBeVisible();
    },
  ],
  [
    "74-film-mask-tab",
    async (p) => {
      await filmView(p, "Mask", {
        masks: { invert: false, items: [{ kind: "radial", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.5], radii: [0.3, 0.2], angle_deg: 0, feather: 0.45 }] },
      });
      await expect(p.getByRole("region", { name: "Masks" })).toBeVisible();
    },
  ],
  [
    "75-film-output-note",
    async (p) => {
      await filmView(p);
      await p.locator('[data-node-card="output"]').click();
      await expect(p.getByText("The look acts after the Film node. Choose Neutral to see the print as scanned.")).toBeVisible();
    },
  ],
  [
    "76-film-about",
    async (p) => {
      await filmView(p);
      await p.evaluate(() => window.__yellowmoon!.mockApi.emitEvent("menu_action", { action: "about" }));
      const dialog = p.getByRole("dialog", { name: "About Yellowmoon" });
      await expect(dialog).toBeVisible();
      await expect(dialog.getByRole("region", { name: "Film" })).toContainText("CC BY-SA 4.0");
      await p.waitForTimeout(400);
    },
  ],
  // The nodes of docs/25 (X-06; design/mixers 01 to 07 and the sheet of card states). The Add node menu with its three items live (77); a Parallel of two
  // branches with its Inputs tab (78); a Layer with its Blend tab (79) and its Mode menu open (80); the Splitter-and-combiner trio with the Splitter's Channels tab (81)
  // and the Combiner's (82); a link dragged onto a mixer's "+" (83); and a graph with a bypassed Parallel selected and a dead Layer (84).
  [
    "77-mixers-add-node-menu",
    async (p) => {
      await mixerView(p, PARALLEL_GRAPH, 4);
      await p.getByRole("button", { name: "Add node" }).click();
      await expect(p.getByRole("menuitem", { name: /^Splitter and combiner/ })).toBeVisible();
      await p.getByRole("menuitem", { name: /^Parallel/ }).hover();
      await p.waitForTimeout(300);
    },
  ],
  [
    "78-mixers-parallel-inputs",
    async (p) => {
      await mixerView(p, PARALLEL_GRAPH, 4);
      await expect(p.getByRole("tab", { name: "Inputs" })).toHaveAttribute("aria-selected", "true");
    },
  ],
  [
    "79-mixers-layer-blend",
    async (p) => {
      await mixerView(p, LAYER_GRAPH, 5);
      await expect(p.getByRole("tab", { name: "Blend" })).toHaveAttribute("aria-selected", "true");
    },
  ],
  [
    "80-mixers-layer-mode-menu",
    async (p) => {
      await mixerView(p, LAYER_GRAPH, 5);
      await p.getByRole("combobox", { name: "Blend mode" }).click();
      await expect(p.getByRole("option")).toHaveCount(7);
      await p.waitForTimeout(300);
    },
  ],
  [
    "81-mixers-splitter-channels",
    async (p) => {
      await mixerView(p, TRIO_GRAPH, 2);
      await expect(p.getByRole("tab", { name: "Channels" })).toHaveAttribute("aria-selected", "true");
    },
  ],
  [
    "82-mixers-combiner-channels",
    async (p) => {
      await mixerView(p, TRIO_GRAPH, 6);
      await expect(p.getByText(/^Makes one picture/)).toBeVisible();
    },
  ],
  [
    "83-mixers-link-to-plus",
    async (p) => {
      await mixerView(p, PARALLEL_GRAPH, 4);
      const from = (await p.locator('.ym-port__hit[data-port-node="3"][data-port-name="picture"][data-port-side="out"]').boundingBox())!;
      const plus = (await p.locator('.ym-port__hit[data-port-node="4"][data-port-name="picture.3"][data-port-side="in"]').boundingBox())!;
      await p.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
      await p.mouse.down();
      await p.mouse.move(plus.x + plus.width / 2, plus.y + plus.height / 2, { steps: 12 });
      await expect(p.locator('.ym-port[data-plus="true"][data-hover]')).toHaveCount(1);
      await p.waitForTimeout(200);
    },
  ],
  [
    "84-mixers-card-states",
    async (p) => {
      // A bypassed Parallel selected, a dead Layer (the Output does not need it) and a Combiner with an input left unlinked.
      const graph = {
        nodes: { ...PARALLEL_GRAPH.nodes, "4": { kind: "parallel", pos: [2, 0], bypass: true }, "5": { kind: "layer", pos: [2, 1.6] } },
        links: [...PARALLEL_GRAPH.links, ...mixerLinks([[1, 5, "picture.1"], [3, 5, "picture.2"]])],
      };
      await mixerView(p, graph, 4);
      await expect(p.locator(".ym-gnode[data-bypass]")).toHaveCount(1);
      await expect(p.locator(".ym-gnode[data-dead]")).toHaveCount(1);
    },
  ],
  // The simple view of a photo that has four nodes (docs/23 section 6, N-07; screen 04 of design/nodes): the notice under the tab row, with
  // Open nodes at the end of its text, and the nodes glyph on the photo's thumbnail. The Light tab, as the mockup has it.
  [
    "49-simple-has-nodes",
    async (p) => {
      await photosWithNodes(p);
      await tab(p, "Light");
      await expect(p.getByText("This photo has 4 nodes.", { exact: false })).toBeVisible();
      await expect(p.locator(".ym-filmstrip__nodes")).toHaveCount(1);
    },
  ],
  // Pick white in the Colour tab (docs/23 section 8, N-06), started with W from the Look tab, with "Rendering on the CPU" under its hint:
  // the two glass pills of the photo cell, one above the other. (State 17 is the same screen without the CPU note.)
  [
    "50-colour-picking-white",
    async (p) => {
      await photos(p);
      await p.keyboard.press("w");
      await expect(p.getByText("Click something neutral: grey or white. Esc cancels.")).toBeVisible();
      await p.evaluate(() => window.__yellowmoon!.mockApi.emitEvent("viewport_busy", { busy: true, cpu: true, finding: false }));
      await expect(p.getByText("Rendering on the CPU")).toBeVisible();
      await p.waitForTimeout(300);
    },
  ],
  // The Presets card (docs/30 section 9.1, the Look tab's last card), scrolled to its end: fourteen presets, six tiles, Show all 14, a damaged file.
  [
    "85-presets-card",
    async (p) => {
      await photos(p, { ...MOCKUP, mockPresets: 14, mockPresetsDamaged: 1 });
      await expect(p.getByRole("region", { name: "Presets" }).getByRole("button", { name: / preset$/ })).toHaveCount(6);
      await p.locator(".ym-tools__scroll").evaluate((el) => {
        el.scrollTop = el.scrollHeight;
      });
      await p.waitForTimeout(300);
    },
  ],
  // The Save preset dialog (docs/30 section 9.3) over the Look tab, with the name filled in.
  [
    "86-dialog-save-preset",
    async (p) => {
      await photos(p, { ...MOCKUP, mockPresets: 14 });
      await p.getByRole("region", { name: "Presets" }).getByRole("button", { name: "Save…" }).click();
      const dialog = p.getByRole("dialog", { name: "Save preset" });
      await expect(dialog).toBeVisible();
      await dialog.getByRole("textbox", { name: "Name" }).fill("Warm evening");
      await p.waitForTimeout(400);
    },
  ],
  // The same dialog asking "Replace Warm evening?" (docs/30 section 9.3).
  [
    "87-dialog-replace-preset",
    async (p) => {
      await photos(p, { ...MOCKUP, mockPresets: 14 });
      await p.getByRole("region", { name: "Presets" }).getByRole("button", { name: "Save…" }).click();
      const dialog = p.getByRole("dialog", { name: "Save preset" });
      await dialog.getByRole("textbox", { name: "Name" }).fill("Warm evening");
      await dialog.getByRole("checkbox", { name: "Light" }).check();
      await p.keyboard.press("Enter");
      await expect(p.getByRole("dialog", { name: "Replace Warm evening?" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  // An album open and edited (docs/31 section 6): the folder cell reads "Lisbon" and "12 photos · edited".
  [
    "88-album-edited",
    async (p) => {
      await openApp(p, { mockAlbum: "Lisbon" });
      await dropFiles(p, ["Lisbon.ymalbum"]);
      await expect(p.getByRole("heading", { level: 2, name: /ready$/ })).toBeVisible();
      await p.getByRole("button", { name: /Open photos/ }).click();
      await expect(p.getByRole("tab", { name: "Look" })).toBeVisible();
      await p.keyboard.press("p");
      await expect(p.locator(".ym-brand-sub")).toContainText("edited");
      await showUpdateReady(p);
      await p.waitForTimeout(300);
    },
  ],
  // "Save changes to the album Lisbon?" (docs/31 section 6; the app's own dialog in the browser, macOS's alert in the shell).
  [
    "89-dialog-album-question",
    async (p) => {
      await openApp(p, { mockAlbum: "Lisbon" });
      await dropFiles(p, ["Lisbon.ymalbum"]);
      await expect(p.getByRole("heading", { level: 2, name: /ready$/ })).toBeVisible();
      await p.getByRole("button", { name: /Open photos/ }).click();
      await expect(p.getByRole("tab", { name: "Look" })).toBeVisible();
      await p.keyboard.press("p");
      await expect(p.locator(".ym-brand-sub")).toContainText("edited");
      await p.keyboard.press("Meta+w");
      await expect(p.getByRole("dialog", { name: "Save changes to the album Lisbon?" })).toBeVisible();
      await p.waitForTimeout(400);
    },
  ],
  // The Colour Uniform node (docs/32, design/colour-uniform): the Compress tab with a picked target, with no target and Pick colour on, and the Mask tab with its Colour range row.
  ["90-uniform-compress", (p) => uniformView(p)],
  ["91-uniform-pick-empty", (p) => uniformView(p, { picked: false, picking: true })],
  ["92-uniform-mask-tab", (p) => uniformView(p, { tab: "Mask" })],
  // The Blur node (docs/33, design/blur): the Blur tab of each type, and Zoom with Pick centre on.
  ["93-blur-soft", (p) => blurView(p)],
  ["94-blur-lens", (p) => blurView(p, { type: "lens", masked: true })],
  ["95-blur-motion", (p) => blurView(p, { type: "motion" })],
  ["96-blur-zoom", (p) => blurView(p, { type: "zoom", more: { zoom: { amount: 40, center: [0.35, 0.4] } } })],
  ["97-blur-zoom-pick", (p) => blurView(p, { type: "zoom", picking: true })],
  // The Relight node (docs/36, design/relight): the Relight tab of each type, Point's and Spot's picks, the head while the surface is made and when it can't be.
  ["120-relight-directional", (p) => relightView(p)],
  ["121-relight-point", (p) => relightView(p, { light: { type: "point", point: { position: [0.62, 0.4], reach: 25 } } })],
  ["122-relight-spot", (p) => relightView(p, { light: { type: "spot", spot: { position: [0.25, 0.3], target: [0.6, 0.6] } } })],
  ["123-relight-fill", (p) => relightView(p, { light: { type: "fill" } })],
  ["124-relight-point-pick", (p) => relightView(p, { light: { type: "point" }, picking: "position" })],
  ["125-relight-finding", (p) => relightView(p, { surface: "finding" })],
  ["126-relight-failed", (p) => relightView(p, { surface: "failed" })],
  // The Object Removal node (docs/37, design/object-removal): the empty node, a list of each kind, the Brush and Object tools, the pass running, the two kinds of failure,
  // Show spots, the tool turned off with Esc and a Fill.
  ["127-removal-new", (p) => removalView(p)],
  [
    "128-removal-list",
    (p) => removalView(p, { removals: REMOVAL_LIST, select: 2, words: { 2: { source: [0.08, 0.05] }, 3: { resolved: "heal" }, 4: { resolved: "fill", hole: [REMOVAL_HOLE] } } }),
  ],
  ["129-removal-brush-tool", (p) => removalView(p, { removals: REMOVAL_LIST, tool: "Brush", select: 3 })],
  ["130-removal-object-tool", (p) => removalView(p, { removals: REMOVAL_LIST, tool: "Click object", select: 4, words: { 4: { resolved: "fill", hole: [REMOVAL_HOLE] } } })],
  ["131-removal-finding", (p) => removalView(p, { removals: REMOVAL_LIST, progress: { done: 1, total: 2 }, words: { 3: { phase: "finding" }, 4: { phase: "finding" } } })],
  [
    "132-removal-too-big",
    (p) => removalView(p, { removals: REMOVAL_LIST, words: { 4: { phase: "failed", reason: "too_big", message: "This area is too big to remove. Mark a smaller part, or remove it in pieces." } } }),
  ],
  [
    "133-removal-try-again",
    (p) => removalView(p, { removals: REMOVAL_LIST, select: 1, words: { 1: { phase: "failed", message: "The picture for this removal could not be read. Try again.", retry: true } } }),
  ],
  [
    "134-removal-show-spots",
    async (p) => {
      await removalView(p, { removals: REMOVAL_LIST, select: 1 });
      await p.getByRole("button", { name: "Show spots" }).click();
      await expect(p.locator(".ym-photo-cell__image")).toHaveAttribute("src", /data-mask-view/);
    },
  ],
  [
    "135-removal-tool-off",
    async (p) => {
      await removalView(p, { removals: REMOVAL_LIST });
      await p.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
      await p.keyboard.press("Escape");
      await expect(p.getByText("The tool is off. Click a tool to use it again.")).toBeVisible();
    },
  ],
  ["136-removal-fill", (p) => removalView(p, { removals: [removalSpot(1, [0.55, 0.62], 0.03, { method: "fill" })], words: { 1: { resolved: "fill" } } })],
  // The Reference Grade container (docs/35, AG-05): its closed card selected with the Nodes card in the panel, the view inside it with the
  // breadcrumb and the first inner node selected, and the same while a grade runs (the inside read only, the badge "Grading · 3 of 6").
  ["103-agent-closed", async (p) => (await containerView(p), await showUpdateReady(p))],
  ["104-agent-inside", async (p) => (await containerView(p), await enterContainer(p), await showUpdateReady(p))],
  [
    "105-agent-inside-grading",
    async (p) => {
      await containerView(p);
      await setGradeRun(p, 4, 2, { kind: "grading", round: 3, of: 6 });
      await enterContainer(p);
      await showUpdateReady(p);
    },
  ],
  // The panel of a Reference Grade (docs/35 §8, AG-10): the Grade tab empty, while it runs, done and in error, Rounds, Nodes, the consent question and the Add node menu with and without a program.
  ["106-agent-grade-empty", async (p) => (await agentPanel(p, AGENT_PROGRAM, { inner: 0, summary: "" }), await showUpdateReady(p))],
  [
    "107-agent-grading",
    async (p) => {
      await agentPanel(p, { ...AGENT_PROGRAM, mockGrade: "ms:0,hold:2" }, { inner: 0, summary: "" });
      await chooseMockReference(p);
      await pressGrade(p);
      await expect(p.getByTestId("grade-stage")).toContainText("Asking Claude Code");
      await showUpdateReady(p);
    },
  ],
  [
    "108-agent-grade-done",
    async (p) => {
      await agentPanel(p, { ...AGENT_PROGRAM, mockGrade: "ms:0" }, { inner: 0, summary: "" });
      await chooseMockReference(p);
      await pressGrade(p);
      await expect(p.getByText("Graded in 3 rounds")).toBeVisible();
      await showUpdateReady(p);
    },
  ],
  [
    "109-agent-grade-error",
    async (p) => {
      await agentPanel(p, { ...AGENT_PROGRAM, mockGrade: "ms:0,error,small" }, { inner: 0, summary: "" });
      await chooseMockReference(p);
      await pressGrade(p);
      await expect(p.getByText(/reported a rate limit/)).toBeVisible();
      await showUpdateReady(p);
    },
  ],
  [
    "110-agent-rounds",
    async (p) => {
      await agentPanel(p, { ...AGENT_PROGRAM, mockGrade: "ms:0" }, { inner: 0, summary: "" });
      await chooseMockReference(p);
      await pressGrade(p);
      await expect(p.getByText("Graded in 3 rounds")).toBeVisible();
      await p.getByRole("tab", { name: "Rounds", exact: true }).click();
      await expect(p.getByRole("list", { name: "Rounds" }).getByRole("listitem")).toHaveCount(4);
      await showUpdateReady(p);
    },
  ],
  [
    "111-agent-nodes",
    async (p) => {
      await agentPanel(p, AGENT_PROGRAM, {});
      await p.getByRole("tab", { name: "Nodes", exact: true }).click();
      await expect(p.getByRole("list", { name: "Nodes" }).getByRole("button")).toHaveCount(3);
      await showUpdateReady(p);
    },
  ],
  [
    "112-agent-consent",
    async (p) => {
      await agentPanel(p, { ...AGENT_PROGRAM, mockGradeConsent: "agy", mockGrade: "ms:0" }, { inner: 0, summary: "" });
      await chooseMockReference(p);
      await pressGrade(p);
      await expect(p.getByRole("dialog", { name: "Grade with Claude Code?" })).toBeVisible();
    },
  ],
  [
    "113-agent-add-menu",
    async (p) => {
      await agentPanel(p, AGENT_PROGRAM);
      await p.getByRole("button", { name: "Add node" }).click();
      await expect(p.getByRole("menuitem", { name: /^Reference Grade/ })).toBeVisible();
    },
  ],
  [
    "114-agent-add-menu-off",
    async (p) => {
      await agentPanel(p, { mockProviders: "none" });
      await p.getByRole("button", { name: "Add node" }).click();
      await expect(p.getByRole("menuitem", { name: /^Reference Grade/ })).toHaveAttribute("aria-disabled", "true");
    },
  ],
];

/** Opens one state in a new page of the browser, at the size of the screenshots. */
export async function openState(browser: Browser, name: string): Promise<{ page: Page; context: BrowserContext }> {
  const def = STATES.find(([n]) => n === name);
  if (!def) throw new Error(`there is no page state called ${name}`);
  const context = await browser.newContext({
    baseURL: "http://localhost:1420",
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  await def[1](page);
  await settle(page);
  return { page, context };
}
