// Renders every page of html/pages/ to a JPEG next to this file (1440 x 900 CSS px, deviceScaleFactor 2, quality 85; the sheets are full-page at 1.5x).
// Run:  node shoot.mjs [name ...]      (Playwright is found through NODE_PATH; set PLAYWRIGHT_BROWSERS_PATH to a folder with the installed Chromium, never run `playwright install`)
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); } catch { ({ chromium } = require(path.join(process.env.NODE_PATH ?? "", "playwright"))); }
const here = path.dirname(fileURLToPath(import.meta.url));
const shots = {
  "01": "01-add-node-menu", "02": "02-new-node", "03": "03-dust-on-a-sky", "04": "04-heal-on-a-face", "05": "05-brush-along-a-road-marking", "06": "06-object-click-on-a-bin",
  "07": "07-fill-and-where-it-fails", "08": "08-show-spots", "08b": "08b-show-spots-thresholds", "09": "09-card-and-panel-states", "10": "10-removals-list", "11": "11-method-control", "12": "12-simple-view", states: "states",
};
const sheets = new Set(["07", "08b", "09", "11", "states"]);
const only = process.argv.slice(2);
const browser = await chromium.launch();
for (const [id, out] of Object.entries(shots)) {
  if (only.length && !only.includes(id)) continue;
  const sheet = sheets.has(id);
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: sheet ? 1.5 : 2 });
  await page.goto("file://" + path.join(here, "html", "pages", id + ".html"));
  await page.waitForFunction(() => document.documentElement.dataset.ready === "1" || document.querySelector(".mx-sheet"));
  await page.evaluate(() => {   // the segmented control's indicator follows the checked item, as the component does
    for (const seg of document.querySelectorAll('[data-slot="segmented-control"]')) {
      const on = seg.querySelector('[data-state="on"]'); if (!on) continue;
      const r = on.getBoundingClientRect(), s = seg.getBoundingClientRect();
      seg.style.setProperty("--indicator-x", (r.left - s.left) + "px"); seg.style.setProperty("--indicator-w", r.width + "px"); seg.style.setProperty("--indicator-h", r.height + "px");
    }
  });
  await page.evaluate(() => {   // every tab row's indicator follows its selected tab
    for (const tl of document.querySelectorAll('[role="tablist"]')) {
      const a = tl.querySelector('[aria-selected="true"]'); if (!a) continue;
      const r = document.createRange(); r.selectNodeContents(a);
      const rb = r.getBoundingClientRect(), tb = tl.getBoundingClientRect();
      tl.style.setProperty("--indicator-x", (rb.left - tb.left) + "px"); tl.style.setProperty("--indicator-w", rb.width + "px"); tl.style.setProperty("--indicator-opacity", "1"); tl.setAttribute("data-indicator-ready", "true");
    }
  });
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(here, out + ".jpg"), type: "jpeg", quality: 85, fullPage: sheet });
  console.log("wrote", out + ".jpg");
  await page.close();
}
await browser.close();
