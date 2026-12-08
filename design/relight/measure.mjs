// Measures the pages as they render at 1440 x 900 (task RL-03b): the Relight tab's height for each type, and whether four segments fit 352 px. Writes html/assets/panel-heights.json.
// Run:  node measure.mjs      (same Playwright set-up as shoot.mjs)
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";
import fs from "node:fs";
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); } catch { ({ chromium } = require(path.join(process.env.NODE_PATH ?? "", "playwright"))); }
const here = path.dirname(fileURLToPath(import.meta.url));
const pages = { Directional: "01", Point: "02", Spot: "03", Fill: "03b" };
const out = {};
const browser = await chromium.launch();
for (const [type, id] of Object.entries(pages)) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  await page.goto("file://" + path.join(here, "html", "pages", id + ".html"));
  await page.waitForFunction(() => document.documentElement.dataset.ready === "1" || document.querySelector(".ym-tools"));
  await page.waitForTimeout(300);
  out[type] = await page.evaluate(() => {
    const sc = document.querySelector(".ym-tools__scroll");
    const cards = [...sc.children].filter((c) => c.tagName === "SECTION");
    const sum = cards.reduce((a, c) => a + c.getBoundingClientRect().height, 0);
    const cs = getComputedStyle(sc);
    const gap = parseFloat(cs.rowGap) || 0, pad = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const seg = document.querySelector('[data-slot="segmented-control"]');
    const items = [...seg.querySelectorAll('[data-slot="segmented-control-item"]')];
    const segInfo = items.map((b) => {
      const r = document.createRange(); r.selectNodeContents(b);
      const t = r.getBoundingClientRect().width, w = b.getBoundingClientRect().width, st = getComputedStyle(b);
      return { label: b.textContent, text_px: +t.toFixed(1), item_px: +w.toFixed(1), pad_each_side_px: +(parseFloat(st.paddingLeft)).toFixed(1), clipped: b.scrollWidth > b.clientWidth + 0.5, free_px: +(w - t).toFixed(1) };
    });
    return { client: sc.clientHeight, scroll: sc.scrollHeight, content: Math.round(sum + gap * Math.max(0, cards.length - 1) + pad), seg_width: +seg.getBoundingClientRect().width.toFixed(1), seg: segInfo, cards: cards.map((c) => Math.round(c.getBoundingClientRect().height)) };
  });
  await page.close();
}
await browser.close();
fs.writeFileSync(path.join(here, "html", "assets", "panel-heights.json"), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
