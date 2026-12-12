// Measures the pages as they render at 1440 x 900 (task OR-03): whether the three Tools segments and the three Method segments fit 352 px, and the height of every card.
// Writes html/assets/panel-heights.json.   Run:  node measure.mjs      (same Playwright set-up as shoot.mjs; then run html/build.py again)
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import path from "node:path";
import fs from "node:fs";
const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require("playwright")); } catch { ({ chromium } = require(path.join(process.env.NODE_PATH ?? "", "playwright"))); }
const here = path.dirname(fileURLToPath(import.meta.url));
const out = {};
const browser = await chromium.launch();
async function open(id) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 });
  await page.goto("file://" + path.join(here, "html", "pages", id + ".html"));
  await page.waitForFunction(() => document.documentElement.dataset.ready === "1" || document.querySelector(".ym-tools"));
  await page.waitForTimeout(300);
  return page;
}
const segInfo = (seg) => {
  const items = [...seg.querySelectorAll('[data-slot="segmented-control-item"]')];
  return {
    seg_width: +seg.getBoundingClientRect().width.toFixed(1),
    seg: items.map((b) => {
      const r = document.createRange(); r.selectNodeContents(b);
      const t = r.getBoundingClientRect().width, w = b.getBoundingClientRect().width;
      return { label: b.textContent, text_px: +t.toFixed(1), item_px: +w.toFixed(1), clipped: b.scrollWidth > b.clientWidth + 0.5, free_px: +(w - t).toFixed(1) };
    }),
  };
};
for (const [name, id] of Object.entries({ new_node: "02", heal_on_a_face: "04", lane: "05", object: "06", list: "10", spots: "08" })) {
  const page = await open(id);
  out[name] = await page.evaluate((fn) => {
    const sc = document.querySelector(".ym-tools__scroll");
    const cards = [...sc.children].filter((c) => c.tagName === "SECTION");
    const cs = getComputedStyle(sc);
    const gap = parseFloat(cs.rowGap) || 0, pad = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const sum = cards.reduce((a, c) => a + c.getBoundingClientRect().height, 0);
    const info = new Function("return " + fn)();
    const segs = [...sc.querySelectorAll('[data-slot="segmented-control"]')].map((s) => info(s));
    return { client: sc.clientHeight, scroll: sc.scrollHeight, content: Math.round(sum + gap * Math.max(0, cards.length - 1) + pad), cards: cards.map((c) => [c.querySelector("h3")?.textContent, Math.round(c.getBoundingClientRect().height)]), segs };
  }, segInfo.toString());
  await page.close();
}
const tools = out.new_node.segs[0], method = out.heal_on_a_face.segs.find((s) => s.seg.map((x) => x.label).join() === "Auto,Heal,Fill");
out.tools_seg_width = tools.seg_width; out.tools_seg = tools.seg;
out.method = { seg_width: method.seg_width, seg: method.seg };
await browser.close();
fs.writeFileSync(path.join(here, "html", "assets", "panel-heights.json"), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
