// Measures the 1180 x 760 panel and shoots every page of html/pages/ to a JPEG next to this file (1440 x 900 CSS px at 2x; the sheets full-page at 1.5x).
// Run:  python3 -I html/build.py --renders DIR && node shoot.mjs && python3 -I html/build.py && node shoot.mjs 07
// (Playwright from the repository's node_modules, Chromium from /opt/pw-browsers; never `playwright install`.)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const shots = {
  "01": "01-panel-at-rest", "02": "02-first-line-magnifier", "03": "03-two-vertical-lines", "04": "04-four-lines", "05": "05-selected-and-crossing",
  "06": "06-limit", "07": "07-card-states-and-small-window", "08": "08-before-and-after",
};
const only = process.argv.slice(2);
const browser = await chromium.launch({ executablePath: "/opt/pw-browsers/chromium", args: ["--font-render-hinting=none", "--disable-lcd-text"] });
async function open(id, width, height, scale) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: scale });
  await page.goto("file://" + path.join(here, "html", "pages", id + ".html"));
  await page.evaluate(async () => {
    await Promise.all(["400", "600", "700", "800"].map((w) => document.fonts.load(`${w} 14px Figtree`)));
    await Promise.all([...document.images].map((i) => i.decode().catch(() => undefined)));
  });
  await page.waitForTimeout(500);
  return page;
}
const heights = {};
for (const [key, id, w, h, end] of [["1180-rest", "07a", 1180, 760, false], ["1180-limit", "07b", 1180, 760, true], ["1440-rest", "01", 1440, 900, false], ["1440-limit", "06", 1440, 900, false]]) {
  const page = await open(id, w, h, 1.5);
  heights[key] = await page.evaluate((toEnd) => {
    const sc = document.querySelector(".ym-tools__scroll");
    const cards = sc.querySelectorAll("section.ym-card");
    const px = (e) => Math.round(e.getBoundingClientRect().height);
    const out = { client: sc.clientHeight, scroll: sc.scrollHeight, title: px(sc.firstElementChild), frame: px(cards[0]), persp: px(cards[1]) };
    if (toEnd) sc.scrollTop = sc.scrollHeight;
    return out;
  }, end);
  if (w === 1180) await page.screenshot({ path: path.join(here, "html", "assets", `s1180-${key.split("-")[1]}.jpg`), type: "jpeg", quality: 82 });
  await page.close();
}
fs.writeFileSync(path.join(here, "html", "assets", "panel-heights.json"), JSON.stringify(heights, null, 1));
console.log(JSON.stringify(heights));
for (const [id, out] of Object.entries(shots)) {
  if (only.length && !only.includes(id)) continue;
  const sheet = id === "07" || id === "08";
  const page = await open(id, 1440, 900, sheet ? 1.5 : 2);
  await page.screenshot({ path: path.join(here, out + ".jpg"), type: "jpeg", quality: 85, fullPage: sheet });
  console.log("wrote", out + ".jpg");
  await page.close();
}
await browser.close();
