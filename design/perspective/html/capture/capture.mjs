// Takes the DOM and the CSS the mock-ups are built from: the app on its mock with Crop open (1440 x 900 and 1180 x 760), and the
// Crop panel with the Perspective card in each state (panel.tsx). Writes ../base/. Needs `npm ci` and the dev server:
//   npx vite --port 1433 --strictPort &   then   node design/perspective/html/capture/capture.mjs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const here = path.dirname(fileURLToPath(import.meta.url));
const base = path.join(here, "..", "base");
const url = process.env.YM_URL ?? "http://localhost:1433";
const browser = await chromium.launch({ executablePath: "/opt/pw-browsers/chromium", args: ["--font-render-hinting=none", "--disable-lcd-text"] });
const css = new Set();
const styles = async (page) => {
  for (const text of await page.evaluate(() => [...document.querySelectorAll("style")].map((s) => s.textContent))) css.add(text);
};
const clean = (html) => html.replace(/<script\b[\s\S]*?<\/script>/g, "").replace(/<style\b[\s\S]*?<\/style>/g, "").replace(/<link\b[^>]*>/g, "");

for (const [w, h] of [[1440, 900], [1180, 760]]) {
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  await page.goto(url + "/?mockSpeed=Infinity&mockCurrent=3&mockPicked=2,3,4");
  await page.getByRole("button", { name: "Open files…" }).click();
  await page.getByRole("heading", { level: 2, name: /photos? ready/ }).waitFor();
  await page.getByRole("button", { name: /Open photos/ }).click();
  await page.getByRole("region", { name: "Automatic" }).waitFor();
  await page.getByRole("button", { name: "Crop", exact: true }).click();
  await page.waitForTimeout(600);
  await styles(page);
  fs.writeFileSync(path.join(base, `crop-${w}.html`), clean(await page.evaluate(() => "<!doctype html>" + document.documentElement.outerHTML)));
  await page.close();
}
const panels = {};
for (const state of ["rest", "lines", "placed", "four", "cross", "limit"]) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.goto(url + "/design/perspective/html/capture/index.html?state=" + state);
  await page.locator("aside [data-slider]").first().waitFor();
  await page.waitForTimeout(600);
  await styles(page);
  panels[state] = await page.evaluate(() => document.querySelector("aside").outerHTML);
  await page.close();
}
await browser.close();
fs.writeFileSync(path.join(base, "panels.json"), JSON.stringify(panels, null, 1));
fs.writeFileSync(path.join(base, "app.css"), [...css].join("\n").replace(/url\((["']?)[^)"']*?\/((?:Figtree|figtree)[^)"'?]*\.woff2)[^)]*\)/g, 'url("../../../../src/styles/fonts/$2")'));
console.log("captured", Object.keys(panels).join(" "), "css bytes", [...css].join("").length);
