// The runner's half of `pointer.js`: the X pointer (xdotool) and the pixels of a picture of the screen (ImageMagick).
import { spawnSync } from "node:child_process";
import { captureScreen } from "./host.mjs";

/** Does the pointer's part of a driver's `mouse` report: `actions` are `["move", x, y]` (device pixels), `["down"]` and `["up"]`. */
export function mouse(display, actions) {
  const args = [];
  for (const [what, x, y] of actions) {
    if (what === "move") args.push("mousemove", String(x), String(y), "sleep", "0.03");
    else args.push(what === "down" ? "mousedown" : "mouseup", "1", "sleep", "0.1");
  }
  const r = spawnSync("xdotool", args, { env: { ...process.env, DISPLAY: display } });
  if (r.status !== 0) throw new Error(`xdotool failed: ${r.error?.message ?? r.stderr}`);
}

/** A picture of `box` of the screen (device pixels), written to `file`. */
export function grab(display, file, box) {
  if (!captureScreen({ display, file, crop: box })) throw new Error(`no picture of the screen for ${file}`);
}

/** The picture in `file` as grey bytes; `ops` are ImageMagick's operations done first. */
export function gray(file, ops = []) {
  const size = spawnSync("convert", [file, ...ops, "-format", "%w %h", "info:"], { encoding: "utf8" });
  const [width, height] = String(size.stdout).trim().split(" ").map(Number);
  const r = spawnSync("convert", [file, ...ops, "-colorspace", "gray", "-depth", "8", "gray:-"], { maxBuffer: 1 << 28 });
  if (r.status !== 0 || !(width > 0) || r.stdout.length !== width * height) throw new Error(`could not read ${file}`);
  return { width, height, data: r.stdout };
}

const median = (values) => values.sort((a, b) => a - b)[values.length >> 1];

/** The column, to a fraction of a pixel, of the sharpest step of brightness near `x` (within `reach`) at row `y`, over seven rows. */
export function edgeAt(image, x, y, reach) {
  const found = [];
  for (let row = Math.round(y) - 3; row <= Math.round(y) + 3; row++) {
    if (row < 0 || row >= image.height) continue;
    const step = (i) => Math.abs(image.data[row * image.width + i + 1] - image.data[row * image.width + i]);
    let best = -1;
    for (let i = Math.max(1, Math.round(x) - reach); i < Math.min(image.width - 2, Math.round(x) + reach); i++) if (best < 0 || step(i) > step(best)) best = i;
    if (best < 0 || step(best) < 8) continue;
    const [a, b, c] = [step(best - 1), step(best), step(best + 1)];
    const bend = a - 2 * b + c;
    // The step between columns i and i + 1 lies at i + 1.
    found.push(best + 1 + (bend < 0 ? (0.5 * (a - c)) / bend : 0));
  }
  return found.length ? median(found) : null;
}

/** The mean difference of two grey pictures of one size, in steps of 255. */
export function difference(a, b) {
  let sum = 0;
  for (let i = 0; i < a.data.length; i++) sum += Math.abs(a.data[i] - b.data[i]);
  return sum / a.data.length;
}
