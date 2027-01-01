// The runner's half of `perspective.js`: the photo the checks are made on, and what is measured on the screen and in the exported file.
import { spawnSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { edgeAt, difference, grab, gray } from "./pointer.mjs";

const WIDTH = 1200;
const HEIGHT = 1800;

/**
 * Writes the photo: a linear DNG of our own making (no photograph, no measurement). Two dark walls on a light ground whose outer edges go
 * from 0.30 and 0.70 of the width at 0.9 of the height to 0.34 and 0.66 at 0.1, and a small square near the top.
 */
export function writeLeaningWalls(folder) {
  mkdirSync(folder, { recursive: true });
  const pixels = Buffer.alloc(WIDTH * HEIGHT * 6);
  for (let y = 0; y < HEIGHT; y++) {
    const up = (0.9 - (y + 0.5) / HEIGHT) / 0.8;
    const inRows = up >= 0 && up <= 1;
    const left = (0.3 + 0.04 * up) * WIDTH;
    const right = (0.7 - 0.04 * up) * WIDTH;
    for (let x = 0; x < WIDTH; x++) {
      const cover = (from, to) => Math.max(0, Math.min(x + 1, to) - Math.max(x, from));
      // A square between the walls, near the top: which way up the picture is.
      const square = y >= 0.22 * HEIGHT && y < 0.28 * HEIGHT ? cover(0.46 * WIDTH, 0.54 * WIDTH) : 0;
      const dark = (inRows ? cover(left, left + 0.1 * WIDTH) + cover(right - 0.1 * WIDTH, right) : 0) + square;
      const value = Math.round(65535 * (0.3 - 0.27 * dark));
      for (let c = 0; c < 3; c++) pixels.writeUInt16LE(value, (y * WIDTH + x) * 6 + 2 * c);
    }
  }
  const [BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL] = [1, 2, 3, 4, 5, 10];
  const text = (s) => [...Buffer.from(`${s}\0`)];
  // XYZ to linear sRGB: the camera is an sRGB one, and grey is neutral.
  const matrix = [32406, -15372, -4986, -9689, 18758, 415, 557, -2040, 10570].map((n) => [n, 10000]);
  const tags = [
    [254, LONG, [0]],
    [256, LONG, [WIDTH]],
    [257, LONG, [HEIGHT]],
    [258, SHORT, [16, 16, 16]],
    [259, SHORT, [1]],
    [262, SHORT, [34892]],
    [271, ASCII, text("Yellowmoon")],
    [272, ASCII, text("Leaning walls")],
    [273, LONG, [0]],
    [274, SHORT, [1]],
    [277, SHORT, [3]],
    [278, LONG, [HEIGHT]],
    [279, LONG, [pixels.length]],
    [284, SHORT, [1]],
    [50706, BYTE, [1, 4, 0, 0]],
    [50708, ASCII, text("Yellowmoon Leaning walls")],
    [50721, SRATIONAL, matrix],
    [50728, RATIONAL, [[1, 1], [1, 1], [1, 1]]],
    [50778, SHORT, [21]],
  ];
  const size = { [BYTE]: 1, [ASCII]: 1, [SHORT]: 2, [LONG]: 4, [RATIONAL]: 8, [SRATIONAL]: 8 };
  const encode = (type, values) => {
    const out = Buffer.alloc(size[type] * values.length);
    values.forEach((v, i) => {
      if (type === BYTE || type === ASCII) out.writeUInt8(v, i);
      else if (type === SHORT) out.writeUInt16LE(v, 2 * i);
      else if (type === LONG) out.writeUInt32LE(v, 4 * i);
      else {
        out.writeInt32LE(v[0], 8 * i);
        out.writeInt32LE(v[1], 8 * i + 4);
      }
    });
    return out;
  };
  const directory = Buffer.alloc(2 + 12 * tags.length + 4);
  directory.writeUInt16LE(tags.length, 0);
  let end = 8 + directory.length;
  const extra = [];
  let strip = 0;
  tags.forEach(([tag, type, values], i) => {
    const at = 2 + 12 * i;
    directory.writeUInt16LE(tag, at);
    directory.writeUInt16LE(type, at + 2);
    directory.writeUInt32LE(values.length, at + 4);
    if (tag === 273) strip = at + 8;
    const value = encode(type, values);
    if (value.length <= 4) value.copy(directory, at + 8);
    else {
      const padded = Buffer.alloc(value.length + (value.length % 2));
      value.copy(padded);
      directory.writeUInt32LE(end, at + 8);
      extra.push(padded);
      end += padded.length;
    }
  });
  directory.writeUInt32LE(end, strip);
  const header = Buffer.from([0x49, 0x49, 42, 0, 8, 0, 0, 0]);
  writeFileSync(join(folder, "walls.dng"), Buffer.concat([header, directory, ...extra, pixels]));
}

/**
 * The reports of `perspective.js` that the runner answers. `context()` gives `{ display, out, exportDir }`; `check(name, ok, detail)`
 * records one. Returns whether `kind` was one of them.
 */
export function perspectiveReports(context, check) {
  const shots = new Map();
  let before = null;
  let exportedBefore = new Set();
  const shot = (name, box) => {
    const { display, out } = context();
    const file = join(out, `perspective-${name}.png`);
    grab(display, file, box);
    shots.set(name, file);
    return file;
  };

  /** How far each of the two edges moves across between the rows 15 % inside a line's ends, and how far it is from the line. */
  function edges({ name, box, lines }) {
    const image = gray(shot(name, box));
    const measured = lines.map(([a, b]) =>
      [0.15, 0.85].map((t) => {
        const x = a[0] + (b[0] - a[0]) * t - box.x;
        const y = a[1] + (b[1] - a[1]) * t - box.y;
        // Before the correction the line given is where the core says the edge is; after it, the drawn line.
        const edge = edgeAt(image, x, y, 14);
        return { edge, off: edge === null ? null : edge - x };
      }),
    );
    const across = measured.map(([p, q]) => (p.edge === null || q.edge === null ? null : Math.abs(p.edge - q.edge)));
    const said = across.map((d) => (d === null ? "not found" : d.toFixed(1))).join(" and ");
    if (name === "before") {
      before = across;
      check("before the correction the photo's edges lean on the screen", across.every((d) => d !== null && d > 8), `${said} px across`);
      return;
    }
    check("and the photo under them stands upright", across.every((d) => d !== null && d <= 1.5), `the edges move ${said} px across (${(before ?? []).map((d) => d?.toFixed(1)).join(" and ")} before)`);
    const off = measured.flat().map((m) => m.off);
    check("each line still lies on its edge", off.every((d) => d !== null && Math.abs(d) <= 3), `${off.map((d) => (d === null ? "not found" : d.toFixed(1))).join(", ")} px beside it`);
  }

  /** Whether anything but paper (dark) is drawn beside the frame, above the chips in the lower corners. */
  function look({ box, ratio }) {
    const image = gray(shot("look", box));
    const beside = (image.width - Math.min(image.width, image.height * ratio)) / 2 - 3;
    let lit = 0;
    let all = 0;
    for (let y = 0; y < image.height * 0.85; y++)
      for (let x = 0; x < beside; x++)
        for (const column of [x, image.width - 1 - x]) {
          all++;
          if (image.data[y * image.width + column] > 40) lit++;
        }
    check("after Done only the frame is drawn, paper around it", all > 0 && lit / all < 0.001, `${((100 * lit) / all).toFixed(1)} % of the pixels beside the frame are not paper`);
  }

  function same({ from, to, words }) {
    const b = gray(shots.get(to));
    const d = difference(gray(shots.get(from), ["-resize", `${b.width}x${b.height}!`]), b);
    check(words ?? "reopening shows the same picture under the frame", d < 4, `mean difference ${d.toFixed(2)} of 255 from what was there when Done was pressed`);
  }

  /** The system's save panel is up (GTK): the album's path is typed into its name field. */
  function albumDialog() {
    const { display, out } = context();
    const file = join(out, "smoke.ymalbum");
    rmSync(file, { force: true });
    const env = { ...process.env, DISPLAY: display };
    spawnSync("sleep", ["3"]);
    for (const args of [["key", "ctrl+a"], ["type", "--delay", "20", file], ["key", "Return"]]) spawnSync("xdotool", args, { env });
  }

  /** What the album file holds for its current photo. */
  function albumHolds({ path, crop, orientation }) {
    const album = JSON.parse(readFileSync(path, "utf8"));
    const input = album.photos[album.current ?? 0].settings.nodes.items.find((n) => n.kind === "input");
    const held = { rect: input.crop?.rect ?? null, orientation: input.orientation ?? 0 };
    // Field by field: the file writes its keys in its own order.
    const same = !!crop && !!held.rect && ["x", "y", "width", "height"].every((k) => held.rect[k] === crop.rect[k]) && held.orientation === orientation;
    check("an album saved while the panel is open after a change holds the stored crop", same, JSON.stringify(held));
  }

  function turned({ from, to }) {
    const b = gray(shots.get(to));
    const resized = ["-resize", `${b.width}x${b.height}!`];
    const right = difference(gray(shots.get(from), ["-rotate", "90", ...resized]), b);
    const wrong = difference(gray(shots.get(from), ["-rotate", "270", ...resized]), b);
    check("Rotate 90° keeps the picture the same, turned", right < 4 && right < wrong, `mean difference ${right.toFixed(2)} of 255 turned clockwise, ${wrong.toFixed(2)} turned the other way`);
  }

  function exported({ frame, rect }) {
    const { exportDir } = context();
    const files = readdirSync(exportDir).filter((f) => !exportedBefore.has(f) && /\.jpe?g$/i.test(f));
    if (files.length !== 1 || !rect) {
      check("the export has the frame's size", false, `${files.length} new files, frame ${JSON.stringify(rect)}`);
      return;
    }
    const image = gray(join(exportDir, files[0]));
    // The file is `rect` of the crop canvas, which is the photo's canvas made `g` times larger, both ways alike.
    const g = [image.width / (rect.width * WIDTH), image.height / (rect.height * HEIGHT)];
    const ratio = image.width / image.height / (frame[0] / frame[1]);
    check(
      "the export has the frame's size",
      Math.abs(g[0] / g[1] - 1) < 0.005 && g[0] > 0.999 && g[0] < 1.5 && Math.abs(ratio - 1) < 0.01,
      `${image.width}x${image.height}; crop canvas ${g[0].toFixed(4)} and ${g[1].toFixed(4)} times the photo's; shape against the frame on the screen ${ratio.toFixed(4)}`,
    );
    // The outer edges of the two walls, at two heights of the file.
    const outer = [0.35, 0.65].map((t) => {
      const row = image.data.subarray(Math.round(t * image.height) * image.width, (Math.round(t * image.height) + 1) * image.width);
      let low = 255;
      let high = 0;
      for (const v of row) {
        low = Math.min(low, v);
        high = Math.max(high, v);
      }
      const dark = (v) => v < (low + high) / 2;
      return [row.findIndex(dark), row.length - 1 - [...row].reverse().findIndex(dark)];
    });
    const across = [0, 1].map((side) => Math.abs(outer[0][side] - outer[1][side]));
    check("in the exported file the walls stand upright", across.every((d) => d <= 2), `the edges move ${across.join(" and ")} px across`);
  }

  return (kind, payload) => {
    if (kind === "perspective-edges") edges(payload);
    else if (kind === "perspective-shot") shot(payload.name, payload.box);
    else if (kind === "perspective-same") same(payload);
    else if (kind === "album-dialog") albumDialog();
    else if (kind === "album-holds") albumHolds(payload);
    else if (kind === "perspective-look") look(payload);
    else if (kind === "perspective-turned") turned(payload);
    else if (kind === "perspective-export-start") exportedBefore = new Set(readdirSync(context().exportDir));
    else if (kind === "perspective-export") exported(payload);
    else return false;
    return true;
  };
}
