// The perspective correction (`docs/40`) in the real app: runs INSIDE the webview after `kit.js` and `pointer.js`; `driver.js` calls it. The
// runner's half is `perspective.mjs`: it makes the photo (two dark walls that lean towards each other, as a building seen from below) and
// measures the screen and the exported file.
(function () {
  "use strict";
  const { invoke, sleep, send, waitFor, q, qa, loaded, textOf, key, frame, region, emit, dropPaths } = window.__YM_KIT__;

  /** An edge of a wall of the runner's photo goes from (bottom, 0.9) to (top, 0.1), in fractions of it: the ends a line is drawn between. */
  const along = (bottom, top) => [0.8, 0.2].map((y) => [bottom + ((top - bottom) * (0.9 - y)) / 0.8, y]);
  const EDGES = { left: along(0.3, 0.34), right: along(0.7, 0.66) };

  window.__YM_PERSPECTIVE__ = async function ({ config, record, backend }) {
    const pointer = window.__YM_POINTER__;
    const panel = () => q("[data-panel=crop]");
    const button = (words) => qa("button", panel()).find((b) => b.textContent.trim().startsWith(words));
    const slider = (name) => {
      const box = q(`[aria-label="${name} value"]`);
      const text = box ? (box.value ?? box.textContent) : "";
      return Number(String(text).replace("−", "-").replace(/[^\d.+-]/g, ""));
    };
    const sliders = () => ["Vertical", "Horizontal", "Straighten"].map(slider);
    const cellBox = () => q("[data-viewport]").getBoundingClientRect();
    /** Where fractions of the photo are on the page now. */
    const onPage = async (points) => {
      const box = cellBox();
      return (await invoke("viewport_map_points", { points, from: "photo" })).map((p) => [box.left + p[0], box.top + p[1]]);
    };
    const settle = () => (backend === "fallback" ? pointer.settle(config.frameTimeoutMs) : sleep(5000));
    const storedCrop = async () => {
      const state = await invoke("session_state");
      const settings = await invoke("get_settings", { photoId: state.photos[state.current_index].id });
      return settings.settings.nodes.items.find((n) => n.kind === "input").crop ?? null;
    };
    async function openCrop() {
      key("c");
      await waitFor("the Crop panel", () => panel() && region("Perspective"), 20000);
      await settle();
    }
    async function drawing(on) {
      const toggle = button("Draw lines");
      if ((toggle.getAttribute("aria-pressed") === "true") !== on) key("k");
      await waitFor(`Draw lines ${on ? "on" : "off"}`, () => (button("Draw lines").getAttribute("aria-pressed") === "true") === on, 10000);
      await sleep(500);
    }
    async function close(words) {
      button(words).click();
      await waitFor("the Crop panel to close", () => !panel(), 20000);
      await sleep(1000);
      await settle();
    }

    await dropPaths([config.perspectiveDir]);
    await waitFor("the photo developed", () => /^1 photo ready$/.test(textOf("[data-screen=start] h2")), config.developTimeoutMs);
    qa("button", q("[data-screen=start]")).find((b) => /Open photos/.test(b.textContent)).click();
    await waitFor("the Photos screen", () => q("[data-screen=photos]"), 30000);
    await settle();

    // 0. A cropped photo without a correction reopens on the whole photo: alone, with Straighten, and turned by a quarter.
    // One key at a time: the panel has to have drawn before the next one acts on what it shows.
    const press = async (el, name, times, shiftKey = false) => {
      el.focus();
      for (let i = 0; i < times; i++) {
        el.dispatchEvent(new KeyboardEvent("keydown", { key: name, shiftKey, bubbles: true, cancelable: true }));
        await sleep(150);
      }
    };
    const frameBox = () => pointer.screenBox(q(".ym-crop__frame").getBoundingClientRect());
    const found = await pointer.calibrate();
    const cases = [
      ["plain", "a plain crop", () => {}],
      ["straightened", "a straightened crop", () => press(q('[role="slider"]', panel()), "ArrowRight", 30)],
      ["quarter", "a crop of a turned photo", () => button("Rotate 90°").click()],
    ];
    for (const [tag, words, change] of cases) {
      await openCrop();
      button("Reset").click();
      await sleep(1000);
      await change();
      await sleep(1500);
      await settle();
      // The right edge in by a fifth of the photo (the height follows): what is under the frame is no longer the middle of the photo.
      const edge = qa("button").find((b) => (b.getAttribute("aria-label") ?? "").startsWith("Crop right edge"));
      await press(edge, "ArrowLeft", 4, true);
      await sleep(1000);
      await pointer.withoutMarks(() => send("perspective-shot", { name: `${tag}-before-done`, box: frameBox() }));
      await close("Done");
      const stored = JSON.stringify(await storedCrop());
      await openCrop();
      await sleep(1500);
      await settle();
      await pointer.withoutMarks(() => send("perspective-shot", { name: `${tag}-reopened`, box: frameBox() }));
      await send("perspective-same", { from: `${tag}-before-done`, to: `${tag}-reopened`, words: `reopening ${words} shows the whole photo under the frame` });
      await close("Cancel");
      const after = JSON.stringify(await storedCrop());
      record(`and Cancel leaves ${words} as it was stored`, JSON.parse(stored)?.rect.width < 0.85 && after === stored, after);
    }
    // The open panel changes what is shown, never what is stored: an album saved meanwhile, and the album's edited mark.
    await openCrop();
    button("Reset").click();
    await sleep(500);
    await press(qa("button").find((b) => (b.getAttribute("aria-label") ?? "").startsWith("Crop right edge")), "ArrowLeft", 4, true);
    await close("Done");
    const saving = invoke("album_save", { asNew: false });
    await send("album-dialog", {});
    await saving;
    const album = await invoke("album_state");
    const inAlbum = JSON.stringify(await storedCrop());
    await openCrop();
    await sleep(1000);
    await close("Cancel");
    const looked = await invoke("album_state");
    record("opening and cancelling Crop does not mark the album as edited", !!album && !looked.edited && JSON.stringify(await storedCrop()) === inAlbum, `edited ${looked && looked.edited}`);
    await openCrop();
    button("Rotate 90°").click();
    await sleep(1500);
    await invoke("album_save", { asNew: false });
    await send("album-holds", { path: album.path, crop: JSON.parse(inAlbum), orientation: 0 });
    await close("Cancel");
    await openCrop();
    button("Reset").click();
    await sleep(1000);
    await close("Done");
    if ((await storedCrop()) !== null) throw new Error("the photo is still cropped after Reset");
    // Saved, so that closing the session at the end asks nothing.
    await invoke("album_save", { asNew: false });

    // 1. Crop and its card.
    await openCrop();
    const card = region("Perspective");
    const names = qa('[role="slider"]', card).length;
    record("Crop opens with the Perspective card: Draw lines and four sliders at rest", !!button("Draw lines") && names === 4 && slider("Vertical") === 0, `${names} sliders, Vertical ${slider("Vertical")}`);
    await drawing(true);
    record("K turns Draw lines on", q(".ym-crop").hasAttribute("data-drawing") && textOf("[data-panel=crop]").includes("Drag along an edge that should be upright or level."), "");

    /** The two edges as they are on the screen, measured by the runner. */
    const measure = (name, lines) => pointer.withoutMarks(() => send("perspective-edges", { name, box: pointer.screenBox(cellBox()), lines: lines.map((l) => l.map(pointer.screen)) }));
    const source = async () => [await onPage(EDGES.left), await onPage(EDGES.right)];
    await measure("before", await source());

    // 2. Two drags along the edges; the magnifier during the first.
    let heard = null;
    const hear = (e) => (heard = [e.clientX, e.clientY]);
    window.addEventListener("pointerdown", hear, true);
    const first = await onPage(EDGES.left);
    await pointer.drag(first[0], first[1], async () => {
      const img = await waitFor("the magnifier's picture", () => {
        const i = q(".ym-lens img");
        return loaded(i) && i;
      }, config.frameTimeoutMs).catch(() => null);
      const box = img && q(".ym-lens").getBoundingClientRect();
      record("the magnifier's picture arrives while a line is drawn, and is square", !!img && img.naturalWidth === img.naturalHeight && Math.abs(box.width - box.height) < 0.5, img ? `${img.naturalWidth}x${img.naturalHeight} in ${box.width.toFixed(0)}x${box.height.toFixed(0)}` : "no picture");
    });
    window.removeEventListener("pointerdown", hear, true);
    record("the pointer's events arrive where they were sent", !!heard && Math.hypot(heard[0] - first[0][0], heard[1] - first[0][1]) <= 2, `sent ${first[0].map(Math.round)}, arrived ${heard && heard.map(Math.round)}; page at ${found.origin}`);
    await waitFor("the first line", () => q('[aria-label="Vertical line 1"]'), 20000);
    await sleep(1000);
    await settle();
    const second = await onPage(EDGES.right);
    await pointer.drag(second[0], second[1]);
    await waitFor("the second line", () => q('[aria-label="Vertical line 2"]'), 20000);
    await waitFor("the sliders to move", () => Math.abs(slider("Vertical")) > 1, 20000).catch(() => null);
    await sleep(1500);
    await settle();
    // The top of the walls leans 0.04 of the width on each side: 15.1° of tilt at the 35 mm assumed for a file without a focal length, give or take the whole pixels the pointer lands on.
    const solved = sliders();
    record("two drags give a solve and the sliders move", Math.abs(solved[0] - 15.1) < 1.5 && Math.abs(solved[1]) < 0.5 && Math.abs(solved[2]) < 0.5, `Vertical ${solved[0]}, Horizontal ${solved[1]}, Straighten ${solved[2]}`);
    const lines = pointer.drawnLines();
    const lean = lines.map(([a, b]) => Math.abs(a[0] - b[0]));
    record("both lines stand upright on the screen", lines.length === 2 && lean.every((d) => d <= 1), `the ends of each differ across by ${lean.map((d) => d.toFixed(2)).join(" and ")} CSS px`);
    await measure("after", lines);

    // 3. A crossing pair is refused.
    const bad = await onPage([[0.5, 0.2], [0.8, 0.9]]);
    const values = JSON.stringify(sliders());
    await pointer.drag(bad[0], bad[1]);
    const refused = await waitFor("the refusal", () => q(".ym-line[data-refused]"), 10000).then(() => true, () => false);
    const said = textOf("[data-panel=crop]").includes("These two lines cross. Draw them along edges that run the same way.");
    const kept = pointer.drawnLines();
    const same = kept.length === 2 && kept.every((l, i) => l.every((p, j) => Math.hypot(p[0] - lines[i][j][0], p[1] - lines[i][j][1]) <= 1));
    record("a crossing pair is refused with the sentence, and the earlier lines stay", refused && said && same && JSON.stringify(sliders()) === values, `red line ${refused}, sentence ${said}, lines stay ${same}, sliders ${sliders().join(", ")}`);

    // 4. Done, reopen, Cancel.
    await sleep(5000);
    await drawing(false);
    await pointer.withoutMarks(() => send("perspective-shot", { name: "before-done", box: frameBox() }));
    await close("Done");
    // The frame keeps the photo's shape (2:3 here), fitted in the cell; around it there is paper.
    await send("perspective-look", { box: pointer.screenBox(cellBox()), ratio: 1200 / 1800 });
    const kept1 = await storedCrop();
    const p = kept1 && kept1.perspective;
    record("Done keeps the correction", !!p && Math.abs(p.vertical_deg - solved[0]) <= 0.06 && p.lines.length === 2, JSON.stringify(p && [p.vertical_deg, p.horizontal_deg, p.lines.length]));
    await openCrop();
    record("reopening shows the same values", JSON.stringify(sliders()) === JSON.stringify(solved), `${sliders().join(", ")}; left at ${solved.join(", ")}`);
    await pointer.withoutMarks(() => send("perspective-shot", { name: "reopened", box: frameBox() }));
    await send("perspective-same", { from: "before-done", to: "reopened" });
    const knob = q('[role="slider"]', region("Perspective"));
    knob.focus();
    for (let i = 0; i < 20; i++) knob.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
    await sleep(1000);
    const changed = slider("Vertical");
    await close("Cancel");
    const kept2 = await storedCrop();
    record("Cancel after a change gives the stored crop back", changed !== solved[0] && JSON.stringify(kept2) === JSON.stringify(kept1), `Vertical was ${changed} when Cancel was pressed; stored ${JSON.stringify(kept2 && kept2.perspective && kept2.perspective.vertical_deg)}`);

    // 5. A quarter turn keeps the picture, turned.
    await openCrop();
    await pointer.withoutMarks(() => send("perspective-shot", { name: "upright", box: frameBox() }));
    const src = frame() ? frame().src : "";
    button("Rotate 90°").click();
    await waitFor("the turned picture", () => !frame() || frame().src !== src, config.frameTimeoutMs);
    await sleep(1500);
    await settle();
    await pointer.withoutMarks(() => send("perspective-shot", { name: "turned", box: frameBox() }));
    await send("perspective-turned", { from: "upright", to: "turned" });
    await drawing(true);
    const turned = pointer.drawnLines();
    const rise = turned.map(([a, b]) => Math.abs(a[1] - b[1]));
    record("after Rotate 90° the lines lie level", turned.length === 2 && rise.every((d) => d <= 1), `the ends of each differ in height by ${rise.map((d) => d.toFixed(2)).join(" and ")} CSS px; Vertical ${slider("Vertical")}, Horizontal ${slider("Horizontal")}, Straighten ${slider("Straighten")}`);
    await close("Cancel");

    // 6. The export has the frame's size.
    await openCrop();
    const shown = q(".ym-crop__frame").getBoundingClientRect();
    await close("Cancel");
    // Read with the panel closed: while it is open the crop sent is the whole canvas.
    const crop = await storedCrop();
    const prefs = await invoke("preferences_get");
    await invoke("preferences_set", { patch: { export_defaults: Object.assign({}, prefs.export_defaults, { format: "jpeg", size: { kind: "full" }, destination: config.exportDir }) } });
    await emit("looks_changed", null);
    await sleep(500);
    key("e", { metaKey: true });
    const exportPanel = await waitFor("the Export panel", () => q("aside[aria-label=Export]"), 10000);
    const go = await waitFor("the Export button", () => q(".ym-tools__footer button", exportPanel), 10000);
    if (!exportPanel.textContent.includes(config.exportDir.split("/").pop())) throw new Error("the export would not go to the runner's folder");
    await send("perspective-export-start", {});
    go.click();
    await waitFor("the export to finish", () => /^(Exported|Not exported)$/.test(textOf("aside[aria-label=Export] h2").trim()), config.exportTimeoutMs);
    await send("perspective-export", { frame: [shown.width, shown.height], rect: crop && crop.rect });
    await invoke("album_save", { asNew: false });
    // The page hears of the save by an event; ⌘W before that would still ask about changes.
    await sleep(1500);
    const saved = await invoke("album_state");
    record("the album saved at the end is not edited", !!saved && !saved.edited, `edited ${saved && saved.edited}`);
    key("w", { metaKey: true });
    await waitFor("the Start screen", () => q("[data-screen=start]"), 15000);
  };
})();
