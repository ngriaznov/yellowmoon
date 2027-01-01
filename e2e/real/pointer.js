// A real mouse and pictures of the screen, for a driver of the real shell. Runs INSIDE the webview (see host.mjs); the runner's half is
// `pointer.mjs`, which moves the X pointer with xdotool and reads the screen with ImageMagick. Used after `kit.js`:
//
//   const pointer = window.__YM_POINTER__;  await pointer.calibrate();  await pointer.drag([x1, y1], [x2, y2]);
//
// Points are CSS pixels of the page (clientX, clientY).
(function () {
  "use strict";
  const { sleep, send, waitFor, q, qa, loaded, frame } = window.__YM_KIT__;
  /** Where the page's corner is on the screen, in CSS pixels. */
  let origin = null;
  let at = [0, 0];

  const dpr = () => window.devicePixelRatio || 1;
  /** A point of the page in device pixels of the screen. */
  const screen = ([x, y]) => [Math.round((origin[0] + x) * dpr()), Math.round((origin[1] + y) * dpr())];
  /** A box of the page in device pixels of the screen. */
  const screenBox = (r) => {
    const [x, y] = screen([r.left, r.top]);
    return { x, y, width: Math.round(r.width * dpr()), height: Math.round(r.height * dpr()) };
  };

  const mouse = (actions) => send("mouse", { actions });

  /** Finds where the page is on the screen: the pointer is sent somewhere, and the page says where it arrived. */
  async function calibrate() {
    origin = [window.screenX, window.screenY + Math.max(0, window.outerHeight - window.innerHeight)];
    const want = [Math.round(window.innerWidth / 2), Math.round(window.innerHeight / 2)];
    let got = null;
    const hear = (e) => (got = [e.clientX, e.clientY]);
    window.addEventListener("pointermove", hear, true);
    // Two places, so that the second move is a move even if the pointer already stood on the first.
    await mouse([["move", ...screen([want[0] - 20, want[1]])], ["move", ...screen(want)]]);
    await waitFor("the pointer to reach the page", () => got, 10000);
    await sleep(300);
    window.removeEventListener("pointermove", hear, true);
    origin = [origin[0] + want[0] - got[0], origin[1] + want[1] - got[1]];
    at = want;
    return { origin, off: [want[0] - got[0], want[1] - got[1]] };
  }

  async function moveTo(to, steps) {
    const from = at;
    const actions = [];
    for (let i = 1; i <= (steps || 1); i++) actions.push(["move", ...screen([from[0] + ((to[0] - from[0]) * i) / (steps || 1), from[1] + ((to[1] - from[1]) * i) / (steps || 1)])]);
    at = to;
    await mouse(actions);
  }
  async function press(point) {
    await moveTo(point);
    await mouse([["down"]]);
  }
  const release = () => mouse([["up"]]);
  /** A drag; `held` runs before the button is let go. */
  async function drag(from, to, held) {
    await press(from);
    await moveTo(to, 10);
    try {
      if (held) await held();
    } finally {
      await release();
    }
  }

  /** Resolves when the photo's picture has stopped changing for `quietMs`. */
  async function settle(timeoutMs, quietMs) {
    const quiet = quietMs || 2000;
    let src = "";
    let since = Date.now();
    await waitFor("the picture to settle", () => {
      const img = frame();
      const now = img && loaded(img) ? img.src : "";
      if (now !== src) {
        src = now;
        since = Date.now();
      }
      return src && Date.now() - since >= quiet;
    }, timeoutMs);
  }

  /** Runs `what` while the marks that lie over the photo (lines, frame, handles, magnifier) are not drawn. */
  async function withoutMarks(what) {
    const style = document.createElement("style");
    style.textContent = ".ym-lines, .ym-crop__frame, .ym-crop__handle, .ym-lens { visibility: hidden !important; }";
    document.head.appendChild(style);
    try {
      await sleep(700);
      return await what();
    } finally {
      style.remove();
    }
  }

  /** The ends of the lines drawn on the photo, as drawn: CSS pixels of the page. */
  function drawnLines() {
    const svg = q(".ym-lines__svg");
    if (!svg) return [];
    const box = svg.getBoundingClientRect();
    return qa(".ym-line:not([data-refused]) .ym-line__ink", svg).map((path) => {
      const n = path.getAttribute("d").match(/-?[\d.]+(e-?\d+)?/g).map(Number);
      return [
        [box.left + n[0], box.top + n[1]],
        [box.left + n[2], box.top + n[3]],
      ];
    });
  }

  window.__YM_POINTER__ = { calibrate, screen, screenBox, moveTo, press, release, drag, settle, withoutMarks, drawnLines, dpr };
})();
