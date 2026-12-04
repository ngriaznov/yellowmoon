/**
 * What the mock API stands in for when the page asks the core about a node's reference (`docs/35` §9): a stand-in picture and the errors and notes a file
 * name asks for. Nothing here reads a file; the real work is the core's (`Core::reference_choose_file`).
 */

/** Sentences of `docs/34` §9.3 (kept by `docs/35` §9) the mock raises, the core's words. */
export const MOCK_REFERENCE_TEXT = {
  unreadable: "This file can't be read. It may be damaged. Choose another picture.",
  unsupported: "Yellowmoon reads JPEG, PNG and TIFF pictures. Save this one as one of those, then choose it again.",
  tooSmall: "This picture is too small to match. Use one that is at least 256 pixels on its short side.",
  empty: "There's no picture inside the black bars. Choose another picture.",
  samePhoto: "That's the photo you're grading. Choose another.",
  notReady: "This photo isn't ready yet.",
  blackBars: "Black bars were removed from the reference.",
  profileUnreadable: "The picture's colour profile couldn't be read, so it is taken as sRGB.",
  noColour: "This picture has no colour. The photo will be matched in black and white.",
} as const;

/** What a file name asks of the mock, as the file's content would of the core: an error, or notes. (`~/Pictures/harbour-dusk.jpg` asks for nothing.) */
export function referenceFileOutcome(path: string): { error: string } | { notes: string[]; grey: boolean } {
  const name = (path.split("/").pop() ?? path).toLowerCase();
  if (/\.(heic|heif|webp|gif|bmp|pdf|raw|arw|dng)$/.test(name)) return { error: MOCK_REFERENCE_TEXT.unsupported };
  if (name.includes("damaged")) return { error: MOCK_REFERENCE_TEXT.unreadable };
  if (name.includes("tiny")) return { error: MOCK_REFERENCE_TEXT.tooSmall };
  if (name.includes("empty")) return { error: MOCK_REFERENCE_TEXT.empty };
  const notes: string[] = [];
  if (name.includes("bars")) notes.push(MOCK_REFERENCE_TEXT.blackBars);
  if (name.includes("profile")) notes.push(MOCK_REFERENCE_TEXT.profileUnreadable);
  const grey = name.includes("grey") || name.includes("gray");
  if (grey) notes.push(MOCK_REFERENCE_TEXT.noColour);
  return { notes, grey };
}

/** The name the card shows under a reference's picture: the file's name. */
export const referenceLabelOf = (path: string): string => path.split("/").pop() ?? path;

/**
 * A stand-in for a reference's picture: a harbour at dusk, drawn as an SVG (teal water, an amber sky), 16:9, as a data address. A seed (a file name) with
 * `tall` or `portrait` in it gets the same drawing 9:16, and one with `square` gets it 1:1, so the card can be tried with every shape.
 */
export function referencePicture(seed: string): string {
  const lower = seed.toLowerCase();
  const [w, h] = /tall|portrait/.test(lower) ? [144, 256] : lower.includes("square") ? [200, 200] : [256, 144];
  const hue = [...seed].reduce((n, c) => (n * 31 + c.charCodeAt(0)) % 360, 0);
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 256 144" preserveAspectRatio="xMidYMid slice">` +
    `<defs><linearGradient id="s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#1f4a63"/><stop offset=".62" stop-color="#e59a4a"/></linearGradient></defs>` +
    `<rect width="256" height="144" fill="url(#s)"/><rect y="88" width="256" height="56" fill="#0f3a4a"/>` +
    `<rect x="${20 + (hue % 40)}" y="62" width="150" height="26" fill="#10222c"/>` +
    `<g fill="#f2c26b"><rect x="40" y="70" width="6" height="6"/><rect x="70" y="70" width="6" height="6"/><rect x="100" y="70" width="6" height="6"/><rect x="130" y="70" width="6" height="6"/></g></svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}
