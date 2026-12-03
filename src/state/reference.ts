/**
 * What the page knows of the reference a node holds, for the session (`docs/35` §9, kept from `docs/34` §9.2 and §3.7): the words of the chooser and of the
 * errors a file or a photo gives, and the card the store keeps for each node. Nothing here is saved: a reference and its name live in the store while the
 * window is open and are never written to the settings, a preset or an album. The code is generic over a node id; the node that grades against a reference
 * (`docs/35`, AG-04 and AG-10) takes it from here.
 */
import type { NodeId, ReferenceInfo } from "../api/types";

/** Every string of the chooser and its errors (`docs/34` §9.3 and §9.2), character for character; a test pins each one. */
export const REFERENCE_TEXT = {
  // The errors, shown in the card as a notice with the text and no code.
  unreadable: "This file can't be read. It may be damaged. Choose another picture.",
  unsupported: "Yellowmoon reads JPEG, PNG and TIFF pictures. Save this one as one of those, then choose it again.",
  tooSmall: "This picture is too small to match. Use one that is at least 256 pixels on its short side.",
  empty: "There's no picture inside the black bars. Choose another picture.",
  samePhoto: "That's the photo you're grading. Choose another.",
  notReady: "This photo isn't ready yet.",
  failed: "This picture can't be used as a reference. Choose another.",
  // The notes the core adds to a reference (`ReferenceInfo.notes`).
  blackBars: "Black bars were removed from the reference.",
  profileUnreadable: "The picture's colour profile couldn't be read, so it is taken as sRGB.",
  noColour: "This picture has no colour. The photo will be matched in black and white.",
  // The chooser over the strip.
  chooserHint: "Click a photo in the strip. Esc cancels.",
  chooserThisPhoto: "This photo",
  chooserDeveloping: "Developing",
} as const;

/** What the page holds for one node of one photo, for the session. */
export interface ReferenceCard {
  /** The reference the core holds: its label, notes and picture; null until one is chosen. */
  info: ReferenceInfo | null;
  /** The sentence of the last error of the card (a file that cannot be used), or null. */
  error: string | null;
}

/** A card with nothing in it. */
export const EMPTY_CARD: ReferenceCard = { info: null, error: null };

/** The key of a node's card in the store: the photo and the node. */
export const cardKey = (photo: number, node: NodeId): string => `${photo}:${String(node)}`;
