/**
 * Escape and tooltips (`docs/11` §Keys). An open tooltip is the top layer, so Radix closes it on Escape and marks the key as used; a view or a tool under it (Show spots,
 * Show mask, Before, a crop) would then need a second Esc, and the tooltip is one the pointer or the focus happened to open. One Esc does both. `TooltipContent` notes the
 * key here, and the handlers that end things ask before they treat it as used.
 */
const taken = new WeakSet<object>();

/** Called by a tooltip that is about to take this Escape, before it marks it. A key something else has used already is left as it is. */
export function noteTooltipEscape(event: { defaultPrevented: boolean }): void {
  if (!event.defaultPrevented) taken.add(event);
}

/**
 * True when nothing but a closing tooltip used this key, so it still ends what is under the tooltip. False in a text box and while a menu, a list or a dialog is open:
 * there Esc closes the tooltip first, as before.
 */
export function onlyATooltipTookIt(event: object & { target?: EventTarget | null }): boolean {
  if (!taken.has(event)) return false;
  const el = event.target as (HTMLInputElement & { isContentEditable?: boolean }) | null | undefined;
  const tag = el?.tagName?.toLowerCase();
  // A slider's knob is not a text box: only what is typed into keeps the key.
  if (el?.isContentEditable || tag === "textarea" || tag === "select" || (tag === "input" && !["range", "checkbox", "radio", "button"].includes(el?.type ?? ""))) return false;
  return document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]') === null;
}
