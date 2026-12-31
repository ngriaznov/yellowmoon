/**
 * Marks a scrolling element with `data-more-below` while some of its content is under the visible part, for the thin line above a
 * dialog's buttons (`glass-c2.css`). Script, not CSS: neither scroll-driven animations (Safari 26) nor scroll-state queries (no Safari)
 * exist in the WebKit of macOS 14. Returns what stops the watching.
 */
export function watchMoreBelow(el: HTMLElement): () => void {
  // More than 1 px: the heights are whole numbers and `scrollTop` is not, so the end can be a fraction short of them.
  const update = () => el.toggleAttribute("data-more-below", el.scrollHeight - el.clientHeight - el.scrollTop > 1)
  // The element's own size changes with the window; its children's sizes are the content's (it can grow while the element stays).
  const sizes = new ResizeObserver(update)
  const observe = () => {
    sizes.disconnect()
    sizes.observe(el)
    for (const child of el.children) sizes.observe(child)
    update()
  }
  const content = new MutationObserver(observe)
  content.observe(el, { childList: true, subtree: true, characterData: true })
  el.addEventListener("scroll", update, { passive: true })
  observe()
  return () => {
    sizes.disconnect()
    content.disconnect()
    el.removeEventListener("scroll", update)
    el.removeAttribute("data-more-below")
  }
}
