import { afterEach, describe, expect, it, vi } from "vitest";
import { watchMoreBelow } from "./more-below";

class FakeResizeObserver {
  static last: FakeResizeObserver;
  observed = new Set<Element>();
  constructor(readonly fire: () => void) {
    FakeResizeObserver.last = this;
  }
  observe(el: Element) {
    this.observed.add(el);
  }
  disconnect() {
    this.observed.clear();
  }
}

/** An element 100 px high whose content is `content.height` px high (jsdom lays nothing out). */
function body(height: number) {
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  const el = document.createElement("div");
  el.append(document.createElement("p"));
  const content = { height };
  Object.defineProperty(el, "clientHeight", { get: () => 100 });
  Object.defineProperty(el, "scrollHeight", { get: () => Math.max(content.height, 100) });
  return { el, content, more: () => el.hasAttribute("data-more-below") };
}

const scrollTo = (el: HTMLElement, top: number) => {
  el.scrollTop = top;
  el.dispatchEvent(new Event("scroll"));
};

afterEach(() => vi.unstubAllGlobals());

describe("watchMoreBelow", () => {
  it("marks a long body until it is scrolled to its end", () => {
    const { el, more } = body(300);
    watchMoreBelow(el);
    expect(more()).toBe(true);
    scrollTo(el, 198);
    expect(more()).toBe(true);
    scrollTo(el, 199.5); // the end, a fraction short of it
    expect(more()).toBe(false);
    scrollTo(el, 0);
    expect(more()).toBe(true);
  });

  it("follows the content's size, and the content added later", async () => {
    const { el, content, more } = body(100);
    watchMoreBelow(el);
    expect(more()).toBe(false);
    content.height = 300;
    FakeResizeObserver.last.fire();
    expect(more()).toBe(true);
    content.height = 100;
    FakeResizeObserver.last.fire();
    expect(more()).toBe(false);

    content.height = 300;
    const added = el.appendChild(document.createElement("div"));
    await Promise.resolve(); // the MutationObserver's turn
    expect(more()).toBe(true);
    expect(FakeResizeObserver.last.observed).toContain(added);
  });

  it("stops watching and takes its mark away", () => {
    const { el, more } = body(300);
    watchMoreBelow(el)();
    expect(more()).toBe(false);
    expect(FakeResizeObserver.last.observed.size).toBe(0);
    scrollTo(el, 0);
    expect(more()).toBe(false);
  });
});
