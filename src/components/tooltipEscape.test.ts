import { afterEach, describe, expect, it } from "vitest";
import { shortcutFor } from "../state/shortcuts";
import { noteTooltipEscape } from "./tooltipEscape";

/** An Escape on `target` that a tooltip took: noted by the tooltip, then marked as used. */
function takenByTooltip(target: Element = document.body): KeyboardEvent {
  const event = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
  Object.defineProperty(event, "target", { value: target });
  noteTooltipEscape(event);
  event.preventDefault();
  return event;
}

describe("Escape that a tooltip took", () => {
  afterEach(() => {
    document.body.innerHTML = "";
  });

  it("still ends the view or tool under the tooltip, from a button or a slider", () => {
    expect(shortcutFor(takenByTooltip())?.action).toBe("escape");
    const knob = document.createElement("span");
    knob.setAttribute("role", "slider");
    expect(shortcutFor(takenByTooltip(knob))?.action).toBe("escape");
  });

  it.each(["dialog", "alertdialog", "menu", "listbox"])("only closes the tooltip while a %s is open", (role) => {
    const open = document.createElement("div");
    open.setAttribute("role", role);
    document.body.append(open);
    expect(shortcutFor(takenByTooltip())).toBeNull();
  });

  it("only closes the tooltip in a text box", () => {
    expect(shortcutFor(takenByTooltip(document.createElement("input")))).toBeNull();
    expect(shortcutFor(takenByTooltip(document.createElement("textarea")))).toBeNull();
  });

  it("stays used when something else used it first", () => {
    const event = new KeyboardEvent("keydown", { key: "Escape", cancelable: true });
    event.preventDefault();
    noteTooltipEscape(event);
    expect(shortcutFor(event)).toBeNull();
  });
});
