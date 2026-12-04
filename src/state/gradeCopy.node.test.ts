// @vitest-environment node
// The copy table of Reference Grade (`docs/35` §8.4, AG-10): `state/gradeCopy.ts` and the three tables of the spec say the same, every sentence of the
// ELSEWHERE group is still where it says, and the page's own sentences follow the house rules (no exclamation marks, no "AI", British spelling).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { COPY, CORE_COPY, ELSEWHERE, fill, say } from "./gradeCopy";

const root = new URL("../../", import.meta.url);
const read = (path: string): string => readFileSync(new URL(path, root), "utf8");
const doc = read("docs/35-agent-reference-grade.md");

/** The rows of the table between `<!-- copy:name -->` and `<!-- /copy:name -->`: the cells of each, with `\\|` read as `|`. */
function table(name: string): string[][] {
  const start = doc.indexOf(`<!-- copy:${name} -->`);
  const end = doc.indexOf(`<!-- /copy:${name} -->`);
  expect(start).toBeGreaterThan(0);
  return doc
    .slice(start, end)
    .split("\n")
    .filter((line) => line.startsWith("| `"))
    .map((line) =>
      line
        .slice(1, -1)
        .split(/(?<!\\)\|/)
        .map((cell) => cell.trim().replace(/\\\|/g, "|").replace(/^`(.*)`$/, "$1")),
    );
}

describe("the copy table", () => {
  it("is the table of docs/35 §8.4: every key, every sentence", () => {
    expect(table("page")).toEqual(Object.entries(COPY).map(([k, v]) => [k, v]));
    expect(table("core")).toEqual(Object.entries(CORE_COPY).map(([k, v]) => [k, v]));
    expect(table("elsewhere")).toEqual(Object.entries(ELSEWHERE).map(([k, v]) => [k, v.text, v.file]));
  });

  it("has every sentence of the ELSEWHERE group in its file", () => {
    for (const [key, { text, file }] of Object.entries(ELSEWHERE)) {
      // `Inside ${scope.name}, ${scope.count}` is code, the others are text.
      const wanted = text.startsWith("`") ? text.slice(1, -1) : text;
      expect(read(file), key).toContain(wanted);
    }
  });

  it("follows the house rules", () => {
    for (const [key, text] of [...Object.entries(COPY), ...Object.entries(CORE_COPY)]) {
      expect(text, key).not.toMatch(/!/);
      expect(text, key).not.toMatch(/\bAI\b|Oops/);
      expect(text, key).not.toMatch(/\b(color|gray|colors)\b/i);
    }
  });

  it("fills its places", () => {
    expect(say("badge.grading", { round: 3, of: 6 })).toBe("Grading · 3 of 6");
    expect(say("consent.title", { tool: "Claude Code" })).toBe("Grade with Claude Code?");
    expect(fill("{a} and {b}", { a: 1 })).toBe("1 and {b}");
  });
});
