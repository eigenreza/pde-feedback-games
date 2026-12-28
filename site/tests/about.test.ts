// The fixed sentences of the site against the numbers in its data file. If a
// recomputation changes the story, these tests fail and the text has to change.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { AboutData, storyFacts, summarize } from "../src/about-facts";

const data = JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", "about.json"), "utf-8")) as AboutData;

describe("the story told by the fixed sentences", () => {
  for (const [fact, holds] of Object.entries(storyFacts(data))) {
    it(fact, () => expect(holds).toBe(true));
  }

  it("lists the rules found in the order of Blue's bill", () => {
    const blue = data.rules_found.map((rule) => rule.blue);
    expect(blue).toEqual([...blue].sort((a, b) => a - b));
    expect(summarize(data).best).toBe(data.rules_found[0]);
  });

  it("has bills for every preset shape under every set of rules that keeps the rod in hand", () => {
    for (const rule of ["team", "rivals", "plan", "committed"]) {
      for (const shape of ["one-hump", "two-humps", "tilt", "ripple"]) {
        const bills = data.preset_bills[rule][shape];
        expect(bills, `${rule} from ${shape}`).not.toBeNull();
        expect(bills!.every((value) => Number.isFinite(value) && value > 0)).toBe(true);
      }
    }
  });
});
