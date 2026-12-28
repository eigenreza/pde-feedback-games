// The page How it is computed against its data file: the fixed sentences,
// the generated ones, and the charts.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CompareData } from "../src/compare-facts";
import {
  billChart,
  CHECKS,
  checkSentence,
  lastStep,
  LOOP,
  MethodData,
  methodFacts,
  refinementChart,
  refinementSentence,
  ruleBetween,
  ruleChart,
  sliceSentence,
  sliceTop,
  stepSentence,
  surfaceAt,
} from "../src/method-facts";

function read<T>(name: string): T {
  return JSON.parse(readFileSync(resolve(__dirname, "..", "public", "data", name), "utf-8")) as T;
}

const data = read<MethodData>("method.json");
const compare = read<CompareData>("compare.json");

describe("the story told by the fixed sentences of How it is computed", () => {
  for (const [fact, holds] of Object.entries(methodFacts(data))) {
    it(fact, () => expect(holds).toBe(true));
  }
});

describe("the replay of the loop", () => {
  it("has four boxes", () => {
    expect(LOOP).toEqual(["Blue proposes a rule", "Orange finds its best reply", "Both bills are computed", "Blue improves the rule"]);
  });

  it("ends at the rule and the bills of the Compare page", () => {
    const last = data.descent.steps[lastStep(data)];
    last.k1.forEach((value, index) => expect(value).toBeCloseTo(compare.expects.rules.rough.k1[index], 10));
    expect(last.blue).toBeCloseTo(compare.bills.average.committed![0], 9);
    expect(last.orange).toBeCloseTo(compare.bills.average.committed![1], 9);
    expect(data.descent.rivals[0]).toBeCloseTo(compare.bills.average.rivals![0], 9);
  });

  it("plots Blue's bill at every step and rings the current one", () => {
    const chart = billChart(data, 3);
    expect(chart.series).toHaveLength(1);
    expect(chart.series[0].points).toEqual(data.descent.steps.map((step, index) => [index, step.blue]));
    expect(chart.highlight).toBe(3);
  });

  it("moves the rule in a straight line between two steps", () => {
    const steps = data.descent.steps;
    expect(ruleBetween(data, 2)).toEqual(steps[2].k1);
    const half = ruleBetween(data, 2.5);
    half.forEach((value, index) => expect(value).toBeCloseTo((steps[2].k1[index] + steps[3].k1[index]) / 2, 12));
    expect(ruleBetween(data, lastStep(data) + 3)).toEqual(steps[lastStep(data)].k1);
    expect(ruleBetween(data, -1)).toEqual(steps[0].k1);
  });

  it("keeps the axis of the rule fixed while the rule moves", () => {
    const first = ruleChart(data, 0);
    const later = ruleChart(data, 4.3);
    expect(later.y.range).toEqual(first.y.range);
    const [low, high] = first.y.range!;
    for (const step of [0, 1, lastStep(data)]) {
      for (const point of ruleChart(data, step).series[0].points) {
        expect(point[1]).toBeGreaterThan(low);
        expect(point[1]).toBeLessThan(high);
      }
    }
  });

  it("says both bills at a step, next to what the rivals pay", () => {
    const step = data.descent.steps[2];
    expect(stepSentence(data, 2)).toBe(
      `Step 2 of ${lastStep(data)}. Blue's average bill is ${step.blue.toFixed(4)} and Orange's is ${step.orange.toFixed(4)}. As rivals they pay ${data.descent.rivals[0].toFixed(4)} and ${data.descent.rivals[1].toFixed(4)}.`,
    );
  });
});

describe("the rules for more and more wave shapes", () => {
  it("come in the sizes 4, 8, 16, 32 and 64", () => {
    expect(data.refinement.map((row) => row.modes)).toEqual([4, 8, 16, 32, 64]);
    for (const row of data.refinement) expect(row.k2).toHaveLength(row.modes);
  });

  it("are drawn with one curve for each player on one fixed axis", () => {
    const charts = data.refinement.map((_, index) => refinementChart(data, index));
    for (const chart of charts) {
      expect(chart.series.map((series) => series.who)).toEqual(["blue", "orange"]);
      expect(chart.y.range).toEqual(charts[0].y.range);
      expect(chart.bands).toHaveLength(2);
    }
  });

  it("say how far both curves moved, or that there is nothing to compare with", () => {
    expect(refinementSentence(data, 0)).toContain("at its coarsest");
    const sentence = refinementSentence(data, 1);
    expect(sentence.startsWith("From 4 to 8 wave shapes, Blue's curve moves by ")).toBe(true);
    expect(sentence).toContain("Orange's by ");
  });
});

describe("the picture of the surface", () => {
  it("evaluates the polynomial of the data file", () => {
    expect(surfaceAt([[2, 0, 3], [1, 1, -2], [0, 4, 5]], 2, -1)).toBe(3 * 4 + -2 * 2 * -1 + 5);
    for (const point of data.slice.points) {
      expect(surfaceAt(data.slice.terms, point.a, point.b)).toBeCloseTo(point.surface, 10);
    }
  });

  it("has a scale that holds every value shown", () => {
    const top = sliceTop(data);
    for (const point of data.slice.points) {
      expect(point.measured).toBeLessThanOrEqual(top);
      expect(point.surface).toBeLessThanOrEqual(top);
      expect(point.measured).toBeGreaterThan(0);
    }
  });

  it("states the largest difference of the data file, and does not call the surface fitted", () => {
    const sentence = sliceSentence(data);
    const largest = Math.max(...data.slice.points.map((point) => Math.abs(point.surface / point.measured - 1)));
    expect(largest).toBeCloseTo(data.slice.largest_difference, 12);
    expect(sentence).toContain(`${data.slice.points.length} states`);
    expect(sentence).not.toContain("fitted");
  });
});

describe("the three tiles", () => {
  it("are One controller, Team and Pure opponents", () => {
    expect(CHECKS.map((check) => check.label)).toEqual(["One controller", "Team", "Pure opponents"]);
  });

  it("state the digits of the data file", () => {
    for (const check of CHECKS) {
      const entry = data.checks[check.key];
      expect(checkSentence(data, check.key)).toContain(`The loop reproduces the rule to ${entry.rule_digits} digits and Blue's bill to ${entry.bill_digits} digits.`);
      expect(entry.rule_digits).toBeGreaterThanOrEqual(data.checks.gain_digits_required);
      expect(entry.bill_digits).toBeGreaterThanOrEqual(data.checks.bill_digits_required);
    }
  });

  it("say so when a check did not pass", () => {
    const failed: MethodData = { ...data, checks: { ...data.checks, team: { ...data.checks.team, passed: false } } };
    expect(checkSentence(failed, "team")).toContain("does not reproduce");
    expect(methodFacts(failed)["the loop reproduces all three known answers"]).toBe(false);
  });
});
